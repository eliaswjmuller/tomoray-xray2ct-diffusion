"""Re-projection consistency + conditioning ablation.

Does the reconstruction agree with the X-rays it was given, and does the
conditioning matter at all? Renders DRRs from each generated volume with the
SAME renderer that made the training data and compares to the input DRRs.

Conditions
  cfg0.0   -> pure null branch (prior only, conditioning ignored)  [FLOOR]
  cfgS     -> guided at scale S (+cfgs=[...])
  swapS    -> case sampled with a DIFFERENT PATIENT's DRRs (same cohort)  [CONTROL]

Cases come from get_ddpm_dataset.eval_cases: one per unique scan (internal stores
byte-identical copies under several tags), healthy only by default. Needs
eval_manifest.json in each DRR folder (train/build_eval_manifest.py).

Overrides: +milestone=85 +n_cases=8 +seeds=[0,1,2] +splits=[val,test]
           +healthy_only=true +cfgs=[0.0,2.0] +swap_cfg=2.0
           +fusion_amp=fp32|bf16 +dpm_steps=250 +tag=name +outdir=dir
           +shard=0 +n_shards=3      (cases are picked first, so donors match across shards)
           +summarize='dir/eval_tag_s*.csv'   (merge shard CSVs, print tables, no sampling)

With several seeds, each condition also gets a "<cond>_ens" row: the mean of the
decoded seed volumes, scored the same way (image-space seed ensemble).

Ranking metric: brain = CORE 20-40 HU band; spine (pickles that store vertebra
labels) = BONE, the same decomposition inside the vertebra masks, with the rim just
outside them as the second column. Spine statistics are per scan, not per ROI.
"""
import glob
import os
import sys
from collections import Counter
import torch
import numpy as np
import pandas as pd
import hydra
from torch.amp import autocast
from omegaconf import DictConfig, open_dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_ddpm import load_ddpm
from get_ddpm_dataset import get_hu_window, eval_cases, pick_cases
from data.generate_drr_brain import render_views
from evaluation.hu_metrics import to_hu, band_stats, spine_stats, CORE_LO, CORE_HI, RIM_MM


@hydra.main(version_base=None, config_path="../config", config_name="base_cfg")
def run(cfg: DictConfig):
    milestone = int(cfg.get("milestone", 149))
    n_cases   = int(cfg.get("n_cases", 8))              # per cohort; <=0 -> all
    seeds     = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 0)])]
    steps     = int(cfg.get("dpm_steps", cfg.model.get("sampling_timesteps", 250)))
    splits    = [str(s) for s in cfg.get("splits", ["val"])]
    healthy   = bool(cfg.get("healthy_only", True))
    cfgs      = [float(s) for s in cfg.get("cfgs", [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])]
    swap_cfg  = float(cfg.get("swap_cfg", 2.0))
    # the encoder trained under bf16 autocast; fp32 is what offline evals always ran
    fusion_amp = str(cfg.get("fusion_amp", "fp32"))
    assert fusion_amp in ("fp32", "bf16"), fusion_amp
    tag = str(cfg.get("tag", f"m{milestone}_{fusion_amp}_s{steps}"))
    with open_dict(cfg):
        cfg.model.results_folder = os.path.join(
            cfg.model.results_folder, cfg.dataset.name, cfg.model.name)
    outdir = str(cfg.get("outdir", os.path.join(cfg.model.results_folder, "eval")))
    os.makedirs(outdir, exist_ok=True)
    if cfg.get("summarize"):
        files = sorted(glob.glob(str(cfg.summarize)))
        assert files, cfg.summarize
        print(f"merging {len(files)} CSVs: {files}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        summarize(df, header=f"{len(files)} shards  {df.seed[df.seed >= 0].nunique()} seeds")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"

    diffusion, fusion, step = load_ddpm(cfg, milestone, device)
    fusion.fp32 = fusion_amp == "fp32"
    fz = cfg.model.fusion

    def fuse(p, a):
        with torch.no_grad(), autocast(device, dtype=torch.bfloat16,
                                       enabled=fusion_amp == "bf16"):
            return fusion(p, a).float()

    win = get_hu_window(cfg)
    pool = eval_cases(cfg, splits=splits, healthy_only=healthy)
    cases = pick_cases(pool, n_cases)
    shard, n_shards = int(cfg.get("shard", 0)), int(cfg.get("n_shards", 1))
    cases = cases[shard::n_shards]
    if n_shards > 1:
        tag = f"{tag}_s{shard}"
    print(f"pool ({'+'.join(splits)}, {'healthy' if healthy else 'all'}, unique scans): "
          + ", ".join(f"{k}={v}" for k, v in Counter(c["src"] for c in pool).items())
          + f"  -> {len(cases)} cases x {len(seeds)} seeds, {steps} steps, fusion {fusion_amp}")

    # CT voxel mm the DRRs were rendered at, NOT fz.vol_spacing (the 2x latent grid):
    # that would double the volume and break the geometry.
    rp = dict(spacing=float(cfg.get("ct_spacing", fz.render_spacing)), sdd=fz.sdd,
              sid=fz.sid, det=fz.det, delx=fz.delx, device=device)

    def render(vol_1cdhw, angles):
        # plain python floats: np.float64 makes diffdrr build a double tensor
        dens = ((vol_1cdhw[0, 0] + 1.0) / 2.0).clamp(0, 1)
        p, lo, hi = render_views(dens, rp["spacing"], [float(a) for a in angles],
                                 rp["sdd"], rp["sid"], rp["det"], rp["delx"],
                                 rp["device"])
        return torch.from_numpy(p), lo, hi                # (V,det,det) in [0,1]

    def reproject(vol_1cdhw, angles):
        return render(vol_1cdhw, angles)[0]

    def line_integrals(vol_1cdhw, angles):                # un-normalised
        p, lo, hi = render(vol_1cdhw, angles)
        return p * (hi - lo) + lo

    conds = [(f"cfg{s:.1f}", s, False) for s in cfgs] + [(f"swap{swap_cfg:.1f}", swap_cfg, True)]
    rows, floor = [], []

    for ci, (c, dn) in enumerate(cases):
        it = c["ds"][c["i"]]
        img = it["image"].unsqueeze(0).to(device)
        pin = it["projections"].unsqueeze(0).to(device)
        ang = it["angles"].unsqueeze(0).to(device)
        angles_np = it["angles"].numpy().tolist()
        p_in = it["projections"][:, 0].float()             # (V,det,det) stored, [0,1]

        labels = c["ds"].stored(c["i"], "mask")            # spine: vertebra labels
        if labels is None:
            # renderer self-consistency: re-render the REAL volume -> floor
            f = (reproject(img.cpu(), angles_np) - p_in).abs().mean().item()

            def reproj_err(g):                             # vs THIS case's real X-rays
                return (reproject(g, angles_np) - p_in).abs().mean().item()
        else:
            # The stored X-rays cross the whole body, the volume is only the ROI.
            # Rendering is linear, so the ROI's line integrals differ by exactly what
            # the full ones would; scaled to the stored [0,1] range. No floor.
            geo = c["ds"].stored(c["i"], "geometry")
            assert tuple(geo["hu_window"]) == tuple(geo["render_hu_window"]), \
                "ROI reprojection needs target window == render window"
            lo, hi = c["ds"].stored(c["i"], "proj_raw_range")
            raw_real, f = line_integrals(img.cpu(), angles_np), 0.0

            def reproj_err(g):
                d = line_integrals(g, angles_np) - raw_real
                return d.abs().mean().item() / (hi - lo)
        floor.append(f)

        # band is selected on the REAL volume, so every condition is scored on the
        # same voxels and the comparison stays like-for-like
        real_hu = to_hu(img[0, 0].cpu().numpy(), *win)

        it2 = dn["ds"][dn["i"]]
        co_right = fuse(pin, ang)
        co_swap = fuse(it2["projections"].unsqueeze(0).to(device),
                       it2["angles"].unsqueeze(0).to(device))

        def score(g, seed, name, cs):
            gen_hu = to_hu(g[0, 0].cpu().numpy(), *win)
            row = dict(
                case=c["name"], patient=c["patient"], src=c["src"], split=c["split"],
                donor=dn["patient"], seed=seed, cond=name, cfg=cs,
                vol_mae=(g.to(device) - img).abs().mean().item(),
                reproj=reproj_err(g.cpu()))
            if labels is None:
                st = band_stats(real_hu, gen_hu, win=win)
                # CORE 20-40 = the arc's ranking metric: strictly inside every
                # candidate window, so it is comparable to the VQGAN ceiling
                sc = band_stats(real_hu, gen_hu, lo=CORE_LO, hi=CORE_HI, win=win)
                row.update(
                    band_mae=st["mae"], band_slope=st["slope"], band_bias=st["bias"],
                    band_resid=st["resid"], core_mae=sc["mae"], core_slope=sc["slope"],
                    core_bias=sc["bias"], core_resid=sc["resid"])
                key = sc["mae"]
            else:
                # the target saturates at the window edges, so the sample does too
                sp = spine_stats(real_hu, np.clip(gen_hu, *win), labels, rp["spacing"])
                mse = ((g.to(device).clamp(-1, 1) - img) ** 2).mean().item()
                row.update({k: v for k, v in sp.items() if k not in ("bone_n", "bone_frac")},
                           psnr=10 * np.log10(4.0 / max(mse, 1e-12)))   # data range 2
                key = sp["bone_mae"]
            rows.append(row)
            return key

        tag_k = "core" if labels is None else "bone"
        line = [f"[{ci+1}/{len(cases)}] {c['src']:<10} {c['patient'][:12]:<12} floor={f:.4f}"]
        for name, cs, swap in conds:
            core, gens = [], []
            for seed in seeds:
                with torch.no_grad():
                    torch.manual_seed(seed)
                    g = diffusion.sample_dpm(cond=co_swap if swap else co_right,
                                             cond_scale=cs, batch_size=1, steps=steps)
                gens.append(g.cpu())
                core.append(score(g, seed, name, cs))
            if len(gens) > 1:
                score(torch.stack(gens).mean(0), -1, f"{name}_ens", cs)
            line.append(f"{name}: {tag_k}={np.mean(core):.1f}")
        print("  ".join(line), flush=True)

    df = pd.DataFrame(rows)
    csv = os.path.join(outdir, f"eval_{tag}.csv")
    df.to_csv(csv, index=False)

    summarize(df, header=f"step={step}  {steps} steps  fusion {fusion_amp}  seeds={seeds}  "
                         f"reproj floor {np.mean(floor):.4f}  -> {csv}")


def summarize(df, header=""):
    """Per cohort (and per split if several) tables; seeds -> case means first."""
    df = df.copy()
    if "split" not in df:
        df["split"] = "?"
    spine = "bone_mae" in df
    key, aux = ("bone", "rim") if spine else ("core", "band")
    # spine cases are overlapping ROIs of one scan: not independent, so average them
    unit = "patient" if spine else "case"
    extra = [(c, t, f) for c, t, f in (("vol_hu", "vol MAE", ".1f"), ("psnr", "PSNR", ".2f"))
             if c in df]
    names = list(dict.fromkeys(df.cond))
    sw = [n for n in names if n.startswith("swap") and not n.endswith("_ens")]
    ctl = sw[0] if sw else None
    ref = f"cfg{float(ctl[4:]):.1f}" if ctl else None
    print("\n" + "=" * 92 + f"\n{header}")
    groups = []
    for src in df.src.unique():
        s = df[df.src == src]
        sp = sorted(s.split.unique())
        groups.append((src, "+".join(sp), s))
        if len(sp) > 1:
            groups += [(src, x, s[s.split == x]) for x in sp]
    for src, spl, s in groups:
        pc = s.groupby([unit, "cond"]).mean(numeric_only=True).reset_index()
        sd = s[s.seed >= 0].groupby(["case", "cond"])[f"{key}_mae"].std().groupby("cond").mean()
        print("=" * 92)
        if spine:
            print(f"{src} [{spl}]  n={pc[unit].nunique()} scans ({s.case.nunique()} ROIs)   "
                  f"BONE = inside the vertebra masks, RIM = {RIM_MM:.0f} mm shell outside  "
                  f"(HU, mean over scans)")
        else:
            print(f"{src} [{spl}]  n={pc[unit].nunique()} unique scans   CORE {CORE_LO}-{CORE_HI} HU  "
                  f"(mean over cases, seed sd = mean cross-seed sd)")
        print(f"{'condition':<12} {key + ' MAE':>9} {'slope':>7} {'bias':>8} {'resid':>7} "
              f"{'seed sd':>8} {aux + ' MAE':>9} {'reproj':>8}"
              + "".join(f" {t:>8}" for _, t, _ in extra))
        for nm in names:
            r = pc[pc.cond == nm]
            print(f"{nm:<12} {r[key + '_mae'].mean():>9.2f} {r[key + '_slope'].mean():>7.3f} "
                  f"{r[key + '_bias'].mean():>+8.2f} {r[key + '_resid'].mean():>7.2f} "
                  f"{sd.get(nm, np.nan):>8.2f} {r[aux + '_mae'].mean():>9.2f} "
                  f"{r.reproj.mean():>8.4f}"
                  + "".join(f" {r[c].mean():>8{f}}" for c, _, f in extra))
        for a_nm in (ref, f"{ref}_ens"):
            if a_nm not in names:
                continue
            a = pc[pc.cond == a_nm].set_index(unit)
            sfx = "_ens" if a_nm.endswith("_ens") else ""      # ensemble vs ensemble
            for other, label in ((ctl + sfx, "wrong X-ray"), ("cfg0.0" + sfx, "prior only")):
                if other not in names:
                    continue
                b = pc[pc.cond == other].set_index(unit).loc[a.index]
                for col in (f"{key}_mae", f"{aux}_mae"):
                    m = 100 * (b[col] - a[col]) / b[col]       # paired, per case
                    hw = 1.96 * m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.nan
                    print(f"  {a_nm} vs {label:<11} {col.split('_')[0].upper():<4}: margin "
                          f"{m.mean():+6.1f}% +-{hw:.1f} (95% CI, paired, n={len(m)})")
            if ctl in names:
                d = a[f"{key}_slope"] - pc[pc.cond == ctl].set_index(unit).loc[a.index][f"{key}_slope"]
                print(f"  {a_nm} X-ray-specific slope (vs {ctl}): {d.mean():+.3f} "
                      f"+-{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}")


if __name__ == "__main__":
    run()
