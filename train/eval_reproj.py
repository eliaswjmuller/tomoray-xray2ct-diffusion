"""Re-projection consistency + conditioning ablation: cfgS guided, cfg0.0 prior only, swapS another patient's DRRs.
Per sample: HU band / CORE statistics, re-projection error, whole-volume PSNR, SSIM and LPIPS.

Overrides: +milestone=85 +n_cases=8 +seeds=[0,1,2] +splits=[val,test] +healthy_only=true +cfgs=[0.0,2.0] +swap_cfg=2.0
           +dpm_steps=250 +tag=name +outdir=dir +shard=0 +n_shards=3 +summarize='dir/eval_tag_s*.csv'
"""
import glob
import os
import sys
from collections import Counter
import torch
import numpy as np
import pandas as pd
import hydra
import lpips
from omegaconf import DictConfig, open_dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_ddpm import load_ddpm
from get_ddpm_dataset import get_hu_window, eval_cases, pick_cases
from data.generate_drr_brain import render_views
from evaluation.hu_metrics import to_hu, band_stats, psnr_3d, ssim_3d, lpips_3d, CORE_LO, CORE_HI


@hydra.main(version_base=None, config_path="../config", config_name="base_cfg")
def run(cfg: DictConfig):
    milestone = int(cfg.get("milestone", 149))
    n_cases   = int(cfg.get("n_cases", 8))              # per cohort; <=0 -> all
    seeds     = [int(s) for s in cfg.get("seeds", [0])]
    steps     = int(cfg.get("dpm_steps", cfg.model.sampling_timesteps))
    splits    = [str(s) for s in cfg.get("splits", ["val"])]
    healthy   = bool(cfg.get("healthy_only", True))
    cfgs      = [float(s) for s in cfg.get("cfgs", [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])]
    swap_cfg  = float(cfg.get("swap_cfg", 2.0))
    tag = str(cfg.get("tag", f"m{milestone}_fp32_s{steps}"))
    with open_dict(cfg):
        cfg.model.results_folder = os.path.join(
            cfg.model.results_folder, cfg.dataset.name, cfg.model.name)
    outdir = str(cfg.get("outdir", os.path.join(cfg.model.results_folder, "eval")))
    os.makedirs(outdir, exist_ok=True)
    if cfg.get("summarize"):
        files = sorted(glob.glob(str(cfg.summarize)))
        print(f"merging {len(files)} CSVs: {files}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        summarize(df, header=f"{len(files)} shards  {df.seed[df.seed >= 0].nunique()} seeds")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"

    diffusion, fusion, step = load_ddpm(cfg, milestone, device)
    lpips_net = lpips.LPIPS(net='vgg').to(device)
    fz = cfg.model.fusion

    def fuse(it):
        with torch.no_grad():
            return fusion(it["projections"].unsqueeze(0).to(device))

    win = get_hu_window(cfg)
    pool = eval_cases(cfg, splits=splits, healthy_only=healthy)
    cases = pick_cases(pool, n_cases)
    shard, n_shards = int(cfg.get("shard", 0)), int(cfg.get("n_shards", 1))
    cases = cases[shard::n_shards]
    if n_shards > 1:
        tag = f"{tag}_s{shard}"
    print(f"pool ({'+'.join(splits)}, {'healthy' if healthy else 'all'}, unique scans): "
          + ", ".join(f"{k}={v}" for k, v in Counter(c["src"] for c in pool).items())
          + f"  -> {len(cases)} cases x {len(seeds)} seeds, {steps} steps")

    def reproject(vol_1cdhw, angles):
        dens = ((vol_1cdhw[0, 0] + 1.0) / 2.0).clamp(0, 1)
        # render_spacing: CT voxel mm, not the latent vol_spacing
        p, _, _ = render_views(dens, float(fz.render_spacing), angles,
                               fz.sdd, fz.sid, fz.det, fz.delx, device)
        return torch.from_numpy(p)                        # (V,det,det) in [0,1]

    conds = [(f"cfg{s:.1f}", s, False) for s in cfgs] + [(f"swap{swap_cfg:.1f}", swap_cfg, True)]
    rows, floor = [], []

    for ci, (c, dn) in enumerate(cases):
        it = c["ds"][c["i"]]
        img = it["image"].unsqueeze(0).to(device)
        # python floats: np.float64 makes diffdrr build a double tensor
        angles_np = it["angles"].numpy().tolist()
        p_in = it["projections"][:, 0].float()             # (V,det,det) stored, [0,1]

        # floor: re-render the real volume
        f = (reproject(img.cpu(), angles_np) - p_in).abs().mean().item()
        floor.append(f)

        real_hu = to_hu(img[0, 0].cpu().numpy(), *win)

        co_right = fuse(it)
        co_swap = fuse(dn["ds"][dn["i"]])

        def score(g, seed, name, cs):
            gen_hu = to_hu(g[0, 0].cpu().numpy(), *win)
            st = band_stats(real_hu, gen_hu, win=win)
            sc = band_stats(real_hu, gen_hu, lo=CORE_LO, hi=CORE_HI, win=win)
            rows.append(dict(
                case=c["name"], patient=c["patient"], src=c["src"], split=c["split"],
                donor=dn["patient"], seed=seed, cond=name, cfg=cs,
                vol_mae=(g.to(device) - img).abs().mean().item(),
                reproj=(reproject(g.cpu(), angles_np) - p_in).abs().mean().item(),
                band_mae=st["mae"], band_slope=st["slope"], band_bias=st["bias"],
                band_resid=st["resid"], core_mae=sc["mae"], core_slope=sc["slope"],
                core_bias=sc["bias"], core_resid=sc["resid"],
                psnr=psnr_3d(g.to(device), img), ssim=ssim_3d(g.to(device), img),
                lpips=lpips_3d(lpips_net, g.to(device), img)))
            return sc["mae"]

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
            line.append(f"{name}: core={np.mean(core):.1f}")
        print("  ".join(line), flush=True)

    df = pd.DataFrame(rows)
    csv = os.path.join(outdir, f"eval_{tag}.csv")
    df.to_csv(csv, index=False)

    summarize(df, header=f"step={step}  {steps} steps  seeds={seeds}  "
                         f"reproj floor {np.mean(floor):.4f}  -> {csv}")


def summarize(df, header=""):
    """Per cohort (and per split if several) tables; seeds -> case means first."""
    names = list(dict.fromkeys(df.cond))
    ctl = next(n for n in names if n.startswith("swap") and not n.endswith("_ens"))
    ref = "cfg" + ctl[4:]
    print("\n" + "=" * 92 + f"\n{header}")
    groups = []
    for src in df.src.unique():
        s = df[df.src == src]
        sp = sorted(s.split.unique())
        groups.append((src, "+".join(sp), s))
        if len(sp) > 1:
            groups += [(src, x, s[s.split == x]) for x in sp]
    for src, spl, s in groups:
        pc = s.groupby(["case", "cond"]).mean(numeric_only=True).reset_index()
        sd = s[s.seed >= 0].groupby(["case", "cond"]).core_mae.std().groupby("cond").mean()
        print("=" * 92)
        print(f"{src} [{spl}]  n={pc.case.nunique()} unique scans   CORE {CORE_LO}-{CORE_HI} HU  "
              f"(mean over cases, seed sd = mean cross-seed sd)")
        print(f"{'condition':<12} {'core MAE':>9} {'slope':>7} {'bias':>8} {'resid':>7} "
              f"{'seed sd':>8} {'band MAE':>9} {'reproj':>8} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7}")
        for nm in names:
            r = pc[pc.cond == nm]
            print(f"{nm:<12} {r.core_mae.mean():>9.2f} {r.core_slope.mean():>7.3f} "
                  f"{r.core_bias.mean():>+8.2f} {r.core_resid.mean():>7.2f} "
                  f"{sd.get(nm, np.nan):>8.2f} {r.band_mae.mean():>9.2f} "
                  f"{r.reproj.mean():>8.4f} {r.psnr.mean():>7.2f} {r.ssim.mean():>7.4f} {r.lpips.mean():>7.4f}")
        for a_nm in (ref, f"{ref}_ens"):
            if a_nm not in names:
                continue
            a = pc[pc.cond == a_nm].set_index("case")
            sfx = "_ens" if a_nm.endswith("_ens") else ""      # ensemble vs ensemble
            for other, label in ((ctl + sfx, "wrong X-ray"), ("cfg0.0" + sfx, "prior only")):
                if other not in names:
                    continue
                b = pc[pc.cond == other].set_index("case").loc[a.index]
                for col in ("core_mae", "band_mae"):
                    m = 100 * (b[col] - a[col]) / b[col]       # paired, per case
                    print(f"  {a_nm} vs {label:<11} {col[:4].upper()}: margin {m.mean():+6.1f}% "
                          f"+-{1.96 * m.std(ddof=1) / np.sqrt(len(m)):.1f} (95% CI, paired, n={len(m)})")
            d = a.core_slope - pc[pc.cond == ctl].set_index("case").loc[a.index].core_slope
            print(f"  {a_nm} X-ray-specific slope (vs {ctl}): {d.mean():+.3f} "
                  f"+-{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}")


if __name__ == "__main__":
    run()
