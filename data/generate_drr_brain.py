"""Render cone-beam DRRs (diffDRR) and windowed targets for the brain conditional DDPM.

  python data/generate_drr_brain.py --source rsna|internal --out <dir> [--shard k --nshards N]
"""
import os
import sys
import json
import pickle
import argparse

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.verse_nifti import VerseDataset
from features_fusion.cone_geometry import view_angles
from train.get_vqgan_dataset import resolve_splits, _uid

from diffdrr.drr import DRR
from diffdrr.data import read, ScalarImage

PATHS = OmegaConf.load(os.path.join(os.path.dirname(__file__), "../config/paths.yaml")).paths
PRESETS = {
    "rsna": dict(
        root_dir=f"{PATHS.rsna}/nifti",
        subset_csv="clean_subset_with_tilt.csv", by_patient=True),
    "internal": dict(
        root_dir=PATHS.internal,
        subset_csv="internal_dedup.csv", by_patient=True),
}

SPATIAL_SIZE = (128, 128, 96)
VOL_SPACING = 2.0                      # CT voxel mm
RENDER_HU = (-300.0, 1000.0)           # DRR render window, wide so bone attenuates
SDD, SID, DET, DELX = 1000.0, 500.0, 256, 3.0   # = ddpm.yaml fusion


def render_views(vol_dhw, spacing, angles, sdd, sid, det, delx, device):
    """vol_dhw: (D,H,W) density >= 0 -> (projections (V,det,det) in [0,1], raw min, raw max)."""
    vol_whd = vol_dhw.permute(2, 1, 0).contiguous().cpu()   # diffDRR wants (W,H,D)
    aff = torch.diag(torch.tensor([spacing, spacing, spacing, 1.0]))
    subj = read(ScalarImage(tensor=vol_whd[None], affine=aff),
                orientation="AP", center_volume=True)
    drr = DRR(subj, sdd=sdd, height=det, width=det, delx=delx).to(device)
    projs = []
    for ang in angles:
        rot = torch.tensor([[ang, 0.0, 0.0]], device=device)
        trans = torch.tensor([[0.0, sid, 0.0]], device=device)
        with torch.no_grad():
            im = drr(rot, trans, parameterization="euler_angles", convention="ZYX")[0, 0]
        projs.append(im.detach().float().cpu())
    p = torch.stack(projs)
    lo, hi = p.min(), p.max()
    p = (p - lo) / (hi - lo + 1e-8)                         # per volume, not per view
    return p.numpy().astype(np.float32), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=list(PRESETS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--hu-min", type=float, default=0.0, help="target window")
    ap.add_argument("--hu-max", type=float, default=100.0)
    ap.add_argument("--num-views", type=int, default=5)
    ap.add_argument("--total-deg", type=float, default=120.0)
    ap.add_argument("--endpoint", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    p = PRESETS[args.source]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    angles = view_angles(args.num_views, args.total_deg, 0.0, args.endpoint)
    os.makedirs(args.out, exist_ok=True)
    geom_meta = dict(sdd=SDD, sid=SID, det=DET, delx=DELX,
                     angles=angles, vol_spacing=VOL_SPACING,
                     hu_window=(args.hu_min, args.hu_max),
                     render_hu_window=RENDER_HU,
                     target_pipeline="resample raw HU (anti-aliased), then window")

    splits = resolve_splits(p["root_dir"], p["subset_csv"], p["by_patient"], 1)
    all_rel = splits["train"] + splits["val"] + splits["test"]
    render_rel = all_rel[args.shard::args.nshards]   # this shard; splits.json stays full
    ds = VerseDataset(p["root_dir"], split="test", spatial_size=SPATIAL_SIZE, data_list=render_rel)
    print(f"[{args.source}] rendering {len(ds)} volumes -> {args.out}  angles(deg)="
          f"{[round(np.rad2deg(a), 1) for a in angles]}")
    print(f"    DRRs cast through [{RENDER_HU[0]:.0f},{RENDER_HU[1]:.0f}] HU"
          f" | target stored as [{args.hu_min:.0f},{args.hu_max:.0f}] HU")

    for i in range(len(ds)):
        name = ds.get_filename(i)
        out_pickle = os.path.join(args.out, f"{name}.pickle")
        if os.path.exists(out_pickle):                      # resumable
            continue
        raw = ds.load_raw(i)
        # render volume: wide window, old order (window, then resample)
        img = ds.finish(raw, *RENDER_HU, window_first=True)
        density = ((img[0] + 1.0) / 2.0).clamp(0, 1)
        projs, raw_lo, raw_hi = render_views(density, VOL_SPACING, angles, SDD, SID, DET, DELX, device)
        target = ds.finish(raw, args.hu_min, args.hu_max)
        data = {"image": target.numpy().astype(np.float16),
                "projections": projs.astype(np.float16),
                "proj_raw_range": (raw_lo, raw_hi),
                "angles": np.array(angles, np.float32),
                "name": name, "geometry": geom_meta}
        with open(out_pickle, "wb") as f:
            pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  {i+1}/{len(ds)}  {name}  proj{projs.shape} "
                  f"[{projs.min():.2f},{projs.max():.2f}]")

    if args.shard == 0:   # single writer across shards
        with open(os.path.join(args.out, "splits.json"), "w") as f:
            json.dump({k: [f"{_uid(r)}.pickle" for r in splits[k]]
                       for k in ("train", "val", "test")}, f, indent=2)
        print("splits.json written.")
    print(f"[{args.source}] shard {args.shard}/{args.nshards} done.")


if __name__ == "__main__":
    main()
