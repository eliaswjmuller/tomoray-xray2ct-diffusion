"""Render cone-beam DRRs for the spine conditional DDPM (CTSpine1K, diffDRR).

A torso does not fit the reconstruction grid the way a head does, so target and
X-rays are decoupled in space as well as in window:

  target : a spine-centred ROI (128^3 at 1.5 mm = 192 mm), placed where the vertebra
           masks put the spine. Several overlapping ROIs per scan along z.
  X-rays : cast through the WHOLE body around that ROI, ROI centre at the isocentre --
           a real X-ray does not stop at the ROI edge. Past the scanned z-range the
           end slice is repeated instead of air.

Both are integer sub-blocks of one resampled scan, so Fusion's geometry is the brain's
with other numbers; ddpm_spine.yaml fusion MUST match the defaults here.

Pickle = generate_drr_brain.py's, plus mask:[D,H,W] uint8 (CTSpine1K vertebra ids).
Per-scan records in <out>/_meta make it resumable; --finalize merges them into
splits.json / labels.json / eval_manifest.json (patient = scan, splits are per scan).

  python data/generate_drr_spine.py --out <dir> --limit 4
  python data/generate_drr_spine.py --out <dir> --shard k --nshards N
  python data/generate_drr_spine.py --out <dir> --finalize
"""
import os
import sys
import glob
import json
import pickle
import hashlib
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fov_pad import fill_fov_padding
from data.support_removal import remove_support
from data.generate_drr_brain import render_views
from features_fusion.cone_geometry import view_angles

ROOT = "/home/user/Desktop/tomoray/datasets/CTSpine1K/raw_data"
AIR = -1024.0


def load_ras(path, label=False):
    img = nib.as_closest_canonical(nib.load(path))
    if label:
        return np.rint(np.asarray(img.dataobj)).astype(np.uint8)
    return img.get_fdata(dtype=np.float32), np.asarray(img.header.get_zooms()[:3], float)


def _blur(t, sigma, dim):
    """Gaussian along one axis of a (1,1,X,Y,Z) tensor, ends replicated."""
    r = int(np.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=t.device, dtype=t.dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    shape = [1, 1, 1, 1, 1]
    shape[dim] = -1
    pad = [0] * 6
    pad[2 * (4 - dim)] = pad[2 * (4 - dim) + 1] = r
    return F.conv3d(F.pad(t, pad, mode="replicate"), (k / k.sum()).view(shape))


def to_lattice(vol, zooms, spacing, device, nearest=False):
    """(X,Y,Z) array at `zooms` mm -> isotropic `spacing` lattice centred on the scan.

    Anti-aliased where it downsamples (sigma = (factor-1)/2 voxels, as MONAI Resized
    does for the brain targets); axes coarser than `spacing` are only interpolated.
    """
    t = torch.from_numpy(vol).to(device)[None, None].float()
    if not nearest:
        for ax, z in enumerate(zooms):
            f = spacing / z
            if f > 1.001:
                t = _blur(t, (f - 1) / 2, 2 + ax)
    out = [max(1, int(round(n * z / spacing))) for n, z in zip(vol.shape, zooms)]
    axes = [(((torch.arange(o, device=device) - (o - 1) / 2) * spacing / z + (n - 1) / 2)
             / max(n - 1, 1) * 2 - 1).float() for o, n, z in zip(out, vol.shape, zooms)]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack([gz, gy, gx], -1)[None]           # grid_sample: last dim first
    return F.grid_sample(t, grid, mode="nearest" if nearest else "bilinear",
                         padding_mode="border", align_corners=True)[0, 0]


def take(vol, c, size, fill, replicate_z=False):
    """Block of `size` covering [c - s/2, c + s/2) per axis. Out of range is `fill`,
    or along z the repeated end slice."""
    idx = [torch.arange(ci - s // 2, ci - s // 2 + s, device=vol.device) for ci, s in zip(c, size)]
    cl = [i.clamp(0, n - 1) for i, n in zip(idx, vol.shape)]
    out = vol[cl[0]][:, cl[1]][:, :, cl[2]].clone()
    for ax in range(2 if replicate_z else 3):
        bad = torch.nonzero((idx[ax] < 0) | (idx[ax] >= vol.shape[ax])).flatten()
        out.index_fill_(ax, bad, fill)
    return out


def crop_centres(mask, n, stride, overhang, min_voxels=500):
    """ROI centres (x,y,z lattice indices) along the labelled spine.

    z: every `stride` over the labelled range, windows allowed `overhang` past it (the
    sacrum is spine too, just unlabelled) but never past the scan. In-plane: the mask
    centroid inside that window, so the ROI follows lordosis/kyphosis.
    """
    nz = mask.shape[2]
    zs = torch.nonzero(mask.any(0).any(0)).flatten()
    if len(zs) == 0 or nz < n:
        return []
    k0, k1 = int(zs[0]), int(zs[-1]) + 1
    lo, hi = k0 + n // 2 - overhang, k1 - n // 2 + overhang
    if hi >= lo:
        num = (hi - lo) // stride + 1
        lo += ((hi - lo) - (num - 1) * stride) // 2       # spread the remainder to both ends
        cz = [lo + i * stride for i in range(num)]
    else:
        cz = [(k0 + k1) // 2]
    out = []
    for z in sorted({min(max(c, n // 2), nz - n // 2) for c in cz}):
        if out and z - out[-1][2] < stride // 2:          # clamping pushed two ROIs together
            continue
        p = torch.nonzero(mask[:, :, z - n // 2:z + n // 2])
        if len(p) < min_voxels:
            continue
        cx, cy = (int(round(float(p[:, a].float().mean()) + 0.5)) for a in (0, 1))
        out.append((cx, cy, z))
    return out


def scan_list(root):
    """[(scan, source, volume path, label path)], sorted."""
    out = []
    for vp in sorted(glob.glob(os.path.join(root, "volumes", "*", "*.nii.gz"))):
        sub, scan = os.path.basename(os.path.dirname(vp)), os.path.basename(vp)[:-7]
        out.append((scan, sub, vp, os.path.join(root, "labels", sub, f"{scan}_seg.nii.gz")))
    return out


def scan_splits(root, scans):
    """Split per scan (= per patient), taken from the original spine model's split so
    its test scans stay test scans."""
    with open(os.path.join(root, "CTs-drr", "splits.json")) as f:
        old = {n: sp for sp, names in json.load(f).items() for n in names}
    out = {s: old.get(f"{s}_{sub}_proc.pickle") for s, sub, _, _ in scans}
    missing = [s for s, v in out.items() if v is None]
    if missing:
        raise ValueError(f"{len(missing)} scans not in the original split, e.g. {missing[:3]}")
    return out


def process(scan, sub, vp, lp, split, a, angles, device):
    rec = dict(scan=scan, source=sub, split=split, crops=[])
    v, zooms = load_ras(vp)
    rec["zooms"] = [round(float(z), 4) for z in zooms]
    if zooms[2] > a.max_slice_mm:
        return dict(rec, skipped=f"slices {zooms[2]:.1f} mm")
    if v.shape[2] * zooms[2] < a.roi * a.spacing:
        return dict(rec, skipped=f"z extent {v.shape[2] * zooms[2]:.0f} mm")
    lab = load_ras(lp, label=True)
    if lab.shape != v.shape:
        return dict(rec, skipped="label shape mismatch")
    np.clip(v, AIR, 3071.0, out=v)                       # drop out-of-FOV sentinels
    filled, pad = fill_fov_padding(v)
    rec["pad_frac"] = float(pad.mean())
    if rec["pad_frac"] > 0.01:                           # a real 0-HU shell, not stray voxels
        v = filled
    v, removed = remove_support(v, air=AIR)              # CT table
    rec["removed_frac"] = float(removed.mean())

    vol = to_lattice(v, zooms, a.spacing, device)
    mask = to_lattice(lab, zooms, a.spacing, device, nearest=True).to(torch.uint8)
    del v, lab, filled, pad, removed
    stride = a.stride if split == "train" else a.eval_stride
    n, sp = a.roi, a.spacing
    tlo, thi, rlo, rhi = a.hu_min, a.hu_max, a.render_hu_min, a.render_hu_max
    for c in crop_centres(mask, n, int(round(stride / sp)), int(round(a.overhang / sp))):
        name = f"{scan}__z{int(round(c[2] * sp)):04d}"
        roi = take(vol, c, (n, n, n), AIR)
        m = take(mask, c, (n, n, n), 0)
        box = take(vol, c, (a.box_xy, a.box_xy, a.box_z), AIR, replicate_z=True)
        density = ((box.clamp(rlo, rhi) - rlo) / (rhi - rlo)).permute(2, 1, 0)   # (D,H,W)
        projs, raw_lo, raw_hi = render_views(density, sp, angles, a.sdd, a.sid, a.det, a.delx, device)
        target = ((roi.clamp(tlo, thi) - tlo) / (thi - tlo) * 2 - 1).permute(2, 1, 0)[None]
        image = target.cpu().numpy().astype(np.float16)
        geom = dict(sdd=a.sdd, sid=a.sid, det=a.det, delx=a.delx, angles=angles, vol_spacing=sp,
                    hu_window=(tlo, thi), render_hu_window=(rlo, rhi),
                    render_box=(a.box_z, a.box_xy, a.box_xy), roi_centre_xyz=c,
                    target_pipeline="resample raw HU (anti-aliased) to the lattice, crop, window")
        data = {"image": image, "mask": m.permute(2, 1, 0).cpu().numpy(),
                "projections": projs.astype(np.float16), "proj_raw_range": (raw_lo, raw_hi),
                "angles": np.array(angles, np.float32), "name": name, "geometry": geom}
        path = os.path.join(a.out, f"{name}.pickle")
        with open(path + ".tmp", "wb") as f:
            pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)
        inside = roi[m > 0]
        rec["crops"].append(dict(
            name=f"{name}.pickle", centre=c,
            hash=hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()[:16],
            mask_hu=float(inside.mean()), mask_frac=float((m > 0).float().mean()),
            tissue_frac=float((roi > tlo).float().mean()), vertebrae=torch.unique(m[m > 0]).tolist()))
    if not rec["crops"]:
        rec["skipped"] = "no ROI with enough labelled spine"
    return rec


def finalize(a, scans):
    recs, missing = [], []
    for scan, *_ in scans:
        p = os.path.join(a.out, "_meta", f"{scan}.json")
        if not os.path.exists(p):
            missing.append(scan)
            continue
        with open(p) as f:
            recs.append(json.load(f))
    if missing:
        sys.exit(f"{len(missing)} scans not rendered yet, e.g. {missing[:3]}")
    splits = {k: [] for k in ("train", "val", "test")}
    labels, why = {}, {}
    for r in recs:
        if "skipped" in r:
            why[r["skipped"].split(" ")[0]] = why.get(r["skipped"].split(" ")[0], 0) + 1
            continue
        for c in r["crops"]:
            if not os.path.exists(os.path.join(a.out, c["name"])):
                sys.exit(f"{c['name']} is in _meta but not on disk")
            splits[r["split"]].append(c["name"])
            labels[c["name"]] = dict(split=r["split"], patient=r["scan"], healthy=True,
                                     tags=[r["source"]], hash=c["hash"])
    dump = lambda name, obj, **kw: json.dump(obj, open(os.path.join(a.out, name), "w"), **kw)
    dump("splits.json", {k: sorted(v) for k, v in splits.items()}, indent=1)
    dump("labels.json", labels)
    dump("eval_manifest.json", dict(kind="spine", splits=["val", "test"], entries={
        n: e for n, e in labels.items() if e["split"] in ("val", "test")}), indent=1)
    used = [r for r in recs if "skipped" not in r]
    for k in splits:
        print(f"  {k}: {len(splits[k])} ROIs from {sum(r['split'] == k for r in used)} scans")
    print(f"  skipped {len(recs) - len(used)} scans: {why}")
    hu = np.array([c["mask_hu"] for r in used for c in r["crops"]])
    print(f"  HU inside the vertebra masks: median {np.median(hu):.0f}, "
          f"{(hu < 100).sum()} ROIs below 100 (mask/volume misalignment if many)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--finalize", action="store_true", help="merge _meta into splits/labels/manifest")
    ap.add_argument("--limit", type=int, default=0, help="0 = all scans")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--roi", type=int, default=128, help="ROI voxels per side")
    ap.add_argument("--spacing", type=float, default=1.5, help="lattice mm (latent = 2x)")
    ap.add_argument("--stride", type=float, default=32.0, help="mm between train ROIs along z")
    ap.add_argument("--eval-stride", type=float, default=96.0, help="mm between val/test ROIs")
    ap.add_argument("--overhang", type=float, default=32.0, help="mm an ROI may pass the labelled range")
    ap.add_argument("--max-slice-mm", type=float, default=2.5, help="skip scans with thicker slices")
    ap.add_argument("--box-xy", type=int, default=432, help="render box voxels in-plane (whole body)")
    ap.add_argument("--box-z", type=int, default=256, help="render box voxels along z")
    ap.add_argument("--hu-min", type=float, default=-300.0, help="TARGET window low (HU)")
    ap.add_argument("--hu-max", type=float, default=1000.0, help="TARGET window high (HU)")
    ap.add_argument("--render-hu-min", type=float, default=-300.0)
    ap.add_argument("--render-hu-max", type=float, default=1000.0)
    ap.add_argument("--num-views", type=int, default=5)
    ap.add_argument("--total-deg", type=float, default=120.0)
    ap.add_argument("--start-deg", type=float, default=0.0)
    ap.add_argument("--endpoint", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sdd", type=float, default=1200.0)
    ap.add_argument("--sid", type=float, default=700.0)
    ap.add_argument("--det", type=int, default=256)
    ap.add_argument("--delx", type=float, default=2.0)
    a = ap.parse_args()
    assert (a.box_xy - a.roi) % 2 == 0 and (a.box_z - a.roi) % 2 == 0, "box and ROI must share a centre"

    scans = scan_list(a.root)
    split_of = scan_splits(a.root, scans)
    if a.limit:
        scans = scans[::max(1, len(scans) // a.limit)][:a.limit]   # spread over the sources
    if a.finalize:
        return finalize(a, scans)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    angles = view_angles(a.num_views, a.total_deg, a.start_deg, a.endpoint)
    os.makedirs(os.path.join(a.out, "_meta"), exist_ok=True)
    mine = scans[a.shard::a.nshards]
    print(f"[spine] shard {a.shard}/{a.nshards}: {len(mine)} scans -> {a.out}  angles(deg)="
          f"{[round(np.rad2deg(x), 1) for x in angles]}", flush=True)
    for i, (scan, sub, vp, lp) in enumerate(mine):
        meta = os.path.join(a.out, "_meta", f"{scan}.json")
        if os.path.exists(meta):                          # resumable per scan
            continue
        rec = process(scan, sub, vp, lp, split_of[scan], a, angles, device)
        with open(meta + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(meta + ".tmp", meta)
        print(f"  {i + 1}/{len(mine)}  {scan}  [{rec['split']}]  "
              + (f"SKIP {rec['skipped']}" if "skipped" in rec else
                 f"{len(rec['crops'])} ROIs, mask HU {np.mean([c['mask_hu'] for c in rec['crops']]):.0f}, "
                 f"table removed {100 * rec['removed_frac']:.2f}%"), flush=True)
    print(f"[spine] shard {a.shard}/{a.nshards} done.")


if __name__ == "__main__":
    main()
