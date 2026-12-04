"""Does Fusion sample each latent voxel where diffDRR projects it?

Renders single latent-voxel markers through the real DRR renderer and compares each
blob's centroid with Fusion's sampling grid. Run after touching the geometry, the
renderer or the diffDRR version. ~10 s.

python evaluation/check_fusion_alignment.py [brain|spine]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generate_drr_brain import render_views
from features_fusion.cone_geometry import view_angles
from features_fusion.fusion import Fusion

# box: render volume the target sits centred in (spine casts through the whole body)
PRESETS = {
    "brain": dict(ct_mm=2.0, shape=(96, 128, 128), box=(96, 128, 128), sdd=1000.0, sid=500.0, delx=3.0),
    "spine": dict(ct_mm=1.5, shape=(128, 128, 128), box=(256, 432, 432), sdd=1200.0, sid=700.0, delx=2.0),
}
P = PRESETS[sys.argv[1] if len(sys.argv) > 1 else "brain"]
DET, CT_MM = 256, P["ct_mm"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
angles = view_angles(5, 120.0, 0.0, True)
latent = tuple(s // 2 for s in P["shape"])
grid = Fusion(volume_shape=latent, vol_spacing=2 * CT_MM, n_features=1, det_h=DET, det_w=DET,
              sdd=P["sdd"], sid=P["sid"], delx=P["delx"],
              render_spacing=CT_MM)._get_grid("cpu")[0]               # (V, D, H, W, 2)
off = [(b - s) // 2 for b, s in zip(P["box"], P["shape"])]

errs = []
for d, h, w in [(24, 32, 32), (10, 20, 45), (30, 50, 12), (40, 10, 55), (5, 60, 30)]:
    vol = torch.zeros(*P["box"])
    z, y, x = off[0] + 2 * d, off[1] + 2 * h, off[2] + 2 * w
    vol[z:z + 2, y:y + 2, x:x + 2] = 1.0                              # exactly latent voxel (d,h,w)
    projs, _, _ = render_views(vol, CT_MM, angles, P["sdd"], P["sid"], DET, P["delx"], dev)
    for v, p in enumerate(projs):
        r, c = np.nonzero(p > 0.1 * p.max())
        wt = p[r, c]
        gx, gy = grid[v, d, h, w].tolist()
        errs.append(((gy + 1) / 2 * (DET - 1) - (r * wt).sum() / wt.sum(),
                     (gx + 1) / 2 * (DET - 1) - (c * wt).sum() / wt.sum()))
e = np.abs(np.array(errs))
print(f"Fusion vs rendered centroid, 5 markers x {len(angles)} views: mean |row| {e[:, 0].mean():.2f} px, "
      f"|col| {e[:, 1].mean():.2f} px, max {e.max():.2f} px")
if e.mean() > 0.3:
    sys.exit("MISALIGNED: back-projection does not land where the renderer draws")
print("aligned (a 2-voxel blob's centroid is good to ~0.1-0.3 px)")
