"""Cone-beam geometry shared by the DRR renderer and Fusion back-projection.

Rotation about world z = the volume's first spatial axis (d); h->y, w->x.
"""
import numpy as np
import torch


def view_angles(num_views, total_deg, start_deg, endpoint):
    a = np.linspace(0.0, np.deg2rad(total_deg), num_views, endpoint=endpoint)
    return [float(x + np.deg2rad(start_deg)) for x in a]


class ConeBeamGeometry:
    def __init__(self, angles, sdd, sid, det_h, det_w, delx):
        self.angles = list(angles)
        self.sdd, self.sid = float(sdd), float(sid)
        self.det_h, self.det_w = int(det_h), int(det_w)
        self.delx = float(delx)
        self._src = None   # (V,3)
        self._tgt = None   # (V,det_h,det_w,3)
        self._dev = None

    def _ensure(self, device):
        if self._src is not None and self._dev == device:
            return
        from diffdrr.drr import DRR
        from diffdrr.data import read, ScalarImage
        from diffdrr.pose import convert
        # source/target do not depend on the volume: dummy subject
        subj = read(ScalarImage(tensor=torch.ones(1, 2, 2, 2), affine=torch.eye(4)),
                    orientation="AP", center_volume=True)
        drr = DRR(subj, sdd=self.sdd, height=self.det_h, width=self.det_w,
                  delx=self.delx, dely=self.delx).to(device)
        S, T = [], []
        for ang in self.angles:
            rot = torch.tensor([[ang, 0.0, 0.0]], device=device)
            trans = torch.tensor([[0.0, self.sid, 0.0]], device=device)
            pose = convert(rot, trans, parameterization="euler_angles", convention="ZYX")
            source, target = drr.detector(pose, None)
            S.append(source.reshape(3))
            T.append(target.reshape(self.det_h, self.det_w, 3))
        self._src = torch.stack(S)
        self._tgt = torch.stack(T)
        self._dev = device

    @torch.no_grad()
    def sampling_grid(self, vol_shape, vol_spacing, device, offset_mm):
        """(V, D, H, W, 2) normalized (col,row) grids for F.grid_sample; isotropic spacing and offset in mm."""
        self._ensure(device)
        D, H, W = vol_shape
        od, oh, ow = offset_mm
        dz = (torch.arange(D, device=device).float() - (D - 1) / 2) * vol_spacing + od  # -> world z (rot axis)
        hy = (torch.arange(H, device=device).float() - (H - 1) / 2) * vol_spacing + oh  # -> world y
        wx = (torch.arange(W, device=device).float() - (W - 1) / 2) * vol_spacing + ow  # -> world x
        Z, Y, X = torch.meshgrid(dz, hy, wx, indexing="ij")
        P = torch.stack([X, Y, Z], dim=-1)  # world xyz, (D,H,W,3)
        grids = []
        for v in range(len(self.angles)):
            S = self._src[v]
            T = self._tgt[v]
            O = T[0, 0]
            eu = T[0, -1] - T[0, 0]
            ev = T[-1, 0] - T[0, 0]
            Lu, Lv = eu.norm(), ev.norm()
            uh, vh = eu / Lu, ev / Lv
            n = torch.cross(uh, vh, dim=0)
            d = P - S
            t = ((O - S) @ n) / (d @ n)
            Q = S + t[..., None] * d
            rel = Q - O
            a = (rel @ uh) / Lu
            b = (rel @ vh) / Lv
            grids.append(torch.stack([2 * a - 1, 2 * b - 1], dim=-1))
        return torch.stack(grids)  # (V,D,H,W,2)
