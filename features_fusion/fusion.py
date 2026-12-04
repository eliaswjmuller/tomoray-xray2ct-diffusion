import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import Unet2d
from .cone_geometry import ConeBeamGeometry, view_angles


class Fusion(nn.Module):
    """Back-projects per-view 2D U-Net features into the latent volume (D, H, W) along cone-beam rays."""

    def __init__(self, volume_shape, vol_spacing, n_features, sdd, sid, det_h, det_w, delx, render_spacing,
                 num_views=5, total_deg=120.0, start_deg=0.0, endpoint=True, supersample=1):
        super().__init__()
        # diffDRR draws CT voxel i over [i, i+1]: half a voxel off
        self.register_buffer("render_offset_mm", torch.tensor(float(render_spacing) / 2))
        self.supersample = int(supersample)
        self.out_channels = n_features * num_views
        self.volume_shape = tuple(volume_shape)
        self.vol_spacing = vol_spacing
        self.geom = ConeBeamGeometry(
            view_angles(num_views, total_deg, start_deg, endpoint),
            sdd=sdd, sid=sid, det_h=det_h, det_w=det_w, delx=delx,
        )
        self.unet = Unet2d(n_channels=1, n_classes=n_features)
        self._grid = None  # (S, V, D, H, W, 2), S = supersample^3, cached per device

    def _get_grid(self, device):
        if self._grid is None or self._grid.device != device:
            n = self.supersample
            sp = self.vol_spacing
            frac = [(k + 0.5) / n - 0.5 for k in range(n)]      # sub-voxel centres
            o = self.render_offset_mm.item()
            self._grid = torch.stack([
                self.geom.sampling_grid(self.volume_shape, sp, device,
                                        offset_mm=(o + a * sp, o + b * sp, o + c * sp))
                for a in frac for b in frac for c in frac])
        return self._grid

    def project_and_fuse(self, features):
        """(B, V, C, h, w) view features -> (B, V*C, D, H, W), views concatenated."""
        B, V, C, h, w = features.shape
        D, H, W = self.volume_shape
        grids = self._get_grid(features.device)         # (S, V, D, H, W, 2)
        feats = features.reshape(B * V, C, h, w)
        sampled = 0
        for grid in grids:                               # loop keeps memory at one sample set
            g = grid.unsqueeze(0).expand(B, -1, -1, -1, -1, -1).reshape(B * V, D * H * W, 1, 2)
            sampled = sampled + F.grid_sample(feats, g, align_corners=True, padding_mode="zeros")
        return (sampled / len(grids)).reshape(B, V * C, D, H, W)

    def forward(self, x_rays):
        """x_rays: (B, V, 1, Hd, Wd); always fp32, also inside the training autocast."""
        with torch.autocast(x_rays.device.type, enabled=False):
            B, V, C, Hd, Wd = x_rays.shape
            f2d = self.unet(x_rays.float().reshape(B * V, C, Hd, Wd))
            return self.project_and_fuse(f2d.reshape(B, V, f2d.shape[1], Hd, Wd))
