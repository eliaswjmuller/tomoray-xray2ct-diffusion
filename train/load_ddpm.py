"""Builds the conditional DDPM from the config; standalone loader (no Trainer / accelerate) for the eval scripts."""
import os

import torch

from ddpm.diffusion import Unet3D, GaussianDiffusion
from features_fusion.fusion import Fusion


def build_ddpm(cfg):
    """Fusion encoder and latent diffusion model of config/model/ddpm.yaml -> (diffusion, fusion)."""
    m, fz = cfg.model, cfg.model.fusion
    fusion = Fusion(
        volume_shape=(m.diffusion_depth_size, m.diffusion_img_size, m.diffusion_img_size),
        vol_spacing=fz.vol_spacing, n_features=fz.n_features,
        num_views=fz.num_views, total_deg=fz.total_deg, start_deg=fz.start_deg, endpoint=fz.endpoint,
        sdd=fz.sdd, sid=fz.sid, det_h=fz.det, det_w=fz.det, delx=fz.delx,
        supersample=fz.supersample, render_spacing=fz.render_spacing)
    unet = Unet3D(dim=m.dim, dim_mults=m.dim_mults, channels=m.diffusion_num_channels,
                  cond_channels=fusion.out_channels)
    diffusion = GaussianDiffusion(
        unet, vqgan_ckpt=m.vqgan_ckpt, image_size=m.diffusion_img_size,
        num_frames=m.diffusion_depth_size, channels=m.diffusion_num_channels,
        timesteps=m.timesteps, latent_mean=m.latent_mean, latent_std=m.latent_std)
    return diffusion, fusion


def load_ddpm(cfg, milestone, device):
    """EMA pair of sample-{milestone}.pt -> (diffusion, fusion, step)."""
    diffusion, fusion = (m.to(device).eval() for m in build_ddpm(cfg))
    ck = os.path.join(cfg.model.results_folder, "checkpoints", f"sample-{milestone}.pt")
    d = torch.load(ck, map_location=device, weights_only=False)
    diffusion.load_state_dict(d["ema"])
    fusion.load_state_dict(d["ema_fusion"])
    print(f"loaded {ck}  step={d['step']}", flush=True)
    return diffusion, fusion, d["step"]
