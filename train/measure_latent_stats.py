"""Measure the per-channel latent_mean / latent_std of an autoencoder checkpoint, for config/model/ddpm.yaml.

  python train/measure_latent_stats.py +n_vols=48 [model.vqgan_ckpt=/path/to.ckpt]
"""
import os
import sys

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vq_gan_3d.model.vqgan import VQGAN
from get_ddpm_dataset import get_dataset, get_hu_window, indices_by_source


@hydra.main(version_base=None, config_path="../config", config_name="base_cfg")
def run(cfg: DictConfig):
    n_vols = int(cfg.get("n_vols", 48))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vq = VQGAN.load_from_checkpoint(cfg.model.vqgan_ckpt, weights_only=False).eval().to(device)
    win = get_hu_window(cfg)
    train_ds, _, _ = get_dataset(cfg)

    # spread over cohorts in proportion to their size
    by_src = indices_by_source(train_ds)
    picks = []
    for src, idx in by_src.items():
        k = max(1, round(n_vols * len(idx) / len(train_ds)))
        picks += [idx[t] for t in np.linspace(0, len(idx) - 1, min(k, len(idx))).astype(int)]
    print(f"vqgan     : {cfg.model.vqgan_ckpt}")
    print(f"hu window : {win}")
    print(f"volumes   : {len(picks)} over " + ", ".join(f"{k}={len(v)}" for k, v in by_src.items()))

    # per-channel mean / variance, merged volume by volume
    n, mean, m2 = 0, 0.0, 0.0
    for i in picks:
        x = train_ds[int(i)]["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            h = vq.encode(x)
        hc = h[0].float().flatten(1).cpu().numpy().astype(np.float64)    # (C, D*H*W)
        delta = hc.mean(1) - mean
        tot = n + hc.shape[1]
        mean = mean + delta * hc.shape[1] / tot
        m2 = m2 + hc.var(1) * hc.shape[1] + delta ** 2 * n * hc.shape[1] / tot
        n = tot

    std = np.sqrt(m2 / n)
    for k, (m, sd) in enumerate(zip(mean, std)):
        print(f"  ch{k}: mean {m:+.4f}  std {sd:.4f}")
    print(f"  latent_mean: [{', '.join(f'{m:.4f}' for m in mean)}]")
    print(f"  latent_std:  [{', '.join(f'{sd:.4f}' for sd in std)}]")


if __name__ == "__main__":
    run()
