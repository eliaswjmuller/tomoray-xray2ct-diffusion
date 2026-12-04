"""Reconstruction metrics in HU: over voxels with ground-truth HU in a band, regress
gen = a * real + b and report slope a, bias b, residual sigma and MAE.
Plus global PSNR / SSIM / LPIPS over the whole [-1,1] volume.
"""
import numpy as np
import torch
import torch.nn.functional as F

BRAIN_LO, BRAIN_HI = 0.0, 80.0      # parenchyma, CSF and acute blood
CORE_LO, CORE_HI = 20.0, 40.0       # GM/WM
GM_WM_CONTRAST = 15.0               # HU


def to_hu(v, win_lo, win_hi):
    """[-1,1] -> HU for the window the volume was scaled with."""
    return (np.asarray(v) + 1.0) / 2.0 * (win_hi - win_lo) + win_lo


def band_stats(real_hu, gen_hu, lo=BRAIN_LO, hi=BRAIN_HI, *, win):
    """Regression decomposition over voxels with ground-truth HU in [lo, hi], without those saturated at the edges of `win`."""
    real_hu = np.asarray(real_hu, np.float64)
    gen_hu = np.asarray(gen_hu, np.float64)
    tol = 1e-3 * (win[1] - win[0])
    m = (real_hu >= lo) & (real_hu <= hi) & (real_hu > win[0] + tol) & (real_hu < win[1] - tol)
    n = int(m.sum())
    if n < 100:
        return dict(n=n, frac=float(m.mean()), mae=np.nan, slope=np.nan,
                    bias=np.nan, resid=np.nan)
    r, g = real_hu[m], gen_hu[m]
    slope = float(np.cov(r, g)[0, 1] / float(np.var(r)))
    bias = float(g.mean() - slope * r.mean())
    resid = float(np.std(g - (slope * r + bias)))
    return dict(n=n, frac=float(m.mean()), mae=float(np.abs(g - r).mean()),
                slope=slope, bias=bias, resid=resid)


def hu_profile(real_hu, gen_hu, edges=(-1000, -300, -100, 0, 20, 40, 60, 80, 100,
                                       150, 300, 700, 3000)):
    """MAE per ground-truth HU bin."""
    real_hu = np.asarray(real_hu); gen_hu = np.asarray(gen_hu)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (real_hu >= lo) & (real_hu < hi)
        out.append((lo, hi, int(m.sum()), float(m.mean()),
                    float(np.abs(gen_hu[m] - real_hu[m]).mean()) if m.sum() else np.nan))
    return out


def format_band(tag, s):
    return (f"{tag:<10} MAE={s['mae']:6.2f}HU  a={s['slope']:5.3f}  "
            f"b={s['bias']:+7.2f}HU  sigma={s['resid']:6.2f}HU  "
            f"({100*s['frac']:.1f}% vox)")


def _unit(x):
    return ((x + 1) / 2).clamp(0, 1)                 # fixed [-1,1] -> [0,1], no per-volume min-max


def psnr_3d(gen, real):
    """Global PSNR in dB of (B,1,D,H,W) tensors in [-1,1]."""
    mse = torch.mean((_unit(gen) - _unit(real)) ** 2)
    return (20 * torch.log10(1.0 / torch.sqrt(mse))).item()


def ssim_3d(gen, real):
    """Global SSIM of (B,1,D,H,W) tensors in [-1,1], 11^3 window, no padding."""
    a, b = _unit(gen), _unit(real)
    g = torch.Tensor([np.exp(-(x - 5) ** 2 / float(2 * 1.5 ** 2)) for x in range(11)])
    g = (g / g.sum()).unsqueeze(1)
    # in-plane Gaussian, uniform over depth, sums to 1
    w = (g.mm(g.t()) / 11).expand(1, 1, 11, 11, 11).contiguous().to(a.device)
    mu1, mu2 = F.conv3d(a, w), F.conv3d(b, w)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    v1 = 2.0 * (F.conv3d(a * b, w) - mu1_mu2) + 0.03 ** 2
    v2 = (F.conv3d(a * a, w) - mu1_sq) + (F.conv3d(b * b, w) - mu2_sq) + 0.03 ** 2
    return (((2 * mu1_mu2 + 0.01 ** 2) * v1) / ((mu1_sq + mu2_sq + 0.01 ** 2) * v2)).mean().item()


@torch.no_grad()
def lpips_3d(net, gen, real):
    """Mean LPIPS over the axial slices of (1,1,D,H,W) tensors in [-1,1]; net = lpips.LPIPS(net='vgg')."""
    a, b = _unit(gen) * 2 - 1, _unit(real) * 2 - 1
    total = 0.0
    for i in range(a.shape[2]):
        total += net(a[:, :, i], b[:, :, i])
    return (total / a.shape[2]).item()
