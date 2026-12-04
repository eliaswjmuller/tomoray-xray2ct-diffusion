import copy
import math
import os
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from einops_exts import rearrange_many
from PIL import Image
from rotary_embedding_torch import RotaryEmbedding
from torch import nn, einsum
from torch.amp import autocast
from torch.optim import Adam
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from vq_gan_3d.model.vqgan import VQGAN
from evaluation.dpm_solver_pytorch import NoiseScheduleVP, DPM_Solver


def exists(x):
    return x is not None


def cycle(dl):
    while True:
        for data in dl:
            yield data


def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device=device, dtype=torch.bool)
    return torch.zeros(shape, device=device).float().uniform_(0, 1) < prob


class RelativePositionBias(nn.Module):
    def __init__(
        self,
        heads=8,
        num_buckets=32,
        max_distance=128
    ):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.relative_attention_bias = nn.Embedding(num_buckets, heads)

    @staticmethod
    def _relative_position_bucket(relative_position, num_buckets=32, max_distance=128):
        ret = 0
        n = -relative_position

        num_buckets //= 2
        ret += (n < 0).long() * num_buckets
        n = torch.abs(n)

        max_exact = num_buckets // 2
        is_small = n < max_exact

        val_if_large = max_exact + (
            torch.log(n.float() / max_exact) / math.log(max_distance /
                                                        max_exact) * (num_buckets - max_exact)
        ).long()
        val_if_large = torch.min(
            val_if_large, torch.full_like(val_if_large, num_buckets - 1))

        ret += torch.where(is_small, n, val_if_large)
        return ret

    def forward(self, n, device):
        q_pos = torch.arange(n, dtype=torch.long, device=device)
        k_pos = torch.arange(n, dtype=torch.long, device=device)
        rel_pos = rearrange(k_pos, 'j -> 1 j') - rearrange(q_pos, 'i -> i 1')
        rp_bucket = self._relative_position_bucket(
            rel_pos, num_buckets=self.num_buckets, max_distance=self.max_distance)
        values = self.relative_attention_bias(rp_bucket)
        return rearrange(values, 'i j h -> h i j')


def ema_update(ema_model, model, beta):
    for p, p_ema in zip(model.parameters(), ema_model.parameters()):
        p_ema.data = p_ema.data * beta + (1 - beta) * p.data


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def Upsample(dim):
    return nn.ConvTranspose3d(dim, dim, 4, 2, 1)


def Downsample(dim):
    return nn.Conv3d(dim, dim, 4, 2, 1)


def zero_module(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1, 1))

    def forward(self, x):
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) / (var + self.eps).sqrt() * self.gamma


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x, **kwargs):
        x = self.norm(x)
        return self.fn(x, **kwargs)


class Block(nn.Module):
    """3x3x3 conv + group norm + (time scale/shift) + SiLU"""

    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = nn.Conv3d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv3d(
            dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1 1')
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)

        h = self.block2(h)
        return h + self.res_conv(x)


class CondPyramid(nn.Module):
    """Fused X-ray volume into every U-Net resolution, zero-init projections."""

    def __init__(self, cond_channels, hidden, level_dims, mid_dim, groups=8):
        super().__init__()
        act = lambda: nn.Sequential(nn.GroupNorm(groups, hidden), nn.SiLU())
        self.stem = nn.Sequential(nn.Conv3d(cond_channels, hidden, 1), act(),
                                  nn.Conv3d(hidden, hidden, 3, padding=1), act())
        self.downs = nn.ModuleList([nn.Sequential(nn.Conv3d(hidden, hidden, 3, stride=2, padding=1), act())
                                    for _ in level_dims[1:]])
        self.proj = nn.ModuleList([zero_module(nn.Conv3d(hidden, d, 1)) for d in level_dims])
        self.proj_mid = zero_module(nn.Conv3d(hidden, mid_dim, 1))

    def forward(self, cond):
        c = self.stem(cond)
        out = [self.proj[0](c)]
        for down, proj in zip(self.downs, self.proj[1:]):
            c = down(c)
            out.append(proj(c))
        return out, self.proj_mid(c)        # per down-level, bottleneck


class SpatialLinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, f, h, w = x.shape
        x = rearrange(x, 'b c f h w -> (b f) c h w')

        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = rearrange_many(
            qkv, 'b (h c) x y -> b h c (x y)', h=self.heads)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (x y) -> b (h c) x y',
                        h=self.heads, x=h, y=w)
        out = self.to_out(out)
        return rearrange(out, '(b f) c h w -> b c f h w', b=b)


class EinopsToAndFrom(nn.Module):
    def __init__(self, from_einops, to_einops, fn):
        super().__init__()
        self.from_einops = from_einops
        self.to_einops = to_einops
        self.fn = fn

    def forward(self, x, **kwargs):
        shape = x.shape
        reconstitute_kwargs = dict(
            tuple(zip(self.from_einops.split(' '), shape)))
        x = rearrange(x, f'{self.from_einops} -> {self.to_einops}')
        x = self.fn(x, **kwargs)
        x = rearrange(
            x, f'{self.to_einops} -> {self.from_einops}', **reconstitute_kwargs)
        return x


class Attention(nn.Module):
    def __init__(
            self,
            dim,
            heads=4,
            dim_head=32,
            rotary_emb=None
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.rotary_emb = rotary_emb
        self.to_qkv = nn.Linear(dim, hidden_dim * 3, bias=False)
        self.to_out = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x, pos_bias=None):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = rearrange_many(qkv, '... n (h d) -> ... h n d', h=self.heads)

        q = q * self.scale

        if exists(self.rotary_emb):
            q = self.rotary_emb.rotate_queries_or_keys(q)
            k = self.rotary_emb.rotate_queries_or_keys(k)

        sim = einsum('... h i d, ... h j d -> ... h i j', q, k)

        if exists(pos_bias):
            sim = sim + pos_bias

        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)

        out = einsum('... h i j, ... h j d -> ... h i d', attn, v)
        out = rearrange(out, '... h n d -> ... n (h d)')
        return self.to_out(out)


class Unet3D(nn.Module):
    """3D denoiser; the fused X-ray volume `cond` is concatenated to the input and injected at every level."""

    def __init__(
        self,
        dim,
        dim_mults,
        channels,
        cond_channels,
        attn_heads=8,
        attn_dim_head=32,
        resnet_groups=8,
    ):
        super().__init__()

        rotary_emb = RotaryEmbedding(min(32, attn_dim_head))

        def temporal_attn(dim): return EinopsToAndFrom('b c f h w', 'b (h w) f c', Attention(
            dim, heads=attn_heads, dim_head=attn_dim_head, rotary_emb=rotary_emb))

        self.time_rel_pos_bias = RelativePositionBias(
            heads=attn_heads, max_distance=32)

        self.init_conv = nn.Conv3d(channels + cond_channels, dim, (3, 7, 7), padding=(1, 3, 3))

        self.init_temporal_attn = Residual(
            PreNorm(dim, temporal_attn(dim)))

        dims = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])

        num_resolutions = len(in_out)

        block_klass = partial(ResnetBlock, groups=resnet_groups)
        block_klass_cond = partial(block_klass, time_emb_dim=time_dim)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                block_klass_cond(dim_in, dim_out),
                block_klass_cond(dim_out, dim_out),
                Residual(PreNorm(dim_out, SpatialLinearAttention(dim_out, heads=attn_heads))),
                Residual(PreNorm(dim_out, temporal_attn(dim_out))),
                Downsample(dim_out) if not is_last else nn.Identity()
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass_cond(mid_dim, mid_dim)

        # attention over the whole bottleneck volume
        self.mid_attn = Residual(PreNorm(mid_dim, EinopsToAndFrom(
            'b c f h w', 'b (f h w) c', Attention(mid_dim, heads=attn_heads))))

        self.mid_block2 = block_klass_cond(mid_dim, mid_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind >= (num_resolutions - 1)

            self.ups.append(nn.ModuleList([
                block_klass_cond(dim_out * 2, dim_in),
                block_klass_cond(dim_in, dim_in),
                Residual(PreNorm(dim_in, SpatialLinearAttention(dim_in, heads=attn_heads))),
                Residual(PreNorm(dim_in, temporal_attn(dim_in))),
                Upsample(dim_in) if not is_last else nn.Identity()
            ]))

        self.cond_pyramid = CondPyramid(
            cond_channels, dim, [d for d, _ in in_out], mid_dim, groups=resnet_groups)

        self.final_conv = nn.Sequential(
            block_klass(dim * 2, dim),
            nn.Conv3d(dim, channels, 1)
        )

    def forward_with_cond_scale(self, x, time, cond, cond_scale):
        """Classifier-free guidance: null + cond_scale * (conditional - null)."""
        logits = self.forward(x, time, cond, cond_drop_prob=0.)
        if cond_scale == 1:
            return logits

        null_logits = self.forward(x, time, cond, cond_drop_prob=1.)

        return null_logits + (logits - null_logits) * cond_scale

    def forward(self, x, time, cond, cond_drop_prob=0.):
        batch, device = x.shape[0], x.device

        biases = {}
        def pos_bias(n):        # depth shrinks per level
            if n not in biases:
                biases[n] = self.time_rel_pos_bias(n, device=device)
            return biases[n]

        # null condition = zeroed fused volume
        if cond_drop_prob > 0:
            mask = prob_mask_like((batch,), cond_drop_prob, device=device)
            mask = rearrange(mask, 'b -> b 1 1 1 1')
            cond = cond * (1 - mask.float())

        inject, inject_mid = self.cond_pyramid(cond)

        x = torch.cat([x, cond], dim=1)

        x = self.init_conv(x)
        r = x.clone()

        x = self.init_temporal_attn(x, pos_bias=pos_bias(x.shape[2]))

        t = self.time_mlp(time)

        h = []

        for ind, (block1, block2, spatial_attn, temporal_attn, downsample) in enumerate(self.downs):
            x = x + inject[ind]
            x = block1(x, t)
            x = block2(x, t)
            x = spatial_attn(x)
            x = temporal_attn(x, pos_bias=pos_bias(x.shape[2]))
            h.append(x)
            x = downsample(x)

        x = x + inject_mid
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        for block1, block2, spatial_attn, temporal_attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = spatial_attn(x)
            x = temporal_attn(x, pos_bias=pos_bias(x.shape[2]))
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        return self.final_conv(x)


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def cosine_beta_schedule(timesteps, s=0.008):
    """cosine schedule, https://openreview.net/forum?id=-NEXDKk8gZ"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(
        ((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.9999)


class GaussianDiffusion(nn.Module):
    """Noise-prediction DDPM (L2) on the standardised latent of the frozen autoencoder."""

    def __init__(
        self,
        denoise_fn,
        *,
        vqgan_ckpt,
        image_size,
        num_frames,
        channels,
        timesteps,
        latent_mean,
        latent_std,
    ):
        super().__init__()

        self.channels = channels
        self.image_size = image_size
        self.num_frames = num_frames
        self.denoise_fn = denoise_fn

        # per latent channel; must match vqgan_ckpt
        self.latent_mean = [float(v) for v in latent_mean]
        self.latent_std = [float(v) for v in latent_std]

        self.vqgan = VQGAN.load_from_checkpoint(vqgan_ckpt, weights_only=False)
        self.vqgan.eval().requires_grad_(False)

        betas = cosine_beta_schedule(timesteps)

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)

        self.num_timesteps = timesteps

        def register_buffer(name, val): return self.register_buffer(
            name, val.to(torch.float32))

        # only betas and the two sqrt_* q(x_t | x_0) buffers are read; the rest are checkpoint keys
        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod',
                        torch.sqrt(1. - alphas_cumprod))
        register_buffer('log_one_minus_alphas_cumprod',
                        torch.log(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod',
                        torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod',
                        torch.sqrt(1. / alphas_cumprod - 1))

        posterior_variance = betas * \
            (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        register_buffer('posterior_variance', posterior_variance)
        register_buffer('posterior_log_variance_clipped',
                        torch.log(posterior_variance.clamp(min=1e-20)))
        register_buffer('posterior_mean_coef1', betas *
                        torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev)
                        * torch.sqrt(alphas) / (1. - alphas_cumprod))

    def latent_stats(self, ref):
        """(mean, std) broadcastable against a (B, C, D, H, W) latent like `ref`."""
        return tuple(torch.as_tensor(v, dtype=ref.dtype, device=ref.device).reshape(1, -1, 1, 1, 1)
                     for v in (self.latent_mean, self.latent_std))

    def decode_latent(self, z):
        with torch.autocast(z.device.type, enabled=False):      # fp32
            z = z.float()
            mean, std = self.latent_stats(z)
            return self.vqgan.decode(z * std + mean)

    @torch.inference_mode()
    def sample_dpm(self, cond, cond_scale=1., batch_size=1, steps=20):
        """DPM-Solver++(2M) sample, decoded to image space; one volume per row of `cond`."""
        solver = DPM_Solver(
            lambda x, t: self.denoise_fn.forward_with_cond_scale(x, t, cond, cond_scale),
            NoiseScheduleVP(self.betas))

        x_T = torch.randn((cond.shape[0], self.channels, self.num_frames, self.image_size, self.image_size),
                          device=self.betas.device)

        return self.decode_latent(solver.sample(x_T, steps))

    def forward(self, x, cond, cond_drop_prob=0.):
        """Training loss; x: raw CT [B, 1, D, H, W], cond: fused X-ray volume."""
        # fp32: the latent is the diffusion target
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            x = self.vqgan.encode(x.float())
            mean, std = self.latent_stats(x)
            x = (x - mean) / std

        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=x.device).long()
        noise = torch.randn_like(x)

        x_noisy = (
            extract(self.sqrt_alphas_cumprod, t, x.shape) * x +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape) * noise
        )

        return F.mse_loss(noise, self.denoise_fn(x_noisy, t, cond, cond_drop_prob=cond_drop_prob))


class Trainer:
    def __init__(
        self,
        diffusion_model,
        fusion_model,
        accelerator,
        dataset,
        val_dataset,
        *,
        train_sample_weights,
        cond_scale,
        ema_decay,
        train_batch_size,
        train_lr,
        train_num_steps,
        gradient_accumulate_every,
        max_grad_norm,
        save_and_sample_every,
        results_folder,
        num_workers,
        step_start_ema=2000,
        update_ema_every=10,
    ):
        self.accelerator = accelerator
        self.is_main = accelerator.is_main_process
        self.device = accelerator.device

        self.model = diffusion_model
        self.fusion_model = fusion_model

        # the Fusion encoder gets the same EMA as the denoiser
        self.ema_decay = ema_decay
        self.ema_model = copy.deepcopy(self.model).to(self.device)
        self.ema_fusion = copy.deepcopy(self.fusion_model).to(self.device)

        self.update_ema_every = update_ema_every
        self.step_start_ema = step_start_ema
        self.save_and_sample_every = save_and_sample_every

        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps
        self.max_grad_norm = max_grad_norm

        self.cond_scale = cond_scale

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True, parents=True)

        if self.is_main:
            log_dir = os.path.join(results_folder, 'logs')
            self.writer = SummaryWriter(log_dir=log_dir)
            print(f"Logs saved in {log_dir}")
            print(f'found {len(dataset)} CTs.')

        # cohort-weighted sampling
        dl = DataLoader(
            dataset,
            batch_size=train_batch_size,
            sampler=WeightedRandomSampler(train_sample_weights, num_samples=len(dataset), replacement=True),
            pin_memory=True,
            num_workers=num_workers,
        )
        # stays unprepared: validation runs on main only
        self.val_dl = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            pin_memory=True,
            num_workers=num_workers,
        )
        self.opt = Adam(
            list(diffusion_model.parameters()) + list(fusion_model.parameters()),
            lr=train_lr
        )

        self.model, self.fusion_model, self.opt, dl = self.accelerator.prepare(
            self.model, self.fusion_model, self.opt, dl
        )
        self.dl = cycle(dl)

        self.step = 0
        self.amp = self.device.type == "cuda"     # bf16, as Accelerator(mixed_precision="bf16")

    def unwrapped(self):
        unwrap = self.accelerator.unwrap_model
        return unwrap(self.model), unwrap(self.fusion_model)

    def step_ema(self):
        model, fusion = self.unwrapped()
        if self.step < self.step_start_ema:
            self.ema_model.load_state_dict(model.state_dict())
            self.ema_fusion.load_state_dict(fusion.state_dict())
        else:
            ema_update(self.ema_model, model, self.ema_decay)
            ema_update(self.ema_fusion, fusion, self.ema_decay)

    def save(self, milestone):
        """sample-{milestone}.pt: slim EMA pair; resume.pt: full state, overwritten."""
        model, fusion = self.unwrapped()
        data = {
            'step': self.step,
            'model': model.state_dict(),
            'fusion': fusion.state_dict(),
            'ema': self.ema_model.state_dict(),
            'ema_fusion': self.ema_fusion.state_dict(),
            'opt': self.opt.state_dict(),
        }
        path_cp = os.path.join(self.results_folder, 'checkpoints')
        os.makedirs(path_cp, exist_ok=True)
        torch.save({k: data[k] for k in ('step', 'ema', 'ema_fusion')},
                   os.path.join(path_cp, f'sample-{milestone}.pt'))
        tmp = os.path.join(path_cp, 'resume.pt.tmp')
        torch.save(data, tmp)
        os.replace(tmp, os.path.join(path_cp, 'resume.pt'))   # atomic

    def load(self):
        """Resume from resume.pt."""
        path = os.path.join(self.results_folder, 'checkpoints', 'resume.pt')
        print('found checkpoint', path)
        data = torch.load(path, map_location=self.device)

        self.step = data['step']
        model, fusion = self.unwrapped()
        model.load_state_dict(data['model'])
        fusion.load_state_dict(data['fusion'])
        self.ema_model.load_state_dict(data['ema'])
        self.ema_fusion.load_state_dict(data['ema_fusion'])
        self.opt.load_state_dict(data['opt'])

    def save_fusion_maps(self, cond):
        """Channel-mean mid-slices of the fused volume, one PNG per plane."""
        out = self.results_folder / 'debug_fusion_maps'
        out.mkdir(exist_ok=True)
        f = cond.detach().cpu()
        d, h, w = (s // 2 for s in f.shape[2:])
        for name, sl in (('axial', f[:, :, d]), ('coronal', f[:, :, :, h]), ('sagittal', f[:, :, :, :, w])):
            sl = sl.mean(dim=1)
            sl = (sl - sl.min()) / (sl.max() - sl.min() + 1e-8)
            plt.figure(figsize=(50, 50))
            for i, img in enumerate(sl.numpy()):
                plt.subplot(len(sl) // 3 + 1, 3, i + 1)
                plt.imshow((img - img.min()) / (img.max() - img.min()), cmap='gray')
                plt.axis('off')
            plt.savefig(str(out / f'fusion_{name}_{self.step}.png'))
            plt.close()

    def save_comparison(self, real, fake, path):
        # fixed [0,1] window, no per-panel autoscale
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title("Real CT")
        plt.imshow(real.numpy(), cmap='gray', vmin=0.0, vmax=1.0)
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.title(f"Generated [{fake.min():.2f},{fake.max():.2f}]")
        plt.imshow(fake.numpy(), cmap='gray', vmin=0.0, vmax=1.0)
        plt.axis('off')

        plt.savefig(path)
        plt.close()

    def save_gif(self, real_vol, fake_vol, milestone, phase):
        """real_vol, fake_vol: (D, H, W); axial gif, generated | real"""
        out = self.results_folder / 'video_results' / phase
        out.mkdir(parents=True, exist_ok=True)

        def to_uint8(t):
            t = (t - t.min()) / (t.max() - t.min() + 1e-8)
            return (t * 255).astype(np.uint8)

        real, fake = to_uint8(real_vol), to_uint8(fake_vol)
        frames = [Image.fromarray(np.concatenate((fake[d], real[d]), axis=1)) for d in range(len(real))]
        frames[0].save(
            str(out / f'step_{milestone}_sample_0_1_axial.gif'),
            save_all=True, append_images=frames[1:], duration=100, loop=0
        )

    def log_sample(self, phase, xrays, real, milestone):
        """One EMA sample for `xrays`: mid-slice PNG and TensorBoard images against `real`, axial GIF."""
        gen = self.ema_model.sample_dpm(
            cond=self.ema_fusion(xrays), cond_scale=self.cond_scale, batch_size=1, steps=20)

        mid = gen.shape[2] // 2
        gen_slice = (gen[0, 0, mid].cpu() + 1) * 0.5
        real_slice = (real[0, 0, mid].cpu() + 1) * 0.5

        out = self.results_folder / f'{phase}_samples'
        out.mkdir(exist_ok=True)
        self.save_comparison(real_slice, gen_slice, str(out / f'sample-{milestone}.png'))

        self.writer.add_image(f"{phase.capitalize()}/GT", real_slice.unsqueeze(0), self.step)
        self.writer.add_image(f"{phase.capitalize()}/Generated", gen_slice.unsqueeze(0), self.step)

        self.save_gif(real[0, 0].cpu().numpy(), gen[0, 0].cpu().numpy(), milestone, phase)

    def train(self):
        while self.step < self.train_num_steps:
            for i in range(self.gradient_accumulate_every):
                batch = next(self.dl)

                img = batch['image'].to(self.device)
                xrays = batch['projections'].to(self.device)

                with autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                    cond = self.fusion_model(xrays)

                    if self.step % self.save_and_sample_every == 0 and self.is_main and i == 0:
                        self.save_fusion_maps(cond)

                    # condition dropped 10% of the time for classifier-free guidance
                    loss = self.model(img, cond=cond, cond_drop_prob=0.1)

                self.accelerator.backward(loss / self.gradient_accumulate_every)

            if self.step % 10 == 0 and self.is_main:
                print(f'{self.step}: {loss.item()}')
                self.writer.add_scalar('loss/train', loss.item(), self.step)

            # the denoiser and the Fusion encoder are clipped together
            grad_norm = self.accelerator.clip_grad_norm_(
                list(self.model.parameters()) + list(self.fusion_model.parameters()), self.max_grad_norm)
            # skip non-finite steps; grad_norm is identical on every rank
            if torch.isfinite(grad_norm).all():
                self.opt.step()
            elif self.is_main:
                print(f'{self.step}: non-finite loss/grad, step skipped '
                      f'(loss={loss.item()}, grad_norm={grad_norm})')
            self.opt.zero_grad()

            if self.step % self.update_ema_every == 0:
                self.step_ema()

            if self.step != 0 and self.step % self.save_and_sample_every == 0 and self.is_main:
                self.ema_model.eval()
                self.ema_fusion.eval()
                milestone = self.step // self.save_and_sample_every

                with torch.no_grad():
                    total_val_loss = 0.0
                    for val_batch in self.val_dl:
                        val_img = val_batch["image"].to(self.device)
                        val_xrays = val_batch["projections"].to(self.device)

                        with autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                            val_loss = self.ema_model(val_img, cond=self.ema_fusion(val_xrays))

                        total_val_loss += val_loss.item()

                    avg_val_loss = total_val_loss / len(self.val_dl)
                    print(f"Validation Loss at step {self.step}: {avg_val_loss:.4f}")
                    self.writer.add_scalar('loss/val', avg_val_loss, self.step)

                    # last training case, then the first validation case
                    self.log_sample('train', xrays[:1], img[:1], milestone)
                    val_batch = next(iter(self.val_dl))
                    self.log_sample('val', val_batch["projections"].to(self.device),
                                    val_batch["image"].to(self.device), milestone)

                self.save(milestone)

            self.step += 1

        if self.is_main:
            print('Training completed')
