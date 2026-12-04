"""Adapted from https://github.com/SongweiGe/TATS"""
# Copyright (c) Meta Platforms, Inc. All Rights Reserved

import math

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from vq_gan_3d.model.lpips import LPIPS


def silu(x):
    return x * torch.sigmoid(x)


class SiLU(nn.Module):
    def forward(self, x):
        return silu(x)


def hinge_d_loss(logits_real, logits_fake):
    return 0.5 * (torch.mean(F.relu(1. - logits_real)) + torch.mean(F.relu(1. + logits_fake)))


class VQGAN(pl.LightningModule):
    """Continuous 3D autoencoder: L1 + LPIPS + GAN + feature-matching losses."""

    def __init__(self, cfg):
        super().__init__()
        self.automatic_optimization = False
        if isinstance(cfg, dict):   # load_from_checkpoint
            cfg = OmegaConf.create(cfg)
        self.cfg = cfg
        m, channels = cfg.model, cfg.dataset.image_channels

        self.encoder = Encoder(m.n_hiddens, m.downsample, channels, m.num_groups)
        self.decoder = Decoder(m.n_hiddens, m.downsample, channels, m.num_groups)
        self.pre_vq_conv = SamePadConv3d(self.encoder.out_channels, m.embedding_dim, 1)
        self.post_vq_conv = SamePadConv3d(m.embedding_dim, self.encoder.out_channels, 1)

        self.image_discriminator = NLayerDiscriminator(
            nn.Conv2d, nn.BatchNorm2d, channels, m.disc_channels, m.disc_layers)
        self.video_discriminator = NLayerDiscriminator(
            nn.Conv3d, nn.BatchNorm3d, channels, m.disc_channels, m.disc_layers)
        self.perceptual_model = LPIPS().eval()

        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))

    def encode(self, x):
        return self.pre_vq_conv(self.encoder(x))

    def decode(self, z):
        return self.decoder(self.post_vq_conv(z))

    def forward(self, x, optimizer_idx=None):
        """Loss of the autoencoder step (0) or discriminator step (1); (recon, perceptual) loss otherwise."""
        m = self.cfg.model
        B, C, D, H, W = x.shape

        z = self.encode(x)
        z_dec = z
        if self.training:   # noise U(0, latent_noise) x latent std
            std = z.detach().flatten(1).std(dim=1).view(-1, 1, 1, 1, 1)
            sigma = m.latent_noise * torch.rand_like(std) * std
            z_dec = z + sigma * torch.randn_like(z)
        x_recon = self.decode(z_dec)

        recon_loss = F.l1_loss(x_recon, x) * m.l1_weight

        # one axial slice per volume for LPIPS and the 2D discriminator
        if self.training:
            frame_idx = torch.randint(0, D, [B], device=x.device)
        else:
            frame_idx = torch.full([B], D // 2, device=x.device)
        frame_idx = frame_idx.reshape(-1, 1, 1, 1, 1).repeat(1, C, 1, H, W)
        frames = torch.gather(x, 2, frame_idx).squeeze(2)
        frames_recon = torch.gather(x_recon, 2, frame_idx).squeeze(2)

        # adversarial terms are off until discriminator_iter_start
        disc_factor = 0. if self.global_step < m.discriminator_iter_start else 1

        if optimizer_idx == 0:
            perceptual_loss = self.perceptual_model(frames, frames_recon).mean() * m.perceptual_weight

            logits_image_fake, feats_image_fake = self.image_discriminator(frames_recon)
            logits_video_fake, feats_video_fake = self.video_discriminator(x_recon)
            g_image_loss = -torch.mean(logits_image_fake)
            g_video_loss = -torch.mean(logits_video_fake)
            aeloss = disc_factor * (g_image_loss * m.image_gan_weight + g_video_loss * m.video_gan_weight)

            # feature matching on the discriminators' hidden activations
            _, feats_image_real = self.image_discriminator(frames)
            _, feats_video_real = self.video_discriminator(x)
            image_gan_feat_loss = sum(F.l1_loss(fake, real.detach())
                                      for fake, real in zip(feats_image_fake[:-1], feats_image_real))
            video_gan_feat_loss = sum(F.l1_loss(fake, real.detach())
                                      for fake, real in zip(feats_video_fake[:-1], feats_video_real))
            gan_feat_loss = disc_factor * m.gan_feat_weight * (image_gan_feat_loss + video_gan_feat_loss)

            self.log("train/g_image_loss", g_image_loss, on_step=True, on_epoch=True)
            self.log("train/g_video_loss", g_video_loss, on_step=True, on_epoch=True)
            self.log("train/image_gan_feat_loss", image_gan_feat_loss, on_step=True, on_epoch=True)
            self.log("train/video_gan_feat_loss", video_gan_feat_loss, on_step=True, on_epoch=True)
            self.log("train/perceptual_loss", perceptual_loss, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/recon_loss", recon_loss, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/aeloss", aeloss, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/latent_std", z.detach().float().std(), on_step=True, on_epoch=True)
            return recon_loss + aeloss + perceptual_loss + gan_feat_loss

        if optimizer_idx == 1:
            logits_image_real, _ = self.image_discriminator(frames.detach())
            logits_video_real, _ = self.video_discriminator(x.detach())
            logits_image_fake, _ = self.image_discriminator(frames_recon.detach())
            logits_video_fake, _ = self.video_discriminator(x_recon.detach())

            d_image_loss = hinge_d_loss(logits_image_real, logits_image_fake)
            d_video_loss = hinge_d_loss(logits_video_real, logits_video_fake)
            discloss = disc_factor * (m.image_gan_weight * d_image_loss + m.video_gan_weight * d_video_loss)

            self.log("train/logits_image_real", logits_image_real.mean().detach(), on_step=True, on_epoch=True)
            self.log("train/logits_image_fake", logits_image_fake.mean().detach(), on_step=True, on_epoch=True)
            self.log("train/logits_video_real", logits_video_real.mean().detach(), on_step=True, on_epoch=True)
            self.log("train/logits_video_fake", logits_video_fake.mean().detach(), on_step=True, on_epoch=True)
            self.log("train/d_image_loss", d_image_loss, on_step=True, on_epoch=True)
            self.log("train/d_video_loss", d_video_loss, on_step=True, on_epoch=True)
            self.log("train/discloss", discloss, prog_bar=True, on_step=True, on_epoch=True)
            return discloss

        perceptual_loss = self.perceptual_model(frames, frames_recon).mean() * m.perceptual_weight
        return recon_loss, perceptual_loss

    def _optimize(self, opt, loss):
        # toggle_optimizer limits the backward to opt's parameters
        opt.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        self.clip_gradients(opt, gradient_clip_val=self.cfg.model.gradient_clip_val,
                            gradient_clip_algorithm="norm")
        opt.step()

    def training_step(self, batch, batch_idx):
        # one autoencoder step, then one discriminator step
        x = batch['image']
        opt_ae, opt_disc = self.optimizers()

        self.toggle_optimizer(opt_ae)
        loss_ae = self.forward(x, 0)
        self._optimize(opt_ae, loss_ae)
        self.untoggle_optimizer(opt_ae)

        self.toggle_optimizer(opt_disc)
        self._optimize(opt_disc, self.forward(x, 1))
        self.untoggle_optimizer(opt_disc)

        if "lr_warmup_steps" in self.cfg.model:
            for sch in self.lr_schedulers():
                sch.step()

        self.log("train/loss_ae", loss_ae, prog_bar=True, on_step=True, on_epoch=True)

    def validation_step(self, batch, batch_idx):
        recon_loss, perceptual_loss = self.forward(batch['image'])
        self.log('val/recon_loss', recon_loss, prog_bar=True, sync_dist=True)
        self.log('val/perceptual_loss', perceptual_loss, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        m = self.cfg.model
        opt_ae = torch.optim.Adam(list(self.encoder.parameters()) +
                                  list(self.decoder.parameters()) +
                                  list(self.pre_vq_conv.parameters()) +
                                  list(self.post_vq_conv.parameters()),
                                  lr=m.lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(list(self.image_discriminator.parameters()) +
                                    list(self.video_discriminator.parameters()),
                                    lr=m.lr, betas=(0.5, 0.9))
        if "lr_warmup_steps" not in m:   # pretrain: constant lr
            return [opt_ae, opt_disc]
        warm, decay, lo = m.lr_warmup_steps, m.lr_decay_steps, m.lr_min_ratio

        def factor(step):   # per batch: linear warmup, then cosine to lo
            if step < warm:
                return (step + 1) / warm
            t = min(1.0, (step - warm) / decay)
            return lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t))
        return [opt_ae, opt_disc], [torch.optim.lr_scheduler.LambdaLR(o, factor) for o in (opt_ae, opt_disc)]


def Normalize(channels, num_groups):
    return nn.GroupNorm(num_groups=num_groups, num_channels=channels, eps=1e-6, affine=True)


class Encoder(nn.Module):
    def __init__(self, n_hiddens, downsample, image_channel, num_groups):
        super().__init__()
        n_times_downsample = np.array([int(math.log2(d)) for d in downsample])
        self.conv_blocks = nn.ModuleList()

        self.conv_first = SamePadConv3d(image_channel, n_hiddens, 3)

        for i in range(n_times_downsample.max()):
            block = nn.Module()
            in_channels = n_hiddens * 2**i
            out_channels = n_hiddens * 2**(i+1)
            stride = tuple([2 if d > 0 else 1 for d in n_times_downsample])
            block.down = SamePadConv3d(in_channels, out_channels, 4, stride=stride)
            block.res = ResBlock(out_channels, num_groups)
            self.conv_blocks.append(block)
            n_times_downsample -= 1

        self.final_block = nn.Sequential(Normalize(out_channels, num_groups), SiLU())
        self.out_channels = out_channels

    def forward(self, x):
        h = self.conv_first(x)
        for block in self.conv_blocks:
            h = block.res(block.down(h))
        return self.final_block(h)


class Decoder(nn.Module):
    def __init__(self, n_hiddens, upsample, image_channel, num_groups):
        super().__init__()
        n_times_upsample = np.array([int(math.log2(d)) for d in upsample])
        max_us = n_times_upsample.max()

        in_channels = n_hiddens * 2**max_us
        self.final_block = nn.Sequential(Normalize(in_channels, num_groups), SiLU())

        self.conv_blocks = nn.ModuleList()
        for i in range(max_us):
            block = nn.Module()
            in_channels = in_channels if i == 0 else n_hiddens * 2**(max_us-i+1)
            out_channels = n_hiddens * 2**(max_us-i)
            stride = tuple([2 if d > 0 else 1 for d in n_times_upsample])
            block.up = SamePadConvTranspose3d(in_channels, out_channels, 4, stride=stride)
            block.res1 = ResBlock(out_channels, num_groups)
            block.res2 = ResBlock(out_channels, num_groups)
            self.conv_blocks.append(block)
            n_times_upsample -= 1

        self.conv_last = SamePadConv3d(out_channels, image_channel, 3)

    def forward(self, x):
        h = self.final_block(x)
        for block in self.conv_blocks:
            h = block.res2(block.res1(block.up(h)))
        return torch.tanh(self.conv_last(h))


class ResBlock(nn.Module):
    def __init__(self, channels, num_groups):
        super().__init__()
        self.norm1 = Normalize(channels, num_groups)
        self.conv1 = SamePadConv3d(channels, channels, 3)
        self.norm2 = Normalize(channels, num_groups)
        self.conv2 = SamePadConv3d(channels, channels, 3)

    def forward(self, x):
        h = self.conv1(silu(self.norm1(x)))
        h = self.conv2(silu(self.norm2(h)))
        return x + h


def same_pad(kernel_size, stride):
    """F.pad argument (last dim first); input shape must be divisible by stride."""
    pad = []
    for k, s in zip(kernel_size[::-1], stride[::-1]):
        pad += [(k - s) // 2 + (k - s) % 2, (k - s) // 2]
    return tuple(pad)


class SamePadConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=(1, 1, 1)):
        super().__init__()
        kernel_size = (kernel_size,) * 3
        self.pad_input = same_pad(kernel_size, stride)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride)

    def forward(self, x):
        return self.conv(F.pad(x, self.pad_input, mode='replicate'))


class SamePadConvTranspose3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        kernel_size = (kernel_size,) * 3
        self.pad_input = same_pad(kernel_size, stride)
        self.convt = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride,
                                        padding=tuple([k - 1 for k in kernel_size]))

    def forward(self, x):
        return self.convt(F.pad(x, self.pad_input, mode='replicate'))


class NLayerDiscriminator(nn.Module):
    """PatchGAN discriminator; conv / norm are the 2D or the 3D layer classes."""

    def __init__(self, conv, norm, input_nc, ndf, n_layers):
        super().__init__()
        self.n_layers = n_layers

        kw, padw = 4, 2
        sequence = [[conv(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]]

        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [[conv(nf_prev, nf, kernel_size=kw, stride=2, padding=padw),
                          norm(nf), nn.LeakyReLU(0.2, True)]]

        nf_prev = nf
        nf = min(nf * 2, 512)
        sequence += [[conv(nf_prev, nf, kernel_size=kw, stride=1, padding=padw),
                      norm(nf), nn.LeakyReLU(0.2, True)]]

        sequence += [[conv(nf, 1, kernel_size=kw, stride=1, padding=padw)]]

        for n in range(len(sequence)):
            setattr(self, 'model'+str(n), nn.Sequential(*sequence[n]))

    def forward(self, input):
        """-> (logits, activations of every block, logits last)."""
        res = [input]
        for n in range(self.n_layers+2):
            res.append(getattr(self, 'model'+str(n))(res[-1]))
        return res[-1], res[1:]
