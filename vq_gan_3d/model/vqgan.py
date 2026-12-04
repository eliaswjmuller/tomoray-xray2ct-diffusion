"""Adapted from https://github.com/SongweiGe/TATS"""
# Copyright (c) Meta Platforms, Inc. All Rights Reserved

import math
import argparse
import os.path

import numpy as np
import pickle as pkl

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from vq_gan_3d.utils import shift_dim, adopt_weight, comp_getattr
from vq_gan_3d.model.lpips import LPIPS
from vq_gan_3d.model.codebook import Codebook, FSQ
from omegaconf import OmegaConf

def silu(x):
    return x*torch.sigmoid(x)


class SiLU(nn.Module):
    def __init__(self):
        super(SiLU, self).__init__()

    def forward(self, x):
        return silu(x)


def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1. - logits_real))
    loss_fake = torch.mean(F.relu(1. + logits_fake))
    d_loss = 0.5 * (loss_real + loss_fake)
    return d_loss


def vanilla_d_loss(logits_real, logits_fake):
    d_loss = 0.5 * (
        torch.mean(torch.nn.functional.softplus(-logits_real)) +
        torch.mean(torch.nn.functional.softplus(logits_fake)))
    return d_loss



class VQGAN(pl.LightningModule):
    def __init__(self, cfg, val_dataloader=None):
        super().__init__()

        # Manual optimization: separate optimizers for autoencoder and discriminators.
        self.automatic_optimization = False

        if isinstance(cfg, dict):
            cfg = OmegaConf.create(cfg)

        cfg_dict = OmegaConf.to_container(cfg, resolve=True)

        self.cfg = cfg
        self.embedding_dim = cfg.model.embedding_dim
        # continuous: no quantizer, the decoder learns noisy latents | fsq | vq (checkpoints before 2026-10)
        self.bottleneck = cfg.model.get("bottleneck", "vq")
        assert self.bottleneck in ("continuous", "fsq", "vq"), self.bottleneck
        self.latent_noise = float(cfg.model.get("latent_noise", 0.0))

        self.encoder = Encoder(cfg.model.n_hiddens, cfg.model.downsample,
                               cfg.dataset.image_channels, cfg.model.norm_type, cfg.model.padding_type,
                               cfg.model.num_groups,
                               )
        
        self.decoder = Decoder(
            cfg.model.n_hiddens, cfg.model.downsample, cfg.dataset.image_channels, cfg.model.norm_type, cfg.model.num_groups)
        
        self.enc_out_ch = self.encoder.out_channels

        self.pre_vq_conv = SamePadConv3d(
            self.enc_out_ch, cfg.model.embedding_dim, 1, padding_type=cfg.model.padding_type)
        
        self.post_vq_conv = SamePadConv3d(
            cfg.model.embedding_dim, self.enc_out_ch, 1)

        if self.bottleneck == "vq":
            self.codebook = Codebook(cfg.model.n_codes, cfg.model.embedding_dim,
                                     no_random_restart=cfg.model.no_random_restart, restart_thres=cfg.model.restart_thres)
        elif self.bottleneck == "fsq":
            assert len(cfg.model.fsq_levels) == cfg.model.embedding_dim, "one FSQ level per latent channel"
            self.fsq = FSQ(list(cfg.model.fsq_levels))

        self.gan_feat_weight = cfg.model.gan_feat_weight
        # TODO: Changed batchnorm from sync to normal
        self.image_discriminator = NLayerDiscriminator(
            cfg.dataset.image_channels, cfg.model.disc_channels, cfg.model.disc_layers, norm_layer=nn.BatchNorm2d)
        self.video_discriminator = NLayerDiscriminator3D(
            cfg.dataset.image_channels, cfg.model.disc_channels, cfg.model.disc_layers, norm_layer=nn.BatchNorm3d)

        if cfg.model.disc_loss_type == 'vanilla':
            self.disc_loss = vanilla_d_loss
        elif cfg.model.disc_loss_type == 'hinge':
            self.disc_loss = hinge_d_loss

        self.perceptual_model = LPIPS().eval()

        self.image_gan_weight = cfg.model.image_gan_weight
        self.video_gan_weight = cfg.model.video_gan_weight

        self.perceptual_weight = cfg.model.perceptual_weight

        self.l1_weight = cfg.model.l1_weight
        self.save_hyperparameters(cfg_dict)
        self.num_classes = cfg.dataset.image_channels
        self.val_dataloader = val_dataloader


    def preprocess_input(self, data):

        return data.float()
    
    def quantize(self, z):
        """Pre-bottleneck z -> dict(embeddings=what the decoder sees, commitment_loss, perplexity)."""
        if self.bottleneck == "vq":
            return self.codebook(z)
        if self.bottleneck == "fsq":
            return self.fsq(z)
        # continuous: per-sample noise U(0, latent_noise) x latent std, so the decoder
        # tolerates the error a diffusion sample carries
        if self.training and self.latent_noise > 0:
            std = z.detach().flatten(1).std(dim=1).view(-1, 1, 1, 1, 1)
            sigma = self.latent_noise * torch.rand_like(std) * std
            z = z + sigma * torch.randn_like(z)
        return dict(embeddings=z, commitment_loss=z.new_zeros(()), perplexity=None)

    def snap(self, latent):
        # diffusion-space latent -> the nearest value the decoder was trained on
        if self.bottleneck == "vq":
            return self.codebook.snap(latent)
        if self.bottleneck == "fsq":
            return self.fsq.snap(latent)
        return latent

    def encode(self, x, include_embeddings=False, quantize=True):
        """quantize=False returns the diffusion-space latent (FSQ: bounded, unrounded)."""
        h = self.pre_vq_conv(self.encoder(x))
        if self.bottleneck == "fsq":
            h = self.fsq.bound(h)
        if not quantize:
            return h
        if self.bottleneck != "vq":
            return self.snap(h)
        vq_output = self.codebook(h)
        if include_embeddings:
            return vq_output['embeddings'], vq_output['encodings']
        return vq_output['encodings']

    def decode(self, latent, quantize=False):
        """quantize=True snaps a diffusion-space latent first (VQ: nearest code, FSQ: grid,
        continuous: no-op). VQ with quantize=False takes code INDICES, not a latent."""
        if self.bottleneck == "vq" and not quantize:
            h = shift_dim(F.embedding(latent, self.codebook.embeddings), -1, 1)
        else:
            h = self.snap(latent) if quantize else latent
        return self.decoder(self.post_vq_conv(h))

    def decode_continuous(self, latent):
        # decoder on the latent as is, no snapping (for VQ/FSQ an off-grid input)
        return self.decoder(self.post_vq_conv(latent))


    def forward(self, x, optimizer_idx=None, log_image=False, evaluation=False):

        device = x.device
        # ([1, 1, 128, 128, 128])
        B, C, D, H, W = x.shape

        z = self.pre_vq_conv(self.encoder(x))

        vq_output = self.quantize(z)
        x_recon = self.decoder(self.post_vq_conv(vq_output['embeddings']))

        recon_loss = F.l1_loss(x_recon, x) * self.l1_weight

        # one axial slice per volume for LPIPS and the 2D discriminator: random in
        # training (a fixed slice supervises one anatomical level), middle otherwise
        if self.training and not log_image:
            frame_idx = torch.randint(0, D, [B], device=device)
        else:
            frame_idx = torch.full([B], D // 2, device=device).long()
        frame_idx_selected = frame_idx.reshape(-1, 1, 1, 1, 1).repeat(1, C, 1, H, W)
        frames = torch.gather(x, 2, frame_idx_selected).squeeze(2)
        frames_recon = torch.gather(x_recon, 2, frame_idx_selected).squeeze(2)

        if evaluation:
            return x_recon, z, vq_output
        
        if log_image:
            return frames, frames_recon, x, x_recon
        

        if optimizer_idx == 0:
            # -- autoencoder --

            # perceptual loss
            perceptual_loss = 0
            if self.perceptual_weight > 0:
                perceptual_loss = self.perceptual_model(frames, frames_recon).mean() * self.perceptual_weight

            logits_image_fake, pred_image_fake = self.image_discriminator(frames_recon)
            logits_video_fake, pred_video_fake = self.video_discriminator(x_recon)

            g_image_loss = -torch.mean(logits_image_fake)
            g_video_loss = -torch.mean(logits_video_fake)
            g_loss = g_image_loss * self.image_gan_weight + g_video_loss * self.video_gan_weight

            disc_factor = adopt_weight(self.global_step, threshold=self.cfg.model.discriminator_iter_start)

            aeloss = disc_factor * g_loss

            # gan feature matching loss

            image_gan_feat_loss = 0
            video_gan_feat_loss = 0
            feat_weights = 4.0 / (3 + 1)
            if self.image_gan_weight > 0:
                logits_image_real, pred_image_real = self.image_discriminator(
                    frames)
                for i in range(len(pred_image_fake)-1):
                    image_gan_feat_loss += feat_weights * \
                        F.l1_loss(pred_image_fake[i], pred_image_real[i].detach(
                        )) * (self.image_gan_weight > 0)
            if self.video_gan_weight > 0:
                logits_video_real, pred_video_real = self.video_discriminator(
                    x)
                for i in range(len(pred_video_fake)-1):
                    video_gan_feat_loss += feat_weights * \
                        F.l1_loss(pred_video_fake[i], pred_video_real[i].detach(
                        )) * (self.video_gan_weight > 0)
            gan_feat_loss = disc_factor * self.gan_feat_weight * \
                (image_gan_feat_loss + video_gan_feat_loss)

            self.log("train/g_image_loss", g_image_loss,
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/g_video_loss", g_video_loss,
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/image_gan_feat_loss", image_gan_feat_loss,
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/video_gan_feat_loss", video_gan_feat_loss,
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/perceptual_loss", perceptual_loss,
                     prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log("train/recon_loss", recon_loss, prog_bar=True,
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/aeloss", aeloss, prog_bar=True,
                     logger=True, on_step=True, on_epoch=True)
            if self.bottleneck == "vq":
                self.log("train/commitment_loss", vq_output['commitment_loss'],
                         prog_bar=True, logger=True, on_step=True, on_epoch=True)
            if vq_output['perplexity'] is not None:
                self.log('train/perplexity', vq_output['perplexity'],
                         prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log('train/latent_std', z.detach().float().std(), logger=True, on_step=True, on_epoch=True)
            return recon_loss, x_recon, vq_output, aeloss, perceptual_loss, gan_feat_loss


        if optimizer_idx == 1:
            # -- discriminator -- 

            logits_image_real, _ = self.image_discriminator(frames.detach())
            logits_video_real, _ = self.video_discriminator(x.detach())

            logits_image_fake, _ = self.image_discriminator(
                frames_recon.detach())
            logits_video_fake, _ = self.video_discriminator(x_recon.detach())

            d_image_loss = self.disc_loss(logits_image_real, logits_image_fake)
            d_video_loss = self.disc_loss(logits_video_real, logits_video_fake)
            disc_factor = adopt_weight(
                self.global_step, threshold=self.cfg.model.discriminator_iter_start)
            discloss = disc_factor * \
                (self.image_gan_weight*d_image_loss +
                 self.video_gan_weight*d_video_loss)

            self.log("train/logits_image_real", logits_image_real.mean().detach(),
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/logits_image_fake", logits_image_fake.mean().detach(),
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/logits_video_real", logits_video_real.mean().detach(),
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/logits_video_fake", logits_video_fake.mean().detach(),
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/d_image_loss", d_image_loss,
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/d_video_loss", d_video_loss,
                     logger=True, on_step=True, on_epoch=True)
            self.log("train/discloss", discloss, prog_bar=True,
                     logger=True, on_step=True, on_epoch=True)

            return discloss

        perceptual_loss = self.perceptual_model(frames, frames_recon).mean() * self.perceptual_weight
        return recon_loss, x_recon, vq_output, perceptual_loss


    def training_step(self, batch, batch_idx):
        # One autoencoder step then one discriminator step per batch. adopt_weight()
        # in forward() keeps adversarial terms at zero until discriminator_iter_start.
        x = batch['image']
        opt_ae, opt_disc = self.optimizers()
        gclip = self.cfg.model.gradient_clip_val

        # -- autoencoder + codebook --
        # toggle_optimizer() isolates grads to opt_ae's params for this backward.
        self.toggle_optimizer(opt_ae)
        recon_loss, _, vq_output, aeloss, perceptual_loss, gan_feat_loss = self.forward(x, 0)
        commitment_loss = vq_output['commitment_loss']
        loss_ae = recon_loss + commitment_loss + aeloss + perceptual_loss + gan_feat_loss
        opt_ae.zero_grad(set_to_none=True)
        self.manual_backward(loss_ae)
        if gclip and gclip > 0:
            self.clip_gradients(opt_ae, gradient_clip_val=gclip, gradient_clip_algorithm="norm")
        opt_ae.step()
        self.untoggle_optimizer(opt_ae)

        # -- discriminators --
        self.toggle_optimizer(opt_disc)
        discloss = self.forward(x, 1)
        opt_disc.zero_grad(set_to_none=True)
        self.manual_backward(discloss)
        if gclip and gclip > 0:
            self.clip_gradients(opt_disc, gradient_clip_val=gclip, gradient_clip_algorithm="norm")
        opt_disc.step()
        self.untoggle_optimizer(opt_disc)

        if self.lr_schedule_on():
            for sch in self.lr_schedulers():
                sch.step()

        self.log("train/loss_ae", loss_ae, prog_bar=True, on_step=True, on_epoch=True)

    def validation_step(self, batch, batch_idx):
        x = batch['image']  # TODO: batch['stft']
        recon_loss, _, vq_output, perceptual_loss = self.forward(x)
        self.log('val/recon_loss', recon_loss, prog_bar=True, sync_dist=True)
        self.log('val/perceptual_loss', perceptual_loss, prog_bar=True, sync_dist=True)
        if vq_output['perplexity'] is not None:
            self.log('val/perplexity', vq_output['perplexity'], prog_bar=True, sync_dist=True)
        if self.bottleneck == "vq":
            self.log('val/commitment_loss', vq_output['commitment_loss'], prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        lr = self.cfg.model.lr
        opt_ae = torch.optim.Adam(list(self.encoder.parameters()) +
                                  list(self.decoder.parameters()) +
                                  list(self.pre_vq_conv.parameters()) +
                                  list(self.post_vq_conv.parameters()),   # codebook: buffers only (EMA)
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(list(self.image_discriminator.parameters()) +
                                    list(self.video_discriminator.parameters()),
                                    lr=lr, betas=(0.5, 0.9))
        # Manual optimization: return optimizers directly; self.optimizers()
        # then yields them in this order (opt_ae, opt_disc).
        if not self.lr_schedule_on():
            return [opt_ae, opt_disc]
        m = self.cfg.model
        warm, decay, lo = int(m.get("lr_warmup_steps", 0)), int(m.get("lr_decay_steps", 0)), float(m.get("lr_min_ratio", 0.1))

        def factor(step):   # batches: linear warmup, then cosine to lo over `decay`
            if step < warm:
                return (step + 1) / warm
            if not decay:
                return 1.0
            t = min(1.0, (step - warm) / decay)
            return lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t))
        return [opt_ae, opt_disc], [torch.optim.lr_scheduler.LambdaLR(o, factor) for o in (opt_ae, opt_disc)]

    def lr_schedule_on(self):
        m = self.cfg.model
        return bool(m.get("lr_warmup_steps", 0) or m.get("lr_decay_steps", 0))
    
    def log_images(self, batch, **kwargs):
        log = dict()
        x = batch['image']
        x = x.to(self.device)
        frames, frames_rec, _, _ = self(x, log_image=True)
        log["inputs"] = frames
        log["reconstructions"] = frames_rec
        return log

    def log_videos(self, batch, **kwargs):
        log = dict()
        x = batch['image']
        _, _, x, x_rec = self(x, log_image=True)
        log["inputs"] = x
        log["reconstructions"] = x_rec
        return log
    
    

def Normalize(in_channels, norm_type='group', num_groups=32):
    assert norm_type in ['group', 'batch']
    if norm_type == 'group':
        # TODO Changed num_groups from 32 to 8
        return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)
    elif norm_type == 'batch':
        return torch.nn.SyncBatchNorm(in_channels)


class Encoder(nn.Module):
    def __init__(self, n_hiddens, downsample, image_channel=3, norm_type='group', padding_type='replicate', num_groups=32):
        super().__init__()
        n_times_downsample = np.array([int(math.log2(d)) for d in downsample])
        self.conv_blocks = nn.ModuleList()
        max_ds = n_times_downsample.max()

        self.conv_first = SamePadConv3d(
            image_channel, n_hiddens, kernel_size=3, padding_type=padding_type)

        for i in range(max_ds):
            block = nn.Module()
            in_channels = n_hiddens * 2**i
            out_channels = n_hiddens * 2**(i+1)
            stride = tuple([2 if d > 0 else 1 for d in n_times_downsample])
            block.down = SamePadConv3d(
                in_channels, out_channels, 4, stride=stride, padding_type=padding_type)
            block.res = ResBlock(
                out_channels, out_channels, norm_type=norm_type, num_groups=num_groups)
            self.conv_blocks.append(block)
            n_times_downsample -= 1

        self.final_block = nn.Sequential(
            Normalize(out_channels, norm_type, num_groups=num_groups),
            SiLU()
        )

        self.out_channels = out_channels

    def forward(self, x):
        h = self.conv_first(x)
        for block in self.conv_blocks:
            h = block.down(h)
            h = block.res(h)
        h = self.final_block(h)
        return h


class Decoder(nn.Module):
    def __init__(self, n_hiddens, upsample, image_channel, norm_type='group', num_groups=32):
        super().__init__()

        n_times_upsample = np.array([int(math.log2(d)) for d in upsample])
        max_us = n_times_upsample.max()

        in_channels = n_hiddens*2**max_us
        self.final_block = nn.Sequential(
            Normalize(in_channels, norm_type, num_groups=num_groups),
            SiLU()
        )

        self.conv_blocks = nn.ModuleList()
        for i in range(max_us):
            block = nn.Module()
            in_channels = in_channels if i == 0 else n_hiddens*2**(max_us-i+1)
            out_channels = n_hiddens*2**(max_us-i)
            us = tuple([2 if d > 0 else 1 for d in n_times_upsample])
            block.up = SamePadConvTranspose3d(
                in_channels, out_channels, 4, stride=us)
            block.res1 = ResBlock(
                out_channels, out_channels, norm_type=norm_type, num_groups=num_groups)
            block.res2 = ResBlock(
                out_channels, out_channels, norm_type=norm_type, num_groups=num_groups)
            self.conv_blocks.append(block)
            n_times_upsample -= 1

        self.conv_last = SamePadConv3d(
            out_channels, image_channel, kernel_size=3)

    def forward(self, x):
        h = self.final_block(x)
        for i, block in enumerate(self.conv_blocks):
            h = block.up(h)
            h = block.res1(h)
            h = block.res2(h)
        h = self.conv_last(h)
        h = torch.tanh(h)     ######## add tanh
        return h


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, conv_shortcut=False, dropout=0.0, norm_type='group', padding_type='replicate', num_groups=32):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels, norm_type, num_groups=num_groups)
        self.conv1 = SamePadConv3d(
            in_channels, out_channels, kernel_size=3, padding_type=padding_type)
        self.dropout = torch.nn.Dropout(dropout)
        self.norm2 = Normalize(in_channels, norm_type, num_groups=num_groups)
        self.conv2 = SamePadConv3d(
            out_channels, out_channels, kernel_size=3, padding_type=padding_type)
        if self.in_channels != self.out_channels:
            self.conv_shortcut = SamePadConv3d(
                in_channels, out_channels, kernel_size=3, padding_type=padding_type)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = silu(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            x = self.conv_shortcut(x)

        return x+h


# Does not support dilation
class SamePadConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, padding_type='replicate'):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * 3
        if isinstance(stride, int):
            stride = (stride,) * 3

        # assumes that the input shape is divisible by stride
        total_pad = tuple([k - s for k, s in zip(kernel_size, stride)])
        pad_input = []
        for p in total_pad[::-1]:  # reverse since F.pad starts from last dim
            pad_input.append((p // 2 + p % 2, p // 2))
        pad_input = sum(pad_input, tuple())
        self.pad_input = pad_input
        self.padding_type = padding_type

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=0, bias=bias)

    def forward(self, x):
        return self.conv(F.pad(x, self.pad_input, mode=self.padding_type))


class SamePadConvTranspose3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, padding_type='replicate'):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * 3
        if isinstance(stride, int):
            stride = (stride,) * 3

        total_pad = tuple([k - s for k, s in zip(kernel_size, stride)])
        pad_input = []
        for p in total_pad[::-1]:  # reverse since F.pad starts from last dim
            pad_input.append((p // 2 + p % 2, p // 2))
        pad_input = sum(pad_input, tuple())
        self.pad_input = pad_input
        self.padding_type = padding_type

        self.convt = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                        stride=stride, bias=bias,
                                        padding=tuple([k - 1 for k in kernel_size]))

    def forward(self, x):
        return self.convt(F.pad(x, self.pad_input, mode=self.padding_type))


class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.SyncBatchNorm, use_sigmoid=False, getIntermFeat=True):
        # def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d, use_sigmoid=False, getIntermFeat=True):
        super(NLayerDiscriminator, self).__init__()
        self.getIntermFeat = getIntermFeat
        self.n_layers = n_layers

        kw = 4
        padw = int(np.ceil((kw-1.0)/2))
        sequence = [[nn.Conv2d(input_nc, ndf, kernel_size=kw,
                               stride=2, padding=padw), nn.LeakyReLU(0.2, True)]]

        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [[
                nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=2, padding=padw),
                norm_layer(nf), nn.LeakyReLU(0.2, True)
            ]]

        nf_prev = nf
        nf = min(nf * 2, 512)
        sequence += [[
            nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=1, padding=padw),
            norm_layer(nf),
            nn.LeakyReLU(0.2, True)
        ]]

        sequence += [[nn.Conv2d(nf, 1, kernel_size=kw,
                                stride=1, padding=padw)]]

        if use_sigmoid:
            sequence += [[nn.Sigmoid()]]

        if getIntermFeat:
            for n in range(len(sequence)):
                setattr(self, 'model'+str(n), nn.Sequential(*sequence[n]))
        else:
            sequence_stream = []
            for n in range(len(sequence)):
                sequence_stream += sequence[n]
            self.model = nn.Sequential(*sequence_stream)

    def forward(self, input):
        if self.getIntermFeat:
            res = [input]
            for n in range(self.n_layers+2):
                model = getattr(self, 'model'+str(n))
                res.append(model(res[-1]))
            return res[-1], res[1:]
        else:
            return self.model(input), []


class NLayerDiscriminator3D(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.SyncBatchNorm, use_sigmoid=False, getIntermFeat=True):
        super(NLayerDiscriminator3D, self).__init__()
        self.getIntermFeat = getIntermFeat
        self.n_layers = n_layers

        kw = 4
        padw = int(np.ceil((kw-1.0)/2))
        sequence = [[nn.Conv3d(input_nc, ndf, kernel_size=kw,
                               stride=2, padding=padw), nn.LeakyReLU(0.2, True)]]

        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [[
                nn.Conv3d(nf_prev, nf, kernel_size=kw, stride=2, padding=padw),
                norm_layer(nf), nn.LeakyReLU(0.2, True)
            ]]

        nf_prev = nf
        nf = min(nf * 2, 512)
        sequence += [[
            nn.Conv3d(nf_prev, nf, kernel_size=kw, stride=1, padding=padw),
            norm_layer(nf),
            nn.LeakyReLU(0.2, True)
        ]]

        sequence += [[nn.Conv3d(nf, 1, kernel_size=kw,
                                stride=1, padding=padw)]]

        if use_sigmoid:
            sequence += [[nn.Sigmoid()]]

        if getIntermFeat:
            for n in range(len(sequence)):
                setattr(self, 'model'+str(n), nn.Sequential(*sequence[n]))
        else:
            sequence_stream = []
            for n in range(len(sequence)):
                sequence_stream += sequence[n]
            self.model = nn.Sequential(*sequence_stream)

    def forward(self, input):
        if self.getIntermFeat:
            res = [input]
            for n in range(self.n_layers+2):
                model = getattr(self, 'model'+str(n))
                res.append(model(res[-1]))
            return res[-1], res[1:]
        else:
            return self.model(input), [] 