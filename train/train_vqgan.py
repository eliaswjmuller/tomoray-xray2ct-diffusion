"""Train the 3D autoencoder (config/train.yaml).
    python train/train_vqgan.py [dataset=brain_internal model=vq_gan_3d_finetune model.finetune_from=<ckpt>]
"""

import os
import sys
import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hydra
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf

from vq_gan_3d.model.vqgan import VQGAN
from train.get_vqgan_dataset import get_dataset, train_sampler


@hydra.main(config_path='../config', config_name='train', version_base=None)
def run(cfg: DictConfig):
    m = cfg.model
    torch.set_float32_matmul_precision('high')
    # benign warning under DDP + manual optimization
    try:
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    except AttributeError:
        pass
    pl.seed_everything(m.seed, workers=True)

    train_dataset, val_dataset = get_dataset(cfg)
    sampler = train_sampler(train_dataset, cfg)
    print(f"train={len(train_dataset)}  val={len(val_dataset)}"
          + (f"  replay share {cfg.dataset.replay.share}, {len(sampler)} draws/epoch" if sampler else ""))

    train_dataloader = DataLoader(
        train_dataset, batch_size=m.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=m.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=m.num_workers > 0)
    val_dataloader = DataLoader(
        val_dataset, batch_size=m.batch_size, shuffle=False,
        num_workers=m.num_workers, pin_memory=True,
        persistent_workers=m.num_workers > 0)

    # deterministic run dir, so all DDP ranks agree
    sp = "x".join(str(s) for s in cfg.dataset.spatial_size)
    run_name = f"{cfg.dataset.name}__sp{sp}"
    run_dir = os.path.join(m.default_root_dir, run_name)
    ckpt_dir = os.path.join(run_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"Run dir: {run_dir}")

    # provenance record, rank 0 only
    if os.environ.get("LOCAL_RANK", "0") == "0" and os.environ.get("NODE_RANK", "0") == "0":
        info = OmegaConf.create({
            "run_name": run_name,
            "dataset_name": cfg.dataset.name,
            "data_root": cfg.dataset.root_dir,
            "subset_csv": cfg.dataset.subset_csv,
            "spatial_size": list(cfg.dataset.spatial_size),
            "gpus": m.gpus, "batch_size": m.batch_size,
            "embedding_dim": m.embedding_dim,
            "n_hiddens": m.n_hiddens, "lr": m.lr,
            "max_epochs": m.max_epochs,
            "started": datetime.datetime.now().isoformat(timespec="seconds"),
        })
        OmegaConf.save(info, os.path.join(run_dir, "run_info.yaml"))
        OmegaConf.save(cfg, os.path.join(run_dir, "config_snapshot.yaml"))

    model = VQGAN(cfg)

    # fine-tune: weights only, fresh optimizer (not a resume)
    if m.finetune_from:
        ck = torch.load(m.finetune_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"[finetune] loaded weights from {m.finetune_from}")

    callbacks = [
        ModelCheckpoint(
            dirpath=ckpt_dir, monitor='val/recon_loss', mode='min', save_top_k=3,
            save_last=True, filename='best-{epoch:02d}-{step}-{val/recon_loss:.4f}',
            auto_insert_metric_name=False),
        ModelCheckpoint(
            dirpath=ckpt_dir, every_n_train_steps=m.save_every_n_steps,
            save_top_k=-1, filename='periodic-{epoch:02d}-{step}',
            auto_insert_metric_name=False),
        LearningRateMonitor(logging_interval='step'),
        TQDMProgressBar(refresh_rate=10),
    ]

    n_gpus = m.gpus if torch.cuda.is_available() else 0
    trainer = pl.Trainer(
        accelerator='gpu' if n_gpus else 'cpu',
        devices=n_gpus or 1,
        # manual optimization toggles requires_grad; BatchNorm buffers stay per rank
        strategy=DDPStrategy(find_unused_parameters=True, broadcast_buffers=False) if n_gpus > 1 else 'auto',
        max_epochs=m.max_epochs,
        precision=m.precision,
        callbacks=callbacks,
        logger=TensorBoardLogger(save_dir=run_dir, name='tb'),
        log_every_n_steps=50,
        check_val_every_n_epoch=m.check_val_every_n_epoch,
    )

    print(f"Starting autoencoder training on {n_gpus or 1} device(s), batch = {m.batch_size} per device")
    # weights_only=False: the .ckpt holds the config, not just tensors
    trainer.fit(model, train_dataloader, val_dataloader, ckpt_path=m.resume_from_checkpoint, weights_only=False)


if __name__ == '__main__':
    run()
