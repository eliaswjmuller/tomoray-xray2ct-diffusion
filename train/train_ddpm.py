import os
import sys
from datetime import timedelta

import hydra
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, DistributedDataParallelKwargs
from omegaconf import DictConfig, open_dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddpm.diffusion import Trainer
from get_ddpm_dataset import get_dataset, sample_weights
from load_ddpm import build_ddpm


@hydra.main(version_base=None, config_path="../config", config_name="base_cfg")
def run(cfg: DictConfig):
    accelerator = Accelerator(
        mixed_precision="bf16" if torch.cuda.is_available() else "no",
        gradient_accumulation_steps=1,  # Trainer divides the loss itself
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=3600)),
                         DistributedDataParallelKwargs(find_unused_parameters=True)]
    )
    with open_dict(cfg):
        cfg.model.results_folder = os.path.join(cfg.model.results_folder, cfg.dataset.name, cfg.model.name)

    if accelerator.is_main_process:
        effective_batch_size = cfg.model.batch_size * accelerator.num_processes * cfg.model.gradient_accumulate_every
        print(f"Distributed training initialized on {accelerator.num_processes} processes ({accelerator.device}).")
        print(f"Batch size per gpu : {cfg.model.batch_size}")
        print(f"Gradient accumulation : {cfg.model.gradient_accumulate_every}")
        print(f"Effective batch size : {effective_batch_size}")
        print(f"Learning rate : {cfg.model.train_lr}")
        print(f"Results folder: {cfg.model.results_folder}")

    diffusion, fusion = build_ddpm(cfg)
    train_dataset, val_dataset, _ = get_dataset(cfg)

    trainer = Trainer(
        diffusion_model=diffusion,
        fusion_model=fusion,
        accelerator=accelerator,
        dataset=train_dataset,
        val_dataset=val_dataset,
        train_sample_weights=sample_weights(train_dataset, cfg),
        cond_scale=cfg.model.cond_scale,
        ema_decay=cfg.model.ema_decay,
        train_batch_size=cfg.model.batch_size,
        train_lr=cfg.model.train_lr,
        train_num_steps=cfg.model.train_num_steps,
        gradient_accumulate_every=cfg.model.gradient_accumulate_every,
        max_grad_norm=cfg.model.max_grad_norm,
        save_and_sample_every=cfg.model.save_and_sample_every,
        results_folder=cfg.model.results_folder,
        num_workers=cfg.model.num_workers,
    )

    if os.path.exists(os.path.join(cfg.model.results_folder, 'checkpoints', 'resume.pt')):
        trainer.load()
    if accelerator.is_main_process:
        print("Starting Training...")

    trainer.train()


if __name__ == '__main__':
    run()
