#!/usr/bin/env bash
# Fine-tune the autoencoder on the internal CTs: bash run_finetune.sh model.finetune_from=<ckpt>
set -euo pipefail
cd "$(dirname "$0")"
exec python train/train_vqgan.py dataset=brain_internal model=vq_gan_3d_finetune "$@"
