#!/usr/bin/env bash
# Pretrain the autoencoder (config/train.yaml); Hydra overrides go on the CLI, e.g. model.gpus=2
set -euo pipefail
cd "$(dirname "$0")"
exec python train/train_vqgan.py "$@"
