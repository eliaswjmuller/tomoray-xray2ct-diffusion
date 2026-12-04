#!/bin/bash
# Spine (CTSpine1K) pipeline: render the ROI DRRs, then train the continuous autoencoder
# on the rendered targets. RENDER_ONLY=1 stops after the DRRs.
# STAGE=ddpm trains the conditional DDPM instead, on the autoencoder picked in
# config/model/ddpm_spine.yaml (vqgan_ckpt + latent stats). Every step resumes.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tomoray
cd ~/tomoray
mkdir -p logs

OUT=/home/user/Desktop/tomoray/datasets/spine_drr/ctspine1k_roi192_w-300_1000_a0_120   # = spine_drr.yaml
read -ra GPUS <<< "${GPUS:-2 3}"
# GPU peer-to-peer hangs NCCL's first collective on this host (seen 2026-11-19, GPUs 2+3,
# driver 595.71); shared-memory transport works.
export NCCL_P2P_DISABLE=1
export PYTHONUNBUFFERED=1            # progress reaches the log

if [[ "${STAGE:-ae}" == ddpm ]]; then
  echo "==== [$(date)] DDPM on GPUs ${GPUS[*]} ===="
  export PYTORCH_ALLOC_CONF=expandable_segments:True   # reduce fragmentation
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}") \
    accelerate launch --multi_gpu --num_processes "${#GPUS[@]}" \
    train/train_ddpm.py dataset=spine_drr model=ddpm_spine "$@"
  echo "==== [$(date)] ALL DONE ===="
  exit 0
fi

PER_GPU=${PER_GPU:-8}                # render workers per GPU; the CPU preprocessing dominates
N=$(( ${#GPUS[@]} * PER_GPU ))

echo "==== [$(date)] render: $N workers over GPUs ${GPUS[*]} ===="
pids=()
for k in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$((k % ${#GPUS[@]}))]} python data/generate_drr_spine.py \
    --out "$OUT" --shard "$k" --nshards "$N" > "logs/spine_render_$k.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python data/generate_drr_spine.py --out "$OUT" --finalize

if [[ "${RENDER_ONLY:-0}" == 1 ]]; then echo "RENDER_ONLY: done."; exit 0; fi

echo "==== [$(date)] autoencoder on GPUs ${GPUS[*]} ===="
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}") \
  python train/train_vqgan.py dataset=spine_drr model=vq_gan_3d_spine model.gpus="${#GPUS[@]}" "$@"

echo "==== [$(date)] ALL DONE ===="
