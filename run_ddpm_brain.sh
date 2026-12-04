#!/bin/bash
# Render the DRRs (resumable), build eval manifests, train the conditional DDPM.
# RENDER_ONLY=1 stops before training; GPUS="1 2 3" picks the GPUs.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tomoray
cd "$(dirname "$0")"

DRR=$(python -c "from omegaconf import OmegaConf as O; print(O.load('config/paths.yaml').paths.drr)")
HU=(--hu-min 0 --hu-max 100)         # target window
VIEWS=(--num-views 5 --total-deg 120 --endpoint)   # = ddpm.yaml fusion
TAG=w0_100_a0_120                    # folder suffix, see brain_drr.yaml
read -ra GPUS <<< "${GPUS:-0 1 2}"
N=${#GPUS[@]}

gen_sharded () {  # $1=source  $2=outdir
  local src=$1 out=$2 pids=()
  echo "==== [$(date)] verify/generate DRR: $src  (sharded x$N over GPUs ${GPUS[*]}) ===="
  mkdir -p "$out"
  for k in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$k]} python data/generate_drr_brain.py \
      --source "$src" --out "$out" "${HU[@]}" "${VIEWS[@]}" --shard "$k" --nshards "$N" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

gen_sharded internal "$DRR/internal_$TAG"
gen_sharded rsna     "$DRR/rsna_tilt_$TAG"

echo "==== [$(date)] eval manifests ===="
python train/build_eval_manifest.py --folder "$DRR/internal_$TAG" --kind internal
python train/build_eval_manifest.py --folder "$DRR/rsna_tilt_$TAG" --kind rsna

if [[ "${RENDER_ONLY:-0}" == 1 ]]; then echo "RENDER_ONLY: done."; exit 0; fi

echo "==== [$(date)] TRAINING on GPUs ${GPUS[*]} ===="
export PYTORCH_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}") \
  accelerate launch --multi_gpu --num_processes "$N" train/train_ddpm.py

echo "==== [$(date)] ALL DONE ===="
