#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2,3
export LD_LIBRARY_PATH=/home/linhtd32/miniforge3/envs/mhc/lib/python3.11/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="${NPROC:-4}"
WANDB_PROJECT="${WANDB_PROJECT:-mhc-nanogpt-cu-48-runs-3}"
N_EMBD="${N_EMBD:-150}"
N_HEAD="${N_HEAD:-6}"
DIM_TAG="d${N_EMBD}"
mkdir -p logs

echo "Using torchrun with ${NPROC} processes (n_embd=${N_EMBD}, n_head=${N_HEAD})"

run() {
  local name="$1"
  local config="$2"
  shift 2
  local out="out-$(basename "${config%.py}")-${DIM_TAG}"
  echo "=== Running ${name} (out_dir=${out}) ==="
  torchrun --standalone --nproc_per_node="${NPROC}" train.py "${config}" \
    n_embd="${N_EMBD}" n_head="${N_HEAD}" out_dir="${out}" \
    wandb_run_name="${name}-${DIM_TAG}" wandb_project="${WANDB_PROJECT}" \
    "$@" 2>&1 | tee "logs/${name}-${DIM_TAG}.log"
}

run baseline-48l  config/train_fineweb10B_48l.py
# run mhc-1s-48l  config/train_fineweb10B_mhc_1s_48l.py
# run hc-48l      config/train_fineweb10B_hc_48l.py
run mhc-48l       config/train_fineweb10B_mhc_48l.py
run vres-48l      config/train_fineweb10B_vres_48l.py
run mhc-ortho-48l config/train_fineweb10B_mhc_48l.py mhc_h_res_proj="orthostochastic"
