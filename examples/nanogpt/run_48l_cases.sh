#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="${NPROC:-2}"
WANDB_PROJECT="${WANDB_PROJECT:-mhc-nanogpt-48l-cases}"
N_EMBD="${N_EMBD:-150}"
N_HEAD="${N_HEAD:-6}"
DIM_TAG="d${N_EMBD}"
mkdir -p logs

run() {
  local name="$1"
  local config="$2"
  local out="out-$(basename "${config%.py}")-${DIM_TAG}"
  echo "=== Running ${name} (out_dir=${out}) ==="
  torchrun --standalone --nproc_per_node="${NPROC}" train.py "${config}" \
    n_embd="${N_EMBD}" n_head="${N_HEAD}" out_dir="${out}" \
    wandb_run_name="${name}-${DIM_TAG}" wandb_project="${WANDB_PROJECT}" \
    2>&1 | tee "logs/${name}-${DIM_TAG}.log"
}

run hc-vwonly-48l config/train_fineweb10B_hc_vwonly_48l.py
run hc-case1-48l config/train_fineweb10B_hc_case1_48l.py
run hc-case2-48l config/train_fineweb10B_hc_case2_48l.py
run hc-case3-48l config/train_fineweb10B_hc_case3_48l.py
run hc-case4-48l config/train_fineweb10B_hc_case4_48l.py
run hc-case5-48l config/train_fineweb10B_hc_case5_48l.py
