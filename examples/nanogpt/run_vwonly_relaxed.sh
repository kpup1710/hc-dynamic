#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="${NPROC:-2}"
WANDB_PROJECT="${WANDB_PROJECT:-mhc-nanogpt-vwonly-relaxed}"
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

# Relaxed controls: enforce only V^T < 0 and W > 0 analogue.
# No explicit h-case dynamics.
run hc-vwonly-h09-96l config/train_fineweb10B_hc_vwonly_h09_96l.py

run hc-vwonly-48l config/train_fineweb10B_hc_vwonly_48l.py
run hc-vwonly-96l config/train_fineweb10B_hc_vwonly_96l.py
