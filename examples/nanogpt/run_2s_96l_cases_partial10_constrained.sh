#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="${NPROC:-2}"
GRAD_ACCUM=2  # divided by world_size (NPROC=2) -> 2 per rank
LR="${LR:-6e-4}"
MIN_LR="${MIN_LR:-3e-5}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LOSS_ABORT_THRESHOLD="${LOSS_ABORT_THRESHOLD:-12.0}"
WANDB_PROJECT="${WANDB_PROJECT:-mhc-nanogpt-2s-shc-96l-30-04}"
N_EMBD="${N_EMBD:-150}"
N_HEAD="${N_HEAD:-6}"
DIM_TAG="d${N_EMBD}"
mkdir -p logs

if (( GRAD_ACCUM % NPROC != 0 )); then
  echo "ERROR: GRAD_ACCUM=${GRAD_ACCUM} must be divisible by NPROC=${NPROC} for DDP." >&2
  exit 1
fi

run() {
  local name="$1"
  local config="$2"
  local out="out-$(basename "${config%.py}")-${DIM_TAG}"
  echo "=== Running ${name} (out_dir=${out}) ==="
  torchrun --standalone --nproc_per_node="${NPROC}" train.py "${config}" \
    n_embd="${N_EMBD}" n_head="${N_HEAD}" out_dir="${out}" \
    batch_size="${BATCH_SIZE}" \
    gradient_accumulation_steps="${GRAD_ACCUM}" \
    learning_rate="${LR}" min_lr="${MIN_LR}" grad_clip="${GRAD_CLIP}" \
    loss_abort_threshold="${LOSS_ABORT_THRESHOLD}" \
    wandb_run_name="${name}-${DIM_TAG}" wandb_project="${WANDB_PROJECT}" \
    2>&1 | tee "logs/${name}-${DIM_TAG}.log"
}

# Setting 1: all eigenvalues of W_v are negative.
# run hc-2s-s1-case1-96l                  config/train_fineweb10B_hc_2s_s1_case1_96l_partial10_constrained.py
run hc-2s-s1-case2-96l                  config/train_fineweb10B_hc_2s_s1_case2_96l_partial10_constrained.py
run hc-2s-s1-case3-96l                  config/train_fineweb10B_hc_2s_s1_case3_96l_partial10_constrained.py
run hc-2s-s1-case4-96l                  config/train_fineweb10B_hc_2s_s1_case4_96l_partial10_constrained.py

# Setting 2: at least one eigenvalue of W_v is positive.
run hc-2s-s2-case1-96l                  config/train_fineweb10B_hc_2s_s2_case1_96l_partial10_constrained.py
run hc-2s-s2-case2-96l                  config/train_fineweb10B_hc_2s_s2_case2_96l_partial10_constrained.py
run hc-2s-s2-case3-96l                  config/train_fineweb10B_hc_2s_s2_case3_96l_partial10_constrained.py
run hc-2s-s2-case4-96l                  config/train_fineweb10B_hc_2s_s2_case4_96l_partial10_constrained.py
