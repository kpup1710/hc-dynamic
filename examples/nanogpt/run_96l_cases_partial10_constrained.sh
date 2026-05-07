#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="${NPROC:-2}"
GRAD_ACCUM=2  # divided by world_size (NPROC=2) → 2 per rank
LR="6e-4"  # 2x base lr (6e-4)
WANDB_PROJECT="${WANDB_PROJECT:-mhc-nanogpt-96l-first10-constrained-26-04}"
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
    gradient_accumulation_steps="${GRAD_ACCUM}" \
    learning_rate="${LR}" \
    wandb_run_name="${name}-${DIM_TAG}" wandb_project="${WANDB_PROJECT}" \
    2>&1 | tee "logs/${name}-${DIM_TAG}.log"
}

# run hc-free-96l                          config/train_fineweb10B_hc_free_96l.py
# run hc-s1-case1-96l-partial10            config/train_fineweb10B_hc_s1_case1_96l_partial10_constrained.py
# run hc-s1-case2-96l-partial10            config/train_fineweb10B_hc_s1_case2_96l_partial10_constrained.py
# run hc-s1-case3-96l-partial10            config/train_fineweb10B_hc_s1_case3_96l_partial10_constrained.py
# run hc-s1-case4-96l-partial10            config/train_fineweb10B_hc_s1_case4_96l_partial10_constrained.py
# run hc-s1-case5-96l-partial10            config/train_fineweb10B_hc_s1_case5_96l_partial10_constrained.py
# run hc-s2-case1-96l-partial10            config/train_fineweb10B_hc_s2_case1_96l_partial10_constrained.py
# run hc-s2-case2-96l-partial10            config/train_fineweb10B_hc_s2_case2_96l_partial10_constrained.py
# run hc-s2-case3-96l-partial10            config/train_fineweb10B_hc_s2_case3_96l_partial10_constrained.py
run hc-s2-case4-96l-partial10            config/train_fineweb10B_hc_s2_case4_96l_partial10_constrained.py
