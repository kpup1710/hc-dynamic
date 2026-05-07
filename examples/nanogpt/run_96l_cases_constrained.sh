#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="${NPROC:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
ATTN_CASE_LR_SCALE="${ATTN_CASE_LR_SCALE:-1.0}"
WANDB_PROJECT="${WANDB_PROJECT:-mhc-nanogpt-96l-token-cases-constrained}"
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
    attn_case_constraint_lr_scale="${ATTN_CASE_LR_SCALE}" \
    wandb_run_name="${name}-${DIM_TAG}" wandb_project="${WANDB_PROJECT}" \
    2>&1 | tee "logs/${name}-${DIM_TAG}.log"
}

run hc-free-96l                  config/train_fineweb10B_hc_free_96l.py
run hc-s1-case1-96l-constrained config/train_fineweb10B_hc_s1_case1_96l_constrained_learnable.py
run hc-s1-case2-96l-constrained config/train_fineweb10B_hc_s1_case2_96l_constrained_learnable.py
run hc-s1-case3-96l-constrained config/train_fineweb10B_hc_s1_case3_96l_constrained_learnable.py
run hc-s1-case4-96l-constrained config/train_fineweb10B_hc_s1_case4_96l_constrained_learnable.py
run hc-s1-case5-96l-constrained config/train_fineweb10B_hc_s1_case5_96l_constrained_learnable.py
run hc-s2-case1-96l-constrained config/train_fineweb10B_hc_s2_case1_96l_constrained_learnable.py
run hc-s2-case2-96l-constrained config/train_fineweb10B_hc_s2_case2_96l_constrained_learnable.py
run hc-s2-case3-96l-constrained config/train_fineweb10B_hc_s2_case3_96l_constrained_learnable.py
run hc-s2-case4-96l-constrained config/train_fineweb10B_hc_s2_case4_96l_constrained_learnable.py
run hc-free-96l                  config/train_fineweb10B_hc_free_96l.py
