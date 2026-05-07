#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=2,3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="${NPROC:-2}"
WANDB_PROJECT="${WANDB_PROJECT:-mhc-nanogpt-48l-bigger-runs-4}"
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

# run baseline-48l  config/train_fineweb10B_48l.py
# run mhc-1s-48l  config/train_fineweb10B_mhc_1s_48l.py
# run hc-1s-48l     config/train_fineweb10B_hc_1s_48l.py
run hc-1s-negsymwv-48l config/train_fineweb10B_hc_1s_negsymwv_48l.py
# run hc-48l        config/train_fineweb10B_hc_48l.py
# run mhc-48l     config/train_fineweb10B_mhc_48l.py
# run vres-48l    config/train_fineweb10B_vres_48l.py
# run hc-1s-negsymwv-48l config/train_fineweb10B_hc_1s_negsymwv_48l.py
# run negsymwv-48l config/train_fineweb10B_negsymwv_48l.py
# run mhc-ortho-48l config/train_fineweb10B_mhc_48l.py mhc_h_res_proj="orthostochastic"
