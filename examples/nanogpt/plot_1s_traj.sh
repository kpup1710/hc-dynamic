#!/usr/bin/env bash
set -euo pipefail

NANOGPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${NANOGPT_DIR}/../.." && pwd)"

cd "${REPO_ROOT}"

CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate mhc

BATCH_SIZE="${BATCH_SIZE:-5}"
PLOT_LAYER_STRIDE="${PLOT_LAYER_STRIDE:-8}"
DEVICE="${DEVICE:-cpu}"
NORMAL_PCA="${NORMAL_PCA:-0}"
EXTREME_S1_H="${EXTREME_S1_H:-1}"
EXTREME_S1_REST_H="${EXTREME_S1_REST_H:--5.0}"
EXTREME_S1_CASE2_C0="${EXTREME_S1_CASE2_C0:--1000.0}"
EXTREME_S1_CASE4_H0="${EXTREME_S1_CASE4_H0:-5.0}"
OUT_DIR="${OUT_DIR:-${NANOGPT_DIR}/analysis/96l_partial10_token_coalescence_attention_only_extreme_h}"

EXTRA_ARGS=(--unit-pca-only)
if [[ "${NORMAL_PCA}" == "1" ]]; then
  EXTRA_ARGS=()
fi
if [[ "${EXTREME_S1_H}" == "1" ]]; then
  EXTRA_ARGS+=(
    --extreme-s1-h
    --extreme-s1-rest-h "${EXTREME_S1_REST_H}"
    --extreme-s1-case2-c0 "${EXTREME_S1_CASE2_C0}"
    --extreme-s1-case4-h0 "${EXTREME_S1_CASE4_H0}"
  )
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python "${REPO_ROOT}/hc_96l_partial10_token_coalescence_analysis.py" \
  --device "${DEVICE}" \
  --forward-mode attention_only \
  --first-n-tokens 10 \
  --batch-size "${BATCH_SIZE}" \
  --plot-layer-stride "${PLOT_LAYER_STRIDE}" \
  --combined-plots-only \
  --endpoint-threshold 1.0 \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"

# After `conda activate mhc`, an equivalent manual command is:
# CUDA_VISIBLE_DEVICES=2 python hc_96l_partial10_token_coalescence_analysis.py \
#   --device cuda \
#   --forward-mode attention_only \
#   --first-n-tokens 10 \
#   --batch-size 8 \
#   --plot-layer-stride 8 \
#   --unit-pca-only \
#   --extreme-s1-h \
#   --endpoint-threshold 1.0 \
#   --out-dir examples/nanogpt/analysis/96l_partial10_token_coalescence_attention_only_extreme_h
