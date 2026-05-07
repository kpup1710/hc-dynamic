## mHC (Manifold-Constrained Hyper-Connections)

Research implementation of **mHC** (DeepSeek; https://arxiv.org/abs/2512.24880) as a drop-in variant of **Hyper-Connections** (https://arxiv.org/abs/2409.19606).

### What we're building

A runnable PyTorch implementation of the mHC layer update

`x_{l+1} = H_l^{res} x_l + H_l^{post,T} F(H_l^{pre} x_l, W_l)`

with the key constraints:

- `H_res`: **doubly stochastic** (Birkhoff polytope; entries ≥ 0, rows sum to 1, cols sum to 1), via **Sinkhorn-Knopp**.
- `H_pre`, `H_post`: **non-negative** mixing maps.

### Implementation direction

Static per-layer matrices:
- learn `H_res_logits ∈ R^{s×s}` and project to `H_res` with Sinkhorn
- learn `H_pre_logits`, `H_post_logits` and map to non-negative weights (e.g. softmax)

This is a research prototype aimed at correctness + clarity, not the paper's systems optimizations.

### Running (nanoGPT on FineWeb10B)

Run from `examples/nanogpt/`. Adjust `--nproc_per_node` to match your GPU count.

**6-layer configs (~20M params):**
```bash
python train.py config/train_fineweb10B.py
python train.py config/train_fineweb10B_hc.py
python train.py config/train_fineweb10B_mhc.py
python train.py config/train_fineweb10B_vres.py
python train.py config/train_fineweb10B_vres_mhc.py
python train.py config/train_fineweb10B_cvres_mhc.py
```

**48-layer configs (~20M params):**
```bash
python train.py config/train_fineweb10B_48l.py
python train.py config/train_fineweb10B_hc_48l.py
python train.py config/train_fineweb10B_mhc_48l.py
python train.py config/train_fineweb10B_vres_48l.py
python train.py config/train_fineweb10B_vres_mhc_48l.py
python train.py config/train_fineweb10B_cvres_mhc_48l.py
```

**Multi-GPU example:**
```bash
torchrun --standalone --nproc_per_node=4 train.py config/train_fineweb10B_mhc_48l.py
```

#### HC dynamical-system case configs
The nanoGPT case configs are real-model analogues of `hc-simulation.md`.
They enforce:

- `V^T < 0` with `W_v = -I`, so `lambda_max = -1` exactly.
- `W > 0` with tied query/key projections, so `W_Q^T W_K = W_Q^T W_Q >= 0`.
- Optional explicit attention residual dynamics `x_next = h_l x + beta_l Attn(x)`.

Available controls/cases:

```text
train_fineweb10B_hc_vwonly_48l.py   # only V^T < 0 and W > 0, no explicit h case
train_fineweb10B_hc_case1_48l.py    # all h_l < 0
train_fineweb10B_hc_case2_48l.py    # one h_l > 1, inequality below threshold
train_fineweb10B_hc_case3_48l.py    # equality boundary
train_fineweb10B_hc_case4_48l.py    # inequality above threshold
train_fineweb10B_hc_case5_48l.py    # at least two h_l > 1

train_fineweb10B_hc_vwonly_96l.py
train_fineweb10B_hc_case1_96l.py
train_fineweb10B_hc_case2_96l.py
train_fineweb10B_hc_case3_96l.py
train_fineweb10B_hc_case4_96l.py
train_fineweb10B_hc_case5_96l.py
```

Run all 48-layer case/control configs:

```bash
cd examples/nanogpt
CUDA_VISIBLE_DEVICES=2,3 NPROC=2 ./run_48l_cases.sh
```

Run all 96-layer case/control configs:

```bash
cd examples/nanogpt
CUDA_VISIBLE_DEVICES=2,3 NPROC=2 ./run_96l_cases.sh
```

Run one config manually:

```bash
cd examples/nanogpt
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node=2 train.py \
  config/train_fineweb10B_hc_case3_96l.py \
  n_embd=150 n_head=6 out_dir=out-train_fineweb10B_hc_case3_96l-d150
```

After training, inspect token convergence on the held-out/test-like validation shard:

```bash
cd ../..
CUDA_VISIBLE_DEVICES=3 python -u examples/nanogpt/analyze_token_convergence.py \
  --ckpt examples/nanogpt/out-train_fineweb10B_hc_case3_96l-d150/ckpt.pt \
  --out-dir examples/nanogpt/analysis/hc_case3_96l_d150/attn_pre_val_5tok_gpu3 \
  --split val \
  --batch-size 8 \
  --block-size 5 \
  --device cuda \
  --capture attn_pre \
  --cauchy-eps 0.1,0.5,1.0,2.0,5.0 \
  --per-token-plots \
  --verbose
```

Important outputs:

```text
token_norms.png
consecutive_layer_delta_norms.png
cauchy_tail_diameter.png
per_token_plots/sequence_00_tokens.png
per_token_metrics.csv
```

#### Orthostochastic mHC option
mHC supports an orthostochastic H_res projection via Newton-Schulz. Set `mhc_h_res_proj = "orthostochastic"` in your config.

By default, configs use fixed Newton-Schulz coefficients (`ns_steps=5`, `ns_coeffs=(3.0, -3.2, 1.2)`). For research, `ns_coeffs` can also be a per-step schedule (tuple of `(a, b, c)` triplets); set `ns_steps = len(ns_coeffs)`.

#### Residual identity-mix (optional)
For an ablation that keeps residual routing close to identity, enable:
- `mhc_residual_identity_mix = True`
- `mhc_residual_alpha = 0.01`

This applies `H_res = (1-α) * I + α * S` where `S` is the projected matrix (Sinkhorn or orthostochastic) and `α` is learned.

#### Value residual (vRes) notes
- `train_fineweb10B_vres*.py` enables value residual only.
- `train_fineweb10B_vres_mhc*.py` combines vRes + mHC.
- `train_fineweb10B_cvres_mhc*.py` combines vRes + mHC with `v_residual_constrained=True` (convex mixing via softmax).

### Implemented research
- Value residual ablations with baseline/HC/mHC
- Combined vRes + mHC configs (unconstrained + constrained)
- H^res = `(1−α)*I + α*S` instead of full doubly stochastic
- Orthostochastic H_res projection (Newton-Schulz) as alternative to Sinkhorn-Knopp
- Opt-in Newton-Schulz coefficient schedule for orthostochastic projection


### Acknowledgements

Built using code snippets from `nanogpt`, `lucidrains/hyper-connections` and my own mHC implementation.

### License

Apache 2.0
