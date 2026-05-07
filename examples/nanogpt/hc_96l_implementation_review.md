# HC 96-Layer Token-Indexed Case Implementation Review

This note summarizes the intended implementation of the 96-layer HC case configs derived from `examples/nanogpt/hc_96l_config_hyperparameters.md`.

## Source Contract

The markdown defines:

- `V`: value projection matrix, i.e. `W_v`.
- `lambda_max`: greatest eigenvalue of `V^T`.
- `W = W_q^T W_k`, with no constraint on `W`.
- `L = # tokens`.
- The token-indexed dynamics:

```text
X_l(k+1) = h_l X_l(k) + beta_l Layer(alpha_l X_l, {alpha_i X_i}_{i=1}^L)
```

Important interpretation:

- The index `i` or `l` in `h_i`, `alpha_i`, and `beta_i` is the token index, not the layer index.
- Therefore `alpha`, `h`, and `beta` vectors should have length `block_size`, not `n_layer`.
- Equality and inequality cases must hold throughout training, not only at initialization.

## Model Changes

File: `examples/nanogpt/model.py`

### Constrained Value Projection Paths

Added/used constrained `W_v` implementations:

- `NegativeSymmetricValueProjection`
  - Learnable negative-definite symmetric `W_v`.
  - Eigenvalue magnitudes can change.
  - Not used for the final guaranteed 96-layer cases.

- `SignedSymmetricValueProjection`
  - Learnable symmetric `W_v` with fixed inertia.
  - Eigenvalue signs are fixed, but magnitudes can change.
  - Not sufficient for guaranteed equality/inequality cases because `lambda_max` can drift.

- `FixedSpectrumSymmetricValueProjection`
  - Final path used for the 96-layer case configs.
  - Implements:

```text
W_v = Q diag(lambda) Q^T
Q = exp(A - A^T)
```

  - `Q` is learnable through `A`.
  - `diag(lambda)` is fixed as a buffer.
  - Therefore `W_v` is still trainable through eigenvectors, while its eigenvalues and `lambda_max` remain fixed throughout training.

### Fixed `lambda_max`

For the final configs:

- Setting 1 uses `wv_num_positive = 0`.
  - All eigenvalues of `W_v` are negative throughout training.
  - `lambda_max = -1` throughout training.

- Setting 2 uses `wv_num_positive = 1`.
  - One eigenvalue of `W_v` is positive throughout training.
  - All other eigenvalues are negative.
  - `lambda_max = 1` throughout training.

### Unconstrained `W_q^T W_k`

The markdown says `W = W_q^T W_k` has no constraint.

For the new configs:

```python
positive_symmetric_qk = False
```

When constrained `W_v` is enabled with unconstrained Q/K, attention uses:

```python
c_qk = nn.Linear(n_embd, 2 * n_embd)
c_v = FixedSpectrumSymmetricValueProjection(...)
```

So Q/K are learned freely while only `W_v` is constrained.

### Token-Wise `alpha`, `h`, and `beta`

Added explicit config/model support for:

```python
attn_case_alpha_values
attn_case_h_values
attn_case_beta_values
```

Each can be:

- scalar length `1`,
- token-wise length `block_size`,
- legacy layer-wise length `n_layer`.

The 96-layer configs use token-wise length `block_size`.

During forward pass, token-wise values are broadcast as:

```text
(1, T, 1)
```

The attention residual path implements:

```text
X_i_next = h_i * X_i + beta_i * Layer(alpha_i * X_i, {alpha_j * X_j})
```

In code, this is implemented by feeding `alpha * x` into the attention branch, then scaling the branch output by `beta`.

## Train Script Changes

File: `examples/nanogpt/train.py`

Added config plumbing for:

```python
negative_symmetric_wv
wv_negdef_eps
fixed_negative_identity_wv
fixed_spectrum_symmetric_wv
signed_symmetric_wv
wv_num_positive
positive_symmetric_qk
attn_case_dynamics
attn_case_alpha_values
attn_case_h_values
attn_case_beta_values
attn_case_trainable
```

These are:

- configurable through nanoGPT config files,
- passed into `GPTConfig`,
- written to effective config,
- logged to wandb.

## New 96-Layer Configs

Files:

```text
examples/nanogpt/config/train_fineweb10B_hc_s1_case1_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s1_case2_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s1_case3_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s1_case4_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s1_case5_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s2_case1_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s2_case2_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s2_case3_96l.py
examples/nanogpt/config/train_fineweb10B_hc_s2_case4_96l.py
```

Common settings:

```python
n_layer = 96
num_tokens = block_size
positive_symmetric_qk = False
attn_case_dynamics = True
attn_case_trainable = False
attn_case_alpha_values = tuple([1.0] * num_tokens)
attn_case_beta_values = tuple([1.0] * num_tokens)
fixed_spectrum_symmetric_wv = True
signed_symmetric_wv = False
fixed_negative_identity_wv = False
negative_symmetric_wv = False
```

Because `attn_case_trainable = False`, `alpha_i`, `beta_i`, and `h_i` remain fixed throughout training.

Because `fixed_spectrum_symmetric_wv = True`, `lambda_max` remains fixed throughout training.

Therefore:

```text
sum_i alpha_i beta_i / (1 - h_i)
```

and:

```text
L / lambda_max
```

remain fixed throughout training.

## Setting 1

All eigenvalues of `V = W_v` are negative throughout training.

```python
wv_num_positive = 0
lambda_max = -1
```

Implemented cases:

- Case 1.1:
  - `h_i < 1` for all token positions.
  - Uses `h_i = -0.5`.

- Case 1.2:
  - `h_1 > 1`.
  - `h_i < 1` for `i >= 2`.
  - `sum_i alpha_i beta_i / (1 - h_i) < L / lambda_max`.

- Case 1.3:
  - `h_1 > 1`.
  - `h_i < 1` for `i >= 2`.
  - `sum_i alpha_i beta_i / (1 - h_i) = L / lambda_max`.

- Case 1.4:
  - `h_1 > 1`.
  - `h_i < 1` for `i >= 2`.
  - `sum_i alpha_i beta_i / (1 - h_i) > L / lambda_max`.

- Case 1.5:
  - At least two token positions have `h_i > 1`.

## Setting 2

At least one eigenvalue of `V^T = W_v^T` is positive, and all others are negative, throughout training.

```python
wv_num_positive = 1
lambda_max = 1
```

Implemented cases:

- Case 2.1:
  - `h_i < 1` for all token positions.
  - `sum_i alpha_i beta_i / (1 - h_i) < L / lambda_max`.

- Case 2.2:
  - `h_i < 1` for all token positions.
  - `sum_i alpha_i beta_i / (1 - h_i) = L / lambda_max`.

- Case 2.3:
  - `h_i < 1` for all token positions.
  - `sum_i alpha_i beta_i / (1 - h_i) > L / lambda_max`.

- Case 2.4:
  - Free case with `m = #(h_i < 1) >= 1`.
  - Implemented with `m = 1`.

## Runner

File: `examples/nanogpt/run_96l_cases.sh`

Runs the nine new configs:

```bash
run hc-s1-case1-96l config/train_fineweb10B_hc_s1_case1_96l.py
run hc-s1-case2-96l config/train_fineweb10B_hc_s1_case2_96l.py
run hc-s1-case3-96l config/train_fineweb10B_hc_s1_case3_96l.py
run hc-s1-case4-96l config/train_fineweb10B_hc_s1_case4_96l.py
run hc-s1-case5-96l config/train_fineweb10B_hc_s1_case5_96l.py
run hc-s2-case1-96l config/train_fineweb10B_hc_s2_case1_96l.py
run hc-s2-case2-96l config/train_fineweb10B_hc_s2_case2_96l.py
run hc-s2-case3-96l config/train_fineweb10B_hc_s2_case3_96l.py
run hc-s2-case4-96l config/train_fineweb10B_hc_s2_case4_96l.py
```

Default wandb project:

```bash
mhc-nanogpt-96l-token-cases
```

## Verification Performed

Syntax check:

```bash
python -m py_compile \
  examples/nanogpt/model.py \
  examples/nanogpt/train.py \
  examples/nanogpt/config/train_fineweb10B_hc_s1_case1_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s1_case2_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s1_case3_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s1_case4_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s1_case5_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s2_case1_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s2_case2_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s2_case3_96l.py \
  examples/nanogpt/config/train_fineweb10B_hc_s2_case4_96l.py
```

Config sanity checks verified:

- `n_layer = 96`.
- `len(alpha) = len(h) = len(beta) = block_size = 1024`.
- `fixed_spectrum_symmetric_wv = True`.
- `signed_symmetric_wv = False`.
- Setting 1 uses `wv_num_positive = 0`.
- Setting 2 uses `wv_num_positive = 1`.
- Case sums are computed as:

```python
sum(alpha_i * beta_i / (1 - h_i))
```

and compared against:

```python
block_size / lambda_max
```

## Known Limitation

The local shell environment used for this implementation did not have `torch` installed, so full model instantiation was not run locally. Syntax checks and config execution checks were run.
