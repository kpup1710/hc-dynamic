# Manifold-Constrained Hyper-Connections: 1-Stream Stability Analysis and Experimental Configuration

## 1. Notation

| Symbol | Definition |
|---|---|
| $V \equiv W_V$ | Value projection matrix |
| $\lambda_{\max}$ | Largest eigenvalue of $V^\top$ |
| $W = W_q^\top W_k$ | Query–key interaction matrix (unconstrained) |
| $L$ | Sequence length (number of tokens) |
| $h_\ell \in \mathbb{R}$ | Scalar hyper-connection coefficient for token position $\ell$ |
| $\alpha_\ell,\, \beta_\ell > 0$ | Per-token input mixing and output scaling scalars |

---

## 2. Model: One-Stream Hyper-Connection

Let $X_\ell(k) \in \mathbb{R}^d$ denote the hidden state at token position $\ell$ and layer $k$. The one-stream hyper-connection update rule is

$$X_\ell(k+1) = h_\ell\, X_\ell(k) + \beta_\ell\;\mathrm{Layer}\!\left(\alpha_\ell X_\ell(k),\; \bigl\{\alpha_i X_i(k)\bigr\}_{i=1}^{L}\right), \qquad \ell = 1, \ldots, L,$$

where $\mathrm{Layer}(\cdot)$ is the standard attention–FFN block shared across all token positions, and the scalars $h_\ell$, $\alpha_\ell$, $\beta_\ell$ are fixed per token position and shared across layers.

---

## 3. Stability Analysis

The fixed-point behavior of the above iteration is fully characterized by the spectral properties of $W_V$ and the token-wise scalar $h_\ell$. We consider two spectral regimes for $W_V$.

### 3.1 Setting 1: All Eigenvalues of $V^\top$ Negative

This corresponds to a purely dissipative value projection, $\lambda_{\max} < 0$.

- **Case 1.1** *(Asymptotic convergence)*:  
  $h_\ell < 1$ for all $\ell = 1, \ldots, L$.

- **Case 1.2** *(Convergence with one supercritical token)*:  
  $h_1 > 1$,  $h_\ell < 1$ for $\ell = 2, \ldots, L$, and
  $$\sum_{i=1}^{L} \frac{\alpha_i \beta_i}{1 - h_i} < \frac{L}{\lambda_{\max}}.$$

- **Case 1.3** *(Critical — boundary of convergence)*:  
  $h_1 > 1$,  $h_\ell < 1$ for $\ell = 2, \ldots, L$, and
  $$\sum_{i=1}^{L} \frac{\alpha_i \beta_i}{1 - h_i} = \frac{L}{\lambda_{\max}}.$$

- **Case 1.4** *(Divergence — sum exceeds threshold)*:  
  $h_1 > 1$, $h_\ell < 1$ for $\ell = 2, \ldots, L$, and
  $$\sum_{i=1}^{L} \frac{\alpha_i \beta_i}{1 - h_i} > \frac{L}{\lambda_{\max}}.$$

- **Case 1.5** *(Divergence — multiple supercritical tokens)*:  
  $n = \#\{\ell : h_\ell > 1\} \geq 2$ (free choice of $n \geq 2$).

### 3.2 Setting 2: At Least One Eigenvalue of $V^\top$ Positive

This corresponds to a partially expansive value projection, with $\lambda_{\max} > 0$ and all remaining eigenvalues negative.

- **Case 2.1** *(Asymptotic convergence)*:  
  $h_\ell < 1$ for all $\ell$, and
  $$\sum_{i=1}^{L} \frac{\alpha_i \beta_i}{1 - h_i} < \frac{L}{\lambda_{\max}}.$$

- **Case 2.2** *(Critical — boundary of convergence)*:  
  $h_\ell < 1$ for all $\ell$, and
  $$\sum_{i=1}^{L} \frac{\alpha_i \beta_i}{1 - h_i} = \frac{L}{\lambda_{\max}}.$$

- **Case 2.3** *(Divergence — sum exceeds threshold)*:  
  $h_\ell < 1$ for all $\ell$, and
  $$\sum_{i=1}^{L} \frac{\alpha_i \beta_i}{1 - h_i} > \frac{L}{\lambda_{\max}}.$$

- **Case 2.4** *(Divergence — free choice)*:  
  $m = \#\{\ell : h_\ell < 1\} \geq 1$ (free choice of $m \geq 1$).

---

## 4. Experimental Configuration

To probe each stability regime empirically, we train a 96-layer GPT-style language model on FineWeb-10B under all nine cases above. Three families of experimental variants are defined: a full-sequence fixed variant, a partial-sequence constrained-learnable variant (applied over the first 10 token positions), and a constrained-learnable full-sequence variant. All runs share the base architecture described below.

### 4.1 Training Setup

#### Hardware and parallelism

All runs are launched via `torchrun --standalone --nproc_per_node=<N>` with PyTorch DDP. The effective batch size in tokens is independent of GPU count:

$$\text{tokens per step} = \texttt{gradient\_accumulation\_steps}_{\text{total}} \times \texttt{batch\_size} \times \texttt{block\_size}.$$

When $N > 1$ GPUs are used, `gradient_accumulation_steps` is divided evenly across ranks, leaving the per-step token count unchanged.

#### Model architecture

| Parameter | Value | Notes |
|---|---|---|
| `n_layer` | 96 | |
| `n_head` | 6 | |
| `n_embd` | 150 | |
| `block_size` | 1024 | context length / sequence length $L$ |
| `dropout` | 0.0 | |
| `bias` | `False` | |
| `dtype` | bfloat16 | |
| Total parameters | ~20 M | GPT-2 small style |

#### Optimizer

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| `learning_rate` | 6 × 10⁻⁴ |
| `min_lr` | 6 × 10⁻⁵ |
| `weight_decay` | 0.1 |
| `beta1` | 0.9 |
| `beta2` | 0.95 |
| `grad_clip` | 1.0 |

#### Learning rate schedule

Cosine decay with linear warm-up:

| Parameter | Value |
|---|---|
| `warmup_iters` | 2 000 |
| `lr_decay_iters` | 20 000 |
| Peak LR | 6 × 10⁻⁴ |
| Final LR | 6 × 10⁻⁵ (10× decay) |

#### Token budget

Two batch configurations are used across the experimental variants:

| Variant family | `batch_size` | `block_size` | `gradient_accumulation_steps` | `max_iters` | Tokens per step | **Total tokens** |
|---|---|---|---|---|---|---|
| Full-sequence fixed (S1/S2 case configs) | 64 | 1 024 | 1 | 20 000 | 65 536 | **~1.31 B** |
| Partial-constrained learnable (partial10) | 64 | 1 024 | 2 | 20 000 | 131 072 | **~2.62 B** |

The partial-constrained variants double `gradient_accumulation_steps` to compensate for the additional backward-pass overhead of the constrained-learnable $h$ projection.

### 4.2 Value Matrix ($W_V$) Spectral Constraint

The stability conditions require knowledge of $\lambda_{\max}$ before training. We fix the spectrum of $W_V$ through one of two parameterizations.

| Parameter | Setting 1 | Setting 2 | Semantics |
|---|---|---|---|
| `fixed_spectrum_symmetric_wv` | `True` | `True` | Constrains $W_V$ to a fixed eigenvalue spectrum; eigenvectors remain free |
| `wv_num_positive` | `0` | `1` | Number of positive eigenvalues; gives $\lambda_{\max} = -1$ (S1) or $\lambda_{\max} = +1$ (S2) |
| `fixed_negative_identity_wv` | `False` | `False` | Not used in these runs (spectrum is free up to sign) |
| `positive_symmetric_qk` | `False` | `False` | $W_q^\top W_k$ left unconstrained |

For the partial-constrained variants (Section 4.4), Setting 2 additionally sets `wv_constrained_n = 10` to enforce the spectral constraint only over the first 10 token positions, matching the window over which $h$ is enforced.

### 4.3 Token-wise $h$ Values — Full-Sequence Fixed Variants

In these runs, `attn_case_dynamics = True` and `attn_case_trainable = False`. The vectors $h = (h_1, \ldots, h_L)$, $\alpha = (1, \ldots, 1)$, $\beta = (1, \ldots, 1)$ are fixed constants applied over all $L = 1024$ token positions.

The stability sum simplifies to $\Sigma = \sum_{i=1}^{L} \frac{1}{1 - h_i}$ (since $\alpha_i = \beta_i = 1$), and the threshold is $L / \lambda_{\max}$.

**Setting 1** — $\lambda_{\max} = -1$, threshold $= -L = -1024$.

| Case | Regime | $h$ construction | $\Sigma$ vs threshold |
|---|---|---|---|
| 1.1 | Convergence | $h_\ell = 0.9$ for all $\ell$ | $\Sigma = \frac{L}{0.1} = 10240$; threshold $= -1024$ — all $h < 1$ condition satisfied |
| 1.2 | Convergence (one supercritical) | $h_1 = 1 + \tfrac{1}{L + \Sigma_{\text{rest}} + 1}$; $h_{\ell \geq 2} = 0.9$ | $\Sigma < -L$ |
| 1.3 | Critical | $h_1 = 1 + \tfrac{1}{L + \Sigma_{\text{rest}}}$; $h_{\ell \geq 2} = 0.9$ | $\Sigma = -L$ |
| 1.4 | Divergence | $h_1 = 1.1$; $h_{\ell \geq 2} = 0.9$ | $\Sigma > -L$ |
| 1.5 | Divergence | $h_1 = 1.1$, $h_2 = 1.05$; $h_{\ell \geq 3} = 0.9$ | $n = 2 \geq 2$ supercritical tokens |

**Setting 2** — $\lambda_{\max} = +1$, threshold $= +L = +1024$.

| Case | Regime | $h$ construction | $\Sigma$ vs threshold |
|---|---|---|---|
| 2.1 | Convergence | $h_\ell = -0.01$ for all $\ell$ | $\Sigma \approx 0.99 L < L$ |
| 2.2 | Critical | $h_1 = 1 - \tfrac{1}{L - \Sigma_{\text{rest}}}$; $h_{\ell \geq 2} = 0.0$ | $\Sigma = L$ |
| 2.3 | Divergence | $h_\ell = 0.9$ for all $\ell$ | $\Sigma = 10L > L$ |
| 2.4 | Divergence | $h_1 = 0.5$; $h_{\ell \geq 2} = 1.1$ | $m = 1$ subcritical token ($h_1 < 1$) |

### 4.4 Partial-Constrained Learnable Variants (First 10 Token Positions)

To isolate the effect of stability regime on learning dynamics while keeping most token positions unconstrained, a second family of experiments applies the $h$-constraint only over positions $\ell = 1, \ldots, 10$ (`attn_h_correction_n = 10`). These runs use `attn_case_constrained_learnable = True` with `attn_case_h_only = True` (alpha and beta are fixed at 1.0), so only $h$ is projected to satisfy the case inequalities during training.

With $n = 10$, $\alpha_i = \beta_i = 1$, and $\lambda_{\max} = \pm 1$, the threshold is $\pm 10$.

**Setting 1** — $\lambda_{\max} = -1$, threshold $= -10$. Base config: `train_fineweb10B_hc_vwonly_96l.py` (fixes $W_V = -I$).

| Case | `attn_case_constraint_case` | $h$ initialization | Constraint satisfied |
|---|---|---|---|
| 1.1 | `s1_case1` | $(0.9,\, 0.9,\, \ldots)_{10}$ | All $h_i < 1$; $c_i = 10 > 0$ for all $i$ |
| 1.2 | `s1_case2` | $(1.001,\, 0.9,\, \ldots)_{10}$ | $c_0 = -1000$, $c_{1:9} = 10$; $\Sigma = -910 < -10$ |
| 1.3 | `s1_case3` | $(1.01,\, 0.9,\, \ldots)_{10}$ | $c_0 = -100$, $c_{1:9} = 10$; $\Sigma = -10$ exactly |
| 1.4 | `s1_case4` | $(1.1,\, 0.9,\, \ldots)_{10}$ | $c_0 = -10$, $c_{1:9} = 10$; $\Sigma = 80 > -10$ |
| 1.5 | `s1_case5` | $(1.1,\, 1.1,\, 0.9,\, \ldots)_{10}$ | $n = 2$ tokens with $h > 1$ |

**Setting 2** — $\lambda_{\max} = +1$, threshold $= +10$. Overrides to `fixed_spectrum_symmetric_wv = True`, `wv_num_positive = 1`, `wv_constrained_n = 10`.

| Case | `attn_case_constraint_case` | $h$ initialization | Constraint satisfied |
|---|---|---|---|
| 2.1 | `s2_case1` | $(-0.01,\, \ldots,\, -0.01)_{10}$ | All $h_i < 1$; $\Sigma \approx 9.9 < 10$ |
| 2.2 | `s2_case2` | $(0.0,\, \ldots,\, 0.0)_{10}$ | All $h_i < 1$; $c_i = 1$; $\Sigma = 10$ exactly |
| 2.3 | `s2_case3` | $(0.5,\, \ldots,\, 0.5)_{10}$ | All $h_i < 1$; $c_i = 2$; $\Sigma = 20 > 10$ |
| 2.4 | `s2_case4` | $(0.5,\, 1.1,\, \ldots,\, 1.1)_{10}$ | $m = 1$ subcritical token; $c_0 = 2 > 0$ |

Shared constraint parameters across all partial-constrained runs:

| Parameter | Value | Description |
|---|---|---|
| `attn_case_constraint_eps` | `1e-6` | Numerical tolerance $\varepsilon$ for strict inequality checks |
| `attn_case_constraint_cmin` | `1e-3` | Minimum margin $c_{\min}$ enforced away from case boundaries |
| `attn_case_constraint_lr_scale` | `1.0` | Learning-rate scale applied to the constrained $h$ parameters |
| `gradient_accumulation_steps` | `2` | Doubled relative to base (effective batch size unchanged) |

### 4.5 Constraint Quantity $c_i$

The stability sum in Sections 3.1–3.2 can be rewritten in terms of a per-token scalar

$$c_i = \frac{\alpha_i \beta_i}{1 - h_i},$$

which is positive when $h_i < 1$ and negative when $h_i > 1$. The stability condition becomes

$$\sum_{i=1}^{n} c_i \;\lessgtr\; \frac{n}{\lambda_{\max}},$$

where the inequality direction distinguishes convergence ($<$), criticality ($=$), and divergence ($>$). At initialization the model verifies this condition to within tolerance $\varepsilon$; a hard error is raised if it is violated, preventing silent misconfiguration of the stability regime.
