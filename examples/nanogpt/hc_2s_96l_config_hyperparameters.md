# Manifold-Constrained Hyper-Connections: 2-Stream Stability Analysis and Experimental Configuration

## 1. Notation

We adopt the following notation throughout.

| Symbol | Definition |
|---|---|
| $V \equiv W_V$ | Value projection matrix |
| $\lambda_{\max}$ | Largest eigenvalue of $V^\top$ |
| $W = W_q^\top W_k$ | Query–key interaction matrix (unconstrained) |
| $L$ | Sequence length (number of tokens) |
| $H = \begin{pmatrix} h_{11} & h_{12} \\ h_{21} & h_{22} \end{pmatrix}$ | Hyper-connection matrix, shared across all layers and tokens |
| $\alpha_1, \alpha_2,\, \beta_1, \beta_2 > 0$ | Stream mixing and output scaling scalars, shared across all layers and tokens |
| $C_0$ | Effective coupling coefficient (see below) |

The coupling coefficient is defined as

$$C_0 = \beta_1 \alpha_1 (h_{22}-1) + \beta_2 \alpha_1 h_{12} + \beta_1 \alpha_2 h_{21} + \beta_2 \alpha_2 (h_{11}-1).$$

---

## 2. Model: Two-Stream Shared Hyper-Connection (SHC)

Let $X_1^{(\ell)}, X_2^{(\ell)} \in \mathbb{R}^{L \times d}$ denote the two residual streams at layer $\ell$. The two-stream SHC update rule is

$$X_1^{(\ell+1)} = h_{11}\,X_1^{(\ell)} + h_{12}\,X_2^{(\ell)} + \beta_1\;\mathrm{Layer}\!\left(\alpha_1 X_1^{(\ell)} + \alpha_2 X_2^{(\ell)},\;\bigl\{\alpha_1 X_1^{(k)} + \alpha_2 X_2^{(k)}\bigr\}_{k=1}^{L}\right),$$

$$X_2^{(\ell+1)} = h_{21}\,X_1^{(\ell)} + h_{22}\,X_2^{(\ell)} + \beta_2\;\mathrm{Layer}\!\left(\alpha_1 X_1^{(\ell)} + \alpha_2 X_2^{(\ell)},\;\bigl\{\alpha_1 X_1^{(k)} + \alpha_2 X_2^{(k)}\bigr\}_{k=1}^{L}\right),$$

for $\ell = 1, \ldots, L$. The shared $\mathrm{Layer}(\cdot)$ applies the same attention–FFN block to both streams simultaneously via a mixed input, with $H$, $\alpha$, and $\beta$ fixed and non-learnable.

---

## 3. Stability Analysis

The linearized fixed-point dynamics of the above system admit a complete classification in terms of the spectral properties of $H$ and $W_V$. We consider two spectral regimes for $W_V$.

### 3.1 Setting 1: All Eigenvalues of $V^\top$ Negative

This corresponds to a purely dissipative value projection, i.e., $\lambda_{\max} < 0$.

- **Case 1.1** *(Asymptotic stability)*:  
  $\mathrm{tr}(H) < 0$ and $\det(H) > \max\!\bigl(0,\,-\lambda_{\min} C_0\bigr)$.

- **Case 1.2** *(Static bifurcation)*:  
  $\det(H) = \max\!\bigl(0,\,-\lambda_{\min} C_0\bigr)$ and $\mathrm{tr}(H) < 0$.

- **Case 1.3** *(Hopf bifurcation)*:  
  $\mathrm{tr}(H) = 0$ and $\det(H) > \max\!\bigl(0,\,-\lambda_{\min} C_0\bigr)$.

- **Case 1.4** *(Instability)*:  
  $\mathrm{tr}(H) > 0$ or $\det(H) < \max\!\bigl(0,\,-\lambda_{\min} C_0\bigr)$.

### 3.2 Setting 2: At Least One Eigenvalue of $V^\top$ Positive

This corresponds to a partially expansive value projection, with $\lambda_{\max} > 0$ and remaining eigenvalues negative.

- **Case 2.1** *(Asymptotic stability)*:  
  $\mathrm{tr}(H) < -\lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2)$ and $\det(H) > \max\!\bigl(0,\,-\lambda_{\max} C_0,\,-\lambda_{\min} C_0\bigr)$.

- **Case 2.2** *(Static bifurcation)*:  
  $\det(H) = \max\!\bigl(0,\,-\lambda_{\max} C_0,\,-\lambda_{\min} C_0\bigr)$ and $\mathrm{tr}(H) < -\lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2)$.

- **Case 2.3** *(Hopf bifurcation)*:  
  $\mathrm{tr}(H) = -\lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2)$ and $\det(H) > \max\!\bigl(0,\,-\lambda_{\max} C_0,\,-\lambda_{\min} C_0\bigr)$.

- **Case 2.4** *(Instability)*:  
  $\det(H) < \max\!\bigl(0,\,-\lambda_{\max} C_0,\,-\lambda_{\min} C_0\bigr)$ or $\mathrm{tr}(H) > -\lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2)$.

---

## 4. Experimental Configuration

To empirically probe each stability regime, we train a 96-layer GPT-style language model on FineWeb-10B under all eight cases above. Each run is defined by a base configuration shared across experiments plus a per-case override specifying $H$ and the $W_V$ constraint regime. We describe both levels below.

### 4.1 Shared Hyperparameters

All runs inherit the following settings, which together instantiate the theoretical model from Section 2.

**Stream architecture.**

| Parameter | Value | Correspondence |
|---|---|---|
| `hc_num_streams` | `2` | Two residual streams $X_1, X_2$ |
| `hc_num_fracs` | `1` | Single hyper-connection fraction |
| `hc_disable` | `False` | Hyper-connections active |
| `shc_2s_dynamics` | `True` | Activates the SHC two-stream residual path |

**Mixing and scaling scalars.**

| Parameter | Value | Correspondence |
|---|---|---|
| `shc_2s_alpha` | `(0.5, 0.5)` | $(\alpha_1, \alpha_2)$; must satisfy $\alpha_i > 0$ |
| `shc_2s_beta` | `(0.5, 0.5)` | $(\beta_1, \beta_2)$; must satisfy $\beta_i > 0$ |

**Constraint enforcement.**

| Parameter | Value | Description |
|---|---|---|
| `shc_2s_constrained_n` | `10` | Enforces the $H$-stability constraint over the first $n$ tokens at each forward pass; setting `0` applies to the full sequence |
| `shc_2s_constraint_eps` | `1e-6` | Numerical tolerance $\varepsilon$ for strict inequality verification at model initialization |

**Disabled legacy paths** (superseded by the two-stream SHC formulation).

| Parameter | Value |
|---|---|
| `attn_case_dynamics` | `False` |
| `attn_case_constrained_learnable` | `False` |
| `attn_h_correction_n` | `0` |

**Query–key constraint.** The product $W_q^\top W_k$ is left unconstrained (`positive_symmetric_qk = False`), consistent with the theoretical model in which $W$ carries no stability-relevant constraint.

### 4.2 Value Matrix ($W_V$) Spectral Constraint

The stability conditions depend on $\lambda_{\max}$, which must be determined before training. We fix the spectrum of $W_V$ through one of two parameterizations, selected per setting.

| Parameter | Setting 1 | Setting 2 | Semantics |
|---|---|---|---|
| `fixed_negative_identity_wv` | `True` | `False` | Pins $W_V = -I$, giving $\lambda_{\max} = -1$ across all heads |
| `fixed_spectrum_symmetric_wv` | `False` | `True` | Constrains $W_V$ to a fixed eigenvalue spectrum while allowing eigenvectors to vary |
| `wv_num_positive` | — | `1` | Number of positive eigenvalues; with one positive eigenvalue, $\lambda_{\max} = +1$ |
| `wv_constrained_n` | — | `10` | Number of leading tokens over which the spectral constraint is projected |

The model resolves $\lambda_{\max}$ deterministically at construction: $\lambda_{\max} = -1$ when `fixed_negative_identity_wv = True` or `wv_num_positive = 0`; $\lambda_{\max} = +1$ when `fixed_spectrum_symmetric_wv = True` and `wv_num_positive` $\geq 1$.

### 4.3 Hyper-Connection Matrix $H$ Per Case

The matrix $H \in \mathbb{R}^{2 \times 2}$ is fixed at initialization, non-learnable, and shared identically across all layers and all token positions. Each entry is chosen to place the system in the desired stability regime.

**Setting 1** — $\lambda_{\max} = -1$ (all eigenvalues of $V^\top$ negative).

| Case | Config key (`shc_2s_case`) | $H$ | $\mathrm{tr}(H)$ | $\det(H)$ | Regime |
|---|---|---|---|---|---|
| 1.1 | `s1_case1` | $\begin{pmatrix}-0.6 & 0.1 \\ 0.1 & -0.5\end{pmatrix}$ | $-1.1$ | $0.29$ | Asymptotically stable |
| 1.2 | `s1_case2` | $\begin{pmatrix}-0.5 & 0.0 \\ 0.0 & 0.0\end{pmatrix}$ | $-0.5$ | $0.0$ | Static bifurcation |
| 1.3 | `s1_case3` | $\begin{pmatrix}0.0 & 0.5 \\ -0.5 & 0.0\end{pmatrix}$ | $0.0$ | $0.25$ | Hopf bifurcation |
| 1.4 | `s1_case4` | $\begin{pmatrix}0.2 & 0.0 \\ 0.0 & 0.1\end{pmatrix}$ | $0.3$ | $0.02$ | Unstable |

**Setting 2** — $\lambda_{\max} = +1$ (`wv_num_positive = 1`; one positive eigenvalue of $V^\top$).

| Case | Config key (`shc_2s_case`) | $H$ | $\mathrm{tr}(H)$ | $\det(H)$ | Regime |
|---|---|---|---|---|---|
| 2.1 | `s2_case1` | $\begin{pmatrix}-1.1 & 0.0 \\ 0.0 & -1.1\end{pmatrix}$ | $-2.2$ | $1.21$ | Asymptotically stable |
| 2.2 | `s2_case2` | $\begin{pmatrix}-1.0 & 0.0 \\ 0.0 & -1.0\end{pmatrix}$ | $-2.0$ | $1.0$ | Static bifurcation |
| 2.3 | `s2_case3` | $\begin{pmatrix}-0.25 & -0.8 \\ 0.8 & -0.25\end{pmatrix}$ | $-0.5$ | $0.7025$ | Hopf bifurcation |
| 2.4 | `s2_case4` | $\begin{pmatrix}0.1 & 0.8 \\ 0.8 & 0.1\end{pmatrix}$ | $0.2$ | $-0.63$ | Unstable |

### 4.4 Constraint Verification at Initialization

To guarantee that each experiment is initialized in the claimed stability regime, the model evaluates the following scalar quantities before any gradient update:

$$\mathrm{tr}(H) = h_{11} + h_{22}, \qquad \det(H) = h_{11}h_{22} - h_{12}h_{21},$$

$$C_0 = \beta_1\alpha_1\,(h_{22} - 1 + h_{21}) + \beta_2\alpha_2\,(h_{11} - 1 + h_{12}),$$

$$\tau^* = \lambda_{\max}\,(\beta_1\alpha_1 + \beta_2\alpha_2).$$

Under the shared defaults $\alpha_1 = \alpha_2 = \beta_1 = \beta_2 = 0.5$, the trace threshold reduces to $\tau^* = 0.5\,\lambda_{\max}$. A hard error is raised at construction if the specified $H$ fails to satisfy the inequalities of the declared case to within tolerance $\varepsilon = 10^{-6}$, preventing silent misconfiguration of the stability regime.
