# Simulation Instructions: Bifurcation Diagram for a Two-Stream Attention-Coupled ODE

## Overview and Purpose


The goal is to produce **four bifurcation diagrams**. Each diagram plots the fixed points of the ODE (found by simulation) against a theoretically meaningful horizontal axis, with vertical lines marking the predicted critical values.


---

## 1. The Dynamical System

The state of the system consists of $L$ layers, each with two sub-states (streams). For layer $l = 1, \ldots, L$, the two sub-states are $X_1^{(l)}(t), X_2^{(l)}(t) \in \mathbb{R}^d$. Their time evolution is governed by the following ODE:

$$\frac{dX_1^{(l)}}{dt} = (h_{11} - 1)X_1^{(l)}(t) + h_{12} X_2^{(l)}(t) + \beta_1 V^\top \sum_{k=1}^{L} \text{softmax}\!\left(\tilde{X}^{(l)}(t)^\top W \tilde{X}^{(k)}(t)\right) \tilde{X}^{(k)}(t)$$

$$\frac{dX_2^{(l)}}{dt} = h_{21} X_1^{(l)}(t) + (h_{22} - 1)X_2^{(l)}(t) + \beta_2 V^\top \sum_{k=1}^{L} \text{softmax}\!\left(\tilde{X}^{(l)}(t)^\top W \tilde{X}^{(k)}(t)\right) \tilde{X}^{(k)}(t)$$

where the **attention input** of layer $l$ is:

$$\tilde{X}^{(l)}(t) = \alpha_1 X_1^{(l)}(t) + \alpha_2 X_2^{(l)}(t) \in \mathbb{R}^d$$

and the softmax over $L$ layers is the standard operation:

$$\text{softmax}(z_1, \ldots, z_L)_k = \frac{e^{z_k}}{\sum_{j=1}^{L} e^{z_j}}, \qquad z_k = \tilde{X}^{(l)}(t)^\top W \tilde{X}^{(k)}(t) \in \mathbb{R}$$

### Parameters

| Symbol | Type | Meaning |
|--------|------|---------|
| $d$ | integer | Embedding dimension |
| $L$ | integer | Number of layers |
| $h_{11}, h_{12}, h_{21}, h_{22}$ | scalars | Entries of local coupling matrix $H$ |
| $\alpha_1, \alpha_2$ | scalars | Attention mixing weights (shared across layers and streams) |
| $\beta_1, \beta_2$ | scalars | Attention output gains for stream 1 and stream 2 |
| $V \in \mathbb{R}^{d \times d}$ | symmetric matrix | Output projection matrix |
| $W \in \mathbb{R}^{d \times d}$ | symmetric matrix | Key-query interaction matrix |

### Key Derived Quantities

These quantities appear in the bifurcation conditions and must be computed from the parameters at each point in the sweep:

$$\text{tr}(H) = h_{11} + h_{22} - 2$$

$$\det(H) = (h_{11}-1)(h_{22}-1) - h_{12}h_{21}$$

$$\tilde{C}_0(H) = \beta_1\alpha_1(h_{22}-1+h_{21}) + \beta_2\alpha_2(h_{11}-1+h_{12})$$

$$\tilde{B}_d = \text{tr}(H) - \lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2)$$

$$\tilde{C}_d = \det(H) - \lambda_{\max}\,\tilde{C}_0(H)$$

where $\lambda_{\max}$ is the **largest eigenvalue of $V$**.

---

## 2. Fixed Global Parameters

Use the following values for all four experiments. **Do not change these** unless explicitly told to do so in a specific experiment.

```
d = 5          # embedding dimension
L = 5          # number of layers

# Shared attention parameters
alpha_1 = 0.6
alpha_2 = 0.4
beta_1  = 0.8
beta_2  = 0.5

# Fixed entries of H (these stay fixed; h_11 or h_22 will vary per experiment)
h_12 = 0.3
h_21 = 0.2

# Interaction matrix (symmetric, small, same for all experiments)
W = 0.1 * I_5     # 5x5 identity scaled by 0.1
```

**Construction of $V$:** $V$ must be symmetric with a controlled spectrum. Construct it as $V = Q \Lambda Q^\top$ where $Q$ is a random orthogonal matrix (fixed once and reused across all experiments) and $\Lambda$ is diagonal with eigenvalues specified per scenario below.

**Fix $Q$ once** at the start (e.g. from QR decomposition of a random $5\times 5$ matrix) and reuse it for all experiments so that results are comparable.

---

## 3. The Four Experiments

There are two scenarios (determined by the sign of $\lambda_{\max}$) and two bifurcation types (static and Hopf) in each scenario, giving four experiments total.

---

### Experiment 1 — Scenario 1, Type I (Static Bifurcation)

**Theoretical prediction:** the origin loses stability when $\det(H) = 0$, independently of $\lambda_{\max}$, $\beta_i$, $\alpha_i$.

#### 3.1.1 Eigenvalues of $V$

$$\lambda_{\max} < 0: \quad \Lambda = \text{diag}(-1, -2, -3, -4, -5)$$

#### 3.1.2 Fixed $H$ entries

Fix $h_{11} + h_{22} = 1.4$ (so $\text{tr}(H) = -0.6 < 0$ throughout the sweep). Parameterize as:

$$h_{11} = 0.7 + t, \qquad h_{22} = 0.7 - t$$

for varying $t$. As $t$ changes, $\text{tr}(H) = -0.6$ stays constant while $\det(H)$ varies.

#### 3.1.3 Sweep

Sweep $t$ over a range such that $\det(H)$ goes from approximately $-0.5$ to $+0.5$. For each value of $t$, compute:

$$\det(H) = (h_{11}-1)(h_{22}-1) - h_{12}h_{21} = (t-0.3)(-t-0.3) - 0.06$$

This equals zero when $t^2 = 0.09 - 0.06 = 0.03$, i.e. $t^* \approx 0.173$.

**Horizontal axis:** $\det(H)$, ranging from $-0.5$ to $+0.5$.

**Theoretical bifurcation point:** $\det(H) = 0$, marked as a vertical dashed line.

#### 3.1.4 Verification check

Repeat the sweep with a different $\Lambda$, e.g. $\Lambda = \text{diag}(-0.5, -1, -2, -3, -4)$ (still all negative). The bifurcation diagram should be **identical** — confirming the condition is independent of $\lambda_{\max}$.

---

### Experiment 2 — Scenario 1, Type II (Hopf Bifurcation)

**Theoretical prediction:** the origin loses stability via a Hopf bifurcation when $\text{tr}(H) = 0$, independently of $\lambda_{\max}$, $\beta_i$, $\alpha_i$.

#### 3.2.1 Eigenvalues of $V$

Same as Experiment 1: $\Lambda = \text{diag}(-1, -2, -3, -4, -5)$.

#### 3.2.2 Fixed $H$ entries

Fix $\det(H) > 0$ throughout the sweep. Parameterize as:

$$h_{11} = 1 + s + c, \qquad h_{22} = 1 + s - c, \qquad c = 0.4 \text{ (fixed)}$$

so $\text{tr}(H) = 2s$ and $\det(H) = (s+c)(s-c) - h_{12}h_{21} = s^2 - 0.16 - 0.06 = s^2 - 0.22$.

For $\det(H) > 0$ we need $s^2 > 0.22$, i.e. $|s| > 0.469$.

**Sweep** $s$ over the range $[-0.8, 0.3]$ (ensuring $\det(H) > 0$ throughout by staying in $|s| > 0.469$, so sweep from $-0.8$ to $-0.5$ and separately from $0.5$ to $0.8$ if needed, or simply from $-0.8$ to $-0.47$).

**Horizontal axis:** $\text{tr}(H) = 2s$, ranging from $-1.6$ to $-0.94$.

**Theoretical bifurcation point:** $\text{tr}(H) = 0$, marked as a vertical dashed line.

#### 3.2.3 How to detect Hopf

After $\text{tr}(H)$ crosses zero, the origin becomes unstable and nearby trajectories should **oscillate** rather than diverge or converge. Detect this by:
- Plotting a time series of a single component of $X(t)$ just past the bifurcation
- Measuring the oscillation period $T_{\text{sim}}$ and computing $\omega_{\text{sim}} = 2\pi / T_{\text{sim}}$
- The theoretical frequency at the bifurcation is $\omega^* = \sqrt{\det(H)}\big|_{\text{tr}(H)=0}$; confirm these match

#### 3.2.4 Verification check

Repeat with different $\Lambda$ (all negative). The bifurcation at $\text{tr}(H)=0$ should not shift.

---

### Experiment 3 — Scenario 2, Type I (Attention-Driven Static Bifurcation)

**Theoretical prediction:** the origin loses stability when $\tilde{C}_d = \det(H) - \lambda_{\max}\tilde{C}_0(H) = 0$. This can occur **while $\det(H) > 0$**, i.e. while $H$ is itself stable — driven purely by the attention coupling.

#### 3.3.1 Eigenvalues of $V$

$$\lambda_{\max} > 0: \quad \Lambda = \text{diag}(3, 1, -1, -2, -3), \quad \lambda_{\max} = 3$$

#### 3.3.2 Parameterization

Fix $\text{tr}(H) < 0$ to avoid the Hopf bifurcation interfering. Set:

$$h_{11} = 0.7 + t, \qquad h_{22} = 0.7 - t \quad \Rightarrow \quad \text{tr}(H) = -0.6 \text{ (constant)}$$

As $t$ varies, $\det(H)$ and $\tilde{C}_0(H)$ both change, so $\tilde{C}_d$ changes.

#### 3.3.3 Sweep

Sweep $t$ over a range such that $\tilde{C}_d$ goes from positive to negative. For each $t$, compute:

$$\det(H) = (h_{11}-1)(h_{22}-1) - h_{12}h_{21}$$

$$\tilde{C}_0(H) = \beta_1\alpha_1(h_{22}-1+h_{21}) + \beta_2\alpha_2(h_{11}-1+h_{12})$$

$$\tilde{C}_d = \det(H) - \lambda_{\max}\cdot\tilde{C}_0(H)$$

**Horizontal axis:** $\tilde{C}_d$, ranging from approximately $-1$ to $+1$.

**Theoretical bifurcation point:** $\tilde{C}_d = 0$, marked as a vertical dashed line.

#### 3.3.4 Key observation to confirm

At the bifurcation point, verify that $\det(H) > 0$ still holds — i.e. $H$ is itself a stable matrix but the attention coupling has destabilized the full system. Print or annotate the value of $\det(H)$ at the bifurcation point.

#### 3.3.5 Verification check

Repeat with $\lambda_{\max} = 5$ (change $\Lambda = \text{diag}(5, 1, -1, -2, -3)$, same $Q$). The bifurcation in $h_{11}$ will occur at a different value of $t$, but **when plotted with $\tilde{C}_d$ on the horizontal axis**, the bifurcation should still appear at $\tilde{C}_d = 0$. This confirms the universality of the condition.

---

### Experiment 4 — Scenario 2, Type II (Attention-Driven Hopf Bifurcation)

**Theoretical prediction:** the origin loses stability via a Hopf bifurcation when $\tilde{B}_d = \text{tr}(H) - \lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2) = 0$. Since $\lambda_{\max} > 0$, this requires $\text{tr}(H) > 0$ — a shift from the Scenario 1 case.

#### 3.4.1 Eigenvalues of $V$

Same as Experiment 3: $\Lambda = \text{diag}(3, 1, -1, -2, -3)$, $\lambda_{\max} = 3$.

The theoretical Hopf threshold in $\text{tr}(H)$ is:

$$\text{tr}(H)^* = \lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2) = 3 \times (0.8\times0.6 + 0.5\times0.4) = 3 \times 0.68 = 2.04$$

#### 3.4.2 Parameterization

Fix $\det(H)$ comfortably above the Type I threshold (so $\tilde{C}_d > 0$ throughout). Set:

$$h_{11} = 1 + s + c, \qquad h_{22} = 1 + s - c, \qquad c = 0.5 \text{ (fixed)}$$

so $\text{tr}(H) = 2s$. Keep $\det(H) = (s+c)(s-c) - h_{12}h_{21} = s^2 - 0.25 - 0.06 = s^2 - 0.31$ and verify $\tilde{C}_d > 0$ for each $s$ in the sweep.

**Sweep** $s$ so that $\text{tr}(H) = 2s$ covers the range from below to above the critical value $\text{tr}(H)^* = 2.04$, e.g. sweep $s \in [0.5, 1.5]$ giving $\text{tr}(H) \in [1.0, 3.0]$.

#### 3.4.3 Sweep

For each $s$, compute:

$$\tilde{B}_d = \text{tr}(H) - \lambda_{\max}(\beta_1\alpha_1 + \beta_2\alpha_2) = 2s - 2.04$$

**Horizontal axis:** $\tilde{B}_d$, ranging from approximately $-1$ to $+1$.

**Theoretical bifurcation point:** $\tilde{B}_d = 0$, marked as a vertical dashed line.

#### 3.4.4 Hopf frequency verification

At the bifurcation point ($\tilde{B}_d = 0$, i.e. $s = 1.02$), compute the theoretical oscillation frequency:

$$\omega^* = \sqrt{\tilde{C}_d}\big|_{\tilde{B}_d=0} = \sqrt{\det(H) - \lambda_{\max}\tilde{C}_0(H)}\big|_{s=1.02}$$

After the bifurcation, integrate the ODE with a small perturbation from zero and measure the oscillation frequency from the time series. Compare with $\omega^*$.

#### 3.4.5 Verification check

Repeat with $\lambda_{\max} = 2$ (change $\Lambda = \text{diag}(2, 1, -1, -2, -3)$). The Hopf threshold in $\text{tr}(H)$ shifts to $\text{tr}(H)^* = 2 \times 0.68 = 1.36$. But when plotted with $\tilde{B}_d$ on the horizontal axis, the bifurcation still appears at $\tilde{B}_d = 0$.

---

## 4. How to Find Fixed Points (Simulation Protocol)

For each value of the sweep parameter, find all fixed points $X^*$ of the ODE using the following protocol.

### 4.1 Method A: Time Integration

Integrate the ODE forward in time from multiple initial conditions and record the limit:

```
For each initial condition X_0:
    Integrate dX/dt = F(X) from t=0 to t=T_max
    If ||X(T_max) - X(T_max - delta)|| < tol:
        Record X(T_max) as a fixed point candidate
```

**Settings:**
- `T_max = 300` (long enough for convergence)
- `tol = 1e-6`
- `delta = 10` (check stationarity over last 10 time units)
- Use a standard ODE solver, e.g. `scipy.integrate.solve_ivp` with `method='RK45'`, `rtol=1e-8`, `atol=1e-10`
- Use **at least 30 initial conditions** per parameter value, drawn from:
  - Small random perturbations of zero: `X_0 = 0.01 * randn(...)`
  - Medium random vectors: `X_0 = randn(...)`
  - Large random vectors: `X_0 = 5 * randn(...)`
  - Vectors aligned with specific directions (e.g. all-ones vector scaled by various magnitudes)

### 4.2 Method B: Root Finding (Recommended for Unstable Fixed Points)

Use a nonlinear solver to directly solve $F(X^*) = 0$:

```
For each starting point X_0 (same choices as Method A):
    Run fsolve(F, X_0) or similar
    If converged and ||F(X*)|| < 1e-10:
        Record X* as a fixed point
```

Deduplicate fixed points: two solutions $X_a^*, X_b^*$ are the same if $\|X_a^* - X_b^*\| < 10^{-4}$.

### 4.3 Classifying Stability

For each fixed point $X^*$ found:
1. Compute the Jacobian $J$ of the ODE numerically at $X^*$ (finite differences with step $10^{-6}$)
2. Compute the eigenvalues of $J$
3. Classify:
   - **Stable:** all eigenvalues have negative real part → plot in **blue**
   - **Unstable / saddle:** at least one eigenvalue has positive real part → plot in **red/orange**

---

## 5. What to Plot

### 5.1 $y$-axis: Fixed Point Amplitude

Project each fixed point $X^* \in \mathbb{R}^{2dL}$ onto a scalar $y$. Use:

$$y = \langle \text{vec}(X^*),\; v_{\text{proj}} \rangle$$

where $v_{\text{proj}}$ is the eigenvector of the Jacobian $J\big|_{X^*=0}$ corresponding to the eigenvalue with the **largest real part** (the critical direction). A simpler fallback is $y = \|X^*\|$ (Euclidean norm of the full state vector).

### 5.2 Diagram Elements

Each bifurcation diagram should contain:

| Element | Description |
|---------|-------------|
| Blue solid curve | Stable fixed points (all Jacobian eigenvalues have Re $< 0$) |
| Red dashed curve | Unstable fixed points (at least one Jacobian eigenvalue has Re $> 0$) |
| Vertical black dotted line | Theoretical bifurcation point from the theorem |
| Horizontal gray line at $y=0$ | The zero fixed point (always exists) |
| Annotation | Value of $\det(H)$ at bifurcation (for Experiment 3, to confirm $\det(H)>0$) |

### 5.3 Overlay for Verification

On each diagram, overlay **two curves** from two different choices of $\lambda_{\max}$ (as specified in the verification checks). Both curves should bifurcate at exactly the same horizontal axis value — this is the key visual confirmation of the theorem.

---

## 6. Implementation Notes

### State Vector Layout

The full state $X \in \mathbb{R}^{2dL}$ should be laid out as:

```
X = [X1_layer1, X2_layer1, X1_layer2, X2_layer2, ..., X1_layerL, X2_layerL]
```

where each `Xi_layerl` is a vector of length $d$. So the total length is $2 \times d \times L = 50$.

### Computing the Right-Hand Side

```python
def rhs(t, X_flat, h11, h12, h21, h22, alpha1, alpha2, beta1, beta2, V, W, d, L):
    X = X_flat.reshape(L, 2, d)   # X[l, i, :] = X_i^(l)

    # Compute attention inputs for each layer
    X_tilde = alpha1 * X[:, 0, :] + alpha2 * X[:, 1, :]   # shape (L, d)

    # Compute attention weights: softmax over L layers for each query layer l
    logits = X_tilde @ W @ X_tilde.T   # shape (L, L), entry (l,k) = X_tilde[l] . W . X_tilde[k]
    weights = softmax(logits, axis=1)   # shape (L, L), weights[l, :] = softmax of row l

    # Weighted sum of attention inputs
    attn_out = weights @ X_tilde   # shape (L, d), attn_out[l] = sum_k w[l,k] * X_tilde[k]

    # Compute derivatives
    dX = np.zeros_like(X)
    for l in range(L):
        local_1 = (h11 - 1) * X[l, 0, :] + h12 * X[l, 1, :]
        local_2 = h21 * X[l, 0, :] + (h22 - 1) * X[l, 1, :]
        attn = V.T @ attn_out[l]
        dX[l, 0, :] = local_1 + beta1 * attn
        dX[l, 1, :] = local_2 + beta2 * attn

    return dX.flatten()
```

### Numerical Jacobian at $X^*=0$

At the origin, the Jacobian can be computed analytically (see the theory) or numerically:

```python
def numerical_jacobian(F, X_star, eps=1e-6):
    n = len(X_star)
    J = np.zeros((n, n))
    for i in range(n):
        Xp, Xm = X_star.copy(), X_star.copy()
        Xp[i] += eps; Xm[i] -= eps
        J[:, i] = (F(0, Xp) - F(0, Xm)) / (2 * eps)
    return J
```

---

## 7. Expected Results Summary

| Experiment | Bifurcation axis | Bifurcation at | Key feature to confirm |
|------------|-----------------|----------------|------------------------|
| 1: Sc.1 Type I | $\det(H)$ | $\det(H) = 0$ | Invariant to $\lambda_{\max} < 0$ |
| 2: Sc.1 Type II | $\text{tr}(H)$ | $\text{tr}(H) = 0$ | Oscillations appear; $\omega_{\text{sim}} \approx \sqrt{\det(H)}$ |
| 3: Sc.2 Type I | $\tilde{C}_d$ | $\tilde{C}_d = 0$ | $\det(H) > 0$ at bifurcation |
| 4: Sc.2 Type II | $\tilde{B}_d$ | $\tilde{B}_d = 0$ | $\text{tr}(H) > 0$ at bifurcation; $\omega_{\text{sim}} \approx \omega^*$ |

The overlay verification (two different $\lambda_{\max}$ values on the same plot) is the most important check: it confirms that the theoretical horizontal axis variable is the correct and universal quantity governing the bifurcation, not a proxy like $h_{11}$.

---

## 8. Deliverables

Please provide the following for each of the four experiments:

1. **Bifurcation diagram** (PDF or PNG, publication quality) with all elements listed in Section 5.2
 
3. For Experiments 2 and 4 (Hopf): a **time series plot** just past the bifurcation showing oscillatory behavior, with the measured frequency $\omega_{\text{sim}}$ annotated and compared to $\omega^*$
4. For Experiment 3: the **value of $\det(H)$ at the bifurcation point**, confirming it is positive
5. A short note on any numerical difficulties (e.g. slow convergence, sensitivity to initial conditions)
