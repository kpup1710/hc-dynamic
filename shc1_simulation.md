# SHC-1 ODE Simulation

The state is a matrix **X** of shape `(L=5 layers) × (d=2 dimensions)`. Each layer's embedding evolves over continuous depth `t` according to:

---

## Layer Update Rule

For each layer $\ell = 1, \ldots, L$:

$$\frac{dX_\ell}{dt} = (h_\ell - 1)\, X_\ell + \gamma_\ell \cdot \text{Attn}(X)_\ell \cdot V^\top$$

| Term | Role |
|------|------|
| $(h_\ell - 1)\, X_\ell$ | Linear decay (`h < 1`) or growth (`h > 1`) |
| $\gamma_\ell \cdot \text{Attn}(X)_\ell \cdot V^\top$ | Attention-driven coupling |

---

## Attention Mechanism

$$\text{Attn}(X)_\ell = \text{softmax}(X W X^\top)_\ell \cdot X$$

- $W$ is a symmetric key-query weight matrix◊
- Softmax is applied row-wise over the logits $X W X^\top$

---

## Parameters

| Symbol | Value / Role |
|--------|-------------|
| $h_\ell$ | Per-layer scalar controlling decay vs. growth |
| $\gamma_\ell = \alpha_\ell \cdot \beta_\ell$ | Coupling strength (= 0.5) |
| $V$ | Symmetric matrix, all eigenvalues $< 0$ (max $= -0.4$) |
| $W$ | Symmetric matrix, mild nonlinearity |

---

## Bifurcation Condition

The critical value $h_1^*$ where stability changes satisfies:

$$\frac{\gamma_1}{1 - h_1^*} + \sum_{\ell=2}^{L} \frac{\gamma_\ell}{1 - h_\ell} = \frac{L}{\lambda^*}$$

where $\lambda^* = \min \text{eigenvalue}(V)$.

---

## Three Cases

| Case | $h_1$ | Behavior |
|------|--------|----------|
| **A** | $h_1 < h_1^*$ | Stable origin — trajectories decay to **0** |
| **B** | $h_1 \gg h_1^*$ | Unstable origin — trajectories **blow up** |
| **C** | $h_1$ slightly $> h_1^*$ | **Supercritical pitchfork** — two new stable fixed points appear |
