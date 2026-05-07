# Task

Write a Python simulation script for the Hyper-Connection dynamical system below.

---

## Dynamical System

For each $k = 1, \dots, 5$:

$$
\frac{dX_k}{dt}
=
(h_k - 1)\, X_k
+
\beta_k V^\top
\sum_{i=1}^{5}
\operatorname{softmax}\!\big(\alpha_k X_k^\top W \alpha_i X_i\big)\,
\alpha_i X_i
$$

Stacked state:

$$
X(t) = \begin{bmatrix} X_1(t) \\ \vdots \\ X_5(t) \end{bmatrix}
$$

---

## Cases

Simulate and verify the following cases by choosing parameters that satisfy each condition.

**Case 1**
- All eigenvalues of $V^\top < 0$, $W > 0$, $h_i < 0$ for all $i$
- Expected: $0$ is the only fixed point, all trajectories converge to $0$

**Case 2**
- All eigenvalues of $V^\top < 0$, $W > 0$, $h_1 > 1$, $h_i < 1$ for $i = 2, \dots, 5$
- $\displaystyle\sum_{i=1}^{5} \frac{\alpha_i \beta_i}{1 - h_i} < \frac{5}{\lambda_{\max}}$
- Expected: same as Case 1

**Case 3**
- Same conditions as Case 2 but with equality: $\displaystyle\sum_{i=1}^{5} \frac{\alpha_i \beta_i}{1 - h_i} = \frac{5}{\lambda_{\max}}$
- Expected: same as above

**Case 4**
- Same conditions as Case 2 but: $\displaystyle\sum_{i=1}^{5} \frac{\alpha_i \beta_i}{1 - h_i} > \frac{5}{\lambda_{\max}}$
- Expected: $0$ becomes unstable, two additional stable fixed points appear

**Case 5**
- All eigenvalues of $V^\top < 0$, $W > 0$, at least two $h_i, h_j > 1$
- Expected: same as Case 4

$\lambda_{\max}$ is the largest eigenvalue of $V^\top$.

---

## What to Produce

**Plots:**
- $\|X(t)\|$ over time
- $\|X_k(t)\|$ for each $k = 1, \dots, 5$

**Fixed points:**
- Solve $\dfrac{dX^*}{dt} = 0$ and identify all fixed points

---

## Simplification for Bifurcation

Fix $\{h_i\}_{i=2}^{5}$, $\alpha_i$, $\beta_i$ and vary only $h_1$.

Draw the bifurcation diagram with respect to $h_1$:
- Horizontal axis: $h_1$
- Vertical axis: $X^*$
- Blue = stable fixed point
- Red = unstable fixed point