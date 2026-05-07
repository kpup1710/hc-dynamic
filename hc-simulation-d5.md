# Task

Write a Python simulation script for the Hyper-Connection dynamical system with
$L=5$ and $d=5$.

This is the matrix-valued version of the scalar simulation in
`hc-simulation.md`.

---

## Dynamical System

For each $k = 1, \dots, 5$:

$$
\frac{dX_k}{dt}
=
(h_k - 1)\,X_k
+
\beta_k V^\top
\sum_{i=1}^{5}
\operatorname{softmax}\!\big(\alpha_k X_k^\top W \alpha_i X_i\big)\,
\alpha_i X_i
$$

where:

- $X_k(t) \in \mathbb{R}^5$
- $V^\top \in \mathbb{R}^{5 \times 5}$
- $W \in \mathbb{R}^{5 \times 5}$
- $L = 5$
- $d = 5$
- $h_i$ are free parameters to choose for the simulation

Stacked state:

$$
X(t) =
\begin{bmatrix}
X_1(t) \\
\vdots \\
X_5(t)
\end{bmatrix}
\in \mathbb{R}^{25}
$$

---

## Matrix Conditions

Choose $V^\top$ so that it has exactly $n$ positive eigenvalues, and all
remaining eigenvalues are negative.

Run the simulation for the following three cases:

**Case 1**
- $n = 1$
- $V^\top$ has one positive eigenvalue
- The other four eigenvalues are negative

**Case 2**
- $n = 2$
- $V^\top$ has two positive eigenvalues
- The other three eigenvalues are negative

**Case 3**
- $n = 4$
- $V^\top$ has four positive eigenvalues
- The remaining eigenvalue is negative

Use a symmetric construction for $V^\top$ so that its eigenvalues are real and
easy to verify.

Choose $W$ to be positive definite.

---

## Parameters

Use:

$$
\gamma_i = \alpha_i \beta_i
$$

for $i = 1, \dots, 5$.

The values $\{h_i\}_{i=1}^{5}$ are free to choose, but they should not all be
set to zero. Choose nonzero damping values for $h_2,\dots,h_5$ and hold those
values fixed during the bifurcation scan. The scan should vary only $h_1$ while
holding $h_2,\dots,h_5$, $\alpha_i$, and $\beta_i$ fixed.

---

## Critical Value

For each case, compute:

$$
\lambda_{\max} = \max_j \lambda_j(V^\top)
$$

Use the following critical value from the provided note:

$$
h_1^*
=
1
-
\frac{\gamma_1}
{
\left(
\frac{L}{\lambda_{\max}}
-
\sum_{i=2}^{L}
\frac{\gamma_i}{1-h_i}
\right)
}
$$

Since $L=5$, this is:

$$
h_1^*
=
1
-
\frac{\gamma_1}
{
\left(
\frac{5}{\lambda_{\max}}
-
\sum_{i=2}^{5}
\frac{\gamma_i}{1-h_i}
\right)
}
$$

---

## What To Simulate

For each of the three cases $n \in \{1,2,4\}$:

1. Construct $V^\top$ with exactly $n$ positive eigenvalues.
2. Construct positive definite $W$.
3. Choose $\alpha_i$, $\beta_i$, and $h_i$.
4. Compute $h_1^*$ from the formula above.
5. Simulate trajectories for several initial conditions.
6. Solve for fixed points by finding all numerical roots of:

$$
\frac{dX^*}{dt} = 0
$$

7. Classify each fixed point by the eigenvalues of the Jacobian:
   - stable fixed point: all Jacobian eigenvalues have negative real part
   - unstable fixed point: at least one Jacobian eigenvalue has positive real part
   - saddle fixed point: a mix of positive and negative real parts

---

## Plots

Produce trajectory plots for each case:

- $\|X(t)\|$ over time
- $\|X_k(t)\|$ for each $k = 1,\dots,5$

Produce a bifurcation diagram for each case:

- Horizontal axis: $h_1$
- Vertical axis: fixed-point coordinate or fixed-point norm
- Mark the critical value $h_1^*$
- Use colors:
  - orange = saddle fixed point
  - blue = stable fixed point
  - red = unstable fixed point

The bifurcation scan should vary $h_1$ around $h_1^*$ while holding all other
parameters fixed.

---

## Expected Output

The script should print:

- eigenvalues of each $V^\top$
- number of positive eigenvalues
- chosen $h_i$, $\alpha_i$, $\beta_i$, and $\gamma_i$
- $\lambda_{\max}$
- computed $h_1^*$
- fixed points found for each case
- stability classification for each fixed point

The script should save figures for:

- trajectories
- bifurcation diagrams
