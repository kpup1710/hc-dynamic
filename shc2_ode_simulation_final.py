"""
SHC-2 ODE Simulation  —  All four figures  (d=2 embedding)
===========================================================

SYSTEM
------
Two-stream hyper-connection (SHC-2) with L token positions, 2 streams per
token, d-dimensional embedding.  State: X ∈ R^{L×2×d}, flattened to R^{2dL}.

  dX1^(ℓ)/dt = (h+δ) X1^(ℓ) + h12 X2^(ℓ) + β1 V^T Σ_k softmax(X̃^(ℓ)⊤ W X̃^(k)) X̃^(k)
  dX2^(ℓ)/dt = h21 X1^(ℓ) + (h-δ) X2^(ℓ) + β2 V^T Σ_k softmax(X̃^(ℓ)⊤ W X̃^(k)) X̃^(k)

where X̃^(ℓ) = α1 X1^(ℓ) + α2 X2^(ℓ)  and  V^T = λ Id  (scalar for d=1; here d=2).

The matrix H (shifted) has entries h11-1=h+δ, h22-1=h-δ, h12=1, h21=-1.

FIXED PARAMETERS
----------------
  L=5, d=2, β1=1.0, β2=0.8, α1=0.9, α2=1.1, W=-1.0, h12=1.0, h21=-1.0

THEORY (Theorem 3.3, Corollary 3.6, Theorem 3.7)
-------------------------------------------------
The 2dL=20 eigenvalues of the Jacobian J at the origin split into two sources:

  Source P  (eigenvalues of H, multiplicity 2(L-1)=8 per eigenvalue):
    These correspond to NON-UNIFORM token modes (u ⊥ 1_L).
    They govern bifurcation in Scenario 1 (all λ_k < 0).

  Source Q  (roots of the quadratic q_k(μ)=0, multiplicity 1 per λ_k):
    These correspond to the UNIFORM token mode (u ∝ 1_L).
    They govern bifurcation in Scenario 2 (λ_max > 0).

Bifurcation conditions:
  B1-  Static  (S1): det(H)=0,           tr(H)<0              → Source P crossing
  B2-  Hopf   (S1): tr(H)=0,   det(H)>0                      → Source P crossing
  B1+  Static  (S2): det(A*)=0, tr(H)<-λ_max(β1α1+β2α2)      → Source Q crossing
  B2+  Hopf   (S2): tr(A*)=0,  det(H)>max(0,-λ_max C0(H))    → Source Q crossing

  where A* = H_shifted + λ b α^T  (effective 2×2 linearisation in uniform mode).

OBSERVABLE
----------
All trajectories are plotted as  ‖X(t)‖₂  (Euclidean norm of the full state).
This is always non-negative and clearly shows:
  convergence    → ‖X‖ → 0
  nontrivial FP  → ‖X‖ → constant > 0
  divergence     → ‖X‖ → ∞
  oscillation    → ‖X‖ oscillates at frequency ω*

FIXED-POINT OVERLAYS
--------------------
  Blue  dashed : stable FP (‖fp‖₂)
  Yellow dashed: saddle FP (‖fp‖₂)
  Computed numerically by fsolve from many random starts; stability classified
  by the sign of max Re(eigenvalue of numerical Jacobian at fp).

FIGURE MAP
----------
  Fig 1  S1 (λ=-1.5) static  (h=-1, vary δ):  B1-  crossing, Source P
  Fig 3  S1 (λ=-1.5) Hopf    (δ=0.5, vary h):  B2-  crossing, Source P
  Fig 4  S2 (λ=+1.2) static  (h=-2, vary δ):  B1+  crossing, Source Q
  Fig 6  S2 (λ=+1.2) Hopf    (δ=0.4, vary h):  B2+  crossing, Source Q
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings, os, time
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.size": 20.0,
    "axes.titlesize": 24.0,
    "axes.labelsize": 23.0,
    "xtick.labelsize": 19.0,
    "ytick.labelsize": 19.0,
    "legend.fontsize": 18.0,
})

# ─── Fixed global parameters ──────────────────────────────────────────────────
L   = 5
d   = 2          # embedding dimension; d=2 is the minimum for Hopf from Source P
b1, b2 = 1.0, 0.8
a1, a2 = 0.9, 1.1
W   = -1.0
h12, h21 = 1.0, -1.0

STAB_COLORS = {
    "stable":   "#1f77b4",
    "unstable": "#d62728",
    "saddle":   "#f2c94c",
    "center":   "#7f7f7f",
}

CASE_COLORS = plt.cm.tab10(np.linspace(0, 0.45, 3))
FIGSIZE = (18.0, 6.8)
SUPTITLE_Y = 1.04

# ─── ODE right-hand side ──────────────────────────────────────────────────────

def rhs(t, y, h, delta, lam):
    """
    SHC-2 ODE.  y ∈ R^{L*2*d} reshaped to (L, 2, d).
    h      : diagonal shift  (h11-1 = h+δ, h22-1 = h-δ)
    delta  : off-diagonal asymmetry  δ
    lam    : scalar λ (V^T = λ I_d, so V^T v = λv for each embedding direction)
    """
    y3      = y.reshape(L, 2, d)
    X1, X2  = y3[:, 0, :], y3[:, 1, :]      # (L, d)
    h11m1   = h + delta                       # (h11 - 1)
    h22m1   = h - delta                       # (h22 - 1)
    Xt      = a1*X1 + a2*X2                  # attention input (L, d)
    # attention logits: logit[ℓ,k] = W · (Xt[ℓ] · Xt[k])
    logits  = W * (Xt @ Xt.T)               # (L, L)
    logits -= logits.max(axis=1, keepdims=True)   # numerical stability
    at      = np.exp(logits)
    at     /= at.sum(axis=1, keepdims=True)  # softmax weights
    att     = lam * (at @ Xt)               # attention output (L, d)
    dy      = np.zeros_like(y3)
    dy[:, 0, :] = h11m1*X1 + h12*X2 + b1*att
    dy[:, 1, :] = h21*X1   + h22m1*X2 + b2*att
    return dy.flatten()

def integrate(ic, h, delta, lam, T, n_pts=500):
    """Integrate ODE from ic over [0, T]; return (t, y)."""
    sol = solve_ivp(
        rhs, [0, T], ic, args=(h, delta, lam),
        method="RK45",
        t_eval=np.linspace(0, T, n_pts),
        rtol=1e-8, atol=1e-10)
    return sol.t, sol.y

def norm_traj(y):
    """‖X(t)‖₂ at each time step.  y shape: (2dL, n_pts)."""
    return np.linalg.norm(y, axis=0)

def random_ics(n=8, seed=42, scale=0.2):
    """n random initial conditions uniform in [-scale, scale]^{2dL}."""
    rng = np.random.default_rng(seed)
    return [rng.uniform(-scale, scale, L*2*d) for _ in range(n)]

# ─── Fixed-point search ───────────────────────────────────────────────────────

def _rhs_vec(y, h, delta, lam):
    return rhs(0, y, h, delta, lam)

def _jac_num(fp, h, delta, lam, eps=1e-6):
    """Numerical Jacobian at fp."""
    n = len(fp); J = np.zeros((n, n)); f0 = _rhs_vec(fp, h, delta, lam)
    for j in range(n):
        ep = np.zeros(n); ep[j] = eps
        J[:, j] = (_rhs_vec(fp + ep, h, delta, lam) - f0) / eps
    return J

def find_fps(h, delta, lam, n_tries=500, scale=2.0, tol=1e-9):
    """
    Find distinct fixed points by fsolve from random starts.
    Returns (stable_norms, saddle_norms): lists of ‖fp‖₂ values,
    classified by sign of max Re(eigenvalue of J at fp).
    """
    rng = np.random.default_rng(0)
    fps = []   # list of (fp_vector, max_Re)
    for _ in range(n_tries):
        ic = rng.uniform(-scale, scale, L*2*d)
        try:
            sol = fsolve(_rhs_vec, ic, args=(h, delta, lam), full_output=True)
            if sol[2] == 1:
                fp  = sol[0]
                res = np.linalg.norm(_rhs_vec(fp, h, delta, lam))
                if res < tol:
                    if not any(np.linalg.norm(fp - f) < 0.05 for f, _ in fps):
                        J  = _jac_num(fp, h, delta, lam)
                        mr = np.linalg.eigvals(J).real.max()
                        fps.append((fp, mr))
        except:
            pass
    stable = sorted({round(np.linalg.norm(fp), 3) for fp, mr in fps if mr < -1e-6})
    saddle = sorted({round(np.linalg.norm(fp), 3) for fp, mr in fps if mr >  1e-6})
    return stable, saddle

# ─── Plot helpers ─────────────────────────────────────────────────────────────

def _draw_fps(ax, stable_norms, saddle_norms, max_lines=5):
    """
    Overlay stable FPs (blue dashed) and saddle FPs (yellow dashed).
    Only a representative sample is shown when there are many saddle FPs.
    """
    for i, v in enumerate(stable_norms[:max_lines]):
        ax.axhline(v, color=STAB_COLORS["stable"], lw=1.4, ls="--", alpha=0.9,
                   label="stable" if i == 0 else "_nolegend_", zorder=6)
    if saddle_norms:
        n = len(saddle_norms)
        idx = np.round(np.linspace(0, n - 1, min(n, max_lines))).astype(int)
        shown = [saddle_norms[i] for i in idx]
        for i, v in enumerate(shown):
            ax.axhline(v, color=STAB_COLORS["saddle"], lw=1.1, ls="--", alpha=0.75,
                       label="saddle" if i == 0 else "_nolegend_", zorder=6)

def _style_ax(ax, title, show_ylabel=True):
    ax.set_title(title, fontsize=24, pad=14)
    ax.set_xlabel("$t$", fontsize=23, labelpad=12)
    if show_ylabel:
        ax.set_ylabel(r"$\|X(t)\|$", fontsize=23, labelpad=12)
    ax.grid(True, alpha=0.22)
    ax.tick_params(labelsize=19, pad=6)
    ax.spines[["top", "right"]].set_visible(False)

def _plot_trajectories(ax, ics, h, delta, lam, T, color):
    max_traj_norm = 0.0
    for i, ic in enumerate(ics):
        t, y = integrate(ic, h, delta, lam, T=T)
        norms = norm_traj(y)
        max_traj_norm = max(max_traj_norm, float(np.nan_to_num(norms).max()))
        ax.plot(
            t,
            norms,
            color=color,
            lw=4.0 if i == 0 else 2.0,
            alpha=0.95 if i == 0 else 0.6,
        )
    ax.set_xlim(0.0, T)
    return max_traj_norm

def _set_y_limits(ax, max_traj_norm, stable_norms, saddle_norms):
    fp_norms = [v for v in stable_norms + saddle_norms if v > 1e-6]
    y_top = max_traj_norm * 1.1
    if fp_norms:
        y_top = max(y_top, max(fp_norms) * 1.15)
    if y_top > 0:
        ax.set_ylim(bottom=0.0, top=y_top)

def _finish_figure(fig):
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.20, top=0.78, wspace=0.22)


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 1  —  Scenario 1 (λ=−1.5): Static bifurcation B1−   (Source P)
# ══════════════════════════════════════════════════════════════════════════════
#
# Fix h=−1 (tr(H)=2h=−2 < 0, well away from Hopf).  Vary δ.
#
# B1−  condition:  det(H) = 0  with  tr(H) < 0
#   det(H_shifted) = (h+δ)(h-δ) − h12·h21 = h²−δ²+1
#   At h=−1:  det(H) = 2 − δ²   →  det(H)=0 at  δ_c = √2 ≈ 1.414
#
# Stability (D1 = 0 because C0(h=−1) < 0 and λ<0):
#   δ < √2  →  det(H) > 0, origin stable (Source P eigs have Re < 0)
#   δ = √2  →  det(H) = 0, one Source P eigenvalue = 0 (bifurcation)
#   δ > √2  →  det(H) < 0, one Source P eigenvalue > 0 (origin is saddle)
#
# Fixed-point structure (S1 stable side):
#   Many unstable nonuniform saddle FPs exist at large amplitude
#   (from the attention nonlinearity creating non-trivial equilibria).
#   These are all unstable and disappear at the threshold.

def fig1():
    h  = -1.0
    dc = np.sqrt(2)          # exact bifurcation point  ≈ 1.4142
    configs = [
        (1.00, f"Stable  ($\\delta=1.000$)\n$\\det H={2-1.0**2:+.3f}>0$",   30, 0.20),
        (dc,   f"Critical  ($\\delta={dc:.3f}$)\n$\\det H=0$",               40, 0.20),
        (1.80, f"Unstable  ($\\delta=1.800$)\n$\\det H={2-1.8**2:+.3f}<0$", 12, 0.20),
    ]
    print("  Fig 1: finding fixed points...", end=" ", flush=True)
    fps_cache = {delta: find_fps(h, delta, -1.5) for delta, *_ in configs}

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=False)
    for col, (ax, (delta, title, T, scale)) in enumerate(zip(axes, configs)):
        max_norm = _plot_trajectories(
            ax, random_ics(8, seed=42, scale=scale), h, delta, -1.5, T, CASE_COLORS[col])
        sn, dn = fps_cache[delta]
        _draw_fps(ax, sn, dn)
        _set_y_limits(ax, max_norm, sn, dn)
        _style_ax(ax, title, show_ylabel=(ax is axes[0]))
        if sn or dn:
            ax.legend(fontsize=18, loc="upper right", framealpha=0.85)
    _finish_figure(fig)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 3  —  Scenario 1 (λ=−1.5): Hopf bifurcation B2−   (Source P)
# ══════════════════════════════════════════════════════════════════════════════
#
# Fix δ=0.5 (< 1 so that det(H)|_{h=0} = 1−δ² = 0.75 > 0).  Vary h.
#
# B2−  condition:  tr(H) = 0  AND  det(H) > D1 = max(0, −λ_min C0(H))
#   tr(H_shifted) = 2h  →  tr(H)=0 at  h_c = 0
#   C0(h=0,δ=0.5) = −0.39 < 0  →  D1 = 0 for any λ<0
#   det(H)|_{h=0} = 1−0.25 = 0.75 > 0  ✓
#
# H eigenvalues (Source P) at h=0:
#   μ = ±i√(det H) = ±i·0.866  (purely imaginary → Hopf)
#   These appear in J with multiplicity  2(L−1) = 8
#
# As h varies:
#   h < 0  →  H eigs have Re = h < 0  →  decaying oscillation (stable focus)
#   h = 0  →  H eigs purely imaginary  →  sustained oscillation (centre)
#   h > 0  →  H eigs have Re = h > 0  →  growing oscillation (unstable focus)
#
# Note: d=2 is ESSENTIAL.  With d=1 the matrix H reduces to scalars and
# the off-diagonal terms h12, h21 do not exist in the eigenvalue problem,
# so no imaginary eigenvalues arise.  The 2×2 stream block is what provides
# the imaginary component ±i√det(H).

def fig3():
    lam  = -1.5
    delta = 0.5
    omega_star = np.sqrt(1 - delta**2)   # = √0.75 ≈ 0.866
    configs = [
        (-0.30, f"Stable  ($h=-0.30$)\nRe$(H$ eig$)=h=-0.30<0$",             30, 0.10),
        ( 0.00, f"Hopf  ($h=0$, $\\omega^*={omega_star:.3f}$)\nRe$(H$ eig$)=0$", 20, 0.10),
        ( 0.15, f"Unstable  ($h=+0.15$)\nRe$(H$ eig$)=h=+0.15>0$",           10, 0.10),
    ]
    print("  Fig 3: finding fixed points...", end=" ", flush=True)
    fps_cache = {hv: find_fps(hv, delta, lam) for hv, *_ in configs}

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=False)
    for col, (ax, (hv, title, T, scale)) in enumerate(zip(axes, configs)):
        max_norm = _plot_trajectories(
            ax, random_ics(8, seed=42, scale=scale), hv, delta, lam, T, CASE_COLORS[col])
        sn, dn = fps_cache[hv]
        _draw_fps(ax, sn, dn)
        _set_y_limits(ax, max_norm, sn, dn)
        _style_ax(ax, title, show_ylabel=(ax is axes[0]))
        if sn or dn:
            ax.legend(fontsize=18, loc="upper right", framealpha=0.85)
    _finish_figure(fig)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 4  —  Scenario 2 (λ=+1.2): Static bifurcation B1+   (Source Q)
# ══════════════════════════════════════════════════════════════════════════════
#
# Fix h=−2 (tr(H)=−4 < −λ_max(β1α1+β2α2)≈−2.136, so Hopf is not crossed).
# Vary δ around the static bifurcation threshold.
#
# B1+  condition:  det(A*) = 0  where  A* = H_shifted + λ b α^T
#   A* is the effective 2×2 linearisation in the uniform-token mode (Source Q).
#   The origin loses stability when the largest eigenvalue of A* crosses 0,
#   which occurs at δ_c ≈ 1.076  (found numerically).
#
# The spec's formula det(H)=D underestimates the true threshold (it gives
# δ≈0.51) because  det(A*) ≠ det(H) − λC0;  the correct condition is
# det(A*) = 0, equivalently max Re(eig(A*)) = 0.
#
# Fixed-point structure (S2):
#   Stable side: origin only (no nonuniform FPs found by search).
#   Critical:    trajectories settle at nonzero norms — the nonlinear
#                attention creates nontrivial attractors not predicted by
#                the local linear analysis (new observation).
#   Unstable:    origin is a saddle; trajectories escape.

def fig4():
    lam  = 1.2
    h    = -2.0
    dc   = 1.0762   # δ_c where max Re(A*) = 0
    configs = [
        (dc - 0.35, f"Stable  ($\\delta={dc-0.35:.3f}$)\nmax Re$(A^*)={-0.453:+.3f}<0$",  30, 0.20),
        (dc,        f"Critical  ($\\delta={dc:.4f}$)\nmax Re$(A^*)\\approx 0$",             30, 0.20),
        (dc + 0.35, f"Unstable  ($\\delta={dc+0.35:.3f}$)\nmax Re$(A^*)={+0.392:+.3f}>0$", 10, 0.20),
    ]
    print("  Fig 4: finding fixed points...", end=" ", flush=True)
    fps_cache = {delta: find_fps(h, delta, lam) for delta, *_ in configs}

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=False)
    for col, (ax, (delta, title, T, scale)) in enumerate(zip(axes, configs)):
        max_norm = _plot_trajectories(
            ax, random_ics(8, seed=42, scale=scale), h, delta, lam, T, CASE_COLORS[col])
        sn, dn = fps_cache[delta]
        _draw_fps(ax, sn, dn)
        _set_y_limits(ax, max_norm, sn, dn)
        _style_ax(ax, title, show_ylabel=(ax is axes[0]))
        if sn or dn:
            ax.legend(fontsize=18, loc="upper right", framealpha=0.85)
    _finish_figure(fig)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 6  —  Scenario 2 (λ=+1.2): Hopf bifurcation B2+   (Source Q)
# ══════════════════════════════════════════════════════════════════════════════
#
# Fix δ=0.4 (< 0.55 so A* has complex eigenvalues at h_c).  Vary h.
#
# B2+  condition:  tr(A*) = 0  AND  det(A*) > max(0, −λ_max C0(H))
#   tr(A*) = 2h + λ(β1α1 + β2α2)  →  tr(A*)=0 at  h_c = B/2 ≈ −1.068
#   where  B = −λ(β1α1+β2α2) = −1.2×1.78 = −2.136
#
# A* eigenvalues at h=h_c, δ=0.4:
#   μ = ±iω*  with  ω* = √(det(A*)) ≈ 0.382  (imaginary pair → Hopf)
#   These are Source Q eigenvalues (uniform token mode), multiplicity 1.
#
# Center manifold dimension = 2 (smallest possible → standard Hopf analysis).
# However, Lemma 3.9 shows the nonlinear coefficient vanishes to 5th order
# (degenerate Hopf), so the ‖X‖ oscillation at h_c is a LINEAR centre,
# not a fully classified limit cycle.

def fig6():
    lam  = 1.2
    B    = -lam * (b1*a1 + b2*a2)    # = −2.136
    hc   = B / 2                      # ≈ −1.068
    delta = 0.4
    # ω* from imaginary part of A* eigenvalue at h=h_c
    h11m1, h22m1 = hc + delta, hc - delta
    Astar = (np.array([[h11m1, h12], [h21, h22m1]], dtype=float)
             + lam * np.outer([b1, b2], [a1, a2]))
    vals = np.linalg.eigvals(Astar)
    omega_star = abs(vals[np.argmin(np.abs(vals.real))].imag)  # ≈ 0.382

    configs = [
        (hc - 0.50, f"Stable  ($h={hc-0.50:.3f}$)\nRe$(A^*$ eig$)=-0.500<0$",            30, 0.20),
        (hc,        f"Hopf  ($h={hc:.3f}$, $\\omega^*={omega_star:.3f}$)\nRe$(A^*$ eig$)=0$", 30, 0.20),
        (hc + 0.30, f"Unstable  ($h={hc+0.3:.3f}$)\nRe$(A^*$ eig$)=+0.300>0$",            10, 0.20),
    ]
    print("  Fig 6: finding fixed points...", end=" ", flush=True)
    fps_cache = {hv: find_fps(hv, delta, lam) for hv, *_ in configs}

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=False)
    for col, (ax, (hv, title, T, scale)) in enumerate(zip(axes, configs)):
        max_norm = _plot_trajectories(
            ax,
            random_ics(8, seed=13 + int(abs(hv*10)), scale=scale),
            hv,
            delta,
            lam,
            T,
            CASE_COLORS[col],
        )
        sn, dn = fps_cache[hv]
        _draw_fps(ax, sn, dn)
        _set_y_limits(ax, max_norm, sn, dn)
        _style_ax(ax, title, show_ylabel=(ax is axes[0]))
        if sn or dn:
            ax.legend(fontsize=18, loc="upper right", framealpha=0.85)
    _finish_figure(fig)
    return fig


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    out = "analysis/figs/shc2_ode_simulation_final"
    os.makedirs(out, exist_ok=True)

    tasks = [
        ("Figure 1 — S1 static  (B1-)",  fig1, "figure1_s1_static.png"),
        ("Figure 3 — S1 Hopf    (B2-)",  fig3, "figure3_s1_hopf.png"),
        ("Figure 4 — S2 static  (B1+)",  fig4, "figure4_s2_static.png"),
        ("Figure 6 — S2 Hopf    (B2+)",  fig6, "figure6_s2_hopf.png"),
    ]
    print("Running SHC-2 ODE simulation (d=2) ...")
    for label, fn, fname in tasks:
        print(f"\n  {label}:")
        t0 = time.time()
        f  = fn()
        f.savefig(f"{out}/{fname}", dpi=150, bbox_inches="tight")
        f.savefig(f"{out}/{fname.replace('.png', '.pdf')}", bbox_inches="tight")
        plt.close(f)
        print(f"  → saved in {time.time()-t0:.1f}s")
    print("\nDone.")
