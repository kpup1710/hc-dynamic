"""
Simulation of SHC-1 ODE (vector field 2) under Scenario 1.
L=5 layers, d=2 token dimension.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

rng = np.random.default_rng(42)

# ── model parameters ──────────────────────────────────────────────────────────
L = 5
d = 2
T = 15.0
N_t = 800

# V symmetric, all eigenvalues < 0  (Scenario 1)
V_raw = rng.standard_normal((d, d))
V_sym = 0.5 * (V_raw + V_raw.T)
ev = np.linalg.eigvalsh(V_sym)
V = V_sym - (ev.max() + 0.4) * np.eye(d)    # max eigenvalue = -0.4

# W symmetric (mild nonlinearity)
W_raw = rng.standard_normal((d, d))
W = 0.5 * (W_raw + W_raw.T) * 0.25

alpha = np.ones(L)
beta  = 0.5 * np.ones(L)
gamma = alpha * beta   # gamma_ell = alpha_ell * beta_ell

lam_V    = np.linalg.eigvalsh(V)          # all negative
lam_star = lam_V.min()                     # most negative lambda*

# fix h_2,...,h_L < 1
h_rest = 0.55 * np.ones(L - 1)

# ── compute h_1* from bifurcation condition mu=0 ──────────────────────────────
# sum_{i=1}^L gamma_i / (0 - (h_i-1)) = L/lambda*
# => gamma_1/(1-h_1*) + f_rest = L/lambda*
# => gamma_1/(1-h_1*) = L/lambda* - f_rest  =: rhs
# => h_1* = 1 - gamma_1 / rhs
f_rest   = np.sum(gamma[1:] / (1.0 - h_rest))
rhs_bif  = L / lam_star            # negative
rhs      = rhs_bif - f_rest        # also negative => h_1* > 1
h1_star  = 1.0 - gamma[0] / rhs

print(f"V eigenvalues : {np.sort(lam_V)}")
print(f"lambda*       : {lam_star:.4f}")
print(f"L/lambda*     : {rhs_bif:.4f}")
print(f"f_rest        : {f_rest:.4f}")
print(f"h_1*          : {h1_star:.4f}  (should be > 1)")
assert h1_star > 1.0

# ── three h-vectors ───────────────────────────────────────────────────────────
h_A = np.array([0.55,            *h_rest])  # all h_i < 1   => stable origin
h_B = np.array([h1_star + 0.80,  *h_rest])  # h_1 >> h_1*   => unstable
h_C = np.array([h1_star + 0.12,  *h_rest])  # h_1 > h_1*    => supercritical pitchfork

# ── ODE right-hand side ───────────────────────────────────────────────────────
def ode_rhs(t, y, h_vec):
    X = y.reshape(L, d)
    logits = X @ W @ X.T                          # (L,L)
    logits -= logits.max(axis=1, keepdims=True)
    sm = np.exp(logits)
    sm /= sm.sum(axis=1, keepdims=True)           # row-wise softmax
    attn = sm @ X                                  # (L,d)  attention output
    dX = (h_vec[:, None] - 1.0) * X + gamma[:, None] * (attn @ V.T)
    return dX.ravel()

t_eval = np.linspace(0, T, N_t)

def solve_ode(h_vec, y0):
    sol = solve_ivp(ode_rhs, (0, T), y0, args=(h_vec,),
                    t_eval=t_eval, method="RK45",
                    rtol=1e-8, atol=1e-10, max_step=0.04)
    return sol.t, sol.y.T   # (N_t, L*d)

# ── fixed-point finder with tighter deduplication ────────────────────────────
STAB_COLORS  = {"stable": "#1f77b4", "unstable": "#d62728", "saddle": "#2ca02c"}
STAB_MARKERS = {"stable": "o",       "unstable": "s",       "saddle": "D"}

def find_fps(h_vec, n_random=600, res_tol=1e-7, dedup_tol=5e-3):
    def F(y):
        return ode_rhs(0.0, y, h_vec)

    def jac_num(y, eps=1e-5):
        n = len(y); J = np.zeros((n, n)); f0 = F(y)
        for j in range(n):
            yp = y.copy(); yp[j] += eps
            J[:, j] = (F(yp) - f0) / eps
        return J

    seeds = [np.zeros(L * d)]
    for _ in range(n_random):
        r = rng.uniform(0.02, 2.0)
        seeds.append(rng.standard_normal(L * d) * r)

    seen_y, result = [], []
    for y0 in seeds:
        try:
            ystar, _, ier, _ = fsolve(F, y0, full_output=True)
        except Exception:
            continue
        if ier != 1 or np.linalg.norm(F(ystar)) > res_tol:
            continue
        if any(np.linalg.norm(ystar - ys) < dedup_tol for ys in seen_y):
            continue
        seen_y.append(ystar.copy())
        ev_re = np.linalg.eigvals(jac_num(ystar)).real
        n_pos = int((ev_re > 1e-4).sum())
        n_neg = int((ev_re < -1e-4).sum())
        if n_pos == 0:
            stab = "stable"
        elif n_neg == 0:
            stab = "unstable"
        else:
            stab = "saddle"
        result.append((ystar.copy(), stab, ev_re))
    return result

print("\nFinding fixed points...")
fp_A = find_fps(h_A)
fp_B = find_fps(h_B)
fp_C = find_fps(h_C)

for lab, fps in [("A", fp_A), ("B", fp_B), ("C", fp_C)]:
    print(f"\nCase {lab}: {len(fps)} FP(s)")
    for i, (y, s, r) in enumerate(fps):
        print(f"  FP{i}: ||y||={np.linalg.norm(y):.4f}  stab={s}  max_Re={r.max():.4f}")

# ── initial conditions ────────────────────────────────────────────────────────
N_ic     = 10
ic_list  = [rng.standard_normal(L * d) * 0.30 for _ in range(N_ic)]
ic_single = rng.standard_normal(L * d) * 0.20

CASE_COLORS  = {"A": "#1f77b4", "B": "#d62728", "C": "#2ca02c"}
LAYER_COLORS = plt.cm.tab10(np.linspace(0, 0.9, L))

case_configs = [
    ("A", h_A, fp_A, r"Case A: all $h_i<1$ — stable origin"),
    ("B", h_B, fp_B, r"Case B: $h_1\gg h_1^*$ — unstable origin"),
    ("C", h_C, fp_C, r"Case C: $h_1$ slightly $>h_1^*$ — supercritical"),
]

# ── FIGURE 1: ||X||(t) multiple ICs  +  ||X_ell||(t) single IC ──────────────
n_rows = 1 + L    # row 0 = global norm, rows 1..5 = per-layer norms
fig1, axes1 = plt.subplots(n_rows, 3, figsize=(15, 3.0 * n_rows),
                            constrained_layout=True)
fig1.suptitle(
    r"SHC-1 Simulation — Scenario 1  ($L=5$, $d=2$, "
    f"$h_1^*={h1_star:.3f}$)",
    fontsize=13, fontweight="bold"
)

fp_legend_lines = [
    Line2D([0],[0], color=STAB_COLORS["stable"],   ls="--", lw=1.6, label="stable FP"),
    Line2D([0],[0], color=STAB_COLORS["unstable"], ls="--", lw=1.6, label="unstable FP"),
    Line2D([0],[0], color=STAB_COLORS["saddle"],   ls="--", lw=1.6, label="saddle FP"),
]

for col, (key, h_vec, fps, title) in enumerate(case_configs):

    # row 0 — global norm from multiple ICs
    ax = axes1[0, col]
    ax.set_title(title, fontsize=9.5, pad=4)
    for ic_idx, ic in enumerate(ic_list):
        t, Y = solve_ode(h_vec, ic)
        norms = np.linalg.norm(Y.reshape(len(t), L, d), axis=(1, 2))
        ax.plot(t, norms, color=CASE_COLORS[key],
                lw=3.6 if ic_idx == 0 else 1.6,
                alpha=0.9 if ic_idx == 0 else 0.40)
    for (ystar, stab, _) in fps:
        ax.axhline(np.linalg.norm(ystar), color=STAB_COLORS[stab],
                   lw=1.5, ls="--", alpha=0.85, zorder=3)
    ax.set_xlabel("depth $t$", fontsize=9)
    ax.set_ylabel(r"$\|X(t)\|$", fontsize=9)
    ax.set_xlim(0, T); ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.22); ax.tick_params(labelsize=8)
    if col == 2:
        ax.legend(handles=fp_legend_lines, fontsize=7.5, loc="upper right")

    # rows 1..L — per-layer norms from single IC
    t1, Y1 = solve_ode(h_vec, ic_single)
    X1t = Y1.reshape(len(t1), L, d)

    for ell in range(L):
        ax = axes1[ell + 1, col]
        ln = np.linalg.norm(X1t[:, ell, :], axis=1)
        ax.plot(t1, ln, color=LAYER_COLORS[ell], lw=3.6,
                label=f"$\\ell={ell+1}$")
        for (ystar, stab, _) in fps:
            Xstar = ystar.reshape(L, d)
            ax.axhline(np.linalg.norm(Xstar[ell]),
                       color=STAB_COLORS[stab], lw=1.2, ls="--", alpha=0.80, zorder=3)
        if ell == 0:
            ax.set_title(f"Case {key}: layer norms", fontsize=9, pad=3)
        ax.set_xlabel("depth $t$", fontsize=9)
        ax.set_ylabel(f"$\\|X_{{\\ell={ell+1}}}\\|$", fontsize=9)
        ax.set_xlim(0, T); ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.22); ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, loc="upper right")

Path("outputs").mkdir(exist_ok=True)
plt.savefig("outputs/shc1_trajectories.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("Saved: shc1_trajectories.png")

# ── FIGURE 2: bifurcation diagram ────────────────────────────────────────────
print("\nBuilding bifurcation diagram...")
h1_scan = np.concatenate([
    np.linspace(0.2,          h1_star - 0.08, 45),
    np.linspace(h1_star-0.08, h1_star + 0.08, 55),
    np.linspace(h1_star+0.08, h1_star + 1.6,  50),
])

bif = {"stable": ([], []), "unstable": ([], []), "saddle": ([], [])}

for h1_val in h1_scan:
    fps_scan = find_fps(np.array([h1_val, *h_rest]), n_random=200, dedup_tol=8e-3)
    for (ystar, stab, _) in fps_scan:
        bif[stab][0].append(h1_val)
        bif[stab][1].append(np.linalg.norm(ystar))

fig2, ax2 = plt.subplots(figsize=(8.5, 5))
for stab, color, marker in [
    ("stable",   STAB_COLORS["stable"],   "o"),
    ("unstable", STAB_COLORS["unstable"], "s"),
    ("saddle",   STAB_COLORS["saddle"],   "D"),
]:
    xs, ys = bif[stab]
    if xs:
        ax2.scatter(xs, ys, c=color, s=28, marker=marker,
                    zorder=3, label=f"{stab} FP", alpha=0.75)

ax2.axvline(h1_star, color="gray", ls=":", lw=2,
            label=f"$h_1^*={h1_star:.3f}$")
ax2.set_xlabel("bifurcation parameter $h_1$", fontsize=11)
ax2.set_ylabel(r"$\|X^*\|$ at equilibrium", fontsize=11)
ax2.set_title(
    r"Bifurcation Diagram: Equilibrium Norms vs $h_1$" "\n"
    "(blue = stable, red = unstable, green = saddle)",
    fontsize=11
)
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.25); ax2.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig("outputs/shc1_bifurcation.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("Saved: shc1_bifurcation.png")

# ── FIGURE 3: 2-D phase portrait (layer 1, d=2) ──────────────────────────────
print("\nBuilding phase portrait...")
fig3, axes3 = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

for col, (key, h_vec, fps, title) in enumerate(case_configs):
    ax = axes3[col]
    ax.set_title(title, fontsize=9.5)
    for ic in ic_list:
        t, Y = solve_ode(h_vec, ic)
        X1 = Y.reshape(len(t), L, d)[:, 0, :]    # layer 1, shape (N_t, 2)
        ax.plot(X1[:, 0], X1[:, 1],
                color=CASE_COLORS[key], lw=1.8, alpha=0.5)
        ax.plot(X1[0, 0], X1[0, 1], "k.", ms=5, zorder=5)
        ax.annotate("", xy=X1[-1], xytext=X1[-2],
                    arrowprops=dict(arrowstyle="->",
                                   color=CASE_COLORS[key], lw=2.4))
    for (ystar, stab, _) in fps:
        Xstar = ystar.reshape(L, d)
        ax.scatter(Xstar[0, 0], Xstar[0, 1],
                   c=STAB_COLORS[stab], s=90,
                   marker=STAB_MARKERS[stab],
                   zorder=6, edgecolors="k", linewidths=0.6)
    ax.set_xlabel(r"$X_{1,1}$", fontsize=10)
    ax.set_ylabel(r"$X_{1,2}$", fontsize=10)
    ax.axhline(0, color="k", lw=0.4, alpha=0.3)
    ax.axvline(0, color="k", lw=0.4, alpha=0.3)
    ax.grid(True, alpha=0.2); ax.tick_params(labelsize=8)

fp_scatter_leg = [
    Line2D([0],[0], marker="o", color="w", markerfacecolor=STAB_COLORS["stable"],
           markersize=10, markeredgecolor="k", label="stable FP"),
    Line2D([0],[0], marker="s", color="w", markerfacecolor=STAB_COLORS["unstable"],
           markersize=10, markeredgecolor="k", label="unstable FP"),
    Line2D([0],[0], marker="D", color="w", markerfacecolor=STAB_COLORS["saddle"],
           markersize=10, markeredgecolor="k", label="saddle FP"),
    Line2D([0],[0], marker=".", color="k", markersize=8, ls="", label="start"),
]
axes3[2].legend(handles=fp_scatter_leg, fontsize=8.5, loc="upper right")
fig3.suptitle(
    r"Phase Portrait: layer-1 projection $(X_{1,1},\,X_{1,2})$"
    "\n(dots = trajectory start, arrows = trajectory direction)",
    fontsize=11, fontweight="bold"
)
plt.savefig("outputs/shc1_phase_portrait.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("Saved: shc1_phase_portrait.png")
print("\nAll done.")
