"""
Hyper-Connection (HC) dynamical system simulation.
L=5 tokens, d=1.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.size": 11.0,
    "axes.titlesize": 13.0,
    "axes.labelsize": 12.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.0,
})

rng = np.random.default_rng(42)

# ── fixed parameters ──────────────────────────────────────────────────────────
L     = 5
d     = 1
v     = -1.0    # V^T scalar, eigenvalue < 0
w     =  1.0    # W scalar > 0
alpha = np.ones(L)
beta  = np.ones(L)

V_mat = np.array([[v]])             # d×d matrix (d=1)
V_eigenvalues = np.linalg.eigvalsh(V_mat)
lam_max   = V_eigenvalues.max()    # largest eigenvalue of V^T
threshold = L / lam_max            # = -5.0

print(f"V = {V_mat}")
print(f"V eigenvalues: {V_eigenvalues}")
print(f"λ_max = {lam_max:.4f}")
print(f"threshold L/λ_max = {threshold:.4f}")

# ── case parameters chosen to satisfy each condition ─────────────────────────
# sum_i alpha_i*beta_i/(1-h_i) with alpha=beta=1, h_rest=0:
#   = 1/(1-h_1) + 4

# Case 1: all h_i < 0
h_case1 = np.array([-0.5, -0.5, -0.5, -0.5, -0.5])

# Case 2: h_1>1, h_i<1 for i>=2, sum < threshold=-5
# h_1=1.05: sum = 1/(1-1.05) + 4 = -20 + 4 = -16 < -5
h_case2 = np.array([1.05, 0.0, 0.0, 0.0, 0.0])

# Case 3: sum = threshold exactly → 1/(1-h_1) + 4 = -5 → h_1 = 1 + 1/9
h_case3 = np.array([1.0 + 1.0/9.0, 0.0, 0.0, 0.0, 0.0])

# Case 4: sum > threshold=-5
# h_1=1.5: sum = 1/(1-1.5) + 4 = -2 + 4 = 2 > -5
h_case4 = np.array([1.5, 0.0, 0.0, 0.0, 0.0])

# Case 5: at least two h_i > 1
# h_1=1.5, h_2=1.2: sum = -2 + (-5) + 3 = -4 > -5
h_case5 = np.array([1.5, 1.2, 0.0, 0.0, 0.0])

cases = [
    ("Case 1", h_case1, r"all $h_i < 0$"),
    ("Case 2", h_case2, r"$h_1>1$, sum $< \frac{L}{\lambda_{\max}}$"),
    ("Case 3", h_case3, r"sum $= \frac{L}{\lambda_{\max}}$ (boundary)"),
    ("Case 4", h_case4, r"sum $> \frac{L}{\lambda_{\max}}$ (pitchfork)"),
    ("Case 5", h_case5, r"two $h_i > 1$"),
]

print()
for name, h_vec, _ in cases:
    s = sum(alpha[i]*beta[i]/(1.0-h_vec[i]) for i in range(L) if abs(1-h_vec[i]) > 1e-10)
    print(f"{name}: h={h_vec}  sum={s:.3f}")

# ── ODE ───────────────────────────────────────────────────────────────────────
def ode_rhs(t, y, h_vec):
    ay = alpha * y
    logits = np.outer(ay, ay) * w
    logits -= logits.max(axis=1, keepdims=True)
    sm = np.exp(logits)
    sm /= sm.sum(axis=1, keepdims=True)
    attn = sm @ ay
    return (h_vec - 1.0) * y + beta * v * attn

T_default = 20.0
T_case3   = 300.0   # extended time to show slow convergence at boundary
N_ic      = 10

def solve_ode(h_vec, y0, T=T_default):
    t_eval = np.linspace(0, T, 800)
    sol = solve_ivp(ode_rhs, (0, T), y0, args=(h_vec,),
                    t_eval=t_eval, method="RK45",
                    rtol=1e-8, atol=1e-10, max_step=T/400)
    return sol.t, sol.y.T   # (N_t, L)

# ── fixed-point finder ────────────────────────────────────────────────────────
STAB_COLORS = {"stable": "#1f77b4", "saddle": "#f2c94c"}

def find_fps(h_vec, n_random=2000, res_tol=1e-7, dedup_rtol=0.01):
    def F(y):
        return ode_rhs(0.0, y, h_vec)

    def jac_num(y, eps=1e-5):
        n = len(y); J = np.zeros((n, n)); f0 = F(y)
        for j in range(n):
            yp = y.copy(); yp[j] += eps
            J[:, j] = (F(yp) - f0) / eps
        return J

    seeds = [np.zeros(L)]
    for _ in range(n_random):
        r = rng.uniform(0.02, 6.0)
        seeds.append(rng.standard_normal(L) * r)

    seen_y, result = [], []
    for y0 in seeds:
        try:
            ystar, _, ier, _ = fsolve(F, y0, full_output=True)
        except Exception:
            continue
        if ier != 1 or np.linalg.norm(F(ystar)) > res_tol:
            continue
        if any(np.linalg.norm(ystar - ys) / max(1.0, np.linalg.norm(ystar)) < dedup_rtol
               for ys in seen_y):
            continue
        seen_y.append(ystar.copy())
        ev_re = np.linalg.eigvals(jac_num(ystar)).real
        stab = "stable" if (ev_re < 1e-4).all() else "saddle"
        result.append((ystar.copy(), stab, ev_re))
    return result

print()
all_fps = []
for name, h_vec, _ in cases:
    fps = find_fps(h_vec)
    all_fps.append(fps)
    print(f"{name}: {len(fps)} FP(s)")
    for i, (y, s, r) in enumerate(fps):
        print(f"  FP{i}: ||y||={np.linalg.norm(y):.4f}  stab={s}  max_Re={r.max():.4f}")

# ── initial conditions ────────────────────────────────────────────────────────
ic_list   = [rng.standard_normal(L) * 0.3 for _ in range(N_ic)]
ic_single = rng.standard_normal(L) * 0.3

CASE_COLORS  = plt.cm.tab10(np.linspace(0, 0.45, len(cases)))
TOKEN_COLORS = plt.cm.Set2(np.linspace(0, 1.0, L))

# ── Figure 1: trajectories ────────────────────────────────────────────────────
fig1, axes1 = plt.subplots(1, len(cases), figsize=(20, 4.2), constrained_layout=False)
fig1.subplots_adjust(left=0.04, right=0.995, bottom=0.16, top=0.88, wspace=0.16)

for col, ((name, h_vec, desc), fps, cc) in enumerate(zip(cases, all_fps, CASE_COLORS)):

    T_plot = T_case3 if name == "Case 3" else T_default

    # ||X(t)|| from multiple ICs
    ax = axes1[col]
    ax.set_title(name, fontsize=26, pad=12)
    ax.set_box_aspect(1)
    for ic_idx, ic in enumerate(ic_list):
        t, Y = solve_ode(h_vec, ic, T=T_plot)
        norms = np.linalg.norm(Y, axis=1)
        ax.plot(t, norms, color=cc,
                lw=4.0 if ic_idx == 0 else 2.0,
                alpha=0.95 if ic_idx == 0 else 0.6)
    shown_fp_stabilities = set()
    for (ystar, stab, _) in fps:
        fp_norm = np.linalg.norm(ystar)
        lw = 2.0 if fp_norm < 1e-6 else 1.4
        label = stab if stab not in shown_fp_stabilities else "_nolegend_"
        shown_fp_stabilities.add(stab)
        ax.axhline(fp_norm, color=STAB_COLORS[stab],
                   lw=lw, ls="--", alpha=0.9, zorder=3,
                   label=label)
    ax.set_xlabel("$t$", fontsize=22, labelpad=12)
    if col == 0:
        ax.set_ylabel(r"$\|X(t)\|$", fontsize=22, labelpad=12)
    ax.set_xlim(0, T_plot); ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.22); ax.tick_params(labelsize=14, pad=2)
    ax.legend(fontsize=12, loc="upper right")

plt.savefig("shc_trajectories.png", dpi=150, bbox_inches="tight")
plt.savefig("shc_trajectories.pdf", bbox_inches="tight")
plt.close()
print("\nSaved: shc_trajectories.png")

# ── Figure 1b: trajectories for Cases 1, 3, and 5 only ───────────────────────
selected_case_indices = [0, 2, 4]
fig1b, axes1b = plt.subplots(
    1,
    len(selected_case_indices),
    figsize=(12, 4.2),
    constrained_layout=False,
)
fig1b.subplots_adjust(left=0.07, right=0.995, bottom=0.16, top=0.88, wspace=0.20)

for col, case_idx in enumerate(selected_case_indices):
    name, h_vec, _desc = cases[case_idx]
    fps = all_fps[case_idx]
    cc = CASE_COLORS[case_idx]
    T_plot = T_case3 if name == "Case 3" else T_default

    ax = axes1b[col]
    ax.set_title(name, fontsize=20, pad=10)
    ax.set_box_aspect(1)
    for ic_idx, ic in enumerate(ic_list):
        t, Y = solve_ode(h_vec, ic, T=T_plot)
        norms = np.linalg.norm(Y, axis=1)
        ax.plot(
            t,
            norms,
            color=cc,
            lw=4.0 if ic_idx == 0 else 2.0,
            alpha=0.95 if ic_idx == 0 else 0.6,
        )
    shown_fp_stabilities = set()
    for (ystar, stab, _) in fps:
        fp_norm = np.linalg.norm(ystar)
        lw = 2.0 if fp_norm < 1e-6 else 1.4
        label = stab if stab not in shown_fp_stabilities else "_nolegend_"
        shown_fp_stabilities.add(stab)
        ax.axhline(
            fp_norm,
            color=STAB_COLORS[stab],
            lw=lw,
            ls="--",
            alpha=0.9,
            zorder=3,
            label=label,
        )
    ax.set_xlabel("$t$", fontsize=16, labelpad=10)
    if col == 0:
        ax.set_ylabel(r"$\|X(t)\|$", fontsize=16, labelpad=10)
    ax.set_xlim(0, T_plot)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.22)
    ax.tick_params(labelsize=18, pad=4)
    ax.legend(fontsize=16, loc="upper right")

plt.savefig("shc_trajectories_cases_1_3_5.png", dpi=150, bbox_inches="tight")
plt.savefig("shc_trajectories_cases_1_3_5.pdf", bbox_inches="tight")
plt.close()
print("Saved: shc_trajectories_cases_1_3_5.png")

# ── Figure 2: bifurcation diagram — fix h_2..5=0, vary h_1 ───────────────────
print("Building bifurcation diagram...")
h_bif_rest    = np.zeros(L - 1)
h1_bif_star   = 1.0 + 1.0/9.0   # exact boundary: sum = threshold

h1_scan = np.concatenate([
    np.linspace(0.5,                   h1_bif_star - 0.05, 50),
    np.linspace(h1_bif_star - 0.05,   h1_bif_star + 0.05, 60),
    np.linspace(h1_bif_star + 0.05,   h1_bif_star + 1.0,  40),
])

bif = {"stable": ([], []), "saddle": ([], [])}

for h1_val in h1_scan:
    fps_scan = find_fps(np.concatenate([[h1_val], h_bif_rest]), n_random=400)
    for (ystar, stab, _) in fps_scan:
        bif[stab][0].append(h1_val)
        bif[stab][1].append(float(ystar[0]))

fig2, ax2 = plt.subplots(figsize=(9, 5))
for stab, color in [("stable", STAB_COLORS["stable"]), ("saddle", STAB_COLORS["saddle"])]:
    xs, ys = np.array(bif[stab][0]), np.array(bif[stab][1])
    if len(xs) == 0:
        continue
    for mask, lbl in [
        (np.abs(ys) < 0.05, stab),
        (ys >  0.05,        "_nolegend_"),
        (ys < -0.05,        "_nolegend_"),
    ]:
        bx, by = xs[mask], ys[mask]
        if len(bx) < 2:
            continue
        order = np.argsort(bx)
        ax2.plot(bx[order], by[order], color=color, lw=2.2, label=lbl, zorder=3)

ax2.axvline(h1_bif_star, color="gray", ls=":", lw=2,
            label=rf"$h_1^*={h1_bif_star:.3f}$")
ax2.axhline(0, color="k", lw=0.5, alpha=0.35)
ax2.set_xlabel(r"$h_1$", fontsize=22)
ax2.set_ylabel(r"$X^*$", fontsize=22)
ax2.tick_params(axis="both", labelsize=18)
ax2.legend(fontsize=15)
ax2.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig("shc_bifurcation.png", dpi=150, bbox_inches="tight")
plt.savefig("shc_bifurcation.pdf", bbox_inches="tight")
plt.close()
print("Saved: shc_bifurcation.png")
print("Saved: shc_bifurcation.pdf")
print("\nDone.")
