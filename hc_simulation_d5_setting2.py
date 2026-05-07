"""
HC dynamical system – Scenario 2 cases.
L=5 tokens, d=5 dimensions, V^T has at least one positive eigenvalue.

Scenario 2 from hc_96l_config_hyperparameters.md:
  Case 2.1 – converged : all h_l < 1 AND  sum < L / lambda_max
  Case 2.2 – critical  : all h_l < 1 AND  sum = L / lambda_max   (h1 = h1*)
  Case 2.3 – diverged  : all h_l < 1 AND  sum > L / lambda_max   (h1 in (h1*, 1))
  Case 2.4 – diverged  : some h_l > 1  (here h_1 > 1)

where  sum = sum_{i=1}^{L}  gamma_i / (1 - h_i).

Simulation and plot style mirrors hc_simulation_d5.py.
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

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

# ── fixed global parameters ───────────────────────────────────────────────────
L = 5
d = 5
T = 18.0
N_T = 700
N_IC = 8

alpha = np.ones(L)
beta  = np.ones(L)
gamma = alpha * beta

# h_2, ..., h_5 fixed and < 1 for all Scenario-2 cases (except 2.4 variant)
h_rest = np.array([-1.6, -2.0, -2.4, -2.8])

# Positive-definite W
W = 0.20 * np.eye(d)

STAB_COLORS = {
    "stable":   "#1f77b4",
    "unstable": "#d62728",
    "saddle":   "#f2c94c",
    "center":   "#7f7f7f",
}

# ── V^T construction (Scenario 2: at least one positive eigenvalue) ────────────
def orthogonal_matrix(dim: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


def make_vt(n_positive: int = 1) -> np.ndarray:
    """Symmetric V^T with exactly n_positive positive eigenvalues."""
    positive = np.linspace(2.0, 1.2, n_positive)
    negative = -np.linspace(0.8, 1.6, d - n_positive)
    eigvals  = np.concatenate([positive, negative])
    q  = orthogonal_matrix(d)
    vt = q @ np.diag(eigvals) @ q.T
    vt = 0.5 * (vt + vt.T)
    return vt


LAMBDA_MAX = None  # set per run
VT = None          # set per run


# ── critical-value formula ────────────────────────────────────────────────────
def total_sum(h_vec: np.ndarray) -> float:
    return float(np.sum(gamma / (1.0 - h_vec)))


def threshold(lambda_max: float) -> float:
    return L / lambda_max


def h1_star(lambda_max: float, h_rest_vec: np.ndarray = h_rest) -> float:
    rest_sum = float(np.sum(gamma[1:] / (1.0 - h_rest_vec)))
    denom    = threshold(lambda_max) - rest_sum
    if abs(denom) < 1e-12:
        raise ValueError("h_1* denominator too close to zero")
    return 1.0 - gamma[0] / denom


def make_h_vec(h1: float) -> np.ndarray:
    return np.array([h1, *h_rest])


# ── Scenario-2 case definitions ────────────────────────────────────────────────
def trajectory_endpoint_seeds(vt: np.ndarray, h_vec: np.ndarray,
                               n_seeds: int = 6) -> list[np.ndarray]:
    """Run short trajectories and return final states as fixed-point seeds."""
    seeds = []
    for s in np.linspace(0.1, 3.0, n_seeds):
        ic = s * rng.standard_normal(L * d)
        ic = ic / np.linalg.norm(ic) * s
        _, y = solve_ode(h_vec, vt, ic, t_final=T)
        seeds.append(y[-1])
    return seeds


def build_cases(vt: np.ndarray, lambda_max: float) -> list[dict]:
    h1s         = h1_star(lambda_max)
    h1_below    = h1s - 0.25
    h1_critical = h1s
    h1_above    = 0.5 * (h1s + 1.0)
    h1_gt1      = 1.30

    specs = [
        dict(label="2.1", name="Case 2.1 – converged",              h1=h1_below,    tmax=T,    expected="converged"),
        dict(label="2.2", name="Case 2.2 – critical",               h1=h1_critical,  tmax=T,    expected="critical"),
        dict(label="2.3", name="Case 2.3 – diverged",              h1=h1_above,    tmax=T,    expected="diverged"),
        dict(label="2.4", name="Case 2.4 – diverged",              h1=h1_gt1,      tmax=T,    expected="diverged"),
    ]
    cases = []
    for sp in specs:
        h_vec  = make_h_vec(sp["h1"])
        s      = total_sum(h_vec)
        thresh = threshold(lambda_max)
        traj_seeds = trajectory_endpoint_seeds(vt, h_vec)
        fps    = find_fixed_points(vt, h_vec, n_random=45, extra_seeds=traj_seeds)
        cases.append({**sp, "h_vec": h_vec, "sum": s, "thresh": thresh,
                      "fps": fps, "h1_star": h1s})
    return cases


# ── ODE ───────────────────────────────────────────────────────────────────────
def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ode_rhs(t, y, h_vec, vt):
    del t
    x  = y.reshape(L, d)
    ax = alpha[:, None] * x
    sm = softmax_rows(ax @ W @ ax.T)
    coupling = (sm @ ax) @ vt
    dx = (h_vec[:, None] - 1.0) * x + beta[:, None] * coupling
    return dx.ravel()


def solve_ode(h_vec, vt, y0, t_final=T):
    t_eval = np.linspace(0.0, t_final, N_T)
    sol = solve_ivp(
        ode_rhs, (0.0, t_final), y0,
        args=(h_vec, vt),
        t_eval=t_eval, method="RK45",
        rtol=1e-8, atol=1e-10,
        max_step=t_final / 450.0,
    )
    return sol.t, sol.y.T


# ── fixed-point search ────────────────────────────────────────────────────────
def numerical_jacobian(fun, y, eps=1e-5):
    f0 = fun(y)
    jac = np.zeros((len(y), len(y)))
    for j in range(len(y)):
        yp = y.copy(); yp[j] += eps
        jac[:, j] = (fun(yp) - f0) / eps
    return jac


def jacobian_at_origin(h_vec, vt):
    jac = np.zeros((L * d, L * d))
    for i in range(L):
        row = slice(i * d, (i + 1) * d)
        jac[row, row] += (h_vec[i] - 1.0) * np.eye(d)
        for j in range(L):
            col = slice(j * d, (j + 1) * d)
            jac[row, col] += (beta[i] * alpha[j] / L) * vt.T
    return jac


def classify_fp(ev_re, tol=1e-4):
    n_pos = int((ev_re > tol).sum())
    n_neg = int((ev_re < -tol).sum())
    if n_pos == 0 and n_neg > 0:
        return "stable"
    if n_pos > 0 and n_neg > 0:
        return "saddle"
    if n_pos > 0:
        return "unstable"
    return "center"


def make_seeds(vt, h_vec, n_random):
    eigvals, eigvecs = np.linalg.eigh(vt)
    order = np.argsort(eigvals)[::-1]
    seeds = [np.zeros(L * d)]
    for idx in order[:4]:
        vec = eigvecs[:, idx]
        weights = beta / np.maximum(np.abs(1.0 - h_vec), 1e-8)
        signs = np.sign(1.0 - h_vec)
        for amp in (0.15, 0.6, 1.4, 2.8):
            for s in (1, -1):
                x0 = s * amp * (weights * signs)[:, None] * vec[None, :]
                seeds.append(x0.ravel())
    for _ in range(n_random):
        seeds.append(rng.uniform(0.05, 2.5) * rng.standard_normal(L * d))
    return seeds


def find_fixed_points(vt, h_vec, n_random=40, extra_seeds=None,
                      res_tol=1e-7, dedup_tol=2e-2):
    def f(y):
        return ode_rhs(0.0, y, h_vec, vt)

    seeds = make_seeds(vt, h_vec, n_random)
    if extra_seeds:
        seeds = list(extra_seeds) + seeds

    fps, seen = [], []
    for y0 in seeds:
        try:
            ystar, _, ier, _ = fsolve(f, y0, full_output=True, xtol=1e-10, maxfev=4000)
        except Exception:
            continue
        if ier != 1 or np.linalg.norm(f(ystar)) > res_tol:
            continue
        if any(np.linalg.norm(ystar - p) < dedup_tol for p in seen):
            continue
        seen.append(ystar.copy())
        jac = jacobian_at_origin(h_vec, vt) if np.linalg.norm(ystar) < 1e-8 else numerical_jacobian(f, ystar)
        ev_re = np.linalg.eigvals(jac).real
        fps.append((ystar.copy(), classify_fp(ev_re), ev_re))

    fps.sort(key=lambda item: np.linalg.norm(item[0]))
    return fps


# ── printing ──────────────────────────────────────────────────────────────────
def print_summary(cases, vt, lambda_max, n_positive):
    print(f"\nScenario 2: V^T has n_positive={n_positive} positive eigenvalue(s)")
    print(f"  lambda_max = {lambda_max:.4f}")
    print(f"  threshold  L/lambda_max = {threshold(lambda_max):.4f}")
    print(f"  h_1* = {h1_star(lambda_max):.6f}")
    print(f"  V^T eigenvalues: {np.linalg.eigvalsh(vt)}")

    for case in cases:
        h_vec = case["h_vec"]
        h1s   = case["h1_star"]
        print(f"\n{case['name']}")
        print(f"  h_1 = {h_vec[0]:.4f}  (h_1* = {h1s:.4f})")
        print(f"  sum gamma_i/(1-h_i) = {case['sum']:.6f}  threshold = {case['thresh']:.6f}")
        relation = "<" if case["sum"] < case["thresh"] - 1e-9 else ("=" if abs(case["sum"] - case["thresh"]) < 1e-6 else ">")
        print(f"  sum {relation} threshold  →  {case['expected']}")
        fps = case["fps"]
        by_stab = {}
        for _, s, _ in fps:
            by_stab[s] = by_stab.get(s, 0) + 1
        print(f"  fixed points: {len(fps)}  {by_stab}")
        for i, (ystar, stab, ev_re) in enumerate(fps[:8]):
            xn = np.linalg.norm(ystar.reshape(L, d), axis=1)
            print(f"    FP{i}: ||X*||={np.linalg.norm(ystar):.4f}  stab={stab:8s}  "
                  f"max_Re={ev_re.max(): .5f}  token_norms={np.round(xn, 3)}")


# ── trajectory plot ───────────────────────────────────────────────────────────
def plot_trajectories(row_specs: list[dict], output_prefix="hc_d5_setting2", tight=False, ic_list=None):
    n_rows = len(row_specs)
    n_cols = len(row_specs[0]["cases"])
    fs = 1.4 if tight else 1.0
    if tight:
        plt.rcParams.update({
            "axes.labelsize": 12.0 * fs,
            "xtick.labelsize": 10.5 * fs,
            "ytick.labelsize": 10.5 * fs,
            "legend.fontsize": 10.0 * fs,
        })
    if ic_list is None:
        ic_scales = [0.2, 0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5]
        ic_list = [s * rng.standard_normal(L * d) / np.sqrt(L * d) * np.sqrt(L * d)
                   for s in ic_scales]
        # normalise so ||ic|| ≈ scale
        ic_list = [s * rng.standard_normal(L * d) for s in ic_scales]
        ic_list = [ic / np.linalg.norm(ic) * s for ic, s in zip(ic_list, ic_scales)]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.35 * n_rows),
                             constrained_layout=False)
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    case_colors = {
        "2.1": plt.cm.tab10(0),
        "2.2": plt.cm.tab10(1),
        "2.3": plt.cm.tab10(2),
        "2.4": plt.cm.tab10(3),
    }

    for row, rs in enumerate(row_specs):
        vt = rs["vt"]
        n_pos = rs["n_positive"]
        cases = rs["cases"]
        for col, case in enumerate(cases):
            ax = axes[row, col]
            h_vec = case["h_vec"]
            fps   = case["fps"]
            title = f"Case {case['label'].split('.')[-1]}"
            ax.set_title(title, fontsize=11 * fs, pad=5)
            ax.set_box_aspect(1)

            max_traj_norm = 0.0
            for ic_idx, ic in enumerate(ic_list):
                t, y = solve_ode(h_vec, vt, ic, t_final=case["tmax"])
                norms = np.linalg.norm(np.nan_to_num(y).reshape(len(t), L, d), axis=(1, 2))
                max_traj_norm = max(max_traj_norm, float(norms.max()))
                ax.plot(t, norms, color=case_colors[case["label"]],
                        lw=4.0 if ic_idx == 0 else 2.0,
                        alpha=0.95 if ic_idx == 0 else 0.6)

            # collect all non-zero FP norms for y-range extension
            fp_norms = [(float(np.linalg.norm(ys)), st) for ys, st, _ in fps]

            use_log = False

            plotted: list[tuple[str, float]] = []
            has_zero_fp_line = False
            labeled: set[str] = set()
            shown_stabilities = (
                ("stable", "center", "saddle")
                if case["expected"] in ("converged", "critical")
                else ("stable", "center")
            )
            for n, stab in fp_norms:
                if stab not in shown_stabilities:
                    continue  # keep divergent panels uncluttered, but mark critical saddles
                if use_log and n < 1e-6:
                    continue  # norm=0 invisible on log scale
                if any(s == stab and abs(n - pn) < 0.1 for s, pn in plotted):
                    continue
                plotted.append((stab, n))
                lbl = stab if stab not in labeled else "_nolegend_"
                labeled.add(stab)
                has_zero_fp_line = has_zero_fp_line or n <= 1e-6
                lw = 2.0 if n < 1e-6 else 1.4
                ax.axhline(n, color=STAB_COLORS[stab], ls="--", lw=lw, alpha=0.9,
                           label=lbl, zorder=6)

            visible_fp_norms = [n for _, n in plotted if n > 1e-6]
            y_top = max_traj_norm * 1.1
            if visible_fp_norms:
                y_top = max(y_top, max(visible_fp_norms) * 1.15)
            if not use_log:
                y_bottom = -0.04 * y_top if has_zero_fp_line else 0.0
                ax.set_ylim(bottom=y_bottom, top=y_top)

            ax.set_xlabel("$t$", fontsize=10 * fs, labelpad=4)
            if col == 0:
                ax.set_ylabel(r"$\|X(t)\|$", fontsize=10 * fs, labelpad=4)
            ax.set_xlim(0.0, case["tmax"])
            ax.grid(True, alpha=0.22)
            ax.tick_params(labelsize=9 * fs, pad=2)

    handles_by_label = {}
    for ax in axes.ravel():
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label and not label.startswith("_"):
                handles_by_label.setdefault(label, handle)
    if handles_by_label:
        if tight:
            axes[0, 1].legend(
                handles_by_label.values(),
                handles_by_label.keys(),
                fontsize=9 * fs,
                loc="upper right",
                ncol=1,
                framealpha=0.9,
                bbox_to_anchor=(0.98, 0.88),
                bbox_transform=axes[0, 1].transAxes,
            )
        else:
            fig.legend(
                handles_by_label.values(),
                handles_by_label.keys(),
                fontsize=9,
                loc="upper center",
                ncol=len(handles_by_label),
                framealpha=0.9,
                bbox_to_anchor=(0.5, 0.995),
            )

    path = f"{output_prefix}_trajectories.png"
    if tight:
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.99), w_pad=0.0, h_pad=0.3)
        fig.subplots_adjust(wspace=0.35)
    else:
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.16, top=0.78, wspace=0.06)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88), w_pad=0.2, h_pad=0.2)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.savefig(f"{output_prefix}_trajectories.pdf", bbox_inches="tight")
    plt.close()
    if tight:
        plt.rcParams.update({
            "axes.labelsize": 12.0,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.0,
        })
    print(f"Saved: {path}")
    return ic_list


# ── bifurcation plot (h_1 scan) ───────────────────────────────────────────────
def plot_zero_branch(ax, h1_scan, vt, label=None):
    """X*=0 branch coloured by local stability."""
    lam = float(np.linalg.eigvalsh(vt).max())
    h1s = h1_star(lam)
    left_xs  = np.concatenate([h1_scan[h1_scan <= h1s], [h1s]])
    right_xs = np.concatenate([[h1s], h1_scan[h1_scan >= h1s]])

    segments = [("stable", left_xs)]
    if len(right_xs) > 1:
        h_vec = make_h_vec(right_xs[-1])
        ev_re = np.linalg.eigvals(jacobian_at_origin(h_vec, vt)).real
        segments.append((classify_fp(ev_re), right_xs))

    for idx, (stab, xs) in enumerate(segments):
        if len(xs) < 2:
            continue
        ax.plot(xs, np.zeros(len(xs)),
                color=STAB_COLORS[stab], lw=2.4, ls="-", alpha=1.0,
                label=label if idx == 0 else "_nolegend_", zorder=8)


def plot_branch_lines(ax, h1_scan, xs, ys, stab, label=None):
    xs, ys = np.asarray(xs), np.asarray(ys)
    if len(xs) == 0:
        return
    order = np.argsort(xs); xs, ys = xs[order], ys[order]
    y_span = max(float(np.ptp(ys)), 1.0)
    step = float(np.max(np.diff(h1_scan))) if len(h1_scan) > 1 else 1.0
    branches: list[list] = []
    for xv, yv in zip(xs, ys):
        best, best_d = None, np.inf
        for idx, br in enumerate(branches):
            lx, ly = br[-1]
            if abs(xv - lx) > 1.5 * step:
                continue
            if abs(yv - ly) < best_d:
                best, best_d = idx, abs(yv - ly)
        if best is None or best_d > 0.12 * y_span:
            branches.append([(xv, yv)])
        else:
            branches[best].append((xv, yv))

    first = True
    for br in branches:
        if len(br) < 2:
            continue
        bx, by = np.asarray(br).T
        ax.plot(bx, by, color=STAB_COLORS[stab], lw=2.0, alpha=0.95,
                label=label if first else "_nolegend_", zorder=3)
        first = False


def plot_bifurcation(cases, vt, output_prefix="hc_d5_setting2"):
    """Projected fixed-point amplitude vs h_1 for each Scenario-2 case."""
    lam = float(np.linalg.eigvalsh(vt).max())
    h1s = h1_star(lam)
    eigvals_vt, eigvecs_vt = np.linalg.eigh(vt)
    top_vec = eigvecs_vt[:, np.argmax(eigvals_vt)]
    proj_dir = np.tile(top_vec, L) / np.sqrt(L)

    h1_scan = np.concatenate([
        np.linspace(h1s - 0.70, h1s - 0.05, 45),
        np.linspace(h1s - 0.05, h1s + 0.05, 41),
        np.linspace(h1s + 0.05, h1s + 1.20, 60),
    ])

    fig, axes = plt.subplots(1, len(cases), figsize=(17, 4.5),
                              constrained_layout=True)
    fig.suptitle(
        r"HC Scenario 2 – bifurcation: $\langle X^*, u_{\max}\rangle$ vs $h_1$"
        "\n"
        r"$V^\top$ has 1 positive eigenvalue, $L=5$, $d=5$",
        fontweight="bold",
    )
    print("\nBuilding bifurcation diagrams...")

    for col, case in enumerate(cases):
        ax = axes[col]
        bif = {k: ([], []) for k in STAB_COLORS}
        cont_seeds: list = []

        for h1_val in h1_scan:
            h_vec = make_h_vec(h1_val)
            fps = find_fixed_points(vt, h_vec, n_random=4,
                                    extra_seeds=cont_seeds, dedup_tol=3e-2)
            cont_seeds = [fp[0] for fp in fps]
            for ystar, stab, _ in fps:
                if np.linalg.norm(ystar) < 1e-7:
                    continue
                bif[stab][0].append(h1_val)
                bif[stab][1].append(float(np.dot(ystar, proj_dir)))

        ax.set_title(case["name"] + rf"   $h_1={case['h_vec'][0]:.3f}$", fontsize=8)
        plot_zero_branch(ax, h1_scan, vt,
                         label="zero FP" if col == 0 else None)
        for stab in ("stable", "saddle", "unstable", "center"):
            plot_branch_lines(ax, h1_scan, *bif[stab], stab,
                              label=stab if col == 0 else None)

        ax.axvline(h1s, color="0.35", ls=":", lw=1.6,
                   label=rf"$h_1^*={h1s:.3f}$" if col == 0 else None)
        ax.axvline(case["h_vec"][0], color="0.05", ls="-.", lw=1.4, alpha=0.85,
                   label=r"case $h_1$" if col == 0 else None)
        ax.axhline(0.0, color="0.2", lw=0.6, alpha=0.35)
        ax.set_xlabel(r"$h_1$")
        ax.set_ylabel(r"$\langle X^*, \mathbf{1}_L \otimes u_{\max}/\sqrt{L}\rangle$")
        ax.grid(True, alpha=0.25)

    axes[0].legend(fontsize=8, loc="upper left")
    path = f"{output_prefix}_bifurcation.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    print("HC Scenario 2 simulation")
    print(f"L={L}, d={d},  alpha={alpha},  beta={beta},  gamma={gamma}")
    print(f"h_rest (h_2..h_5) = {h_rest}")
    print(f"W = {W[0,0]:.2f} * I_{d}")

    for n_pos in (1, 2):
        vt  = make_vt(n_positive=n_pos)
        lam = float(np.linalg.eigvalsh(vt).max())
        cases = build_cases(vt, lam)
        print_summary(cases, vt, lam, n_pos)
        prefix = f"hc_d5_setting2_np{n_pos}"
        ic_list = plot_trajectories([{"vt": vt, "n_positive": n_pos, "cases": cases}],
                                    output_prefix=prefix)
        plot_bifurcation(cases, vt, output_prefix=prefix)
        if n_pos == 2:
            cases_124 = [c for c in cases if c["label"].split(".")[-1] in ("1", "2", "4")]
            plot_trajectories([{"vt": vt, "n_positive": n_pos, "cases": cases_124}],
                              output_prefix=f"{prefix}_cases_1_2_4", tight=True,
                              ic_list=ic_list)
    print("\nDone.")


if __name__ == "__main__":
    main()
