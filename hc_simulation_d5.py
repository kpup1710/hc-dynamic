"""
Hyper-Connection (HC) dynamical system simulation.
L=5 tokens, d=5 dimensions, matrix-valued V^T.

This script implements the task described in hc-simulation-d5.md.
"""
import copy
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

warnings.filterwarnings("ignore")

rng = np.random.default_rng(42)

# ── fixed parameters ──────────────────────────────────────────────────────────
L = 5
d = 5
T = 18.0
N_T = 700
N_IC = 8

alpha = np.ones(L)
beta = np.ones(L)
gamma = alpha * beta

# Keep h_2,...,h_5 fixed for all cases and vary only h_1 in bifurcation scans.
# These values are free parameters. They must provide enough damping to offset
# the positive eigendirections of V^T; h_i=0 makes the trajectory examples blow
# up for lambda_max=2. Use distinct nonzero values so the tokens are not
# artificially symmetric.
h_rest = np.array([-1.6, -2.0, -2.4, -2.8])
if np.allclose(h_rest, 0.0):
    raise ValueError("h_2,...,h_5 must not all be zero")
if len(np.unique(np.round(h_rest, 12))) != L - 1:
    raise ValueError("h_2,...,h_5 should use distinct values")

# Positive definite W. A small scale keeps the softmax nonlinear but numerically
# gentle enough for fixed-point searches in the 25-dimensional state space.
W = 0.20 * np.eye(d)

STAB_COLORS = {
    "stable": "#1f77b4",    # blue
    "unstable": "#d62728",  # red
    "saddle": "#f2c94c",    # yellow
    "center": "#7f7f7f",
}


def orthogonal_matrix(dim):
    """Return a deterministic random orthogonal matrix."""
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


def make_vt(n_positive):
    """Construct symmetric V^T with exactly n_positive positive eigenvalues."""
    positive = np.linspace(2.0, 1.2, n_positive)
    negative = -np.linspace(0.8, 1.6, d - n_positive)
    eigvals = np.concatenate([positive, negative])
    q = orthogonal_matrix(d)
    vt = q @ np.diag(eigvals) @ q.T
    vt = 0.5 * (vt + vt.T)
    if not np.allclose(vt, vt.T, atol=1e-12):
        raise ValueError("constructed V^T is not symmetric")
    actual_eigvals = np.linalg.eigvalsh(vt)
    actual_n_positive = int((actual_eigvals > 1e-10).sum())
    actual_n_negative = int((actual_eigvals < -1e-10).sum())
    if actual_n_positive != n_positive or actual_n_negative != d - n_positive:
        raise ValueError(
            "constructed V^T has wrong inertia: "
            f"expected ({n_positive} positive, {d - n_positive} negative), "
            f"got ({actual_n_positive} positive, {actual_n_negative} negative)"
        )
    return vt


def h1_star_for(vt):
    lam_max = np.linalg.eigvalsh(vt).max()
    rest_sum = np.sum(gamma[1:] / (1.0 - h_rest))
    denom = L / lam_max - rest_sum
    if abs(denom) < 1e-12:
        raise ValueError("h_1* denominator is too close to zero")
    return 1.0 - gamma[0] / denom


def validate_h_vec(h_vec):
    if np.allclose(h_vec, 0.0):
        raise ValueError("h_i must not all be zero")
    if np.any(np.isclose(1.0 - h_vec, 0.0)):
        raise ValueError("h_i must avoid 1 because h_1* uses 1 / (1 - h_i)")


def softmax_rows(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def ode_rhs(t, y, h_vec, vt):
    del t
    x = y.reshape(L, d)
    ax = alpha[:, None] * x
    logits = ax @ W @ ax.T
    sm = softmax_rows(logits)
    attn = sm @ ax

    # V^T is symmetric in this experiment, so the row-vector implementation of
    # V^T acting on each attention output is simply attn @ V^T.
    coupling = attn @ vt
    dx = (h_vec[:, None] - 1.0) * x + beta[:, None] * coupling
    return dx.ravel()


def solve_ode(h_vec, vt, y0, t_final=T):
    t_eval = np.linspace(0.0, t_final, N_T)
    sol = solve_ivp(
        ode_rhs,
        (0.0, t_final),
        y0,
        args=(h_vec, vt),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        max_step=t_final / 450.0,
    )
    return sol.t, sol.y.T


def numerical_jacobian(fun, y, eps=1e-5):
    f0 = fun(y)
    jac = np.zeros((len(y), len(y)))
    for j in range(len(y)):
        yp = y.copy()
        yp[j] += eps
        jac[:, j] = (fun(yp) - f0) / eps
    return jac


def jacobian_at_origin(h_vec, vt):
    """Exact Jacobian at X=0.

    At X=0 the softmax logits are all zero, so each attention row is uniform.
    The derivative of the logits does not contribute because the value vectors
    are also zero at the origin.
    """
    jac = np.zeros((L * d, L * d))
    for i in range(L):
        row = slice(i * d, (i + 1) * d)
        jac[row, row] += (h_vec[i] - 1.0) * np.eye(d)
        for j in range(L):
            col = slice(j * d, (j + 1) * d)
            jac[row, col] += (beta[i] * alpha[j] / L) * vt.T
    return jac


def classify_fixed_point(ev_re, tol=1e-4):
    n_pos = int((ev_re > tol).sum())
    n_neg = int((ev_re < -tol).sum())
    if n_pos == 0 and n_neg > 0:
        return "stable"
    if n_pos > 0 and n_neg > 0:
        return "saddle"
    if n_pos > 0:
        return "unstable"
    return "center"


def linear_mode_seed(vt, h_vec, eigvec, amp):
    weights = beta / np.maximum(np.abs(1.0 - h_vec), 1e-8)
    signs = np.sign(1.0 - h_vec)
    layer_coeff = weights * signs
    x0 = amp * layer_coeff[:, None] * eigvec[None, :]
    return x0.ravel()


def make_seeds(vt, h_vec, n_random, extra_seeds=None):
    eigvals, eigvecs = np.linalg.eigh(vt)
    order = np.argsort(eigvals)[::-1]
    seeds = [np.zeros(L * d)]

    if extra_seeds:
        seeds.extend(extra_seeds)

    for idx in order[: max(1, min(d, 4))]:
        vec = eigvecs[:, idx]
        for amp in (0.15, 0.6, 1.4, 2.8):
            seeds.append(linear_mode_seed(vt, h_vec, vec, amp))
            seeds.append(linear_mode_seed(vt, h_vec, vec, -amp))

    for _ in range(n_random):
        radius = rng.uniform(0.05, 2.5)
        seeds.append(radius * rng.standard_normal(L * d))

    return seeds


def find_fixed_points(vt, h_vec, n_random=40, extra_seeds=None,
                      res_tol=1e-7, dedup_tol=2e-2):
    def f(y):
        return ode_rhs(0.0, y, h_vec, vt)

    fixed_points = []
    seen = []
    for y0 in make_seeds(vt, h_vec, n_random, extra_seeds=extra_seeds):
        try:
            ystar, _, ier, _ = fsolve(f, y0, full_output=True, xtol=1e-10, maxfev=4000)
        except Exception:
            continue

        residual = np.linalg.norm(f(ystar))
        if ier != 1 or residual > res_tol:
            continue
        if any(np.linalg.norm(ystar - prev) < dedup_tol for prev in seen):
            continue

        seen.append(ystar.copy())
        if np.linalg.norm(ystar) < 1e-8:
            jac = jacobian_at_origin(h_vec, vt)
        else:
            jac = numerical_jacobian(f, ystar)
        ev_re = np.linalg.eigvals(jac).real
        stability = classify_fixed_point(ev_re)
        fixed_points.append((ystar.copy(), stability, ev_re))

    fixed_points.sort(key=lambda item: np.linalg.norm(item[0]))
    return fixed_points


def print_jacobian_at_origin(h1_value=0.1):
    h_vec = np.array([h1_value, *h_rest])
    validate_h_vec(h_vec)
    rng_state = copy.deepcopy(rng.bit_generator.state)

    print(f"\n=== Jacobian at X=0 with h_1 = {h1_value} ===")
    print(f"h                     : {h_vec}")
    print(f"gamma                 : {gamma}")

    try:
        with np.printoptions(
            precision=10,
            suppress=False,
            linewidth=240,
            threshold=np.inf,
        ):
            for n_positive in (1, 2, 4):
                vt = make_vt(n_positive)
                jac = jacobian_at_origin(h_vec, vt)
                jac_eigs = np.linalg.eigvals(jac)
                jac_eigs = jac_eigs[np.lexsort((jac_eigs.imag, jac_eigs.real))]
                jac_stability = classify_fixed_point(jac_eigs.real)

                print("\n" + "=" * 88)
                print(f"Case n={n_positive}: {n_positive} positive eigenvalues of V^T")
                print(f"eig(V^T)              : {np.linalg.eigvalsh(vt)}")
                print(f"Jacobian shape        : {jac.shape}")
                print("J(0) =")
                print(jac)
                print("eig(J(0)) =")
                print(jac_eigs)
                print(f"origin stability      : {jac_stability}")
    finally:
        rng.bit_generator.state = rng_state


def summarize_case(case):
    eigvals = np.linalg.eigvalsh(case["vt"])
    symmetry_error = np.linalg.norm(case["vt"] - case["vt"].T)
    n_pos = int((eigvals > 1e-10).sum())
    n_neg = int((eigvals < -1e-10).sum())
    print(f"\n{case['name']}: n={case['n_positive']}")
    print(f"  V^T eigenvalues        : {np.array2string(eigvals, precision=4)}")
    for j, eigval in enumerate(eigvals, start=1):
        print(f"    lambda_{j}(V^T)       : {eigval:.8f}")
    print(f"  ||V^T - (V^T)^T||      : {symmetry_error:.3e}")
    print(f"  positive eigenvalues   : {n_pos}")
    print(f"  negative eigenvalues   : {n_neg}")
    print(f"  lambda_max             : {eigvals.max():.4f}")
    print(f"  alpha                  : {alpha}")
    print(f"  beta                   : {beta}")
    print(f"  gamma                  : {gamma}")
    for i, gamma_i in enumerate(gamma, start=1):
        print(f"    gamma_{i}             : {gamma_i:.8f}")
    print(f"  h at trajectory run    : {np.array2string(case['h_vec'], precision=4)}")
    for i, h_i in enumerate(case["h_vec"], start=1):
        print(f"    h_{i}                 : {h_i:.8f}")
    print(f"  h_1*                   : {case['h1_star']:.6f}")
    fps = case["fps"]
    print(f"  fixed points found     : {len(fps)}")
    by_stability = {}
    for _, stab, _ in fps:
        by_stability[stab] = by_stability.get(stab, 0) + 1
    print(f"  stability counts       : {by_stability}")
    for i, (ystar, stab, ev_re) in enumerate(fps[:12]):
        xstar = ystar.reshape(L, d)
        layer_norms = np.linalg.norm(xstar, axis=1)
        print(
            f"    FP{i}: ||X*||={np.linalg.norm(ystar):.5f} "
            f"stab={stab:8s} max_Re={ev_re.max(): .5f} "
            f"layer_norms={np.array2string(layer_norms, precision=3)}"
        )
    if len(fps) > 12:
        print(f"    ... {len(fps) - 12} additional numerical fixed points omitted")


def build_cases(h1_value=None, h1_delta=0.10, run_label=""):
    cases = []
    for n_positive in (1, 2, 4):
        vt = make_vt(n_positive)
        assert np.allclose(vt, vt.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(vt)
        assert int((eigvals > 1e-10).sum()) == n_positive
        assert int((eigvals < -1e-10).sum()) == d - n_positive
        h1_star = h1_star_for(vt)
        h1_run = h1_star + h1_delta if h1_value is None else h1_value
        h_vec = np.array([h1_run, *h_rest])
        validate_h_vec(h_vec)
        fps = find_fixed_points(vt, h_vec, n_random=45)
        case_name = f"Case n={n_positive}"
        if run_label:
            case_name = f"{case_name} ({run_label})"
        cases.append({
            "name": case_name,
            "n_positive": n_positive,
            "vt": vt,
            "h1_star": h1_star,
            "h_vec": h_vec,
            "fps": fps,
        })
    return cases


def plot_trajectories(cases, output_prefix="hc_d5", t_final=T, ic_scale=0.05):
    case_colors = plt.cm.Dark2(np.linspace(0, 0.8, len(cases)))
    layer_colors = plt.cm.Set2(np.linspace(0, 1.0, L))
    ic_list = [ic_scale * rng.standard_normal(L * d) for _ in range(N_IC)]
    ic_single = ic_scale * rng.standard_normal(L * d)

    fig, axes = plt.subplots(2, len(cases), figsize=(17, 7), constrained_layout=True)
    fig.suptitle(
        rf"HC Simulation with $L=5$, $d=5$, Matrix $V^\top$",
        fontweight="bold",
    )

    for col, (case, color) in enumerate(zip(cases, case_colors)):
        vt = case["vt"]
        h_vec = case["h_vec"]
        fps = case["fps"]

        ax = axes[0, col]
        ax.set_title(
            rf"{case['name']}: {case['n_positive']} positive eigs"
            "\n"
            rf"$h_1^*={case['h1_star']:.3f}$, $h_1={h_vec[0]:.3f}$",
            fontsize=9,
        )
        for ic_idx, ic in enumerate(ic_list):
            t, y = solve_ode(h_vec, vt, ic, t_final=t_final)
            norms = np.linalg.norm(y.reshape(len(t), L, d), axis=(1, 2))
            ax.plot(
                t,
                norms,
                color=color,
                lw=3.6 if ic_idx == 0 else 1.6,
                alpha=0.9 if ic_idx == 0 else 0.35,
            )
        plotted_fp_norms = set()
        for ystar, stab, _ in fps:
            fp_key = (stab, round(float(np.linalg.norm(ystar)), 2))
            if fp_key in plotted_fp_norms:
                continue
            plotted_fp_norms.add(fp_key)
            ax.axhline(
                np.linalg.norm(ystar),
                color=STAB_COLORS[stab],
                ls="--",
                lw=1.4,
                alpha=0.85,
            )
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"$\|X(t)\|$")
        ax.set_xlim(0.0, t_final)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.25)

        ax = axes[1, col]
        t, y = solve_ode(h_vec, vt, ic_single, t_final=t_final)
        xt = y.reshape(len(t), L, d)
        for k in range(L):
            ax.plot(
                t,
                np.linalg.norm(xt[:, k, :], axis=1),
                color=layer_colors[k],
                lw=3.0,
                label=f"$k={k + 1}$",
            )
        plotted_layer_norms = set()
        for ystar, stab, _ in fps:
            xstar = ystar.reshape(L, d)
            fp_key = (stab, tuple(np.round(np.linalg.norm(xstar, axis=1), 2)))
            if fp_key in plotted_layer_norms:
                continue
            plotted_layer_norms.add(fp_key)
            for k in range(L):
                ax.axhline(
                    np.linalg.norm(xstar[k]),
                    color=STAB_COLORS[stab],
                    ls="--",
                    lw=0.9,
                    alpha=0.7,
                )
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"$\|X_k(t)\|$")
        ax.set_xlim(0.0, t_final)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, ncol=2, loc="upper right")

    trajectory_path = f"{output_prefix}_trajectories.png"
    plt.savefig(trajectory_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {trajectory_path}")


def plot_branch_lines(ax, h1_scan, xs, ys, stab, label=None, h1_star=None):
    xs = np.array(xs)
    ys = np.array(ys)
    if len(xs) == 0:
        return False

    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    y_span = max(float(np.ptp(ys)), 1.0)
    branch_tol = 0.12 * y_span
    branches = []

    for x_val, y_val in zip(xs, ys):
        best_idx = None
        best_dist = np.inf
        for idx, branch in enumerate(branches):
            last_x, last_y = branch[-1]
            if abs(x_val - last_x) > 1.5 * np.max(np.diff(h1_scan)):
                continue
            dist = abs(y_val - last_y)
            if dist < best_dist:
                best_idx = idx
                best_dist = dist
        if best_idx is None or best_dist > branch_tol:
            branches.append([(x_val, y_val)])
        else:
            branches[best_idx].append((x_val, y_val))

    drew_line = False
    first_label = True
    for branch in branches:
        if len(branch) < 2:
            continue
        bx, by = np.array(branch).T
        if h1_star is not None:
            step = np.max(np.diff(h1_scan))
            left_gap = abs(bx[0] - h1_star)
            right_gap = abs(bx[-1] - h1_star)
            if left_gap < right_gap and left_gap < 4.0 * step:
                bx = np.concatenate([[h1_star], bx])
                by = np.concatenate([[0.0], by])
            elif right_gap < 4.0 * step:
                bx = np.concatenate([bx, [h1_star]])
                by = np.concatenate([by, [0.0]])
        ax.plot(
            bx,
            by,
            color=STAB_COLORS[stab],
            lw=3.6,
            alpha=0.95,
            label=label if first_label else "_nolegend_",
            zorder=3,
        )
        first_label = False
        drew_line = True
    return drew_line


def plot_zero_branch(ax, h1_scan, vt, label=None):
    """Draw the always-present X*=0 branch colored by local stability."""
    h1_star = h1_star_for(vt)
    left_xs = h1_scan[h1_scan <= h1_star]
    right_xs = h1_scan[h1_scan >= h1_star]
    if len(left_xs) > 0 and left_xs[-1] < h1_star:
        left_xs = np.concatenate([left_xs, [h1_star]])
    if len(right_xs) > 0 and right_xs[0] > h1_star:
        right_xs = np.concatenate([[h1_star], right_xs])

    segments = [("stable", left_xs)]
    if len(right_xs) > 1:
        h_vec = np.array([right_xs[-1], *h_rest])
        ev_re = np.linalg.eigvals(jacobian_at_origin(h_vec, vt)).real
        segments.append((classify_fixed_point(ev_re), right_xs))

    for idx, (stab, xs) in enumerate(segments):
        if len(xs) < 2:
            continue
        ax.plot(
            xs,
            np.zeros(len(xs)),
            color=STAB_COLORS[stab],
            lw=4.0,
            ls="-",
            alpha=1.0,
            label=label if idx == 0 else "_nolegend_",
            zorder=8,
        )


def plot_bifurcations(cases, output_prefix="hc_d5"):
    fig, axes = plt.subplots(L, len(cases), figsize=(17, 13), sharex="col",
                             constrained_layout=True)
    fig.suptitle(r"Per-token bifurcation diagrams: projection of $X_k^*$ vs $h_1$",
                 fontweight="bold")
    print("\nBuilding per-token bifurcation diagrams...")

    for col, case in enumerate(cases):
        vt = case["vt"]
        eigvals, eigvecs = np.linalg.eigh(vt)
        top_vec = eigvecs[:, np.argmax(eigvals)]
        h1_star = case["h1_star"]
        h1_scan = np.concatenate([
            np.linspace(h1_star - 0.70, h1_star - 0.05, 45),
            np.linspace(h1_star - 0.05, h1_star + 0.05, 41),
            np.linspace(h1_star + 0.05, h1_star + 0.95, 55),
        ])
        bif = {
            k: {key: ([], []) for key in STAB_COLORS}
            for k in range(L)
        }
        continuation_seeds = []

        for h1_val in h1_scan:
            h_vec = np.array([h1_val, *h_rest])
            validate_h_vec(h_vec)
            fps = find_fixed_points(
                vt,
                h_vec,
                n_random=4,
                extra_seeds=continuation_seeds,
                dedup_tol=3e-2,
            )
            continuation_seeds = [fp[0] for fp in fps]
            for ystar, stab, _ in fps:
                if np.linalg.norm(ystar) < 1e-7:
                    continue
                xstar = ystar.reshape(L, d)
                token_values = xstar @ top_vec
                for k in range(L):
                    bif[k][stab][0].append(h1_val)
                    bif[k][stab][1].append(token_values[k])

        for k in range(L):
            ax = axes[k, col]
            if k == 0:
                ax.set_title(rf"{case['name']}: {case['n_positive']} positive eigs")
            plot_zero_branch(
                ax,
                h1_scan,
                vt,
                label="zero FP" if (k == 0 and col == 0) else None,
            )
            for stab in ("stable", "saddle", "unstable", "center"):
                xs, ys = bif[k][stab]
                plot_branch_lines(
                    ax,
                    h1_scan,
                    xs,
                    ys,
                    stab,
                    label=stab if (k == 0 and col == 0) else None,
                    h1_star=h1_star,
                )

            ax.axvline(
                h1_star,
                color="0.35",
                ls=":",
                lw=1.6,
                label=rf"$h_1^*={h1_star:.3f}$" if (k == 0 and col == 0) else None,
            )
            ax.axvline(
                1.0,
                color="0.05",
                ls="-.",
                lw=1.4,
                alpha=0.85,
                label=r"$h_1=1$" if (k == 0 and col == 0) else None,
            )
            ax.axhline(0.0, color="0.2", lw=0.6, alpha=0.35)
            ax.set_ylabel(rf"$\langle X_{{{k + 1}}}^*, u_{{max}}\rangle$")
            ax.grid(True, alpha=0.25)
            if k == L - 1:
                ax.set_xlabel(r"$h_1$")

    axes[0, 0].legend(fontsize=8, loc="upper left")

    bifurcation_path = f"{output_prefix}_bifurcation.png"
    plt.savefig(bifurcation_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {bifurcation_path}")


def plot_projected_vector_bifurcations(cases, output_prefix="hc_d5"):
    fig, axes = plt.subplots(1, len(cases), figsize=(19, 5.8), sharex=False,
                             constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.30, top=0.72, wspace=0.22)
    print("\nBuilding whole-vector projected bifurcation diagrams...")

    for col, case in enumerate(cases):
        ax = axes[col]
        vt = case["vt"]
        eigvals, eigvecs = np.linalg.eigh(vt)
        top_vec = eigvecs[:, np.argmax(eigvals)]
        whole_projection_dir = np.tile(top_vec, L) / np.sqrt(L)
        h1_star = case["h1_star"]
        h1_scan = np.concatenate([
            np.linspace(h1_star - 0.70, h1_star - 0.05, 45),
            np.linspace(h1_star - 0.05, h1_star + 0.05, 41),
            np.linspace(h1_star + 0.05, h1_star + 0.95, 55),
        ])

        bif = {key: ([], []) for key in STAB_COLORS}
        continuation_seeds = []

        for h1_val in h1_scan:
            h_vec = np.array([h1_val, *h_rest])
            validate_h_vec(h_vec)
            fps = find_fixed_points(
                vt,
                h_vec,
                n_random=4,
                extra_seeds=continuation_seeds,
                dedup_tol=3e-2,
            )
            continuation_seeds = [fp[0] for fp in fps]
            for ystar, stab, _ in fps:
                if np.linalg.norm(ystar) < 1e-7:
                    continue
                projected = float(np.dot(ystar, whole_projection_dir))
                bif[stab][0].append(h1_val)
                bif[stab][1].append(projected)

        ax.set_title(rf"{case['name']}: {case['n_positive']} positive eigs", fontsize=26, pad=14)
        plot_zero_branch(
            ax,
            h1_scan,
            vt,
            label="zero FP" if col == 0 else None,
        )
        for stab in ("stable", "saddle", "unstable", "center"):
            xs, ys = bif[stab]
            plot_branch_lines(
                ax,
                h1_scan,
                xs,
                ys,
                stab,
                label=stab if col == 0 else None,
                h1_star=h1_star,
            )

        ax.axvline(
            h1_star,
            color="0.35",
            ls=":",
            lw=2.6,
            label=rf"$h_1^*={h1_star:.3f}$" if col == 0 else None,
        )
        ax.axvline(
            1.0,
            color="0.05",
            ls="-.",
            lw=2.4,
            alpha=0.85,
            label=r"$h_1=1$" if col == 0 else None,
        )
        ax.axhline(0.0, color="0.2", lw=0.6, alpha=0.35)
        ax.set_xlabel(r"$h_1$", fontsize=25, labelpad=16)
        if col == 0:
            ax.set_ylabel(r"$\langle \mathrm{vec}(X^*), \mathbf{1}_L \otimes u_{\max} / \sqrt{L}\rangle$",
                          fontsize=25, labelpad=16)
        ax.tick_params(axis="both", labelsize=22, pad=9)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=18,
        loc="upper center",
        ncol=len(labels),
        framealpha=0.9,
        bbox_to_anchor=(0.5, 0.98),
    )

    projected_path = f"{output_prefix}_projected_vector_bifurcation.png"
    plt.savefig(projected_path, dpi=150, bbox_inches="tight")
    plt.savefig(f"{output_prefix}_projected_vector_bifurcation.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {projected_path}")


def plot_full_vector_bifurcations(cases, output_prefix="hc_d5"):
    fig, axes = plt.subplots(L * d, len(cases), figsize=(17, 2.1 * L * d),
                             sharex="col", constrained_layout=True)
    fig.suptitle(r"Full equilibrium vector components $X_{k,j}^*$ vs $h_1$",
                 fontweight="bold")
    print("\nBuilding full-vector bifurcation diagrams...")

    for col, case in enumerate(cases):
        vt = case["vt"]
        h1_star = case["h1_star"]
        h1_scan = np.concatenate([
            np.linspace(h1_star - 0.70, h1_star - 0.05, 45),
            np.linspace(h1_star - 0.05, h1_star + 0.05, 41),
            np.linspace(h1_star + 0.05, h1_star + 0.95, 55),
        ])
        bif = {
            (k, j): {key: ([], []) for key in STAB_COLORS}
            for k in range(L) for j in range(d)
        }
        continuation_seeds = []

        for h1_val in h1_scan:
            h_vec = np.array([h1_val, *h_rest])
            validate_h_vec(h_vec)
            fps = find_fixed_points(
                vt,
                h_vec,
                n_random=4,
                extra_seeds=continuation_seeds,
                dedup_tol=3e-2,
            )
            continuation_seeds = [fp[0] for fp in fps]
            for ystar, stab, _ in fps:
                xstar = ystar.reshape(L, d)
                for k in range(L):
                    for j in range(d):
                        bif[(k, j)][stab][0].append(h1_val)
                        bif[(k, j)][stab][1].append(xstar[k, j])

        for k in range(L):
            for j in range(d):
                row = k * d + j
                ax = axes[row, col]
                if row == 0:
                    ax.set_title(rf"{case['name']}: {case['n_positive']} positive eigs")
                plot_zero_branch(
                    ax,
                    h1_scan,
                    vt,
                    label="zero FP" if (row == 0 and col == 0) else None,
                )
                for stab in ("stable", "saddle", "unstable", "center"):
                    xs, ys = bif[(k, j)][stab]
                    plot_branch_lines(
                        ax,
                        h1_scan,
                        xs,
                        ys,
                        stab,
                        label=stab if (row == 0 and col == 0) else None,
                        h1_star=h1_star,
                    )

                ax.axvline(
                    h1_star,
                    color="0.35",
                    ls=":",
                    lw=1.4,
                    label=rf"$h_1^*={h1_star:.3f}$" if (row == 0 and col == 0) else None,
                )
                ax.axvline(
                    1.0,
                    color="0.05",
                    ls="-.",
                    lw=1.2,
                    alpha=0.85,
                    label=r"$h_1=1$" if (row == 0 and col == 0) else None,
                )
                ax.axhline(0.0, color="0.2", lw=0.5, alpha=0.35)
                ax.set_ylabel(rf"$X^*_{{{k + 1},{j + 1}}}$")
                ax.grid(True, alpha=0.25)
                if row == L * d - 1:
                    ax.set_xlabel(r"$h_1$")

    axes[0, 0].legend(fontsize=8, loc="upper left")

    vector_path = f"{output_prefix}_full_vector_bifurcation.png"
    plt.savefig(vector_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {vector_path}")


def main():
    print("HC d=5 matrix simulation")
    print(f"L={L}, d={d}")
    print(f"W eigenvalues: {np.linalg.eigvalsh(W)}")
    print_jacobian_at_origin(h1_value=0.1)

    print("\n=== Near-critical run ===")
    cases = build_cases()
    for case in cases:
        summarize_case(case)

    plot_trajectories(cases, output_prefix="hc_d5")
    plot_bifurcations(cases, output_prefix="hc_d5")
    plot_projected_vector_bifurcations(cases, output_prefix="hc_d5")
    plot_full_vector_bifurcations(cases, output_prefix="hc_d5")

    print("\nDone.")


if __name__ == "__main__":
    main()
