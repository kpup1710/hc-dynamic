"""Investigate the five HC dynamical-system cases from hc-simulation.md.

The model is the d=1, L=5 specialization:

    dX_k/dt = (h_k - 1) X_k + beta_k * v * sum_i softmax_k(i) * alpha_i X_i

where v is the scalar V^T eigenvalue and w is the scalar W. The script writes:

  - case_summary.json / case_summary.csv
  - trajectories.png: ||X(t)|| and per-token |X_k(t)| for all five cases
  - cauchy_tail.png: tail-diameter convergence diagnostics for all five cases
  - bifurcation.png: fixed-point branches while varying h_1
  - cases/case_*/ per-case trajectory and Cauchy plots
"""

import argparse
import csv
import json
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

warnings.filterwarnings("ignore")


L = 5
D = 1
V = -1.0
W = 1.0
ALPHA = np.ones(L)
BETA = np.ones(L)
LAM_MAX = V
THRESHOLD = L / LAM_MAX
STAB_COLORS = {"stable": "#1f77b4", "unstable": "#d62728"}


def cases():
    return [
        ("case_1", "Case 1: all h_i < 0", np.array([-0.5, -0.5, -0.5, -0.5, -0.5])),
        ("case_2", "Case 2: h_1 > 1, inequality below threshold", np.array([1.05, 0.0, 0.0, 0.0, 0.0])),
        ("case_3", "Case 3: equality boundary", np.array([1.0 + 1.0 / 9.0, 0.0, 0.0, 0.0, 0.0])),
        ("case_4", "Case 4: inequality above threshold", np.array([1.5, 0.0, 0.0, 0.0, 0.0])),
        ("case_5", "Case 5: two h_i > 1", np.array([1.5, 1.2, 0.0, 0.0, 0.0])),
    ]


def condition_sum(h_vec):
    total = 0.0
    for i, h in enumerate(h_vec):
        if abs(1.0 - h) > 1e-12:
            total += ALPHA[i] * BETA[i] / (1.0 - h)
    return float(total)


def ode_rhs(_t, y, h_vec):
    ay = ALPHA * y
    logits = np.outer(ay, ay) * W
    logits -= logits.max(axis=1, keepdims=True)
    sm = np.exp(logits)
    sm /= sm.sum(axis=1, keepdims=True)
    attn = sm @ ay
    return (h_vec - 1.0) * y + BETA * V * attn


def solve_ode(h_vec, y0, horizon, n_eval):
    t_eval = np.linspace(0.0, horizon, n_eval)
    sol = solve_ivp(
        ode_rhs,
        (0.0, horizon),
        y0,
        args=(h_vec,),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        max_step=horizon / max(100, n_eval // 2),
    )
    return sol.t, sol.y.T


def jac_num(h_vec, y, eps=1e-5):
    n = len(y)
    jac = np.zeros((n, n))
    f0 = ode_rhs(0.0, y, h_vec)
    for j in range(n):
        yp = y.copy()
        yp[j] += eps
        jac[:, j] = (ode_rhs(0.0, yp, h_vec) - f0) / eps
    return jac


def find_fixed_points(h_vec, rng, n_random=1200, radius=6.0, res_tol=1e-7, dedup_rtol=0.01):
    seeds = [np.zeros(L)]
    for _ in range(n_random):
        seeds.append(rng.standard_normal(L) * rng.uniform(0.02, radius))

    seen = []
    fixed_points = []
    for seed in seeds:
        try:
            ystar, _, ier, _ = fsolve(lambda y: ode_rhs(0.0, y, h_vec), seed, full_output=True)
        except Exception:
            continue
        residual = np.linalg.norm(ode_rhs(0.0, ystar, h_vec))
        if ier != 1 or residual > res_tol:
            continue
        if any(np.linalg.norm(ystar - prev) / max(1.0, np.linalg.norm(ystar)) < dedup_rtol for prev in seen):
            continue
        seen.append(ystar.copy())
        eig = np.linalg.eigvals(jac_num(h_vec, ystar)).real
        fixed_points.append(
            {
                "x": ystar.copy(),
                "norm": float(np.linalg.norm(ystar)),
                "stability": "stable" if np.all(eig < 1e-4) else "unstable",
                "max_real_jacobian_eig": float(eig.max()),
                "residual_norm": float(residual),
            }
        )
    fixed_points.sort(key=lambda item: (item["norm"], item["x"][0]))
    return fixed_points


def cauchy_tail_diameter(y):
    rows = []
    for start in range(len(y)):
        tail = y[start:]
        if len(tail) == 1:
            rows.append(0.0)
            continue
        diff = tail[:, None, :] - tail[None, :, :]
        rows.append(float(np.linalg.norm(diff, axis=-1).max()))
    return np.array(rows)


def consecutive_step_norm(y):
    step = np.zeros(len(y))
    if len(y) > 1:
        step[1:] = np.linalg.norm(y[1:] - y[:-1], axis=1)
    return step


def first_tail_below(t, diameter, eps):
    idx = np.flatnonzero(diameter <= eps)
    if len(idx) == 0:
        return None
    return float(t[int(idx[0])])


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_case(case_dir, case_id, title, h_vec, t, y, fixed_points, cauchy, step_norm, eps_values):
    token_colors = plt.cm.Set2(np.linspace(0, 1.0, L))

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), constrained_layout=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")

    axes[0].plot(t, np.linalg.norm(y, axis=1), color="#4c78a8", lw=4)
    for fp in fixed_points:
        axes[0].axhline(fp["norm"], color=STAB_COLORS[fp["stability"]], ls="--", lw=1.4)
    axes[0].set_ylabel("||X(t)||")
    axes[0].grid(alpha=0.25)

    for k in range(L):
        axes[1].plot(t, np.abs(y[:, k]), color=token_colors[k], lw=3.2, label=f"k={k + 1}")
    for fp in fixed_points:
        for k in range(L):
            axes[1].axhline(abs(fp["x"][k]), color=STAB_COLORS[fp["stability"]], ls="--", lw=0.8, alpha=0.7)
    axes[1].set_ylabel("|X_k(t)|")
    axes[1].grid(alpha=0.25)
    axes[1].legend(ncol=L, fontsize=8)

    axes[2].plot(t, step_norm, color="#54a24b", lw=2, label="consecutive step")
    axes[2].set_ylabel("||X(t_j)-X(t_{j-1})||")
    axes[2].set_yscale("symlog", linthresh=1e-8)
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    axes[3].plot(t, cauchy, color="#f58518", lw=2, label="tail diameter")
    for eps in eps_values:
        axes[3].axhline(eps, color="gray", ls=":", lw=0.9)
    axes[3].set_xlabel("t")
    axes[3].set_ylabel("max_{s,u >= t} ||X(s)-X(u)||")
    axes[3].set_yscale("symlog", linthresh=1e-6)
    axes[3].grid(alpha=0.25)
    axes[3].legend(fontsize=8)

    fig.savefig(case_dir / f"{case_id}_trajectories_cauchy.png", dpi=150)
    plt.close(fig)


def plot_all_cases(out_dir, case_outputs, eps_values):
    token_colors = plt.cm.Set2(np.linspace(0, 1.0, L))
    case_colors = plt.cm.tab10(np.linspace(0, 0.45, len(case_outputs)))

    fig, axes = plt.subplots(2, len(case_outputs), figsize=(18, 7), constrained_layout=True)
    fig.suptitle("HC Simulation Cases", fontsize=13, fontweight="bold")
    for col, (item, color) in enumerate(zip(case_outputs, case_colors)):
        t, y = item["t"], item["y"]
        fps = item["fixed_points"]
        axes[0, col].plot(t, np.linalg.norm(y, axis=1), color=color, lw=4)
        axes[0, col].set_title(item["title"], fontsize=8)
        for fp in fps:
            axes[0, col].axhline(fp["norm"], color=STAB_COLORS[fp["stability"]], ls="--", lw=1.1)
        axes[0, col].set_ylabel("||X(t)||")
        axes[0, col].grid(alpha=0.22)

        for k in range(L):
            axes[1, col].plot(t, np.abs(y[:, k]), color=token_colors[k], lw=2.4, label=f"k={k + 1}")
        axes[1, col].set_ylabel("|X_k(t)|")
        axes[1, col].set_xlabel("t")
        axes[1, col].grid(alpha=0.22)
        if col == len(case_outputs) - 1:
            axes[1, col].legend(fontsize=7, ncol=2)
    fig.savefig(out_dir / "trajectories.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for item, color in zip(case_outputs, case_colors):
        ax.plot(item["t"], item["step_norm"], lw=1.8, color=color, label=item["case_id"])
    ax.set_xlabel("t")
    ax.set_ylabel("||X(t_j)-X(t_{j-1})||")
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "consecutive_step_norm.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for item, color in zip(case_outputs, case_colors):
        ax.plot(item["t"], item["cauchy"], lw=1.8, color=color, label=item["case_id"])
    for eps in eps_values:
        ax.axhline(eps, color="gray", ls=":", lw=0.9)
    ax.set_xlabel("t")
    ax.set_ylabel("Cauchy tail diameter")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cauchy_tail.png", dpi=150)
    plt.close(fig)


def plot_bifurcation(out_dir, rng):
    h1_star = 1.0 + 1.0 / 9.0
    h1_scan = np.concatenate(
        [
            np.linspace(0.5, h1_star - 0.05, 45),
            np.linspace(h1_star - 0.05, h1_star + 0.05, 55),
            np.linspace(h1_star + 0.05, h1_star + 1.0, 45),
        ]
    )
    branches = {"stable": ([], []), "unstable": ([], [])}
    for h1 in h1_scan:
        fps = find_fixed_points(np.array([h1, 0.0, 0.0, 0.0, 0.0]), rng, n_random=350)
        for fp in fps:
            branches[fp["stability"]][0].append(float(h1))
            branches[fp["stability"]][1].append(float(fp["x"][0]))

    fig, ax = plt.subplots(figsize=(9, 5))
    for stability, color in STAB_COLORS.items():
        xs = np.array(branches[stability][0])
        ys = np.array(branches[stability][1])
        if len(xs) == 0:
            continue
        for mask, label in [
            (np.abs(ys) < 0.05, stability),
            (ys > 0.05, "_nolegend_"),
            (ys < -0.05, "_nolegend_"),
        ]:
            bx, by = xs[mask], ys[mask]
            if len(bx) < 2:
                continue
            order = np.argsort(bx)
            ax.plot(bx[order], by[order], color=color, lw=2.2, label=label)
    ax.axvline(h1_star, color="gray", ls=":", lw=2, label=f"h1*={h1_star:.3f}")
    ax.axhline(0.0, color="black", lw=0.6, alpha=0.35)
    ax.set_xlabel("h_1")
    ax.set_ylabel("X_1*")
    ax.set_title("Bifurcation Diagram")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "bifurcation.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/hc_cases"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=float, default=20.0)
    parser.add_argument("--boundary-horizon", type=float, default=300.0)
    parser.add_argument("--n-eval", type=int, default=800)
    parser.add_argument("--cauchy-eps", default="1e-3,1e-2,1e-1")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cases").mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    eps_values = [float(item.strip()) for item in args.cauchy_eps.split(",") if item.strip()]

    y0 = rng.standard_normal(L) * 0.3
    fixed_point_rows = []
    summary_rows = []
    case_outputs = []

    for case_id, title, h_vec in cases():
        case_dir = out_dir / "cases" / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        horizon = args.boundary_horizon if case_id == "case_3" else args.horizon
        fixed_points = find_fixed_points(h_vec, rng)
        t, y = solve_ode(h_vec, y0, horizon, args.n_eval)
        cauchy = cauchy_tail_diameter(y)
        step_norm = consecutive_step_norm(y)
        final_norm = float(np.linalg.norm(y[-1]))
        final_rhs_norm = float(np.linalg.norm(ode_rhs(0.0, y[-1], h_vec)))

        for idx, fp in enumerate(fixed_points):
            fixed_point_rows.append(
                {
                    "case": case_id,
                    "fp_index": idx,
                    "stability": fp["stability"],
                    "norm": fp["norm"],
                    "max_real_jacobian_eig": fp["max_real_jacobian_eig"],
                    "residual_norm": fp["residual_norm"],
                    "x": json.dumps(fp["x"].tolist()),
                }
            )

        row = {
            "case": case_id,
            "title": title,
            "h": json.dumps(h_vec.tolist()),
            "condition_sum": condition_sum(h_vec),
            "threshold": THRESHOLD,
            "num_fixed_points": len(fixed_points),
            "num_stable_fixed_points": sum(fp["stability"] == "stable" for fp in fixed_points),
            "num_unstable_fixed_points": sum(fp["stability"] == "unstable" for fp in fixed_points),
            "final_norm": final_norm,
            "final_rhs_norm": final_rhs_norm,
            "max_step_norm": float(step_norm.max()),
            "final_step_norm": float(step_norm[-1]),
            "mean_last_10pct_step_norm": float(step_norm[int(0.9 * len(step_norm)) :].mean()),
            "initial_tail_diameter": float(cauchy[0]),
            "last_nontrivial_tail_diameter": float(cauchy[-2]),
        }
        for eps in eps_values:
            row[f"first_t_tail_below_{eps:g}"] = first_tail_below(t, cauchy, eps)
        summary_rows.append(row)

        np.savez(
            case_dir / "trajectory.npz",
            t=t,
            y=y,
            cauchy_tail_diameter=cauchy,
            consecutive_step_norm=step_norm,
            h=h_vec,
        )
        plot_case(case_dir, case_id, title, h_vec, t, y, fixed_points, cauchy, step_norm, eps_values)
        case_outputs.append(
            {
                "case_id": case_id,
                "title": title,
                "h": h_vec,
                "t": t,
                "y": y,
                "cauchy": cauchy,
                "step_norm": step_norm,
                "fixed_points": fixed_points,
            }
        )

        print(
            f"{case_id}: fixed_points={len(fixed_points)} stable="
            f"{sum(fp['stability'] == 'stable' for fp in fixed_points)} "
            f"final_norm={final_norm:.4g} final_rhs={final_rhs_norm:.2e}"
        )

    write_csv(out_dir / "case_summary.csv", summary_rows)
    write_csv(out_dir / "fixed_points.csv", fixed_point_rows)
    (out_dir / "case_summary.json").write_text(
        json.dumps(
            {
                "L": L,
                "d": D,
                "V": V,
                "W": W,
                "lambda_max": LAM_MAX,
                "threshold": THRESHOLD,
                "initial_condition": y0.tolist(),
                "cases": summary_rows,
                "fixed_points": fixed_point_rows,
            },
            indent=2,
        )
    )
    plot_all_cases(out_dir, case_outputs, eps_values)
    plot_bifurcation(out_dir, rng)
    print(f"wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
