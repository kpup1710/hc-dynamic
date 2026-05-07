"""SHC-2 ODE simulations for the six requested figures.

The script follows the latest prompt:

* d=1, L=5
* beta=(1.0, 0.8), alpha=(0.9, 1.1), W=-1
* fixed off-diagonal entries h12=1, h21=-1
* H is parameterized by h and delta
* static plots use random initial conditions
* Hopf plots use structured phase initial conditions from A*=H+lambda*b*alpha^T

Outputs are written to ``analysis/shc2_ode_simulation``.

Note on conventions: the prompt writes the ODE with ``(h11 - 1)`` terms, then
defines the parameterized H as having trace ``2h``. To make the later figure
instructions and thresholds operational, this script treats the parameterized
H as the effective residual stream block in the ODE:

    [[h + delta, h12],
     [h21,      h - delta]]

The prompt's C0 and D(delta) formulas are evaluated with this same effective
block, i.e. with ``h11 - 1 = h + delta`` and ``h22 - 1 = h - delta``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root
from scipy.special import softmax

warnings.filterwarnings("ignore", category=RuntimeWarning)


D = 1
L = 5
N = 2 * D * L
BETA = np.array([1.0, 0.8])
ALPHA = np.array([0.9, 1.1])
BETA1, BETA2 = BETA
ALPHA1, ALPHA2 = ALPHA
ATTN_TRACE_GAIN = float(BETA @ ALPHA)
W = -1.0
H12 = 1.0
H21 = -1.0
N_IC = 8
R0 = 0.2
OUT_DIR = Path("analysis/shc2_ode_simulation")


@dataclass(frozen=True)
class Params:
    lam: float
    h: float
    delta: float


@dataclass(frozen=True)
class StaticCase:
    title: str
    params: Params
    condition: str


@dataclass(frozen=True)
class HopfCase:
    title: str
    params: Params
    t_final: float
    condition: str


def stream_matrix(h: float, delta: float) -> np.ndarray:
    return np.array([[h + delta, H12], [H21, h - delta]], dtype=float)


def astar(params: Params) -> np.ndarray:
    return stream_matrix(params.h, params.delta) + params.lam * np.outer(BETA, ALPHA)


def c0(h: float, delta: float) -> float:
    return float(
        BETA1 * ALPHA1 * (h - delta)
        + BETA2 * ALPHA1 * H12
        + BETA1 * ALPHA2 * H21
        + BETA2 * ALPHA2 * (h + delta)
    )


def det_h(h: float, delta: float) -> float:
    return float(h * h - delta * delta - H12 * H21)


def static_threshold(params: Params) -> float:
    return max(0.0, -params.lam * c0(params.h, params.delta))


def static_mu(params: Params) -> float:
    return det_h(params.h, params.delta) - static_threshold(params)


def hopf_threshold_h(lam: float) -> float:
    return -lam * ATTN_TRACE_GAIN / 2.0


def rhs(_: float, y: np.ndarray, params: Params) -> np.ndarray:
    x = y.reshape(L, 2)
    xtilde = ALPHA1 * x[:, 0] + ALPHA2 * x[:, 1]
    logits = W * np.outer(xtilde, xtilde)
    weights = softmax(logits, axis=1)
    layer_out = params.lam * (weights @ xtilde)

    a = stream_matrix(params.h, params.delta)
    dx = np.empty_like(x)
    dx[:, 0] = a[0, 0] * x[:, 0] + a[0, 1] * x[:, 1] + BETA1 * layer_out
    dx[:, 1] = a[1, 0] * x[:, 0] + a[1, 1] * x[:, 1] + BETA2 * layer_out
    return dx.ravel()


def amplitude(y: np.ndarray) -> np.ndarray:
    return y.reshape(len(y), L, 2)[:, :, 0].mean(axis=1)


def random_initial_conditions(rng: np.random.Generator) -> list[np.ndarray]:
    return [rng.uniform(-0.3, 0.3, size=N) for _ in range(N_IC)]


def center_eigen_ic(params_at_hopf: Params) -> tuple[list[np.ndarray], dict]:
    mat = astar(params_at_hopf)
    evals, evecs = np.linalg.eig(mat)
    imag_pos = np.where(evals.imag > 0.0)[0]
    if len(imag_pos):
        idx = int(imag_pos[np.argmax(evals[imag_pos].imag)])
    else:
        idx = int(np.argmin(np.abs(evals.real)))

    eig = evals[idx]
    vec = evecs[:, idx]
    s = vec.real
    sperp = vec.imag
    notes: list[str] = []
    if np.linalg.norm(sperp) < 1e-10:
        notes.append("A* has no positive-imaginary eigenvector at the requested point; used an orthogonal fallback plane.")
        sperp = np.array([-s[1], s[0]], dtype=float)
    if np.linalg.norm(s) < 1e-10:
        s = np.array([1.0, 0.0])
    s = s / np.linalg.norm(s)
    sperp = sperp / np.linalg.norm(sperp)

    ics = []
    for j in range(N_IC):
        phi = 2.0 * np.pi * j / N_IC
        stream = R0 * (np.cos(phi) * s + np.sin(phi) * sperp) / np.sqrt(L)
        state = np.zeros((L, 2))
        state[:, 0] = stream[0]
        state[:, 1] = stream[1]
        ics.append(state.ravel())

    return ics, {
        "A_star": mat.tolist(),
        "eigenvalues": [{"real": float(v.real), "imag": float(v.imag)} for v in evals],
        "selected_eigenvalue": {"real": float(eig.real), "imag": float(eig.imag)},
        "notes": notes,
    }


def integrate(params: Params, y0: np.ndarray, t_final: float) -> tuple[np.ndarray, np.ndarray]:
    t_eval = np.linspace(0.0, t_final, 1000)
    sol = solve_ivp(
        rhs,
        (0.0, t_final),
        y0,
        args=(params,),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        max_step=t_final / 900.0,
    )
    return sol.t, sol.y.T


def plot_static_trajectories(name: str, cases: list[StaticCase], rng: np.random.Generator, out_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    rows = []

    for ax, case in zip(axes, cases):
        finals = []
        for y0 in random_initial_conditions(rng):
            t, y = integrate(case.params, y0, 30.0)
            amp = amplitude(y)
            finals.append(float(amp[-1]))
            ax.plot(t, amp, lw=2.3, alpha=0.85)
        mu = static_mu(case.params)
        ax.axhline(0.0, color="0.35", lw=0.8)
        ax.set_title(f"{case.title}\n$\\delta$={case.params.delta:.4g}, $\\mu$={mu:+.3g}", fontsize=10)
        ax.set_xlabel("time")
        ax.grid(True, alpha=0.25)
        rows.append({
            "title": case.title,
            "condition": case.condition,
            "lambda": case.params.lam,
            "h": case.params.h,
            "delta": case.params.delta,
            "det": det_h(case.params.h, case.params.delta),
            "C0": c0(case.params.h, case.params.delta),
            "D": static_threshold(case.params),
            "mu": mu,
            "final_amplitudes": finals,
        })
    axes[0].set_ylabel(r"amplitude $(1/L)\sum_\ell X_1^{(\ell)}$")
    fig.suptitle(name)
    fig.tight_layout()
    path = out_dir / f"{name.lower().replace(' ', '_')}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return {"path": str(path), "cases": rows}


def numerical_jacobian(fun, y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    jac = np.zeros((len(y), len(y)))
    for i in range(len(y)):
        yp = y.copy()
        ym = y.copy()
        yp[i] += eps
        ym[i] -= eps
        jac[:, i] = (fun(yp) - fun(ym)) / (2.0 * eps)
    return jac


def classify_fixed_point(params: Params, point: np.ndarray) -> str:
    jac = numerical_jacobian(lambda z: rhs(0.0, z, params), point)
    real = np.linalg.eigvals(jac).real
    n_pos = int((real > 1e-5).sum())
    n_neg = int((real < -1e-5).sum())
    if n_pos == 0 and n_neg > 0:
        return "stable"
    if n_pos > 0 and n_neg > 0:
        return "saddle"
    if n_pos > 0:
        return "unstable"
    return "center"


def fixed_point_seeds(rng: np.random.Generator) -> list[np.ndarray]:
    seeds = [np.zeros(N)]
    for scale in (0.2, 1.0, 3.0):
        for _ in range(12):
            seeds.append(rng.uniform(-scale, scale, size=N))
    for amp in (-4.0, -1.5, -0.4, 0.4, 1.5, 4.0):
        state = np.zeros((L, 2))
        state[:, 0] = amp
        state[:, 1] = -0.5 * amp
        seeds.append(state.ravel())
    return seeds


def find_fixed_points(params: Params, rng: np.random.Generator) -> list[np.ndarray]:
    points: list[np.ndarray] = []
    fun = lambda z: rhs(0.0, z, params)
    for seed in fixed_point_seeds(rng):
        sol = root(fun, seed, method="hybr", options={"xtol": 1e-10, "maxfev": 5000})
        if not sol.success or np.linalg.norm(fun(sol.x)) > 1e-8:
            continue
        if np.linalg.norm(sol.x) > 50.0:
            continue
        if not any(np.linalg.norm(sol.x - prev) < 1e-4 for prev in points):
            points.append(sol.x.copy())
    if not any(np.linalg.norm(point) < 1e-8 for point in points):
        points.append(np.zeros(N))
    points.sort(key=np.linalg.norm)
    return points


def plot_bifurcation(name: str, lam: float, h: float, delta_values: np.ndarray, rng: np.random.Generator, out_dir: Path) -> dict:
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    colors = {"stable": "#1f77b4", "unstable": "#d62728", "saddle": "#f2c94c", "center": "#7f7f7f"}
    rows = []
    for delta in delta_values:
        params = Params(lam=lam, h=h, delta=float(delta))
        mu = static_mu(params)
        points = find_fixed_points(params, rng)
        for point in points:
            stability = classify_fixed_point(params, point)
            fp_amp = float(point.reshape(L, 2)[:, 0].mean())
            ax.scatter(mu, fp_amp, s=15, color=colors[stability], edgecolors="black", linewidths=0.2)
            rows.append({
                "delta": float(delta),
                "mu": mu,
                "amplitude": fp_amp,
                "norm": float(np.linalg.norm(point)),
                "stability": stability,
            })

    ax.axvline(0.0, color="black", lw=1.2, ls=":")
    ax.axhline(0.0, color="0.55", lw=0.8)
    ax.set_xlabel(r"$\det(H) - \mathcal{D}(\delta)$")
    ax.set_ylabel(r"fixed point amplitude $(1/L)\sum_\ell X_1^{(\ell)}$")
    ax.set_title(name)
    ax.grid(True, alpha=0.25)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=color, markeredgecolor="black", markersize=7)
        for label, color in colors.items()
    ]
    ax.legend(handles=handles, loc="best", fontsize=8)
    fig.tight_layout()
    path = out_dir / f"{name.lower().replace(' ', '_')}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return {"path": str(path), "n_points": len(rows), "rows": rows}


def estimate_frequency(t: np.ndarray, amp: np.ndarray) -> float | None:
    centered = amp - amp.mean()
    signs = np.where(centered >= 0.0, 1.0, -1.0)
    crossings = np.where(np.diff(signs) > 0)[0]
    if len(crossings) < 2:
        return None
    crossing_times = []
    for idx in crossings:
        t0, t1 = t[idx], t[idx + 1]
        y0, y1 = centered[idx], centered[idx + 1]
        crossing_times.append(float(t0 - y0 * (t1 - t0) / (y1 - y0)))
    periods = np.diff(crossing_times)
    if len(periods) == 0:
        return None
    return float(2.0 * np.pi / np.mean(periods))


def plot_hopf(name: str, cases: list[HopfCase], params_at_hopf: Params, out_dir: Path) -> dict:
    ics, center_info = center_eigen_ic(params_at_hopf)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), sharey=True)
    rows = []

    for ax, case in zip(axes, cases):
        inset = inset_axes(ax, width="34%", height="34%", loc="upper right", borderpad=0.9)
        centre_frequency = None
        for idx, y0 in enumerate(ics):
            t, y = integrate(case.params, y0, case.t_final)
            amp = amplitude(y)
            ax.plot(t, amp, lw=2.1, alpha=0.85)
            token1 = y.reshape(len(t), L, 2)[:, 0, :]
            inset.plot(token1[:, 0], token1[:, 1], lw=1.6, alpha=0.8)
            if idx == 0 and "Hopf" in case.title:
                centre_frequency = estimate_frequency(t, amp)
        ax.axhline(0.0, color="0.35", lw=0.8)
        ax.set_title(f"{case.title}\nh={case.params.h:.4g}, T={case.t_final:g}", fontsize=10)
        ax.set_xlabel("time")
        ax.grid(True, alpha=0.25)
        inset.axhline(0.0, color="0.6", lw=0.5)
        inset.axvline(0.0, color="0.6", lw=0.5)
        inset.set_xticks([])
        inset.set_yticks([])
        det_plus = det_h(case.params.h, case.params.delta) + case.params.lam * c0(case.params.h, case.params.delta)
        rows.append({
            "title": case.title,
            "condition": case.condition,
            "lambda": case.params.lam,
            "h": case.params.h,
            "delta": case.params.delta,
            "det": det_h(case.params.h, case.params.delta),
            "C0": c0(case.params.h, case.params.delta),
            "det_plus_lambda_C0": det_plus,
            "theory_omega": float(np.sqrt(det_plus)) if det_plus > 0.0 else None,
            "estimated_omega_first_ic": centre_frequency,
        })

    axes[0].set_ylabel(r"amplitude $(1/L)\sum_\ell X_1^{(\ell)}$")
    fig.suptitle(name)
    fig.tight_layout()
    path = out_dir / f"{name.lower().replace(' ', '_')}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return {"path": str(path), "center_ic": center_info, "cases": rows}


def positive_root_for_static(lam: float, h: float, lo: float, hi: float) -> float:
    return float(brentq(lambda delta: static_mu(Params(lam, h, delta)), lo, hi))


def build_and_run(out_dir: Path, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    summary: dict = {
        "constants": {
            "d": D,
            "L": L,
            "beta": BETA.tolist(),
            "alpha": ALPHA.tolist(),
            "W": W,
            "h12": H12,
            "h21": H21,
            "attention_trace_gain": ATTN_TRACE_GAIN,
        },
        "notes": [],
        "figures": {},
    }

    s1_lam = -1.5
    s1_h_static = -1.0
    s1_delta_star = positive_root_for_static(s1_lam, s1_h_static, 1.0, 2.0)
    s1_static = [
        StaticCase("Stable", Params(s1_lam, s1_h_static, s1_delta_star - 0.25), "det > D"),
        StaticCase("Static", Params(s1_lam, s1_h_static, s1_delta_star), "det = D"),
        StaticCase("Unstable", Params(s1_lam, s1_h_static, s1_delta_star + 0.25), "det < D"),
    ]
    summary["figures"]["figure_1"] = plot_static_trajectories("Figure 1 S1 Static Trajectories", s1_static, rng, out_dir)
    summary["figures"]["figure_2"] = plot_bifurcation(
        "Figure 2 S1 Static Bifurcation",
        s1_lam,
        s1_h_static,
        np.linspace(max(0.0, s1_delta_star - 0.9), s1_delta_star + 0.9, 71),
        rng,
        out_dir,
    )

    s1_hopf_delta = 2.0
    s1_hopf_cases = [
        HopfCase("Stable", Params(s1_lam, -0.5, s1_hopf_delta), 30.0, "h < 0"),
        HopfCase("Hopf", Params(s1_lam, 0.0, s1_hopf_delta), 20.0, "h = 0"),
        HopfCase("Unstable", Params(s1_lam, 0.3, s1_hopf_delta), 8.0, "h > 0"),
    ]
    summary["figures"]["figure_3"] = plot_hopf("Figure 3 S1 Hopf Trajectories", s1_hopf_cases, s1_hopf_cases[1].params, out_dir)
    if summary["figures"]["figure_3"]["center_ic"]["notes"]:
        summary["notes"].extend(f"S1 Hopf: {note}" for note in summary["figures"]["figure_3"]["center_ic"]["notes"])

    s2_lam = 1.2
    s2_h_static = -2.0
    s2_delta_star = positive_root_for_static(s2_lam, s2_h_static, 0.0, 1.0)
    s2_static = [
        StaticCase("Stable", Params(s2_lam, s2_h_static, max(0.0, s2_delta_star - 0.2)), "det > D"),
        StaticCase("Static", Params(s2_lam, s2_h_static, s2_delta_star), "det = D"),
        StaticCase("Unstable", Params(s2_lam, s2_h_static, s2_delta_star + 0.2), "det < D"),
    ]
    summary["figures"]["figure_4"] = plot_static_trajectories("Figure 4 S2 Static Trajectories", s2_static, rng, out_dir)
    summary["figures"]["figure_5"] = plot_bifurcation(
        "Figure 5 S2 Static Bifurcation",
        s2_lam,
        s2_h_static,
        np.linspace(max(0.0, s2_delta_star - 0.5), s2_delta_star + 0.7, 71),
        rng,
        out_dir,
    )

    b_value = -s2_lam * ATTN_TRACE_GAIN
    s2_hopf_h = b_value / 2.0
    s2_hopf_delta = 2.0
    s2_hopf_cases = [
        HopfCase("Stable", Params(s2_lam, s2_hopf_h - 0.5, s2_hopf_delta), 30.0, "h < B/2"),
        HopfCase("Hopf", Params(s2_lam, s2_hopf_h, s2_hopf_delta), 20.0, "h = B/2"),
        HopfCase("Unstable", Params(s2_lam, s2_hopf_h + 0.3, s2_hopf_delta), 8.0, "h > B/2"),
    ]
    summary["figures"]["figure_6"] = plot_hopf("Figure 6 S2 Hopf Trajectories", s2_hopf_cases, s2_hopf_cases[1].params, out_dir)
    if summary["figures"]["figure_6"]["center_ic"]["notes"]:
        summary["notes"].extend(f"S2 Hopf: {note}" for note in summary["figures"]["figure_6"]["center_ic"]["notes"])
    summary["scenario_2_B"] = b_value
    summary["scenario_2_B_over_2"] = s2_hopf_h

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = build_and_run(args.out_dir, args.seed)
    for key, value in summary["figures"].items():
        print(f"{key}: {value['path']}")
    if summary["notes"]:
        print("Notes:")
        for note in summary["notes"]:
            print(f"  - {note}")
    print(f"summary: {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
