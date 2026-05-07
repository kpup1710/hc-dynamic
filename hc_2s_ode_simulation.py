"""Two-stream attention-coupled ODE bifurcation experiments.

This script implements the four experiments described in
``examples/hc_2s_ode_simulation_instuct.md`` / the project prompt:

* Exp. 1: static bifurcation on ``det(H)`` for negative-spectrum ``V``.
* Exp. 2: Hopf check on ``tr(H)`` for negative-spectrum ``V``.
* Exp. 3: attention-driven static bifurcation on ``C_d`` for positive
  ``lambda_max``.
* Exp. 4: attention-driven real-eigenvalue check on ``B_d`` for positive
  ``lambda_max``.

Outputs are written to ``analysis/two_stream_bifurcation``.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root
from scipy.signal import find_peaks
from scipy.special import softmax

warnings.filterwarnings("ignore", category=RuntimeWarning)


# Fixed global parameters.
d = 5
L = 5  # number of tokens
N = 2 * d * L

alpha1 = 0.6
alpha2 = 0.4
beta1 = 0.8
beta2 = 0.5
h12 = 0.3
h21 = 0.2
W = 0.1 * np.eye(d)

OUT_DIR = Path("analysis/two_stream_bifurcation")
RNG = np.random.default_rng(42)
PLOT_COLORS = {
    "stable": "#1f77b4",
    "unstable": "#d62728",
}


def orthogonal_matrix() -> np.ndarray:
    """Deterministic random orthogonal matrix reused by every experiment."""
    q, r = np.linalg.qr(RNG.standard_normal((d, d)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


Q = orthogonal_matrix()


def make_v(eigvals: list[float] | tuple[float, ...]) -> np.ndarray:
    eigvals_arr = np.asarray(eigvals, dtype=float)
    v = Q @ np.diag(eigvals_arr) @ Q.T
    return 0.5 * (v + v.T)


def rhs(
    t: float,
    x_flat: np.ndarray,
    h11: float,
    h22: float,
    v: np.ndarray,
    h12_value: float = h12,
    h21_value: float = h21,
) -> np.ndarray:
    del t
    x = x_flat.reshape(L, 2, d)
    x_tilde = alpha1 * x[:, 0, :] + alpha2 * x[:, 1, :]
    logits = x_tilde @ W @ x_tilde.T
    weights = softmax(logits, axis=1)
    attn_out = weights @ x_tilde

    dx = np.zeros_like(x)
    attn_projected = attn_out @ v.T
    dx[:, 0, :] = (h11 - 1.0) * x[:, 0, :] + h12_value * x[:, 1, :] + beta1 * attn_projected
    dx[:, 1, :] = h21_value * x[:, 0, :] + (h22 - 1.0) * x[:, 1, :] + beta2 * attn_projected
    return dx.ravel()


def tr_h(h11: float, h22: float) -> float:
    return h11 + h22 - 2.0


def det_h(h11: float, h22: float, h12_value: float = h12, h21_value: float = h21) -> float:
    return (h11 - 1.0) * (h22 - 1.0) - h12_value * h21_value


def c0(h11: float, h22: float, h12_value: float = h12, h21_value: float = h21) -> float:
    """Linearized attention determinant coefficient for the implemented RHS.

    At the token-uniform mode and a V eigenvalue lambda, the stream block is
    A + lambda * beta * alpha^T. Its determinant is det(A) + lambda*C0.
    """
    return (
        alpha1 * ((h22 - 1.0) * beta1 - h12_value * beta2)
        + alpha2 * (-h21_value * beta1 + (h11 - 1.0) * beta2)
    )


def c_d(h11: float, h22: float, lambda_max: float, h12_value: float = h12, h21_value: float = h21) -> float:
    return det_h(h11, h22, h12_value, h21_value) + lambda_max * c0(h11, h22, h12_value, h21_value)


def b_d(h11: float, h22: float, lambda_max: float) -> float:
    return tr_h(h11, h22) + lambda_max * (beta1 * alpha1 + beta2 * alpha2)


def numerical_jacobian(fun, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    jac = np.zeros((len(x), len(x)))
    for i in range(len(x)):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        jac[:, i] = (fun(xp) - fun(xm)) / (2.0 * eps)
    return jac


def classify_fixed_point(fun, x: np.ndarray) -> tuple[str, float]:
    jac = numerical_jacobian(fun, x)
    max_real = float(np.linalg.eigvals(jac).real.max())
    return ("stable" if max_real < -1e-7 else "unstable", max_real)


def critical_direction(h11: float, h22: float, v: np.ndarray, h12_value: float = h12, h21_value: float = h21) -> np.ndarray:
    fun = lambda x: rhs(0.0, x, h11, h22, v, h12_value, h21_value)
    jac = numerical_jacobian(fun, np.zeros(N))
    evals, evecs = np.linalg.eig(jac)
    idx = int(np.argmax(evals.real))
    vec = evecs[:, idx].real
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        return np.eye(N)[0]
    return vec / norm


def make_initial_conditions(v: np.ndarray, v_proj: np.ndarray | None = None, count_random: int = 8) -> list[np.ndarray]:
    """Small cold-start set used only at the first continuation step."""
    seeds: list[np.ndarray] = [np.zeros(N)]
    if v_proj is not None:
        for amp in (-5.0, -1.0, -0.1, 0.1, 1.0, 5.0):
            seeds.append(amp * v_proj)

    for scale in (0.01, 1.0, 5.0):
        for _ in range(max(1, count_random // 3)):
            seeds.append(scale * RNG.standard_normal(N))

    ones = np.ones(N) / np.sqrt(N)
    for amp in (-5.0, -1.0, -0.1, 0.1, 1.0, 5.0):
        seeds.append(amp * ones)

    eigvals, eigvecs = np.linalg.eigh(v)
    for idx in np.argsort(eigvals)[[0, -1]]:
        template = np.zeros((L, 2, d))
        template[:, 0, :] = eigvecs[:, idx]
        template[:, 1, :] = eigvecs[:, idx]
        direction = template.ravel()
        direction /= np.linalg.norm(direction)
        for amp in (-3.0, -0.3, 0.3, 3.0):
            seeds.append(amp * direction)
    return seeds


def deduplicate(points: list[np.ndarray], tol: float = 1e-4) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for point in points:
        if not any(np.linalg.norm(point - prev) < tol for prev in unique):
            unique.append(point)
    unique.sort(key=np.linalg.norm)
    return unique


def find_fixed_points_from_seeds(fun, seeds: list[np.ndarray]) -> list[np.ndarray]:
    points: list[np.ndarray] = []
    for seed in seeds:
        sol = root(fun, seed, method="hybr", options={"xtol": 1e-10, "maxfev": 5000})
        if not sol.success:
            continue
        residual = np.linalg.norm(fun(sol.x))
        if residual < 1e-9 and np.linalg.norm(sol.x) < 100.0:
            points.append(sol.x.copy())
    if not any(np.linalg.norm(point) < 1e-8 for point in points):
        points.append(np.zeros(N))
    return deduplicate(points)


@dataclass(frozen=True)
class SweepSpec:
    name: str
    xlabel: str
    title: str
    spectra: tuple[tuple[float, ...], tuple[float, ...]]
    spectrum_labels: tuple[str, str]
    bifurcation_axis: str
    parameter_values: np.ndarray
    make_h: object
    make_mu: object
    bif_h_for_spectrum: object
    annotation: str | None = None
    h12_value: float = h12
    h21_value: float = h21
    mode: str = "numeric"


def anti_phase_direction(
    h11: float,
    h22: float,
    h12_value: float = h12,
    embed_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic anti-phase token critical direction for det(H)=0.

    The token pattern sums to zero, so the linearized attention average cancels.
    The stream vector is the local null vector of
    [[h11-1, h12], [h21, h22-1]] at the det(H)=0 root.
    """
    token_pattern = np.array([1.0, -1.0, 0.0, 0.0, 0.0])
    token_pattern /= np.linalg.norm(token_pattern)

    stream_vec = np.array([1.0, -(h11 - 1.0) / h12_value])
    stream_vec /= np.linalg.norm(stream_vec)

    if embed_vec is None:
        embed_vec = np.zeros(d)
        embed_vec[0] = 1.0
    embed_vec = embed_vec / np.linalg.norm(embed_vec)

    direction = np.zeros((L, 2, d))
    for token_idx in range(L):
        direction[token_idx, 0, :] = token_pattern[token_idx] * stream_vec[0] * embed_vec
        direction[token_idx, 1, :] = token_pattern[token_idx] * stream_vec[1] * embed_vec
    return direction.ravel() / np.linalg.norm(direction)


def critical_only_initial_conditions(v_proj: np.ndarray) -> list[np.ndarray]:
    seeds = [np.zeros(N)]
    for amp in (-14.0, -8.0, -4.0, -1.0, -0.2, 0.2, 1.0, 4.0, 8.0, 14.0):
        seeds.append(amp * v_proj)
    return seeds


def anti_phase_state(a: float, b: float, embed_vec: np.ndarray) -> np.ndarray:
    """Full 50D state for tokens 1 and 2 equal/opposite along embed_vec."""
    x = np.zeros((L, 2, d))
    x[0, 0, :] = a * embed_vec
    x[0, 1, :] = b * embed_vec
    x[1, 0, :] = -a * embed_vec
    x[1, 1, :] = -b * embed_vec
    return x.ravel()


def restricted_antiphase_rhs(ab: np.ndarray, h11: float, h22: float, lam: float) -> np.ndarray:
    """Two-amplitude anti-phase reduction along a V eigenvector.

    Tokens 1 and 2 are exact opposites, tokens 3..L are zero. The subspace is
    invariant because token 1 and token 2 have opposite queries/values and the
    zero tokens see a uniform average of a zero-sum value set.
    """
    a, b = ab
    z = alpha1 * a + alpha2 * b
    score = 0.1 * z * z
    exp_pos = np.exp(score)
    exp_neg = np.exp(-score)
    weight_diff = (exp_pos - exp_neg) / (exp_pos + exp_neg + (L - 2))
    attn_amp = weight_diff * z
    return np.array(
        [
            (h11 - 1.0) * a + h12 * b + beta1 * lam * attn_amp,
            h21 * a + (h22 - 1.0) * b + beta2 * lam * attn_amp,
        ]
    )


def find_restricted_roots(h11: float, h22: float, lam: float, seeds: list[np.ndarray]) -> list[np.ndarray]:
    roots: list[np.ndarray] = []
    for seed in seeds:
        sol = root(lambda ab: restricted_antiphase_rhs(ab, h11, h22, lam), seed, method="hybr")
        if sol.success and np.linalg.norm(restricted_antiphase_rhs(sol.x, h11, h22, lam)) < 1e-9:
            if np.linalg.norm(sol.x) < 100.0 and not any(np.linalg.norm(sol.x - prev) < 1e-5 for prev in roots):
                roots.append(sol.x.copy())
    roots.sort(key=np.linalg.norm)
    return roots


def local_stream_null_vector(h11: float, h12_value: float = h12) -> np.ndarray:
    vec = np.array([1.0, -(h11 - 1.0) / h12_value], dtype=float)
    return vec / np.linalg.norm(vec)


def trace_restricted_branch_by_parameter(
    lam: float,
    sign: float,
    t_values: np.ndarray,
) -> list[tuple[float, np.ndarray]]:
    """Trace one restricted anti-phase branch from det(H)=0 outward.

    This is a reduced continuation method: roots are represented only by the
    two stream amplitudes `(a,b)` and are warm-started from the previous point.
    We start near the bifurcation, where the local null vector is known, then
    move outward into det(H)<0.
    """
    t_star = float(np.sqrt(0.03))
    ordered = np.asarray([t for t in t_values if t > t_star], dtype=float)
    ordered = np.sort(ordered)
    if len(ordered) == 0:
        return []

    branch: list[tuple[float, np.ndarray]] = []
    previous: np.ndarray | None = None
    fallback_grid = [
        np.array([a, b], dtype=float)
        for a in np.linspace(-24.0, 24.0, 17)
        for b in np.linspace(-24.0, 24.0, 17)
    ]

    for idx, t in enumerate(ordered):
        h11_val, h22_val = 0.7 + float(t), 0.7 - float(t)
        seeds: list[np.ndarray] = []
        if previous is not None:
            seeds.extend([previous, 1.05 * previous, 0.95 * previous])

        null_vec = local_stream_null_vector(h11_val)
        # Small-to-large critical-mode guesses. Near the bifurcation the basin
        # can be tiny; farther away the finite branch can be large.
        for amp in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 14.0, 22.0):
            seeds.append(sign * amp * null_vec)

        # Periodically include a deterministic global grid so a single failed
        # continuation step does not permanently kill the branch.
        if idx == 0 or idx % 5 == 0:
            seeds.extend(fallback_grid)

        roots = find_restricted_roots(h11_val, h22_val, lam, seeds)
        candidates = [root for root in roots if np.linalg.norm(root) > 1e-4 and sign * np.dot(root, null_vec) > 0.0]
        if not candidates:
            previous = None
            continue

        if previous is None:
            chosen = min(candidates, key=np.linalg.norm)
        else:
            chosen = min(candidates, key=lambda root: np.linalg.norm(root - previous))
        previous = chosen
        branch.append((float(t), chosen.copy()))

    return branch


def run_sweep(spec: SweepSpec) -> tuple[list[dict], list[str]]:
    all_results: list[dict] = []
    notes: list[str] = []

    for eigvals, label in zip(spec.spectra, spec.spectrum_labels):
        v = make_v(eigvals)
        lambda_max = float(np.linalg.eigvalsh(v).max())
        bif_h11, bif_h22 = spec.bif_h_for_spectrum(lambda_max)
        if spec.mode == "anti_phase":
            v_proj = anti_phase_direction(bif_h11, bif_h22, spec.h12_value)
        else:
            v_proj = critical_direction(bif_h11, bif_h22, v, spec.h12_value, spec.h21_value)
        prev_branches: list[np.ndarray] = []
        rows: list[dict] = []

        for step, param in enumerate(spec.parameter_values, start=1):
            h11, h22 = spec.make_h(float(param))
            mu = float(spec.make_mu(h11, h22, lambda_max))
            fun = lambda x, h11=h11, h22=h22, v=v: rhs(
                0.0, x, h11, h22, v, spec.h12_value, spec.h21_value
            )
            if step == 1:
                seeds = (
                    critical_only_initial_conditions(v_proj)
                    if spec.mode == "anti_phase"
                    else make_initial_conditions(v, v_proj)
                )
                fixed_points = find_fixed_points_from_seeds(fun, seeds)
                nonzero = [point for point in fixed_points if np.linalg.norm(point) > 5e-2]
                positive = [point for point in nonzero if float(np.dot(point, v_proj)) >= 0.0]
                negative = [point for point in nonzero if float(np.dot(point, v_proj)) < 0.0]
                prev_branches = []
                if positive:
                    prev_branches.append(max(positive, key=lambda point: abs(float(np.dot(point, v_proj)))))
                if negative:
                    prev_branches.append(max(negative, key=lambda point: abs(float(np.dot(point, v_proj)))))
                fixed_points = [np.zeros(N), *prev_branches]
            else:
                next_branches = []
                for branch_seed in prev_branches:
                    sol = root(fun, branch_seed, method="hybr", options={"xtol": 1e-10, "maxfev": 5000})
                    if sol.success and np.linalg.norm(fun(sol.x)) < 1e-9 and np.linalg.norm(sol.x) > 5e-2:
                        next_branches.append(sol.x.copy())
                prev_branches = deduplicate(next_branches)
                fixed_points = [np.zeros(N), *prev_branches]

            for point in fixed_points:
                stability, max_real = classify_fixed_point(fun, point)
                amplitude = float(np.dot(point, v_proj))
                rows.append(
                    {
                        "step": step,
                        "parameter": float(param),
                        "mu": mu,
                        "amplitude": amplitude,
                        "norm": float(np.linalg.norm(point)),
                        "vector": point.tolist(),
                        "stability": stability,
                        "max_real": max_real,
                        "lambda_max": lambda_max,
                        "label": label,
                        "h11": h11,
                        "h22": h22,
                        "detH": det_h(h11, h22, spec.h12_value, spec.h21_value),
                        "trH": tr_h(h11, h22),
                        "C0": c0(h11, h22, spec.h12_value, spec.h21_value),
                        "Cd": c_d(h11, h22, lambda_max, spec.h12_value, spec.h21_value),
                        "Bd": b_d(h11, h22, lambda_max),
                        "h12": spec.h12_value,
                        "h21": spec.h21_value,
                    }
                )

            if step == 1 or step % 10 == 0 or step == len(spec.parameter_values):
                print(
                    f"  {spec.name} {label}: {step:02d}/{len(spec.parameter_values)} "
                    f"mu={mu:+.4f}, tracked_fixed_points={len(fixed_points)}"
                )

        all_results.append({"label": label, "lambda_max": lambda_max, "rows": rows})
        notes.append(f"{spec.name} {label}: lambda_max={lambda_max:.6g}")

    return all_results, notes


def plot_sweep(spec: SweepSpec, results: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    colors = ("#1f77b4", "#ff7f0e")
    markers = ("o", "s")

    for color, marker, result in zip(colors, markers, results):
        rows = result["rows"]
        for stability, face, linestyle, name in (
            ("stable", color, "-", "stable"),
            ("unstable", "none", "--", "unstable"),
        ):
            pts = [row for row in rows if row["stability"] == stability]
            if not pts:
                continue
            mu = np.array([row["mu"] for row in pts])
            amp = np.array([row["amplitude"] for row in pts])
            order = np.argsort(mu)
            ax.scatter(
                mu[order],
                amp[order],
                s=18,
                marker=marker,
                facecolors=face,
                edgecolors=color,
                linewidths=0.8,
                label=f"{result['label']} {name}",
            )
            zero_pts = [row for row in pts if row["norm"] < 1e-7]
            if zero_pts:
                mu0 = np.array([row["mu"] for row in zero_pts])
                ax.plot(np.sort(mu0), np.zeros_like(mu0), linestyle, color=color, lw=1.5, alpha=0.8)

    ax.axvline(0.0, color="black", lw=1.4, ls=":", label="theory")
    ax.axhline(0.0, color="0.55", lw=0.9)
    ax.set_xlabel(spec.xlabel)
    ax.set_ylabel(r"fixed point amplitude $\langle X^*, v_c\rangle$")
    ax.set_title(spec.title)
    if spec.annotation:
        ax.text(
            0.02,
            0.98,
            spec.annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
        )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    png = OUT_DIR / f"{spec.name}_bifurcation.png"
    pdf = OUT_DIR / f"{spec.name}_bifurcation.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    return png


def plot_branch_lines(
    ax,
    xs: list[float],
    ys: list[float],
    color: str,
    linestyle: str,
    label: str | None = None,
    bif_mu: float = 0.0,
) -> bool:
    """Draw smooth-looking projected branches from unordered fixed-point samples.

    This mirrors the branch-linking style used by ``hc_simulation_d5.py``:
    points are sorted by the bifurcation coordinate and then assigned to local
    branches by continuity in projected amplitude.
    """
    if not xs:
        return False

    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = np.asarray(ys, dtype=float)
    order = np.argsort(xs_arr)
    xs_arr = xs_arr[order]
    ys_arr = ys_arr[order]

    unique_x = np.unique(np.round(xs_arr, 12))
    step = float(np.median(np.diff(unique_x))) if len(unique_x) > 1 else 1.0
    y_span = max(float(np.ptp(ys_arr)), 1.0)
    branch_tol = 0.12 * y_span
    branches: list[list[tuple[float, float]]] = []

    for x_val, y_val in zip(xs_arr, ys_arr):
        best_idx = None
        best_dist = np.inf
        for idx, branch in enumerate(branches):
            last_x, last_y = branch[-1]
            if abs(x_val - last_x) > 1.75 * step:
                continue
            dist = abs(y_val - last_y)
            if dist < best_dist:
                best_idx = idx
                best_dist = dist
        if best_idx is None or best_dist > branch_tol:
            branches.append([(float(x_val), float(y_val))])
        else:
            branches[best_idx].append((float(x_val), float(y_val)))

    drew = False
    first_label = True
    for branch in branches:
        if len(branch) < 2:
            continue
        bx, by = np.asarray(branch).T
        left_gap = abs(bx[0] - bif_mu)
        right_gap = abs(bx[-1] - bif_mu)
        endpoint_tol = 0.25 * y_span
        if left_gap < right_gap and left_gap < 4.0 * step and abs(by[0]) < endpoint_tol:
            bx = np.concatenate([[bif_mu], bx])
            by = np.concatenate([[0.0], by])
        elif right_gap < 4.0 * step and abs(by[-1]) < endpoint_tol:
            bx = np.concatenate([bx, [bif_mu]])
            by = np.concatenate([by, [0.0]])
        ax.plot(
            bx,
            by,
            color=color,
            ls=linestyle,
            lw=2.2,
            alpha=0.95,
            label=label if first_label else "_nolegend_",
            zorder=4,
        )
        first_label = False
        drew = True
    return drew


def plot_primary_branch(spec: SweepSpec, results: list[dict]) -> Path:
    """Plot a clean origin + primary signed nonzero branch diagram.

    The full root search can find many symmetry-related or remote fixed points
    at one parameter value. This view keeps the origin and, separately for each
    projection sign, the closest nonzero fixed point actually found by the
    solver. It does not mirror one branch to invent the other side.
    """
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    colors = ("#1f77b4", "#ff7f0e")

    for color, result in zip(colors, results):
        rows = result["rows"]
        steps = sorted({row["step"] for row in rows})
        origin_stable: list[tuple[float, float]] = []
        origin_unstable: list[tuple[float, float]] = []
        branches = {
            ("stable", "positive"): [],
            ("stable", "negative"): [],
            ("unstable", "positive"): [],
            ("unstable", "negative"): [],
        }

        for step in steps:
            step_rows = [row for row in rows if row["step"] == step]
            origin_rows = [row for row in step_rows if row["norm"] < 1e-7]
            if origin_rows:
                origin = origin_rows[0]
                target = origin_stable if origin["stability"] == "stable" else origin_unstable
                target.append((origin["mu"], 0.0))

            nonzero = [row for row in step_rows if row["norm"] >= 1e-4]
            if not nonzero:
                continue

            for sign_name, predicate in (
                ("positive", lambda row: row["amplitude"] >= 0.0),
                ("negative", lambda row: row["amplitude"] < 0.0),
            ):
                signed = [row for row in nonzero if predicate(row)]
                if not signed:
                    continue
                primary = min(signed, key=lambda row: row["norm"])
                branches[(primary["stability"], sign_name)].append((primary["mu"], primary["amplitude"]))

        def draw_zero(points: list[tuple[float, float]], linestyle: str, label: str, lw: float) -> None:
            if not points:
                return
            arr = np.asarray(points)
            order = np.argsort(arr[:, 0])
            ax.plot(arr[order, 0], arr[order, 1], linestyle, color=color, lw=lw, label=label)

        label = result["label"]
        draw_zero(origin_stable, "-", f"{label} origin stable", 2.0)
        draw_zero(origin_unstable, "--", f"{label} origin unstable", 2.0)
        for stability, linestyle in (("stable", "-"), ("unstable", "--")):
            first_label = f"{label} primary {stability}"
            for sign in ("positive", "negative"):
                points = branches[(stability, sign)]
                plot_branch_lines(
                    ax,
                    [point[0] for point in points],
                    [point[1] for point in points],
                    color=color,
                    linestyle=linestyle,
                    label=first_label,
                    bif_mu=0.0,
                )
                first_label = "_nolegend_"

    ax.axvline(0.0, color="black", lw=1.4, ls=":", label="theory")
    ax.axhline(0.0, color="0.55", lw=0.9)
    ax.set_xlabel(spec.xlabel)
    ax.set_ylabel(r"primary fixed-point amplitude $\langle X^*, v_c\rangle$")
    ax.set_title(spec.title + " (primary branch)")
    if spec.annotation:
        ax.text(
            0.02,
            0.98,
            spec.annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
        )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    png = OUT_DIR / f"{spec.name}_primary_branch.png"
    pdf = OUT_DIR / f"{spec.name}_primary_branch.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    return png


def plot_max_abs_amplitude(spec: SweepSpec, results: list[dict]) -> Path:
    """Plot one extremal projected fixed point per sweep step/spectrum."""
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    colors = ("#1f77b4", "#ff7f0e")
    markers = ("o", "s")

    for color, marker, result in zip(colors, markers, results):
        rows = result["rows"]
        steps = sorted({row["step"] for row in rows})
        max_rows = []
        zero_stable = []
        zero_unstable = []

        for step in steps:
            step_rows = [row for row in rows if row["step"] == step]
            origin_rows = [row for row in step_rows if row["norm"] < 1e-7]
            if origin_rows:
                origin = origin_rows[0]
                target = zero_stable if origin["stability"] == "stable" else zero_unstable
                target.append((origin["mu"], 0.0))

            nonzero = [row for row in step_rows if row["norm"] >= 1e-7]
            if nonzero:
                max_rows.append(max(nonzero, key=lambda row: abs(row["amplitude"])))

        for points, linestyle, label in (
            (zero_stable, "-", f"{result['label']} origin stable"),
            (zero_unstable, "--", f"{result['label']} origin unstable"),
        ):
            if points:
                arr = np.asarray(points)
                order = np.argsort(arr[:, 0])
                ax.plot(arr[order, 0], arr[order, 1], linestyle, color=color, lw=1.8, label=label)

        if max_rows:
            mu = np.asarray([row["mu"] for row in max_rows])
            amp = np.asarray([row["amplitude"] for row in max_rows])
            stable = np.asarray([row["stability"] == "stable" for row in max_rows])
            for is_stable, face, label_suffix in (
                (True, color, "max |amp| stable"),
                (False, "none", "max |amp| unstable"),
            ):
                idx = stable == is_stable
                if not np.any(idx):
                    continue
                ax.scatter(
                    mu[idx],
                    amp[idx],
                    s=34,
                    marker=marker,
                    facecolors=face,
                    edgecolors=color,
                    linewidths=1.1,
                    label=f"{result['label']} {label_suffix}",
                    zorder=5,
                )

    ax.axvline(0.0, color="black", lw=1.4, ls=":", label="theory")
    ax.axhline(0.0, color="0.55", lw=0.9)
    ax.set_xlabel(spec.xlabel)
    ax.set_ylabel(r"max-$|\langle X^*, v_c\rangle|$ fixed point amplitude")
    ax.set_title(spec.title + r" (max $|\mathrm{amplitude}|$ per point)")
    if spec.annotation:
        ax.text(
            0.02,
            0.98,
            spec.annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
        )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    png = OUT_DIR / f"{spec.name}_max_abs_amplitude.png"
    pdf = OUT_DIR / f"{spec.name}_max_abs_amplitude.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    return png


def run_exp1_restricted_antiphase() -> tuple[Path, list[dict]]:
    """Clean Exp. 1 diagram from the exact anti-phase invariant subspace."""
    spec = exp1_spec()
    results: list[dict] = []
    colors = ("#1f77b4", "#ff7f0e")

    for eigvals, label in zip(spec.spectra, spec.spectrum_labels):
        v = make_v(eigvals)
        eigvals_v, eigvecs_v = np.linalg.eigh(v)
        idx = int(np.argmax(eigvals_v))
        lam = float(eigvals_v[idx])
        embed_vec = eigvecs_v[:, idx]
        bif_h11, bif_h22 = spec.bif_h_for_spectrum(lam)
        v_proj = anti_phase_direction(bif_h11, bif_h22, embed_vec=embed_vec)

        seeds = [
            np.array([a, b], dtype=float)
            for a in (-12.0, -6.0, -2.0, 0.0, 2.0, 6.0, 12.0)
            for b in (-12.0, -6.0, -2.0, 0.0, 2.0, 6.0, 12.0)
        ]
        rows: list[dict] = []
        tracked: list[np.ndarray] = []

        for step, t in enumerate(spec.parameter_values, start=1):
            h11_val, h22_val = spec.make_h(float(t))
            mu = float(det_h(h11_val, h22_val))
            # Use the full deterministic 2D seed grid at every point. This is
            # intentionally less clever than continuation: it avoids losing a
            # branch permanently if one root solve fails or if a branch is not
            # present at the first sweep point for one spectrum.
            roots = find_restricted_roots(h11_val, h22_val, lam, [*tracked, *seeds])
            if not roots:
                roots = [np.zeros(2)]

            nonzero = [ab for ab in roots if np.linalg.norm(ab) > 5e-3]
            positive = [ab for ab in nonzero if float(np.dot(anti_phase_state(ab[0], ab[1], embed_vec), v_proj)) >= 0.0]
            negative = [ab for ab in nonzero if float(np.dot(anti_phase_state(ab[0], ab[1], embed_vec), v_proj)) < 0.0]
            tracked = []
            if positive:
                tracked.append(max(positive, key=lambda ab: abs(float(np.dot(anti_phase_state(ab[0], ab[1], embed_vec), v_proj)))))
            if negative:
                tracked.append(max(negative, key=lambda ab: abs(float(np.dot(anti_phase_state(ab[0], ab[1], embed_vec), v_proj)))))

            full_roots = [np.zeros(N), *[anti_phase_state(ab[0], ab[1], embed_vec) for ab in tracked]]
            fun_full = lambda x, h11_val=h11_val, h22_val=h22_val, v=v: rhs(0.0, x, h11_val, h22_val, v)
            for point in full_roots:
                stability, max_real = classify_fixed_point(fun_full, point)
                rows.append(
                    {
                        "step": step,
                        "parameter": float(t),
                        "mu": mu,
                        "amplitude": float(np.dot(point, v_proj)),
                        "norm": float(np.linalg.norm(point)),
                        "stability": stability,
                        "max_real": max_real,
                        "lambda_mode": lam,
                        "label": label,
                    }
                )
        results.append({"label": label, "lambda_mode": lam, "rows": rows})

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for color, result in zip(colors, results):
        rows = result["rows"]
        for stability, linestyle in (("stable", "-"), ("unstable", "--")):
            origin = [row for row in rows if row["norm"] < 1e-7 and row["stability"] == stability]
            if origin:
                arr = np.asarray([(row["mu"], 0.0) for row in origin])
                order = np.argsort(arr[:, 0])
                ax.plot(arr[order, 0], arr[order, 1], linestyle, color=color, lw=2.0, label=f"{result['label']} origin {stability}")

            branch = [row for row in rows if row["norm"] >= 1e-7 and row["stability"] == stability]
            for sign, sign_label in ((1.0, "positive"), (-1.0, "negative")):
                signed = [row for row in branch if sign * row["amplitude"] > 0.0]
                if not signed:
                    continue
                arr = np.asarray([(row["mu"], row["amplitude"]) for row in signed])
                order = np.argsort(arr[:, 0])
                ax.plot(
                    arr[order, 0],
                    arr[order, 1],
                    linestyle,
                    color=color,
                    lw=2.3,
                    label=f"{result['label']} restricted {stability}" if sign_label == "positive" else "_nolegend_",
                )

    ax.axvline(0.0, color="black", lw=1.4, ls=":", label="theory")
    ax.axhline(0.0, color="0.55", lw=0.9)
    ax.set_xlabel(r"$\det(H)$")
    ax.set_ylabel(r"restricted anti-phase amplitude $\langle X^*, v_c\rangle$")
    ax.set_title(r"Experiment 1: restricted anti-phase branch")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    png = OUT_DIR / "exp1_restricted_antiphase.png"
    pdf = OUT_DIR / "exp1_restricted_antiphase.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)

    with (OUT_DIR / "exp1_restricted_antiphase.json").open("w") as f:
        json.dump(results, f, indent=2)
    return png, results


def plot_exp1_reduced_continuation() -> Path:
    """Plot actual roots from reduced anti-phase parameter continuation."""
    spec = exp1_spec()
    spectrum_styles = (
        {"lw": 2.6, "alpha": 1.0},
        {"lw": 3.8, "alpha": 0.72},
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    output: list[dict] = []

    for eigvals, label, style in zip(spec.spectra, spec.spectrum_labels, spectrum_styles):
        v = make_v(eigvals)
        eigvals_v, eigvecs_v = np.linalg.eigh(v)
        idx = int(np.argmax(eigvals_v))
        lam = float(eigvals_v[idx])
        embed_vec = eigvecs_v[:, idx]
        bif_h11, bif_h22 = spec.bif_h_for_spectrum(lam)
        v_proj = anti_phase_direction(bif_h11, bif_h22, embed_vec=embed_vec)

        rows: list[dict] = []
        for sign in (1.0, -1.0):
            branch = trace_restricted_branch_by_parameter(lam, sign, spec.parameter_values)
            if not branch:
                continue

            mu_vals = []
            amp_vals = []
            for t, ab in branch:
                h11_val, h22_val = spec.make_h(t)
                point = anti_phase_state(ab[0], ab[1], embed_vec)
                mu = det_h(h11_val, h22_val)
                amp = float(np.dot(point, v_proj))
                mu_vals.append(mu)
                amp_vals.append(amp)
                rows.append(
                    {
                        "t": t,
                        "mu": mu,
                        "a": float(ab[0]),
                        "b": float(ab[1]),
                        "amplitude": amp,
                        "lambda_mode": lam,
                        "label": label,
                    }
                )

            order = np.argsort(mu_vals)
            ax.plot(
                np.asarray(mu_vals)[order],
                np.asarray(amp_vals)[order],
                color=PLOT_COLORS["unstable"],
                ls="--",
                lw=style["lw"],
                alpha=style["alpha"],
                label=f"{label} unstable reduced branch" if sign > 0 else "_nolegend_",
            )

        mu_all = np.asarray([spec.make_mu(*spec.make_h(float(t)), lam) for t in spec.parameter_values])
        stable_mu = mu_all[mu_all >= 0.0]
        unstable_mu = mu_all[mu_all < 0.0]
        if len(stable_mu):
            ax.plot(
                np.sort(stable_mu),
                np.zeros_like(stable_mu),
                color=PLOT_COLORS["stable"],
                lw=style["lw"],
                alpha=style["alpha"],
                label=f"{label} stable origin",
            )
        if len(unstable_mu):
            ax.plot(
                np.sort(unstable_mu),
                np.zeros_like(unstable_mu),
                color=PLOT_COLORS["unstable"],
                ls="--",
                lw=style["lw"],
                alpha=style["alpha"],
                label=f"{label} unstable origin",
            )
        output.append({"label": label, "lambda_mode": lam, "rows": rows})

    ax.axvline(0.0, color="black", lw=1.4, ls=":", label=r"theory $\det(H)=0$")
    ax.axhline(0.0, color="0.55", lw=0.9)
    ax.set_xlabel(r"$\det(H)$")
    ax.set_ylabel(r"reduced anti-phase amplitude $\langle X^*, v_c\rangle$")
    ax.set_title(r"Experiment 1: reduced anti-phase continuation")
    ax.text(
        0.02,
        0.98,
        "Actual roots of the 2D anti-phase reduced system",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    png = OUT_DIR / "exp1_reduced_continuation.png"
    pdf = OUT_DIR / "exp1_reduced_continuation.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)

    with (OUT_DIR / "exp1_reduced_continuation.json").open("w") as f:
        json.dump(output, f, indent=2)
    return png


def plot_exp1_local_reduced_continuation() -> Path:
    """Plot actual reduced roots in the local theorem regime near det(H)=0."""
    spec = exp1_spec()
    t_star = float(np.sqrt(0.03))
    local_t = np.linspace(t_star + 1e-3, np.sqrt(0.03 + 0.04), 80)
    spectrum_styles = (
        {"lw": 2.6, "alpha": 1.0},
        {"lw": 3.8, "alpha": 0.72},
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    output: list[dict] = []

    for eigvals, label, style in zip(spec.spectra, spec.spectrum_labels, spectrum_styles):
        v = make_v(eigvals)
        eigvals_v, eigvecs_v = np.linalg.eigh(v)
        idx = int(np.argmax(eigvals_v))
        lam = float(eigvals_v[idx])
        embed_vec = eigvecs_v[:, idx]
        bif_h11, bif_h22 = spec.bif_h_for_spectrum(lam)
        v_proj = anti_phase_direction(bif_h11, bif_h22, embed_vec=embed_vec)

        rows: list[dict] = []
        for sign in (1.0, -1.0):
            branch = trace_restricted_branch_by_parameter(lam, sign, local_t)
            if not branch:
                continue

            mu_vals = []
            amp_vals = []
            for t, ab in branch:
                h11_val, h22_val = spec.make_h(t)
                point = anti_phase_state(ab[0], ab[1], embed_vec)
                mu = det_h(h11_val, h22_val)
                amp = float(np.dot(point, v_proj))
                mu_vals.append(mu)
                amp_vals.append(amp)
                rows.append(
                    {
                        "t": t,
                        "mu": mu,
                        "a": float(ab[0]),
                        "b": float(ab[1]),
                        "amplitude": amp,
                        "lambda_mode": lam,
                        "label": label,
                    }
                )

            order = np.argsort(mu_vals)
            ax.plot(
                np.asarray(mu_vals)[order],
                np.asarray(amp_vals)[order],
                color=PLOT_COLORS["unstable"],
                ls="--",
                lw=style["lw"],
                alpha=style["alpha"],
                label=f"{label} unstable local branch" if sign > 0 else "_nolegend_",
            )

        mu_axis = np.linspace(-0.04, 0.03, 120)
        stable_mu = mu_axis[mu_axis >= 0.0]
        unstable_mu = mu_axis[mu_axis < 0.0]
        ax.plot(
            stable_mu,
            np.zeros_like(stable_mu),
            color=PLOT_COLORS["stable"],
            lw=style["lw"],
            alpha=style["alpha"],
            label=f"{label} stable origin",
        )
        ax.plot(
            unstable_mu,
            np.zeros_like(unstable_mu),
            color=PLOT_COLORS["unstable"],
            ls="--",
            lw=style["lw"],
            alpha=style["alpha"],
            label=f"{label} unstable origin",
        )
        output.append({"label": label, "lambda_mode": lam, "rows": rows})

    ax.axvline(0.0, color="black", lw=1.4, ls=":", label=r"theory $\det(H)=0$")
    ax.axhline(0.0, color="0.55", lw=0.9)
    ax.set_xlim(-0.04, 0.03)
    ax.set_xlabel(r"$\det(H)$")
    ax.set_ylabel(r"local anti-phase amplitude $\langle X^*, v_c\rangle$")
    ax.set_title(r"Experiment 1: local anti-phase bifurcation")
    ax.text(
        0.02,
        0.98,
        "Actual reduced roots near the origin; this is the local theorem regime",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    png = OUT_DIR / "exp1_local_reduced_continuation.png"
    pdf = OUT_DIR / "exp1_local_reduced_continuation.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)

    with (OUT_DIR / "exp1_local_reduced_continuation.json").open("w") as f:
        json.dump(output, f, indent=2)
    return png


def estimate_frequency(t: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    start = len(t) // 2
    t_tail = t[start:]
    y_tail = y[start:] - np.mean(y[start:])
    peaks, _ = find_peaks(y_tail, prominence=max(1e-10, 0.08 * np.std(y_tail)))
    if len(peaks) >= 3:
        periods = np.diff(t_tail[peaks])
        period = float(np.median(periods))
        return 2.0 * np.pi / period, period

    crossings = np.where(np.diff(np.signbit(y_tail)))[0]
    if len(crossings) >= 4:
        half_periods = np.diff(t_tail[crossings])
        period = float(2.0 * np.median(half_periods))
        return 2.0 * np.pi / period, period
    return None, None


def plot_time_series(
    name: str,
    h11: float,
    h22: float,
    eigvals: tuple[float, ...],
    omega_theory: float | None,
    note: str,
    h12_value: float = h12,
    h21_value: float = h21,
) -> dict:
    v = make_v(eigvals)
    x0 = 0.01 * RNG.standard_normal(N)
    sol = solve_ivp(
        lambda t, x: rhs(t, x, h11, h22, v, h12_value, h21_value),
        (0.0, 300.0),
        x0,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        max_step=0.1,
    )
    if not sol.success:
        raise RuntimeError(f"time-series integration failed for {name}: {sol.message}")
    t = sol.t
    y = sol.y[0]
    omega_sim, period = estimate_frequency(t, y)

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.plot(t, y, color="#1f77b4", lw=2.0)
    ax.set_xlabel("time")
    ax.set_ylabel(r"$X_1^{(1)}[0]$")
    ax.set_title(name)
    ax.grid(True, alpha=0.25)

    theory_text = "not real" if omega_theory is None else f"{omega_theory:.4f}"
    sim_text = "not detected" if omega_sim is None else f"{omega_sim:.4f}"
    ax.text(
        0.98,
        0.95,
        f"omega_sim = {sim_text}\nomega* = {theory_text}\n{note}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "0.75"},
    )
    fig.tight_layout()

    safe_name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    png = OUT_DIR / f"{safe_name}_timeseries.png"
    pdf = OUT_DIR / f"{safe_name}_timeseries.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)

    return {
        "plot": str(png),
        "h11": h11,
        "h22": h22,
        "omega_sim": omega_sim,
        "period": period,
        "omega_theory": omega_theory,
        "note": note,
        "h12": h12_value,
        "h21": h21_value,
    }


def exp1_spec() -> SweepSpec:
    t_max = np.sqrt(0.53)
    # det(H)=0 has two roots in t. Use one branch (t >= 0) for the projected
    # diagram; collapsing both signs onto det(H) mixes two different null
    # directions at the same horizontal coordinate.
    t_values = np.linspace(t_max, 0.0, 41)
    return SweepSpec(
        name="exp1",
        xlabel=r"$\det(H)$",
        title=r"Experiment 1: static bifurcation at $\det(H)=0$",
        spectra=((-1, -2, -3, -4, -5), (-0.5, -1, -2, -3, -4)),
        spectrum_labels=(r"$\Lambda=(-1,-2,-3,-4,-5)$", r"$\Lambda=(-0.5,-1,-2,-3,-4)$"),
        bifurcation_axis="detH",
        parameter_values=t_values,
        make_h=lambda t: (0.7 + t, 0.7 - t),
        make_mu=lambda h11, h22, lm: det_h(h11, h22),
        bif_h_for_spectrum=lambda lm: (0.7 + np.sqrt(0.03), 0.7 - np.sqrt(0.03)),
        mode="anti_phase",
    )


def exp2_spec() -> SweepSpec:
    s_values = np.concatenate([np.linspace(-0.8, -0.47, 22), np.linspace(0.5, 0.8, 20)])
    return SweepSpec(
        name="exp2",
        xlabel=r"$\mathrm{tr}(H)$",
        title=r"Experiment 2: Hopf check at $\mathrm{tr}(H)=0$",
        spectra=((-1, -2, -3, -4, -5), (-0.5, -1, -2, -3, -4)),
        spectrum_labels=(r"$\Lambda=(-1,-2,-3,-4,-5)$", r"$\Lambda=(-0.5,-1,-2,-3,-4)$"),
        bifurcation_axis="trH",
        parameter_values=s_values,
        make_h=lambda s: (1.0 + s + 0.4, 1.0 + s - 0.4),
        make_mu=lambda h11, h22, lm: tr_h(h11, h22),
        bif_h_for_spectrum=lambda lm: (1.4, 0.6),
        annotation=r"With fixed $h_{21}=0.2$, $\det(H)|_{\mathrm{tr}=0}=-0.22$; the plotted windows keep $\det(H)>0$ but do not cross $0$.",
    )


def exp3_spec() -> SweepSpec:
    t_values = np.linspace(-0.75, 1.2, 45)
    h11_bif, h22_bif = cd_bif_h(3.0)
    det_at_lam3_root = det_h(h11_bif, h22_bif)
    return SweepSpec(
        name="exp3",
        xlabel=r"$\widetilde{C}_d$",
        title=r"Experiment 3: attention static bifurcation at $\widetilde{C}_d=0$",
        spectra=((3, 1, -1, -2, -3), (5, 1, -1, -2, -3)),
        spectrum_labels=(r"$\lambda_{\max}=3$", r"$\lambda_{\max}=5$"),
        bifurcation_axis="Cd",
        parameter_values=t_values,
        make_h=lambda t: (0.7 + t, 0.7 - t),
        make_mu=lambda h11, h22, lm: c_d(h11, h22, lm),
        bif_h_for_spectrum=lambda lm: cd_bif_h(lm),
        annotation=fr"Fixed $h_{{21}}=0.2$: no $\widetilde C_d=0$ crossing on this path; closest $\det(H)$ ≈ {det_at_lam3_root:.4g}.",
    )


def cd_bif_h(lambda_max: float, h21_value: float = h21) -> tuple[float, float]:
    fun = lambda t: c_d(0.7 + t, 0.7 - t, lambda_max, h12, h21_value)
    grid = np.linspace(-1.5, 1.5, 601)
    vals = np.array([fun(t) for t in grid])
    sign_changes = np.where(np.signbit(vals[:-1]) != np.signbit(vals[1:]))[0]
    if len(sign_changes) == 0:
        root_t = float(grid[int(np.argmin(np.abs(vals)))])
        return 0.7 + root_t, 0.7 - root_t
    idx = int(sign_changes[0])
    root_t = brentq(fun, grid[idx], grid[idx + 1])
    return 0.7 + root_t, 0.7 - root_t


def exp4_spec() -> SweepSpec:
    s_values = np.linspace(-1.5, -0.6, 41)
    return SweepSpec(
        name="exp4",
        xlabel=r"$\widetilde{B}_d$",
        title=r"Experiment 4: attention real-eigenvalue bifurcation at $\widetilde{B}_d=0$",
        spectra=((3, 1, -1, -2, -3), (2, 1, -1, -2, -3)),
        spectrum_labels=(r"$\lambda_{\max}=3$", r"$\lambda_{\max}=2$"),
        bifurcation_axis="Bd",
        parameter_values=s_values,
        make_h=lambda s: (1.0 + s + 0.5, 1.0 + s - 0.5),
        make_mu=lambda h11, h22, lm: b_d(h11, h22, lm),
        bif_h_for_spectrum=lambda lm: (1.0 - 0.34 * lm + 0.5, 1.0 - 0.34 * lm - 0.5),
        annotation=r"Static/saddle bulk-mode crossing; no oscillatory time series is expected.",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "parameters": {
            "d": d,
            "L": L,
            "alpha1": alpha1,
            "alpha2": alpha2,
            "beta1": beta1,
            "beta2": beta2,
            "h12": h12,
            "h21": h21,
            "W": "0.1 * I_5",
            "Q_seed": 42,
        },
        "plots": {},
        "notes": [],
        "time_series": [],
    }

    for spec in (exp1_spec(), exp2_spec(), exp3_spec(), exp4_spec()):
        print(f"\n=== {spec.title} ===")
        results, notes = run_sweep(spec)
        plot_path = plot_sweep(spec, results)
        primary_plot_path = plot_primary_branch(spec, results)
        max_abs_plot_path = plot_max_abs_amplitude(spec, results)
        summary["plots"][spec.name] = str(plot_path)
        summary["plots"][f"{spec.name}_primary_branch"] = str(primary_plot_path)
        summary["plots"][f"{spec.name}_max_abs_amplitude"] = str(max_abs_plot_path)
        summary["notes"].extend(notes)

        with (OUT_DIR / f"{spec.name}_fixed_points.json").open("w") as f:
            json.dump(results, f, indent=2)

    restricted_exp1_path, _ = run_exp1_restricted_antiphase()
    reduced_exp1_path = plot_exp1_reduced_continuation()
    local_reduced_exp1_path = plot_exp1_local_reduced_continuation()
    summary["plots"]["exp1_restricted_antiphase"] = str(restricted_exp1_path)
    summary["plots"]["exp1_reduced_continuation"] = str(reduced_exp1_path)
    summary["plots"]["exp1_local_reduced_continuation"] = str(local_reduced_exp1_path)

    # Exp. 2 diagnostic. With the fixed global signs in the revised spec,
    # det(H) at tr(H)=0 is negative, so the formal Hopf frequency is not real.
    omega_exp2 = None
    det_exp2_at_zero = det_h(1.4, 0.6)
    if det_exp2_at_zero > 0.0:
        omega_exp2 = float(np.sqrt(det_exp2_at_zero))
    summary["time_series"].append(
        plot_time_series(
            "Exp2: just past tr(H)=0",
            h11=1.0 + 0.05 + 0.4,
            h22=1.0 + 0.05 - 0.4,
            eigvals=(-1, -2, -3, -4, -5),
            omega_theory=omega_exp2,
            note=f"det(H) at threshold = {det_exp2_at_zero:.4f}",
        )
    )

    exp3_lam3_h = cd_bif_h(3.0)
    exp3_lam5_h = cd_bif_h(5.0)
    exp4_lam3_h = (1.0 - 1.02 + 0.5, 1.0 - 1.02 - 0.5)
    exp4_lam2_h = (1.0 - 0.68 + 0.5, 1.0 - 0.68 - 0.5)
    consistency = {
        "exp2_detH_at_trH_zero": det_exp2_at_zero,
        "exp3_detH_at_closest_Cd_lambda3": det_h(*exp3_lam3_h),
        "exp3_detH_at_closest_Cd_lambda5": det_h(*exp3_lam5_h),
        "exp4_Cd_at_Bd_zero_lambda3": c_d(*exp4_lam3_h, 3.0),
        "exp4_Cd_at_Bd_zero_lambda2": c_d(*exp4_lam2_h, 2.0),
    }
    summary["consistency_checks"] = consistency

    note_lines = [
        "Two-stream bifurcation simulation summary",
        "",
        "Generated files:",
        *(f"- {name}: {path}" for name, path in summary["plots"].items()),
        *(f"- time series: {item['plot']}" for item in summary["time_series"]),
        "",
        "Consistency checks:",
        *(f"- {key}: {value:.8g}" for key, value in consistency.items()),
        "",
        "Numerical notes:",
        "- Fixed points were obtained with scipy.optimize.root using cold starts only at the first parameter value, then continuation from tracked branches.",
        "- Exp. 1 uses deterministic anti-phase token critical seeds/projection so the negative-spectrum overlays track the same decoupled branch.",
        "- exp1_restricted_antiphase.png solves the exact two-amplitude anti-phase invariant subspace for the clean theorem diagnostic.",
        "- exp1_reduced_continuation.png traces actual roots of the 2D anti-phase reduced system from the bifurcation outward.",
        "- exp1_local_reduced_continuation.png restricts that reduced-root plot to a small neighborhood of det(H)=0, where the local theorem applies most directly.",
        "- Stability was classified with a central finite-difference Jacobian using eps=1e-6.",
        "- Attention axes use the corrected linearization of the implemented + beta_i V^T attention RHS.",
        "- With fixed h21=+0.2, Exp. 2 has det(H)<0 at tr(H)=0; the requested Hopf frequency is not real.",
        "- With fixed h21=+0.2 and the Exp. 3 path, corrected Cd does not cross zero for lambda_max in {3, 5}.",
        "- Exp. 4 is treated as a real-eigenvalue static/saddle crossing; no Exp. 4 time series is generated.",
    ]
    (OUT_DIR / "summary.txt").write_text("\n".join(note_lines) + "\n")
    with (OUT_DIR / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote results to {OUT_DIR}")


if __name__ == "__main__":
    main()
