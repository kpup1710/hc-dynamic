"""Stacked-token trajectory plot for the two-stream HC system.

Matches the upper-panel style of hc_d5_trajectories.png:
  - each column is one scenario (experiment / parameter choice)
  - upper row: ||X(t)|| = norm of the full stacked state vector, multiple ICs
  - lower row: per-token norms ||x_k(t)||, single IC, one colour per token
  - dashed horizontals mark fixed-point norms (blue=stable, red=unstable)

Usage:
    python plot_stacked_tokens_trajectory.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.special import softmax

# ── global parameters (mirrored from hc_2s_ode_simulation.py) ─────────────
d = 5
L = 5
N = 2 * d * L       # = 50

alpha1 = 0.6
alpha2 = 0.4
beta1  = 0.8
beta2  = 0.5
h12    = 0.3
h21    = 0.2
W      = 0.1 * np.eye(d)

N_IC   = 6           # number of random initial conditions
T_FINAL = 80.0
IC_SCALE = 0.05

RNG     = np.random.default_rng(42)
OUT_DIR = Path("analysis/two_stream_bifurcation")

STAB_COLORS = {"stable": "#1f77b4", "unstable": "#d62728"}


def orthogonal_matrix() -> np.ndarray:
    q, r = np.linalg.qr(RNG.standard_normal((d, d)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


Q = orthogonal_matrix()


def make_v(eigvals: tuple[float, ...]) -> np.ndarray:
    ev = np.asarray(eigvals, dtype=float)
    v = Q @ np.diag(ev) @ Q.T
    return 0.5 * (v + v.T)


def rhs(t: float, x_flat: np.ndarray, h11: float, h22: float, v: np.ndarray) -> np.ndarray:
    del t
    x = x_flat.reshape(L, 2, d)
    x_tilde = alpha1 * x[:, 0, :] + alpha2 * x[:, 1, :]
    logits  = x_tilde @ W @ x_tilde.T
    weights = softmax(logits, axis=1)
    attn    = weights @ x_tilde
    dx = np.zeros_like(x)
    ap = attn @ v.T
    dx[:, 0, :] = (h11 - 1.0) * x[:, 0, :] + h12 * x[:, 1, :] + beta1 * ap
    dx[:, 1, :] = h21          * x[:, 0, :] + (h22 - 1.0) * x[:, 1, :] + beta2 * ap
    return dx.ravel()


def integrate(h11: float, h22: float, v: np.ndarray,
              x0: np.ndarray, T: float = T_FINAL) -> tuple[np.ndarray, np.ndarray]:
    sol = solve_ivp(
        lambda t, x: rhs(t, x, h11, h22, v),
        (0.0, T), x0,
        method="RK45", rtol=1e-8, atol=1e-10, max_step=0.2,
    )
    return sol.t, sol.y  # (T_steps,), (N, T_steps)


def find_fixed_points(h11: float, h22: float, v: np.ndarray) -> list[tuple[np.ndarray, str]]:
    fun = lambda x: rhs(0.0, x, h11, h22, v)

    def jac_max_real(x: np.ndarray) -> float:
        eps = 1e-6
        J = np.zeros((N, N))
        for i in range(N):
            xp, xm = x.copy(), x.copy()
            xp[i] += eps; xm[i] -= eps
            J[:, i] = (fun(xp) - fun(xm)) / (2 * eps)
        return float(np.linalg.eigvals(J).real.max())

    seeds = [np.zeros(N)]
    for scale in (0.05, 0.5, 2.0, 5.0):
        for _ in range(4):
            seeds.append(scale * RNG.standard_normal(N))

    fps: list[tuple[np.ndarray, str]] = []
    seen_norms: list[float] = []
    for seed in seeds:
        sol = root(fun, seed, method="hybr", options={"xtol": 1e-10, "maxfev": 3000})
        if not sol.success:
            continue
        res = float(np.linalg.norm(fun(sol.x)))
        if res > 1e-8 or np.linalg.norm(sol.x) > 150:
            continue
        n = float(np.linalg.norm(sol.x))
        if any(abs(n - sn) < 1e-3 for sn in seen_norms):
            continue
        seen_norms.append(n)
        stab = "stable" if jac_max_real(sol.x) < -1e-7 else "unstable"
        fps.append((sol.x.copy(), stab))

    return fps


def plot_scenarios(scenarios: list[dict], out_path: Path) -> None:
    n_cols = len(scenarios)
    ic_list = [IC_SCALE * RNG.standard_normal(N) for _ in range(N_IC)]

    fig, axes = plt.subplots(1, n_cols, figsize=(5.5 * n_cols, 4.5), constrained_layout=True)
    if n_cols == 1:
        axes = axes[np.newaxis]
    axes = axes[np.newaxis, :]  # shape (1, n_cols) for uniform indexing

    fig.suptitle(
        r"Two-stream HC – stacked token trajectories  $\|X(t)\|$",
        fontweight="bold", fontsize=11,
    )

    for col, sc in enumerate(scenarios):
        v   = make_v(sc["eigvals"])
        h11 = sc["h11"]
        h22 = sc["h22"]

        print(f"  Finding fixed points for {sc['name']} ...")
        fps = find_fixed_points(h11, h22, v)

        # ── upper row: ||X(t)|| for multiple ICs ──────────────────────────
        ax = axes[0, col]
        ax.set_title(sc["title"], fontsize=8)
        for ic_idx, ic in enumerate(ic_list):
            t, y = integrate(h11, h22, v, ic)
            norm = np.linalg.norm(np.nan_to_num(y), axis=0)
            ax.plot(t, norm,
                    color=sc.get("color", "#1f77b4"),
                    lw=3.6 if ic_idx == 0 else 1.4,
                    alpha=0.9 if ic_idx == 0 else 0.35)

        plotted_norms: list[tuple[str, float]] = []
        for xstar, stab in fps:
            n = float(np.linalg.norm(xstar))
            if any(s == stab and abs(n - pn) < 0.1 for s, pn in plotted_norms):
                continue
            plotted_norms.append((stab, n))
            lw    = 1.6 if stab == "stable" else 0.8
            alpha = 0.9 if stab == "stable" else 0.35
            ax.axhline(n, color=STAB_COLORS[stab], ls="--", lw=lw, alpha=alpha)

        ax.set_xlabel("$t$")
        ax.set_ylabel(r"$\|X(t)\|$")
        ax.set_xlim(0.0, T_FINAL)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.25)


    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_path.with_suffix('.png')}")


def main() -> None:
    scenarios = [
        {
            "name":    "exp1_before_bif",
            "h11":     0.7 + 0.10,
            "h22":     0.7 - 0.10,
            "eigvals": (-1.0, -2.0, -3.0, -4.0, -5.0),
            "color":   "#2ca02c",
            "title":   r"Exp 1 – neg $\Lambda$, before bif" "\n"
                       r"$\det(H)>0$  $(h_{11}=0.80,\ h_{22}=0.60)$",
        },
        {
            "name":    "exp1_past_bif",
            "h11":     0.7 + 0.45,
            "h22":     0.7 - 0.45,
            "eigvals": (-1.0, -2.0, -3.0, -4.0, -5.0),
            "color":   "#1f77b4",
            "title":   r"Exp 1 – neg $\Lambda$, past bif" "\n"
                       r"$\det(H)<0$  $(h_{11}=1.15,\ h_{22}=0.25)$",
        },
        {
            "name":    "exp2_hopf",
            "h11":     1.0 + 0.08 + 0.4,
            "h22":     1.0 + 0.08 - 0.4,
            "eigvals": (-1.0, -2.0, -3.0, -4.0, -5.0),
            "color":   "#ff7f0e",
            "title":   r"Exp 2 – just past $\mathrm{tr}(H)=0$" "\n"
                       r"$(h_{11}=1.48,\ h_{22}=0.68)$",
        },
        {
            "name":    "exp3_pos_lam",
            "h11":     0.7 + 0.3,
            "h22":     0.7 - 0.3,
            "eigvals": (3.0, 1.0, -1.0, -2.0, -3.0),
            "color":   "#9467bd",
            "title":   r"Exp 3 – pos $\lambda_{\max}=3$" "\n"
                       r"$(h_{11}=1.00,\ h_{22}=0.40)$",
        },
    ]

    print("Building stacked-token trajectory plot ...")
    plot_scenarios(scenarios, OUT_DIR / "stacked_tokens_trajectory")


if __name__ == "__main__":
    main()
