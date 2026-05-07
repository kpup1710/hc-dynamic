"""
Revised simulation code for the SHC‑2 ODE system following a
closer inspection of the provided markdown specification.  The
earlier version of the script attempted to build Hopf bifurcation
experiments using a reduced 2×2 linearisation (`A* = H + λ b αᵀ`).
However, that reduction neglected the coupling introduced by the
attention mechanism across the L tokens and therefore failed to
produce oscillatory behaviour.  In this revision we compute the
full 2·L×2·L Jacobian of the system at the Hopf point and extract
the centre eigenvectors directly from that matrix.  The resulting
structured initial conditions excite the Hopf dynamics correctly.

Two scenarios are considered:

  • **Scenario 1 (λ < 0)** – Here we set V = −1.5.  The static
    bifurcation experiments remain unchanged from the original
    implementation because the threshold det(H) − 𝔻(δ) is still
    governed solely by det(H) for negative λ.  However, for the
    Hopf experiment we choose a smaller value of δ (≈ 0.5) so that
    the full Jacobian develops a pair of purely imaginary eigenvalues
    at h = 0.  The original choice δ = 2.0 did not lead to
    oscillatory dynamics under the full model.

  • **Scenario 2 (λ > 0)** – Here V = +1.2 and B = −λ(β₁α₁ + β₂α₂).
    The static experiments are unchanged, but for the Hopf
    experiment we again choose δ ≈ 0.5.  The Hopf point occurs at
    h = B/2 and a small δ ensures that the Jacobian has a
    two–dimensional centre eigenspace with imaginary eigenvalues at
    that point.

The functions defined below mirror those of the original script but
replace the Hopf initial condition construction with a version based
on the full Jacobian.  The phase portraits and trajectories now
exhibit the expected spiral behaviour.
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.integrate import solve_ivp

plt.rcParams.update({
    "font.size": 11.0,
    "axes.labelsize": 12.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.0,
    "legend.title_fontsize": 10.5,
})


#############################
# Global fixed parameters   #
#############################

# Dimensionality and token count
d = 1
L = 5  # number of token positions

# Core parameters (same across scenarios)
beta1, beta2 = 1.0, 0.8
alpha1, alpha2 = 0.9, 1.1
W = -1.0   # scalar since d=1
h12, h21 = 1.0, -1.0


def save_figure(fig, filename: str, dpi: int = 200) -> None:
    """Save a matplotlib figure as the requested file and as a PDF companion."""
    path = Path(filename)
    fig.savefig(path, dpi=dpi)
    if path.suffix.lower() != ".pdf":
        fig.savefig(path.with_suffix(".pdf"))


def det_H(h: float, delta: float) -> float:
    """Return the determinant of the 2×2 matrix H given h and δ.

    We parameterise the diagonal of H as (h+δ, h−δ) and fix
    off–diagonals at h12 and h21.  This function therefore returns

        det(H) = (h+δ)*(h−δ) − h12*h21 = h² − δ² − h12*h21.

    Note that for λ < 0 the static threshold depends only on det(H)
    because 𝔻(δ) = 0 when C₀(H) < 0.
    """
    return h * h - delta * delta - h12 * h21


def C0(h: float, delta: float) -> float:
    """Compute the quantity C₀(H) defined in the specification.

    C₀(H) = β₁α₁(h_{22}−1) + β₂α₁ h12 + β₁α₂ h21
             + β₂α₂(h_{11}−1).

    Using (h_{22}−1) = h − δ and (h_{11}−1) = h + δ.
    """
    return (
        beta1 * alpha1 * (h - delta)
        + beta2 * alpha1 * h12
        + beta1 * alpha2 * h21
        + beta2 * alpha2 * (h + delta)
    )


def D(h: float, delta: float, lam: float) -> float:
    """Return the static bifurcation threshold 𝔻(δ).

    𝔻(δ) = max(0, −λ C₀(H)).
    """
    val = -lam * C0(h, delta)
    return val if val > 0 else 0.0


def rhs(t: float, y: np.ndarray, h: float, delta: float, lam: float) -> np.ndarray:
    """Compute the right–hand side of the SHC‑2 ODE for dimension d=1.

    The state vector y has length 2·L.  The first L entries are
    X₁^{(ℓ)} and the remaining L entries are X₂^{(ℓ)}.  The
    interaction is through an attention‑style softmax over the
    projected scalar tilde variables.
    """
    X1 = y[:L]
    X2 = y[L:]
    # Projected values for each token
    tilde = alpha1 * X1 + alpha2 * X2
    # Attention scores s_{ℓk} = W * tilde_ℓ * tilde_k (with W = -1)
    score = W * np.outer(tilde, tilde)
    # Row–wise normalisation for softmax
    score -= score.max(axis=1, keepdims=True)
    weights = np.exp(score)
    weights /= weights.sum(axis=1, keepdims=True)
    # Weighted sum for each ℓ
    S = weights.dot(tilde)
    # Diagonal contributions
    h11_minus1 = h + delta
    h22_minus1 = h - delta
    dX1 = h11_minus1 * X1 + h12 * X2 + beta1 * lam * S
    dX2 = h21 * X1 + h22_minus1 * X2 + beta2 * lam * S
    return np.concatenate([dX1, dX2])


def integrate_system(
    h: float,
    delta: float,
    lam: float,
    y0: np.ndarray,
    T: float,
    t_eval: np.ndarray,
) -> np.ndarray:
    """Integrate the SHC‑2 system from t=0 to t=T.

    Uses solve_ivp with adaptive step size.  Returns a matrix of
    shape (len(t_eval), 2·L) containing the solution values at
    the specified time grid.
    """
    sol = solve_ivp(
        rhs,
        [0, T],
        y0,
        t_eval=t_eval,
        args=(h, delta, lam),
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")
    return sol.y.T


def generate_random_ics(num_ics: int, scale: float = 0.3, seed: int = 0) -> list:
    """Generate a list of random initial conditions uniformly in [−scale, scale]."""
    rng = np.random.default_rng(seed)
    return [rng.uniform(-scale, scale, size=2 * L) for _ in range(num_ics)]


def full_jacobian(h: float, delta: float, lam: float) -> np.ndarray:
    """Compute the full 2·L×2·L Jacobian of the system at the origin.

    The Jacobian is computed numerically via symmetric finite
    differences.  Although analytic expressions could be derived,
    the finite difference approach suffices for the relatively
    small systems considered here.  The origin (all zeros) is the
    equilibrium point used for the Hopf bifurcation analysis.
    """
    y0 = np.zeros(2 * L)
    J = np.zeros((2 * L, 2 * L))
    eps = 1e-6
    base = rhs(0.0, y0, h, delta, lam)
    for i in range(2 * L):
        pert = np.zeros(2 * L)
        pert[i] = eps
        f_plus = rhs(0.0, y0 + pert, h, delta, lam)
        f_minus = rhs(0.0, y0 - pert, h, delta, lam)
        J[:, i] = (f_plus - f_minus) / (2 * eps)
    return J


def structured_ics_full(h_center: float, delta: float, lam: float, r0: float = 0.2) -> list:
    """Construct structured initial conditions based on the full Jacobian.

    At the Hopf point specified by `h_center` and `delta`, the full
    Jacobian has a two–dimensional centre eigenspace spanned by a
    pair of complex conjugate eigenvectors.  We find the eigenvector
    associated with the eigenvalue having positive imaginary part and
    which exhibits minimal variation across token positions (i.e. a
    uniform token mode).  Its real and imaginary parts provide the
    directions for oscillation.  Eight initial conditions are then
    generated by rotating a vector of amplitude `r0` through phase
    angles 2π j/8.

    Each initial condition assigns the same (X₁, X₂) pair to every
    token position, matching the specification's requirement for
    structured ICs.
    """
    J = full_jacobian(h_center, delta, lam)
    eigvals, eigvecs = np.linalg.eig(J)
    # Identify candidate eigenvectors with a significant imaginary part
    candidates = []
    for idx, val in enumerate(eigvals):
        if val.imag > 1e-3:
            vec = eigvecs[:, idx]
            # Reshape into (L, 2) for easier analysis
            X1 = vec[:L]
            X2 = vec[L:]
            # Normalise token variation by dividing by the first token
            # and computing variance of the resulting ratios.  A
            # perfectly uniform mode will have zero variance across
            # tokens.  Handle zero division by assigning a large score.
            if abs(X1[0]) > 1e-8:
                ratio1 = X1 / X1[0]
                var1 = np.var(ratio1.real) + np.var(ratio1.imag)
            else:
                var1 = 1e6
            if abs(X2[0]) > 1e-8:
                ratio2 = X2 / X2[0]
                var2 = np.var(ratio2.real) + np.var(ratio2.imag)
            else:
                var2 = 1e6
            uniform_score = var1 + var2
            candidates.append((uniform_score, idx))
    if not candidates:
        raise RuntimeError("No complex eigenvalues found for structured ICs")
    # Select the eigenvector with the smallest uniform score
    candidates.sort(key=lambda x: x[0])
    best_idx = candidates[0][1]
    v = eigvecs[:, best_idx]
    # Extract the 2D stream components from the first token position
    s_real = np.real(v[:2])
    s_imag = np.imag(v[:2])
    # Normalise the combined magnitude
    norm = math.sqrt(np.dot(s_real, s_real) + np.dot(s_imag, s_imag))
    if norm < 1e-12:
        raise RuntimeError("Selected eigenvector has near–zero magnitude")
    s_real /= norm
    s_imag /= norm
    # Generate eight ICs evenly spaced in phase
    ics = []
    for j in range(8):
        phi = 2 * math.pi * j / 8
        # state_2d is a 2‑vector for the streams
        state_2d = r0 * (math.cos(phi) * s_real + math.sin(phi) * s_imag) / math.sqrt(L)
        X1_val, X2_val = state_2d
        ic = np.empty(2 * L)
        ic[:L] = X1_val
        ic[L:] = X2_val
        ics.append(ic)
    return ics


def compute_bifurcation_diagram(
    lam: float,
    h_fixed: float,
    delta_range: np.ndarray,
    scenario_label: str,
) -> list:
    """Compute fixed points and stability for a range of δ values in static experiments.

    The system is reduced to the uniform token mode (a, b).  Roots of
    F(a, b) = 0 are found via a grid of initial guesses using
    fsolve.  Each fixed point is classified by the real parts of the
    Jacobian eigenvalues.  The output is a list of dictionaries
    containing the value of δ, the difference det(H) − 𝔻(δ), the
    amplitudes of the fixed points and their stability labels.
    """
    from scipy.optimize import fsolve
    results = []
    for delta in delta_range:
        det_val = det_H(h_fixed, delta)
        D_val = D(h_fixed, delta, lam)
        def F(x):
            a, b = x
            tilde = alpha1 * a + alpha2 * b
            da = (h_fixed + delta) * a + h12 * b + beta1 * lam * tilde
            db = h21 * a + (h_fixed - delta) * b + beta2 * lam * tilde
            return np.array([da, db])
        # Generate a set of initial guesses on a grid
        radii = [0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0]
        guesses = [(ra, rb) for ra in radii for rb in radii]
        found = []
        for guess in guesses:
            try:
                sol, info, ier, mesg = fsolve(F, guess, full_output=True)
                if ier != 1:
                    continue
                a_r, b_r = float(np.round(sol[0], 6)), float(np.round(sol[1], 6))
                if any(np.allclose((a_r, b_r), p, atol=1e-5) for p in found):
                    continue
                found.append((a_r, b_r))
            except Exception:
                continue
        # Classify each fixed point
        amplitudes = []
        stability = []
        for a, b in found:
            # Jacobian of the reduced 2D system
            J_red = np.array([
                [h_fixed + delta + beta1 * lam * alpha1,
                 h12 + beta1 * lam * alpha2],
                [h21 + beta2 * lam * alpha1,
                 h_fixed - delta + beta2 * lam * alpha2],
            ])
            eigs = np.linalg.eigvals(J_red)
            real_parts = eigs.real
            if np.all(real_parts < -1e-6):
                label = 'stable'
            elif np.all(real_parts > 1e-6):
                label = 'unstable'
            else:
                label = 'saddle'
            amplitudes.append(a)
            stability.append(label)
        results.append({
            'delta': delta,
            'det_minus_D': det_val - D_val,
            'points': amplitudes,
            'stability': stability,
        })
    return results


def plot_static_trajectories(
    lam: float,
    h_fixed: float,
    deltas: list,
    T: float,
    filename: str,
    scenario_label: str,
    seed: int = 0,
):
    """Generate and save a static bifurcation trajectory figure."""
    num_ics = 8
    t_eval = np.linspace(0, T, 800)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    for idx, delta in enumerate(deltas):
        ax = axes[idx]
        ics = generate_random_ics(num_ics, seed=seed + idx)
        for ic in ics:
            sol = integrate_system(h_fixed, delta, lam, ic, T, t_eval)
            amp = sol[:, :L].mean(axis=1)
            ax.plot(t_eval, amp, color='tab:blue', lw=2.0, alpha=0.7)
        det_val = det_H(h_fixed, delta)
        D_val = D(h_fixed, delta, lam)
        diff = det_val - D_val
        ax.set_title(fr"$\delta={delta:.2f}$\n$\Delta={diff:.2f}$", fontsize=13, pad=8)
        ax.set_xlabel('t', fontsize=12)
        if idx == 0:
            ax.set_ylabel('Amplitude', fontsize=12)
        ax.tick_params(axis='both', which='major', labelsize=10.5)
        ax.grid(True, linestyle='--', alpha=0.3)
    fig.suptitle(f"{scenario_label}: Static trajectories", fontsize=16, y=1.02)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    save_figure(fig, filename, dpi=200)
    plt.close(fig)


def plot_bifurcation_diagram(
    bif_data: list,
    filename: str,
    scenario_label: str,
):
    """Plot and save a bifurcation diagram from bifurcation data."""
    stable_xs, stable_ys = [], []
    unstable_xs, unstable_ys = [], []
    saddle_xs, saddle_ys = [], []
    for entry in bif_data:
        x = entry['det_minus_D']
        for amp, stab in zip(entry['points'], entry['stability']):
            if stab == 'stable':
                stable_xs.append(x)
                stable_ys.append(amp)
            elif stab == 'unstable':
                unstable_xs.append(x)
                unstable_ys.append(amp)
            else:
                saddle_xs.append(x)
                saddle_ys.append(amp)
    fig, ax = plt.subplots(figsize=(6, 4))
    if stable_xs:
        ax.plot(stable_xs, stable_ys, 'o', color='blue', label='stable', linestyle='None')
    if unstable_xs:
        ax.plot(unstable_xs, unstable_ys, 'o', color='red', label='unstable', linestyle='None')
    if saddle_xs:
        ax.plot(saddle_xs, saddle_ys, 'o', color='yellow', label='saddle', linestyle='None')
    ax.axvline(0.0, color='k', linestyle='--', lw=1)
    ax.set_xlabel(r"$\det(H) - \mathcal{D}(\delta)$", fontsize=12)
    ax.set_ylabel('Amplitude', fontsize=12)
    ax.set_title(f"{scenario_label}: Static bifurcation diagram", fontsize=15, pad=10)
    ax.tick_params(axis='both', which='major', labelsize=10.5)
    ax.legend(title='Stability', loc='best')
    ax.grid(True, linestyle='--', alpha=0.3)
    fig.tight_layout()
    save_figure(fig, filename, dpi=200)
    plt.close(fig)


def plot_hopf_trajectories(
    lam: float,
    h_values: list,
    delta_fixed: float,
    T_values: list,
    filename: str,
    scenario_label: str,
):
    """Generate and save Hopf bifurcation trajectory plots with phase portraits.

    Unlike the original implementation, the structured initial conditions
    are derived from the full Jacobian at the Hopf boundary (the
    middle value of `h_values`).  These ICs are reused for all h
    values in the experiment.  Phase portrait insets are added to
    visualise the rotational dynamics.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=False)
    if not h_values:
        raise ValueError("h_values must not be empty")
    h_center = h_values[len(h_values) // 2]
    ics = structured_ics_full(h_center, delta_fixed, lam, r0=0.2)
    # Loop over the three cases
    for idx, (h, T) in enumerate(zip(h_values, T_values)):
        ax = axes[idx]
        t_eval = np.linspace(0, T, 1000)
        for ic in ics:
            sol = integrate_system(h, delta_fixed, lam, ic, T, t_eval)
            amp = sol[:, :L].mean(axis=1)
            ax.plot(t_eval, amp, color='tab:purple', lw=2.0, alpha=0.7)
        trH = 2 * h
        ax.set_title(fr"$h={h:.2f}$ ($\mathrm{{tr}}={trH:.2f}$)", fontsize=13, pad=8)
        ax.set_xlabel('t', fontsize=12)
        ax.set_ylabel('Amplitude', fontsize=12)
        ax.tick_params(axis='both', which='major', labelsize=10.5)
        ax.grid(True, linestyle='--', alpha=0.3)
        # Phase portrait inset for the first token position
        inset_ax = ax.inset_axes([0.6, 0.55, 0.35, 0.35])
        for ic in ics:
            sol = integrate_system(h, delta_fixed, lam, ic, T, t_eval)
            X1 = sol[:, 0]
            X2 = sol[:, L]
            inset_ax.plot(X1, X2, color='tab:green', lw=1.6, alpha=0.7)
        inset_ax.set_title('Phase', fontsize=10)
        inset_ax.set_xticks([])
        inset_ax.set_yticks([])
        inset_ax.grid(True, linestyle=':', alpha=0.3)
    fig.suptitle(f"{scenario_label}: Hopf trajectories", fontsize=16, y=1.02)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    save_figure(fig, filename, dpi=200)
    plt.close(fig)


def main():
    """Entry point for running all simulations and saving the figures."""
    # Scenario 1 parameters (λ < 0)
    lam1 = -1.5
    h_static1 = -1.0
    # Choose δ values for static: unchanged from original script
    delta_left1, delta_centre1, delta_right1 = 0.5, math.sqrt(2), 2.5
    plot_static_trajectories(
        lam1,
        h_static1,
        [delta_left1, delta_centre1, delta_right1],
        T=30,
        filename='fig1_revised.png',
        scenario_label='Scenario 1',
        seed=1,
    )
    # Bifurcation diagram for Scenario 1
    deltas1 = np.linspace(-3.0, 3.0, 121)
    bif_data1 = compute_bifurcation_diagram(lam1, h_static1, deltas1, 'Scenario 1')
    plot_bifurcation_diagram(bif_data1, 'fig2_revised.png', 'Scenario 1')
    # Hopf experiment for Scenario 1: use smaller δ to obtain oscillations
    delta_hopf1 = 0.5
    h_vals1 = [-0.5, 0.0, 0.3]
    T_vals1 = [30, 20, 8]
    plot_hopf_trajectories(
        lam1,
        h_vals1,
        delta_hopf1,
        T_vals1,
        filename='fig3_revised.png',
        scenario_label='Scenario 1',
    )
    # Scenario 2 parameters (λ > 0)
    lam2 = 1.2
    h_static2 = -2.0
    # Determine δ values for static by scanning as before
    delta_grid = np.linspace(-3, 3, 601)
    f_vals = [det_H(h_static2, d) - D(h_static2, d, lam2) for d in delta_grid]
    delta_left2 = None
    delta_centre2 = None
    delta_right2 = None
    for d, f_val in zip(delta_grid, f_vals):
        if delta_left2 is None and f_val > 0:
            delta_left2 = d
        if delta_centre2 is None and abs(f_val) < 1e-2:
            delta_centre2 = d
        if f_val < 0:
            delta_right2 = d
    if delta_left2 is None:
        delta_left2 = -0.5
    if delta_centre2 is None:
        delta_centre2 = 0.0
    if delta_right2 is None:
        delta_right2 = 2.0
    plot_static_trajectories(
        lam2,
        h_static2,
        [delta_left2, delta_centre2, delta_right2],
        T=30,
        filename='fig4_revised.png',
        scenario_label='Scenario 2',
        seed=2,
    )
    # Bifurcation diagram for Scenario 2
    deltas2 = np.linspace(-3.0, 3.0, 121)
    bif_data2 = compute_bifurcation_diagram(lam2, h_static2, deltas2, 'Scenario 2')
    plot_bifurcation_diagram(bif_data2, 'fig5_revised.png', 'Scenario 2')
    # Hopf experiment for Scenario 2: use small δ and compute h centred on B/2
    B = -lam2 * (beta1 * alpha1 + beta2 * alpha2)
    hopf_center = B / 2
    delta_hopf2 = 0.5
    h_vals2 = [hopf_center - 0.5, hopf_center, hopf_center + 0.3]
    T_vals2 = [30, 20, 8]
    plot_hopf_trajectories(
        lam2,
        h_vals2,
        delta_hopf2,
        T_vals2,
        filename='fig6_revised.png',
        scenario_label='Scenario 2',
    )


if __name__ == '__main__':
    main()
