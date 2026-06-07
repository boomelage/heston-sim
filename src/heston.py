"""Exact-variance simulation of the Heston (1993) model.

Implements the semi-analytical scheme from ``heston.tex``: the CIR variance is
sampled exactly from its non-central chi-squared transition law, the integrated
variance is approximated by the trapezoidal rule, and the log-price is updated
in closed form (eq. log-price-update-solution).
"""

import numpy as np


def simulate_heston(
    S0, v0, r, kappa, theta, eta, rho, T, n_steps, n_paths, rng=None
):
    """Simulate Heston log-price and variance paths.

    Parameters
    ----------
    S0, v0 : float
        Initial spot price and variance.
    r : float
        Risk-free rate.
    kappa, theta, eta : float
        CIR mean-reversion speed, long-run variance, vol-of-vol.
    rho : float
        Correlation between the two Brownian drivers, in (-1, 1).
    T : float
        Time horizon.
    n_steps, n_paths : int
        Number of time steps and Monte Carlo paths.
    rng : numpy.random.Generator, optional
        Source of randomness (defaults to ``np.random.default_rng()``).

    Returns
    -------
    t : ndarray, shape (n_steps + 1,)
        Time grid.
    S : ndarray, shape (n_paths, n_steps + 1)
        Simulated spot prices.
    v : ndarray, shape (n_paths, n_steps + 1)
        Simulated variances.
    """
    if rng is None:
        rng = np.random.default_rng()

    dt = T / n_steps

    # CIR transition-law constants (eq. cir_dist), independent of the path.
    c = 4.0 * kappa / (eta**2 * (1.0 - np.exp(-kappa * dt)))
    d = 4.0 * kappa * theta / eta**2          # degrees of freedom
    decay = np.exp(-kappa * dt)

    t = np.linspace(0.0, T, n_steps + 1)
    v = np.empty((n_paths, n_steps + 1))
    X = np.empty((n_paths, n_steps + 1))
    v[:, 0] = v0
    X[:, 0] = np.log(S0)

    sqrt_one_minus_rho2 = np.sqrt(1.0 - rho**2)

    for i in range(n_steps):
        v_i = v[:, i]

        # 1. Exact draw of the next variance: c * v_{i+1} ~ chi^2(d, lambda_i).
        lam = c * decay * v_i
        v_next = rng.noncentral_chisquare(d, lam) / c
        v[:, i + 1] = v_next

        # 2. Trapezoidal approximation of the integrated variance (eq. trap).
        I_v = 0.5 * (v_i + v_next) * dt

        # 3. Independent standard normal driver for the B-integral.
        Z = rng.standard_normal(n_paths)

        # 4. Closed-form log-price update (eq. log-price-update-solution).
        X[:, i + 1] = (
            X[:, i]
            + r * dt
            + (rho * kappa / eta - 0.5) * I_v
            + (rho / eta) * (v_next - v_i - kappa * theta * dt)
            + sqrt_one_minus_rho2 * np.sqrt(I_v) * Z
        )

    return t, np.exp(X), v


if __name__ == "__main__":
    # Sanity check: discounted spot should be a martingale, so E[S_T] ~ S0 e^{rT}.
    params = dict(
        S0=100.0, v0=0.04, r=0.03, kappa=2.0, theta=0.04,
        eta=0.5, rho=-0.7, T=1.0, n_steps=50, n_paths=200_000,
    )
    rng = np.random.default_rng(0)
    t, S, v = simulate_heston(rng=rng, **params)

    S_T = S[:, -1]
    expected = params["S0"] * np.exp(params["r"] * params["T"])
    print(f"E[S_T]      = {S_T.mean():.4f}  (target {expected:.4f})")
    print(f"std error   = {S_T.std() / np.sqrt(params['n_paths']):.4f}")
    print(f"E[v_T]      = {v[:, -1].mean():.5f}  (target {params['theta']:.5f})")
