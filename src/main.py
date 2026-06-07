from heston import simulate_heston
import numpy as np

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