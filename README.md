# Semi-Analytical Simulation of the Heston Stochastic Volatility Model

A semi-analytical Monte Carlo scheme for the [Heston (1993)](https://doi.org/10.1093/rfs/6.2.327) stochastic volatility model, together with a compact, vectorized Python implementation. The accompanying paper ([`heston.tex`](heston.tex) / [`heston.pdf`](heston.pdf)) derives the scheme from first principles; the code in [`src/`](src/) implements it in ~40 lines of NumPy.

> **Author:** Radu Briciu
> **Method:** Exact simulation of [Broadie & Kaya (2006)](https://doi.org/10.1287/opre.1050.0247) with the integrated variance handled by the weighted-endpoint (trapezoidal) approximation of [Andersen (2008)](https://doi.org/10.21314/JCF.2008.189), as presented in the lectures of Prof. Ioannis Kyriakou.

> **Note on rendering:** the equations below use GitHub's LaTeX math support and render natively in the GitHub web UI. In editors without math rendering they appear as raw `$...$` source.

---

## Objectives

The naive Euler discretization of the Heston model suffers from two well-known problems: the variance process can go negative, and the price update accumulates discretization bias. The goal of this work is to build a simulation scheme that:

1. **Is exact in the variance process** — the variance is drawn from its true transition law (non-central chi-squared) at *any* step size, with no discretization error and no negativity.
2. **Eliminates the correlated Brownian motion analytically**, removing one source of simulation noise instead of discretizing it.
3. **Isolates a single, controlled approximation** — the trapezoidal treatment of the integrated variance — in the log-price update.
4. **Stays simple to implement**, reducing each time step to: one chi-squared draw, one normal draw, and a closed-form algebraic update.

## What the paper accomplishes

- Derives a closed-form log-price update by integrating the Heston SDEs and substituting out the variance-driving Brownian motion $W_t$.
- Reduces simulation to **three components**: the integrated variance $I_v = \int_0^t v_s\,ds$, the terminal variance $v_t$, and a stochastic integral against the *independent* Brownian motion $B_t$.
- Provides an explicit **trapezoidal approximation** for $I_v$ and discusses its error and bias.
- Establishes the **exact CIR variance sampler** via the non-central chi-squared distribution.
- Shows the remaining stochastic integral is **conditionally Gaussian** given $I_v$.
- Assembles these into a complete, **step-by-step simulation algorithm** with a reference Python implementation.

---

## Model setup

The classical Heston equations for the log-price $X_t = \log S_t$ and the instantaneous variance $v_t$:

$$
dX_t = \left( r - \frac{v_t}{2} \right) dt + \sqrt{v_t}\left( \rho\, dW_t + \sqrt{1-\rho^2}\, dB_t \right)
$$

$$
dv_t = \kappa(\theta - v_t)\, dt + \eta \sqrt{v_t}\, dW_t
$$

where $r$ is the risk-free rate; $W_t$ and $B_t$ are **independent** standard Brownian motions; $\rho \in (-1,1)$ is the correlation; and $\kappa > 0$, $\theta > 0$, $\eta > 0$ are the mean-reversion speed, long-run variance, and volatility-of-variance.

---

## Main results

### 1. Semi-analytical log-price update

Integrating the variance SDE lets us solve for the correlated stochastic integral analytically:

$$
\int_0^t \sqrt{v_s}\, dW_s = \frac{1}{\eta}\left( v_t - v_0 - \kappa\theta t + \kappa \int_0^t v_s\, ds \right).
$$

Substituting this into the integrated price equation eliminates $W_t$ entirely and yields the central result of the paper:

$$
\boxed{\;
X_t = X_0 + rt + \left( \frac{\rho\kappa}{\eta} - \frac{1}{2} \right) I_v + \frac{\rho}{\eta}\left( v_t - v_0 - \kappa\theta t \right) + \sqrt{1-\rho^2} \int_0^t \sqrt{v_s}\, dB_s
\;}
$$

with the **integrated variance**

$$
I_v := \int_0^t v_s\, ds.
$$

Simulating this requires only three ingredients: an approximation for $I_v$, a draw of $v_t$, and a sample of the $B_t$ integral.

### 2. Trapezoidal approximation of the integrated variance

The integrated variance is approximated by the weighted-endpoint (trapezoidal) rule with equal weights:

$$
I_v = \int_0^t v_s\, ds \approx \frac{v_0 + v_t}{2}\, t.
$$

This is exact when $v$ is linear between endpoints. The local quadrature error is $O(t^3)$ and the accumulated global error $O(t^2)$ (heuristic for the only-Hölder-$\tfrac12$ CIR paths). It replaces the random conditional law of $I_v$ given $(v_0, v_t)$ by a deterministic function of the endpoints — the **single controlled approximation** and the only source of price bias in the scheme. For large steps, $I_v$ can instead be sampled exactly via the Bessel-bridge approach of Broadie & Kaya.

### 3. Exact simulation of the variance process

The variance is a [Cox–Ingersoll–Ross (1985)](https://doi.org/10.2307/1911242) process with a known transition law. Conditional on $v_0$, the scaled terminal variance is non-central chi-squared:

$$
c \cdot v_t \,\big|\, v_0 \sim \chi^2(d, \lambda),
$$

$$
c = \frac{4\kappa}{\eta^2\left(1 - e^{-\kappa t}\right)}, \qquad
d = \frac{4\kappa\theta}{\eta^2}, \qquad
\lambda = c\, e^{-\kappa t} v_0,
$$

where $d$ is the degrees of freedom and $\lambda$ the non-centrality parameter. This draw is **bias-free at any step size**. The Feller condition $2\kappa\theta \ge \eta^2$ (i.e. $d \ge 2$) guarantees $v_t > 0$ a.s., but the sampler handles both regimes without modification.

### 4. Conditional Gaussian representation

Because the variance is driven by $W_t$ alone and $B_t$ is independent, conditioning on the variance path makes the integrand deterministic. The remaining integral is then a mean-zero Gaussian whose law depends on the path only through $I_v$:

$$
\int_0^t \sqrt{v_s}\, dB_s \,\Big|\, I_v \sim \mathcal{N}(0, I_v)
\qquad\Longrightarrow\qquad
\int_0^t \sqrt{v_s}\, dB_s = \sqrt{I_v}\, Z, \quad Z \sim \mathcal{N}(0,1).
$$

---

## The complete algorithm

One step from $t_i$ to $t_{i+1} = t_i + \Delta$:

1. **Draw** the next variance exactly:

$$
c \cdot v_{i+1} \,\big|\, v_i \sim \chi^2(d, \lambda_i), \qquad
c = \frac{4\kappa}{\eta^2(1 - e^{-\kappa\Delta})}, \quad
\lambda_i = c\, e^{-\kappa\Delta} v_i.
$$

2. **Approximate** the integrated variance:

$$
I_{v,i} \approx \frac{v_i + v_{i+1}}{2}\, \Delta.
$$

3. **Draw** $Z_i \sim \mathcal{N}(0,1)$, independent of everything else.

4. **Update** the log-price:

$$
X_{i+1} = X_i + r\Delta + \left( \frac{\rho\kappa}{\eta} - \frac{1}{2} \right) I_{v,i} + \frac{\rho}{\eta}\left( v_{i+1} - v_i - \kappa\theta\Delta \right) + \sqrt{1-\rho^2}\,\sqrt{I_{v,i}}\, Z_i.
$$

The spot price is recovered as $S_{i+1} = \exp(X_{i+1})$.

---

## Usage

The implementation requires only NumPy.

```bash
pip install numpy
```

```python
import numpy as np
from src.heston import simulate_heston

params = dict(
    S0=100.0, v0=0.04, r=0.03, kappa=2.0, theta=0.04,
    eta=0.5, rho=-0.7, T=1.0, n_steps=50, n_paths=200_000,
)
rng = np.random.default_rng(0)

t, S, v = simulate_heston(rng=rng, **params)
# t : (n_steps+1,)            time grid
# S : (n_paths, n_steps+1)    simulated spot price paths
# v : (n_paths, n_steps+1)    simulated variance paths
```

`simulate_heston` returns the time grid, the spot-price paths, and the variance paths.

### Martingale sanity check

[`src/main.py`](src/main.py) verifies that the discounted spot is a martingale, i.e. $\mathbb{E}[S_T] \approx S_0 e^{rT}$, and that the mean terminal variance reverts to $\theta$:

```bash
python src/main.py
```

```
E[S_T]      = ...  (target 103.0455)
E[v_T]      = ...  (target 0.04000)
```

---

## Repository layout

| Path | Description |
|------|-------------|
| `heston.tex` | LaTeX source of the paper (full derivation + algorithm). |
| `heston.pdf` | Compiled paper. |
| `heston.bib` | Bibliography. |
| `src/heston.py` | Vectorized NumPy implementation of the scheme. |
| `src/main.py` | Martingale / mean-reversion sanity check. |

## Building the paper

```bash
pdflatex heston.tex
biber heston
pdflatex heston.tex
pdflatex heston.tex
```

---

## References

- Heston, S. L. (1993). *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options.* Review of Financial Studies, 6(2), 327–343.
- Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985). *A Theory of the Term Structure of Interest Rates.* Econometrica, 53(2), 385–407.
- Broadie, M., & Kaya, Ö. (2006). *Exact Simulation of Stochastic Volatility and Other Affine Jump Diffusion Processes.* Operations Research, 54(2), 217–231.
- Andersen, L. B. G. (2008). *Simple and Efficient Simulation of the Heston Stochastic Volatility Model.* Journal of Computational Finance, 11(3), 1–42.
- Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering.* Springer.
- Lord, R., Koekkoek, R., & van Dijk, D. (2010). *A Comparison of Biased Simulation Schemes for Stochastic Volatility Models.* Quantitative Finance, 10(2), 177–194.

## License

Released under the [MIT License](LICENSE).
