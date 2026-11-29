"""The Ornstein-Uhlenbeck (OU) process: estimation, simulation and rolling out-of-sample fits.

    dX(t) = lamb * (mu - X(t)) dt + sigma dW(t)

lamb is the speed of mean reversion, mu the long-run level and sigma the volatility. It is the
Gaussian relative of the CIR process that drives the Heston variance in the Computational Finance
course (Notebook 05): same mean-reverting drift, but without the square root in the diffusion.

Exact discretisation on a grid with step dt (no Euler bias, as in Notebook 05):
    X(t + dt) = mu + (X(t) - mu) e^{-lamb dt} + sigma sqrt((1 - e^{-2 lamb dt}) / (2 lamb)) Z
This is an AR(1) process X_{i+1} = a + b X_i + eps with
    b = e^{-lamb dt},  a = mu (1 - b),  Var(eps) = sigma^2 (1 - b^2) / (2 lamb).
So the OU parameters can be estimated by an ordinary least-squares regression of X_{i+1} on X_i
(this is also the maximum-likelihood estimator, because the errors are normal).

Useful derived quantities:
    half-life      = ln 2 / lamb          time until half of a deviation from mu has disappeared
    sigma_eq       = sigma / sqrt(2 lamb)  standard deviation of X in the long run
    s-score        = (X - mu) / sigma_eq   how many equilibrium standard deviations X is away from mu
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class OUParams:
    lamb: float       # mean-reversion speed per day
    mu: float         # long-run level
    sigma: float      # volatility per sqrt(day)

    @property
    def half_life(self) -> float:
        return np.log(2) / self.lamb

    @property
    def sigma_eq(self) -> float:
        return self.sigma / np.sqrt(2 * self.lamb)


def fit_ou(x, dt: float = 1.0) -> OUParams:
    """Fit an OU process to observations x on a grid with step dt by AR(1) least squares."""
    x = np.asarray(x, dtype=float)
    b, a = np.polyfit(x[:-1], x[1:], 1)
    if not 0 < b < 1:
        raise ValueError(f"AR(1) coefficient b = {b:.3f} is not in (0, 1): no mean reversion")
    eps = x[1:] - (a + b * x[:-1])
    lamb = -np.log(b) / dt
    mu = a / (1 - b)
    sigma = eps.std() * np.sqrt(2 * lamb / (1 - b**2))
    return OUParams(lamb=lamb, mu=mu, sigma=sigma)


def simulate_OU(X0, T, lamb, mu, sigma, N, m, seed=20):
    """Simulate N paths of the OU process on m steps with the exact discretisation (course style)."""
    dt = T / m
    rng = np.random.default_rng(seed=seed)
    X = np.zeros((N, m + 1))
    X[:, 0] = X0
    b = np.exp(-lamb * dt)
    sd = sigma * np.sqrt((1 - b**2) / (2 * lamb))
    for i in range(m):
        X[:, i + 1] = mu + (X[:, i] - mu) * b + sd * rng.normal(size=N)
    return X


def rolling_ou(x, window: int):
    """Rolling AR(1)/OU fit without look-ahead, vectorised for one or many series.

    x: array of shape (T,) or (n_paths, T). The estimate stored at index t uses only
    x[t - window], ..., x[t - 1], so it is known at the close of day t - 1 and can be used to
    decide the position held over day t.

    Returns a dict of arrays (same shape as x, NaN where no estimate exists) with the AR(1)
    coefficient b, mu, sigma_eq, half_life (days) and the s-score of x[t - 1].
    Uses running sums so that 1,000 simulated paths take less than a second.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n_paths, T = x.shape
    out = {k: np.full((n_paths, T), np.nan) for k in ("b", "mu", "sigma_eq", "half_life", "s_score")}

    xs, ys = x[:, :-1], x[:, 1:]                                   # pairs (x_i, x_{i+1})
    zero = np.zeros((n_paths, 1))
    c = {name: np.hstack([zero, np.cumsum(arr, axis=1)])
         for name, arr in [("x", xs), ("y", ys), ("xx", xs * xs), ("xy", xs * ys), ("yy", ys * ys)]}
    n = window - 1                                                 # number of pairs in a window
    for t in range(window, T):
        lo, hi = t - window, t - 1                                 # pairs i = lo .. t-2
        Sx, Sy = c["x"][:, hi] - c["x"][:, lo], c["y"][:, hi] - c["y"][:, lo]
        Sxx, Sxy = c["xx"][:, hi] - c["xx"][:, lo], c["xy"][:, hi] - c["xy"][:, lo]
        Syy = c["yy"][:, hi] - c["yy"][:, lo]
        b = (n * Sxy - Sx * Sy) / (n * Sxx - Sx**2)
        a = (Sy - b * Sx) / n
        ssr = Syy - 2 * a * Sy - 2 * b * Sxy + n * a**2 + 2 * a * b * Sx + b**2 * Sxx
        var_eps = np.maximum(ssr / n, 1e-12)
        valid = (b > 0) & (b < 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.where(valid, a / (1 - b), np.nan)
            sigma_eq = np.where(valid, np.sqrt(var_eps / (1 - b**2)), np.nan)
            half_life = np.where(valid, np.log(2) / -np.log(b), np.nan)
        out["b"][:, t] = b
        out["mu"][:, t] = mu
        out["sigma_eq"][:, t] = sigma_eq
        out["half_life"][:, t] = half_life
        out["s_score"][:, t] = (x[:, t - 1] - mu) / sigma_eq
    if n_paths == 1:
        out = {k: v[0] for k, v in out.items()}
    return out


def rolling_ou_frame(spread: pd.Series, window: int) -> pd.DataFrame:
    """rolling_ou for a pandas Series, returned as a DataFrame with the same index."""
    res = rolling_ou(spread.to_numpy(), window)
    return pd.DataFrame(res, index=spread.index)
