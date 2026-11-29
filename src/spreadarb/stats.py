"""Stationarity and cointegration tests (statsmodels)."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint


def adf_pvalue(x) -> float:
    """p-value of the Augmented Dickey-Fuller test (H0: unit root, i.e. NOT mean-reverting)."""
    with warnings.catch_warnings():                  # silence p-value interpolation notices
        warnings.simplefilter("ignore")
        return float(adfuller(np.asarray(x, dtype=float), autolag="AIC")[1])


def rolling_adf(x: pd.Series, window: int = 504, step: int = 21) -> pd.Series:
    """ADF p-value on a rolling window (default two years), evaluated every `step` days.
    The value at date t uses the window ending at t."""
    idx, out = [], []
    for end in range(window, len(x) + 1, step):
        idx.append(x.index[end - 1])
        out.append(adf_pvalue(x.iloc[end - window:end]))
    return pd.Series(out, index=idx, name="adf_p")


def engle_granger(y: pd.Series, x: pd.Series) -> dict:
    """Engle-Granger: regress y on x, test the residual for a unit root.
    Returns the hedge ratio beta, the intercept and the cointegration p-value."""
    beta, alpha = np.polyfit(x, y, 1)
    return {"beta": beta, "alpha": alpha, "p_value": float(coint(y, x)[1])}


def lag1_autocorr(x: pd.Series) -> float:
    """First-order autocorrelation of daily changes. Strongly negative = noise that reverses next day."""
    d = x.diff().dropna()
    return float(d.autocorr(1))


def block_bootstrap_sharpe(ret, n_boot: int = 2000, block: int = 21, level: float = 0.95, seed: int = 1):
    """Confidence interval for the annualised Sharpe ratio of daily returns by a moving-block
    bootstrap: the series is cut into blocks of `block` days (about one month, so that trades and
    volatility clusters stay together) which are drawn with replacement.
    Returns (lower, upper)."""
    r = np.asarray(ret, dtype=float)
    T = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :T]
    sample = r[idx]
    sd = sample.std(axis=1)
    sharpe = np.where(sd > 0, sample.mean(axis=1) / np.where(sd > 0, sd, 1) * np.sqrt(252), 0.0)
    a = (1 - level) / 2
    return tuple(np.quantile(sharpe, [a, 1 - a]))
