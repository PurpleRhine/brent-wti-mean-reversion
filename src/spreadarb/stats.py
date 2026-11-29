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
