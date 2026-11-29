"""Brent and WTI prices: daily spot prices (FRED / EIA) and front-month futures (Yahoo Finance).

Two data sets on purpose:
* Spot prices (1987-2026) give the long history for the economics of the spread and the
  cointegration analysis. They are NOT tradable, and Brent and WTI spot prices are assessed at
  different times of the day (London vs. New York), which adds noise to the daily spread.
* Front-month futures (ICE Brent BZ=F, NYMEX WTI CL=F, 2007-2026) are what a trader would
  actually trade, so the strategy is backtested on them.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def _fred_series(series_id: str) -> pd.Series:
    s = pd.read_csv(FRED_URL.format(series_id), index_col=0, parse_dates=True).squeeze("columns")
    return pd.to_numeric(s, errors="coerce")


def load_spot(refresh: bool = False) -> pd.DataFrame:
    """Daily spot prices in USD/bbl: columns brent (Europe Brent FOB) and wti (Cushing, Oklahoma)."""
    path = DATA_DIR / "spot.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = pd.concat({"brent": _fred_series("DCOILBRENTEU"), "wti": _fred_series("DCOILWTICO")},
                   axis=1, sort=True).dropna()
    df.index.name = "date"
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(path)
    return df


def load_futures(refresh: bool = False) -> pd.DataFrame:
    """Daily front-month futures settlement prices in USD/bbl: columns brent and wti."""
    path = DATA_DIR / "futures.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf

    raw = yf.download(["BZ=F", "CL=F"], start="2007-01-01", auto_adjust=False, progress=False)["Close"]
    df = raw.rename(columns={"BZ=F": "brent", "CL=F": "wti"})[["brent", "wti"]].dropna()
    df.index.name = "date"
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(path)
    return df


def spread(prices: pd.DataFrame) -> pd.Series:
    """Brent minus WTI in USD/bbl. One barrel against one barrel: the hedge ratio of the same
    commodity is 1, so the spread is directly tradable (long one contract, short the other)."""
    return (prices["brent"] - prices["wti"]).rename("spread")
