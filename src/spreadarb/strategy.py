"""Mean-reversion trading rule on the s-score and a futures backtest with transaction costs.

Rule (in the spirit of Avellaneda & Lee, 2010), decided at the close of day t - 1 for day t:
    flat  -> short the spread   if s >  entry      (Brent too expensive relative to WTI)
    flat  -> long the spread    if s < -entry
    long/short -> flat          if |s| < exit      (the spread has reverted)
    long/short -> flat          if |s| > stop      (the relationship may have broken: cut the loss)
    trade only while the estimated half-life is below max_half_life (a mean-reversion filter)

One unit = one Brent and one WTI futures contract of 1,000 barrels each (long one, short the
other), so the daily P&L of a position is position * change of the spread * 1,000 USD.
Costs: `cost` USD per barrel and per leg for every change of the position (two legs).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from spreadarb.ou import rolling_ou

BARRELS = 1000


@dataclass
class Rule:
    window: int = 126            # days used to estimate the OU parameters (about six months)
    entry: float = 2.5           # |s-score| that opens a position
    exit: float = 1.0            # |s-score| that closes it
    stop: float = 4.0            # |s-score| that closes it as a stop-loss
    max_half_life: float = 60.0  # trade only if the spread reverts within about three months
    cost: float = 0.01           # USD per barrel and leg per transaction (about one tick)


def positions(s_score: np.ndarray, half_life: np.ndarray, rule: Rule) -> np.ndarray:
    """Positions (+1 long spread, -1 short spread, 0 flat) for one or many paths.

    s_score and half_life have shape (T,) or (n_paths, T); entry t is known at the close of t - 1.
    """
    s = np.atleast_2d(s_score)
    hl = np.atleast_2d(half_life)
    pos = np.zeros_like(s)
    p = np.zeros(s.shape[0])
    for t in range(s.shape[1]):
        z = s[:, t]
        ok = np.isfinite(z) & (hl[:, t] <= rule.max_half_life)
        open_short = (p == 0) & ok & (z > rule.entry)
        open_long = (p == 0) & ok & (z < -rule.entry)
        close = (p != 0) & (~ok | (np.abs(z) < rule.exit) | (np.abs(z) > rule.stop))
        p = np.where(open_short, -1.0, np.where(open_long, 1.0, np.where(close, 0.0, p)))
        pos[:, t] = p
    return pos[0] if np.ndim(s_score) == 1 else pos


def backtest(spread: pd.Series, rule: Rule) -> pd.DataFrame:
    """Daily backtest. Returns a DataFrame with spread, OU estimates, position and P&L in USD."""
    ou = rolling_ou(spread.to_numpy(), rule.window)
    pos = positions(ou["s_score"], ou["half_life"], rule)
    d_spread = np.r_[0.0, np.diff(spread.to_numpy())]
    trades = np.abs(np.diff(np.r_[0.0, pos]))                  # number of spread units traded
    pnl_gross = pos * d_spread * BARRELS
    costs = trades * rule.cost * 2 * BARRELS                   # two legs
    return pd.DataFrame({"spread": spread.to_numpy(), "mu": ou["mu"], "sigma_eq": ou["sigma_eq"],
                         "half_life": ou["half_life"], "s_score": ou["s_score"], "position": pos,
                         "pnl_gross": pnl_gross, "costs": costs, "pnl": pnl_gross - costs},
                        index=spread.index)


def performance(pnl: pd.Series) -> dict:
    """Key figures of a daily P&L series in USD (per spread unit of 1,000 barrels)."""
    cum = pnl.cumsum()
    sd = pnl.std()
    return {
        "P&L per year (USD)": pnl.mean() * 252,
        "Sharpe ratio": pnl.mean() / sd * np.sqrt(252) if sd > 0 else 0.0,
        "Max drawdown (USD)": float((cum - cum.cummax()).min()),
        "Worst day (USD)": float(pnl.min()),
        "Profitable years": f"{int((pnl.groupby(pnl.index.year).sum() > 0).sum())} of {pnl.index.year.nunique()}",
    }


def trade_list(bt: pd.DataFrame) -> pd.DataFrame:
    """One row per round trip: entry date, exit date, direction, holding days and P&L."""
    rows, start, direction = [], None, 0
    pos = bt["position"].to_numpy()
    for i in range(len(pos)):
        if direction == 0 and pos[i] != 0:
            start, direction = i, pos[i]
        elif direction != 0 and pos[i] != direction:
            rows.append({"entry": bt.index[start], "exit": bt.index[i - 1], "direction": direction,
                         "days": i - start, "pnl": bt["pnl"].iloc[start:i + 1].sum()})
            start, direction = (i, pos[i]) if pos[i] != 0 else (None, 0)
    return pd.DataFrame(rows)
