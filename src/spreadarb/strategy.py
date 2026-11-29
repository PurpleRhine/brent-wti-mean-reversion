"""Mean-reversion trading rule on the s-score and a futures backtest with transaction costs.

Rule (in the spirit of Avellaneda & Lee, 2010), decided at the close of day t - 1 for day t:
    flat  -> short the spread   if s >  entry      (Brent too expensive relative to WTI)
    flat  -> long the spread    if s < -entry
    long/short -> flat          if |s| < exit      (the spread has reverted)
    long/short -> flat          if |s| > stop      (the relationship may have broken: cut the loss)
    trade only while the estimated half-life is below max_half_life (a mean-reversion filter)
    optional expiry filter: no position in the last days before WTI futures expiry

Position size: one unit = 1,000 barrels Brent against 1,000 barrels WTI (one futures contract
per leg). The P&L in USD of a day is position * change of the spread * 1,000.

Unit of returns: a spread position has no natural capital base (long and short leg cancel).
Returns are therefore measured in percent of the value of ONE leg, the Brent leg:
    return(t) = P&L(t) / (1,000 bbl * Brent price at the close of t - 1)
Brent is used because it stayed positive in April 2020, while WTI did not. Returns are added up
over time (constant position size, no compounding). Exchange margins are only a fraction of the
leg value, so returns on margin capital would be several times larger, in both directions.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from spreadarb.futures import expiry_block, roll_days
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
    expiry_buffer: int = 0       # 0 = off; else flat from this many business days before WTI expiry
    model: str = "ou"            # "ou": OU s-score; "zscore": plain rolling z-score (benchmark)


def positions(s_score: np.ndarray, half_life: np.ndarray, rule: Rule, blocked=None) -> np.ndarray:
    """Positions (+1 long spread, -1 short spread, 0 flat) for one or many paths.

    s_score and half_life have shape (T,) or (n_paths, T); entry t is known at the close of t - 1.
    blocked: optional boolean array of shape (T,), True = no position allowed on that day.
    """
    s = np.atleast_2d(s_score)
    hl = np.atleast_2d(half_life)
    if blocked is None:
        blocked = np.zeros(s.shape[1], dtype=bool)
    pos = np.zeros_like(s)
    p = np.zeros(s.shape[0])
    for t in range(s.shape[1]):
        z = s[:, t]
        ok = np.isfinite(z) & (hl[:, t] <= rule.max_half_life) & ~blocked[t]
        open_short = (p == 0) & ok & (z > rule.entry)
        open_long = (p == 0) & ok & (z < -rule.entry)
        close = (p != 0) & (~ok | (np.abs(z) < rule.exit) | (np.abs(z) > rule.stop))
        p = np.where(open_short, -1.0, np.where(open_long, 1.0, np.where(close, 0.0, p)))
        pos[:, t] = p
    return pos[0] if np.ndim(s_score) == 1 else pos


def rolling_zscore(spread: pd.Series, window: int) -> dict:
    """Benchmark signal without any model: z = (x[t-1] - mean) / std over x[t-window] .. x[t-1].
    No mean-reversion estimate, so there is no half-life filter (half_life is set to 0)."""
    past = spread.shift(1).rolling(window)
    mean, std = past.mean().to_numpy(), past.std().to_numpy()
    z = (spread.shift(1).to_numpy() - mean) / std
    return {"mu": mean, "sigma_eq": std, "half_life": np.where(np.isfinite(z), 0.0, np.nan), "s_score": z}


def backtest(spread: pd.Series, rule: Rule, leg_price: pd.Series, roll_adjust: bool = True) -> pd.DataFrame:
    """Daily backtest.

    spread:      Brent - WTI in USD/bbl
    leg_price:   Brent price in USD/bbl (the value of one leg, used as the base for returns)
    roll_adjust: book no P&L on futures roll days (the jump of the continuous series is not
                 tradable). Set False for spot prices, which have no rolls.
    Returns a DataFrame with the OU estimates, the position, the P&L in USD and the return
    `ret` as a decimal fraction of the leg value (0.01 = 1%).
    """
    if rule.model == "ou":
        ou = rolling_ou(spread.to_numpy(), rule.window)
    elif rule.model == "zscore":
        ou = rolling_zscore(spread, rule.window)
    else:
        raise ValueError(f"unknown model {rule.model!r}")
    blocked = expiry_block(spread.index, rule.expiry_buffer).to_numpy()
    pos = positions(ou["s_score"], ou["half_life"], rule, blocked)
    d_spread = np.r_[0.0, np.diff(spread.to_numpy())]
    if roll_adjust:
        d_spread[roll_days(spread.index).to_numpy()] = 0.0
    trades = np.abs(np.diff(np.r_[0.0, pos]))                  # number of spread units traded
    pnl_gross = pos * d_spread * BARRELS
    costs = trades * rule.cost * 2 * BARRELS                   # two legs
    pnl = pnl_gross - costs
    capital = leg_price.reindex(spread.index).shift(1).to_numpy() * BARRELS
    ret = np.where(np.isfinite(capital), pnl / capital, 0.0)
    return pd.DataFrame({"spread": spread.to_numpy(), "mu": ou["mu"], "sigma_eq": ou["sigma_eq"],
                         "half_life": ou["half_life"], "s_score": ou["s_score"], "position": pos,
                         "blocked": blocked, "pnl_gross": pnl_gross, "costs": costs, "pnl": pnl,
                         "ret": ret}, index=spread.index)


def performance(ret: pd.Series) -> dict:
    """Key figures of daily returns (decimal fractions of the leg value), reported in percent."""
    cum = ret.cumsum()
    sd = ret.std()
    return {
        "Return per year (%)": 100 * ret.mean() * 252,
        "Volatility per year (%)": 100 * sd * np.sqrt(252),
        "Sharpe ratio": ret.mean() / sd * np.sqrt(252) if sd > 0 else 0.0,
        "Max drawdown (%)": 100 * float((cum - cum.cummax()).min()),
        "Worst day (%)": 100 * float(ret.min()),
        "Profitable years": f"{int((ret.groupby(ret.index.year).sum() > 0).sum())} of {ret.index.year.nunique()}",
    }


def trade_list(bt: pd.DataFrame) -> pd.DataFrame:
    """One row per round trip: entry date, exit date, direction, holding days, P&L in USD and
    return in percent of the leg value."""
    rows, start, direction = [], None, 0
    pos = bt["position"].to_numpy()
    for i in range(len(pos)):
        if direction == 0 and pos[i] != 0:
            start, direction = i, pos[i]
        elif direction != 0 and pos[i] != direction:
            rows.append({"entry": bt.index[start], "exit": bt.index[i - 1], "direction": direction,
                         "days": i - start, "pnl": bt["pnl"].iloc[start:i + 1].sum(),
                         "return_pct": 100 * bt["ret"].iloc[start:i + 1].sum()})
            start, direction = (i, pos[i]) if pos[i] != 0 else (None, 0)
    return pd.DataFrame(rows)
