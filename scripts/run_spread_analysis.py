"""Part 1: is the Brent-WTI spread mean-reverting, and on which data should we trust the answer?

Figures
    01_spread_history.png   prices and spread since 1987 with the regimes of the oil market
    02_ou_model.png         an OU forecast (fan chart) against what happened, and the rolling half-life
    03_data_trap.png        why spot data make the strategy look far better than it is
Tables
    results/regimes.md      cointegration and OU estimates per regime

Run from the project root:
    python scripts/run_spread_analysis.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spreadarb.data import load_futures, load_spot, spread
from spreadarb.futures import roll_days
from spreadarb.ou import fit_ou, rolling_ou_frame, simulate_OU
from spreadarb.plotting import (C_BRENT, C_FUT, C_MODEL, C_SPOT, C_SPREAD, C_WTI, INK2, ORANGE,
                                SHADE, save, set_style)
from spreadarb.stats import adf_pvalue, engle_granger, lag1_autocorr, rolling_adf
from spreadarb.strategy import Rule, backtest

ROOT = Path(__file__).resolve().parents[1]

spot_prices = load_spot()
fut_prices = load_futures()
spot = spread(spot_prices)
fut = spread(fut_prices)
set_style()

# ======================================================================================
# 1) Regimes: cointegration and OU estimates per period (spot data, long history)
# ======================================================================================
REGIMES = {"1988-2010 (WTI = benchmark)": ("1988", "2010"),
           "2011-2014 (Cushing glut)": ("2011", "2014"),
           "2015-2019 (export ban lifted)": ("2015", "2019"),
           "2021-2026 (post-Covid)": ("2021", "2026")}
rows = []
for name, (a, b) in REGIMES.items():
    s = spot[a:b]
    eg = engle_granger(spot_prices["brent"][a:b], spot_prices["wti"][a:b])
    ou = fit_ou(s)
    rows.append({"Period": name, "Mean spread ($/bbl)": s.mean(), "Std ($/bbl)": s.std(),
                 "ADF p-value (spread)": adf_pvalue(s), "Hedge ratio beta": eg["beta"],
                 "Coint. p-value": eg["p_value"], "OU half-life (days)": ou.half_life})
regimes = pd.DataFrame(rows).set_index("Period")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "regimes.md").write_text(regimes.round(2).to_markdown() + "\n")
print(regimes.round(2).to_string())
# Interpretation: in three of four regimes the spread is clearly stationary (ADF p ~ 0) and the
# hedge ratio is close to 1, so "one barrel Brent against one barrel WTI" is the natural spread.
# 2011-2014 is the exception: shale oil was trapped in Cushing (Oklahoma) without enough pipeline
# capacity to the coast, WTI traded up to $27 below Brent, and the spread was NOT mean-reverting.
# A mean-reversion trader would have lost money betting on a "return to normal" for years.

# ======================================================================================
# Figure 1: the story of the spread
# ======================================================================================
adf = rolling_adf(spot, window=504, step=21)
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8.6), sharex=True, height_ratios=[1, 1.3, 0.55])

ax1.plot(spot_prices.index, spot_prices["brent"], color=C_BRENT, lw=0.9, label="Brent (North Sea)")
ax1.plot(spot_prices.index, spot_prices["wti"], color=C_WTI, lw=0.9, label="WTI (Cushing, Oklahoma)")
ax1.set_ylim(0, 150)
ax1.set_ylabel("USD per barrel")
ax1.set_title("Brent and WTI: same commodity, two locations, mostly the same price")
ax1.legend(loc="upper left", ncol=2)

# the Cushing glut as a named regime band in all three panels
for ax in (ax1, ax2, ax3):
    ax.axvspan(pd.Timestamp("2011-01-01"), pd.Timestamp("2013-12-31"), color=SHADE, lw=0, zorder=0)
ax2.axhline(0, color=INK2, lw=0.6)
ax2.plot(spot.index, spot.clip(upper=40), color=C_SPREAD, lw=0.6)
ax2.set_ylim(-15, 46)
ax2.set_ylabel("Brent - WTI, USD/bbl")
ax2.set_title("The spread: mean-reverting most of the time, but with regime breaks")

peak_2011 = spot["2011"].idxmax()
peak_2026 = spot["2026"].idxmax()
events = [  # (point on the line, position of the text, text, alignment)
    ((peak_2011, spot[peak_2011]), ("2004-06-01", 30), "2011-13: Cushing glut,\nshale oil trapped inland", "right"),
    ((pd.Timestamp("2015-12-18"), spot.asof("2015-12-18")), ("2015-12-18", 24), "Dec 2015: US crude\nexport ban lifted", "center"),
    ((pd.Timestamp("2020-04-20"), 40), ("2019-06-01", 38), "20 Apr 2020: WTI at -$37,\nspread +$54 (clipped)", "right"),
    ((peak_2026, spot[peak_2026]), ("2024-06-01", 28), f"2026: spread up\nto ${spot[peak_2026]:.0f}", "right")]
for (xd, yd), (xt, yt), text, ha in events:
    ax2.annotate(text, xy=(xd, yd), xytext=(pd.Timestamp(xt), yt), fontsize=8, color=INK2, ha=ha,
                 va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=3, shrinkB=2))

ax3.plot(adf.index, adf, color=C_SPREAD, lw=0.9)
ax3.axhline(0.05, color=INK2, lw=0.6, ls="--")
ax3.text(pd.Timestamp("1988-01-01"), 0.08, "5% level", fontsize=8, color=INK2, va="bottom")
ax3.set_ylim(0, 1)
ax3.set_ylabel("ADF p-value")
ax3.set_title("Rolling two-year ADF test: low = evidence of mean reversion, high = no evidence")
ax3.xaxis.set_major_locator(mdates.YearLocator(4))
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
save(fig, "01_spread_history.png")
# Interpretation: Brent and WTI are both light sweet crude, so arbitrage (shipping oil from
# the US Gulf to Europe or vice versa) keeps the spread within transport costs. The spread only
# breaks out when this arbitrage is physically blocked: the Cushing bottleneck 2011-2013, the
# export ban until 2015, and the storage crisis of April 2020. Those are exactly the periods in
# which a mean-reversion strategy is dangerous.

# ======================================================================================
# Figure 2: the OU model at work
# ======================================================================================
window = Rule().window
t0 = pd.Timestamp("2023-10-03")                       # spread far below its rolling mean
hist = fut[:t0].iloc[:-1].iloc[-window:]               # last 126 days known at the close before t0
ou = fit_ou(hist)
h = 40                                                 # forecast horizon in trading days
paths = simulate_OU(hist.iloc[-1], h, ou.lamb, ou.mu, ou.sigma, N=5000, m=h, seed=1)
q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
future_dates = fut[hist.index[-1]:].index[:h + 1]
realised = fut.loc[future_dates]

rolling_hl_spot = rolling_ou_frame(spot["2007":], 252)["half_life"]
rolling_hl_fut = rolling_ou_frame(fut, 252)["half_life"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), width_ratios=[1, 1.35])
ax1.plot(hist.index[-60:], hist.iloc[-60:], color=C_SPREAD, lw=1.1, label="Spread (futures)")
ax1.fill_between(future_dates, q[0], q[4], color=C_MODEL, alpha=0.18, lw=0, label="OU forecast 5-95%")
ax1.fill_between(future_dates, q[1], q[3], color=C_MODEL, alpha=0.35, lw=0, label="OU forecast 25-75%")
ax1.plot(future_dates, q[2], color=C_MODEL, lw=1.4, label="OU median")
ax1.plot(realised.index, realised, color=C_SPREAD, lw=1.1, ls="--", label="What happened")
ax1.axhline(ou.mu, color=INK2, lw=0.7, ls=":")
ax1.text(future_dates[-1], ou.mu - 0.08, f"estimated mean\nmu = {ou.mu:.2f}", fontsize=8, color=INK2,
         ha="right", va="top")
ax1.axvline(hist.index[-1], color=INK2, lw=0.6)
ax1.set_title(f"OU forecast from {hist.index[-1]:%d %b %Y}")
ax1.set_ylabel("Brent - WTI futures, USD per barrel")
ax1.text(0.98, 0.03, f"half-life {ou.half_life:.1f} days\nsigma_eq = {ou.sigma_eq:.2f} $/bbl",
         transform=ax1.transAxes, ha="right", fontsize=8, color=INK2)
ax1.legend(loc="upper left", fontsize=8)
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

ax2.plot(rolling_hl_fut.index, rolling_hl_fut, color=C_FUT, lw=1.1, label="Futures (tradable)")
ax2.plot(rolling_hl_spot.index, rolling_hl_spot, color=C_SPOT, lw=1.1, label="Spot (FRED)")
ax2.set_yscale("log")
ax2.set_yticks([1, 2, 5, 10, 20, 50, 100, 200], ["1", "2", "5", "10", "20", "50", "100", "200"])
ax2.set_ylim(1, 300)
ax2.set_ylabel("Half-life in trading days (log scale)")
ax2.set_title("Rolling one-year half-life: spot data usually look faster-reverting")
ax2.legend(loc="upper right")
ax2.text(pd.Timestamp("2020-10-15"), 1.6, "no fit:\nApr 2020\nin window", fontsize=7.5,
         color=INK2, ha="center", va="center")
fig.tight_layout()
save(fig, "02_ou_model.png")
# Interpretation (left): the model expected the spread to close half of the gap to mu within
# about three days. The direction was right (the spread did revert), but one month later it
# jumped far outside the 95% band: real spread changes have fatter tails than the Gaussian OU
# model. This is the bet the strategy makes every time it trades.
# (Right): the half-life is not constant; it is short in calm, well-arbitraged markets and
# explodes in the regime breaks (2011-2013). After April 2020 the AR(1) fit breaks down for a
# year (b outside (0, 1)) because one extreme day dominates the window: no trading then.

# ======================================================================================
# Figure 3: the data trap
# ======================================================================================
periods = {"2008-10": ("2008", "2010"), "2011-14": ("2011", "2014"), "2015-19": ("2015", "2019"),
           "2021-26": ("2021", "2026")}
ac = pd.DataFrame({name: {"Spot": lag1_autocorr(spot[a:b]), "Futures": lag1_autocorr(fut[a:b])}
                   for name, (a, b) in periods.items()}).T

# roll days: the continuous futures series switches to the next contract
rolls = roll_days(fut.index)
move = fut.diff().abs()
roll_table = pd.DataFrame({"Roll days": [move["2008":"2015"][rolls["2008":"2015"]].mean(),
                                          move["2016":"2026"][rolls["2016":"2026"]].mean()],
                           "Other days": [move["2008":"2015"][~rolls["2008":"2015"]].mean(),
                                          move["2016":"2026"][~rolls["2016":"2026"]].mean()]},
                          index=["2008-15", "2016-26"])

common = fut.index.intersection(spot.index)
bt_spot = backtest(spot[common], Rule(), spot_prices["brent"], roll_adjust=False)
bt_raw = backtest(fut[common], Rule(), fut_prices["brent"], roll_adjust=False)
bt_fut = backtest(fut[common], Rule(), fut_prices["brent"])

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8), width_ratios=[1, 0.75, 1.3])
x = np.arange(len(ac))
ax1.bar(x - 0.2, ac["Spot"], width=0.38, color=C_SPOT, label="Spot (FRED)")
ax1.bar(x + 0.2, ac["Futures"], width=0.38, color=C_FUT, label="Futures")
for i, (s_, f_) in enumerate(zip(ac["Spot"], ac["Futures"])):
    ax1.text(i - 0.2, s_ - 0.01, f"{s_:.2f}", ha="center", va="top", fontsize=8, color=INK2)
    ax1.text(i + 0.2, f_ - 0.01, f"{f_:.2f}", ha="center", va="top", fontsize=8, color=INK2)
ax1.axhline(0, color=INK2, lw=0.6)
ax1.set_xticks(x, ac.index)
ax1.set_ylim(min(ac.min()) - 0.08, 0.05)
ax1.set_ylabel("Autocorrelation of daily spread changes")
ax1.set_title("Trap 1: spot prices are asynchronous")
ax1.legend(loc="lower left", fontsize=8)

x = np.arange(len(roll_table))
ax2.bar(x - 0.2, roll_table["Roll days"], width=0.38, color=ORANGE, label="Roll days")
ax2.bar(x + 0.2, roll_table["Other days"], width=0.38, color=C_FUT, label="Other days")
for i, (r_, o_) in enumerate(zip(roll_table["Roll days"], roll_table["Other days"])):
    ax2.text(i - 0.2, r_ + 0.02, f"{r_:.2f}", ha="center", fontsize=8, color=INK2)
    ax2.text(i + 0.2, o_ + 0.02, f"{o_:.2f}", ha="center", fontsize=8, color=INK2)
ax2.set_xticks(x, roll_table.index)
ax2.set_ylabel("Average absolute daily spread change, USD/bbl")
ax2.set_title("Trap 2: contract rolls")
ax2.set_ylim(0, 1.3)
ax2.legend(loc="upper right", fontsize=8)

for bt, color, ls, label in [(bt_spot, C_SPOT, "-", "Spot data (not tradable)"),
                             (bt_raw, C_FUT, ":", "Futures, roll jumps counted as P&L"),
                             (bt_fut, C_FUT, "-", "Futures, roll-corrected (tradable)")]:
    c = 100 * bt["ret"].cumsum()
    ax3.plot(c.index, c, color=color, lw=1.2, ls=ls, label=label)
    ax3.text(c.index[-1], c.iloc[-1], f" {c.iloc[-1]:+.0f}%", color=INK2, fontsize=8, va="center")
ax3.axhline(0, color=INK2, lw=0.6)
d20 = pd.Timestamp("2020-04-20")
side = "long" if bt_spot.loc[d20, "position"] > 0 else "short"
ax3.annotate(f"20 Apr 2020: on spot data the rule\nhappened to be {side} the spread",
             xy=(d20, 100 * bt_spot["ret"].cumsum().loc[d20]), xytext=(pd.Timestamp("2009-01-01"), 300),
             fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax3.set_ylabel("Cumulative return, % of the Brent leg")
ax3.set_title("Hypothetical backtests: only the solid blue line was tradable")
ax3.legend(loc="upper left", fontsize=8)
fig.tight_layout()
save(fig, "03_data_trap.png")
print(ac.round(2).to_string())
print(roll_table.round(2).to_string())
# Interpretation (left): the FRED spot prices for Brent (London) and WTI (New York) are assessed
# at different times of the day. News that arrives in between moves only one of the two prices and
# is "corrected" the next day. This asynchronous noise looks like fast mean reversion (strongly
# negative autocorrelation). Futures settle at almost the same time, so it largely disappears.
# (Middle): the continuous futures series switch to the next contract after each expiry. On these
# roll days the spread moves 1.7 to 2.9 times as much as on other days, a jump that no trader
# holding real contracts could have earned. (Right): the spot backtest is a mirage, and counting
# the roll jumps as P&L would also overstate the futures result. All further results are roll-corrected.
