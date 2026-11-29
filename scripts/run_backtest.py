"""Part 2: trading the spread with an OU s-score rule on Brent and WTI futures.

Honest protocol:
    development period 2008-2016  -> choose the rule (entry, exit, window) here only
    test period        2017-2026  -> run the chosen rule ONCE, no further tuning
    Monte Carlo                     -> what Sharpe ratio would the rule earn if the spread really
                                      were an OU process? Compare with reality.

Units: returns in percent of the value of one leg (1,000 bbl x Brent price at the previous close),
added up over time (constant position size). See src/spreadarb/strategy.py.
Futures roll days carry no P&L (see src/spreadarb/futures.py).

Figures
    04_strategy_in_action.png   one year of trading: bands, positions, trades
    05_parameter_grid.png       development Sharpe ratio for entry x exit, and the window
    06_backtest.png             cumulative and yearly returns, development vs. test
    07_monte_carlo.png          Sharpe ratio in an OU world vs. the real periods
    08_april_2020.png           the worst trade, day by day
    09_sharpe_confidence.png    bootstrap confidence intervals of all variants
Tables
    results/backtest.md

Run from the project root:
    python scripts/run_backtest.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from spreadarb.data import load_futures, spread
from spreadarb.futures import expiry_block, roll_days, wti_last_trading_days
from spreadarb.ou import rolling_ou, simulate_OU
from spreadarb.plotting import (AQUA, AXIS, BLUE, VIOLET, C_BRENT, C_FUT, C_LONG, C_MODEL, C_SHORT, C_SPREAD, C_WTI,
                                INK, INK2, ORANGE, SHADE, save, set_style)
from spreadarb.stats import block_bootstrap_sharpe
from spreadarb.strategy import BARRELS, Rule, backtest, performance, positions, trade_list

ROOT = Path(__file__).resolve().parents[1]
DEV, TEST = ("2008", "2016"), ("2017", "2026")
FILTER_DAYS = 5                      # expiry filter: flat in the last 5 business days before WTI expiry

prices = load_futures()
brent = prices["brent"]
fut = spread(prices)
rule = Rule()                        # entry 2.5, exit 1.0, stop 4.0, window 126, half-life <= 60
bt = backtest(fut, rule, brent)
trades = trade_list(bt)
set_style()


def sharpe(ret):
    return ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0.0


# ======================================================================================
# Figure 4: the strategy in action (2022) - and why a naive backtest is fooled by contract rolls
# ======================================================================================
bt_noroll = backtest(fut, rule, brent, roll_adjust=False)      # same positions, naive P&L
year = bt.loc["2022"]
rolls_2022 = roll_days(fut.index)["2022"]
rolls_2022 = rolls_2022[rolls_2022].index
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, height_ratios=[1.6, 1])
mu, sd = year["mu"], year["sigma_eq"]
ax1.fill_between(year.index, mu - rule.entry * sd, mu + rule.entry * sd, color=SHADE, lw=0,
                 label=f"mu +/- {rule.entry} sigma_eq (entry)")
ax1.plot(year.index, mu, color=INK2, lw=0.8, ls="--", label="Rolling OU mean mu")
ax1.plot(year.index, year["spread"], color=C_SPREAD, lw=1.0, label="Brent - WTI (front months)")
for d in rolls_2022:
    for ax in (ax1, ax2):
        ax.axvline(d, color=ORANGE, lw=0.7, alpha=0.7, zorder=0)
for _, t in trades[(trades["entry"].dt.year == 2022)].iterrows():
    color = C_SHORT if t["direction"] < 0 else C_LONG
    ax1.axvspan(t["entry"], t["exit"], color=color, alpha=0.18, lw=0)
    # position is taken at the close BEFORE the entry date and closed at the close of the exit date
    e_day = bt.index[bt.index.get_loc(t["entry"]) - 1]
    ax1.plot(e_day, bt.loc[e_day, "spread"], marker="v" if t["direction"] < 0 else "^", ms=8,
             color=color, mec="white", mew=0.8)
    ax1.plot(t["exit"], bt.loc[t["exit"], "spread"], marker="o", ms=6, color=INK, mec="white", mew=0.8)
    naive = 100 * bt_noroll["ret"].loc[t["entry"]:t["exit"]].sum()
    ax1.text(t["exit"] + pd.Timedelta(days=2), bt.loc[t["exit"], "spread"] - 0.4,
             f"naive {naive + 0:+.1f}%\nreal {round(t['return_pct'], 1) + 0:+.1f}%", fontsize=7.5, color=INK2, ha="left", va="top")
ax1.plot([], [], marker="v", ls="", color=C_SHORT, ms=8, label="Sell spread")
ax1.plot([], [], marker="o", ls="", color=INK, ms=6, label="Close position")
ax1.plot([], [], color=ORANGE, lw=0.9, label="Roll day (series switches contract)")
ax1.set_ylim(-3, 13)
ax1.set_ylabel("Spread, USD per barrel")
ax1.set_title("2022: the spikes came right before Brent expiry; the 'reversion' was the switch to the next contract")
ax1.legend(loc="upper left", fontsize=8, ncol=3)

ax2.plot(year.index, year["s_score"], color=C_SPREAD, lw=0.9)
for level, txt in [(rule.entry, "entry"), (rule.exit, "exit"), (rule.stop, "stop")]:
    for sign in (1, -1):
        ax2.axhline(sign * level, color=INK2, lw=0.6, ls=":" if txt != "entry" else "--")
    ax2.text(year.index[-1], level, f" {txt} {level:g}", fontsize=8, color=INK2, va="center")
ax2.fill_between(year.index, -5, 5, where=year["position"] != 0, color=C_SHORT, alpha=0.18, lw=0)
ax2.set_ylim(-5, 5)
ax2.set_ylabel("s-score (no unit)")
ax2.set_title("s-score = (spread - mu) / sigma_eq, estimated on the previous 126 days only")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.tight_layout()
save(fig, "04_strategy_in_action.png")
# Interpretation: the rule works as designed: whenever the s-score exceeds 2.5 it sells the
# spread and closes the position below 1. But in 2022 the Brent market was in steep
# backwardation (prompt oil much more expensive than later delivery). The expiring Brent contract
# rose sharply in its last days (end of February, May, June, July), the spread spiked, and on
# the next day the continuous series simply switched to the cheaper next contract. A naive
# backtest books this switch as a profit ("naive" returns). A trader who really held the
# expiring contract had to roll it at its high price and earned nothing from the "reversion"
# ("real" returns, roll days without P&L).

# ======================================================================================
# Figure 5: choose the parameters on the development period only
# ======================================================================================
entries = [1.5, 2.0, 2.5, 3.0]
exits = [0.0, 0.5, 1.0, 1.5]
grid = pd.DataFrame(index=entries, columns=exits, dtype=float)
for e in entries:
    for x in exits:
        grid.loc[e, x] = sharpe(backtest(fut, Rule(entry=e, exit=x), brent)["ret"][DEV[0]:DEV[1]])
windows = [42, 63, 126, 189, 252, 378]
win_sharpe = [sharpe(backtest(fut, Rule(window=w), brent)["ret"][DEV[0]:DEV[1]]) for w in windows]

diverging = LinearSegmentedColormap.from_list("div", [ORANGE, "#fbd3c0", "#efefef", "#9dc8f7", "#1757ac"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=[1, 1.1])
im = ax1.imshow(grid.to_numpy(), cmap=diverging, norm=TwoSlopeNorm(vcenter=0, vmin=-0.5, vmax=0.5),
                origin="lower", aspect="auto")
for i, e in enumerate(entries):
    for j, x in enumerate(exits):
        v = grid.loc[e, x]
        ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                 color="white" if v > 0.33 else INK)
i0, j0 = entries.index(rule.entry), exits.index(rule.exit)
ax1.add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, ec=INK, lw=2))
ax1.set_xticks(range(len(exits)), [f"{x:g}" for x in exits])
ax1.set_yticks(range(len(entries)), [f"{e:g}" for e in entries])
ax1.set_xlabel("Exit when |s-score| falls below")
ax1.set_ylabel("Enter when |s-score| exceeds")
ax1.set_title("Development Sharpe ratio 2008-16 (window 126 days)")
ax1.grid(False)
fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02).outline.set_visible(False)

ax2.bar(range(len(windows)), win_sharpe, color=[C_FUT if w == rule.window else "#9dc8f7" for w in windows],
        width=0.6)
for i, v in enumerate(win_sharpe):
    ax2.text(i, v + (0.01 if v >= 0 else -0.01), f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
             fontsize=9, color=INK2)
ax2.set_xticks(range(len(windows)), [f"{w}\n({w / 21:.0f} m)" for w in windows])
ax2.set_xlabel("Estimation window in trading days (months)")
ax2.set_ylabel("Development Sharpe ratio")
ax2.set_title("Estimation window (entry 2.5, exit 1.0)")
ax2.axhline(0, color=INK2, lw=0.6)
fig.tight_layout()
save(fig, "05_parameter_grid.png")
# Interpretation: the rule (entry 2.5, exit 1.0, window 126 days) was chosen on the development
# period before the roll problem was found. After the roll correction, the grid shows no robust
# region: neighbouring cells jump between -0.5 and +0.4 and the average cell is slightly negative.
# Picking the best cell now would mean optimising on noise, so the rule is kept unchanged. The
# honest reading: on correctly measured futures data the development period already shows at
# best a small, fragile edge.

# ======================================================================================
# Figure 6: development vs. test
# ======================================================================================
bt_filter = backtest(fut, Rule(expiry_buffer=FILTER_DAYS), brent)
ret = bt["ret"]["2008":]
ret_filter = bt_filter["ret"]["2008":]
april = trades[(trades["entry"] >= "2020-04-01") & (trades["entry"] <= "2020-04-30")].iloc[0]
in_april = (ret.index >= april["entry"]) & (ret.index <= april["exit"])
ret_ex = ret.where(~in_april, 0.0)        # hindsight sensitivity: as if this one trade had not happened


def n_trades(tl, a, b):
    return int(((tl["entry"] >= a) & (tl["entry"] <= f"{b}-12-31")).sum())


tl_filter = trade_list(bt_filter)
bt_z = backtest(fut, Rule(model="zscore"), brent)     # benchmark: plain rolling z-score, no OU model
tl_z = trade_list(bt_z)
tl_noroll = trade_list(bt_noroll)

# every variant: (daily returns of the period, number of trades)
variants = {
    "Development 2008-2016": (ret[DEV[0]:DEV[1]], n_trades(trades, *DEV)),
    "Test 2017-2026": (ret[TEST[0]:TEST[1]], n_trades(trades, *TEST)),
    "Test without the April 2020 trade (hindsight)": (ret_ex[TEST[0]:TEST[1]], n_trades(trades, *TEST) - 1),
    "Development, WITHOUT roll correction (naive)": (bt_noroll["ret"][DEV[0]:DEV[1]], n_trades(tl_noroll, *DEV)),
    "Development, z-score benchmark": (bt_z["ret"][DEV[0]:DEV[1]], n_trades(tl_z, *DEV)),
    "Test, z-score benchmark": (bt_z["ret"][TEST[0]:TEST[1]], n_trades(tl_z, *TEST)),
    "Development, expiry filter": (ret_filter[DEV[0]:DEV[1]], n_trades(tl_filter, *DEV)),
    "Test, expiry filter": (ret_filter[TEST[0]:TEST[1]], n_trades(tl_filter, *TEST)),
}
for c in [0.0, 0.05]:
    r_c = backtest(fut, Rule(cost=c), brent)["ret"]
    variants[f"Test, costs {c:.2f} $/bbl per leg"] = (r_c[TEST[0]:TEST[1]], n_trades(trades, *TEST))

rows = {}
for name, (r_, n_) in variants.items():
    lo_ci, hi_ci = block_bootstrap_sharpe(r_)
    rows[name] = performance(r_) | {"Sharpe 95% CI": f"[{lo_ci:.2f}, {hi_ci:.2f}]", "Trades": n_}
table = pd.DataFrame(rows).T
yearly = 100 * ret.groupby(ret.index.year).sum()
yearly_filter = 100 * ret_filter.groupby(ret_filter.index.year).sum()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.4), height_ratios=[1.5, 1])
cum, cum_f = 100 * ret.cumsum(), 100 * ret_filter.cumsum()
ax1.axvspan(pd.Timestamp("2017-01-01"), ret.index[-1], color=SHADE, lw=0, zorder=0)
ax1.plot(cum_f.index, cum_f, color=AQUA, lw=1.3, label=f"With expiry filter (flat {FILTER_DAYS} days before WTI expiry)")
ax1.plot(cum.index, cum, color=C_FUT, lw=1.4, label="Strategy as chosen on 2008-2016")
ax1.axhline(0, color=INK2, lw=0.6)
top = max(cum.max(), cum_f.max())
ax1.text(pd.Timestamp("2008-03-01"), top + 30, "DEVELOPMENT 2008-2016\nrule chosen here",
         fontsize=9, color=INK2, va="top")
ax1.text(pd.Timestamp("2017-03-01"), top + 30, "TEST 2017-2026\nrule run once, no tuning",
         fontsize=9, color=INK2, va="top")
lo = cum[april["exit"]]
ax1.annotate(f"April 2020: short the spread,\nthen WTI futures fell to -$37\nat expiry: "
             f"{april['return_pct']:+.0f}% in {april['days']} days",
             xy=(april["exit"], lo), xytext=(pd.Timestamp("2017-02-01"), lo + 45), fontsize=8.5,
             color=INK, va="center", ha="left",
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, relpos=(1.0, 0.2)))
for s_ in (cum, cum_f):
    ax1.text(s_.index[-1], s_.iloc[-1], f" {s_.iloc[-1]:+.0f}%", fontsize=8, color=INK2, va="center")
ax1.set_ylim(lo - 20, top + 40)
ax1.set_ylabel("Cumulative return, % of the Brent leg\n(sum of daily returns)")
ax1.set_title("Modest gains, then one catastrophic week: picking up nickels in front of a steamroller")
ax1.legend(loc="lower left", fontsize=8)

clip = -25
x = np.arange(len(yearly))
for xs, vals, color, label in [(x - 0.2, yearly, C_FUT, "Strategy"), (x + 0.2, yearly_filter, AQUA, "With expiry filter")]:
    ax2.bar(xs, vals.clip(lower=clip), width=0.38, color=color, label=label)
    for xi, v in zip(xs, vals):
        if v < clip:
            ax2.text(xi, clip - 1, f"{v:.0f}%\n(bar cut)", ha="center", va="top", fontsize=7.5, color=INK)
ax2.axhline(0, color=INK2, lw=0.6)
ax2.axvline(list(yearly.index).index(2016) + 0.5, color=INK2, lw=0.6, ls="--")
ax2.set_ylim(clip - 12, max(yearly.max(), yearly_filter.max()) + 4)
ax2.set_xticks(x, [str(y) for y in yearly.index], fontsize=8)
ax2.set_ylabel("Return per year, %")
ax2.set_title(f"Return per calendar year: positive in {int((yearly > 0).sum())} of {len(yearly)} years")
ax2.legend(loc="lower left", fontsize=8, ncol=2)
ax2.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "06_backtest.png")
# Interpretation: in the development period the rule earns about 1% per year on the value of
# the Brent leg (Sharpe ratio about 0.2). In the test period most years are small gains or
# losses around zero, but a single trade in April 2020 lost almost twice the value of the Brent leg: WTI fell
# from about $18 to -$37 within one day while the rule was long WTI (short the spread). The
# expiry filter, a standard operational rule for a desk, removes this loss completely, but it
# also removes most of the gains, because many of the profitable trades fall into the days
# before expiry when the spread is most volatile. There is no free lunch.

# ======================================================================================
# Figure 7: Monte Carlo - how would the rule perform if the spread really were OU?
# ======================================================================================
# OU parameters typical of the development period: median of the rolling estimates
dev_est = bt.loc[DEV[0]:DEV[1]]
half_life = dev_est["half_life"].median()
sigma_eq = dev_est["sigma_eq"].median()
lamb = np.log(2) / half_life
sigma = sigma_eq * np.sqrt(2 * lamb)
T = len(ret[TEST[0]:TEST[1]]) + rule.window       # same length as the test period (+ warm-up)
N = 1000


def simulated_sharpes(X):
    """Run the rule (same estimation, thresholds and costs) on every simulated path.
    The simulated spread has no price level, so the position size is kept constant; the Sharpe
    ratio does not depend on the unit."""
    est = rolling_ou(X, rule.window)
    pos = positions(est["s_score"], est["half_life"], rule)
    dX = np.diff(X, axis=1, prepend=X[:, :1])
    trades_ = np.abs(np.diff(pos, axis=1, prepend=0))
    pnl_ = (pos * dX - trades_ * rule.cost * 2)[:, rule.window:] * BARRELS
    sd_ = pnl_.std(axis=1)
    return np.where(sd_ > 0, pnl_.mean(axis=1) / np.where(sd_ > 0, sd_, 1) * np.sqrt(252), 0.0)


# World 1: the spread is exactly an OU process with constant parameters
X_ou = simulate_OU(0.0, T, lamb, 0.0, sigma, N, T, seed=7)

# World 2: the same OU process, but the long-run level mu shifts about twice a year by a random
# amount (standard deviation 2 sigma_eq), like a new pipeline, a refinery outage or a sanction
rng = np.random.default_rng(8)
shifts = (rng.random((N, T)) < 2 / 252) * rng.normal(0, 2 * sigma_eq, size=(N, T))
mu_path = np.cumsum(shifts, axis=1)
b = np.exp(-lamb)
sd = sigma * np.sqrt((1 - b**2) / (2 * lamb))
X_shift = np.zeros((N, T + 1))
for i in range(T):
    X_shift[:, i + 1] = mu_path[:, i] + (X_shift[:, i] - mu_path[:, i]) * b + sd * rng.normal(size=N)

sr_ou = simulated_sharpes(X_ou)
sr_shift = simulated_sharpes(X_shift)
sr_dev = sharpe(ret[DEV[0]:DEV[1]])
sr_test = sharpe(ret[TEST[0]:TEST[1]])
sr_test_ex = sharpe(ret_ex[TEST[0]:TEST[1]])

fig, (ax0, ax) = plt.subplots(1, 2, figsize=(13, 4.8), width_ratios=[1, 1.8])
days = np.arange(600)
ax0.plot(days, X_shift[0, :600], color=BLUE, lw=0.9, label="OU with level shifts")
ax0.plot(days, mu_path[0, :600], color=INK2, lw=1.0, ls="--", label="its shifting mean mu")
ax0.plot(days, X_ou[0, :600] - 14, color=C_MODEL, lw=0.9, label="Pure OU (shifted down for display)")
ax0.set_xlabel("Trading days")
ax0.set_ylabel("Simulated spread, USD per barrel")
ax0.set_title("Two simulated worlds")
ax0.legend(loc="upper left", fontsize=8)
ax0.set_yticks([])

bins = np.linspace(-1.0, 1.6, 53)
for sr_, color, label in [(sr_ou, C_MODEL, f"Pure OU (median {np.median(sr_ou):.2f})"),
                          (sr_shift, BLUE, f"OU with level shifts (median {np.median(sr_shift):.2f})")]:
    ax.hist(sr_, bins=bins, color=color, alpha=0.25, lw=0)
    ax.hist(sr_, bins=bins, color=color, histtype="step", lw=1.6, label=label)
ymax = ax.get_ylim()[1]
for v, txt, ls, ha, y in [(sr_dev, f"Development \n2008-16: {sr_dev:.2f} ", ":", "right", 0.80),
                          (sr_test_ex, f" Test without\n April 2020: {sr_test_ex:.2f}", "--", "left", 0.97),
                          (sr_test, f"Test \n2017-26: {sr_test:.2f} ", "-", "right", 0.97)]:
    ax.axvline(v, color=INK, lw=1.1, ls=ls)
    ax.text(v, ymax * y, txt, fontsize=8.5, color=INK, va="top", ha=ha,
            bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
ax.set_xlabel("Annualised Sharpe ratio of the rule over one simulated test period (about 10 years)")
ax.set_ylabel("Number of simulated paths")
ax.set_title("Monte Carlo: 1,000 paths per world vs. the real Sharpe ratios")
ax.set_xlim(-1.0, 1.6)
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
save(fig, "07_monte_carlo.png")
# Interpretation: with OU parameters typical of the development period (half-life about 10 days),
# the rule would earn a Sharpe ratio of about 0.6 in a pure OU world, and only 1% of the paths
# would lose money. The real development Sharpe ratio (about 0.2) is in the lower tail of this
# world, but typical for World 2, in which the mean shifts about twice a year: the rule then
# keeps betting on a level that no longer exists. With April 2020 the test Sharpe ratio lies below the 5% quantile of
# both worlds: a Gaussian model does not produce a day like that. Model risk, not estimation
# noise, is the main risk of the strategy.

mc = pd.DataFrame({"Median Sharpe": [np.median(sr_ou), np.median(sr_shift)],
                   "5% quantile": [np.quantile(sr_ou, 0.05), np.quantile(sr_shift, 0.05)],
                   "95% quantile": [np.quantile(sr_ou, 0.95), np.quantile(sr_shift, 0.95)],
                   "Share of paths with Sharpe > 0": [(sr_ou > 0).mean(), (sr_shift > 0).mean()]},
                  index=["Pure OU", "OU with level shifts (2 per year, sd 2 sigma_eq)"])

# ======================================================================================
# Figure 8: April 2020, day by day
# ======================================================================================
a, b = "2020-03-02", "2020-05-15"
win = bt.loc[a:b]
p = prices.loc[a:b]
expiry = wti_last_trading_days(a, b, fut.index)
expiry = expiry[(expiry >= a) & (expiry <= b)]
may_expiry = expiry[expiry.month == 4][0]
blocked = expiry_block(fut.index, FILTER_DAYS).loc[a:b]
decision_day = bt.index[bt.index.get_loc(april["entry"]) - 1]

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True, height_ratios=[1, 1.2, 0.9])
for ax in (ax1, ax2, ax3):
    ax.fill_between(blocked.index, 0, 1, where=blocked, transform=ax.get_xaxis_transform(),
                    color=SHADE, lw=0, zorder=0, step="mid")
    ax.axvline(may_expiry, color=INK2, lw=0.7, ls="--")

ax1.plot(p.index, p["brent"], color=C_BRENT, lw=1.3, marker="o", ms=2.5, label="Brent front month")
ax1.plot(p.index, p["wti"], color=C_WTI, lw=1.3, marker="o", ms=2.5, label="WTI front month")
ax1.axhline(0, color=INK2, lw=0.6)
ax1.annotate(f"20 Apr: May WTI contract\nsettles at ${p.loc['2020-04-20', 'wti']:.2f}",
             xy=(pd.Timestamp("2020-04-20"), p.loc["2020-04-20", "wti"]), xytext=(pd.Timestamp("2020-04-25"), -28),
             fontsize=8.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax1.text(may_expiry, 52, " last trading day\n of the May contract", fontsize=8, color=INK2, va="top")
ax1.set_ylabel("USD per barrel")
ax1.set_title("Prices: storage at Cushing was full, nobody wanted to take delivery of the expiring WTI contract")
ax1.legend(loc="upper right", fontsize=8)

band = win.loc[:"2020-04-20"]          # after the jump the rolling estimates are meaningless
ax2.fill_between(band.index, band["mu"] - rule.stop * band["sigma_eq"], band["mu"] + rule.stop * band["sigma_eq"],
                 color="#dce9f9", lw=0, label=f"mu +/- {rule.stop} sigma_eq (stop)")
ax2.fill_between(band.index, band["mu"] - rule.entry * band["sigma_eq"], band["mu"] + rule.entry * band["sigma_eq"],
                 color="#b6d5f8", lw=0, label=f"mu +/- {rule.entry} sigma_eq (entry)")
ax2.plot(win.index, win["spread"], color=C_SPREAD, lw=1.2, marker="o", ms=2.5, label="Brent - WTI")
ax2.axvspan(april["entry"], april["exit"], color=C_SHORT, alpha=0.18, lw=0)
ax2.plot(decision_day, bt.loc[decision_day, "spread"], marker="v", ms=9, color=C_SHORT, mec="white")
ax2.annotate(f"{decision_day:%d %b}: s-score {bt.loc[april['entry'], 's_score']:.2f} > {rule.entry}\n"
             "-> sell the spread", xy=(decision_day, bt.loc[decision_day, "spread"]),
             xytext=(pd.Timestamp("2020-03-20"), 30), fontsize=8.5, color=INK,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax2.annotate("20 Apr: spread jumps by $53 to $63.\nThe stop (|s| > 4) closes the position\n"
             "at this close, after the loss.", xy=(pd.Timestamp("2020-04-20"), win.loc["2020-04-20", "spread"]),
             xytext=(pd.Timestamp("2020-04-28"), 45), fontsize=8.5, color=INK,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax2.set_ylim(-5, 70)
ax2.set_ylabel("Spread, USD per barrel")
ax2.set_title("The rule did what it was built to do: sell a spread that looked too high")
ax2.legend(loc="upper left", fontsize=8)

ax3.bar(win.index, 100 * win["ret"], color=[C_FUT if v >= 0 else ORANGE for v in win["ret"]], width=0.8)
worst = win["ret"].idxmin()
ax3.text(worst - pd.Timedelta(days=1), 100 * win.loc[worst, "ret"] + 8,
         f"{100 * win.loc[worst, 'ret']:.0f}% in one day ", fontsize=8.5, color=INK, va="bottom", ha="right")
ax3.axhline(0, color=INK2, lw=0.6)
ax3.set_ylabel("Daily return, % of the Brent leg")
ax3.set_title("Strategy return per day (grey: days on which the expiry filter would have kept the book flat)")
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout()
save(fig, "08_april_2020.png")
# Interpretation: on 13 April the spread was 2.5 equilibrium standard deviations above its
# six-month mean and the rule sold it, i.e. bought WTI and sold Brent. Five trading days later,
# one day before its last trading day, the May WTI contract collapsed to -$37: holders of long
# positions had to pay to get rid of oil they could not store. The spread jumped by $53 between
# two closes, which is about 30 equilibrium standard deviations. A daily stop-loss cannot protect
# against a jump: it closed the position one close too late. The grey bands show the expiry filter:
# it would have blocked this trade, because the entry already lay inside the five days before expiry.

# ======================================================================================
# Figure 9: how certain are these Sharpe ratios? Block-bootstrap confidence intervals
# ======================================================================================
show = [("Development 2008-2016, naive (roll jumps as P&L)", "Development, WITHOUT roll correction (naive)", ORANGE),
        ("Development 2008-2016, OU rule", "Development 2008-2016", BLUE),
        ("Development 2008-2016, z-score benchmark", "Development, z-score benchmark", VIOLET),
        ("Development 2008-2016, expiry filter", "Development, expiry filter", AQUA),
        ("Test 2017-2026, OU rule", "Test 2017-2026", BLUE),
        ("Test 2017-2026, without April 2020 (hindsight)", "Test without the April 2020 trade (hindsight)", BLUE),
        ("Test 2017-2026, z-score benchmark", "Test, z-score benchmark", VIOLET),
        ("Test 2017-2026, expiry filter", "Test, expiry filter", AQUA)]
fig, ax = plt.subplots(figsize=(11, 5))
q05, q95 = np.quantile(sr_ou, [0.05, 0.95])
ax.axvspan(q05, q95, color=SHADE, lw=0, zorder=0)
ax.text((q05 + q95) / 2, len(show) - 0.35, "grey: 90% range of the rule in a perfect OU world",
        ha="center", va="center", fontsize=8, color=INK2)
ax.axvline(0, color=INK2, lw=0.8)
for i, (label, key, color) in enumerate(show):
    r_ = variants[key][0]
    lo_ci, hi_ci = block_bootstrap_sharpe(r_)
    sr_ = sharpe(r_)
    ax.plot([lo_ci, hi_ci], [i, i], color=color, lw=2.2, solid_capstyle="round")
    ax.plot(sr_, i, marker="o", ms=7, color=color, mec="white", mew=1.2)
    ax.text(hi_ci + 0.04, i, f"{sr_:+.2f}  [{lo_ci:+.2f}, {hi_ci:+.2f}]", va="center", fontsize=8, color=INK2)
ax.axhline(3.5, color=AXIS, lw=0.8)
ax.set_yticks(range(len(show)), [label for label, _, _ in show], fontsize=9)
ax.invert_yaxis()
ax.set_ylim(len(show) - 0.1, -0.6)
ax.set_xlim(-1.4, 2.1)
ax.set_xlabel("Annualised Sharpe ratio with 95% block-bootstrap confidence interval (blocks of 21 days)")
ax.set_title("Only the naive backtest looks significant, and its edge is an artefact of contract rolls")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "09_sharpe_confidence.png")
# Interpretation: the dots are the Sharpe ratios of the tables, the bars show what else could
# have come out with the same daily returns in a different order (moving-block bootstrap). The
# only interval that excludes zero is the naive development backtest: the roll artefact does not
# just inflate the Sharpe ratio, it even makes it look statistically significant. Every
# roll-corrected variant contains zero: with about two trades a year, the data cannot separate a
# small edge from luck. The OU rule beats the plain z-score in the development period (0.22 vs.
# -0.02), mainly because its half-life filter keeps it out of non-mean-reverting regimes such as
# 2011-13, but the difference is far inside the confidence intervals.

fmt = table.copy()
for c in ["Return per year (%)", "Volatility per year (%)", "Max drawdown (%)", "Worst day (%)"]:
    fmt[c] = fmt[c].map(lambda v: f"{v:.1f}")
fmt["Sharpe ratio"] = fmt["Sharpe ratio"].map(lambda v: f"{v:.2f}")
fmt = fmt[["Return per year (%)", "Volatility per year (%)", "Sharpe ratio", "Sharpe 95% CI",
           "Max drawdown (%)", "Worst day (%)", "Profitable years", "Trades"]]
text = ("## Rule\n\n" + f"window {rule.window} days, entry |s| > {rule.entry}, exit |s| < {rule.exit}, "
        f"stop |s| > {rule.stop}, half-life <= {rule.max_half_life:g} days, costs {rule.cost} $/bbl per leg. "
        f"Expiry filter: flat from {FILTER_DAYS} business days before WTI expiry to the roll day.\n\n"
        "Unit: returns in % of the value of the Brent leg (1,000 bbl x Brent price at the previous close), "
        "summed over time. No P&L on futures roll days.\n\n"
        "## Futures backtest\n\n" + fmt.to_markdown() +
        "\n\n## Development grid: Sharpe ratio (rows entry, columns exit)\n\n" + grid.round(2).to_markdown() +
        "\n\n## Monte Carlo (OU parameters = median development estimates: "
        f"half-life {half_life:.1f} days, sigma_eq {sigma_eq:.2f} $/bbl)\n\n" + mc.round(2).to_markdown() +
        "\n\n## Return per year (%)\n\n" + pd.DataFrame({"Strategy": yearly, "Expiry filter": yearly_filter})
        .round(1).T.to_markdown() +
        "\n\n## Trades\n\n" + trades.assign(entry=trades["entry"].dt.date, exit=trades["exit"].dt.date)
        .drop(columns="pnl").round(2).to_markdown(index=False) + "\n")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "backtest.md").write_text(text)
print(text)
