"""Part 2: trading the spread with an OU s-score rule on Brent and WTI futures.

Honest protocol:
    development period 2008-2016  -> choose the rule (entry, exit, window) here only
    test period        2017-2026  -> run the chosen rule ONCE, no further tuning
    Monte Carlo                     -> what Sharpe ratio would the rule earn if the spread really
                                      were an OU process? Compare with reality.

Figures
    04_strategy_in_action.png   one year of trading: bands, positions, trades
    05_parameter_grid.png       development Sharpe ratio for entry x exit, and the window
    06_backtest.png             cumulative and yearly P&L, development vs. test
    07_monte_carlo.png          Sharpe ratio in an OU world vs. the real test period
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
from spreadarb.ou import rolling_ou, simulate_OU
from spreadarb.plotting import (BLUE, C_FUT, C_LONG, C_MODEL, C_SHORT, C_SPREAD, INK, INK2, ORANGE,
                                SHADE, save, set_style)
from spreadarb.strategy import BARRELS, Rule, backtest, performance, positions, trade_list

ROOT = Path(__file__).resolve().parents[1]
DEV, TEST = ("2008", "2016"), ("2017", "2026")

fut = spread(load_futures())
rule = Rule()                       # entry 2.5, exit 1.0, stop 4.0, window 126, half-life <= 60
bt = backtest(fut, rule)
trades = trade_list(bt)
set_style()


def sharpe(pnl):
    return pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else 0.0


# ======================================================================================
# Figure 4: the strategy in action (2022, the year of the Russia shock)
# ======================================================================================
year = bt.loc["2022"]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True, height_ratios=[1.6, 1])
mu, sd = year["mu"], year["sigma_eq"]
ax1.fill_between(year.index, mu - rule.entry * sd, mu + rule.entry * sd, color=SHADE, lw=0,
                 label=f"mu +/- {rule.entry} sigma_eq (entry)")
ax1.plot(year.index, mu, color=INK2, lw=0.8, ls="--", label="Rolling OU mean mu")
ax1.plot(year.index, year["spread"], color=C_SPREAD, lw=1.0, label="Brent - WTI futures")
for _, t in trades[(trades["entry"].dt.year == 2022)].iterrows():
    color = C_SHORT if t["direction"] < 0 else C_LONG
    ax1.axvspan(t["entry"], t["exit"], color=color, alpha=0.18, lw=0)
    # position is taken at the close BEFORE the entry date and closed at the close of the exit date
    e_day = bt.index[bt.index.get_loc(t["entry"]) - 1]
    ax1.plot(e_day, bt.loc[e_day, "spread"], marker="v" if t["direction"] < 0 else "^", ms=8,
             color=color, mec="white", mew=0.8)
    ax1.plot(t["exit"], bt.loc[t["exit"], "spread"], marker="o", ms=6, color=INK, mec="white", mew=0.8)
    ax1.text(t["exit"], bt.loc[t["exit"], "spread"] - 0.6, f"{t['pnl'] / 1000:+.1f}k", fontsize=8,
             color=INK2, ha="left", va="top")
ax1.plot([], [], marker="v", ls="", color=C_SHORT, ms=8, label="Sell spread (Brent rich)")
ax1.plot([], [], marker="o", ls="", color=INK, ms=6, label="Close position")
ax1.set_ylabel("USD per barrel")
ax1.set_title("2022: every time Brent became too expensive relative to WTI, the rule sold the spread")
ax1.legend(loc="upper right", fontsize=8, ncol=2)

ax2.plot(year.index, year["s_score"], color=C_SPREAD, lw=0.9)
for level, txt in [(rule.entry, "entry"), (rule.exit, "exit"), (rule.stop, "stop")]:
    for sign in (1, -1):
        ax2.axhline(sign * level, color=INK2, lw=0.6, ls=":" if txt != "entry" else "--")
    ax2.text(year.index[-1], level, f" {txt} {level:g}", fontsize=8, color=INK2, va="center")
ax2.fill_between(year.index, -5, 5, where=year["position"] != 0, color=C_SHORT, alpha=0.18, lw=0)
ax2.set_ylim(-5, 5)
ax2.set_ylabel("s-score")
ax2.set_title("s-score = (spread - mu) / sigma_eq, estimated on the previous 126 days only")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.tight_layout()
save(fig, "04_strategy_in_action.png")
# Interpretation: after the Russian invasion, European buyers replaced Russian crude by US WTI
# and Brent repeatedly spiked relative to WTI. Each spike pushed the s-score above +2.5, the
# rule sold the spread and closed it once the s-score fell below 1, usually within a week
# (the half-life in 2022 was about four days). Five trades, five winners.

# ======================================================================================
# Figure 5: choose the parameters on the development period only
# ======================================================================================
entries = [1.5, 2.0, 2.5, 3.0]
exits = [0.0, 0.5, 1.0, 1.5]
grid = pd.DataFrame(index=entries, columns=exits, dtype=float)
for e in entries:
    for x in exits:
        r = Rule(entry=e, exit=x)
        grid.loc[e, x] = sharpe(backtest(fut, r)["pnl"][DEV[0]:DEV[1]])
windows = [42, 63, 126, 189, 252, 378]
win_sharpe = [sharpe(backtest(fut, Rule(window=w))["pnl"][DEV[0]:DEV[1]]) for w in windows]

diverging = LinearSegmentedColormap.from_list("div", [ORANGE, "#fbd3c0", "#efefef", "#9dc8f7", "#1757ac"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=[1, 1.1])
im = ax1.imshow(grid.to_numpy(), cmap=diverging, norm=TwoSlopeNorm(vcenter=0, vmin=-0.7, vmax=0.7),
                origin="lower", aspect="auto")
for i, e in enumerate(entries):
    for j, x in enumerate(exits):
        v = grid.loc[e, x]
        ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                 color="white" if v > 0.45 else INK)
i0, j0 = entries.index(rule.entry), exits.index(rule.exit)
ax1.add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, ec=INK, lw=2))
ax1.set_xticks(range(len(exits)), [f"{x:g}" for x in exits])
ax1.set_yticks(range(len(entries)), [f"{e:g}" for e in entries])
ax1.set_xlabel("Exit when |s-score| falls below")
ax1.set_ylabel("Enter when |s-score| exceeds")
ax1.set_title("Development Sharpe ratio 2008-2016 (window 126 days)")
ax1.grid(False)
fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02).outline.set_visible(False)

ax2.bar(range(len(windows)), win_sharpe, color=[C_FUT if w == rule.window else "#9dc8f7" for w in windows],
        width=0.6)
for i, v in enumerate(win_sharpe):
    ax2.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=INK2)
ax2.set_xticks(range(len(windows)), [f"{w}\n({w / 21:.0f} m)" for w in windows])
ax2.set_xlabel("Estimation window in trading days (months)")
ax2.set_ylabel("Development Sharpe ratio")
ax2.set_title("Estimation window: mostly a second-order choice")
ax2.axhline(0, color=INK2, lw=0.6)
fig.tight_layout()
save(fig, "05_parameter_grid.png")
# Interpretation: the result is not a single lucky cell. Exiting at |s| = 1 instead of waiting
# for a full reversion to the mean (exit 0) is better for every entry level: the last part of
# the reversion is slow and noisy, so it is not worth the risk. Entry 2.5 / exit 1.0 is chosen,
# and its neighbours are similar, which makes overfitting less likely. The estimation window
# matters less: everything from two to eighteen months works similarly, except three months.
# Half a year is a standard compromise between noise (short windows) and adapting to new
# regimes (long windows), and it was fixed before looking at the test period.

# ======================================================================================
# Figure 6: development vs. test
# ======================================================================================
pnl = bt["pnl"]["2008":]
april = trades[(trades["entry"] >= "2020-04-01") & (trades["entry"] <= "2020-04-30")].iloc[0]
in_april = (pnl.index >= april["entry"]) & (pnl.index <= april["exit"])
pnl_ex = pnl.where(~in_april, 0.0)        # sensitivity: as if the April 2020 trade had not happened

rows = {}
for name, (a, b) in {"Development 2008-2016": DEV, "Test 2017-2026": TEST}.items():
    rows[name] = performance(pnl[a:b]) | {"Trades": int(((trades["entry"] >= a) & (trades["entry"] <= f"{b}-12-31")).sum())}
rows["Test without the April 2020 trade"] = performance(pnl_ex[TEST[0]:TEST[1]]) | {"Trades": rows["Test 2017-2026"]["Trades"] - 1}
for c in [0.0, 0.02, 0.05]:
    p = backtest(fut, Rule(cost=c))["pnl"]
    rows[f"Test, costs {c:.2f} $/bbl per leg"] = performance(p[TEST[0]:TEST[1]]) | {"Trades": rows["Test 2017-2026"]["Trades"]}
table = pd.DataFrame(rows).T
yearly = pnl.groupby(pnl.index.year).sum()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), height_ratios=[1.5, 1])
cum, cum_ex = pnl.cumsum() / 1000, pnl_ex.cumsum() / 1000
ax1.axvspan(pd.Timestamp("2017-01-01"), pnl.index[-1], color=SHADE, lw=0, zorder=0)
ax1.plot(cum_ex.index, cum_ex, color=C_FUT, lw=0.9, ls="--", label="Without the April 2020 trade")
ax1.plot(cum.index, cum, color=C_FUT, lw=1.4, label="Strategy (futures, after costs)")
ax1.axhline(0, color=INK2, lw=0.6)
ax1.text(pd.Timestamp("2008-03-01"), cum_ex.max() + 12, "DEVELOPMENT 2008-2016\nrule chosen here",
         fontsize=9, color=INK2, va="top")
ax1.text(pd.Timestamp("2017-03-01"), cum_ex.max() + 12, "TEST 2017-2026\nrule run once, no tuning",
         fontsize=9, color=INK2, va="top")
lo = cum[april["exit"]]
ax1.annotate(f"April 2020: short the spread,\nthen WTI futures fell to -$37\nat expiry: "
             f"{april['pnl'] / 1000:+.0f}k in {april['days']} days",
             xy=(april["exit"], lo), xytext=(pd.Timestamp("2017-02-01"), lo + 9), fontsize=8.5,
             color=INK, va="center", ha="left",
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, relpos=(1.0, 0.2)))
ax1.set_ylim(lo - 8, cum_ex.max() + 16)
for s_, name in [(cum, "Strategy"), (cum_ex, "Without Apr 2020")]:
    ax1.text(s_.index[-1], s_.iloc[-1], f" {s_.iloc[-1]:+.0f}k", fontsize=8, color=INK2, va="center")
ax1.set_ylabel("Cumulative P&L, thousand USD\n(1 spread = 1,000 bbl per leg)")
ax1.set_title("Small, steady gains and one catastrophic day: picking up nickels in front of a steamroller")
ax1.legend(loc="lower left", fontsize=8)

ax2.bar(yearly.index, yearly / 1000, color=[C_FUT if v >= 0 else ORANGE for v in yearly], width=0.7)
for y, v in yearly.items():
    ax2.text(y, v / 1000 + (1 if v >= 0 else -1), f"{v / 1000:+.1f}", ha="center",
             va="bottom" if v >= 0 else "top", fontsize=8, color=INK2)
ax2.axhline(0, color=INK2, lw=0.6)
ax2.axvline(2016.5, color=INK2, lw=0.6, ls="--")
ax2.set_ylim(min(yearly.min() / 1000 - 12, -60), max(yearly.max() / 1000 + 8, 10))
ax2.set_xticks(yearly.index, [str(y) for y in yearly.index], fontsize=8)
ax2.set_ylabel("P&L per year, thousand USD")
ax2.set_title(f"Profitable in {int((yearly > 0).sum())} of {len(yearly)} years")
ax2.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "06_backtest.png")
# Interpretation: in the development period the rule earns about $3k per year per spread with
# a Sharpe ratio of about 0.6. In the test period most years are positive too (2022: +$23k),
# but a single trade in April 2020 lost more than everything else earned. On 20 April 2020 the
# expiring May WTI contract fell to -$37 because storage at Cushing was full; the spread
# (Brent - WTI) exploded and the rule was short it. The stop-loss could not help: the move
# happened between two daily closes. This is the typical profile of a mean-reversion strategy:
# many small gains, rare large losses (negative skew). A real desk would roll out of the front
# month before expiry and limit position size; the backtest deliberately does not, to show the risk.

# ======================================================================================
# Figure 7: Monte Carlo - how would the rule perform if the spread really were OU?
# ======================================================================================
# OU parameters typical of the development period: median of the rolling estimates
dev_est = bt.loc[DEV[0]:DEV[1]]
half_life = dev_est["half_life"].median()
sigma_eq = dev_est["sigma_eq"].median()
lamb = np.log(2) / half_life
sigma = sigma_eq * np.sqrt(2 * lamb)
T = len(pnl[TEST[0]:TEST[1]]) + rule.window       # same length as the test period (+ warm-up)
N = 1000


def simulated_sharpes(X):
    """Run the rule (same estimation, thresholds and costs) on every simulated path."""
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
sr_dev = sharpe(pnl[DEV[0]:DEV[1]])
sr_test = sharpe(pnl[TEST[0]:TEST[1]])
sr_test_ex = sharpe(pnl_ex[TEST[0]:TEST[1]])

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
for v, txt, y, ls, ha in [(sr_dev, f"Development\n2008-16: {sr_dev:.2f} ", 0.97, ":", "right"),
                          (sr_test_ex, f" Test without\n April 2020: {sr_test_ex:.2f}", 0.97, "--", "left"),
                          (sr_test, f" Test\n 2017-26: {sr_test:.2f}", 0.97, "-", "left")]:
    ax.axvline(v, color=INK, lw=1.1, ls=ls)
    ax.text(v, ymax * y, txt, fontsize=8.5, color=INK, va="top", ha=ha,
            bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
ax.set_xlabel("Annualised Sharpe ratio of the rule over one simulated test period (about 10 years)")
ax.set_ylabel("Number of simulated paths")
ax.set_title("Monte Carlo: 1,000 paths per world vs. the real Sharpe ratios")
ax.set_xlim(-1.0, 1.6)
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
save(fig, "07_monte_carlo.png")
# Interpretation: with OU parameters typical of the development period (half-life about 10 days),
# the rule earns a Sharpe ratio of about 0.6 in a pure OU world, and the realised development
# Sharpe (0.64) is exactly what the model predicts. The test period without April 2020 is even
# better than the model. With April 2020, the test Sharpe lies below the 5% quantile of the OU
# world: one day that a Gaussian model would essentially never produce. Allowing the mean to
# shift (World 2) lowers and widens the distribution: the rule then keeps betting on a level
# that no longer exists. Model risk, not estimation noise, is the main risk of the strategy.

mc = pd.DataFrame({"Median Sharpe": [np.median(sr_ou), np.median(sr_shift)],
                   "5% quantile": [np.quantile(sr_ou, 0.05), np.quantile(sr_shift, 0.05)],
                   "Share of paths with Sharpe > 0": [(sr_ou > 0).mean(), (sr_shift > 0).mean()]},
                  index=["Pure OU", "OU with level shifts (2 per year, sd 2 sigma_eq)"])

fmt = table.copy()
for c in ["P&L per year (USD)", "Max drawdown (USD)", "Worst day (USD)"]:
    fmt[c] = fmt[c].map(lambda v: f"{v:,.0f}")
fmt["Sharpe ratio"] = fmt["Sharpe ratio"].map(lambda v: f"{v:.2f}")
text = ("## Rule\n\n" + f"window {rule.window} days, entry |s| > {rule.entry}, exit |s| < {rule.exit}, "
        f"stop |s| > {rule.stop}, half-life <= {rule.max_half_life:g} days, costs {rule.cost} $/bbl per leg\n\n"
        "## Futures backtest (per spread of 1,000 bbl per leg)\n\n" + fmt.to_markdown() +
        "\n\n## Development grid: Sharpe ratio (rows entry, columns exit)\n\n" + grid.round(2).to_markdown() +
        "\n\n## Monte Carlo (OU parameters = median development estimates: "
        f"half-life {half_life:.1f} days, sigma_eq {sigma_eq:.2f} $/bbl)\n\n" + mc.round(2).to_markdown() +
        "\n\n## Yearly P&L (USD)\n\n" + yearly.round(0).to_frame("P&L").T.to_markdown() + "\n")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "backtest.md").write_text(text)
print(text)
