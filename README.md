# brent-wti-spread-arbitrage

A naive backtest of a Brent-WTI mean-reversion strategy shows a Sharpe ratio of 0.58, and a
bootstrap even makes it look statistically significant. The edge comes from two data artefacts,
asynchronous spot prices and futures contract rolls. Once both are removed, little is left, and a
tail event in April 2020 wipes out the test period.

Brent (North Sea) and WTI (Cushing, Oklahoma) are both light sweet crude. Physical arbitrage,
shipping oil from one market to the other, should keep their price difference within transport
costs. The project models the spread as an Ornstein-Uhlenbeck (OU) process, trades it with an
s-score rule in the spirit of Avellaneda & Lee (2010) and tests it on tradable futures. The
backtest handles contract rolls, includes transaction costs, has no look-ahead and separates a
development period from a test period. Bootstrap confidence intervals, a plain z-score benchmark
and a Monte Carlo study of model risk complete it. Despite the repository name, this is
relative-value spread trading, not risk-free arbitrage.

| | Sharpe ratio | 95% confidence interval |
|:--|--:|:--|
| Naive backtest, development 2008-2016 (roll jumps counted as P&L) | 0.58 | [0.30, 0.97] |
| Correct backtest, development 2008-2016 | 0.22 | [−0.45, 0.88] |
| Correct backtest, test 2017-2026 | −0.30 | [−0.56, 0.56] |

![Brent and WTI since 1987, the spread and a rolling stationarity test](figures/01_spread_history.png)

*39 years of daily spot prices. The spread is mean-reverting most of the time (low ADF p-value,
bottom panel). It breaks out when physical arbitrage is blocked, as during the Cushing pipeline
bottleneck of 2011 to 2013, under the US crude export ban that ended in December 2015, and in the
storage crisis of April 2020.*

## Units

All returns are in percent of the value of one leg. One spread position is 1,000 barrels of Brent
against 1,000 barrels of WTI (one futures contract each), and

    daily return = P&L of the day in USD / (1,000 bbl × Brent price at the previous close)

A long-short spread has no natural capital base, so the value of the oil in one leg is used as the
reference. Brent is used because its price stayed positive in April 2020 and WTI's did not. Daily
returns are added up (constant position size, no compounding). Exchange margins are only a fraction
of the leg value, so returns on margin capital would be several times larger, in both directions.
Spread levels are in USD per barrel; the s-score has no unit.

## Findings

1. The spread is cointegrated in some regimes and not in others. In 1988-2010, 2015-2019 and
   2021-2026 it is stationary (ADF p ≤ 0.04) with a hedge ratio close to 1. In 2011-2014 it is not
   (ADF p = 0.25, Engle-Granger p = 0.68): shale oil was trapped in Cushing, and WTI traded up to
   $30 below Brent for years.
2. Spot prices are the first data trap. FRED assesses Brent in London and WTI in New York, at
   different times of the day. The resulting noise looks like fast mean reversion: the lag-1
   autocorrelation of daily spread changes is −0.35 on spot data and −0.18 on futures (2015-2019).
   Up to March 2020 the same rule earns +142% on spot data and +10% on correctly rolled futures.
3. Contract rolls are the second. The continuous front-month series switch to the next contract
   after every expiry. On these roll days the spread moves 2 to 3 times as much as on other days,
   and a naive backtest books the jump as profit. Correcting this cuts the development Sharpe ratio
   from 0.58 to 0.22. In 2022 all five "winning" trades were Brent contracts squeezed before expiry:
   naive returns of +2% to +5% each, real returns of −1.9% to +1.0%.
4. On clean data the edge is small and fragile. In 2008-2016 the rule earns 1.2% per year with a
   Sharpe ratio of 0.22, and neighbouring parameter values range from −0.5 to +0.4. Every
   roll-corrected 95% bootstrap interval contains zero; only the naive backtest's interval does
   not. The OU rule beats a plain rolling z-score (−0.02 in development) because of its half-life
   filter, but the difference is far inside the confidence intervals.
5. Out of sample the strategy picks up nickels in front of a steamroller. Most test years bring
   small gains or losses. On 20 April 2020 the expiring WTI future fell to −$37 while the rule was
   long WTI, and the position lost 190% of the Brent leg in one day. Over 2017-2026 the rule returns
   −18.3% per year, Sharpe ratio −0.30.
6. An expiry filter removes the tail and most of the profit with it. Staying flat in the five days
   before WTI expiry avoids April 2020 completely, but leaves only 3 trades in the development
   period (1 of 9 years profitable) and −0.6% per year in the test period.
7. If the spread were exactly OU with the development parameters, the same rule would earn a median
   Sharpe ratio of 0.64 and lose money on only 1% of 10-year paths. Letting the mean shift twice a
   year lowers the median to 0.38. The real results lie at or below the lower end of these
   simulations, so the main risk is model risk (regime shifts, jumps, contract mechanics) and not
   estimation noise.

## The model

The spread X(t) = Brent − WTI follows

    dX(t) = λ (μ − X(t)) dt + σ dW(t)

This is the Gaussian relative of the CIR process that drives the variance in the Heston model: the
same mean-reverting drift, without the square root. Its exact discretisation is an AR(1) process,

    X(t+Δt) = μ + (X(t) − μ) e^{−λΔt} + σ √((1 − e^{−2λΔt}) / 2λ) · Z,

so λ, μ and σ follow from a least-squares regression of X(t+1) on X(t), which is also the
maximum-likelihood estimate. The trading rule uses three derived quantities:

| Quantity | Formula | Meaning |
|:--|:--|:--|
| Half-life | ln 2 / λ | trading days until half of a deviation from μ has disappeared |
| Equilibrium volatility | σ_eq = σ / √(2λ) | standard deviation of the spread around μ, USD/bbl |
| s-score | (X − μ) / σ_eq | how unusual today's spread is (no unit) |

![OU forecast and rolling half-life](figures/02_ou_model.png)

*Left: on 2 October 2023 the spread was far below its estimated mean. The OU model, fitted on the
previous 126 days with a half-life of 3 days, expected a fast reversion. The spread did revert, but
a month later it jumped far outside the 95% band, because real spread changes have fatter tails than
the model. Right: the half-life changes with the regime, from 2 to 5 days in calm markets to more
than 100 days in 2011-2013. After April 2020 the AR(1) coefficient leaves (0, 1) for a year and the
model stops trading.*

## Two data traps

![Spot vs futures and contract rolls](figures/03_data_trap.png)

*Left: on spot data about a third of every daily spread move reverses the next day, much more than
on futures. This is measurement noise from asynchronous price assessments, and nobody can trade it.
Middle: on the days on which the continuous futures series switch to the next contract, the spread
moves about 1.0 USD/bbl, compared with 0.3 to 0.6 on other days. Right: hypothetical backtests of
the same rule on the same dates. FRED spot prices are assessments, so the orange line (+502%) was
not achievable; most of it comes from 20 April 2020, when the rule happened to be long the spread on
spot data. Counting roll jumps as profit (dotted line) overstates the futures result. Only the solid
blue line was tradable.*

Yahoo's `BZ=F` and `CL=F` are continuous front-month series without roll adjustment. The expiry
calendar in `src/spreadarb/futures.py` follows the exchange rules. WTI stops trading 3 business days
before the 25th of the month before delivery, or 4 business days if the 25th is not a business day;
holidays are taken from the trading days in the data. ICE Brent expired around the 14th of each
month until 2015 and has expired on the last business day of each month since. On the first trading
day after an expiry the backtest books no P&L, because a trader would have rolled both legs at the
close before. The signals still use the actual front-month spread.

Data: FRED series `DCOILBRENTEU` and `DCOILWTICO` (EIA spot prices, 1987-2026) and Yahoo Finance
`BZ=F` (ICE Brent) and `CL=F` (NYMEX WTI) front-month futures (2007-2026). The scripts download the
data on the first run and cache it locally in `data/`, which is not part of the repository.

## The trading rule

The rule decides at the close of day t − 1 for day t, with μ and σ_eq estimated on the previous 126
days only:

| Situation | Action |
|:--|:--|
| flat and s > 2.5 | sell the spread (sell Brent, buy WTI) |
| flat and s < −2.5 | buy the spread |
| in a position and \|s\| < 1.0 | close: the spread has reverted |
| in a position and \|s\| > 4.0 | close: stop-loss, the relationship may have broken |
| estimated half-life > 60 days or no valid fit | do not trade, or close |
| optional expiry filter | flat from 5 business days before WTI expiry to the roll day |

Costs are $0.01 per barrel and leg per transaction, about one tick of each contract.

![Strategy in action in 2022](figures/04_strategy_in_action.png)

*In 2022 the rule sold every spike above 2.5 σ_eq, as designed. The spikes came in the last days
before Brent expiry (orange lines mark roll days), when the expiring contract was squeezed in a
market with steep backwardation. On the next day the series switched to the cheaper next contract.
A naive backtest books this switch as a profit, but a trader who held the expiring contract earned
nothing from it (the "real", roll-corrected returns).*

## Choosing the parameters on the development period

![Parameter grid](figures/05_parameter_grid.png)

*The rule (entry 2.5, exit 1.0, window 126 days) was chosen on the development period before the
roll problem was found. After the correction the grid has no stable region: neighbouring cells jump
between −0.5 and +0.4. Re-optimising now would mean fitting noise, so the rule stays unchanged and
runs once on the test period.*

## Development vs. test

![Backtest](figures/06_backtest.png)

| Returns in % of the Brent leg | Return p.a. | Volatility p.a. | Sharpe | Sharpe 95% CI | Max drawdown | Worst day | Profitable years | Trades |
|:--|--:|--:|--:|:--|--:|--:|:--|--:|
| Development 2008-2016 | 1.2% | 5.7% | 0.22 | [−0.45, 0.88] | −17.1% | −6.9% | 4 of 9 | 8 |
| Development, naive (roll jumps as P&L) | 5.7% | 9.9% | 0.58 | [0.30, 0.97] | −10.6% | −6.9% | 6 of 9 | 8 |
| Development, z-score benchmark | −0.2% | 8.4% | −0.02 | [−0.71, 0.73] | −37.3% | −10.0% | 5 of 9 | 19 |
| Development, expiry filter | 1.0% | 3.5% | 0.27 | [−0.20, 0.65] | −5.8% | −2.3% | 1 of 9 | 3 |
| Test 2017-2026 | −18.3% | 60.7% | −0.30 | [−0.56, 0.56] | −198.1% | −190.1% | 6 of 10 | 20 |
| Test without the April 2020 trade (hindsight) | 1.1% | 4.5% | 0.25 | [−0.27, 0.63] | −7.9% | −3.7% | 7 of 10 | 19 |
| Test, z-score benchmark | −19.2% | 60.8% | −0.32 | [−0.58, 0.46] | −201.2% | −190.1% | 7 of 10 | 44 |
| Test, expiry filter | −0.6% | 2.4% | −0.26 | [−0.94, 0.33] | −7.9% | −3.0% | 4 of 10 | 17 |
| Test, costs $0.05/bbl per leg | −18.8% | 60.7% | −0.31 | [−0.57, 0.47] | −200.3% | −190.1% | 6 of 10 | 20 |

The z-score benchmark uses the same thresholds and window, with a plain rolling mean and standard
deviation in place of the OU fit and therefore no half-life filter. The confidence intervals come
from a moving-block bootstrap of the daily returns (blocks of 21 days, 2,000 resamples).

Return per calendar year (development, then test):

| 2008 | 2009 | 2010-12 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| −8.3% | −6.8% | 0 (no trade) | 1.6% | 4.3% | 9.7% | 10.4% | −3.3% | 0.8% | 0 | −186.8% | 1.4% | −1.4% | 1.3% | 0.4% | 1.0% | 5.3% |

There were no trades in 2010-2012: whenever the spread moved far from its mean during the Cushing
glut, the estimated half-life was above 60 days and the filter blocked trading. The line without the
April 2020 trade is a sensitivity analysis. Removing the worst trade after the fact is hindsight, so
it only shows how concentrated the risk is. Transaction costs hardly matter, because the rule trades
about twice a year. All tables and the list of trades are in [`results/backtest.md`](results/backtest.md).

## April 2020, day by day

![April 2020](figures/08_april_2020.png)

*On 13 April the spread was 2.55 equilibrium standard deviations above its six-month mean, and the
rule sold it: it bought WTI and sold Brent. On 20 April, one day before the last trading day of the
May contract, WTI settled at −$37.63. Storage at Cushing was full, and holders of long positions
paid to get rid of oil they could not store. The spread jumped by $53, to $63, between two closes,
about 30 equilibrium standard deviations, and the position lost 190% of the Brent leg in one day. A
daily stop-loss cannot protect against a jump of this kind; it closed the position one close too
late. The grey bands show the expiry filter, which would have blocked the trade because the entry
fell within the five days before expiry.*

A desk would have rolled out of the front month well before expiry (the expiry filter), sized the
position by the loss in a gap scenario instead of by volatility, or traded the second-month
contracts, which fell only to about $20 that day.

## How certain are these numbers?

![Sharpe ratio confidence intervals](figures/09_sharpe_confidence.png)

*Dots are the Sharpe ratios from the table, bars the 95% block-bootstrap confidence intervals. Only
the naive development backtest has an interval that excludes zero, so the roll artefact inflates the
Sharpe ratio and also makes it look statistically significant. With about two trades a year, ten
years of data cannot separate a small edge from luck.*

## What changed after the first test run

A test period is only clean if nothing changes after looking at it. Two things were added after
the first test run:

1. Roll correction. The first version booked the jumps of the continuous futures series as P&L.
   Building the expiry filter showed that many trades sat on roll days. The correction fixes
   the data without changing the rule, and it applies to both periods.
2. Expiry filter. April 2020 motivated it, so it appears only as a sensitivity and never as the
   main result.

The trading rule (entry 2.5, exit 1.0, stop 4.0, window 126 days, half-life ≤ 60) was fixed on the
development period before the test period was run, and it has not changed since. After the roll
correction the development grid no longer favours it, but re-optimising on noise would improve the
backtest without improving the strategy.

## Monte Carlo: what if the spread really were OU?

![Monte Carlo](figures/07_monte_carlo.png)

*1,000 simulated 10-year paths per world, each traded with the same rule (rolling estimation,
thresholds and costs). The OU parameters are the median development estimates: half-life 10.4 days,
σ_eq = $2.09/bbl. In a pure OU world the rule earns a median Sharpe ratio of 0.64, with 90% of paths
between 0.23 and 0.99. If the mean μ jumps about twice a year by a random amount (standard deviation
2 σ_eq), the median falls to 0.38 and 11% of the paths lose money. The development result (0.22) is
typical for the world with level shifts. The test result (−0.30) lies below the 5% quantile of both
worlds, because a Gaussian model does not produce a day like 20 April 2020.*

## Run it

```bash
pip install -r requirements.txt
pip install -e .
python scripts/run_spread_analysis.py   # figures 1-3, results/regimes.md
python scripts/run_backtest.py          # figures 4-9, results/backtest.md
pytest -q                               # 19 tests
```

The tests check OU estimation and exact simulation, the absence of look-ahead, P&L, costs and
returns computed by hand, the expiry calendar (including the May 2020 WTI expiry and the 2015 Brent
rule change), the expiry filter, the roll correction, the z-score benchmark and the bootstrap.

## Project structure

```
src/spreadarb/
    data.py        FRED spot and Yahoo futures prices, cached in data/
    futures.py     expiry calendar of Brent and WTI, roll days, expiry filter
    ou.py          OU fit (AR(1) / MLE), exact simulation, vectorised rolling fit without look-ahead
    strategy.py    s-score rule (OU or z-score), futures backtest with costs and roll correction
    stats.py       ADF, rolling ADF, Engle-Granger cointegration, block bootstrap of the Sharpe ratio
    plotting.py    shared colours and style
scripts/           the two analyses (with "# Interpretation:" comments after every figure)
tests/             unit tests (run on GitHub Actions)
figures/, results/ outputs
```

## Limitations

* The roll correction is an approximation. Without prices of the individual expired contracts, the
  P&L of a roll day is set to zero instead of the true change of the contracts held. The Brent
  calendar ignores London holidays, so a roll day can be off by one day.
* The hedge ratio is 1. One barrel against one barrel is the natural spread for the same commodity
  and is directly tradable, and the estimated hedge ratios (0.87 to 1.19) are close to 1.
* The backtest uses daily closes only: no intraday execution, bid and ask only through the cost
  parameter, no margin or financing costs.
* The rule trades about twice a year, so every Sharpe ratio has a wide confidence interval (figure
  9). The block bootstrap also understates tail risk, because a resample can miss 20 April 2020.
* Returns relative to the value of one leg are easy to read but unusual. A desk would size the
  position by risk, for example by a fixed loss in a stress scenario, and report the return on
  that capital.

## Related projects

[derivatives-pricing](https://github.com/PurpleRhine/derivatives-pricing) covers option pricing
under the risk-neutral measure, [market-risk-engine](https://github.com/PurpleRhine/market-risk-engine)
VaR and Expected Shortfall under the real-world measure.

Reference: M. Avellaneda and J.-H. Lee (2010), *Statistical arbitrage in the US equities market*,
Quantitative Finance 10(7).

## How this project was built

Built with AI coding assistance (Claude Code). The research questions, the design decisions and the interpretation of the results are my own. I have reviewed all of the code and the results, and I can explain every part of them.
