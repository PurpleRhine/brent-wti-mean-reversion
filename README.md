# brent-wti-spread-arbitrage

**A naive backtest of a Brent–WTI mean-reversion strategy shows a Sharpe ratio of 0.58 that even
looks statistically significant. This repository shows why it is not real: two data artefacts
(asynchronous spot prices and futures contract rolls) create the edge, and a hidden tail risk
(April 2020) destroys it out of sample.**

Brent (North Sea) and WTI (Cushing, Oklahoma) are both light sweet crude. Physical arbitrage,
shipping oil from one market to the other, should keep their price difference within transport
costs. The project models the spread as an **Ornstein–Uhlenbeck (OU) process**, trades it with an
s-score rule in the spirit of Avellaneda & Lee (2010) and tests it on **tradable futures**, with
contract rolls handled correctly, transaction costs, no look-ahead, a development/test split,
bootstrap confidence intervals, a simple z-score benchmark and a Monte Carlo study of model risk.
Despite the repository name, this is relative-value spread trading, not risk-free arbitrage.

| | Sharpe ratio | 95% confidence interval |
|:--|--:|:--|
| Naive backtest, development 2008–2016 (roll jumps counted as P&L) | 0.58 | [0.30, 0.97] |
| Correct backtest, development 2008–2016 | 0.22 | [−0.45, 0.88] |
| Correct backtest, test 2017–2026 | −0.30 | [−0.56, 0.56] |

![Brent and WTI since 1987, the spread and a rolling stationarity test](figures/01_spread_history.png)

*39 years of daily spot prices. The spread is mean-reverting most of the time (low ADF p-value,
bottom), but it breaks out whenever physical arbitrage is blocked: the Cushing pipeline bottleneck
2011–2013, the US crude export ban until December 2015, the storage crisis of April 2020.*

## Units

All returns are in **percent of the value of one leg**: one spread position is 1,000 barrels of
Brent against 1,000 barrels of WTI (one futures contract each), and

    daily return = P&L of the day in USD / (1,000 bbl × Brent price at the previous close)

A long-short spread has no natural capital base, so one leg is the most intuitive reference
("how much did I earn relative to the oil I control"). Brent is used because it stayed positive in
April 2020; WTI did not. Daily returns are added up (constant position size, no compounding).
Exchange margins are only a fraction of the leg value, so returns on margin capital would be
several times larger, in both directions. Spread levels are in USD per barrel; the s-score has no unit.

## Key findings

1. **The spread is cointegrated, but only regime by regime.** In 1988–2010, 2015–2019 and
   2021–2026 it is stationary (ADF p ≤ 0.04) with a hedge ratio close to 1. In 2011–2014 it is not
   (ADF p = 0.25, Engle–Granger p = 0.68): shale oil was trapped in Cushing and WTI traded up to
   $30 below Brent for years.
2. **Data trap 1: spot prices.** FRED spot prices for Brent (London) and WTI (New York) are
   assessed at different times of the day. The asynchronous noise looks like fast mean reversion
   (lag-1 autocorrelation of daily changes −0.35 on spot vs. −0.18 on futures, 2015–2019). Up to
   March 2020 the same rule earns **+142% on spot data, but only +10% on correctly rolled futures**.
3. **Data trap 2: contract rolls.** The continuous front-month series switch to the next contract
   after every expiry. On these roll days the spread moves 2–3 times as much as on other days, and a
   naive backtest books the jump as profit. Correcting this cuts the development Sharpe ratio from
   **0.58 to 0.22**. In 2022, all five "winning" trades were Brent contracts squeezed before expiry:
   naive +2% to +5% each, real −1.9% to +1.0%.
4. **On clean data the edge is small and not robust.** Development 2008–2016: +1.2% per year,
   Sharpe ratio 0.22, and neighbouring parameter values range from −0.5 to +0.4. Every
   roll-corrected 95% bootstrap confidence interval contains zero; only the naive backtest's does
   not. The OU rule beats a plain rolling z-score (−0.02 in development) thanks to its half-life
   filter, but the difference is far inside the confidence intervals.
5. **Out of sample: picking up nickels in front of a steamroller.** Most test years are small
   gains or losses, but on 20 April 2020 the expiring WTI future fell to −$37 while the rule was
   long WTI: **−190% of the Brent leg in one day**. Test 2017–2026: −18.3% per year, Sharpe −0.30.
6. **An expiry filter removes the tail, but also the profits.** Staying flat in the five days
   before WTI expiry avoids April 2020 completely, but leaves only 3 trades in the development
   period (1 of 9 years profitable) and −0.6% per year in the test. There is no free lunch.
7. **Monte Carlo puts this into perspective.** In a world where the spread is exactly OU with the
   development parameters, the same rule would earn a median Sharpe ratio of 0.64 and lose money on
   only 1% of 10-year paths. Letting the mean shift twice a year lowers the median to 0.38. The
   real results lie at or below the lower end: **the risk is model risk** (regime shifts, jumps,
   contract mechanics), not estimation noise.

## The model

The spread X(t) = Brent − WTI follows

    dX(t) = λ (μ − X(t)) dt + σ dW(t)

the Gaussian relative of the CIR process that drives the variance in the Heston model: the same
mean-reverting drift, without the square root. Its exact discretisation is an AR(1) process,

    X(t+Δt) = μ + (X(t) − μ) e^{−λΔt} + σ √((1 − e^{−2λΔt}) / 2λ) · Z,

so λ, μ and σ follow from a least-squares regression of X(t+1) on X(t) (which is also the
maximum-likelihood estimate). Three derived quantities drive the trading rule:

| Quantity | Formula | Meaning |
|:--|:--|:--|
| Half-life | ln 2 / λ | trading days until half of a deviation from μ has disappeared |
| Equilibrium volatility | σ_eq = σ / √(2λ) | standard deviation of the spread around μ, USD/bbl |
| s-score | (X − μ) / σ_eq | how unusual today's spread is (no unit) |

![OU forecast and rolling half-life](figures/02_ou_model.png)

*Left: on 2 October 2023 the spread was far below its estimated mean. The OU model (fitted on the
previous 126 days, half-life 3 days) expected a fast reversion, and the spread did revert, but one
month later it jumped far outside the 95% band: real spread changes have fatter tails than the
model. Right: the half-life changes with the regime, from 2–5 days in calm markets to more than
100 days in 2011–2013. After April 2020 the AR(1) coefficient leaves (0, 1) for a year and the
model refuses to trade.*

## Two data traps

![Spot vs futures and contract rolls](figures/03_data_trap.png)

*Left: on spot data, about a third of every daily spread move reverses the next day, much more than
on futures. That is measurement noise from asynchronous price assessments, not tradable mean
reversion. Middle: on the days on which the continuous futures series switch to the next contract,
the spread moves about 1.0 USD/bbl, compared with 0.3–0.6 on other days. Right: hypothetical
backtests of the same rule on the same dates. FRED spot prices are assessments, not prices anyone
could trade at, so the orange line (+502%) is not achievable; most of it comes from 20 April 2020,
when the rule happened to be long the spread on spot data. Counting roll jumps as profit (dotted)
overstates the futures result. Only the solid blue line was tradable.*

**How rolls are handled.** Yahoo's `BZ=F` and `CL=F` are continuous front-month series without roll
adjustment. The expiry calendar is computed from the exchange rules (`src/spreadarb/futures.py`):
WTI stops trading 3 business days before the 25th of the month before delivery (4 if the 25th is
not a business day; holidays are taken from the trading days in the data); ICE Brent stopped around
the 14th of each month until 2015 and on the last business day of each month since. On the first
trading day after an expiry the backtest books no P&L: a trader would have rolled both legs at the
close before. The signals still use the actual front-month spread.

Data: FRED series `DCOILBRENTEU` and `DCOILWTICO` (EIA spot prices, 1987–2026) and Yahoo Finance
`BZ=F` (ICE Brent) and `CL=F` (NYMEX WTI) front-month futures (2007–2026). The data are downloaded on
the first run and cached locally in `data/` (not part of the repository).

## The trading rule

Decided at the close of day t − 1 for day t, with μ and σ_eq estimated on the previous 126 days only:

| Situation | Action |
|:--|:--|
| flat and s > 2.5 | sell the spread (sell Brent, buy WTI) |
| flat and s < −2.5 | buy the spread |
| in a position and \|s\| < 1.0 | close: the spread has reverted |
| in a position and \|s\| > 4.0 | close: stop-loss, the relationship may have broken |
| estimated half-life > 60 days or no valid fit | do not trade / close |
| optional expiry filter | flat from 5 business days before WTI expiry to the roll day |

Costs: $0.01 per barrel and leg per transaction (about one tick of each contract).

![Strategy in action in 2022](figures/04_strategy_in_action.png)

*2022: the rule works as designed and sells every spike above 2.5 σ_eq. But the spikes came in the
last days before Brent expiry (orange lines: roll days), when the expiring contract was squeezed in
a market with steep backwardation. The next day the series simply switched to the cheaper next
contract. A naive backtest books this switch as a profit; a trader who really held the expiring
contract earned nothing from it ("real", roll-corrected).*

## Choosing the parameters (development period only)

![Parameter grid](figures/05_parameter_grid.png)

*The rule (entry 2.5, exit 1.0, window 126 days) was chosen on the development period before the
roll problem was found. After the correction the grid shows no robust region: neighbouring cells
jump between −0.5 and +0.4. Re-optimising now would mean fitting noise, so the rule is kept
unchanged and run once on the test period.*

## Development vs. test

![Backtest](figures/06_backtest.png)

| Returns in % of the Brent leg | Return p.a. | Volatility p.a. | Sharpe | Sharpe 95% CI | Max drawdown | Worst day | Profitable years | Trades |
|:--|--:|--:|--:|:--|--:|--:|:--|--:|
| Development 2008–2016 | 1.2% | 5.7% | 0.22 | [−0.45, 0.88] | −17.1% | −6.9% | 4 of 9 | 8 |
| Development, naive (roll jumps as P&L) | 5.7% | 9.9% | 0.58 | [0.30, 0.97] | −10.6% | −6.9% | 6 of 9 | 8 |
| Development, z-score benchmark | −0.2% | 8.4% | −0.02 | [−0.71, 0.73] | −37.3% | −10.0% | 5 of 9 | 19 |
| Development, expiry filter | 1.0% | 3.5% | 0.27 | [−0.20, 0.65] | −5.8% | −2.3% | 1 of 9 | 3 |
| **Test 2017–2026** | **−18.3%** | **60.7%** | **−0.30** | [−0.56, 0.56] | **−198.1%** | **−190.1%** | 6 of 10 | 20 |
| Test without the April 2020 trade (hindsight) | 1.1% | 4.5% | 0.25 | [−0.27, 0.63] | −7.9% | −3.7% | 7 of 10 | 19 |
| Test, z-score benchmark | −19.2% | 60.8% | −0.32 | [−0.58, 0.46] | −201.2% | −190.1% | 7 of 10 | 44 |
| Test, expiry filter | −0.6% | 2.4% | −0.26 | [−0.94, 0.33] | −7.9% | −3.0% | 4 of 10 | 17 |
| Test, costs $0.05/bbl per leg | −18.8% | 60.7% | −0.31 | [−0.57, 0.47] | −200.3% | −190.1% | 6 of 10 | 20 |

The z-score benchmark uses the same thresholds and window but a plain rolling mean and standard
deviation instead of the OU fit (no half-life filter). Confidence intervals come from a
moving-block bootstrap of the daily returns (blocks of 21 days, 2,000 resamples).

Return per calendar year (development | test):

| 2008 | 2009 | 2010–12 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| −8.3% | −6.8% | 0 (no trade) | 1.6% | 4.3% | 9.7% | 10.4% | −3.3% | 0.8% | 0 | **−186.8%** | 1.4% | −1.4% | 1.3% | 0.4% | 1.0% | 5.3% |

2010–2012 have no trades: whenever the spread moved far from its mean during the Cushing glut,
the estimated half-life was above 60 days (no mean reversion) and the filter blocked trading. The line "without the April 2020 trade" is a **sensitivity analysis, not a
result**: removing the worst trade after the fact is hindsight. It shows how concentrated the risk
is. Transaction costs hardly matter, because the rule trades only about twice a year. Full tables
and the list of all trades: [`results/backtest.md`](results/backtest.md).

## April 2020, day by day

![April 2020](figures/08_april_2020.png)

*On 13 April the spread was 2.55 equilibrium standard deviations above its six-month mean and the
rule sold it, i.e. bought WTI and sold Brent. On 20 April, one day before the last trading day of
the May contract, WTI settled at −$37.63: storage at Cushing was full and holders of long positions
paid to get rid of oil they could not store. The spread jumped by $53 (to $63) between two closes, about 30
equilibrium standard deviations, and the position lost 190% of the Brent leg in one day. A daily
stop-loss cannot protect against a jump; it closed the position one close too late. The grey bands
show the expiry filter: it would have blocked the trade, because the entry already lay inside the
five days before expiry.*

What a desk would do differently: roll out of the front month well before expiry (the expiry
filter), size positions by the loss in a gap scenario rather than by volatility, or trade the
second-month contracts, which fell only to about $20 that day.

## How certain are these numbers?

![Sharpe ratio confidence intervals](figures/09_sharpe_confidence.png)

*Dots: Sharpe ratios from the table. Bars: 95% block-bootstrap confidence intervals. The only
interval that excludes zero is the naive development backtest: the roll artefact does not just
inflate the Sharpe ratio, it makes it look statistically significant. With about two trades a year,
ten years of data cannot separate a small edge from luck.*

## Research log: what changed after looking at the test period

A test period is only clean if nothing is changed after looking at it. In this project, two things
were added after the first test run, and they are reported here instead of being hidden:

1. **Roll correction.** The first version booked the jumps of the continuous futures series as
   P&L. Building the expiry filter revealed that many trades sat on roll days. The correction is a
   data fix, not a rule change, and it was applied to both periods.
2. **Expiry filter.** Motivated by April 2020, so it is shown only as a sensitivity, never as the
   main result.

The trading rule itself (entry 2.5, exit 1.0, stop 4.0, window 126 days, half-life ≤ 60) was fixed
on the development period before the test period was run and has not been changed since. After the
roll correction, the development grid no longer favours it (see above), but re-optimising on noise
would only make the backtest look better, not the strategy.

## Monte Carlo: what if the spread really were OU?

![Monte Carlo](figures/07_monte_carlo.png)

*1,000 simulated 10-year paths per world, each traded with the identical rule (rolling estimation,
thresholds and costs). OU parameters: the median development estimates (half-life 10.4 days,
σ_eq = $2.09/bbl). In a pure OU world the rule earns a median Sharpe ratio of 0.64 (90% of paths
between 0.23 and 0.99). If the mean μ jumps about twice a year by a random amount (standard
deviation 2 σ_eq), the median falls to 0.38 and 11% of the paths lose money. The development result
(0.22) is typical for the world with level shifts; the test result (−0.30) lies below the 5%
quantile of both worlds: a Gaussian model does not produce a day like 20 April 2020.*

## Run it

```bash
pip install -r requirements.txt
pip install -e .
python scripts/run_spread_analysis.py   # figures 1-3, results/regimes.md
python scripts/run_backtest.py          # figures 4-9, results/backtest.md
pytest -q                               # 19 tests
```

The tests cover OU estimation and exact simulation, the absence of look-ahead, P&L, costs and
returns by hand, the expiry calendar (including the May 2020 WTI expiry and the 2015 Brent rule
change), the expiry filter, the roll correction, the z-score benchmark and the bootstrap.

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

* **Roll correction is an approximation.** Without prices of the individual expired contracts, the
  P&L of a roll day is set to zero instead of the true change of the contracts held. The Brent
  calendar ignores London holidays, so a roll day can be off by one day.
* **Hedge ratio 1:** one barrel against one barrel is the natural spread for the same commodity
  and is directly tradable. The estimated hedge ratios (0.87–1.19) are close to 1.
* **Daily closes only:** no intraday execution, bid/ask only through the cost parameter, no margin
  or financing costs.
* **Few trades:** about two per year, so every Sharpe ratio has a wide confidence interval (see
  figure 9). The block bootstrap also understates tail risk: a resample can simply miss 20 April 2020.
* **Unit:** returns relative to the value of one leg are intuitive but unusual; a desk would rather
  size the position by risk (e.g. a fixed loss in a stress scenario) and report return on that capital.

## Related projects

[derivatives-pricing](https://github.com/PurpleRhine/derivatives-pricing) (option pricing under the
risk-neutral measure) and [market-risk-engine](https://github.com/PurpleRhine/market-risk-engine)
(VaR and Expected Shortfall under the real-world measure).

Reference: M. Avellaneda and J.-H. Lee (2010), *Statistical arbitrage in the US equities market*,
Quantitative Finance 10(7).
