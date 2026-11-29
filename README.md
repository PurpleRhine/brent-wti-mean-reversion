# brent-wti-spread-arbitrage

**Is the Brent–WTI crude oil spread mean-reverting, and can an Ornstein–Uhlenbeck trading rule
make money on it after costs, out of sample?**

Brent (North Sea) and WTI (Cushing, Oklahoma) are both light sweet crude. Physical arbitrage,
shipping oil from one market to the other, should keep their price difference within transport
costs. This project models the spread as an **Ornstein–Uhlenbeck (OU) process**, trades it with an
s-score rule in the spirit of Avellaneda & Lee (2010), and tests it honestly: rules chosen on
2008–2016 only, run once on 2017–2026, on **tradable front-month futures** rather than spot prices,
with transaction costs and without look-ahead.

![Brent and WTI since 1987, the spread and a rolling stationarity test](figures/01_spread_history.png)

*39 years of daily spot prices. The spread is mean-reverting most of the time (low ADF p-value,
bottom), but it breaks out whenever physical arbitrage is blocked: the Cushing pipeline bottleneck
2011–2013, the US crude export ban until December 2015, the storage crisis of April 2020.*

## Key findings

1. **The spread is cointegrated, but only regime by regime.** In 1988–2010, 2015–2019 and
   2021–2026 the spread is stationary (ADF p ≤ 0.04) with a hedge ratio close to 1. In 2011–2014 it
   is not (ADF p = 0.25, Engle–Granger p = 0.68): shale oil was trapped in Cushing and WTI traded up
   to $30 below Brent for years. A mean-reversion trader betting on "back to normal" would have lost.
2. **Spot data are a trap.** FRED spot prices for Brent (London) and WTI (New York) are assessed at
   different times of the day. The asynchronous noise looks like fast mean reversion (lag-1
   autocorrelation of daily changes −0.35 vs. −0.18 for futures in 2015–2019) and the same rule
   earns **$177k on spot data but only $6k on futures** over the same dates.
3. **On futures the rule works in the development period**: Sharpe ratio 0.64, about $3k per year
   per spread (1,000 bbl per leg), maximum drawdown −$4.7k. The result is robust across
   neighbouring parameters and estimation windows.
4. **Out of sample it is a textbook "nickels in front of a steamroller" strategy.** 7 of 10 test
   years are profitable (2022: +$23k) and without one trade the test Sharpe ratio would be 0.84.
   But on 20 April 2020 the expiring WTI future fell to −$37: the rule was short the spread and
   lost $54k in five days, more than everything else earned. Test Sharpe ratio: **−0.07**.
5. **Monte Carlo puts this into perspective.** If the spread were a stable OU process with the
   development-period parameters, the rule would earn a median Sharpe of 0.64 (exactly the
   development result) and lose money on only 1% of 10-year paths. Allowing the long-run mean to
   shift twice a year lowers the median to 0.38. The real test result lies in the left tail of
   both worlds: **the risk of the strategy is model risk** (regime shifts and jumps), not
   estimation noise.
6. **Transaction costs are not the issue.** The rule trades only about twice a year; moving costs
   from 0 to 5 cents per barrel and leg changes the test P&L by $400 per year.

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
| Half-life | ln 2 / λ | days until half of a deviation from μ has disappeared |
| Equilibrium volatility | σ_eq = σ / √(2λ) | standard deviation of the spread around μ |
| s-score | (X − μ) / σ_eq | how unusual today's spread is |

![OU forecast and rolling half-life](figures/02_ou_model.png)

*Left: on 2 October 2023 the spread was far below its estimated mean. The OU model (fitted on the
previous 126 days, half-life 3 days) expected a fast reversion, and the spread did revert, but one
month later it jumped far outside the 95% band: real spread changes have fatter tails than the
model. Right: the half-life changes with the regime, from 2–5 days in calm markets to more than
100 days in 2011–2013. After April 2020 the AR(1) coefficient leaves (0, 1) for a year and the
model refuses to trade.*

## The data trap: spot vs. futures

![Spot vs futures](figures/03_data_trap.png)

*Left: on spot data, about a third of every daily spread move reverses the next day, much more than
on futures. That is not tradable mean reversion but measurement noise from asynchronous price
assessments. Right: the same rule, the same parameters, the same dates. A backtest on spot data
would have suggested a strategy 30 times as profitable as the one you could actually trade.*

Data: FRED series `DCOILBRENTEU` and `DCOILWTICO` (EIA spot prices, 1987–2026) and Yahoo Finance
`BZ=F` (ICE Brent) and `CL=F` (NYMEX WTI) continuous front-month futures (2007–2026). The data are
downloaded on the first run and cached locally in `data/` (not part of the repository).

## The trading rule

Decided at the close of day t − 1 for day t, with μ and σ_eq estimated on the previous 126 days only:

| Situation | Action |
|:--|:--|
| flat and s > 2.5 | sell the spread (sell Brent, buy WTI) |
| flat and s < −2.5 | buy the spread |
| in a position and \|s\| < 1.0 | close: the spread has reverted |
| in a position and \|s\| > 4.0 | close: stop-loss, the relationship may have broken |
| estimated half-life > 60 days or no valid fit | do not trade / close |

Costs: $0.01 per barrel and leg per transaction (about one tick of each contract).

![Strategy in action in 2022](figures/04_strategy_in_action.png)

*2022, after the Russian invasion of Ukraine: European buyers replaced Russian crude with US
exports and Brent repeatedly spiked relative to WTI. Each spike pushed the s-score above 2.5, the
rule sold the spread and bought it back once the s-score fell below 1, usually within a week. Five
trades, five winners, +$23k.*

## Choosing the parameters (development period only)

![Parameter grid](figures/05_parameter_grid.png)

*Left: exiting at |s| = 1 beats waiting for full reversion (exit 0) at every entry level: the last
part of the reversion is slow and noisy and not worth the risk. The chosen cell (entry 2.5, exit
1.0) has similar neighbours, so it is not a lucky outlier. Right: the estimation window matters
less; everything between two and eighteen months works similarly, except three months.*

## Development vs. test

![Backtest](figures/06_backtest.png)

| Futures, 1 spread = 1,000 bbl per leg | P&L per year | Sharpe | Max drawdown | Worst day | Profitable years | Trades |
|:--|--:|--:|--:|--:|:--|--:|
| Development 2008–2016 | $3,132 | 0.64 | −$4,680 | −$2,990 | 6 of 9 | 8 |
| **Test 2017–2026** | **−$1,166** | **−0.07** | **−$56,590** | **−$53,390** | 7 of 10 | 20 |
| Test without the April 2020 trade | $4,284 | 0.84 | −$5,600 | −$3,850 | 8 of 10 | 19 |
| Test, costs $0.05/bbl per leg | −$1,490 | −0.08 | −$56,750 | −$53,390 | 7 of 10 | 20 |

The line without April 2020 is a **sensitivity analysis, not a result**: removing the worst trade
after the fact is exactly the kind of hindsight a real strategy does not have. What it shows is how
concentrated the risk is. The stop-loss could not help, because the move happened between two
daily closes. A real desk would roll out of the front month before expiry, size positions by the
risk of a gap move and probably trade the second-month contracts; the backtest deliberately does
none of this, to show the raw risk of the model. Full tables: [`results/backtest.md`](results/backtest.md).

## Monte Carlo: what if the spread really were OU?

![Monte Carlo](figures/07_monte_carlo.png)

*1,000 simulated 10-year paths per world, each traded with the identical rule (rolling estimation,
thresholds and costs). OU parameters: the median development estimates (half-life 10.4 days,
σ_eq = $2.09). In a pure OU world the rule earns a median Sharpe ratio of 0.64 (5% quantile 0.23).
If the mean μ jumps about twice a year by a random amount (standard deviation 2 σ_eq), the median
falls to 0.38 and 11% of the paths lose money. The development result is exactly what the OU model
predicts; the test result is not explained by estimation noise.*

## Connection to the Computational Finance course

* The OU process has the same mean-reverting drift as the CIR variance in the Heston model, and
  both are simulated exactly here (`simulate_OU`, written in the style of the course notebooks).
* Parameter estimation by maximum likelihood (here equivalent to AR(1) least squares), as for
  the GARCH models in the companion repository
  [market-risk-engine](https://github.com/PurpleRhine/market-risk-engine).
* Monte Carlo is used as in the pricing course, but to evaluate a trading rule instead of a payoff.
* Companion projects: [derivatives-pricing](https://github.com/PurpleRhine/derivatives-pricing)
  (risk-neutral measure Q, option prices) and
  [market-risk-engine](https://github.com/PurpleRhine/market-risk-engine) (real-world measure P,
  VaR and ES). This project is the third angle: a statistical trading strategy under P.

## Run it

```bash
pip install -r requirements.txt
pip install -e .
python scripts/run_spread_analysis.py   # figures 1-3, results/regimes.md
python scripts/run_backtest.py          # figures 4-7, results/backtest.md
pytest -q                               # 12 tests: OU estimation, exact simulation, no look-ahead, P&L
```

## Project structure

```
src/spreadarb/
    data.py        FRED spot and Yahoo futures prices, cached in data/
    ou.py          OU fit (AR(1) / MLE), exact simulation, vectorised rolling fit without look-ahead
    strategy.py    s-score rule, futures backtest with costs, performance figures, trade list
    stats.py       ADF, rolling ADF, Engle-Granger cointegration
    plotting.py    shared colours and style
scripts/           the two analyses (with "# Interpretation:" comments after every figure)
tests/             unit tests (run on GitHub Actions)
figures/, results/ outputs
```

## Method notes and limitations

* **No look-ahead:** the estimate used for day t comes from days t − 126 … t − 1; a test checks that
  changing day k leaves all positions up to day k unchanged.
* **Futures roll:** `BZ=F` and `CL=F` are continuous front-month series without roll adjustment.
  Brent and WTI roll on different dates, so the spread series contains small artificial jumps on
  roll days. A production backtest would build its own roll-adjusted series from individual
  contracts; the effect on a strategy that trades twice a year is small, but April 2020 is exactly
  a roll-period event.
* **Hedge ratio 1:** one barrel against one barrel is the natural spread for the same commodity
  and is directly tradable. The estimated hedge ratios (0.87–1.19) are close to 1; a rolling
  hedge ratio would add estimation noise and a second source of model risk.
* **Daily closes only:** no intraday execution, bid/ask spreads only through the cost parameter,
  no margin or financing costs.
* **One spread:** the strategy has a handful of trades per year, so all Sharpe ratios have wide
  confidence intervals; the Monte Carlo study shows how wide (5–95% range about 0.2 to 1.0 even in
  a perfect OU world).

Reference: M. Avellaneda and J.-H. Lee (2010), *Statistical arbitrage in the US equities market*,
Quantitative Finance 10(7).
