import numpy as np
import pandas as pd
import pytest

from spreadarb.futures import brent_last_trading_days, expiry_block, roll_days, wti_last_trading_days
from spreadarb.ou import simulate_OU
from spreadarb.strategy import BARRELS, Rule, backtest, performance, positions, trade_list


def _ou_series(n, lamb=0.1, sigma=1.0, seed=1, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=n)
    x = pd.Series(simulate_OU(0, n, lamb, 0.0, sigma, N=1, m=n - 1, seed=seed)[0], index=idx)
    leg = pd.Series(50.0, index=idx)           # constant Brent price: 1,000 bbl = $50,000
    return x, leg


def test_entry_exit_and_stop_logic():
    rule = Rule(entry=2.0, exit=0.5, stop=4.0, max_half_life=60)
    s = np.array([np.nan, 0.0, 2.5, 1.0, 0.3, -2.5, -4.5, 0.0, 3.0])
    hl = np.full_like(s, 10.0)
    pos = positions(s, hl, rule)
    #   nan  0   2.5(short) 1.0(hold) 0.3(exit) -2.5(long) -4.5(stop) 0  3.0(short)
    np.testing.assert_array_equal(pos, [0, 0, -1, -1, 0, 1, 0, 0, -1])


def test_half_life_filter_blocks_and_closes_trades():
    rule = Rule(entry=2.0, exit=0.5, max_half_life=20)
    s = np.array([3.0, 3.0, 3.0, 3.0])
    hl = np.array([50.0, 10.0, 10.0, 80.0])
    np.testing.assert_array_equal(positions(s, hl, rule), [0, -1, -1, 0])


def test_blocked_days_force_a_flat_book():
    rule = Rule(entry=2.0, exit=0.5)
    s = np.array([3.0, 3.0, 3.0, 3.0, 3.0])
    hl = np.full_like(s, 10.0)
    blocked = np.array([False, False, True, True, False])
    np.testing.assert_array_equal(positions(s, hl, rule, blocked), [-1, -1, 0, 0, -1])


def test_pnl_costs_and_returns_by_hand():
    x, leg = _ou_series(1500)
    bt = backtest(x, Rule(window=60, entry=2.0, cost=0.02), leg, roll_adjust=False)
    pos = bt["position"].to_numpy()
    gross = (pos[1:] * np.diff(x.to_numpy())).sum() * BARRELS
    n_changes = np.abs(np.diff(np.r_[0, pos])).sum()
    assert n_changes > 0
    assert bt["pnl_gross"].sum() == pytest.approx(gross)
    assert bt["costs"].sum() == pytest.approx(n_changes * 0.02 * 2 * BARRELS)
    # return = P&L / value of one leg (1,000 bbl x $50)
    assert bt["ret"].iloc[1:].sum() == pytest.approx(bt["pnl"].iloc[1:].sum() / (BARRELS * 50.0))


def test_roll_days_carry_no_pnl():
    x, leg = _ou_series(1500, seed=3)
    rule = Rule(window=60, entry=2.0)
    adj, raw = backtest(x, rule, leg), backtest(x, rule, leg, roll_adjust=False)
    rolls = roll_days(x.index).to_numpy()
    held = adj["position"].to_numpy() != 0
    assert (rolls & held).any()                               # the test is not empty
    assert (adj["pnl_gross"].to_numpy()[rolls] == 0).all()
    np.testing.assert_array_equal(adj["position"], raw["position"])   # signals are unchanged
    np.testing.assert_allclose(adj["pnl_gross"].to_numpy()[~rolls], raw["pnl_gross"].to_numpy()[~rolls])


def test_positions_do_not_use_today():
    # a jump today must not change today's position (it is decided at yesterday's close)
    x, leg = _ou_series(400, seed=2)
    k = 300
    shocked = x.copy()
    shocked.iloc[k] += 30
    b0, b1 = backtest(x, Rule(), leg), backtest(shocked, Rule(), leg)
    np.testing.assert_array_equal(b0["position"].iloc[:k + 1], b1["position"].iloc[:k + 1])


def test_strategy_makes_money_on_a_true_ou_process():
    x, leg = _ou_series(5000, lamb=np.log(2) / 8, sigma=0.5, seed=9, start="2000-01-03")
    perf = performance(backtest(x, Rule(), leg, roll_adjust=False)["ret"])
    assert perf["Sharpe ratio"] > 0.3


def test_trade_list_sums_to_total_return():
    x, leg = _ou_series(2000, sigma=0.5, seed=11, start="2000-01-03")
    bt = backtest(x, Rule(window=100), leg)
    trades = trade_list(bt)
    if bt["position"].iloc[-1] == 0:
        assert trades["return_pct"].sum() == pytest.approx(100 * bt["ret"].sum())
    assert set(trades["direction"]) <= {-1.0, 1.0}


# --- expiry and roll calendar ----------------------------------------------------------

def test_wti_expiry_dates():
    days = wti_last_trading_days("2020-03-01", "2020-06-30")
    assert pd.Timestamp("2020-04-21") in days        # May 2020 contract (25 April was a Saturday)
    # June 2020 contract: 25 May was Memorial Day (no trading), so trading ended 4 days before
    us_calendar = pd.bdate_range("2020-03-01", "2020-06-30").drop(pd.Timestamp("2020-05-25"))
    assert pd.Timestamp("2020-05-19") in wti_last_trading_days("2020-03-01", "2020-06-30", us_calendar)


def test_brent_expiry_rule_change():
    assert pd.Timestamp("2022-05-31") in brent_last_trading_days("2022-05-01", "2022-06-30")
    old = brent_last_trading_days("2014-01-01", "2014-02-28")
    assert pd.Timestamp("2014-02-13") in old         # March 2014 contract: business day before 14 Feb


def test_expiry_filter_covers_april_2020():
    idx = pd.bdate_range("2020-04-01", "2020-04-30")
    blocked = expiry_block(idx, 5)
    assert blocked["2020-04-14":"2020-04-22"].all()
    assert not blocked["2020-04-01":"2020-04-13"].any()
    assert not blocked["2020-04-23":].any()


# --- benchmark and bootstrap -------------------------------------------------------------

def test_zscore_benchmark_has_no_look_ahead_and_matches_definition():
    x, leg = _ou_series(400, seed=4)
    bt = backtest(x, Rule(model="zscore", window=50), leg)
    t = 200
    past = x.iloc[t - 50:t]
    assert bt["s_score"].iloc[t] == pytest.approx((x.iloc[t - 1] - past.mean()) / past.std())
    shocked = x.copy()
    shocked.iloc[t] += 30
    b1 = backtest(shocked, Rule(model="zscore", window=50), leg)
    np.testing.assert_array_equal(bt["s_score"].iloc[:t + 1], b1["s_score"].iloc[:t + 1])


def test_block_bootstrap_interval_covers_the_true_sharpe():
    from spreadarb.stats import block_bootstrap_sharpe
    rng = np.random.default_rng(0)
    true_sharpe = 1.0
    r = rng.normal(true_sharpe / np.sqrt(252) * 0.01, 0.01, 2520)     # ten years, Sharpe 1
    lo, hi = block_bootstrap_sharpe(r, n_boot=1000)
    assert lo < true_sharpe < hi
    assert 0.8 < hi - lo < 1.6          # about +/- 2 / sqrt(10 years)
