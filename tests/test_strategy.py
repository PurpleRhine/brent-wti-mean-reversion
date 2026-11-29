import numpy as np
import pandas as pd
import pytest

from spreadarb.ou import simulate_OU
from spreadarb.strategy import BARRELS, Rule, backtest, performance, positions, trade_list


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


def test_pnl_and_costs_by_hand():
    idx = pd.bdate_range("2020-01-01", periods=1500)
    x = simulate_OU(0, 1500, 0.1, 0.0, 1.0, N=1, m=1499, seed=1)[0]
    bt = backtest(pd.Series(x, index=idx), Rule(window=60, entry=2.0, cost=0.02))
    pos = bt["position"].to_numpy()
    gross = (pos[1:] * np.diff(x)).sum() * BARRELS
    n_changes = np.abs(np.diff(np.r_[0, pos])).sum()
    assert bt["pnl_gross"].sum() == pytest.approx(gross)
    assert bt["costs"].sum() == pytest.approx(n_changes * 0.02 * 2 * BARRELS)
    assert n_changes > 0


def test_positions_do_not_use_today():
    # a jump today must not change today's position (it is decided at yesterday's close)
    idx = pd.bdate_range("2020-01-01", periods=400)
    x = pd.Series(simulate_OU(0, 400, 0.1, 0.0, 1.0, N=1, m=399, seed=2)[0], index=idx)
    k = 300
    shocked = x.copy()
    shocked.iloc[k] += 30
    b0, b1 = backtest(x, Rule()), backtest(shocked, Rule())
    np.testing.assert_array_equal(b0["position"].iloc[:k + 1], b1["position"].iloc[:k + 1])


def test_strategy_makes_money_on_a_true_ou_process():
    idx = pd.bdate_range("2000-01-03", periods=5000)
    x = pd.Series(simulate_OU(0, 5000, np.log(2) / 8, 0.0, 0.5, N=1, m=4999, seed=9)[0], index=idx)
    perf = performance(backtest(x, Rule())["pnl"])
    assert perf["Sharpe ratio"] > 0.3


def test_trade_list_sums_to_total_pnl():
    idx = pd.bdate_range("2000-01-03", periods=2000)
    x = pd.Series(simulate_OU(0, 2000, 0.1, 0.0, 0.5, N=1, m=1999, seed=11)[0], index=idx)
    bt = backtest(x, Rule(window=100))
    trades = trade_list(bt)
    open_at_end = bt["position"].iloc[-1] != 0
    if not open_at_end:
        assert trades["pnl"].sum() == pytest.approx(bt["pnl"].sum())
    assert set(trades["direction"]) <= {-1.0, 1.0}
