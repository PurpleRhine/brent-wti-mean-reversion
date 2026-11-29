"""Expiry and roll calendar of the Brent and WTI front-month futures.

The Yahoo series BZ=F and CL=F are continuous front-month series WITHOUT roll adjustment: on the
day after a contract expires, the series switches to the next contract. The price difference
between the two contracts then appears as a "jump" that nobody could have earned. On these roll
days the spread moves three to five times as much as on a normal day.

A trader holding the spread would roll both legs (sell the old, buy the next contract) before
expiry, so the jump never reaches his P&L. The backtest therefore books no P&L on roll days.
WTI dates use the trading days of the data as calendar; the Brent rule skips weekends only, so a
Brent date can be off by one day around London holidays.
"""

import pandas as pd
from pandas.tseries.offsets import BDay, BMonthEnd

# ICE changed the Brent expiry rule with the contracts expiring from the end of November 2015 on
BRENT_RULE_CHANGE = pd.Timestamp("2015-11-25")


def wti_last_trading_days(start, end, calendar=None) -> pd.DatetimeIndex:
    """NYMEX WTI: trading ends 3 business days before the 25th calendar day of the month before
    the delivery month (4 business days if the 25th is not a business day).

    calendar: the trading days of the data (an index). If given, exchange holidays are respected,
    because a holiday is simply missing from the index; otherwise only weekends are skipped.
    """
    days = []
    for month in pd.date_range(pd.Timestamp(start) - pd.DateOffset(months=1),
                               pd.Timestamp(end) + pd.DateOffset(months=1), freq="MS"):
        d25 = month + pd.Timedelta(days=24)
        if calendar is not None and (calendar[0] < d25 - pd.Timedelta(days=10)) and (calendar[-1] >= d25):
            before = calendar[calendar < d25]
            days.append(before[-3] if d25 in calendar else before[-4])
        else:
            days.append(d25 - BDay(3 if d25.day_of_week < 5 else 4))
    return pd.DatetimeIndex(days)


def brent_last_trading_days(start, end) -> pd.DatetimeIndex:
    """ICE Brent: until 2015 the business day before the 15th calendar day before the first day of
    the delivery month (around the 14th of each month); since then the last business day of the
    second month before the delivery month (the last business day of each month)."""
    days = []
    for month in pd.date_range(pd.Timestamp(start) - pd.DateOffset(months=1),
                               pd.Timestamp(end) + pd.DateOffset(months=1), freq="MS"):
        old = (month + pd.DateOffset(months=1) - pd.Timedelta(days=15)) - BDay(1)
        new = month + BMonthEnd(0)
        days.append(old if old < BRENT_RULE_CHANGE else new)
    return pd.DatetimeIndex(sorted(set(days)))


def roll_days(index: pd.DatetimeIndex) -> pd.Series:
    """True on the first trading day after a Brent or WTI expiry, when the continuous series
    switches to the next contract."""
    flags = pd.Series(False, index=index)
    for last in wti_last_trading_days(index[0], index[-1], index).append(brent_last_trading_days(index[0], index[-1])):
        after = index[index > last]
        if len(after) and after[0] - last < pd.Timedelta(days=7):
            flags.loc[after[0]] = True
    return flags


def expiry_block(index: pd.DatetimeIndex, buffer: int) -> pd.Series:
    """True on days on which no position may be held: from `buffer` business days before a WTI
    expiry up to the roll day after it. The calendar is known in advance: no look-ahead."""
    blocked = pd.Series(False, index=index)
    if buffer <= 0:
        return blocked
    for last in wti_last_trading_days(index[0], index[-1], index):
        blocked |= (index >= last - BDay(buffer)) & (index <= last + BDay(1))
    return blocked
