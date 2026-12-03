import numpy as np
import pandas as pd

from analysis.ext23 import fill_labels, virtual_fill_times
from analysis.features import N


def fills(rows):
    """rows: (t, side, price, maker)"""
    return pd.DataFrame(rows, columns=["t", "side", "price", "order"])


def vft(t, side, price, members, f, horizon=30):
    return virtual_fill_times(np.array([t], float), np.array([side]), np.array([price]),
                              [np.array(members)], f, horizon)[0]


def test_trades_against_orders_ahead_do_not_fill_the_virtual_order():
    f = fills([(10.5, 0, 100, 1), (11.0, 0, 100, 2)])          # both makers were in the queue ahead
    assert vft(10.0, 0, 100, [1, 2], f) == np.inf


def test_trade_against_an_order_behind_fills_it():
    f = fills([(10.5, 0, 100, 1), (12.0, 0, 100, 9)])          # maker 9 joined after t
    assert vft(10.0, 0, 100, [1, 2], f) == 12.0


def test_trading_through_the_price_fills_it():
    bid = fills([(13.0, 0, 99, 5)])                              # bid filled lower than our 100
    ask = fills([(13.0, 1, 101, 5)])                             # ask filled higher than our 100
    assert vft(10.0, 0, 100, [1], bid) == 13.0
    assert vft(10.0, 1, 100, [1], ask) == 13.0


def test_other_side_better_price_and_earlier_trades_are_ignored():
    f = fills([(9.0, 0, 100, 9),                                # before t
               (11.0, 1, 100, 9),                               # other side
               (12.0, 0, 101, 9)])                              # better price for a bid: not us
    assert vft(10.0, 0, 100, [1], f) == np.inf


def test_horizon_limits_the_search():
    f = fills([(45.0, 0, 100, 9)])
    assert vft(10.0, 0, 100, [1], f, horizon=30) == np.inf


def test_fill_labels_known_unknown():
    valid = np.ones(N, bool)
    valid[200] = False
    t = np.array([100.0, 100.0, 197.0, 197.0, float(N - 3)])
    ft = np.array([102.0, np.inf, 199.0, np.inf, np.inf])
    y = fill_labels(t, ft, valid, horizons=(5,))[5]
    assert y[0] == 1.0                    # filled at +2 s, window valid
    assert y[1] == 0.0                    # no fill, whole 5 s window valid
    assert y[2] == 1.0                    # filled before the invalid second
    assert np.isnan(y[3])                 # window hits the invalid second: unknown
    assert np.isnan(y[4])                 # runs past the end of the day: unknown
