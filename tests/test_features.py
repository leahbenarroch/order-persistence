import numpy as np
import pandas as pd
import pytest

from analysis.features import N, STAY_H, market_context, order_frame, weighted_obi


def samples(valid=None, bid=10000, ask=10001, bsz=100, asz=100):
    s = pd.DataFrame({"t": np.arange(N, dtype=float), "valid": True if valid is None else valid,
                      "best_bid": bid, "best_ask": ask, "bid_sz1": bsz, "ask_sz1": asz})
    for c in ("bid_depth_5bps", "ask_depth_5bps"):
        s[c] = 1000
    for c in ("buy_vol", "sell_vol", "n_trades", "cancels"):
        s[c] = 0
    return s


def test_forward_return_in_bps():
    s = samples()
    s.loc[s["t"] >= 100, ["best_bid", "best_ask"]] = [10010, 10011]   # mid +10 cents at t=100
    c = market_context(s)
    expected = 10 / 10000.5 * 1e4
    assert c.loc[99, "ret_1s"] == pytest.approx(expected)
    assert c.loc[95, "ret_5s"] == pytest.approx(expected) and c.loc[94, "ret_5s"] == 0


def test_forward_return_is_nan_if_any_second_in_between_is_invalid():
    v = np.ones(N, bool)
    v[103] = False
    c = market_context(samples(valid=v))
    assert np.isnan(c.loc[100, "ret_5s"]) and np.isnan(c.loc[103, "ret_1s"])
    assert c.loc[104, "ret_5s"] == 0 and c.loc[97, "ret_5s"] == 0


def test_l1_imbalance_and_microprice_sign():
    c = market_context(samples(bsz=300, asz=100))
    assert c.loc[10, "obi_l1"] == pytest.approx(0.5)
    assert c.loc[10, "micro_dev"] > 0          # heavier bid queue -> microprice above mid


def test_ofi_positive_when_bid_queue_grows():
    s = samples()
    s.loc[s["t"] >= 200, "bid_sz1"] = 400
    c = market_context(s)
    assert c.loc[200, "ofi_5s"] > 0 and c.loc[204, "ofi_5s"] > 0 and c.loc[205, "ofi_5s"] == 0


def frame(reason, t_end, fills_t=(), t=100.0):
    rows = pd.DataFrame({"t": [t], "order": [0], "side": [0], "dist_bps": [0.5], "level_rank": [0],
                         "queue_ahead": [0], "level_size": [10**8], "size": [10**8], "age": [1.0],
                         "n_changes": [0], "size_vs_open": [1.0]})
    orders = pd.DataFrame({"reason": [reason], "t_end": [t_end]})
    fills = pd.DataFrame({"order": [0] * len(fills_t), "t": list(fills_t)})
    return order_frame(rows, orders, fills, market_context(samples())).iloc[0]


@pytest.mark.parametrize("reason,t_end,fills,y_fill,y_stay", [
    ("canceled", 101.0, (), 0, 0),                 # cancelled 1 s later, never traded: not persistent
    ("canceled", 100 + STAY_H + 1, (), 0, 1),      # cancelled, but stayed > 5 s
    ("filled", 130.0, (130.0,), 1, 1),             # filled later
    ("canceled", 102.0, (101.0,), 1, 1),           # partly traded after t, then cancelled
    ("canceled", 102.0, (99.0,), 0, 0),            # traded only BEFORE t, then cancelled soon
    ("censored", np.nan, (), None, 1),             # still open at day end: fill unknown, stayed
    ("lost", 101.0, (), None, None),               # vanished in a data gap: unknown
])
def test_labels(reason, t_end, fills, y_fill, y_stay):
    f = frame(reason, t_end, fills)
    assert (np.isnan(f["y_fill"]) if y_fill is None else f["y_fill"] == y_fill)
    assert (np.isnan(f["y_stay"]) if y_stay is None else f["y_stay"] == y_stay)


def test_weighted_obi():
    of = pd.DataFrame({"t": [5, 5, 5], "side": [0, 1, 1], "size_btc": [3.0, 1.0, 1.0]})
    out = weighted_obi(of, np.array([1.0, 1.0, 0.0]))
    assert out[5] == pytest.approx((3 - 1) / (3 + 1)) and np.isnan(out[6])


def test_extension_split_is_disjoint_and_keeps_original_test_days_out_of_test():
    from analysis.features import (EXT_TEST_DAYS, EXT_TRAIN_DAYS, EXT_VAL_DAYS, TEST_DAYS,
                                   TRAIN_DAYS, VAL_DAYS)
    ext = [set(EXT_TRAIN_DAYS), set(EXT_VAL_DAYS), set(EXT_TEST_DAYS)]
    assert all(not (a & b) for i, a in enumerate(ext) for b in ext[i + 1:])
    assert not set(EXT_TEST_DAYS) & set(TRAIN_DAYS + VAL_DAYS + TEST_DAYS)   # never seen before
    assert set(TEST_DAYS) <= set(EXT_VAL_DAYS)                              # old test days demoted


def test_chain_label_rescues_a_repriced_order():
    # order cancelled 1 s after t (y_stay = 0), but its chain lives on past t + 5 s
    rows = pd.DataFrame({"t": [100.0], "order": [0], "side": [0], "dist_bps": [0.5], "level_rank": [0],
                         "queue_ahead": [0], "level_size": [10**8], "size": [10**8], "age": [1.0],
                         "n_changes": [0], "size_vs_open": [1.0]})
    orders = pd.DataFrame({"reason": ["canceled", "censored"], "t_end": [101.0, np.nan]})
    fills = pd.DataFrame({"order": [], "t": []})
    chain = (np.array([np.nan, np.nan]), np.array(["censored", "censored"]), np.array([-np.inf, -np.inf]))
    f = order_frame(rows, orders, fills, market_context(samples()), chain=chain).iloc[0]
    assert f["y_stay"] == 0 and f["y_stay_chain"] == 1


def test_chain_label_equals_order_label_without_links():
    rows = pd.DataFrame({"t": [100.0, 100.0], "order": [0, 1], "side": [0, 1], "dist_bps": [0.5, 0.5],
                         "level_rank": [0, 0], "queue_ahead": [0, 0], "level_size": [10**8] * 2,
                         "size": [10**8] * 2, "age": [1.0, 1.0], "n_changes": [0, 0], "size_vs_open": [1.0, 1.0]})
    orders = pd.DataFrame({"reason": ["canceled", "filled"], "t_end": [101.0, 130.0]})
    fills = pd.DataFrame({"order": [1], "t": [130.0]})
    chain = (orders["t_end"].to_numpy(), orders["reason"].to_numpy(), np.array([-np.inf, 130.0]))
    f = order_frame(rows, orders, fills, market_context(samples()), chain=chain)
    assert (f["y_stay"] == f["y_stay_chain"]).all()
