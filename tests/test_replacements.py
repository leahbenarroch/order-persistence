import numpy as np
import pandas as pd

from analysis.replacements import chain_lengths, chain_outcomes, describe_links, link_replacements

MID = 10_000_000.0       # $100,000 in cents: 2 bps = 2,000 cents = $20


def orders(rows):
    """rows: (side, price, t_open, t_end, reason, filled, size_open, size_end)"""
    df = pd.DataFrame(rows, columns=["side", "price", "t_open", "t_end", "reason", "filled",
                                     "size_open", "size_end"])
    df["mid_end"] = MID
    df["order"] = np.arange(len(df))
    return df


def test_cancel_then_reprice_is_linked():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 0, 100, 100),
                (0, 10_000_100, 1.004, np.nan, "censored", 0, 100, 0)])     # +$1, 4 ms later
    assert link_replacements(o).tolist() == [1, -1]


def test_each_rule_blocks_a_link():
    base = (0, 10_000_000, 0.0, 1.000, "canceled", 0, 100, 100)
    cases = {
        "other side": (1, 10_000_000, 1.004, np.nan, "censored", 0, 100, 0),
        "too late": (0, 10_000_000, 1.011, np.nan, "censored", 0, 100, 0),
        "before cancel": (0, 10_000_000, 0.999, np.nan, "censored", 0, 100, 0),
        "price too far": (0, 10_000_000 + 2_001, 1.004, np.nan, "censored", 0, 100, 0),
        "size too different": (0, 10_000_000, 1.004, np.nan, "censored", 0, 111, 0),
    }
    for name, b in cases.items():
        assert link_replacements(orders([base, b]))[0] == -1, name


def test_filled_or_partially_filled_orders_are_not_linked():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 5, 100, 95),
                (0, 10_000_000, 1.004, np.nan, "censored", 0, 95, 0)])
    assert link_replacements(o)[0] == -1


def test_size_compared_to_remaining_size_within_ten_percent():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 0, 200, 100),     # remaining 100
                (0, 10_000_000, 1.004, np.nan, "censored", 0, 110, 0)])
    assert link_replacements(o)[0] == 1
    assert link_replacements(o, size_tol=0.0)[0] == -1                       # exact-size variant


def test_earliest_candidate_wins_then_smallest_price_difference():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 0, 100, 100),
                (0, 10_000_500, 1.006, np.nan, "censored", 0, 100, 0),
                (0, 10_000_900, 1.002, np.nan, "censored", 0, 100, 0),     # earliest
                (0, 10_000_100, 1.002, np.nan, "censored", 0, 100, 0)])    # same time, closer
    assert link_replacements(o)[0] == 3


def test_one_to_one_matching():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 0, 100, 100),
                (0, 10_000_000, 0.0, 1.001, "canceled", 0, 100, 100),
                (0, 10_000_000, 1.005, np.nan, "censored", 0, 100, 0)])
    nxt = link_replacements(o)
    assert nxt.tolist() == [2, -1, -1]                                       # B used once


def test_placebo_offset_shifts_the_window():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 0, 100, 100),
                (0, 10_000_000, 2.005, np.nan, "censored", 0, 100, 0)])     # 1.005 s later
    assert link_replacements(o)[0] == -1
    assert link_replacements(o, offset=1.0)[0] == 1


def test_chain_outcome_follows_to_last_order_and_keeps_latest_fill():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 0, 100, 100),
                (0, 10_000_100, 1.004, 3.000, "canceled", 0, 100, 100),
                (0, 10_000_200, 3.004, 9.000, "filled", 100, 100, 0)])
    fills = pd.DataFrame({"order": [2], "t": [9.0]})
    nxt = link_replacements(o)
    assert nxt.tolist() == [1, 2, -1]
    end_t, end_reason, last_fill, last = chain_outcomes(o, fills, nxt)
    assert last.tolist() == [2, 2, 2] and end_reason.tolist() == ["filled"] * 3
    assert end_t.tolist() == [9.0, 9.0, 9.0] and last_fill.tolist() == [9.0, 9.0, 9.0]
    assert chain_lengths(nxt).tolist() == [3]


def test_unlinked_order_is_its_own_chain():
    o = orders([(0, 10_000_000, 0.0, 1.000, "canceled", 0, 100, 100)])
    end_t, end_reason, last_fill, last = chain_outcomes(o, pd.DataFrame({"order": [], "t": []}),
                                                         np.array([-1]))
    assert end_t[0] == 1.0 and end_reason[0] == "canceled" and last_fill[0] == -np.inf


def test_describe_reports_link_and_placebo_shares():
    o = orders([(0, 10_000_000, 0.9, 1.000, "canceled", 0, 100, 100),     # lifetime 100 ms
                (0, 10_000_000, 1.004, 5.0, "canceled", 0, 100, 100),
                (0, 10_000_000, 7.0, np.nan, "censored", 0, 100, 0)])
    d = describe_links(o, link_replacements(o), link_replacements(o, offset=1.0))
    assert d["eligible_cancels"] == 2 and d["linked_share"] == 0.5
    assert d["spike_cancels"] == 1 and d["spike_linked_share"] == 1.0
    assert d["placebo_linked_share"] == 0.0
