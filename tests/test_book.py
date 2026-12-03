import numpy as np
import pyarrow.parquet as pq
import pytest

from book.lob import ASK, BID, L3Book
from book.replay import Replayer


# ------------------------------------------------------------------ L3Book base cases
def test_empty_book_has_no_best_price():
    b = L3Book()
    assert b.best(BID) is None and b.best(ASK) is None and not b.crossed()


def test_add_then_cancel_leaves_empty_book():
    b = L3Book()
    b.add("a", BID, 100, 5)
    assert b.remove("a") == 5
    assert len(b) == 0 and b.best(BID) is None and not b.levels[BID]


def test_fifo_queue_positions_and_cancel_in_middle():
    b = L3Book()
    for k, s in (("a", 1), ("b", 2), ("c", 4)):
        b.add(k, BID, 100, s)
    assert [b.queue_ahead(k) for k in "abc"] == [0, 1, 3]
    b.remove("b")
    assert b.queue_ahead("c") == 1 and b.level_size[BID][100] == 5


def test_partial_fill_keeps_priority_and_full_fill_removes():
    b = L3Book()
    b.add("a", ASK, 101, 5)
    b.add("b", ASK, 101, 5)
    b.reduce("a", 3)
    assert b.size_of("a") == 2 and b.queue_ahead("b") == 2
    b.reduce("a", 2)
    assert "a" not in b and b.queue_ahead("b") == 0


def test_size_decrease_keeps_priority_but_price_change_goes_to_back():
    b = L3Book()
    for k in "abc":
        b.add(k, BID, 100, 10)
    b.modify("a", 100, 4)                 # smaller, same price: stays first
    assert b.queue_ahead("a") == 0 and b.level_size[BID][100] == 24
    b.add("x", BID, 99, 1)
    b.modify("b", 99, 10)                 # new price: back of the 99 queue
    assert b.where["b"] == (BID, 99) and b.queue_ahead("b") == 1
    b.modify("c", 100, 20)                # size increase: loses priority
    assert b.queue_ahead("c") == 4


def test_best_prices_and_levels_ordered_from_best_outward():
    b = L3Book()
    for i, p in enumerate((98, 100, 99)):
        b.add(f"b{i}", BID, p, 1)
    for i, p in enumerate((103, 101, 102)):
        b.add(f"a{i}", ASK, p, 1)
    assert b.best(BID) == 100 and b.best(ASK) == 101
    assert list(b.levels_within(BID, 98, 100)) == [100, 99, 98]
    assert list(b.levels_within(ASK, 101, 102)) == [101, 102]


def test_crossed_book_is_detected():
    b = L3Book()
    b.add("a", BID, 101, 1)
    b.add("b", ASK, 101, 1)
    assert b.crossed()


# ------------------------------------------------------------------ replay
DAY = "2026-11-01"


def T(sec):
    return f"{DAY}T00:00:{sec:09.6f}Z"


def snap(seq, bids, asks):
    return {"type": "full_snapshot", "sequence": seq, "bids": bids, "asks": asks}


def op(seq, sec, oid, side, price, size):
    return {"type": "open", "sequence": seq, "time": T(sec), "order_id": oid, "side": side,
            "price": price, "remaining_size": size}


def done(seq, sec, oid, reason):
    return {"type": "done", "sequence": seq, "time": T(sec), "order_id": oid, "reason": reason}


def match(seq, sec, maker, side, size, price="100.00"):
    return {"type": "match", "sequence": seq, "time": T(sec), "maker_order_id": maker,
            "taker_order_id": "t", "side": side, "size": size, "price": price}


def run(tmp_path, msgs):
    r = Replayer(DAY, tmp_path)
    for m in msgs:
        r.on_disconnect() if m is None else r.on_message(m)
    stats = r.finish()
    return r, stats, {n: pq.read_table(tmp_path / f"{n}.parquet").to_pandas()
                      for n in ("samples", "rows", "orders", "fills")}


BASE = [snap(10, [["100.00", "1", "B1"]], [["100.02", "1", "A1"]])]


def test_lifecycle_labels_filled_cancelled_and_censored(tmp_path):
    msgs = BASE + [op(11, 0.1, "x", "buy", "100.00", "2"),
                   match(12, 0.2, "x", "buy", "0.5"),
                   done(13, 0.3, "x", "canceled"),          # partial fill, then cancel
                   op(14, 0.4, "y", "sell", "100.02", "1"),
                   match(15, 0.5, "y", "sell", "1", "100.02"),
                   done(16, 0.5, "y", "filled"),
                   op(17, 0.6, "z", "buy", "99.99", "1")]   # still open at end of day
    r, stats, t = run(tmp_path, msgs)
    o = t["orders"].set_index(t["orders"]["order"])
    reasons = dict(zip(o["order"], o["reason"]))
    z = r.key_of["z"]
    assert sorted(o["reason"]) == ["canceled", "censored", "censored", "censored", "filled"]
    assert reasons[z] == "censored"
    assert t["fills"]["size"].tolist() == [50_000_000, 100_000_000]
    assert o.loc[o["reason"] == "canceled", "filled"].item() == 50_000_000
    assert stats.get("match_unknown_maker", 0) == 0


def test_messages_before_snapshot_with_higher_sequence_are_applied(tmp_path):
    msgs = [op(9, 0.0, "old", "buy", "99.00", "1"),        # older than snapshot: ignored
            op(11, 0.1, "new", "buy", "100.01", "1"),       # newer: must be applied on top
            snap(10, [["100.00", "1", "B1"]], [["100.02", "1", "A1"]]),
            op(12, 1.5, "n2", "sell", "100.03", "1")]
    r, stats, t = run(tmp_path, msgs)
    s = t["samples"]
    first_valid = s[s["valid"]].iloc[0]
    assert first_valid["best_bid"] == 10001                 # 'new' order is in the book
    assert "old" not in r.key_of and stats.get("seq_gaps", 0) == 0


def test_sequence_gap_invalidates_until_next_snapshot(tmp_path):
    msgs = BASE + [op(11, 0.5, "a", "buy", "100.00", "1"),
                   op(14, 1.5, "b", "buy", "100.00", "1"),   # 12, 13 missing
                   op(15, 2.5, "c", "buy", "100.00", "1"),
                   snap(20, [["100.00", "3", "B1"]], [["100.02", "1", "A1"]]),
                   op(21, 3.5, "d", "buy", "100.01", "1"),
                   op(22, 4.5, "e", "sell", "100.05", "1")]
    r, stats, t = run(tmp_path, msgs)
    s = t["samples"].set_index("t")
    assert stats["seq_gaps"] == 1 and stats["seq_missing"] == 2
    # sample at t = book state at t: the gap is seen at 1.5, the snapshot arrives between 2.5 and 3.5
    assert s.loc[1.0, "valid"] and not s.loc[2.0, "valid"]
    assert s.loc[3.0, "valid"] and s.loc[4.0, "valid"] and s.loc[4.0, "best_bid"] == 10001
    assert stats["resync_lost_orders"] == 1                 # 'a' was not in the new snapshot
    assert not t["rows"]["t"].isin([2.0]).any()             # no order rows from invalid seconds


def test_disconnect_marker_invalidates_until_snapshot(tmp_path):
    msgs = BASE + [op(11, 0.5, "a", "buy", "100.00", "1"), None,
                   op(30, 2.5, "b", "buy", "100.00", "1"),
                   snap(29, [["100.00", "1", "B1"]], [["100.02", "1", "A1"]])]
    r, stats, t = run(tmp_path, msgs)
    s = t["samples"].set_index("t")
    assert stats["disconnects"] == 1
    assert s.loc[0.0, "valid"] and not s.loc[1.0, "valid"] and not s.loc[2.0, "valid"]
    assert "b" in r.key_of                                  # buffered message replayed after resync


def test_order_rows_have_queue_position_distance_and_age(tmp_path):
    msgs = BASE + [op(11, 0.2, "x", "buy", "100.00", "2"), op(12, 1.2, "late", "sell", "100.03", "1")]
    r, stats, t = run(tmp_path, msgs)
    rows = t["rows"][t["rows"]["t"] == 1.0]
    x = rows[rows["order"] == r.key_of["x"]].iloc[0]
    assert x["queue_ahead"] == 100_000_000 and x["level_rank"] == 0       # behind B1 (1 BTC)
    assert x["age"] == pytest.approx(0.8)
    assert x["dist_bps"] == pytest.approx(1.0, rel=1e-3)                  # 1 cent from mid 100.01
    b1 = rows[rows["queue_ahead"] == 0]
    assert b1["age"].isna().all()                                         # loaded from snapshot


def test_samples_record_trade_flow_per_second(tmp_path):
    msgs = BASE + [match(11, 0.5, "A1", "sell", "0.3", "100.02"),   # maker sold -> buyer-initiated
                   match(12, 0.6, "B1", "buy", "0.2"),              # maker bought -> seller-initiated
                   op(13, 1.5, "q", "buy", "99.00", "1")]
    r, stats, t = run(tmp_path, msgs)
    s = t["samples"].set_index("t").loc[1.0]
    assert s["buy_vol"] == 30_000_000 and s["sell_vol"] == 20_000_000 and s["n_trades"] == 2


def test_buffered_messages_keep_their_own_timestamps(tmp_path):
    # 'x' opens at 0.1 s but is only applied when the snapshot line arrives later
    msgs = [op(11, 0.1, "x", "buy", "100.01", "1"),
            op(12, 2.7, "y", "buy", "99.00", "1"),
            snap(10, [["100.00", "1", "B1"]], [["100.02", "1", "A1"]])]
    r, stats, t = run(tmp_path, msgs)
    o = t["orders"].set_index("order")
    assert o.loc[r.key_of["x"], "t_open"] == pytest.approx(0.1)
    assert o.loc[r.key_of["y"], "t_open"] == pytest.approx(2.7)


def test_lost_order_ends_when_the_outage_began_not_at_resync(tmp_path):
    msgs = BASE + [op(11, 0.5, "a", "buy", "100.00", "1"),
                   op(12, 1.2, "b", "buy", "99.99", "1"), None,          # outage starts ~1.2 s
                   op(40, 9.5, "c", "buy", "99.98", "1"),
                   snap(39, [["100.00", "1", "B1"]], [["100.02", "1", "A1"]])]   # 'a', 'b' gone
    r, stats, t = run(tmp_path, msgs)
    lost = t["orders"][t["orders"]["reason"] == "lost"]
    assert len(lost) == 2 and np.allclose(lost["t_end"], 1.2)


def test_orders_record_remaining_size_and_mid_at_end(tmp_path):
    msgs = BASE + [op(11, 0.1, "x", "buy", "100.00", "2"),
                   match(12, 0.2, "x", "buy", "0.5"),
                   done(13, 0.3, "x", "canceled"),
                   op(14, 0.4, "y", "sell", "100.02", "1"),
                   match(15, 0.5, "y", "sell", "1", "100.02"),
                   done(16, 0.5, "y", "filled")]
    r, stats, t = run(tmp_path, msgs)
    o = t["orders"]
    x = o[o["reason"] == "canceled"].iloc[0]
    assert x["size_end"] == 150_000_000 and x["mid_end"] == pytest.approx(10001.0)
    y = o[o["reason"] == "filled"].iloc[0]
    assert y["size_end"] == 0


def test_fills_record_trade_price(tmp_path):
    msgs = BASE + [match(11, 0.5, "A1", "sell", "0.3", "100.02")]
    r, stats, t = run(tmp_path, msgs)
    assert t["fills"]["price"].tolist() == [10002]
