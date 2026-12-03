"""Replay one day of Coinbase L3 messages into an order book and write analysis tables.

Outputs (data/processed/<day>/):
  samples.parquet  one row per second: validity, best prices/sizes, depth, trade flow
  rows.parquet     one row per (second, resting order within WINDOW_BPS of mid): order features
  orders.parquet   one row per order that rested on the book: lifecycle and outcome
  fills.parquet    one row per maker fill: (order, time, size)
  stats.json       counters used to validate the reconstruction

Validity: the book is trusted only after a full_snapshot and until a sequence gap or a Tardis
disconnect; untrusted seconds are written with valid=False and produce no order rows.
Snapshot sync: messages that arrive before the snapshot line but carry sequence > snapshot
sequence are buffered and applied on top of it.

Run:  python -m book.replay --days 2026-11-01 2026-10-01 --workers 6
"""
import argparse
import array
import collections
import concurrent.futures as cf
import gzip
import json
import logging
import math
import pathlib
import time

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from history.tardis import day_minutes, minute_path
from .lob import ASK, BID, L3Book

log = logging.getLogger(__name__)

WINDOW_BPS = 5.0          # order rows are recorded for orders within this distance of mid
SAMPLE_EVERY = 1.0        # seconds
DEPTH_BPS = (1.0, 2.0, 5.0)
BUFFER_MAX = 2_000_000


def px(s):
    return int(round(float(s) * 100))      # USD -> integer cents


def sz(s):
    return int(round(float(s) * 1e8))      # BTC -> integer satoshis


def day_seconds(day):
    def conv(s):
        secs = int(s[11:13]) * 3600 + int(s[14:16]) * 60 + float(s[17:-1])
        d = s[:10]
        if d != day:
            secs += -86400 if d < day else 86400
        return secs
    return conv


class Columns:
    """Accumulates rows column-wise and streams them to a Parquet file in chunks."""

    def __init__(self, path, schema, chunk=1_000_000):
        self.path, self.schema, self.chunk = path, schema, chunk
        self.cols = {f.name: [] for f in schema}
        self.n = 0
        self.writer = None

    def append(self, *values):
        for c, v in zip(self.cols.values(), values):
            c.append(v)
        self.n += 1
        if self.n >= self.chunk:
            self.flush()

    def flush(self):
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
        if self.n:
            self.writer.write_table(pa.table(self.cols, schema=self.schema))
        self.cols = {k: [] for k in self.cols}
        self.n = 0

    def close(self):
        self.flush()
        self.writer.close()


f64, f32, i64, i32, i8, b = pa.float64(), pa.float32(), pa.int64(), pa.int32(), pa.int8(), pa.bool_()
SAMPLE_SCHEMA = pa.schema([
    ("t", f64), ("valid", b), ("best_bid", i64), ("best_ask", i64), ("bid_sz1", i64), ("ask_sz1", i64),
    *[(f"{s}_depth_{int(d)}bps", i64) for d in DEPTH_BPS for s in ("bid", "ask")],
    ("bid_orders_win", i32), ("ask_orders_win", i32),
    ("buy_vol", i64), ("sell_vol", i64), ("n_trades", i32),
    ("adds", i32), ("cancels", i32), ("n_orders_book", i32),
])
ROW_SCHEMA = pa.schema([
    ("t", f64), ("order", i64), ("side", i8), ("dist_bps", f32), ("level_rank", i32),
    ("queue_ahead", i64), ("level_size", i64), ("size", i64), ("age", f32), ("n_changes", i32),
    ("size_vs_open", f32),   # size now / size when first seen (for snapshot-loaded orders: size in snapshot)
])
ORDER_SCHEMA = pa.schema([
    ("order", i64), ("side", i8), ("price", i64), ("size_open", i64),
    ("t_open", f64), ("t_end", f64), ("reason", pa.string()), ("filled", i64), ("n_changes", i32),
    ("size_end", i64),     # remaining size when the order ended (0 if fully filled)
    ("mid_end", f64),      # mid price in cents when the order ended (NaN if unknown)
])
CENSORED, FILLED, CANCELED, LOST, OTHER = 0, 1, 2, 3, 4
REASON_CODE = {"filled": FILLED, "canceled": CANCELED}
REASON_NAME = ["censored", "filled", "canceled", "lost", "other"]
FILL_SCHEMA = pa.schema([("order", i64), ("t", f64), ("size", i64), ("price", i64)])   # price in cents


class Replayer:
    def __init__(self, day, out_dir, window_bps=WINDOW_BPS, sample_every=SAMPLE_EVERY):
        self.day = day
        self.to_sec = day_seconds(day)
        self.window_bps = window_bps
        self.sample_every = sample_every
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self.samples = Columns(out_dir / "samples.parquet", SAMPLE_SCHEMA)
        self.rows = Columns(out_dir / "rows.parquet", ROW_SCHEMA)
        self.fills = Columns(out_dir / "fills.parquet", FILL_SCHEMA)
        self.book = L3Book()
        self.valid = False
        self.last_seq = None
        self.buffer = collections.deque(maxlen=BUFFER_MAX)
        self.next_sample = 0.0
        self.now = 0.0
        self.invalid_since = 0.0   # time of the last message seen while the book was still valid
        # order lifecycle, indexed by integer key
        # compact typed arrays: ~40 bytes per order, so 20M orders/day fit in memory
        self.key_of = {}           # coinbase order_id -> key, for orders still resting only
        self.o_side, self.o_px, self.o_sz0 = array.array("b"), array.array("q"), array.array("q")
        self.o_topen, self.o_tend = array.array("d"), array.array("d")
        self.o_reason, self.o_filled, self.o_nchg = array.array("b"), array.array("q"), array.array("i")
        self.o_szend, self.o_midend = array.array("q"), array.array("d")
        # flow since last sample
        self.buy_vol = self.sell_vol = self.n_trades = self.adds = self.cancels = 0
        self.stats = collections.Counter()

    # -------------------------------------------------------------- lifecycle helpers
    def _new_order(self, oid, side, price, size, t_open):
        k = len(self.o_side)
        self.key_of[oid] = k
        self.o_side.append(side); self.o_px.append(price); self.o_sz0.append(size)
        self.o_topen.append(t_open); self.o_tend.append(math.nan); self.o_reason.append(CENSORED)
        self.o_filled.append(0); self.o_nchg.append(0)
        self.o_szend.append(0); self.o_midend.append(math.nan)
        return k

    def _mid(self):
        b, a = self.book.best(BID), self.book.best(ASK)
        return (b + a) / 2.0 if b is not None and a is not None else math.nan

    def _end(self, k, reason, t, size_end=0, mid=math.nan):
        if self.o_reason[k] == CENSORED:
            self.o_reason[k] = reason
            self.o_tend[k] = t
            self.o_szend[k] = size_end or 0
            self.o_midend[k] = mid

    # -------------------------------------------------------------- message handling
    def on_disconnect(self):
        self.stats["disconnects"] += 1
        self._invalidate("disconnect")

    def _invalidate(self, why):
        if self.valid:
            self.stats[f"invalidated_{why}"] += 1
            self.invalid_since = self.now
        self.valid = False
        self.buffer.clear()

    def on_message(self, m):
        typ = m.get("type")
        if typ == "full_snapshot":
            self._load_snapshot(m)
            return
        t = m.get("time")
        if t is not None:
            self.now = self.to_sec(t)
            if self.now >= self.next_sample:
                self._emit_samples(self.now)
        seq = m.get("sequence")
        if not self.valid:
            if seq is not None:
                self.buffer.append(m)
            return
        if seq is not None:
            if seq <= self.last_seq:
                self.stats["duplicate_or_old"] += 1
                return
            if seq != self.last_seq + 1:
                self.stats["seq_gaps"] += 1
                self.stats["seq_missing"] += seq - self.last_seq - 1
                self._invalidate("gap")
                self.buffer.append(m)
                return
            self.last_seq = seq
        self._apply(typ, m)

    def _apply(self, typ, m):
        book = self.book
        tm = m.get("time")
        tm = self.to_sec(tm) if tm is not None else self.now   # the message's own exchange time
        if typ == "open":
            side = BID if m["side"] == "buy" else ASK
            price, size = px(m["price"]), sz(m["remaining_size"])
            k = self.key_of.get(m["order_id"])
            if k is not None and k in book:
                self.stats["open_duplicate"] += 1
                self._end(k, LOST, tm, book.remove(k))
            k = self._new_order(m["order_id"], side, price, size, tm)
            book.add(k, side, price, size)
            self.adds += 1
        elif typ == "done":
            k = self.key_of.pop(m["order_id"], None)
            if k is None:
                self.stats["done_not_resting"] += 1   # e.g. taker orders that never rested
                return
            # a full fill via 'match' already removed the order; 'done' still sets its label
            mid = self._mid()
            self._end(k, REASON_CODE.get(m.get("reason"), OTHER), tm, book.remove(k), mid)
            if m.get("reason") == "canceled":
                self.cancels += 1
        elif typ == "match":
            size = sz(m["size"])
            if m["side"] == "sell":     # maker sold -> taker bought
                self.buy_vol += size
            else:
                self.sell_vol += size
            self.n_trades += 1
            k = self.key_of.get(m["maker_order_id"])
            if k is None or not book.reduce(k, size):
                self.stats["match_unknown_maker"] += 1
                return
            self.o_filled[k] += size
            self.fills.append(k, tm, size, px(m["price"]))
        elif typ == "change":
            k = self.key_of.get(m["order_id"])
            if k is None or k not in book:
                self.stats["change_unknown"] += 1
                return
            new_price = m.get("new_price") or m.get("price")
            new_price = px(new_price) if new_price else book.where[k][1]
            new_size = sz(m["new_size"]) if m.get("new_size") is not None else book.size_of(k)
            book.modify(k, new_price, new_size)
            self.o_nchg[k] += 1
            if k not in book:
                self.key_of.pop(m["order_id"], None)
                self._end(k, CANCELED, tm, 0, self._mid())
        # 'received' and others do not change the resting book

    def _load_snapshot(self, m):
        snap_seq = m["sequence"]
        self.stats["snapshots"] += 1
        if self.valid:
            # Our book is already ahead of this snapshot (stream messages with higher sequence were
            # applied before the snapshot line). Tardis only snapshots on (re)connect, so this is rare;
            # keep the live book rather than rolling back.
            self.stats["snapshot_while_valid"] += 1
            return
        old = self.book
        prev_keys = set(old.where)
        new = L3Book()
        mismatched = 0
        for side, entries in ((BID, m["bids"]), (ASK, m["asks"])):
            for p, s, oid in entries:
                price, size = px(p), sz(s)
                k = self.key_of.get(oid)
                if k is not None and k in old:
                    if old.where[k] != (side, price) or old.size_of(k) != size:
                        mismatched += 1
                    prev_keys.discard(k)
                else:
                    k = self._new_order(oid, side, price, size, math.nan)   # age unknown
                new.add(k, side, price, size)
        # Orders we still had that the exchange no longer has: their 'done' fell inside the outage.
        self.stats["resync_lost_orders"] += len(prev_keys)
        self.stats["resync_mismatched_orders"] += mismatched
        for k in prev_keys:     # only known to be alive until the outage began
            self._end(k, LOST, self.invalid_since, old.size_of(k))
        live = {k for k in new.where}
        self.key_of = {oid: k for oid, k in self.key_of.items() if k in live}
        self.book = new
        self.last_seq = snap_seq
        self.valid = True
        pending = sorted((x for x in self.buffer if x["sequence"] > snap_seq), key=lambda x: x["sequence"])
        self.buffer.clear()
        for x in pending:              # replay buffered messages on top of the snapshot
            if x["sequence"] != self.last_seq + 1:
                self.stats["seq_gaps_after_snapshot"] += 1
                self._invalidate("gap")
                return
            self.last_seq = x["sequence"]
            self._apply(x["type"], x)

    # -------------------------------------------------------------- sampling
    def _emit_samples(self, now):
        while self.next_sample <= now:
            t = self.next_sample
            self.next_sample += self.sample_every
            if t < 0:
                continue
            if t >= 86400:
                return
            self._sample(t)
            self.buy_vol = self.sell_vol = self.n_trades = self.adds = self.cancels = 0

    def _invalid_sample(self, t):
        self.samples.append(t, False, 0, 0, 0, 0, *([0] * 2 * len(DEPTH_BPS)), 0, 0,
                            self.buy_vol, self.sell_vol, self.n_trades, self.adds, self.cancels, len(self.book))

    def _sample(self, t):
        book = self.book
        bb, ba = book.best(BID), book.best(ASK)
        if not self.valid or bb is None or ba is None or bb >= ba:
            if self.valid and bb is not None and ba is not None and bb >= ba:
                self.stats["crossed_samples"] += 1
            self._invalid_sample(t)
            return
        mid = (bb + ba) / 2.0
        win = mid * self.window_bps / 1e4
        depth = {}
        n_win = [0, 0]
        rows = self.rows
        for side, lo, hi in ((BID, mid - win, bb), (ASK, ba, mid + win)):
            d = [0] * len(DEPTH_BPS)
            sign = -1.0 if side == BID else 1.0
            for rank, price in enumerate(book.levels_within(side, lo, hi)):
                dist = sign * (price - mid) / mid * 1e4       # >= 0, bps away from mid
                lvl = book.levels[side][price]
                lvl_size = book.level_size[side][price]
                for j, db in enumerate(DEPTH_BPS):
                    if dist <= db:
                        d[j] += lvl_size
                ahead = 0
                for k, s in lvl.items():
                    t_open = self.o_topen[k]
                    rows.append(t, k, side, dist, rank, ahead, lvl_size, s,
                                t - t_open if t_open == t_open else math.nan,
                                self.o_nchg[k], s / self.o_sz0[k])
                    ahead += s
                    n_win[side] += 1
            depth[side] = d
        self.samples.append(t, True, bb, ba, book.level_size[BID][bb], book.level_size[ASK][ba],
                            *[x for j in range(len(DEPTH_BPS)) for x in (depth[BID][j], depth[ASK][j])],
                            n_win[BID], n_win[ASK], self.buy_vol, self.sell_vol, self.n_trades,
                            self.adds, self.cancels, len(book))

    # -------------------------------------------------------------- output
    def finish(self):
        self._emit_samples(self.now)       # seconds up to the last message see the live book
        self.valid = False                 # anything after the last message is unknown
        self._emit_samples(86400.0 - 1e-9)
        self.samples.close(); self.rows.close(); self.fills.close()
        import numpy as np
        reason = pa.DictionaryArray.from_arrays(np.frombuffer(self.o_reason, dtype=np.int8), REASON_NAME)
        pq.write_table(pa.table({
            "order": np.arange(len(self.o_side), dtype=np.int64),
            "side": np.frombuffer(self.o_side, dtype=np.int8),
            "price": np.frombuffer(self.o_px, dtype=np.int64),
            "size_open": np.frombuffer(self.o_sz0, dtype=np.int64),
            "t_open": np.frombuffer(self.o_topen, dtype=np.float64),
            "t_end": np.frombuffer(self.o_tend, dtype=np.float64),
            "reason": reason.cast(pa.string()),
            "filled": np.frombuffer(self.o_filled, dtype=np.int64),
            "n_changes": np.frombuffer(self.o_nchg, dtype=np.int32),
            "size_end": np.frombuffer(self.o_szend, dtype=np.int64),
            "mid_end": np.frombuffer(self.o_midend, dtype=np.float64),
        }, schema=ORDER_SCHEMA), self.out_dir / "orders.parquet", compression="zstd")
        (self.out_dir / "stats.json").write_text(json.dumps(dict(self.stats), indent=1))
        return dict(self.stats)


def iter_raw(root, symbol, day):
    """Fast reader: yields None for a Tardis disconnect marker, else the message dict."""
    for minute in day_minutes(day):
        with gzip.open(minute_path(root, symbol, minute), "rb") as f:
            for line in f:
                if not line.strip():
                    yield None
                    continue
                yield orjson.loads(line[line.index(b" ") + 1:])


def replay_day(day, root="data", symbol="BTC-USD", limit=None):
    t0 = time.monotonic()
    out = pathlib.Path(root) / "processed" / symbol / day
    r = Replayer(day, out)
    for n, m in enumerate(iter_raw(root, symbol, day)):
        if m is None:
            r.on_disconnect()
        else:
            r.on_message(m)
        if limit and n >= limit:
            break
    r.stats["messages"] = n + 1
    stats = r.finish()
    stats["seconds"] = round(time.monotonic() - t0, 1)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return day, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--root", default="data")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None, help="stop after N messages (for quick tests)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    with cf.ProcessPoolExecutor(args.workers) as ex:
        for day, stats in ex.map(replay_day, args.days, [args.root] * len(args.days),
                                 ["BTC-USD"] * len(args.days), [args.limit] * len(args.days)):
            log.info("%s: %s", day, stats)


if __name__ == "__main__":
    main()
