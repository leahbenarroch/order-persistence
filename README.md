# Order Reliability: Which Orders in the Book Are Real?

**Question:** Standard order book imbalance treats every resting order equally, but most orders are
cancelled before they ever trade. Does an imbalance signal weighted by each order's
*estimated probability of being filled* predict short-term price moves better than the standard one?

**Status:** 🚧 Work in progress. Step 0 (data source) and Step 1 (collector) done.

## Plan

1. **Step 0: choose a data source** with order-by-order (L3) data ✅
2. **Collector:** record the live L3 feed continuously (reconnects, gap markers, compressed hourly files) ✅
3. Book rebuilder: replay events into an L3 book with FIFO queue positions, validated against REST snapshots
4. Order lifecycle table: every order with its outcome (filled / cancelled / censored)
5. Fill-probability model: logistic regression → gradient boosting → survival model
6. Signals and evaluation vs. strong baselines (naive OBI, distance-weighted OBI, OFI, microprice),
   out-of-sample by date, with fees and latency

## Step 0 results: which feed?

Each feed was probed live for 30 s (BTC/USD):

| Exchange | Public order-by-order feed? | Fill vs. cancel distinguishable? | Msgs/s |
|---|---|---|---|
| Coinbase | ❌ `full`/`level3` now require authentication | — | — |
| **Bitstamp** | ✅ `live_orders` | ✅ `amount_traded` on every deleted order | ~330 |
| Bitfinex | ✅ raw book (`R0`) | ❌ removals don't say why; trades carry no order ids | ~100 |

**Chosen: Bitstamp.** First observations from the sample:

- ~99.8% of orders were cancelled without trading (4,910 cancels vs. 9 fills in 30 s)
- Median order lifetime: **43 ms**
- About a third of new orders sit ~10% away from the price (a bot repeatedly placing and cancelling)

Known challenges: no integer sequence numbers (gap detection via periodic REST validation),
heavy class imbalance, and only a 30 s sample so far.

## Step 1: the collector

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m collector --pair btcusd --out data              # runs until Ctrl-C
.venv/bin/python -m collector --out data --duration 90              # short test run
.venv/bin/python -m pytest                                          # 16 tests, ~2 s
```

**Design**

- The websocket receive loop only timestamps and queues each raw message; writing and compression run
  separately, so a slow disk never makes the collector fall behind the feed.
- Messages are stored **verbatim** with local wall-clock and monotonic receive times, in hourly
  `data/raw/bitstamp/<pair>/<date>/<HH>_<session>.jsonl.gz` files (compressed when the hour closes).
- A full L3 REST snapshot (every order with its id) is saved after every (re)subscription and every 10 minutes,
  for rebuilding and validating the book offline.
- **Validity rule:** data is trusted only between a `gap_end` record and the next `gap_start`/`drop` record;
  a rebuilt book is trusted only after the first `snapshot` following `gap_end`.

**Edge cases handled (all covered by tests against a fake exchange server)**

| Situation | Handling |
|---|---|
| Connection dropped | `gap_start` with reason, exponential backoff with jitter, resubscribe, new snapshot |
| Socket open but silent | Watchdog: no message for 30 s ⇒ reconnect (`stall`) |
| Exchange asks to reconnect (`bts:request_reconnect`) | Reconnect immediately |
| Only some channels subscribed | No `gap_end` until all are acknowledged |
| Snapshot request fails | Logged as `snapshot_failed`; collection continues |
| Writer falls behind | Bounded queue; overflow is recorded as a `drop` record, never silent |
| Crash mid-write | Reader skips a truncated last line or gzip tail; leftovers are compressed on restart |
| Wall clock stepping backwards | Hourly rotation only moves forward; archives are never overwritten |
| Ctrl-C / SIGTERM | Graceful stop: flush, `session_end`, compress |

**First live run (90 s, BTC/USD):** 22,007 messages, 0 dropped, 0 reconnects, 3 snapshots
(~8,600 resting orders each). ~245 messages/s; exchange-to-receive latency p50 39 ms / p99 126 ms
from a laptop in London. Storage ≈ **0.8 GB/day** compressed, so 3 weeks ≈ 17 GB.

To run 24/7 on a Linux VM, see [`deploy/collector.service`](deploy/collector.service).

## Step 0 probes

```bash
cd step0
../.venv/bin/python probe_bitstamp.py 60        # also: probe_coinbase.py, probe_bitfinex.py
../.venv/bin/python analyze_bitstamp.py samples/bitstamp.jsonl
```

Raw market data is not committed to this repository.
