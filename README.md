# Order Reliability: Which Orders in the Book Are Real?

**Question:** Standard order book imbalance treats every resting order equally, but most orders are
cancelled before they ever trade. Does an imbalance signal weighted by each order's
*estimated probability of being filled* predict short-term price moves better than the standard one?

**Status:** 🚧 Work in progress. Step 0 (data source selection) done.

## Plan

1. **Step 0: choose a data source** with order-by-order (L3) data ✅
2. Collector: record the live L3 feed continuously (reconnects, gap markers, compressed hourly files)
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

## Run the probes

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd step0
../.venv/bin/python probe_bitstamp.py 60        # also: probe_coinbase.py, probe_bitfinex.py
../.venv/bin/python analyze_bitstamp.py samples/bitstamp.jsonl
```

Raw market data is not committed to this repository.
