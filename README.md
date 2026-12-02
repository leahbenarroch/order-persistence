# Order Reliability: Which Orders in the Book Are Real?

**Question.** Standard order book imbalance treats every resting order equally, but on Coinbase BTC-USD
**98–99% of orders are cancelled without ever trading**, and the median cancelled order lives **~100 ms**.
If we can predict which orders are *real* liquidity, does an imbalance signal built from those orders
predict short-term price moves better?

**Answer (out-of-sample, pre-registered).** Order reliability is **highly predictable**
(AUC 0.82 for "not cancelled within 5 s", 0.93 for "trades before being cancelled", vs 0.57 / 0.66 using
distance from mid alone). But weighting the book by it **does not improve price prediction**: the
reliability-weighted imbalance is slightly *worse* than the best distance-weighted imbalance
(ΔIC = −0.011 at 5 s, 95% CI [−0.014, −0.009]), on both test days and in every volatility regime.
Weighting by *fill* probability is much worse still, because of adverse selection.

Data: 6 full days of Coinbase BTC-USD order-by-order (L3) messages, **362M messages, 3.5M trades**.

---

## Key findings

1. **Most of the book is not real.** 98–99% of resting orders are cancelled without trading, and 46–68% of
   cancellations happen within 100 ms. There is a sharp spike at **exactly 100 ms** (15–50% of all
   cancels, depending on the day), consistent with algorithms running a fixed 100 ms cancel timer.
2. **Which orders are real is predictable, mostly from age and size.** Orders that have already survived
   a while, and orders with particular sizes, are far more likely to stay. Distance from mid alone
   explains little.
3. **Reliability does not add price information beyond distance.** The best single signal is plain
   top-of-book imbalance; a sharp distance decay (0.25 bps, chosen on the validation day) is next.
   Multiplying by P(stay) slightly dilutes that information.
4. **Fill probability carries adverse selection.** The bids most likely to be filled are the ones about
   to be hit right before the price drops, so weighting by fill probability fights the signal
   (IC 0.056 vs 0.187 at 5 s).
5. **There is a little complementary information.** In a linear model fitted on the validation day,
   adding the reliability signals to the baselines raises out-of-sample R² at 5 s from 0.0185 to 0.0200
   (exploratory, no confidence interval).
6. **None of it is tradeable at retail costs.** The top/bottom 1% of predictions move about 0.47 bps over 5 s,
   versus ≥10 bps of round-trip taker fees even at Coinbase's top fee tier.

![Out-of-sample IC by horizon](results/ic_by_horizon.png)

![Cancelled order lifetimes](results/cancel_lifetimes.png)

| | |
|---|---|
| ![Calibration](results/calibration.png) | ![Feature importance](results/feature_importance.png) |

---

## Protocol (fixed before looking at test data)

| Split | Days (1st of each month, 2026) | Used for |
|---|---|---|
| Train | Jun, Jul, Aug | fitting the order models (10% of seconds sampled, 5.7M order rows) |
| Validation | Sep | choosing the distance decay λ, fitting linear signal weights, volatility-regime thresholds |
| **Test** | **Oct, Nov** | **reported results, run once** |

**Primary test:** `obi_dist_stay` (distance decay × P(not cancelled within 5 s)) vs `obi_dist` (same decay
alone) at the 5 s horizon. The decay is shared, so only the reliability term differs. This test was committed
to the repository ([579984a](https://github.com/leahbenarroch/order-reliability-/commit/579984a)) **before**
any test-day result was computed.

Statistics: Spearman IC between the signal at second *t* and the mid-price return from *t* to *t+h*.
Confidence intervals use a block bootstrap over 10-minute blocks (500 resamples), which accounts for
overlapping horizons and autocorrelation.

## Results (test days, Oct + Nov pooled)

**Order models** (AUC on unseen days)

| Label | Base rate | Full model | Distance only |
|---|---|---|---|
| Not cancelled within 5 s | 63% | **0.824** | 0.571 |
| Trades before being cancelled | 13% | **0.931** | 0.656 |

**Signal IC by horizon**

| Signal | 1 s | 5 s | 30 s | 60 s |
|---|---|---|---|---|
| `obi_l1`: top-of-book imbalance | **0.192** | **0.198** | 0.110 | 0.077 |
| `obi_dist`: distance-weighted (λ = 0.25 bps) | 0.166 | 0.187 | **0.118** | **0.085** |
| `micro_dev`: microprice − mid | 0.176 | 0.185 | 0.106 | 0.075 |
| **`obi_dist_stay`: distance × P(stay)** | 0.154 | 0.175 | 0.111 | 0.078 |
| `ofi_5s`: order flow imbalance | 0.137 | 0.133 | 0.054 | 0.035 |
| `obi_distprob`: P(fill \| distance) | 0.114 | 0.129 | 0.089 | 0.066 |
| `obi_5bps`: unweighted depth within 5 bps | 0.094 | 0.095 | 0.061 | 0.045 |
| `obi_stay`: P(stay) only | 0.056 | 0.074 | 0.057 | 0.044 |
| `obi_fill`: P(fill) only | 0.032 | 0.056 | 0.054 | 0.054 |
| `trade_imb_5s`: trade imbalance | 0.045 | 0.038 | 0.021 | 0.020 |

**Primary test:** `obi_dist_stay` − `obi_dist` at 5 s: **−0.0114, 95% CI [−0.0138, −0.0092]**. Rejected
in the unfavourable direction. The same sign holds on each test day separately and in low, mid and
high volatility regimes (`results/summary.json`).

## Why reliability doesn't help (interpretation)

- **Distance already captures what matters.** The predictive content of imbalance sits almost entirely
  at the best price (λ = 0.25 bps, the sharpest decay in the grid, and L1 imbalance is the best signal).
  Near the touch, orders that are about to be cancelled still reflect someone's intent at that moment,
  so down-weighting them removes information rather than noise.
- **Reliability is mostly about the order, not the market.** Age and size dominate the model. They say
  *who* placed the order (a 100 ms-timer bot vs a patient trader), not where the price is going.
- **Fill probability is endogenous to the price move** (adverse selection), so it is the wrong weight
  for a predictive signal.

## Data and validation

**Source:** Coinbase's `full` channel (`received / open / match / change / done`) archived by
[Tardis.dev](https://tardis.dev), which serves the 1st of each month for free. Coinbase's live
order-by-order feed now requires an institutional login (confirmed in Step 0).

| Day | Messages | Trades | Tardis disconnects | Valid seconds |
|---|---|---|---|---|
| 2026-06-01 | 82.6M | 776,578 | 11 | 99.91% |
| 2026-07-01 | 84.3M | 1,003,646 | 4 | 99.97% |
| 2026-08-01 | 42.7M | 352,014 | 0 | 99.99% |
| 2026-09-01 | 64.6M | 593,212 | 12 | 99.93% |
| 2026-10-01 | 61.4M | 489,258 | 1 | 99.99% |
| 2026-11-01 | 26.6M | 317,946 | 0 | 99.997% |

**Is the rebuilt book right?** Under price-time priority, every trade must execute against the order at
the front of the queue at the best price. Checked for every trade (`python -m book.verify`):
**3,532,654 of 3,532,654 trades (100%)** hit exactly the order our book had first in line, on the right
side, at the right price, with enough size. All table invariants (`python -m book.invariants`) are zero:
no crossed spreads, inconsistent queue positions, negative ages, rows from invalid seconds, or fills from
unknown orders.

**Data handling.**
- The book is trusted only after a snapshot and until a sequence gap or a Tardis disconnect (an empty
  line in the archive).
- Messages recorded before a snapshot but carrying a higher sequence number are applied on top of it.
- Seconds without a trusted book produce no features or targets.
- Orders that disappear during an outage are labelled unknown (their end time is the start of the
  outage), never "cancelled".

## Pipeline

```
history/tardis.py     download 1-minute chunks (resumable, retried), per-day quality report
book/lob.py           L3 book: integer cents/satoshis, FIFO queue per price level
book/replay.py        replay a day -> per-second samples, per-order rows (within 5 bps), lifecycles, fills
book/verify.py        every trade must hit the front of the best queue
book/invariants.py    table-level consistency checks
analysis/features.py  point-in-time features, labels, baseline signals, forward returns
analysis/run.py       models, signals, IC, bootstrap, regimes, results/ and charts
analysis/describe.py  order lifetime statistics
collector/            live Bitstamp L3 collector (built first; not used for the results)
tests/                52 tests
```

Reproduce (about 1 hour and ~5 GB of downloads):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m history.tardis --days 2026-06-01 2026-07-01 2026-08-01 2026-09-01 2026-10-01 2026-11-01
.venv/bin/python -m book.replay   --days 2026-06-01 2026-07-01 2026-08-01 2026-09-01 2026-10-01 2026-11-01
.venv/bin/python -m book.verify   --days 2026-11-01
.venv/bin/python -m analysis.run && .venv/bin/python -m analysis.describe
.venv/bin/python -m pytest
```

## Honest notes: deviations from the original plan

- **Data source.** The plan was weeks of live Bitstamp data from my own collector (built and tested,
  see `collector/`). I switched to 6 historical Coinbase days to finish in days. Coinbase has sequence
  numbers and explicit fill/cancel reasons, so the data is better, but the 6 days are one per month,
  not consecutive.
- **Primary test redefined after a validation-only dry run.** The first design weighted the book by
  probabilities alone. A dry run on the validation day (no test data) showed that this throws away the
  distance information, so the primary test became distance × reliability vs distance. This was
  committed before running on the test days.
- **Models.** I used gradient boosting only. The planned logistic-regression baseline and survival model
  were not built; unknown outcomes (end-of-day censoring, outages) are excluded instead of modelled.
- **No latency backtest.** Signals are sampled once per second, so sub-second latency cannot be
  simulated. Tradeability is only assessed against fees.
- **Disclosure.** While debugging, I looked at descriptive statistics of Nov 1 (label rates, signal
  ranges), but never at signal-vs-return results on any test day before the final run.

## Limitations and next steps

- One asset, one exchange, six days. Results may differ for large-tick assets, where queue position
  matters more.
- The 1-second sampling is coarse for a 100 ms phenomenon. Event-time sampling would be a natural next step.
- λ landed at the edge of the grid (0.25 bps), which suggests the information is concentrated at the
  touch. Queue-level features of the best level only (e.g. reliability of the first *n* orders in the
  queue) are a more targeted test.
- Use reliability as a **feature for execution** (will my passive order get filled?) rather than for
  direction, where AUC 0.93 is directly useful.

---

## Appendix: Step 0 (choosing a feed) and the live Bitstamp collector

Live 30 s probes (BTC/USD): Coinbase `full`/`level3` require authentication. Bitfinex's raw book can't
tell fills from cancels. Bitstamp `live_orders` works and reports `amount_traded` on every deletion.
The collector in `collector/` records Bitstamp continuously with reconnects, gap markers, REST snapshots
and compressed hourly files. It has 16 tests, including drops, silent sockets, partial subscriptions and
queue overflow, and recorded 22,007 messages with zero loss in a 90 s live run.

```bash
.venv/bin/python -m collector --pair btcusd --out data --duration 90
```

Raw market data is not committed to this repository.
