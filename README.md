# Order Reliability: Which Orders in the Book Are Real?

A study of 362 million Coinbase BTC-USD order-book messages. The question: does knowing which resting
orders are *real* liquidity improve short-term price prediction?

**Short answer:** which orders are real is highly predictable (AUC up to 0.93 on unseen days), but
weighting the order book by it does **not** improve price prediction. The pre-registered test finds a small,
statistically significant *decrease* in predictive power.

## Contents

1. [Summary](#1-summary)
2. [Key findings](#2-key-findings)
3. [Data](#3-data)
4. [Method](#4-method)
5. [Validation of the order book](#5-validation-of-the-order-book)
6. [Results](#6-results)
7. [Interpretation](#7-interpretation)
8. [Limitations and next steps](#8-limitations-and-next-steps)
9. [Deviations from the original plan](#9-deviations-from-the-original-plan)
10. [Reproducing the results](#10-reproducing-the-results)
11. [Repository structure](#11-repository-structure)
12. [Appendix: feed selection and live collector](#12-appendix-feed-selection-and-live-collector)

---

## 1. Summary

Standard order book imbalance treats every resting order equally. On Coinbase BTC-USD, however,
**98–99% of orders are cancelled without ever trading**, and the median cancelled order lives about
**100 ms**. This project asks whether an imbalance signal that down-weights unreliable orders predicts
price moves better.

| | Result (out of sample, Oct + Nov 2026) |
|---|---|
| Predicting "not cancelled within 5 s" | AUC **0.824** (distance from mid alone: 0.571) |
| Predicting "trades before being cancelled" | AUC **0.931** (distance from mid alone: 0.656) |
| **Primary test:** distance × reliability vs distance alone, 5 s | ΔIC **−0.0114**, 95% CI [−0.0138, −0.0092] |
| Best single signal | Top-of-book imbalance, IC 0.198 at 5 s |
| Tradeable at retail costs? | No: ~0.47 bps edge vs ≥10 bps round-trip fees |

## 2. Key findings

1. **Most of the book is not real.** 98–99% of resting orders are cancelled without trading, and 46–68%
   of cancellations happen within 100 ms. There is a sharp spike at **exactly 100 ms** (15–50% of all
   cancels, depending on the day), consistent with algorithms running a fixed 100 ms cancel timer.
2. **Reliability is predictable, mainly from an order's age and size.** Orders that have already survived
   for a while, and orders of particular sizes, are far more likely to stay. Distance from mid alone
   explains little.
3. **Reliability adds no price information beyond distance.** The best signals are concentrated at the
   best price. Multiplying them by the probability of staying slightly dilutes them.
4. **Fill probability carries adverse selection.** The orders most likely to be filled are the ones about
   to be hit just before the price moves against them, so weighting by fill probability works against
   the signal (IC 0.056 vs 0.187 at 5 s).
5. **There is a little complementary information.** Added to the baseline signals in a linear model,
   the reliability signals raise out-of-sample R² at 5 s from 0.0185 to 0.0200 (exploratory, no
   confidence interval).

![Cancelled order lifetimes](results/cancel_lifetimes.png)

## 3. Data

Coinbase's `full` channel provides every order event: `received`, `open`, `match`, `change` and `done`
(with reason `filled` or `canceled`), each with an exchange sequence number. Coinbase's live
order-by-order feed now requires an institutional login, so the data comes from
[Tardis.dev](https://tardis.dev), which archives it and serves the first day of each month for free.

| Day | Messages | Trades | Tardis disconnects | Seconds with a valid book |
|---|---|---|---|---|
| 2026-06-01 | 82.6M | 776,578 | 11 | 99.91% |
| 2026-07-01 | 84.3M | 1,003,646 | 4 | 99.97% |
| 2026-08-01 | 42.7M | 352,014 | 0 | 99.99% |
| 2026-09-01 | 64.6M | 593,212 | 12 | 99.93% |
| 2026-10-01 | 61.4M | 489,258 | 1 | 99.99% |
| 2026-11-01 | 26.6M | 317,946 | 0 | 99.997% |
| **Total** | **362.2M** | **3,532,654** | | |

Raw market data is not committed to this repository.

## 4. Method

### 4.1 Order book reconstruction

Each day is replayed into a price-time priority order book. Prices are stored in integer cents and sizes in
integer satoshis, and each price level is a FIFO queue. The book is trusted only between a snapshot and
the next sequence gap or Tardis disconnect (an empty line in the archive). Messages recorded before a
snapshot but carrying a higher sequence number are applied on top of it. Seconds without a trusted book
produce no features or targets.

Every second, the replay records the book state and one row per resting order within 5 bps of the mid
price. Each row includes distance, queue position, level size, order size, age and number of changes.
It also records every order's outcome and every fill.

### 4.2 Labels

| Label | Meaning | Unknown when |
|---|---|---|
| `y_stay` | The order is **not cancelled within 5 s** without trading first | the order is lost in an outage, or the day ends within 5 s |
| `y_fill` | The order **trades before being cancelled** | the order is still open at the end of the day, or lost in an outage |

Unknown outcomes are excluded rather than counted as negatives. Orders that vanish during an outage end
when the outage began, which is the last moment they were known to be alive.

### 4.3 Models

Two gradient-boosted classifiers (scikit-learn `HistGradientBoostingClassifier`) predict each label from
point-in-time features: distance, level rank, queue ahead, level size, order size, age, size changes,
whether the size is a round number, spread, recent volatility, recent trades, own-side depth and
cancellations in the last second. A distance-only model of each label is the reference.

### 4.4 Signals

All signals are computed every second and compared on the same seconds.

| Signal | Definition |
|---|---|
| `obi_l1` | Imbalance of the best bid and ask sizes |
| `obi_5bps` | Imbalance of all depth within 5 bps |
| `obi_dist` | Imbalance with each order weighted by exp(−distance / λ) |
| `obi_distprob` | Imbalance weighted by P(fill \| distance) |
| `micro_dev` | Microprice minus mid, in bps |
| `ofi_5s` | Order flow imbalance (Cont, Kukanov & Stoikov) over 5 s |
| `trade_imb_5s` | Buyer- minus seller-initiated volume over 5 s |
| **`obi_dist_stay`** | **Imbalance weighted by exp(−distance / λ) × P(stay)** |
| `obi_stay` | Imbalance weighted by P(stay) only |
| `obi_fill` | Imbalance weighted by P(fill) only |

### 4.5 Evaluation protocol (fixed before looking at test data)

| Split | Days | Used for |
|---|---|---|
| Train | Jun, Jul, Aug | fitting the order models (10% of seconds, 5.7M order rows) |
| Validation | Sep | choosing λ, fitting linear signal weights, volatility-regime thresholds |
| **Test** | **Oct, Nov** | **reported results, run once** |

- **Primary test:** `obi_dist_stay` against `obi_dist` at the 5 s horizon. Both use the same λ, so only the
  reliability term differs. The test was committed
  ([17f1e0a](https://github.com/leahbenarroch/order-reliability-/commit/17f1e0a)) before any
  test-day result was computed.
- **Metric:** Spearman information coefficient (IC) between a signal at second *t* and the mid-price
  return from *t* to *t + h*, for *h* = 1, 5, 30 and 60 s. A return is used only if every second in
  between has a valid book.
- **Uncertainty:** a block bootstrap over 10-minute blocks (500 resamples), which accounts for
  overlapping horizons and autocorrelation.

## 5. Validation of the order book

Under price-time priority, every trade must execute against the order at the front of the queue at the
best price. This is checked for every trade (`python -m book.verify`):

> **3,532,654 of 3,532,654 trades (100%)** hit exactly the order the reconstructed book had first in line,
> on the correct side, at the correct price, with enough remaining size.

Table-level invariants (`python -m book.invariants`) are zero on all six days: no crossed spreads,
inconsistent queue positions, negative ages, rows from invalid seconds or fills from unknown orders.
Exchange timestamps never go backwards.

## 6. Results

All results are for the test days (Oct + Nov 2026) unless stated otherwise.

### 6.1 Order models

| Label | Base rate | Full model AUC | Distance-only AUC |
|---|---|---|---|
| Not cancelled within 5 s | 63% | **0.824** | 0.571 |
| Trades before being cancelled | 13% | **0.931** | 0.656 |

The predicted probabilities are well calibrated on unseen days. The probability of staying is slightly
underestimated. Order age and size are the most important features.

| | |
|---|---|
| ![Calibration](results/calibration.png) | ![Feature importance](results/feature_importance.png) |

### 6.2 Predictive power of each signal (IC)

| Signal | 1 s | 5 s | 30 s | 60 s |
|---|---|---|---|---|
| `obi_l1` | **0.192** | **0.198** | 0.110 | 0.077 |
| `obi_dist` (λ = 0.25 bps) | 0.166 | 0.187 | **0.118** | **0.085** |
| `micro_dev` | 0.176 | 0.185 | 0.106 | 0.075 |
| **`obi_dist_stay`** | 0.154 | 0.175 | 0.111 | 0.078 |
| `ofi_5s` | 0.137 | 0.133 | 0.054 | 0.035 |
| `obi_distprob` | 0.114 | 0.129 | 0.089 | 0.066 |
| `obi_5bps` | 0.094 | 0.095 | 0.061 | 0.045 |
| `obi_stay` | 0.056 | 0.074 | 0.057 | 0.044 |
| `obi_fill` | 0.032 | 0.056 | 0.054 | 0.054 |
| `trade_imb_5s` | 0.045 | 0.038 | 0.021 | 0.020 |

![Out-of-sample IC by horizon](results/ic_by_horizon.png)

### 6.3 Primary test

`obi_dist_stay` − `obi_dist` at 5 s: **ΔIC = −0.0114, 95% CI [−0.0138, −0.0092]**. The reliability-weighted
signal is significantly worse. The result is consistent across days and volatility regimes (IC at 5 s):

| Subset | `obi_dist` | `obi_dist_stay` | `obi_l1` |
|---|---|---|---|
| 2026-10-01 | 0.205 | 0.190 | 0.190 |
| 2026-11-01 | 0.226 | 0.211 | 0.222 |
| Low volatility | 0.223 | 0.209 | 0.243 |
| Medium volatility | 0.215 | 0.201 | 0.213 |
| High volatility | 0.142 | 0.131 | 0.125 |

### 6.4 Combined linear model (exploratory)

Weights are fitted on the validation day and evaluated on the test days. Baselines: `obi_l1`, `obi_dist`,
`ofi_5s` and `trade_imb_5s`.

| Horizon | R² baselines | R² with reliability signals |
|---|---|---|
| 1 s | 0.0204 | 0.0220 |
| 5 s | 0.0185 | 0.0200 |
| 30 s | 0.0053 | 0.0055 |
| 60 s | 0.0014 | 0.0010 |

### 6.5 Tradeability

The top and bottom 1% of 5 s predictions move about **0.47 bps** on average. A round trip pays the spread
(~0.001 bps) plus two taker fees (≥5 bps each, even at Coinbase's top fee tier), so the signal is not
tradeable at these costs.

## 7. Interpretation

- **Distance already captures what matters.** The predictive content of imbalance sits almost entirely at
  the best price: the sharpest decay in the grid (λ = 0.25 bps) wins, and plain top-of-book imbalance is
  the best signal. Near the touch, an order that is about to be cancelled still reflects someone's intent
  at that moment, so down-weighting it removes information rather than noise.
- **Reliability describes the order, not the market.** Age and size dominate the model. They reveal *who*
  placed an order (for example a 100 ms-timer algorithm or a patient trader), not where the price is going.
- **Fill probability is endogenous to the price move.** Orders are filled when the price moves through
  them (adverse selection), which makes fill probability the wrong weight for a directional signal.

## 8. Limitations and next steps

- **Scope:** one asset, one exchange and six non-consecutive days. Large-tick assets, where queue position
  matters more, may behave differently.
- **Sampling:** one-second sampling is coarse for a phenomenon that happens at 100 ms. Event-time
  sampling is a natural next step.
- **Decay grid:** λ landed at the edge of the grid (0.25 bps), which points to information concentrated
  at the touch. Reliability features restricted to the first few orders of the best queue are a more
  targeted test.
- **Better use of the models:** reliability is likely more valuable for **execution** (will a passive
  order be filled?) than for direction, where an AUC of 0.93 is directly useful.

## 9. Deviations from the original plan

- **Data source.** The original plan was to record weeks of live Bitstamp data with the collector in
  `collector/`. To finish in days, the analysis uses six historical Coinbase days instead. Coinbase
  provides sequence numbers and explicit fill/cancel reasons, so the data is better, but the days are
  one per month rather than consecutive.
- **Primary test.** The first design weighted the book by probabilities alone. A dry run on the validation
  day only showed that this discards the distance information, so the primary test became distance ×
  reliability against distance. This change was committed before any test-day result was computed.
- **Models.** Only gradient boosting was used. The planned logistic-regression baseline and survival model
  were not built; unknown outcomes are excluded instead of modelled.
- **Latency.** Signals are sampled once per second, so sub-second latency could not be simulated.
  Tradeability is assessed against fees only.
- **Disclosure.** During debugging, descriptive statistics of 2026-11-01 (label rates, signal ranges) were
  inspected. No signal-versus-return result on any test day was looked at before the final run.

## 10. Reproducing the results

Requires Python 3.9+, about 1 hour and about 5 GB of downloads.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt

DAYS="2026-06-01 2026-07-01 2026-08-01 2026-09-01 2026-10-01 2026-11-01"
.venv/bin/python -m history.tardis --days $DAYS        # download and quality-check
.venv/bin/python -m book.replay   --days $DAYS        # rebuild the book, write tables
.venv/bin/python -m book.verify   --days $DAYS        # check every trade against the book
.venv/bin/python -m book.invariants --days $DAYS
.venv/bin/python -m analysis.run                      # models, signals, results/ and charts
.venv/bin/python -m analysis.describe                 # order lifetime statistics
.venv/bin/python -m pytest                            # 52 tests
```

## 11. Repository structure

```
history/tardis.py       download 1-minute chunks (resumable, retried) and a per-day quality report
book/lob.py             L3 order book: integer prices and sizes, FIFO queue per price level
book/replay.py          replay a day into per-second samples, order rows, lifecycles and fills
book/verify.py          check that every trade hits the front of the best queue
book/invariants.py      table-level consistency checks
analysis/features.py    point-in-time features, labels, baseline signals and forward returns
analysis/run.py         models, signals, IC, bootstrap, regimes, results and charts
analysis/describe.py    order lifetime statistics
collector/              live Bitstamp L3 collector (not used for the results)
step0/                  feed probes used to choose a data source
tests/                  52 tests
results/                summary JSON files and charts
deploy/                 systemd unit for running the collector on a server
```

## 12. Appendix: feed selection and live collector

**Feed selection.** Live 30-second probes of BTC/USD order-by-order feeds found that Coinbase's `full` and
`level3` channels require authentication, and that Bitfinex's raw book cannot distinguish fills from
cancels. Bitstamp's `live_orders` works and reports `amount_traded` on every deletion.

**Live collector.** `collector/` records Bitstamp `live_orders` and `live_trades` continuously. It saves
messages verbatim with receive timestamps in hourly compressed files, takes REST snapshots after every
subscription and every 10 minutes, and marks every period of untrusted data. Its 16 tests cover dropped
and silent connections, reconnect requests, partial subscriptions, failed snapshots, queue overflow,
crash-truncated files and clock steps. A 90-second live run recorded 22,007 messages with no loss.

```bash
.venv/bin/python -m collector --pair btcusd --out data --duration 90
```
