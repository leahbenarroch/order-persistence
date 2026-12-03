# Order Persistence and Price Discovery in Limit Order Books

A study of Coinbase BTC-USD order-book messages: 362 million in the main six-day study and 742 million
across all 12 days. The question: does knowing which resting
orders will *persist* (rather than be cancelled within seconds) improve short-term price prediction?
Throughout, an order's **reliability** means its predicted probability of persisting.

**Short answer:** which orders persist is highly predictable (AUC up to 0.93 on unseen days), but
weighting the order book by it does **not** improve price prediction. The pre-registered test finds a small,
statistically significant *decrease* in predictive power. A pre-registered follow-up on three new days
confirms this, estimates that **26–37% of never-filled cancellations on the three held-out test days are
consistent with repricing** rather than withdrawal (inferred without trader identities, after subtracting
chance matches), and finds that reliability helps predict passive fills only negligibly
(AUC +0.0008).

[![tests](https://github.com/leahbenarroch/order-reliability-/actions/workflows/tests.yml/badge.svg)](https://github.com/leahbenarroch/order-reliability-/actions/workflows/tests.yml)

> **Highlights**
>
> - **Built** an order-by-order (L3) replay of the Coinbase BTC-USD book: 362M messages in the six-day main
>   study, extended to 742M messages over 12 days. All 7,973,236 trades hit the front of the best queue, and
>   all consistency checks pass on every day.
> - **Predicted** order persistence on unseen days: AUC 0.82 for "not cancelled within 5 s" and 0.93 for
>   "trades before being cancelled", against 0.57 and 0.66 for distance from mid alone.
> - **Tested** three pre-registered ways of using persistence for 5 s price prediction. All three are
>   significantly *worse* than the plain signal, so the result is reported as a negative one.
> - **Estimated** that 16–37% of never-filled cancellations across the six validation and test days are
>   consistent with repricing (placebo: 2–6%), and isolated a
>   100 ms cancel pattern of about one million orders a day that is almost never repriced.
> - **Measured** the execution use case: persistence improves passive fill prediction by only +0.0008 AUC.

## Contents

1. [Summary](#1-summary)
2. [Key findings](#2-key-findings)
3. [Data](#3-data)
4. [Method](#4-method)
5. [Validation of the order book](#5-validation-of-the-order-book)
6. [Results](#6-results)
7. [Interpretation](#7-interpretation)
8. [Limitations and next steps](#8-limitations-and-next-steps)
9. [Extensions: pre-registered follow-up](#9-extensions-pre-registered-follow-up)
10. [Deviations from the original plan](#10-deviations-from-the-original-plan)
11. [Reproducing the results](#11-reproducing-the-results)
12. [Repository structure](#12-repository-structure)
13. [Appendix: feed selection and live collector](#13-appendix-feed-selection-and-live-collector)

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

1. **Most resting orders are fleeting.** 98–99% of resting orders are cancelled without trading, and 46–68%
   of cancellations happen within 100 ms. A cancellation is not proof that an order was fake: it could
   have traded while it rested, and a third or less of cancellations are repricings (section 9.1). There is a sharp spike at **exactly 100 ms** (15–50% of all
   cancels, depending on the day), consistent with algorithms running a fixed 100 ms cancel timer.
2. **Reliability is predictable, mainly from an order's age and size.** Orders that have already survived
   for a while, and orders of particular sizes, are far more likely to stay. Distance from mid alone
   explains little.
3. **Weighting the book by reliability does not improve price prediction.** The best signals are
   concentrated at the best price, and multiplying them by the probability of staying slightly dilutes
   them. This rules out one way of using reliability (as a weight inside an imbalance signal); it does
   not show that reliability carries no price information at all. A nonlinear model using reliability
   features directly could still find some (finding 5 hints at a little; see section 8).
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

- **Scope:** one asset and one exchange. The main study uses six non-consecutive days and the extensions
  twelve. Large-tick assets, where queue position matters more, may behave differently.
- **Sampling:** one-second sampling is coarse for a phenomenon that happens at 100 ms. Event-time
  sampling is the most promising next step.
- **Decay grid:** λ landed at the edge of the grid (0.25 bps), which points to information concentrated
  at the touch. The extensions test this directly with reliability at the best price only (section 9.2),
  and it does not help either.
- **Execution:** the natural place for reliability is execution rather than direction. Section 9.3 tests
  it for passive fills and finds a real but negligible gain.
- **Participants:** without trader identifiers, repricings are inferred from timing, price and size. The
  placebo bounds chance links, but some genuine repricings with larger changes are missed.
- **Conditional information:** the tests compare fixed aggregation rules, so they do not answer whether
  reliability adds *any* information beyond the standard signals. The direct test is to train the same
  nonlinear model to predict 5 s returns with (A) standard book features, (B) plus reliability features,
  (C) plus replacement-aware reliability and (D) plus the fill model, then compare out-of-sample
  performance. It needs new locked test days and its own pre-registration, so it is left for future work.

## 9. Extensions: pre-registered follow-up

After the main study, three follow-up hypotheses were written down in
[PREREGISTRATION.md](PREREGISTRATION.md) and committed
([db693d6](https://github.com/leahbenarroch/order-reliability-/commit/db693d6)) before any of them was
implemented. They were tested once on three days never used before: **2026-04-01, 2026-05-01 and
2026-12-01**. Models are trained on Jan, Feb, Mar, Jun, Jul and Aug; free parameters are chosen on Sep, Oct
and Nov. Each hypothesis is decided with a 98.33% confidence interval (Bonferroni over three). Validation
results were committed before each test run.

![Hypothesis results](results/extensions/hypotheses.png)

| Hypothesis (test days, 5 s horizon) | Difference, 98.33% CI | Verdict |
|---|---|---|
| **H1** Replacement-aware reliability: distance × P(chain stays) vs distance (ΔIC) | −0.0108 [−0.0125, −0.0090] | Contradicted |
| **H2** Reliable top of book: `obi_l1_rel` vs `obi_l1` (ΔIC) | −0.0131 [−0.0146, −0.0118] | Contradicted |
| **H3** Passive fill model with effective queue vs raw queue (ΔAUC) | +0.0008 [+0.0001, +0.0015] | Supported, but negligible |

### 9.1 Repriced versus withdrawn liquidity (Phase 1)

A cancellation followed by a new order on the same side within 10 ms, within 2 bps of the price and within
10% of the size is treated as a **repricing**, not a withdrawal. A placebo with the same rule shifted 1 s
later estimates chance links.

| Day | Linked to a replacement | Placebo | 100 ms spike: cancels, linked share |
|---|---|---|---|
| 2026-09-01 (val) | 26.4% | 3.0% | 1.30M, 1.7% |
| 2026-10-01 (val) | 24.8% | 2.8% | 1.24M, 2.3% |
| 2026-11-01 (val) | 18.8% | 2.3% | 0.98M, 0.7% |
| 2026-04-01 (test) | 42.4% | 6.1% | 0.23M, 62.1% |
| 2026-05-01 (test) | 43.3% | 6.2% | 0.06M, 45.3% |
| 2026-12-01 (test) | 29.5% | 3.5% | 1.08M, 2.7% |

- **An estimated 16–37% of never-filled cancellations are consistent with repricing** after subtracting the
  placebo rate (26–37% on the three test days). These are inferred links, since trader identities are not
  available. Chains are
  typically 2–3 orders long, and on the validation days 1% of chains contain 18 or more orders.
- **The 100 ms spike is mostly not repricing.** From September onwards about one million cancellations per
  day happen at exactly 100 ms and almost none of them are replaced (below the placebo rate). On April
  and May the spike is much smaller and half of it is repricing. This looks like a specific "flickering"
  algorithm that appeared during the period.
- Treating repriced orders as still present improves the label (chain model AUC 0.857 on test days), but
  **H1 is contradicted**: the reliability-weighted signal is worse on every test day (IC at 5 s: Apr 0.185
  → 0.171, May 0.207 → 0.192, Dec 0.289 → 0.282).

![Repricing share](results/extensions/repricing_share.png)

### 9.2 Reliable top-of-book imbalance (Phase 2)

The original study tested reliability against the distance-weighted signal, not against the best signal,
top-of-book imbalance. `obi_l1_rel` weights each order at the best bid and ask by P(not cancelled within
5 s). As a sanity check, the unweighted version recomputed from the rebuilt book matches `obi_l1` to 5 × 10⁻⁸.

**H2 is contradicted**: −0.0131 at 5 s and −0.0188 at 1 s. The replacement-aware variant (−0.0092) and
2026-12-01 alone (−0.0066) are also negative.

### 9.3 Passive fill prediction (Phase 3)

Every 5 seconds, a virtual order joins the back of the best bid and best ask queue. It is filled at the first
later trade on its side against an order that was not ahead of it, or at a worse price. On test days,
103,634 virtual orders filled within 1, 5 and 30 s in 26%, 57% and 82% of cases. Two identical classifiers
predict a fill within 5 s, one with the raw queue ahead and one that also gets the **effective queue**
(Σ P(stay) × size of the orders ahead).

**H3 is supported but economically negligible**: AUC rises from 0.7126 to 0.7134. The gain is also
significant at 1 s (+0.0014), not at 30 s (+0.0005), and not on 2026-12-01 alone (+0.0007,
CI [−0.0003, +0.0016]). It was not significant on the validation days either (+0.0006). The size of the
queue ahead already carries almost all the information; knowing which of those orders will leave adds
very little.

### 9.4 Exploratory checks (Phase 4, not pre-registered)

- **Model choice:** a logistic regression reaches AUC 0.874 for "not cancelled within 5 s" on test days,
  against 0.881 for gradient boosting. Most of the predictability is close to linear in the features.
- **Calibration:** the model under-predicts staying on test days (mean prediction 0.636 vs 0.661 observed).
  Isotonic recalibration fitted on validation days does not fix it (Brier 0.1319 → 0.1327), which suggests
  the shift varies from day to day.

### 9.5 What the extensions change

The main conclusion holds on new data and under every variant tried: in three pre-registered
price-prediction comparisons across two studies (the original primary test, H1 and H2), weighting the book
by order reliability never improved price prediction. As in section 2, this is a statement about these
aggregation rules, not a proof that reliability carries no price information. The extensions add two things. First, a decomposition of cancellations into repricings (a third or less) and
genuine withdrawals, including a 100 ms withdrawal pattern. Second, the only measurable use of reliability
is execution, and even there the gain is tiny.

## 10. Deviations from the original plan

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

Extensions:
- **Not done:** the survival model of time to cancellation (Phase 4) and all optional Phase 5 ideas
  (behavioural clustering, 100 ms sampling, ETH-USD, market-making simulation).
- **Definitions fixed in code before any run but not written in the pre-registration:** the 100 ms spike
  window (lifetime within ±1 ms of 100 ms), and orienting `obi_l1` to the virtual order's own side in Phase 3.
- **Phase 3 caveat:** the reliability model's training features use P(stay) from a model fitted on the
  same training days, so they are slightly in-sample there. This introduces a potential train–test
  discrepancy in the second-stage model; cross-fitting the first-stage predictions would address it.
- **Test-day choice:** 2026-04-01 and 2026-05-01 lie between training days in time; only 2026-12-01 is a
  strictly forward test, and it is reported separately.

## 11. Reproducing the results

Requires Python 3.9+, about 1 hour per six days of data and about 5 GB of downloads per six days.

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
.venv/bin/python -m pytest                            # 73 tests
```

Extensions (all 12 days: the six above plus 2026-01-01, 02-01, 03-01, 04-01, 05-01 and 12-01):

```bash
.venv/bin/python -m analysis.ext phase1 --split val   # validation run, any time
.venv/bin/python -m analysis.ext phase1 --split test  # single test run (refuses to run twice)
.venv/bin/python -m analysis.ext23 --split val
.venv/bin/python -m analysis.ext23 --split test
.venv/bin/python -m analysis.ext_charts
```

Checks: `scripts/ci.sh` runs the test suite in fresh environments on Python 3.9 and 3.12. GitHub Actions
runs the same script on every push, and `scripts/install-hooks.sh` installs a pre-push hook that runs it
locally first.

## 12. Repository structure

```
history/tardis.py       download 1-minute chunks (resumable, retried) and a per-day quality report
book/lob.py             L3 order book: integer prices and sizes, FIFO queue per price level
book/replay.py          replay a day into per-second samples, order rows, lifecycles and fills
book/verify.py          check that every trade hits the front of the best queue
book/invariants.py      table-level consistency checks
analysis/features.py    point-in-time features, labels, baseline signals and forward returns
analysis/run.py         models, signals, IC, bootstrap, regimes, results and charts
analysis/describe.py    order lifetime statistics
analysis/replacements.py  link cancellations to replacements, chains, placebo (extensions, Phase 1)
analysis/ext.py         extensions: shared models and statistics, Phase 1
analysis/ext23.py       extensions: Phases 2, 3 and 4
analysis/ext_charts.py  extension charts
PREREGISTRATION.md      hypotheses and rules for the extensions, committed before they were run
collector/              live Bitstamp L3 collector (not used for the results)
step0/                  feed probes used to choose a data source
tests/                  73 tests
results/                summary JSON files and charts (extensions in results/extensions/)
scripts/                CI script run locally and on GitHub; pre-push hook installer
deploy/                 systemd unit for running the collector on a server
```

## 13. Appendix: feed selection and live collector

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
