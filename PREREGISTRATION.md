# Pre-registration: extensions (Phases 1–3)

This document fixes the hypotheses, definitions, thresholds and decision rules for the extensions
**before** any of them is implemented or run. It is committed to the repository first, so the commit
history shows that nothing here was adjusted after seeing results.

When this was written, the new days had only been downloaded and checked for data quality
(message counts, sequence gaps, disconnects, book consistency). No feature, label or signal had been
computed on them.

## 1. Data split

| Split | Days | Notes |
|---|---|---|
| Train | 2026-01-01, 02-01, 03-01, 06-01, 07-01, 08-01 | fitting all models |
| Validation | 2026-09-01, 10-01, 11-01 | choosing any free parameter |
| **Test (locked)** | **2026-04-01, 2026-05-01, 2026-12-01** | **used once per phase, at the end** |

- 2026-10-01 and 2026-11-01 were the test days of the original study. Their results are known, so they are
  demoted to validation.
- 2026-04-01 and 2026-05-01 lie between training days in time; 2026-12-01 is strictly after all other
  days. Results on 2026-12-01 alone are reported separately as a forward-in-time check.
- The original study (README sections 1–9) is not re-run or modified. Its split and results stand as published.

## 2. Rules

1. Each phase's code, including its evaluation script, is committed before its test run.
2. Each phase's test run happens **once**. If a bug is found afterwards, it is fixed and the test is
   re-run, and **both** results are reported together with the fix.
3. All results are reported whatever their direction, in a new README section. The original results stay as they are.
4. Free parameters are chosen on validation days only. Where this document fixes a value, it is not tuned.

## 3. Shared methodology

- Order book reconstruction, validity rules, forward returns and the information coefficient (IC) are
  exactly as in the original study (README section 4).
- Uncertainty: block bootstrap over 10-minute blocks, **1,000** resamples.
- **Multiple testing:** there are three primary hypotheses (H1–H3). Each is decided with a
  **98.33% confidence interval** (Bonferroni, 95% family-wise). The 95% interval is also reported.
- Models: `HistGradientBoostingClassifier` with the same hyperparameters as the original study, unless
  stated otherwise.

## 4. Phase 1: moved liquidity versus fake liquidity

**Motivation.** A cancellation followed immediately by a new order of the same size at a nearby price
on the same side is most likely a participant *repricing*, not withdrawing. The original label treats
it as unreliable liquidity.

**Replacement link (primary definition).** A cancelled order A (done reason `canceled`, never filled) is
linked to a new resting order B if all of the following hold:
- B is on the same side as A,
- B opens within **10 ms** after A's cancellation (exchange time),
- |price(B) − price(A)| ≤ **2 bps** of the mid price at A's cancellation,
- size(B) is within **±10%** of A's remaining size.

Each cancellation links to at most one new order and each new order to at most one cancellation:
the earliest eligible B is taken, and ties are broken by smallest price difference. Linked orders form
**chains** (A → B → C …).

**Sensitivity grid (reported, not used for decisions):** time window {1, 10, 100} ms × price tolerance
{0, 2, 5} bps × size tolerance {exact, ±10%}.

**Chance-link estimate (placebo).** The same matching is run with the time window shifted to
[1,000, 1,010] ms after the cancellation. The placebo link rate estimates how many primary links are
coincidences, and is reported next to the primary rate.

**Descriptive outputs.** Share of cancellations that are replacements; the same share within the
100 ms cancellation spike; chain length distribution.

**Label.** `y_stay_chain` = the order's chain is **not** ended within 5 s, where a chain ends when its
last order is cancelled without a replacement link and without trading. Unknown cases are handled as in
the original `y_stay`.

**Hypothesis H1.** On test days, at 5 s, the IC of `obi_dist_staychain`
(weight = exp(−distance / λ) × P(`y_stay_chain`)) is higher than the IC of `obi_dist`.
λ is chosen on validation days from the original grid {0.25, 0.5, 1, 2, 5} bps by IC of `obi_dist`
at 5 s, and is shared by both signals.
**Supported** if the 98.33% CI of ΔIC lies entirely above 0. **Contradicted** if it lies entirely
below 0. Otherwise **inconclusive**.

## 5. Phase 2: reliable top-of-book imbalance

**Motivation.** The best signal in the original study was top-of-book imbalance (`obi_l1`), but
reliability was only tested against the distance-weighted signal.

**Signal.** `obi_l1_rel` = (Σ_bid p·q − Σ_ask p·q) / (Σ_bid p·q + Σ_ask p·q), summing over the orders at
the best bid and the best ask only, where p is P(`y_stay`) from the order-level model retrained on the
new training days, and q is order size.

**Hypothesis H2.** On test days, at 5 s, IC(`obi_l1_rel`) > IC(`obi_l1`). Same decision rule as H1.
Secondary (reported, not decisive): the same comparison at 1 s, and with p from the Phase 1 chain model.

## 6. Phase 3: execution, predicting passive fills

**Question.** If an infinitesimally small passive order joined the back of the best bid (or best ask)
queue at time t, would it be filled within T seconds?

**Virtual order.** At every 5th second t with a valid book, and for each side, a virtual order is
placed at the back of the queue at the best price P. Let S be the set of orders resting at P at time t.
The virtual order is **filled** at the first time after t that either:
- a trade on that side executes at price P against a maker order that is **not** in S
  (under FIFO, the virtual order must already have been filled), or
- a trade on that side executes at a price **worse** than P for the maker (lower for bids, higher for
  asks), meaning the price traded through P.

The outcome is **unknown** if the book becomes invalid, or the day ends, before T. Known limitation:
an order in S that changes price away and back after t is treated as part of S.

**Target.** `filled_within_5s` (primary); T = 1 s and 30 s are secondary.

**Features.**
- *Baseline model:* raw queue ahead (Σ size over S), level size on the opposite side, spread, recent
  volatility, recent trades, and `obi_l1`.
- *Reliability model:* the baseline features plus effective queue ahead (Σ P(`y_stay`)·size over S)
  and the mean P(`y_stay`) over S.

The two models are identical gradient-boosted classifiers that differ only in these two features.

**Hypothesis H3.** On test days, the reliability model has a higher AUC for `filled_within_5s` than the
baseline model. Same decision rule as H1, with the bootstrap over 10-minute blocks of virtual orders.
Log-loss and calibration are reported as secondary metrics.

## 7. Not pre-registered (exploratory)

The following are reported as exploratory and carry no hypothesis:
- A survival model of time to cancellation, a logistic-regression baseline and probability
  recalibration (Phase 4).
- Phase 5 ideas (behavioural clustering, 100 ms sampling, ETH-USD, market-making simulation), if
  undertaken.
