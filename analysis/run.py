"""Full analysis: train fill models, build signals, evaluate out of sample, write results/.

Protocol (fixed before looking at test data):
  train  = Jun, Jul, Aug 1st   -> fit the order models
  val    = Sep 1st             -> choose the distance-weighting baseline's decay; fit signal-combination weights
  test   = Oct, Nov 1st        -> report; used once

Run:  python -m analysis.run
"""
import json
import logging
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .features import (HORIZONS, N, ORDER_FEATURES, TEST_DAYS, TRAIN_DAYS, VAL_DAYS, Day,
                       weighted_obi)

log = logging.getLogger(__name__)
ROOT = "data"
OUT = pathlib.Path("results")
SEED = 7
TRAIN_SECONDS_FRAC = 0.10
EVAL_ROW_FRAC = 0.02
CHUNK = 6 * 3600
LAMBDAS = [0.25, 0.5, 1.0, 2.0, 5.0]   # bps decay grid for the distance-weighted baseline
TARGETS = ["y_stay", "y_fill"]
BASELINES = ["obi_l1", "obi_5bps", "obi_dist", "obi_distprob", "micro_dev", "ofi_5s", "trade_imb_5s"]
# PRIMARY pre-declared test (decided after the Sep-only dry run, before any test-day result):
#   obi_dist_stay (distance decay x P(not cancelled within 5 s)) vs obi_dist (best distance decay), 5 s horizon.
# Secondary: obi_stay and obi_fill (probability weights alone).
PRIMARY = ("obi_dist_stay", "obi_dist", 5)
OURS = ["obi_dist_stay", "obi_stay", "obi_fill"]
BLOCK = 600                              # seconds per bootstrap block
N_BOOT = 500


# ------------------------------------------------------------------------- model training
def make_model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1,
                                          random_state=SEED)


def training_frame(rng):
    parts = []
    for day in TRAIN_DAYS:
        d = Day(ROOT, day)
        valid_s = d.ctx.loc[d.ctx["valid"], "t"].to_numpy()
        secs = rng.choice(valid_s, int(len(valid_s) * TRAIN_SECONDS_FRAC), replace=False)
        f = d.order_rows(seconds=np.sort(secs))
        f["day"] = day
        parts.append(f)
        log.info("train %s: %d rows from %d seconds", day, len(f), len(secs))
    return pd.concat(parts, ignore_index=True)


def fit_models(train):
    models = {}
    for y in TARGETS:
        m = train[y].notna()
        X, Y = train.loc[m, ORDER_FEATURES], train.loc[m, y].astype(int)
        t0 = time.monotonic()
        models[(y, "full")] = make_model().fit(X, Y)
        models[(y, "distance")] = make_model().fit(train.loc[m, ["dist_bps"]], Y)
        log.info("%s: trained on %d rows (base rate %.3f) in %.0fs", y, m.sum(), Y.mean(), time.monotonic() - t0)
    return models


# ------------------------------------------------------------------------- scoring a day
def score_day(day, models, rng):
    """Per-second signals for one day + a random subsample of scored order rows."""
    d = Day(ROOT, day)
    ctx = d.ctx
    acc = {}
    samples = []
    for a in range(0, N, CHUNK):
        f = d.order_rows(t_range=(a, a + CHUNK))
        if not len(f):
            continue
        X = f[ORDER_FEATURES]
        p_stay = models[("y_stay", "full")].predict_proba(X)[:, 1]
        p_fill = models[("y_fill", "full")].predict_proba(X)[:, 1]
        p_dist = models[("y_fill", "distance")].predict_proba(f[["dist_bps"]])[:, 1]
        p_stay_dist = models[("y_stay", "distance")].predict_proba(f[["dist_bps"]])[:, 1]
        weights = {"obi_stay": p_stay, "obi_fill": p_fill, "obi_distprob": p_dist}
        for lam in LAMBDAS:
            decay = np.exp(-f["dist_bps"].to_numpy() / lam)
            weights[f"obi_dist_{lam}"] = decay
            weights[f"obi_dist_stay_{lam}"] = decay * p_stay
        for name, w in weights.items():
            wq = w * f["size_btc"].to_numpy()
            idx = f["t"].to_numpy() + f["side"].to_numpy().astype(np.int64) * N
            acc[name] = acc.get(name, 0) + np.bincount(idx, weights=wq, minlength=2 * N)
        keep = rng.random(len(f)) < EVAL_ROW_FRAC
        sub = f.loc[keep, ["t", "y_stay", "y_fill"] + ORDER_FEATURES].copy()
        sub["p_stay"], sub["p_fill"] = p_stay[keep], p_fill[keep]
        sub["p_dist"], sub["p_stay_dist"] = p_dist[keep], p_stay_dist[keep]
        samples.append(sub)
        log.info("%s: scored %d rows in [%d, %d)", day, len(f), a, a + CHUNK)
    sig = ctx.copy()
    for name, s in acc.items():
        bid, ask = s[:N], s[N:]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (bid - ask) / (bid + ask)
        v[(bid + ask) == 0] = np.nan
        sig[name] = v
    sig["day"] = day
    sub = pd.concat(samples, ignore_index=True)
    sub["day"] = day
    return sig, sub


# ------------------------------------------------------------------------- statistics
def rank(x):
    return pd.Series(x).rank().to_numpy()


def ic(sig, col, h):
    m = sig[[col, f"ret_{h}s"]].dropna()
    if len(m) < 100:
        return np.nan
    return float(np.corrcoef(rank(m[col]), rank(m[f"ret_{h}s"]))[0, 1])


def block_bootstrap_ic_diff(sig, a, b, h, rng):
    """CI for IC(a) - IC(b) at horizon h, resampling 10-minute blocks (handles overlap/autocorrelation)."""
    m = sig[[a, b, f"ret_{h}s", "t", "day"]].dropna()
    ra, rb, rr = rank(m[a]), rank(m[b]), rank(m[f"ret_{h}s"])
    block = (m["day"].astype("category").cat.codes.to_numpy().astype(np.int64) * 1000 + m["t"].to_numpy() // BLOCK)
    ub, inv = np.unique(block, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(ub))]
    diffs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(np.corrcoef(ra[idx], rr[idx])[0, 1] - np.corrcoef(rb[idx], rr[idx])[0, 1])
    point = np.corrcoef(ra, rr)[0, 1] - np.corrcoef(rb, rr)[0, 1]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "n": int(len(m))}


def ols_r2(train, test, cols, h):
    """Fit OLS on val, report out-of-sample R^2 on test (relative to predicting zero)."""
    y = f"ret_{h}s"
    tr = train[cols + [y]].dropna()
    te = test[cols + [y]].dropna()
    mu, sd = tr[cols].mean(), tr[cols].std()
    Xtr = np.column_stack([np.ones(len(tr)), ((tr[cols] - mu) / sd).to_numpy()])
    beta, *_ = np.linalg.lstsq(Xtr, tr[y].to_numpy(), rcond=None)
    Xte = np.column_stack([np.ones(len(te)), ((te[cols] - mu) / sd).to_numpy()])
    pred = Xte @ beta
    r = te[y].to_numpy()
    return float(1 - np.sum((r - pred) ** 2) / np.sum(r ** 2)), pred, te.index


# ------------------------------------------------------------------------- main
def main():
    global TRAIN_DAYS, VAL_DAYS, TEST_DAYS, OUT
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    if "--dry-run" in sys.argv:
        # plumbing check on a single non-test day; numbers from this mode mean nothing
        TRAIN_DAYS = VAL_DAYS = TEST_DAYS = ["2026-09-01"]
        OUT = pathlib.Path("data/dryrun")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res = {"protocol": {"train": TRAIN_DAYS, "val": VAL_DAYS, "test": TEST_DAYS}}

    # 1. order models -------------------------------------------------------------------
    train = training_frame(rng)
    res["train_rows"] = int(len(train))
    res["train_base_rates"] = {y: float(train[y].mean()) for y in TARGETS}
    models = fit_models(train)

    # 2. score val + test days ------------------------------------------------------------
    sigs, subs = {}, {}
    for day in dict.fromkeys(VAL_DAYS + TEST_DAYS):
        sigs[day], subs[day] = score_day(day, models, rng)
    val = pd.concat([sigs[d] for d in VAL_DAYS], ignore_index=True)
    test = pd.concat([sigs[d] for d in TEST_DAYS], ignore_index=True)

    # 3. model quality (out of sample) ------------------------------------------------------
    mq = {}
    for split, days in (("val", VAL_DAYS), ("test", TEST_DAYS)):
        s = pd.concat([subs[d] for d in days], ignore_index=True)
        for y, p_full, p_d in (("y_stay", "p_stay", "p_stay_dist"), ("y_fill", "p_fill", "p_dist")):
            m = s[y].notna()
            yy = s.loc[m, y].astype(int)
            mq[f"{split}_{y}"] = {
                "rows": int(m.sum()), "base_rate": float(yy.mean()),
                "auc_full": float(roc_auc_score(yy, s.loc[m, p_full])),
                "auc_distance_only": float(roc_auc_score(yy, s.loc[m, p_d])),
                "logloss_full": float(log_loss(yy, s.loc[m, p_full])),
                "logloss_distance_only": float(log_loss(yy, s.loc[m, p_d])),
                "brier_full": float(brier_score_loss(yy, s.loc[m, p_full])),
            }
    res["model_quality"] = mq
    log.info("model quality: %s", json.dumps(mq, indent=1))

    # 4. choose distance decay on VAL only -----------------------------------------------------
    lam_ic = {lam: ic(val, f"obi_dist_{lam}", 5) for lam in LAMBDAS}
    best_lam = max(lam_ic, key=lambda k: abs(lam_ic[k]))
    res["val_distance_decay_ic_5s"] = {str(k): v for k, v in lam_ic.items()}
    res["chosen_lambda_bps"] = best_lam
    for df in (val, test):
        df["obi_dist"] = df[f"obi_dist_{best_lam}"]
        df["obi_dist_stay"] = df[f"obi_dist_stay_{best_lam}"]   # same decay: isolates the reliability term

    # 5. information coefficients -----------------------------------------------------------------
    signals = BASELINES + OURS
    ic_tab = {}
    for split, df in (("val", val), ("test", test)):
        for d in df["day"].unique():
            sub = df[df["day"] == d]
            ic_tab[d] = {s: {h: ic(sub, s, h) for h in HORIZONS} for s in signals}
        ic_tab[f"{split}_pooled"] = {s: {h: ic(df, s, h) for h in HORIZONS} for s in signals}
    res["ic"] = ic_tab

    # 6. does reliability weighting beat the best distance-based baseline? (test, bootstrap) ---------
    comp = {}
    for ours in OURS:
        for base in ["obi_dist", "obi_distprob", "obi_5bps", "obi_l1"]:
            for h in HORIZONS:
                comp[f"{ours}_vs_{base}_{h}s"] = block_bootstrap_ic_diff(test, ours, base, h, rng)
    res["ic_differences_test"] = comp
    a, b_, h = PRIMARY
    res["primary_test"] = {"comparison": f"{a} vs {b_} at {h}s", **comp[f"{a}_vs_{b_}_{h}s"]}

    # 7. incremental value in a combined linear model (fit on val, evaluate on test) -----------------
    base_cols = ["obi_l1", "obi_dist", "ofi_5s", "trade_imb_5s"]
    inc = {}
    for h in HORIZONS:
        r2_base, _, _ = ols_r2(val, test, base_cols, h)
        r2_full, pred, idx = ols_r2(val, test, base_cols + OURS, h)
        inc[f"{h}s"] = {"r2_baselines": r2_base, "r2_with_ours": r2_full, "delta": r2_full - r2_base}
        if h == 5:
            pred5, idx5 = pred, idx
    res["incremental_r2_test"] = inc

    # 7b. regime robustness: IC by volatility regime (tercile thresholds from VAL only) ----------------
    for df in (val, test):
        df["vol_10min"] = df.groupby("day")["vol_10s"].transform(lambda x: x.rolling(600, min_periods=300).mean())
    q1, q2 = np.nanquantile(val["vol_10min"], [1 / 3, 2 / 3])
    regime = np.select([test["vol_10min"] <= q1, test["vol_10min"] <= q2, test["vol_10min"] > q2],
                       ["low", "mid", "high"], default="unknown")
    res["ic_by_vol_regime_test"] = {
        g: {s_: {h: ic(test[regime == g], s_, h) for h in (1, 5, 30)} for s_ in ["obi_dist", "obi_dist_stay", "obi_l1"]}
        for g in ("low", "mid", "high")}
    res["vol_regime_thresholds_from_val_bps_per_10s"] = [float(q1), float(q2)]

    # 8. trading reality check (5 s horizon) -----------------------------------------------------------
    r5 = test.loc[idx5, "ret_5s"].to_numpy()
    q_hi, q_lo = np.quantile(pred5, [0.99, 0.01])
    top, bot = r5[pred5 >= q_hi], r5[pred5 <= q_lo]
    edge = float((top.mean() - bot.mean()) / 2)
    res["trading_check_5s"] = {
        "mean_ret_top1pct_bps": float(top.mean()), "mean_ret_bottom1pct_bps": float(bot.mean()),
        "avg_edge_per_trade_bps": edge,
        "median_spread_bps": float(np.nanmedian(test["spread_ticks"] / test["mid"] * 1e4)),  # both in cents
        "note": "edge must exceed half-spread x2 + 2 x taker fee (Coinbase top tier ~5 bps each side)",
    }

    # 9. what makes an order persist? permutation importance on val rows ------------------------------
    s = pd.concat([subs[d] for d in VAL_DAYS], ignore_index=True)
    imp = {}
    for y in TARGETS:
        m = s[y].notna()
        ss = s.loc[m].sample(min(100_000, int(m.sum())), random_state=SEED)
        pi = permutation_importance(models[(y, "full")], ss[ORDER_FEATURES], ss[y].astype(int),
                                    scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=1)
        imp[y] = dict(sorted(zip(ORDER_FEATURES, pi.importances_mean.astype(float)), key=lambda kv: -kv[1]))
    res["feature_importance_auc_drop"] = imp

    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    charts(res, subs, test)
    log.info("done -> %s", OUT)
    return res


def charts(res, subs, test):
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
    # IC by horizon (test pooled)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    pooled = res["ic"]["test_pooled"]
    style = {"obi_dist_stay": ("tab:red", "-", 2.4), "obi_stay": ("tab:pink", "-", 1.6),
             "obi_fill": ("tab:orange", "-", 1.6), "obi_dist": ("black", "-", 1.6)}
    for s, vals in pooled.items():
        c, ls, lw = style.get(s, (None, "--", 1.0))
        ax.plot(HORIZONS, [vals[h] for h in HORIZONS], marker="o", ls=ls, lw=lw, color=c, label=s)
    ax.set_xscale("log"); ax.set_xticks(HORIZONS); ax.set_xticklabels([f"{h}s" for h in HORIZONS])
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Spearman IC with forward mid return"); ax.set_title("Out-of-sample predictive power (Oct + Nov)")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(OUT / "ic_by_horizon.png"); plt.close(fig)

    # calibration (test)
    s = pd.concat([subs[d] for d in TEST_DAYS], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.3))
    for ax, (y, p, title) in zip(axes, (("y_stay", "p_stay", "P(not cancelled within 5 s)"),
                                        ("y_fill", "p_fill", "P(trades before cancel)"))):
        m = s[y].notna()
        bins = pd.qcut(s.loc[m, p], 20, duplicates="drop")
        g = s.loc[m].groupby(bins, observed=True).agg(pred=(p, "mean"), obs=(y, "mean"))
        ax.plot([0, 1], [0, 1], color="grey", lw=0.6)
        ax.plot(g["pred"], g["obs"], marker="o")
        ax.set_title(title, fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("observed")
    fig.suptitle("Calibration on unseen days (Oct + Nov)", fontsize=10); fig.tight_layout()
    fig.savefig(OUT / "calibration.png"); plt.close(fig)

    # feature importance
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, y in zip(axes, TARGETS):
        imp = res["feature_importance_auc_drop"][y]
        items = list(imp.items())[:10][::-1]
        ax.barh([k for k, _ in items], [v for _, v in items], color="tab:blue")
        ax.set_title({"y_stay": "Not cancelled within 5 s", "y_fill": "Trades before cancel"}[y], fontsize=9)
        ax.set_xlabel("AUC drop when shuffled")
    fig.tight_layout(); fig.savefig(OUT / "feature_importance.png"); plt.close(fig)


if __name__ == "__main__":
    main()
