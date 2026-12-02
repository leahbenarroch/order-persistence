"""Extensions (PREREGISTRATION.md): shared data loading, models and statistics, plus Phase 1.

Phase 1 run:
  python -m analysis.ext phase1 --split val    # dry run on validation days (allowed any time)
  python -m analysis.ext phase1 --split test   # the single pre-registered test run
"""
import argparse
import json
import logging
import pathlib
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from . import replacements as rp
from .features import (EXT_TEST_DAYS, EXT_TRAIN_DAYS, EXT_VAL_DAYS, N, ORDER_FEATURES,
                       market_context, order_frame, path)
from .run import ic, make_model, rank

log = logging.getLogger(__name__)
ROOT = "data"
OUT = pathlib.Path("results/extensions")
SEED = 11
LAMBDAS = [0.25, 0.5, 1.0, 2.0, 5.0]
CHUNK = 6 * 3600
N_BOOT = 1000
CI_LEVELS = {"ci95": 95.0, "ci98_33": 100 - 5 / 3}       # Bonferroni over three hypotheses


# --------------------------------------------------------------------------- data
def chains_for_day(root, day, refresh=False):
    """Replacement links and chain outcomes for one day, cached next to the processed tables."""
    p = pathlib.Path(root) / "processed" / "BTC-USD" / day / "chains.parquet"
    if p.exists() and not refresh:
        return pq.read_table(p).to_pandas()
    orders = pq.read_table(path(root, day, "orders")).to_pandas()
    fills = pq.read_table(path(root, day, "fills"), columns=["order", "t"]).to_pandas()
    t0 = time.monotonic()
    nxt = rp.link_replacements(orders, **rp.PRIMARY)
    placebo = rp.link_replacements(orders, offset=rp.PLACEBO_OFFSET, **rp.PRIMARY)
    end_t, end_reason, last_fill, last = rp.chain_outcomes(orders, fills, nxt)
    df = pd.DataFrame({"next": nxt, "placebo_next": placebo, "chain_end_t": end_t,
                       "chain_end_reason": end_reason, "chain_last_fill": last_fill, "chain_last": last})
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p, compression="zstd")
    log.info("%s: linked %d cancels in %.0fs", day, int((nxt >= 0).sum()), time.monotonic() - t0)
    return df


class ExtDay:
    """A processed day with order rows that carry both y_stay and y_stay_chain."""

    def __init__(self, root, day):
        self.root, self.day = root, day
        self.ctx = market_context(pq.read_table(path(root, day, "samples")).to_pandas())
        self.orders = pq.read_table(path(root, day, "orders"), columns=["reason", "t_end"]).to_pandas()
        self.fills = pq.read_table(path(root, day, "fills"), columns=["order", "t"]).to_pandas()
        c = chains_for_day(root, day)
        self.chain = (c["chain_end_t"].to_numpy(), c["chain_end_reason"].to_numpy(),
                      c["chain_last_fill"].to_numpy())

    def order_rows(self, seconds=None, t_range=None):
        if seconds is not None:
            filt = [("t", "in", [float(x) for x in seconds])]
        elif t_range is not None:
            filt = [("t", ">=", float(t_range[0])), ("t", "<", float(t_range[1]))]
        else:
            filt = None
        rows = pq.read_table(path(self.root, self.day, "rows"), filters=filt).to_pandas()
        f = order_frame(rows, self.orders, self.fills, self.ctx, chain=self.chain)
        for col in f.columns:
            if f[col].dtype == np.float64:
                f[col] = f[col].astype(np.float32)
        return f


def training_frame(days, rng, frac=0.10):
    parts = []
    for day in days:
        d = ExtDay(ROOT, day)
        valid_s = d.ctx.loc[d.ctx["valid"], "t"].to_numpy()
        secs = np.sort(rng.choice(valid_s, int(len(valid_s) * frac), replace=False))
        f = d.order_rows(seconds=secs)
        f["day"] = day
        parts.append(f)
        log.info("train %s: %d rows", day, len(f))
    return pd.concat(parts, ignore_index=True)


def fit(train, label):
    m = train[label].notna()
    model = make_model().fit(train.loc[m, ORDER_FEATURES], train.loc[m, label].astype(int))
    log.info("%s: trained on %d rows, base rate %.3f", label, m.sum(), train.loc[m, label].mean())
    return model


# --------------------------------------------------------------------------- statistics
def bootstrap_ic_diff(sig, a, b, h, rng, n_boot=N_BOOT, block=600):
    """IC(a) - IC(b) with a block bootstrap over 10-minute blocks; returns point and CIs."""
    m = sig[[a, b, f"ret_{h}s", "t", "day"]].dropna()
    ra, rb, rr = rank(m[a]), rank(m[b]), rank(m[f"ret_{h}s"])
    blk = m["day"].astype("category").cat.codes.to_numpy().astype(np.int64) * 1000 + m["t"].to_numpy() // block
    _, inv = np.unique(blk, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    diffs = np.empty(n_boot)
    for j in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs[j] = np.corrcoef(ra[idx], rr[idx])[0, 1] - np.corrcoef(rb[idx], rr[idx])[0, 1]
    out = {"diff": float(np.corrcoef(ra, rr)[0, 1] - np.corrcoef(rb, rr)[0, 1]), "n_seconds": int(len(m))}
    for name, level in CI_LEVELS.items():
        lo, hi = np.percentile(diffs, [(100 - level) / 2, 100 - (100 - level) / 2])
        out[name] = [float(lo), float(hi)]
    return out


def verdict(ci):
    lo, hi = ci
    return "supported" if lo > 0 else "contradicted" if hi < 0 else "inconclusive"


# --------------------------------------------------------------------------- Phase 1
def signals_phase1(day, m_chain, rng):
    d = ExtDay(ROOT, day)
    acc, scored = {}, []
    for a in range(0, N, CHUNK):
        f = d.order_rows(t_range=(a, a + CHUNK))
        if not len(f):
            continue
        p = m_chain.predict_proba(f[ORDER_FEATURES])[:, 1]
        idx = f["t"].to_numpy() + f["side"].to_numpy().astype(np.int64) * N
        q = f["size_btc"].to_numpy()
        for lam in LAMBDAS:
            decay = np.exp(-f["dist_bps"].to_numpy() / lam)
            for name, w in ((f"obi_dist_{lam}", decay), (f"obi_dist_staychain_{lam}", decay * p)):
                acc[name] = acc.get(name, 0) + np.bincount(idx, weights=w * q, minlength=2 * N)
        keep = rng.random(len(f)) < 0.02
        scored.append(pd.DataFrame({"y": f.loc[keep, "y_stay_chain"].to_numpy(), "p": p[keep]}))
    sig = d.ctx.copy()
    for name, s in acc.items():
        bid, ask = s[:N], s[N:]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (bid - ask) / (bid + ask)
        v[(bid + ask) == 0] = np.nan
        sig[name] = v
    sig["day"] = day
    return sig, pd.concat(scored, ignore_index=True)


def describe_day(day):
    orders = pq.read_table(path(ROOT, day, "orders")).to_pandas()
    c = chains_for_day(ROOT, day)
    return rp.describe_links(orders, c["next"].to_numpy(), c["placebo_next"].to_numpy())


def sensitivity_day(day):
    """Link share over the pre-registered grid (descriptive only)."""
    orders = pq.read_table(path(ROOT, day, "orders")).to_pandas()
    elig = rp.eligible_cancels(orders)
    out = {}
    for w in (0.001, 0.010, 0.100):
        for pb in (0.0, 2.0, 5.0):
            for st in (0.0, 0.10):
                nxt = rp.link_replacements(orders, window=w, price_bps=pb, size_tol=st)
                out[f"window={int(w * 1000)}ms price={pb}bps size={'exact' if st == 0 else '10%'}"] = \
                    float((nxt >= 0)[elig].mean())
    return out


def phase1(split):
    eval_days = {"val": EXT_VAL_DAYS, "test": EXT_TEST_DAYS}[split]
    rng = np.random.default_rng(SEED)
    out = {"split": split, "eval_days": eval_days, "train_days": EXT_TRAIN_DAYS}

    out["links"] = {d: describe_day(d) for d in eval_days}
    if split == "val":
        out["sensitivity"] = {d: sensitivity_day(d) for d in eval_days[:1]}

    train = training_frame(EXT_TRAIN_DAYS, rng)
    m_chain = fit(train, "y_stay_chain")
    out["train_base_rate"] = {"y_stay": float(train["y_stay"].mean()), "y_stay_chain": float(train["y_stay_chain"].mean())}
    del train

    # lambda: always chosen on validation days (pre-registration), even in the test run
    val_sigs = [signals_phase1(d, m_chain, rng)[0] for d in EXT_VAL_DAYS]
    val = pd.concat(val_sigs, ignore_index=True)
    lam_ic = {lam: ic(val, f"obi_dist_{lam}", 5) for lam in LAMBDAS}
    lam = max(lam_ic, key=lambda k: lam_ic[k])
    out["lambda_ic_val"] = {str(k): v for k, v in lam_ic.items()}
    out["lambda"] = lam

    if split == "val":
        sig, scored = val, None
        scored = pd.concat([signals_phase1(d, m_chain, rng)[1] for d in EXT_VAL_DAYS[:1]], ignore_index=True)
    else:
        parts = [signals_phase1(d, m_chain, rng) for d in eval_days]
        sig = pd.concat([p[0] for p in parts], ignore_index=True)
        scored = pd.concat([p[1] for p in parts], ignore_index=True)
    sig["obi_dist"] = sig[f"obi_dist_{lam}"]
    sig["obi_dist_staychain"] = sig[f"obi_dist_staychain_{lam}"]

    s = scored.dropna()
    out["chain_model_auc"] = float(roc_auc_score(s["y"].astype(int), s["p"]))
    out["ic"] = {name: {h: ic(sig, name, h) for h in (1, 5, 30, 60)} for name in ("obi_dist", "obi_dist_staychain")}
    out["ic_by_day_5s"] = {d: {name: ic(sig[sig["day"] == d], name, 5) for name in ("obi_dist", "obi_dist_staychain")}
                           for d in eval_days}
    h1 = bootstrap_ic_diff(sig, "obi_dist_staychain", "obi_dist", 5, rng)
    h1["verdict"] = verdict(h1["ci98_33"])
    out["H1"] = h1
    if "2026-12-01" in eval_days:
        out["H1_forward_only_2026-12-01"] = bootstrap_ic_diff(sig[sig["day"] == "2026-12-01"],
                                                              "obi_dist_staychain", "obi_dist", 5, rng)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["phase1"])
    p.add_argument("--split", choices=["val", "test"], required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    dest = OUT if args.split == "test" else pathlib.Path("data/ext_dryrun")
    dest.mkdir(parents=True, exist_ok=True)
    if args.split == "test" and (dest / f"{args.phase}_test.json").exists():
        raise SystemExit("The test run for this phase already exists. Per PREREGISTRATION.md rule 2, "
                         "re-running requires a documented bug fix; delete the file deliberately if so.")
    res = phase1(args.split)
    (dest / f"{args.phase}_{args.split}.json").write_text(json.dumps(res, indent=1, default=float))
    log.info("H1: %s", res["H1"])


if __name__ == "__main__":
    main()
