"""Extensions Phases 2 and 3 (PREREGISTRATION.md sections 5 and 6), plus exploratory Phase 4.

  python -m analysis.ext23 --split val    # dry run on validation days
  python -m analysis.ext23 --split test   # the single pre-registered test run (also runs Phase 4)

Definition fixed before any run (not spelled out in the pre-registration): in Phase 3 the
`obi_l1` feature is oriented to the virtual order's own side (multiplied by -1 for asks), so a
positive value always means more resting size on the virtual order's side than on the other.
"""
import argparse
import json
import logging
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ext import (CI_LEVELS, N_BOOT, ROOT, SEED, ExtDay, bootstrap_ic_diff, fit, training_frame,
                  verdict)
from .features import EXT_TEST_DAYS, EXT_TRAIN_DAYS, EXT_VAL_DAYS, N, ORDER_FEATURES, path
from .run import ic, make_model

log = logging.getLogger(__name__)
OUT = pathlib.Path("results/extensions")
VIRTUAL_EVERY = 5
HORIZONS_FILL = (1, 5, 30)
VIRTUAL_BASE = ["log_raw_queue", "log_opp_size", "spread_ticks", "vol_10s", "trades_10s", "obi_l1_own"]
VIRTUAL_REL = VIRTUAL_BASE + ["log_eff_queue", "mean_p_stay"]


# --------------------------------------------------------------------------- Phase 3 core
def virtual_fill_times(t, side, price, members, fills, horizon):
    """First fill time of a virtual order joining the back of the best queue at (t, side, price).

    members[i] = order keys resting at that price at t (the queue S ahead of the virtual order).
    Filled at the first later trade on the same side that either executes at `price` against a
    maker not in S, or executes at a worse price for the maker (lower for bids, higher for asks).
    Returns inf if no such trade within `horizon` seconds.
    """
    ft = fills["t"].to_numpy()
    order = np.argsort(ft, kind="stable")
    ft = ft[order]
    fside = fills["side"].to_numpy()[order]
    fprice = fills["price"].to_numpy()[order]
    fmaker = fills["order"].to_numpy()[order]
    out = np.full(len(t), np.inf)
    lo = np.searchsorted(ft, t, side="right")
    hi = np.searchsorted(ft, t + horizon, side="right")
    for i in range(len(t)):
        a, b = lo[i], hi[i]
        if a == b:
            continue
        s, p = side[i], price[i]
        sd, pr, mk = fside[a:b], fprice[a:b], fmaker[a:b]
        worse = pr < p if s == 0 else pr > p
        same = (pr == p) & ~np.isin(mk, members[i])
        hit = np.flatnonzero((sd == s) & (worse | same))
        if len(hit):
            out[i] = ft[a + hit[0]]
    return out


def fill_labels(t, fill_time, valid, horizons=HORIZONS_FILL):
    """1 if filled within T, 0 if the whole window [t, t+T] was valid and no fill, NaN otherwise."""
    bad = np.concatenate([[0], np.cumsum(~valid)])
    labels = {}
    for T in horizons:
        y = np.full(len(t), np.nan)
        end_s = np.minimum(np.ceil(np.minimum(fill_time, t + T)).astype(np.int64), N - 1)
        ti = t.astype(np.int64)
        window_ok = (bad[end_s + 1] - bad[ti]) == 0
        filled = fill_time <= t + T
        y[filled & window_ok] = 1.0
        y[~filled & window_ok & (t + T <= N - 1)] = 0.0
        labels[T] = y
    return labels


def virtual_orders(day, m_stay):
    d = ExtDay(ROOT, day)
    ctx = d.ctx
    secs = ctx.loc[ctx["valid"] & (ctx["t"] % VIRTUAL_EVERY == 0), "t"].to_numpy()
    f = d.order_rows(seconds=secs)
    f = f[f["level_rank"] == 0].copy()
    f["p"] = m_stay.predict_proba(f[ORDER_FEATURES])[:, 1]
    f["pq"] = f["p"] * f["size_btc"]
    g = f.groupby(["t", "side"])
    agg = g.agg(raw_q=("size_btc", "sum"), eff_q=("pq", "sum"), mean_p=("p", "mean")).reset_index()
    members = g["order"].apply(np.asarray)
    agg["members"] = [members[(r.t, r.side)] for r in agg.itertuples()]
    samples = pq.read_table(path(ROOT, day, "samples"),
                            columns=["best_bid", "best_ask", "bid_sz1", "ask_sz1"]).to_pandas()
    ti = agg["t"].to_numpy().astype(np.int64)
    sd = agg["side"].to_numpy()
    agg["price"] = np.where(sd == 0, samples["best_bid"].to_numpy()[ti], samples["best_ask"].to_numpy()[ti])
    opp = np.where(sd == 0, samples["ask_sz1"].to_numpy()[ti], samples["bid_sz1"].to_numpy()[ti]) / 1e8
    fills = pq.read_table(path(ROOT, day, "fills")).to_pandas()
    side_of = pq.read_table(path(ROOT, day, "orders"), columns=["side"]).to_pandas()["side"].to_numpy()
    fills["side"] = side_of[fills["order"].to_numpy()]
    ft = virtual_fill_times(agg["t"].to_numpy().astype(float), sd, agg["price"].to_numpy(),
                            agg["members"].tolist(), fills, max(HORIZONS_FILL))
    labels = fill_labels(agg["t"].to_numpy().astype(float), ft, ctx["valid"].to_numpy())
    v = pd.DataFrame({
        "day": day, "t": ti, "side": sd,
        "log_raw_queue": np.log10(agg["raw_q"].to_numpy() + 1e-6),
        "log_eff_queue": np.log10(agg["eff_q"].to_numpy() + 1e-6),
        "mean_p_stay": agg["mean_p"].to_numpy(),
        "log_opp_size": np.log10(opp + 1e-6),
        "spread_ticks": ctx["spread_ticks"].to_numpy()[ti],
        "vol_10s": ctx["vol_10s"].to_numpy()[ti],
        "trades_10s": ctx["trades_10s"].to_numpy()[ti],
        "obi_l1_own": np.where(sd == 0, 1.0, -1.0) * ctx["obi_l1"].to_numpy()[ti],
    })
    for T, y in labels.items():
        v[f"filled_{T}s"] = y
    log.info("%s: %d virtual orders, fill rate within 5 s %.3f", day, len(v), np.nanmean(v["filled_5s"]))
    return v


def bootstrap_auc_diff(df, y, p_a, p_b, rng, n_boot=N_BOOT, block=600):
    m = df[[y, p_a, p_b, "t", "day"]].dropna()
    yy, a, b = m[y].to_numpy().astype(int), m[p_a].to_numpy(), m[p_b].to_numpy()
    blk = m["day"].astype("category").cat.codes.to_numpy().astype(np.int64) * 1000 + m["t"].to_numpy() // block
    _, inv = np.unique(blk, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if yy[idx].min() == yy[idx].max():
            continue
        diffs.append(roc_auc_score(yy[idx], a[idx]) - roc_auc_score(yy[idx], b[idx]))
    out = {"auc_a": float(roc_auc_score(yy, a)), "auc_b": float(roc_auc_score(yy, b)),
           "diff": float(roc_auc_score(yy, a) - roc_auc_score(yy, b)), "n": int(len(m)),
           "logloss_a": float(log_loss(yy, np.clip(a, 1e-6, 1 - 1e-6))),
           "logloss_b": float(log_loss(yy, np.clip(b, 1e-6, 1 - 1e-6)))}
    for name, level in CI_LEVELS.items():
        lo, hi = np.percentile(diffs, [(100 - level) / 2, 100 - (100 - level) / 2])
        out[name] = [float(lo), float(hi)]
    return out


# --------------------------------------------------------------------------- Phase 2
def phase2_signals(day, m_stay, m_chain, rng):
    d = ExtDay(ROOT, day)
    acc, scored = {}, []
    for a in range(0, N, 6 * 3600):
        f = d.order_rows(t_range=(a, a + 6 * 3600))
        if not len(f):
            continue
        p_stay = m_stay.predict_proba(f[ORDER_FEATURES])[:, 1]
        keep = rng.random(len(f)) < 0.02
        scored.append(pd.DataFrame({"y": f.loc[keep, "y_stay"].to_numpy(), "p": p_stay[keep],
                                    **{c: f.loc[keep, c].to_numpy() for c in ORDER_FEATURES}}))
        top = (f["level_rank"] == 0).to_numpy()
        f, p_stay = f[top], p_stay[top]
        p_chain = m_chain.predict_proba(f[ORDER_FEATURES])[:, 1]
        idx = f["t"].to_numpy() + f["side"].to_numpy().astype(np.int64) * N
        q = f["size_btc"].to_numpy()
        for name, w in (("obi_l1_recomputed", np.ones(len(f))), ("obi_l1_rel", p_stay),
                        ("obi_l1_relchain", p_chain)):
            acc[name] = acc.get(name, 0) + np.bincount(idx, weights=w * q, minlength=2 * N)
    sig = d.ctx.copy()
    for name, s in acc.items():
        bid, ask = s[:N], s[N:]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (bid - ask) / (bid + ask)
        v[(bid + ask) == 0] = np.nan
        sig[name] = v
    sig["day"] = day
    return sig, pd.concat(scored, ignore_index=True)


# --------------------------------------------------------------------------- runner
def run(split):
    eval_days = {"val": EXT_VAL_DAYS, "test": EXT_TEST_DAYS}[split]
    rng = np.random.default_rng(SEED + 1)
    out = {"split": split, "eval_days": eval_days, "train_days": EXT_TRAIN_DAYS}

    train = training_frame(EXT_TRAIN_DAYS, rng)
    m_stay, m_chain = fit(train, "y_stay"), fit(train, "y_stay_chain")

    # ---- Phase 2
    parts = [phase2_signals(d, m_stay, m_chain, rng) for d in eval_days]
    sig = pd.concat([p[0] for p in parts], ignore_index=True)
    scored = pd.concat([p[1] for p in parts], ignore_index=True)
    check = sig[["obi_l1", "obi_l1_recomputed"]].dropna()
    out["phase2_sanity_l1_recomputed_max_abs_diff"] = float((check["obi_l1"] - check["obi_l1_recomputed"]).abs().max())
    sigs = ("obi_l1", "obi_l1_rel", "obi_l1_relchain")
    out["phase2_ic"] = {s: {h: ic(sig, s, h) for h in (1, 5, 30, 60)} for s in sigs}
    out["phase2_ic_by_day_5s"] = {d: {s: ic(sig[sig["day"] == d], s, 5) for s in sigs} for d in eval_days}
    h2 = bootstrap_ic_diff(sig, "obi_l1_rel", "obi_l1", 5, rng)
    h2["verdict"] = verdict(h2["ci98_33"])
    out["H2"] = h2
    out["H2_secondary_1s"] = bootstrap_ic_diff(sig, "obi_l1_rel", "obi_l1", 1, rng)
    out["H2_secondary_chain_5s"] = bootstrap_ic_diff(sig, "obi_l1_relchain", "obi_l1", 5, rng)
    if "2026-12-01" in eval_days:
        out["H2_forward_only_2026-12-01"] = bootstrap_ic_diff(sig[sig["day"] == "2026-12-01"], "obi_l1_rel", "obi_l1", 5, rng)
    del sig

    # ---- Phase 3
    vtrain = pd.concat([virtual_orders(d, m_stay) for d in EXT_TRAIN_DAYS], ignore_index=True)
    veval = pd.concat([virtual_orders(d, m_stay) for d in eval_days], ignore_index=True)
    out["phase3_counts"] = {"train": int(len(vtrain)), "eval": int(len(veval)),
                            "eval_fill_rate": {T: float(np.nanmean(veval[f"filled_{T}s"])) for T in HORIZONS_FILL}}
    res3 = {}
    for T in HORIZONS_FILL:
        y = f"filled_{T}s"
        tr = vtrain[vtrain[y].notna()]
        mb = make_model().fit(tr[VIRTUAL_BASE], tr[y].astype(int))
        mr = make_model().fit(tr[VIRTUAL_REL], tr[y].astype(int))
        veval[f"p_base_{T}"] = mb.predict_proba(veval[VIRTUAL_BASE])[:, 1]
        veval[f"p_rel_{T}"] = mr.predict_proba(veval[VIRTUAL_REL])[:, 1]
        r = bootstrap_auc_diff(veval, y, f"p_rel_{T}", f"p_base_{T}", rng)
        r["verdict"] = verdict(r["ci98_33"])
        res3[f"{T}s"] = r
    out["H3"] = res3["5s"]
    out["H3_secondary"] = {k: v for k, v in res3.items() if k != "5s"}
    if "2026-12-01" in eval_days:
        out["H3_forward_only_2026-12-01"] = bootstrap_auc_diff(veval[veval["day"] == "2026-12-01"],
                                                               "filled_5s", "p_rel_5", "p_base_5", rng)

    # ---- Phase 4 (exploratory, test run only): logistic baseline and recalibration
    if split == "test":
        val_scored = pd.concat([phase2_signals(d, m_stay, m_chain, rng)[1] for d in EXT_VAL_DAYS[:1]], ignore_index=True)
        m = train["y_stay"].notna()
        logit = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                              LogisticRegression(max_iter=500))
        sub = train.loc[m].sample(min(2_000_000, int(m.sum())), random_state=SEED)
        logit.fit(sub[ORDER_FEATURES], sub["y_stay"].astype(int))
        s = scored.dropna(subset=["y"])
        ys = s["y"].astype(int)
        iso = IsotonicRegression(out_of_bounds="clip").fit(val_scored.dropna(subset=["y"])["p"],
                                                           val_scored.dropna(subset=["y"])["y"])
        p_iso = iso.predict(s["p"])
        out["phase4"] = {
            "y_stay_auc_gbm": float(roc_auc_score(ys, s["p"])),
            "y_stay_auc_logistic": float(roc_auc_score(ys, logit.predict_proba(s[ORDER_FEATURES])[:, 1])),
            "brier_before_recalibration": float(brier_score_loss(ys, s["p"])),
            "brier_after_isotonic_on_val": float(brier_score_loss(ys, p_iso)),
            "mean_pred_vs_observed_before": [float(s["p"].mean()), float(ys.mean())],
            "mean_pred_vs_observed_after": [float(p_iso.mean()), float(ys.mean())],
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    dest = OUT if args.split == "test" else pathlib.Path("data/ext_dryrun")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"phase23_{args.split}.json"
    if args.split == "test" and target.exists():
        raise SystemExit("The Phase 2-3 test run already exists (PREREGISTRATION.md rule 2).")
    res = run(args.split)
    target.write_text(json.dumps(res, indent=1, default=float))
    log.info("H2: %s", res["H2"])
    log.info("H3: %s", res["H3"])


if __name__ == "__main__":
    main()
