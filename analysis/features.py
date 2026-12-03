"""Per-second market context, order-level features and labels.

Everything here is point-in-time: features at second t only use information available at t.
Labels use the future (that is their job) and are never fed back as features.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Original study (README sections 1-9). Do not change: its results are published.
TRAIN_DAYS = ["2026-06-01", "2026-07-01", "2026-08-01"]
VAL_DAYS = ["2026-09-01"]
TEST_DAYS = ["2026-10-01", "2026-11-01"]   # touched once, at the very end

# Extensions (PREREGISTRATION.md). Test days are locked: each phase uses them once, at its end.
EXT_TRAIN_DAYS = ["2026-01-01", "2026-02-01", "2026-03-01", "2026-06-01", "2026-07-01", "2026-08-01"]
EXT_VAL_DAYS = ["2026-09-01", "2026-10-01", "2026-11-01"]
EXT_TEST_DAYS = ["2026-04-01", "2026-05-01", "2026-12-01"]
HORIZONS = [1, 5, 30, 60]
N = 86400
STAY_H = 5.0                                 # "persistent" = not cancelled within this many seconds

ORDER_FEATURES = ["dist_bps", "level_rank", "log_queue_ahead", "log_level_size", "log_size",
                  "log_age", "age_known", "n_changes", "size_vs_open", "size_round", "side",
                  "spread_ticks", "vol_10s", "trades_10s", "own_depth_5bps", "cancels_1s"]


def path(root, day, name):
    return f"{root}/processed/BTC-USD/{day}/{name}.parquet"


def _rolling_sum(x, w):
    """Sum over the trailing window (t-w, t]; NaN propagates."""
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    out = c[w:] - c[:-w]
    bad = np.concatenate([[0], np.cumsum(np.isnan(x))])
    nan_in = (bad[w:] - bad[:-w]) > 0
    out = out.astype(float)
    out[nan_in] = np.nan
    return np.concatenate([np.full(w - 1, np.nan), out])


def market_context(samples):
    """One row per second t = 0..86399 with context features, baseline signals and targets."""
    s = samples.sort_values("t").reset_index(drop=True)
    assert len(s) == N and (s["t"].to_numpy() == np.arange(N)).all()
    v = s["valid"].to_numpy()
    bb = np.where(v, s["best_bid"], np.nan).astype(float)
    ba = np.where(v, s["best_ask"], np.nan).astype(float)
    bsz = np.where(v, s["bid_sz1"], np.nan).astype(float)
    asz = np.where(v, s["ask_sz1"], np.nan).astype(float)
    mid = (bb + ba) / 2
    c = pd.DataFrame({"t": np.arange(N), "valid": v, "mid": mid})
    c["spread_ticks"] = ba - bb
    dmid = np.concatenate([[np.nan], np.abs(np.diff(mid)) / mid[1:] * 1e4])
    c["vol_10s"] = _rolling_sum(dmid, 10)
    c["trades_10s"] = _rolling_sum(np.where(v, s["n_trades"], np.nan).astype(float), 10)
    c["cancels_1s"] = np.where(v, s["cancels"], np.nan)
    c["bid_depth_5bps"] = np.where(v, s["bid_depth_5bps"], np.nan)
    c["ask_depth_5bps"] = np.where(v, s["ask_depth_5bps"], np.nan)

    # --- baseline signals ---------------------------------------------------------------
    c["obi_l1"] = (bsz - asz) / (bsz + asz)
    bd, ad = s["bid_depth_5bps"].to_numpy(float), s["ask_depth_5bps"].to_numpy(float)
    c["obi_5bps"] = np.where(v, (bd - ad) / (bd + ad), np.nan)
    micro = (bb * asz + ba * bsz) / (bsz + asz)
    c["micro_dev"] = (micro - mid) / mid * 1e4
    # Order flow imbalance (Cont, Kukanov & Stoikov 2014), from consecutive 1 s book states
    pbb, pba, pbsz, pasz = (np.concatenate([[np.nan], x[:-1]]) for x in (bb, ba, bsz, asz))
    e = ((bb >= pbb) * bsz - (bb <= pbb) * pbsz) - ((ba <= pba) * asz - (ba >= pba) * pasz)
    e[np.isnan(bb) | np.isnan(pbb)] = np.nan
    depth_norm = pd.Series((bsz + asz) / 2).rolling(60, min_periods=10).mean().to_numpy()
    c["ofi_5s"] = _rolling_sum(e, 5) / depth_norm
    buy = np.where(v, s["buy_vol"], np.nan).astype(float)
    sell = np.where(v, s["sell_vol"], np.nan).astype(float)
    b5, s5 = _rolling_sum(buy, 5), _rolling_sum(sell, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        c["trade_imb_5s"] = np.where(b5 + s5 > 0, (b5 - s5) / (b5 + s5), 0.0)
    c.loc[np.isnan(b5), "trade_imb_5s"] = np.nan

    # --- targets: forward mid return in bps, only if every second in between is valid --------
    bad = np.concatenate([[0], np.cumsum(~v)])
    for h in HORIZONS:
        fwd = np.full(N, np.nan)
        fwd[:-h] = (mid[h:] - mid[:-h]) / mid[:-h] * 1e4
        clean = np.zeros(N, bool)
        clean[:-h] = (bad[h + 1:] - bad[:-h - 1]) == 0
        fwd[~clean] = np.nan
        c[f"ret_{h}s"] = fwd
    return c


def stay_label(t, reason, t_end, last_fill, last_valid):
    """1 = still there (or traded) STAY_H seconds after t; 0 = cancelled within STAY_H without trading
    after t; NaN = unknown. Shared by y_stay (single order) and y_stay_chain (replacement chain)."""
    y = np.full(len(t), np.nan)
    cancelled_soon = (reason == "canceled") & (t_end <= t + STAY_H) & ~(last_fill > t)
    survives = (t_end > t + STAY_H) | (reason == "filled") | (last_fill > t)
    survives |= (reason == "censored") & (t + STAY_H <= last_valid)
    y[survives] = 1.0
    y[cancelled_soon] = 0.0
    return y


def order_frame(rows, orders, fills, ctx, chain=None):
    """Order rows with features and two labels:
       y_fill: the order trades (any fill) after t before being cancelled
       y_stay: the order is NOT cancelled within STAY_H seconds after t (fills count as persistent)
    Unknown outcomes (end-of-day censoring, orders lost in a data gap) are NaN."""
    r = rows
    t = r["t"].to_numpy()
    ti = t.astype(np.int64)
    k = r["order"].to_numpy()
    reason = orders["reason"].to_numpy()[k]
    t_end = orders["t_end"].to_numpy()[k]
    last_fill = np.full(len(orders), -np.inf)
    if len(fills):
        lf = fills.groupby("order")["t"].max()
        last_fill[lf.index.to_numpy()] = lf.to_numpy()
    lf_k = last_fill[k]

    y_fill = np.full(len(r), np.nan)
    y_fill[reason == "canceled"] = 0.0
    y_fill[reason == "filled"] = 1.0
    y_fill[lf_k > t] = 1.0

    last_valid = ctx.loc[ctx["valid"], "t"].max()
    y_stay = stay_label(t, reason, t_end, lf_k, last_valid)

    side = r["side"].to_numpy()
    f = pd.DataFrame({
        "t": ti, "order": k, "side": side.astype(np.int8),
        "size_btc": r["size"].to_numpy() / 1e8,
        "dist_bps": r["dist_bps"].to_numpy(),
        "level_rank": r["level_rank"].to_numpy(),
        "log_queue_ahead": np.log10(r["queue_ahead"].to_numpy() / 1e8 + 1e-6),
        "log_level_size": np.log10(r["level_size"].to_numpy() / 1e8 + 1e-6),
        "log_size": np.log10(r["size"].to_numpy() / 1e8 + 1e-8),
        "log_age": np.log10(r["age"].to_numpy() + 1e-3),
        "age_known": r["age"].notna().to_numpy().astype(np.int8),
        "n_changes": r["n_changes"].to_numpy(),
        "size_vs_open": r["size_vs_open"].to_numpy(),
        "size_round": (r["size"].to_numpy() % 1_000_000 == 0).astype(np.int8),   # multiple of 0.01 BTC
        "spread_ticks": ctx["spread_ticks"].to_numpy()[ti],
        "vol_10s": ctx["vol_10s"].to_numpy()[ti],
        "trades_10s": ctx["trades_10s"].to_numpy()[ti],
        "own_depth_5bps": np.log10(np.where(side == 0, ctx["bid_depth_5bps"].to_numpy()[ti],
                                            ctx["ask_depth_5bps"].to_numpy()[ti]) / 1e8 + 1e-6),
        "cancels_1s": ctx["cancels_1s"].to_numpy()[ti],
        "y_fill": y_fill, "y_stay": y_stay,
    })
    if chain is not None:   # (end time, end reason, last fill in chain) per order, see analysis.replacements
        c_end, c_reason, c_fill = chain
        f["y_stay_chain"] = stay_label(t, c_reason[k], c_end[k], c_fill[k], last_valid)
    return f


class Day:
    """Lazily loads one processed day; order rows are read in time chunks to bound memory."""

    def __init__(self, root, day):
        self.root, self.day = root, day
        self.ctx = market_context(pq.read_table(path(root, day, "samples")).to_pandas())
        self.orders = pq.read_table(path(root, day, "orders"), columns=["reason", "t_end"]).to_pandas()
        self.fills = pq.read_table(path(root, day, "fills"), columns=["order", "t"]).to_pandas()

    def order_rows(self, seconds=None, t_range=None):
        if seconds is not None:
            filt = [("t", "in", [float(x) for x in seconds])]
        elif t_range is not None:
            filt = [("t", ">=", float(t_range[0])), ("t", "<", float(t_range[1]))]
        else:
            filt = None
        rows = pq.read_table(path(self.root, self.day, "rows"), filters=filt).to_pandas()
        f = order_frame(rows, self.orders, self.fills, self.ctx)
        for col in f.columns:
            if f[col].dtype == np.float64:
                f[col] = f[col].astype(np.float32)
        return f


def weighted_obi(of, weight, n=N):
    """(sum_bid w*q - sum_ask w*q) / (sum_bid w*q + sum_ask w*q) per second."""
    wq = weight * of["size_btc"].to_numpy()
    idx = of["t"].to_numpy() + of["side"].to_numpy().astype(np.int64) * n
    s = np.bincount(idx, weights=wq, minlength=2 * n)
    bid, ask = s[:n], s[n:]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (bid - ask) / (bid + ask)
    out[(bid + ask) == 0] = np.nan
    return out
