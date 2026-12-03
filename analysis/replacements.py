"""Phase 1: link cancellations to their replacements (repriced vs withdrawn liquidity).

Definitions follow PREREGISTRATION.md section 4 exactly:

  A cancelled order A (reason 'canceled', never filled) is linked to a new resting order B if
    - B is on the same side as A,
    - B opens within `window` seconds after A's cancellation (after an optional `offset`),
    - |price(B) - price(A)| <= `price_bps` of the mid price at A's cancellation,
    - size(B) is within `size_tol` of A's remaining size (exact match if size_tol == 0).
  Each cancellation links to at most one new order and each new order to at most one cancellation.
  Cancellations are processed in time order; each takes the earliest eligible B, ties broken by the
  smallest price difference.

The placebo uses the same rule with offset = 1 s, so its link rate estimates chance matches.
"""
import numpy as np
import pandas as pd

PRIMARY = dict(window=0.010, price_bps=2.0, size_tol=0.10)
PLACEBO_OFFSET = 1.0
CHUNK = 1_000_000


def eligible_cancels(orders):
    o = orders
    return ((o["reason"] == "canceled") & (o["filled"] == 0) & o["t_end"].notna()
            & o["mid_end"].notna() & (o["size_end"] > 0)).to_numpy()


def link_replacements(orders, window=0.010, price_bps=2.0, size_tol=0.10, offset=0.0):
    """Return next_of: array over orders, next_of[a] = index of the replacement of a, or -1."""
    o = orders
    n = len(o)
    next_of = np.full(n, -1, dtype=np.int64)
    side = o["side"].to_numpy()
    price = o["price"].to_numpy().astype(np.float64)
    t_open = o["t_open"].to_numpy()
    t_end = o["t_end"].to_numpy()
    size_open = o["size_open"].to_numpy().astype(np.float64)
    size_end = o["size_end"].to_numpy().astype(np.float64)
    mid_end = o["mid_end"].to_numpy()
    is_a = eligible_cancels(o)
    is_b = ~np.isnan(t_open)

    for s in (0, 1):
        a_idx = np.flatnonzero(is_a & (side == s))
        a_idx = a_idx[np.argsort(t_end[a_idx], kind="stable")]
        b_idx = np.flatnonzero(is_b & (side == s))
        b_idx = b_idx[np.argsort(t_open[b_idx], kind="stable")]
        b_t = t_open[b_idx]
        pair_a, pair_b, pair_dp = [], [], []
        for c in range(0, len(a_idx), CHUNK):
            a = a_idx[c:c + CHUNK]
            lo = np.searchsorted(b_t, t_end[a] + offset, side="left")
            hi = np.searchsorted(b_t, t_end[a] + offset + window, side="right")
            cnt = hi - lo
            if cnt.sum() == 0:
                continue
            rep_a = np.repeat(a, cnt)
            pos = np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            cand = b_idx[pos]
            dp = np.abs(price[cand] - price[rep_a])
            ok = (cand != rep_a) & (dp <= price_bps * 1e-4 * mid_end[rep_a])
            if size_tol > 0:
                ok &= np.abs(size_open[cand] - size_end[rep_a]) <= size_tol * size_end[rep_a]
            else:
                ok &= size_open[cand] == size_end[rep_a]
            pair_a.append(rep_a[ok]); pair_b.append(cand[ok]); pair_dp.append(dp[ok])
        if not pair_a:
            continue
        pa, pb, pdp = np.concatenate(pair_a), np.concatenate(pair_b), np.concatenate(pair_dp)
        # greedy one-to-one: cancels in time order, then earliest B, then smallest price difference
        order = np.lexsort((pdp, t_open[pb], t_end[pa]))
        used_b = np.zeros(n, dtype=bool)
        for i in order:
            a_, b_ = pa[i], pb[i]
            if next_of[a_] == -1 and not used_b[b_]:
                next_of[a_] = b_
                used_b[b_] = True
    return next_of


def chain_outcomes(orders, fills, next_of):
    """For every order, follow its replacement chain to the last order and return
    (end time, end reason, last fill time anywhere in the chain from this order on)."""
    n = len(orders)
    last_fill = np.full(n, -np.inf)
    if len(fills):
        lf = fills.groupby("order")["t"].max()
        last_fill[lf.index.to_numpy()] = lf.to_numpy()
    jump = np.where(next_of >= 0, next_of, np.arange(n))
    best = last_fill.copy()
    for _ in range(64):                        # pointer doubling: 2^64 covers any chain
        best = np.maximum(best, best[jump])
        new = jump[jump]
        if np.array_equal(new, jump):
            break
        jump = new
    last = jump
    return (orders["t_end"].to_numpy()[last], orders["reason"].to_numpy()[last], best, last)


def chain_lengths(next_of):
    """Length of each chain, counted once from its first order."""
    n = len(next_of)
    has_prev = np.zeros(n, dtype=bool)
    has_prev[next_of[next_of >= 0]] = True
    starts = np.flatnonzero((next_of >= 0) & ~has_prev)
    lengths = np.ones(len(starts), dtype=np.int64)
    cur = next_of[starts]
    while len(cur):
        alive = cur >= 0
        lengths[alive] += 1
        cur = np.where(alive, next_of[np.maximum(cur, 0)], -1)
        if not (cur >= 0).any():
            break
    return lengths


def describe_links(orders, next_of, placebo_next=None):
    elig = eligible_cancels(orders)
    life = (orders["t_end"] - orders["t_open"]).to_numpy()
    spike = elig & (np.abs(life - 0.100) <= 0.001)
    linked = next_of >= 0
    out = {
        "eligible_cancels": int(elig.sum()),
        "linked_share": float(linked[elig].mean()),
        "spike_cancels": int(spike.sum()),
        "spike_linked_share": float(linked[spike].mean()) if spike.any() else None,
    }
    if placebo_next is not None:
        out["placebo_linked_share"] = float((placebo_next >= 0)[elig].mean())
    lengths = chain_lengths(next_of)
    out["chains"] = int(len(lengths))
    out["chain_length_quantiles"] = {q: float(np.quantile(lengths, q)) for q in (0.5, 0.9, 0.99)} if len(lengths) else {}
    return out
