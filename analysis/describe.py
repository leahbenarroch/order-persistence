"""Descriptive facts about order lifetimes and cancellations, per day.

Run:  python -m analysis.describe
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from .features import TEST_DAYS, TRAIN_DAYS, VAL_DAYS, path

ROOT = "data"
OUT = pathlib.Path("results")


def describe(day):
    o = pq.read_table(path(ROOT, day, "orders")).to_pandas()
    known = o[o["t_open"].notna() & o["reason"].isin(["filled", "canceled"])]
    life = (known["t_end"] - known["t_open"]).to_numpy()
    canc = known["reason"].to_numpy() == "canceled"
    traded = known["filled"].to_numpy() > 0
    stats = json.loads(pathlib.Path(f"{ROOT}/processed/BTC-USD/{day}/stats.json").read_text())
    s = pq.read_table(path(ROOT, day, "samples"), columns=["valid", "n_trades"]).to_pandas()
    return {
        "orders_rested": int(len(o)),
        "share_cancelled_without_any_trade": float(np.mean(canc & ~traded)),
        "share_with_any_fill": float(np.mean(traded)),
        "median_life_cancelled_ms": float(np.median(life[canc]) * 1e3),
        "share_cancelled_within_100ms": float(np.mean(life[canc] < 0.1)),
        "share_cancelled_within_1s": float(np.mean(life[canc] < 1.0)),
        "valid_seconds_share": float(s["valid"].mean()),
        "trades": int(s["n_trades"].sum()),
        "messages": stats.get("messages"),
        "disconnects": stats.get("disconnects", 0),
        "seq_gaps": stats.get("seq_gaps", 0),
        "match_unknown_maker": stats.get("match_unknown_maker", 0),
        "crossed_samples": stats.get("crossed_samples", 0),
    }, life[canc]


def main():
    OUT.mkdir(exist_ok=True)
    res, lives = {}, {}
    for day in TRAIN_DAYS + VAL_DAYS + TEST_DAYS:
        res[day], lives[day] = describe(day)
        print(day, json.dumps(res[day]))
    (OUT / "describe.json").write_text(json.dumps(res, indent=1))
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=130)
    for day, life in lives.items():
        x = np.sort(np.clip(life, 1e-4, None))
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=day, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("time from order placement to cancellation (s)")
    ax.set_ylabel("share of cancelled orders")
    ax.set_title("How long do cancelled orders live? (Coinbase BTC-USD)", fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "cancel_lifetimes.png")


if __name__ == "__main__":
    main()
