"""Consistency checks on the processed tables of a day (run after book.replay).

Each check is a count of violations; all should be 0 except where noted.
Run:  python -m book.invariants --days 2026-11-01 ...
"""
import argparse
import json
import pathlib

import numpy as np
import pyarrow.parquet as pq


def check_day(day, root="data", symbol="BTC-USD"):
    d = pathlib.Path(root) / "processed" / symbol / day
    s = pq.read_table(d / "samples.parquet").to_pandas()
    o = pq.read_table(d / "orders.parquet").to_pandas()
    f = pq.read_table(d / "fills.parquet").to_pandas()
    stats = json.loads((d / "stats.json").read_text())
    q = json.loads((pathlib.Path(root) / "tardis/coinbase" / symbol / day / "quality.json").read_text())
    v = s[s["valid"]]
    out = {
        "samples_rows_is_86400": int(len(s) != 86400),
        "samples_t_not_0_to_86399": int(not (s["t"].to_numpy() == np.arange(86400)).all()),
        "valid_share": round(float(s["valid"].mean()), 5),                     # informational
        "spread_below_1_tick": int((v["best_ask"] - v["best_bid"] < 1).sum()),
        "depth_not_monotone": int(((v["bid_depth_1bps"] > v["bid_depth_2bps"]) | (v["bid_depth_2bps"] > v["bid_depth_5bps"])
                                   | (v["ask_depth_1bps"] > v["ask_depth_2bps"]) | (v["ask_depth_2bps"] > v["ask_depth_5bps"])).sum()),
        "l1_size_above_depth_5bps": int(((v["bid_sz1"] > v["bid_depth_5bps"]) | (v["ask_sz1"] > v["ask_depth_5bps"])).sum()),
        "orders_t_end_before_open": int((o["t_end"] < o["t_open"] - 1e-6).sum()),
        "orders_filled_more_than_size": int((o["filled"] > o["size_open"]).sum()),   # can be legit after size increase
        "fills_unknown_order": int((~f["order"].isin(o["order"])).sum()),
        "fill_volume_vs_trade_volume_diff_btc": round(float((f["size"].sum() - (s["buy_vol"].sum() + s["sell_vol"].sum())) / 1e8), 8),
        "orders_labelled_filled": int((o["reason"] == "filled").sum()),
        "tardis_done_filled_incl_takers": int(q["done_reasons"].get("filled", 0)),
        "filled_orders_exceed_tardis_count": int((o["reason"] == "filled").sum() > q["done_reasons"].get("filled", 0)),
        "orders_cancelled": int((o["reason"] == "canceled").sum()),
        "tardis_done_canceled": int(q["done_reasons"].get("canceled", 0)),
        "reason_counts": o["reason"].value_counts().to_dict(),
        "replay_stats": stats,
    }
    rows = pq.ParquetFile(d / "rows.parquet")
    bad = dict(dist_out_of_window=0, queue_ahead_inconsistent=0, negative_age=0, rank_negative=0,
               rows_in_invalid_seconds=0, rows=0)
    valid_t = set(v["t"].astype(int))
    for i in range(rows.num_row_groups):
        r = rows.read_row_group(i).to_pandas()
        bad["rows"] += len(r)
        bad["dist_out_of_window"] += int(((r["dist_bps"] < -1e-6) | (r["dist_bps"] > 5.0 + 1e-4)).sum())
        bad["queue_ahead_inconsistent"] += int((r["queue_ahead"] + r["size"] > r["level_size"]).sum())
        bad["negative_age"] += int((r["age"] < -1e-6).sum())
        bad["rank_negative"] += int((r["level_rank"] < 0).sum())
        bad["rows_in_invalid_seconds"] += int((~r["t"].astype(int).isin(valid_t)).sum())
    out.update(bad)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", nargs="+", required=True)
    args = p.parse_args()
    res = {d: check_day(d) for d in args.days}
    for d, r in res.items():
        print(d, json.dumps({k: v for k, v in r.items() if k not in ("replay_stats",)}))
    path = pathlib.Path("results/table_invariants.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=int))


if __name__ == "__main__":
    main()
