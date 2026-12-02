"""Download historical Coinbase L3 (order-by-order) data from Tardis.dev.

Tardis serves the first day of every month for free. Its HTTP API returns ONE minute per
request, so a day is 1,440 requests. Each minute is cached as the gzip bytes Tardis sent:

    data/tardis/coinbase/<SYMBOL>/<YYYY-MM-DD>/<HHMM>.ndjson.gz

Each line is "<tardis local receive ISO time> <exchange JSON message>".
Downloads are resumable (finished minutes are skipped) and atomic (tmp file + rename).

Run:  python -m history.tardis --days 2026-11-01 2026-10-01 --symbol BTC-USD
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import http.client
import json
import logging
import os
import pathlib
import random
import time
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)

API = "https://api.tardis.dev/v1/data-feeds/coinbase"
# Coinbase 'full' feed message types, plus the order-by-order book snapshot Tardis records
CHANNELS = ["received", "open", "done", "match", "change", "full_snapshot"]
USER_AGENT = "order-reliability/0.1"


def minute_url(symbol, start):
    filters = json.dumps([{"channel": ch, "symbols": [symbol]} for ch in CHANNELS], separators=(",", ":"))
    q = urllib.parse.urlencode({"from": start.strftime("%Y-%m-%dT%H:%M"),
                                "to": (start + dt.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M"),
                                "filters": filters})
    return f"{API}?{q}"


def http_get(url, timeout=60):
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class NotFree(Exception):
    """Tardis returned 401: this day requires a paid API key."""


def fetch_with_retry(fetch, url, attempts=6):
    for i in range(attempts):
        try:
            return fetch(url)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise NotFree(url) from e
            if e.code not in (429, 500, 502, 503, 504) or i == attempts - 1:
                raise
        # URLError, connection resets, socket.timeout (not TimeoutError on 3.9), truncated bodies
        except (OSError, http.client.HTTPException):
            if i == attempts - 1:
                raise
        time.sleep(min(30, 2 ** i) * random.uniform(0.5, 1.0))


def minute_path(root, symbol, start):
    return pathlib.Path(root) / "tardis" / "coinbase" / symbol / start.strftime("%Y-%m-%d") / f"{start:%H%M}.ndjson.gz"


def download_minute(root, symbol, start, fetch=http_get):
    path = minute_path(root, symbol, start)
    if path.exists():
        return path, False
    body = fetch_with_retry(fetch, minute_url(symbol, start))
    gzip.decompress(body)  # integrity check before committing to disk
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(body)
    os.replace(tmp, path)
    return path, True


def day_minutes(day):
    start = dt.datetime.strptime(day, "%Y-%m-%d")
    return [start + dt.timedelta(minutes=i) for i in range(1440)]


def download_day(root, symbol, day, workers=8, fetch=http_get):
    minutes = day_minutes(day)
    # fail fast if the day is not free, before launching 1,440 requests
    download_minute(root, symbol, minutes[0], fetch)
    new = 0
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(download_minute, root, symbol, m, fetch) for m in minutes[1:]]
        for i, f in enumerate(cf.as_completed(futs), 1):
            new += f.result()[1]
            if i % 240 == 0:
                log.info("%s: %d/1440 minutes (%.0fs)", day, i + 1, time.monotonic() - t0)
    return new


DISCONNECT = "tardis_disconnect"


def iter_day(root, symbol, day):
    """Yield (tardis_receive_time_str, message_dict) for a downloaded day, in order.

    Tardis writes an EMPTY line where its own connection to the exchange dropped. It is yielded
    as {"type": "tardis_disconnect"} (timestamped with the previous line): the book is invalid
    from there until the next full_snapshot.
    """
    last_ts = None
    for m in day_minutes(day):
        with gzip.open(minute_path(root, symbol, m), "rt") as f:
            for line in f:
                if not line.strip():
                    yield last_ts, {"type": DISCONNECT}
                    continue
                ts, _, js = line.partition(" ")
                last_ts = ts
                yield ts, json.loads(js)


def check_day(root, symbol, day):
    """Data-quality report: message counts, sequence gaps, snapshots, done reasons."""
    counts, reasons = {}, {}
    last_seq, gaps, missing_msgs, snapshots, disconnects = None, [], 0, [], []
    for ts, m in iter_day(root, symbol, day):
        t = m.get("type")
        if t == DISCONNECT:
            disconnects.append(ts)
            continue
        counts[t] = counts.get(t, 0) + 1
        if t == "done":
            reasons[m.get("reason")] = reasons.get(m.get("reason"), 0) + 1
        if t == "full_snapshot" or "bids" in m:
            snapshots.append({"at": ts, "sequence": m.get("sequence"),
                              "bids": len(m.get("bids", [])), "asks": len(m.get("asks", []))})
            # The snapshot can be recorded AFTER stream messages with higher sequence numbers
            # (it is fetched while the stream is already buffering). Never move backwards, or
            # those already-seen messages look like a gap. The book rebuilder must likewise
            # apply buffered messages with sequence > snapshot sequence on top of the snapshot.
            snap_seq = m.get("sequence")
            if snap_seq is not None and (last_seq is None or snap_seq > last_seq):
                last_seq = snap_seq
            continue
        seq = m.get("sequence")
        if seq is None:
            continue
        if last_seq is not None and seq > last_seq + 1:
            gaps.append({"at": ts, "from": last_seq, "to": seq})
            missing_msgs += seq - last_seq - 1
        if last_seq is None or seq > last_seq:
            last_seq = seq
    return {"day": day, "symbol": symbol, "messages": sum(counts.values()), "types": counts,
            "done_reasons": reasons, "snapshots": snapshots, "disconnects": disconnects,
            "seq_gaps": len(gaps),
            "missing_messages": missing_msgs, "first_gaps": gaps[:10]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", nargs="+", required=True, help="YYYY-MM-DD (free: 1st of each month)")
    p.add_argument("--symbol", default="BTC-USD")
    p.add_argument("--out", default="data", type=pathlib.Path)
    p.add_argument("--workers", default=8, type=int)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    for day in args.days:
        try:
            new = download_day(args.out, args.symbol, day, args.workers)
        except NotFree:
            log.error("%s is not a free day on Tardis (only the 1st of each month is); skipping", day)
            continue
        report = check_day(args.out, args.symbol, day)
        rpath = minute_path(args.out, args.symbol, day_minutes(day)[0]).parent / "quality.json"
        rpath.write_text(json.dumps(report, indent=1))
        log.info("%s: %d new minutes; %d messages, %d sequence gaps (%d missing), %d snapshots, "
                 "%d disconnects, done=%s", day, new, report["messages"], report["seq_gaps"],
                 report["missing_messages"], len(report["snapshots"]), len(report["disconnects"]),
                 report["done_reasons"])


if __name__ == "__main__":
    main()
