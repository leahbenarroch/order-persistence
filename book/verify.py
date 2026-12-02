"""Independent check of the reconstructed book against the exchange's own matching.

Under price-time priority, every trade must execute against the order at the FRONT of the
queue at the BEST price on the maker's side, at that order's price. This replays a day and
checks that for every match, which tests prices, sizes, queue order and the snapshot sync
all at once. Also measures how often exchange timestamps go backwards.

Run:  python -m book.verify --days 2026-11-01 2026-09-01
"""
import argparse
import collections
import concurrent.futures as cf
import json
import pathlib
import tempfile

from .lob import ASK, BID
from .replay import Replayer, iter_raw, px


class CheckingReplayer(Replayer):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.check = collections.Counter()
        self.examples = []
        self.prev_time = None

    def _apply(self, typ, m):
        t = m.get("time")
        if t is not None:
            tt = self.to_sec(t)
            if self.prev_time is not None and tt < self.prev_time:
                self.check["time_backwards"] += 1
                self.check["time_backwards_max_ms"] = max(self.check["time_backwards_max_ms"],
                                                          int((self.prev_time - tt) * 1000))
            self.prev_time = tt
        if typ == "match":
            k = self.key_of.get(m["maker_order_id"])
            self.check["matches"] += 1
            if k is None or k not in self.book:
                self.check["maker_missing"] += 1
            else:
                side, price = self.book.where[k]
                expected_side = BID if m["side"] == "buy" else ASK
                ok_side = side == expected_side
                ok_best = price == self.book.best(side)
                ok_front = self.book.queue_ahead(k) == 0
                ok_price = price == px(m["price"])
                ok_size = self.book.size_of(k) >= int(round(float(m["size"]) * 1e8))
                for name, ok in (("wrong_side", ok_side), ("not_best_price", ok_best),
                                 ("not_front_of_queue", ok_front), ("price_mismatch", ok_price),
                                 ("size_exceeds_order", ok_size)):
                    if not ok:
                        self.check[name] += 1
                        if len(self.examples) < 5:
                            self.examples.append({"problem": name, "seq": m["sequence"], "t": t})
        super()._apply(typ, m)


def verify_day(day, root="data", symbol="BTC-USD"):
    with tempfile.TemporaryDirectory() as tmp:
        r = CheckingReplayer(day, pathlib.Path(tmp))
        for m in iter_raw(root, symbol, day):
            r.on_disconnect() if m is None else r.on_message(m)
        r.finish()
    c = dict(r.check)
    n = c.get("matches", 0)
    bad = sum(v for k, v in c.items() if k in ("maker_missing", "wrong_side", "not_best_price",
                                               "not_front_of_queue", "price_mismatch", "size_exceeds_order"))
    c["matches_fully_consistent_share"] = (n - bad) / n if n else None
    c["examples"] = r.examples
    return day, c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", nargs="+", required=True)
    args = p.parse_args()
    out = {}
    with cf.ProcessPoolExecutor(len(args.days)) as ex:
        for day, c in ex.map(verify_day, args.days):
            out[day] = c
            print(day, json.dumps(c))
    pathlib.Path("results").mkdir(exist_ok=True)
    path = pathlib.Path("results/book_verification.json")
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
