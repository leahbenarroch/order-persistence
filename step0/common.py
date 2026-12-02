"""Shared helper for the Step 0 feed probes.

Connects to a websocket, sends subscribe messages, records every message for a
fixed duration with a local receive timestamp, and prints a summary:
message counts by type, message rate, and a few examples of each type.
Raw messages are saved to samples/<name>.jsonl for inspection.
"""
import asyncio
import collections
import json
import pathlib
import time

import websockets

SAMPLES_DIR = pathlib.Path(__file__).parent / "samples"


async def probe(name, url, subscribe_msgs, classify, seconds=30, examples_per_type=2):
    SAMPLES_DIR.mkdir(exist_ok=True)
    out_path = SAMPLES_DIR / f"{name}.jsonl"
    counts = collections.Counter()
    examples = collections.defaultdict(list)
    n = 0
    print(f"\n=== {name}: {url} ({seconds}s) ===")
    try:
        with open(out_path, "w") as out:
          async with websockets.connect(url, max_size=None, open_timeout=15) as ws:
            for m in subscribe_msgs:
                await ws.send(json.dumps(m))
            t_end = time.monotonic() + seconds
            while time.monotonic() < t_end:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=t_end - time.monotonic())
                except asyncio.TimeoutError:
                    break
                ts_local = time.time()
                msg = json.loads(raw)
                out.write(json.dumps({"ts_local": ts_local, "msg": msg}) + "\n")
                kind = classify(msg)
                counts[kind] += 1
                if len(examples[kind]) < examples_per_type:
                    examples[kind].append(raw[:400])
                n += 1
    except Exception as e:  # report, don't hide
        print(f"CONNECTION ERROR: {type(e).__name__}: {e}")
    print(f"total messages: {n}  (~{n / seconds:.1f}/s)")
    for kind, c in counts.most_common():
        print(f"  {kind:40s} {c}")
    print("examples:")
    for kind, exs in examples.items():
        for ex in exs:
            print(f"  [{kind}] {ex}")
    print(f"saved -> {out_path}")
    return counts
