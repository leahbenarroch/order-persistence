"""Run:  python -m collector --pair btcusd --out data"""
import argparse
import asyncio
import logging
import pathlib
import signal

from .bitstamp import Collector, Config


def main():
    p = argparse.ArgumentParser(description="Record Bitstamp order-by-order data.")
    p.add_argument("--pair", default="btcusd")
    p.add_argument("--out", default="data", type=pathlib.Path)
    p.add_argument("--snapshot-interval", default=600.0, type=float, help="seconds between REST snapshots")
    p.add_argument("--stats-interval", default=60.0, type=float)
    p.add_argument("--duration", default=None, type=float, help="stop after N seconds (default: run forever)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = Config(pair=args.pair, out_dir=args.out, snapshot_interval=args.snapshot_interval,
                 stats_interval=args.stats_interval)

    async def run():
        c = Collector(cfg)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, c.request_stop)
        task = asyncio.ensure_future(c.run())
        if args.duration:
            loop.call_later(args.duration, c.request_stop)
        await task

    asyncio.run(run())


if __name__ == "__main__":
    main()
