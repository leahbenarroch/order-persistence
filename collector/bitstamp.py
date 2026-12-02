"""Bitstamp live_orders + live_trades collector.

Design rules
------------
* The receive loop only timestamps and enqueues raw text. Parsing, writing and compression
  happen elsewhere, so a slow disk never makes us fall behind the socket.
* Data is valid only between a `gap_end` record and the next `gap_start` (or `drop`) record.
  A book rebuilt from this data is valid only after the first `snapshot` that follows `gap_end`.
* Every (re)subscription triggers a REST L3 snapshot; snapshots also run every
  `snapshot_interval` seconds so the offline rebuilder can validate itself.
"""
import asyncio
import dataclasses
import gzip
import json
import logging
import pathlib
import random
import shutil
import time
import urllib.request

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from .storage import RotatingWriter, compress_leftovers, gzip_file

log = logging.getLogger(__name__)

WS_URL = "wss://ws.bitstamp.net"
SNAPSHOT_URL = "https://www.bitstamp.net/api/v2/order_book/{pair}/?group=2"
USER_AGENT = "order-reliability-collector/0.1"
_STOP = object()


@dataclasses.dataclass
class Config:
    pair: str = "btcusd"
    out_dir: pathlib.Path = pathlib.Path("data")
    ws_url: str = WS_URL
    snapshot_url: str = SNAPSHOT_URL
    stall_timeout: float = 30.0       # no message for this long => assume dead socket, reconnect
    snapshot_interval: float = 600.0
    stats_interval: float = 60.0
    backoff_base: float = 1.0
    backoff_max: float = 60.0
    stable_after: float = 60.0        # a connection that lived this long resets the backoff
    queue_max: int = 200_000
    flush_interval: float = 1.0
    min_free_disk_gb: float = 2.0


def http_fetch(url, timeout=20.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class Collector:
    def __init__(self, cfg, fetch=http_fetch):
        self.cfg = cfg
        self.fetch = fetch
        self.channels = [f"live_orders_{cfg.pair}", f"live_trades_{cfg.pair}"]
        self.session_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.raw_root = pathlib.Path(cfg.out_dir) / "raw" / "bitstamp" / cfg.pair
        self.snap_root = pathlib.Path(cfg.out_dir) / "snapshots" / "bitstamp" / cfg.pair
        self.conn_id = 0
        self.in_gap = True
        self._ws = None
        # counters
        self.msgs_total = 0
        self.dropped_total = 0
        self._dropped_unreported = 0
        self.reconnects = 0
        self.snapshots_ok = 0
        self.snapshots_failed = 0

    # ---------------------------------------------------------------- queue helpers
    def _put(self, item):
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull:
            self.dropped_total += 1
            self._dropped_unreported += 1

    def _emit(self, kind, **fields):
        self._put({"t": time.time_ns(), "m": time.monotonic_ns(), "c": self.conn_id, "k": kind, **fields})

    def _start_gap(self, reason):
        if not self.in_gap:
            self.in_gap = True
            self._emit("gap_start", reason=reason)

    # ---------------------------------------------------------------- lifecycle
    def request_stop(self):
        if not hasattr(self, "stop"):  # stop requested before run() started
            raise RuntimeError("Collector.run() has not started")
        if not self.stop.is_set():
            log.info("stop requested")
            self.stop.set()
            self._snapshot_now.set()
            if self._ws is not None:
                asyncio.ensure_future(self._ws.close())

    async def run(self):
        self.queue = asyncio.Queue(maxsize=self.cfg.queue_max)
        self.stop = asyncio.Event()
        self._snapshot_now = asyncio.Event()
        await asyncio.to_thread(compress_leftovers, self.raw_root)

        writer_task = asyncio.ensure_future(self._writer_loop())
        side_tasks = [asyncio.ensure_future(self._snapshot_loop()),
                      asyncio.ensure_future(self._stats_loop())]
        self._emit("session_start", session=self.session_id, pair=self.cfg.pair, channels=self.channels)
        self._emit("gap_start", reason="startup")

        attempt = 0
        while not self.stop.is_set():
            self.conn_id += 1
            started = time.monotonic()
            reason = await self._connect_once()
            self._start_gap("shutdown" if self.stop.is_set() else reason)
            if self.stop.is_set():
                break
            self.reconnects += 1
            if time.monotonic() - started >= self.cfg.stable_after:
                attempt = 0
            delay = min(self.cfg.backoff_max, self.cfg.backoff_base * 2 ** attempt) * random.uniform(0.5, 1.0)
            attempt += 1
            log.warning("disconnected (%s); reconnecting in %.1fs", reason, delay)
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

        for t in side_tasks:
            t.cancel()
        await asyncio.gather(*side_tasks, return_exceptions=True)
        self._emit("session_end", msgs_total=self.msgs_total, dropped_total=self.dropped_total,
                   reconnects=self.reconnects)
        await self.queue.put(_STOP)
        await writer_task
        log.info("collector stopped: %d messages, %d dropped", self.msgs_total, self.dropped_total)

    # ---------------------------------------------------------------- websocket
    async def _connect_once(self):
        """One connection's lifetime. Returns the reason it ended."""
        try:
            async with connect(self.cfg.ws_url, max_size=None, open_timeout=15,
                               ping_interval=20, ping_timeout=20, close_timeout=5,
                               max_queue=4096, user_agent_header=USER_AGENT) as ws:
                self._ws = ws
                if self.stop.is_set():
                    return "shutdown"
                self._emit("connected", url=self.cfg.ws_url)
                log.info("connected (conn %d)", self.conn_id)
                pending = set(self.channels)
                for ch in self.channels:
                    await ws.send(json.dumps({"event": "bts:subscribe", "data": {"channel": ch}}))
                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=self.cfg.stall_timeout)
                    except asyncio.TimeoutError:
                        return "stall"
                    self._put((time.time_ns(), time.monotonic_ns(), self.conn_id, raw))
                    self.msgs_total += 1
                    if "bts:" in raw:  # control messages are rare; only these get parsed here
                        reason = self._on_control(json.loads(raw), pending)
                        if reason:
                            return reason
        except ConnectionClosed as e:
            code = e.rcvd.code if e.rcvd else None
            return f"closed:{code}"
        except (OSError, InvalidHandshake, asyncio.TimeoutError, ValueError) as e:
            return f"error:{type(e).__name__}:{e}"
        finally:
            self._ws = None

    def _on_control(self, msg, pending):
        ev = msg.get("event")
        if ev == "bts:subscription_succeeded":
            pending.discard(msg.get("channel"))
            if not pending and self.in_gap:
                self.in_gap = False
                self._emit("gap_end")
                self._snapshot_now.set()
                log.info("subscribed to %s", ", ".join(self.channels))
        elif ev == "bts:request_reconnect":
            return "request_reconnect"
        elif ev == "bts:error":
            log.error("server error: %s", msg)
            return "server_error"
        return None

    # ---------------------------------------------------------------- writer
    async def _writer_loop(self):
        w = RotatingWriter(self.raw_root, self.session_id)
        compress_tasks = []
        last_flush = time.monotonic()
        done = False
        while not done:
            item = await self.queue.get()
            while True:
                if item is _STOP:
                    done = True
                    break
                if isinstance(item, tuple):
                    w.write_raw(*item)
                else:
                    w.write_meta(item)
                try:
                    item = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            if self._dropped_unreported:
                n, self._dropped_unreported = self._dropped_unreported, 0
                w.write_meta({"t": time.time_ns(), "m": time.monotonic_ns(), "c": self.conn_id,
                              "k": "drop", "reason": "queue_overflow", "dropped": n})
                log.error("queue overflow: dropped %d messages", n)
            if done or time.monotonic() - last_flush >= self.cfg.flush_interval:
                w.flush()
                last_flush = time.monotonic()
            for p in w.pop_closed():
                compress_tasks.append(asyncio.ensure_future(asyncio.to_thread(gzip_file, p)))
        w.close()
        for p in w.pop_closed():
            compress_tasks.append(asyncio.ensure_future(asyncio.to_thread(gzip_file, p)))
        await asyncio.gather(*compress_tasks)

    # ---------------------------------------------------------------- snapshots
    async def _snapshot_loop(self):
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self._snapshot_now.wait(), timeout=self.cfg.snapshot_interval)
            except asyncio.TimeoutError:
                pass
            self._snapshot_now.clear()
            if self.stop.is_set():
                return
            if not self.in_gap:
                await self._take_snapshot()

    async def _take_snapshot(self):
        url = self.cfg.snapshot_url.format(pair=self.cfg.pair)
        t_req = time.time_ns()
        try:
            body = await asyncio.to_thread(self.fetch, url)
            t_resp = time.time_ns()
            info = await asyncio.to_thread(self._store_snapshot, body, t_resp)
        except Exception as e:  # a failed snapshot must never kill the collector
            self.snapshots_failed += 1
            log.warning("snapshot failed: %s", e)
            self._emit("snapshot_failed", error=f"{type(e).__name__}: {e}")
            return
        self.snapshots_ok += 1
        self._emit("snapshot", t_request=t_req, t_response=t_resp, **info)

    def _store_snapshot(self, body, t_resp):
        book = json.loads(body)
        if "bids" not in book or "asks" not in book:
            raise ValueError(f"unexpected snapshot payload: {str(book)[:200]}")
        micro = book.get("microtimestamp", "na")
        day = time.strftime("%Y-%m-%d", time.gmtime(t_resp / 1e9))
        d = self.snap_root / day
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{time.strftime('%H%M%S', time.gmtime(t_resp / 1e9))}_{micro}.json.gz"
        with gzip.open(path, "wb") as f:
            f.write(body)
        return {"path": str(path.relative_to(self.cfg.out_dir)), "exchange_microtimestamp": micro,
                "n_bids": len(book["bids"]), "n_asks": len(book["asks"])}

    # ---------------------------------------------------------------- health
    async def _stats_loop(self):
        last = self.msgs_total
        while True:
            await asyncio.sleep(self.cfg.stats_interval)
            n = self.msgs_total - last
            last = self.msgs_total
            free_gb = shutil.disk_usage(self.cfg.out_dir).free / 1e9
            stats = dict(msgs=n, rate=round(n / self.cfg.stats_interval, 1), queue=self.queue.qsize(),
                         dropped_total=self.dropped_total, reconnects=self.reconnects, in_gap=self.in_gap,
                         snapshots_ok=self.snapshots_ok, snapshots_failed=self.snapshots_failed,
                         free_disk_gb=round(free_gb, 1))
            self._emit("stats", **stats)
            log.info("stats %s", stats)
            if free_gb < self.cfg.min_free_disk_gb:
                log.error("low disk space: %.1f GB free", free_gb)
