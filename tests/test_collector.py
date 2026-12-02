"""End-to-end tests against a fake Bitstamp websocket server running on localhost."""
import asyncio
import json

import pytest
from websockets.asyncio.server import serve

from collector.bitstamp import Collector, Config
from collector.storage import iter_dir

SNAPSHOT = json.dumps({"timestamp": "1", "microtimestamp": "1000000",
                       "bids": [["100.00", "1.0", "11"]], "asks": [["101.00", "2.0", "22"]]}).encode()


def order_msg(i):
    return json.dumps({"data": {"id": i, "price": "100.00", "amount": 1.0, "amount_traded": "0"},
                       "channel": "live_orders_btcusd", "event": "order_created"})


async def ack_subscriptions(ws, n=2):
    for _ in range(n):
        sub = json.loads(await ws.recv())
        assert sub["event"] == "bts:subscribe"
        await ws.send(json.dumps({"event": "bts:subscription_succeeded",
                                  "channel": sub["data"]["channel"], "data": {}}))


class FakeExchange:
    """Each incoming connection runs the next scenario function in the list."""

    def __init__(self, scenarios):
        self.scenarios = list(scenarios)
        self.connections = 0

    async def handler(self, ws):
        self.connections += 1
        scenario = self.scenarios.pop(0) if self.scenarios else hold_open
        await scenario(ws)


async def hold_open(ws):
    await ack_subscriptions(ws)
    await ws.wait_closed()


def make_collector(tmp_path, port, fetch=lambda url: SNAPSHOT, **kw):
    cfg = Config(out_dir=tmp_path, ws_url=f"ws://127.0.0.1:{port}", backoff_base=0.01,
                 backoff_max=0.05, stall_timeout=kw.pop("stall_timeout", 5.0),
                 snapshot_interval=3600, stats_interval=3600, **kw)
    return Collector(cfg, fetch=fetch)


async def run_until(collector, cond, timeout=5.0):
    task = asyncio.ensure_future(collector.run())
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < deadline, "condition not reached"
        assert not task.done(), task.exception() if task.done() else ""
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.1)  # let in-flight records/snapshots land
    collector.request_stop()
    await asyncio.wait_for(task, 5)


def records(tmp_path):
    return list(iter_dir(tmp_path / "raw" / "bitstamp" / "btcusd"))


def kinds(recs):
    return [r["k"] for r in recs if r["k"] != "stats"]


@pytest.fixture
async def exchange():
    servers = []

    async def start(scenarios):
        fake = FakeExchange(scenarios)
        server = await serve(fake.handler, "127.0.0.1", 0)
        servers.append(server)
        return fake, server.sockets[0].getsockname()[1]

    yield start
    for s in servers:
        s.close()
        await s.wait_closed()


async def test_reconnects_after_drop_and_marks_gaps(tmp_path, exchange):
    async def send_then_drop(ws):
        await ack_subscriptions(ws)
        for i in range(5):
            await ws.send(order_msg(i))
        await ws.close()

    async def send_then_hold(ws):
        await ack_subscriptions(ws)
        for i in range(5, 10):
            await ws.send(order_msg(i))
        await ws.wait_closed()

    fake, port = await exchange([send_then_drop, send_then_hold])
    c = make_collector(tmp_path, port)
    await run_until(c, lambda: c.msgs_total >= 14 and c.snapshots_ok >= 2)

    recs = records(tmp_path)
    k = kinds(recs)
    assert k[:3] == ["session_start", "gap_start", "connected"]
    assert k[-2:] == ["gap_start", "session_end"]
    # two connected periods, each opened by gap_end and closed by gap_start
    assert k.count("gap_end") == 2 and k.count("gap_start") == 3
    ids = [r["raw"]["data"]["id"] for r in recs if r["k"] == "msg" and r["raw"].get("event") == "order_created"]
    assert ids == list(range(10))
    gap_reasons = [r["reason"] for r in recs if r["k"] == "gap_start"]
    assert gap_reasons[0] == "startup" and gap_reasons[1].startswith("closed") and gap_reasons[2] == "shutdown"
    # every order message arrived inside a valid (non-gap) window, tagged with its connection
    assert {r["c"] for r in recs if r["k"] == "msg" and "data" in r["raw"] and "id" in r["raw"]["data"]} == {1, 2}
    # a snapshot was taken after each subscription
    assert k.count("snapshot") == 2
    assert fake.connections == 2


async def test_silent_socket_triggers_reconnect(tmp_path, exchange):
    async def go_silent(ws):
        await ack_subscriptions(ws)
        await ws.wait_closed()  # connection stays open but no data flows

    fake, port = await exchange([go_silent])
    c = make_collector(tmp_path, port, stall_timeout=0.3)
    await run_until(c, lambda: fake.connections >= 2)
    reasons = [r["reason"] for r in records(tmp_path) if r["k"] == "gap_start"]
    assert "stall" in reasons


async def test_server_reconnect_request_is_honoured(tmp_path, exchange):
    async def ask_reconnect(ws):
        await ack_subscriptions(ws)
        await ws.send(json.dumps({"event": "bts:request_reconnect", "channel": "", "data": ""}))
        await ws.wait_closed()

    fake, port = await exchange([ask_reconnect])
    c = make_collector(tmp_path, port)
    await run_until(c, lambda: fake.connections >= 2)
    reasons = [r["reason"] for r in records(tmp_path) if r["k"] == "gap_start"]
    assert "request_reconnect" in reasons


async def test_no_gap_end_until_all_channels_subscribed(tmp_path, exchange):
    async def ack_only_one(ws):
        await ack_subscriptions(ws, n=1)
        await ws.recv()  # second subscribe never acknowledged
        await ws.send(order_msg(1))
        await ws.wait_closed()

    fake, port = await exchange([ack_only_one])
    c = make_collector(tmp_path, port)
    await run_until(c, lambda: c.msgs_total >= 2)
    k = kinds(records(tmp_path))
    assert "gap_end" not in k and "snapshot" not in k  # data recorded, but flagged invalid


async def test_snapshot_failure_does_not_stop_collection(tmp_path, exchange):
    def broken_fetch(url):
        raise OSError("HTTP 503")

    async def send_some(ws):
        await ack_subscriptions(ws)
        for i in range(3):
            await ws.send(order_msg(i))
        await ws.wait_closed()

    fake, port = await exchange([send_some])
    c = make_collector(tmp_path, port, fetch=broken_fetch)
    await run_until(c, lambda: c.msgs_total >= 5 and c.snapshots_failed >= 1)
    k = kinds(records(tmp_path))
    assert "snapshot_failed" in k and k.count("msg") == 5


async def test_unreachable_exchange_keeps_retrying_and_stops_cleanly(tmp_path):
    c = make_collector(tmp_path, 1)  # nothing listens on port 1
    await run_until(c, lambda: c.reconnects >= 3)
    k = kinds(records(tmp_path))
    assert k[0] == "session_start" and k[-1] == "session_end" and "gap_end" not in k


async def test_stop_leaves_only_compressed_files(tmp_path, exchange):
    fake, port = await exchange([hold_open])
    c = make_collector(tmp_path, port)
    await run_until(c, lambda: c.snapshots_ok >= 1)
    raw = tmp_path / "raw"
    assert list(raw.rglob("*.jsonl")) == []
    assert len(list(raw.rglob("*.jsonl.gz"))) == 1
    snaps = list((tmp_path / "snapshots").rglob("*.json.gz"))
    assert len(snaps) == 1
    snap_rec = [r for r in records(tmp_path) if r["k"] == "snapshot"][0]
    assert snap_rec["n_bids"] == 1 and snap_rec["exchange_microtimestamp"] == "1000000"


async def test_queue_overflow_is_recorded_as_drop(tmp_path, exchange):
    async def burst(ws):
        await ack_subscriptions(ws)
        for i in range(500):
            await ws.send(order_msg(i))
        await ws.wait_closed()

    fake, port = await exchange([burst])
    c = make_collector(tmp_path, port, queue_max=10)
    await run_until(c, lambda: c.msgs_total >= 502)
    recs = records(tmp_path)
    if c.dropped_total:  # whether the tiny queue overflows depends on scheduling
        drops = [r for r in recs if r["k"] == "drop"]
        assert sum(r["dropped"] for r in drops) == c.dropped_total
    assert sum(1 for r in recs if r["k"] == "msg") + c.dropped_total >= 502
