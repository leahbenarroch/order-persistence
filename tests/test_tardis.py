import datetime as dt
import gzip
import io
import json
import urllib.error
import urllib.parse

import pytest

from history import tardis


def body(lines):
    return gzip.compress("".join(f"2026-11-01T00:00:00Z {json.dumps(m)}\n" for m in lines).encode())


def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b""))


def test_minute_url_asks_for_exactly_one_minute_of_l3_channels():
    url = tardis.minute_url("BTC-USD", dt.datetime(2026, 11, 1, 23, 59))
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert q["from"] == ["2026-11-01T23:59"] and q["to"] == ["2026-11-02T00:00"]
    chans = {f["channel"] for f in json.loads(q["filters"][0])}
    assert {"open", "done", "match", "change", "received", "full_snapshot"} == chans


def test_download_is_resumable_and_skips_finished_minutes(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        return body([{"type": "open", "sequence": 1}])

    m = dt.datetime(2026, 11, 1)
    assert tardis.download_minute(tmp_path, "BTC-USD", m, fetch)[1] is True
    assert tardis.download_minute(tmp_path, "BTC-USD", m, fetch)[1] is False
    assert len(calls) == 1


def test_corrupt_response_is_not_saved(tmp_path):
    with pytest.raises(Exception):
        tardis.download_minute(tmp_path, "BTC-USD", dt.datetime(2026, 11, 1), lambda u: b"not gzip")
    assert not list(tmp_path.rglob("*.gz"))


def test_paid_day_raises_not_free(tmp_path):
    def fetch(url):
        raise http_error(401)

    with pytest.raises(tardis.NotFree):
        tardis.download_minute(tmp_path, "BTC-USD", dt.datetime(2026, 11, 2), fetch)


def test_rate_limit_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(tardis.time, "sleep", lambda s: None)
    replies = [http_error(429), http_error(503), body([{"type": "open", "sequence": 1}])]

    def fetch(url):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    assert tardis.download_minute(tmp_path, "BTC-USD", dt.datetime(2026, 11, 1), fetch)[1] is True


def test_read_timeout_is_retried(tmp_path, monkeypatch):
    import socket
    monkeypatch.setattr(tardis.time, "sleep", lambda s: None)
    import http.client
    replies = [socket.timeout("The read operation timed out"), ConnectionResetError(),
               http.client.IncompleteRead(b"partial", 100),
               body([{"type": "open", "sequence": 1}])]

    def fetch(url):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    assert tardis.download_minute(tmp_path, "BTC-USD", dt.datetime(2026, 11, 1), fetch)[1] is True


def test_quality_check_finds_sequence_gaps_and_counts_labels(tmp_path):
    minutes = tardis.day_minutes("2026-11-01")
    msgs = {0: [{"type": "full_snapshot", "sequence": 100, "bids": [["1", "1", "a"]], "asks": []},
                {"type": "open", "sequence": 101},
                {"type": "done", "reason": "canceled", "sequence": 102}],
            1: [{"type": "done", "reason": "filled", "sequence": 106},  # 103-105 missing
                {"type": "match", "sequence": 107}]}
    for i, m in enumerate(minutes):
        p = tardis.minute_path(tmp_path, "BTC-USD", m)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body(msgs.get(i, [])))
    r = tardis.check_day(tmp_path, "BTC-USD", "2026-11-01")
    assert r["seq_gaps"] == 1 and r["missing_messages"] == 3
    assert r["done_reasons"] == {"canceled": 1, "filled": 1}
    assert len(r["snapshots"]) == 1 and r["snapshots"][0]["bids"] == 1


def test_empty_line_is_a_tardis_disconnect(tmp_path):
    # real pattern (2026-10-01 23:39): an empty line, then a new snapshot a few seconds later
    raw = (b"2026-10-01T00:00:00Z " + json.dumps({"type": "open", "sequence": 1}).encode() + b"\n"
           + b"\n"
           + b"2026-10-01T00:00:03Z " + json.dumps({"type": "full_snapshot", "sequence": 50,
                                                    "bids": [], "asks": []}).encode() + b"\n"
           + b"2026-10-01T00:00:04Z " + json.dumps({"type": "open", "sequence": 51}).encode() + b"\n")
    for i, m in enumerate(tardis.day_minutes("2026-10-01")):
        p = tardis.minute_path(tmp_path, "BTC-USD", m)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(raw) if i == 0 else body([]))
    events = [m["type"] for _, m in tardis.iter_day(tmp_path, "BTC-USD", "2026-10-01")]
    assert events == ["open", tardis.DISCONNECT, "full_snapshot", "open"]
    r = tardis.check_day(tmp_path, "BTC-USD", "2026-10-01")
    assert r["disconnects"] == ["2026-10-01T00:00:00Z"]
    assert r["seq_gaps"] == 0  # the snapshot resynchronises the stream


def test_snapshot_recorded_after_newer_stream_messages_is_not_a_gap(tmp_path):
    # real Tardis pattern: stream seq 101..110 arrive, then a snapshot taken at seq 105, then 111
    first = [{"type": "open", "sequence": s} for s in range(101, 111)]
    first += [{"type": "full_snapshot", "sequence": 105, "bids": [], "asks": []},
              {"type": "open", "sequence": 111}]
    for i, m in enumerate(tardis.day_minutes("2026-11-01")):
        p = tardis.minute_path(tmp_path, "BTC-USD", m)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body(first if i == 0 else []))
    assert tardis.check_day(tmp_path, "BTC-USD", "2026-11-01")["seq_gaps"] == 0
