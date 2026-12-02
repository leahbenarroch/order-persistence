import gzip
import json

from collector.storage import RotatingWriter, compress_leftovers, gzip_file, iter_dir, iter_records

HOUR = 3600 * 10**9
T0 = 1_796_200_000 * 10**9  # some instant in 2026, UTC


def test_raw_message_is_embedded_verbatim(tmp_path):
    w = RotatingWriter(tmp_path, "S")
    raw = '{"event":"order_created","data":{"id":1,"price":"59000.00"}}'
    w.write_raw(T0, 5, 1, raw)
    w.close()
    line = w.pop_closed()[0].read_text()
    assert raw in line  # exact exchange bytes preserved
    rec = json.loads(line)
    assert rec["k"] == "msg" and rec["raw"]["data"]["price"] == "59000.00"


def test_non_json_payload_is_escaped_not_corrupting(tmp_path):
    w = RotatingWriter(tmp_path, "S")
    w.write_raw(T0, 0, 1, "hello\nworld")
    w.write_raw(T0, 0, 1, '{"ok":1}')
    w.close()
    recs = list(iter_records(w.pop_closed()[0]))
    assert [r["k"] for r in recs] == ["msg_str", "msg"]
    assert recs[0]["raw"] == "hello\nworld"


def test_rotates_each_utc_hour(tmp_path):
    w = RotatingWriter(tmp_path, "S")
    for i in range(3):
        w.write_meta({"t": T0 + i * HOUR, "k": "x", "i": i})
    w.close()
    files = w.pop_closed()
    assert len(files) == 3
    assert [r["i"] for r in iter_dir(tmp_path)] == [0, 1, 2]


def test_clock_stepping_backwards_does_not_reopen_old_hour(tmp_path):
    w = RotatingWriter(tmp_path, "S")
    w.write_meta({"t": T0 + HOUR, "k": "x", "i": 0})
    w.write_meta({"t": T0, "k": "x", "i": 1})  # NTP pulled the clock back an hour
    w.close()
    assert len(w.pop_closed()) == 1  # stayed in the newer file


def test_gzip_never_overwrites_existing_archive(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"i":1}\n')
    first = gzip_file(p)
    p.write_text('{"i":2}\n')
    second = gzip_file(p)
    assert first != second
    assert gzip.open(first, "rt").read() == '{"i":1}\n'
    assert gzip.open(second, "rt").read() == '{"i":2}\n'


def test_reader_tolerates_crash_truncated_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"i":1}\n{"i":2}\n{"i":')  # process died mid-write
    assert [r["i"] for r in iter_records(p)] == [1, 2]


def test_reader_tolerates_truncated_gzip(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(5000)))
    gz = gzip_file(p)
    data = gz.read_bytes()
    gz.write_bytes(data[: len(data) // 2])
    recs = list(iter_records(gz))
    assert 0 < len(recs) < 5000 and recs[0]["i"] == 0


def test_leftovers_from_crashed_session_are_compressed(tmp_path):
    d = tmp_path / "2026-12-02"
    d.mkdir()
    (d / "10_OLD.jsonl").write_text('{"i":1}\n')
    (d / "junk.gz.tmp").write_bytes(b"partial")
    compress_leftovers(tmp_path)
    assert sorted(p.name for p in d.iterdir()) == ["10_OLD.jsonl.gz"]
