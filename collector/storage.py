"""Append-only storage for raw feed records.

File layout:  <root>/<YYYY-MM-DD>/<HH>_<session>.jsonl  (UTC hour of local receive time)
Closed hours are gzip-compressed to .jsonl.gz.  One JSON object per line:

  raw message: {"t": <wall ns>, "m": <monotonic ns>, "c": <conn id>, "k": "msg", "raw": <exchange JSON as-is>}
  meta record: {"t": ..., "m": ..., "c": ..., "k": "<kind>", ...fields}

Exchange messages are embedded verbatim (no re-serialisation), so the stored bytes are
exactly what the exchange sent.
"""
import datetime as dt
import gzip
import json
import logging
import os
import pathlib
import shutil

log = logging.getLogger(__name__)


def hour_key(t_ns):
    d = dt.datetime.fromtimestamp(t_ns / 1e9, tz=dt.timezone.utc)
    return d.strftime("%Y-%m-%d"), d.strftime("%H")


def gzip_file(path):
    """Compress path -> path.gz atomically, then delete the original. Never overwrites."""
    path = pathlib.Path(path)
    gz = path.with_name(path.name + ".gz")
    n = 1
    while gz.exists():  # defensive: never clobber an existing archive
        gz = path.with_name(f"{path.stem}.{n}{path.suffix}.gz")
        n += 1
    tmp = gz.with_name(gz.name + ".tmp")
    with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, gz)
    path.unlink()
    return gz


def compress_leftovers(root):
    """Compress .jsonl files left behind by a previous (crashed) session; drop stale temp files."""
    root = pathlib.Path(root)
    if not root.exists():
        return []
    for tmp in root.rglob("*.gz.tmp"):
        tmp.unlink()
    done = []
    for p in sorted(root.rglob("*.jsonl")):
        log.info("compressing leftover %s", p)
        done.append(gzip_file(p))
    return done


def _looks_like_json_container(raw):
    return bool(raw) and raw[0] in "{[" and raw[-1] in "}]" and "\n" not in raw


class RotatingWriter:
    """Writes records to hourly files. Rotation only moves forward in time, so a wall-clock
    step backwards (NTP correction) never reopens an older, possibly compressed, hour."""

    def __init__(self, root, session_id):
        self.root = pathlib.Path(root)
        self.session_id = session_id
        self._f = None
        self._key = None
        self.current_path = None
        self._closed = []

    def _maybe_rotate(self, t_ns):
        key = hour_key(t_ns)
        if self._key is not None and key <= self._key:
            return
        self._close_current()
        day, hour = key
        d = self.root / day
        d.mkdir(parents=True, exist_ok=True)
        self.current_path = d / f"{hour}_{self.session_id}.jsonl"
        self._f = open(self.current_path, "a", buffering=1 << 16)
        self._key = key

    def write_raw(self, t, m, c, raw):
        self._maybe_rotate(t)
        if _looks_like_json_container(raw):
            self._f.write(f'{{"t":{t},"m":{m},"c":{c},"k":"msg","raw":{raw}}}\n')
        else:  # unexpected payload: store escaped so the file stays valid JSONL
            self._f.write(json.dumps({"t": t, "m": m, "c": c, "k": "msg_str", "raw": raw}) + "\n")

    def write_meta(self, rec):
        self._maybe_rotate(rec["t"])
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def flush(self):
        if self._f:
            self._f.flush()

    def pop_closed(self):
        out, self._closed = self._closed, []
        return out

    def _close_current(self):
        if self._f:
            self._f.close()
            self._closed.append(self.current_path)
            self._f = None

    def close(self):
        self._close_current()


def iter_records(path):
    """Read one raw file (.jsonl or .jsonl.gz). Tolerates a truncated tail left by a crash."""
    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        try:
            for line in f:
                if not line.endswith("\n"):
                    log.warning("%s: skipping partial last line", path)
                    return
                yield json.loads(line)
        except EOFError:
            log.warning("%s: truncated gzip stream", path)


def iter_dir(root):
    """All records under a raw root, in file order (day, hour, session)."""
    root = pathlib.Path(root)
    files = sorted(list(root.rglob("*.jsonl.gz")) + list(root.rglob("*.jsonl")))
    for p in files:
        yield from iter_records(p)
