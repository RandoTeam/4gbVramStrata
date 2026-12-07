"""The server's recent output in a bounded ring, for `GET /api/logs` and `GET /api/logs/stream`.

`LogBuffer` keeps the last `capacity` lines with rising ids and one timestamp each, so a page can ask for
"everything after id N" and miss nothing. `since()` answers the polled JSON endpoint; `snapshot()` answers
the server-sent-events endpoint, where `next` is the id of the last line sent. A restart gets a new
`instance_id`, and a caller that passes its old one is told to reset instead of silently showing stale lines.

`TeeStream` and `tail_file` feed the ring from stdout/stderr and from the engine's log file. `stream_logs`
is the SSE handler: bounded clients, a heartbeat, and a socket timeout that is restored on the way out.

Each line is `{id, t, src, lvl, msg}` (`t` is a Unix time in seconds, as the web app's `clock(t * 1000)`
reads it) plus a `text` alias for the older Monitor table, which renders `line.text`.
"""
from __future__ import annotations

import collections
import json
import os
import re
import threading
import time
import uuid
from urllib.parse import parse_qs, urlsplit

CAPACITY = 2000
MAX_LINE = 2000
MAX_CLIENTS = 8
SERVER_PREFIX = "[server] "
ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
STAMP = re.compile(r"\d\d-\d\d \d\d:\d\d:\d\d ")
TRACEBACK = "Traceback (most recent call last):"
CHAINED = ("During handling of the above exception", "The above exception was the direct cause")
INFO, WARN, ERR = "info", "warn", "err"
_NAMES = {"warning": WARN, "error": ERR}
_ENGINE = re.compile(r"(?:(?:strata-fourgbvram|strata)(?: [\w.-]+)*):(?: (?P<lvl>warning|error):)? (?P<text>.*)",
                     re.S)
_LEGACY = re.compile(r"(?:strata-fourgbvram|strata) (?P<lvl>warning|error): (?P<text>.*)", re.S)
_SERVER = re.compile(r"\[server\] (?:(?P<lvl>warning|error)(?:: | {2,}))?")


def _unstamp(line: str) -> str:
    """The line without the `MM-DD HH:MM:SS ` stamp the server puts in engine.log."""
    m = STAMP.match(line)
    return line if m is None else line[m.end():]


def _engine_level(line: str) -> str | None:
    """The level an engine line states, or None when it is not an engine line."""
    line = _unstamp(line)
    m = _LEGACY.fullmatch(line)
    if m:
        return _NAMES[m["lvl"]]
    m = _ENGINE.fullmatch(line)
    return None if m is None else _NAMES.get(m["lvl"], INFO)


def _server_level(line: str) -> str | None:
    """The level a `[server] ` line states, or None when it is not a server line."""
    m = _SERVER.match(line)
    return None if m is None else _NAMES.get(m["lvl"], INFO)


class _LevelReader:
    """Reads the level of one source's lines in order: a traceback spans lines and is an error throughout."""

    def __init__(self):
        self._in_traceback = False

    def read(self, line: str) -> str:
        line = _unstamp(line)
        if line.startswith(TRACEBACK):
            self._in_traceback = True
            return ERR
        if line.startswith(CHAINED):
            self._in_traceback = False
            return ERR
        if self._in_traceback:
            if line[:1] not in (" ", "\t") and line.strip():     # the exception line ends the block
                self._in_traceback = False
            return ERR
        level = _engine_level(line)
        if level is not None:
            return level
        level = _server_level(line)
        return INFO if level is None else level


def _json_line(line: dict) -> dict:
    """One ring line for JSON: the canonical fields plus `text`, the name the older Monitor table reads."""
    out = dict(line)
    out["text"] = line["msg"]
    return out


class LogBuffer:
    """A thread-safe ring of the last `capacity` lines with rising ids and one instance id per run."""

    def __init__(self, capacity: int = CAPACITY, *, max_clients: int = MAX_CLIENTS):
        self.lock = threading.Lock()
        self.lines: collections.deque = collections.deque(maxlen=max(1, int(capacity)))
        self.last = 0
        self.instance_id = uuid.uuid4().hex
        self.clients = threading.BoundedSemaphore(max(1, int(max_clients)))
        self.readers: dict[str, _LevelReader] = {}          # per source: a traceback spans lines

    # ------------------------------------------------------------------ writing
    def add(self, src: str, text: str) -> None:
        """Add each non-empty line of `text` (ANSI removed, long lines cut) from source `src`.

        The level is read from the line's marker, never by searching the message for words; a `[server] `
        prefix is dropped after that, since it says nothing a reader of this ring does not already see.
        """
        now = round(time.time(), 3)
        for raw in ANSI.sub("", text or "").splitlines():
            msg = raw.rstrip()[:MAX_LINE]
            if not msg.strip():
                continue
            with self.lock:
                level = self.readers.setdefault(src, _LevelReader()).read(msg)
                self.last += 1
                self.lines.append({"id": self.last, "t": now, "src": src, "lvl": level,
                                   "msg": msg.removeprefix(SERVER_PREFIX)})

    # ------------------------------------------------------------------ reading
    def _page(self, after, limit, instance):
        """(reset, dropped, lines, last) with lines oldest first, the shared core of both endpoints."""
        after = None if after is None else max(0, int(after))
        limit = max(0, min(int(limit), 500))
        with self.lock:
            reset = ((instance is not None and instance != self.instance_id)
                     or (after is not None and after > self.last))
            if reset:
                after = None
            dropped = after is not None and bool(self.lines) and after < self.lines[0]["id"] - 1
            lines = list(self.lines)
            lines = lines[-limit:] if after is None else [x for x in lines if x["id"] > after][:limit]
            return reset, dropped, lines, self.last

    def since(self, after: int = 0, limit: int = 200, instance: str | None = None) -> dict:
        """The polled JSON endpoint's answer: lines past `after`, oldest first, plus the *next* id.

        `next` is `last + 1`, the cursor the existing `/api/logs` client expects; the SSE endpoint uses
        `snapshot()`, whose `next` is the last line's own id. A caller that kept `instance` from another
        run gets `reset: True`, and `dropped: True` means the ring overflowed between two polls.
        """
        reset, dropped, lines, last = self._page(after, limit, instance)
        fresh = [_json_line(x) for x in lines]
        return {"lines": fresh, "next": last + 1, "last": last,
                "warnings": sum(1 for x in fresh if x["lvl"] in (WARN, ERR)),
                "reset": reset, "dropped": dropped, "instance_id": self.instance_id}

    def snapshot(self, after: int | None, limit: int, instance: str | None = None) -> dict:
        """The SSE endpoint's answer: page forward without skipping; `next` is the last line's id (a cursor)."""
        reset, dropped, lines, last = self._page(after, limit, instance)
        return {"lines": [_json_line(x) for x in lines], "last": last,
                "next": lines[-1]["id"] if lines else last,
                "instance_id": self.instance_id, "reset": reset, "dropped": dropped}


class TeeStream:
    """Wraps sys.stdout/stderr: passes everything through and adds each complete line to the buffer as `src`."""

    def __init__(self, stream, buffer: LogBuffer, src: str):
        self._stream, self._buffer, self._src = stream, buffer, src
        self._partial = ""
        self._lock = threading.Lock()

    def write(self, text):
        n = self._stream.write(text)
        if isinstance(text, str):
            with self._lock:
                self._partial += text
                *done, self._partial = self._partial.split("\n")
            for line in done:
                self._buffer.add(self._src, line)
        return n

    def flush(self):
        with self._lock:
            if self._partial:
                self._stream.write(self._partial)
                self._partial = ""
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def tail_file(buffer: LogBuffer, path: str, src: str = "eng", poll_s: float = 0.25, on_line=None,
              skip=None) -> None:
    """Follow a file from its end, adding complete lines to the buffer; waits for a missing file and rereads
    a shrunk one from the start."""
    try:
        pos = os.path.getsize(path)
    except OSError:
        pos = 0
    partial = b""
    while True:
        try:
            size = os.path.getsize(path)
            if size < pos:
                pos, partial = 0, b""
            if size > pos:
                with open(path, "rb") as f:
                    f.seek(pos)
                    data = f.read(min(size - pos, 1 << 20))
                line_end = pos - len(partial)
                pos += len(data)
                *done, partial = (partial + data).split(b"\n")
                for line in done:
                    line_end += len(line) + 1
                    text = line.rstrip(b"\r").decode("utf-8", "replace")
                    if skip is not None and skip(text):
                        continue
                    buffer.add(src, text)
                    if on_line is not None:
                        on_line(text, line_end)
                continue
        except OSError:
            pass
        time.sleep(poll_s)


def stream_logs(handler, buf: LogBuffer, *, check_auth=None) -> None:
    """Serve `GET /api/logs/stream`: SSE frames of `buf.snapshot()`, with a heartbeat and bounded clients.

    The caller owns authentication: pass `check_auth`, a callable that answers True or writes its own 401.
    Without one the stream is open, so only mount this where the request has already been authorized.
    `handler._json` and `handler._sse` are the server handler's own methods, as in `serve/server.py`.
    """
    if check_auth is not None and not check_auth():
        return
    query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    try:
        after = int(query["after"][0]) if "after" in query else None
        limit = int(query.get("limit", ["300" if after is None else "500"])[0])
        if (after is not None and after < 0) or not 1 <= limit <= 500:
            raise ValueError()
    except (ValueError, TypeError):
        handler._json(400, {"error": {"message": "after must be non-negative; limit must be 1..500"}})
        return
    if not buf.clients.acquire(blocking=False):
        handler._json(503, {"error": {"message": f"Too many log streams (maximum {MAX_CLIENTS})"}})
        return
    got_timeout = False
    try:
        timeout = handler.connection.gettimeout()
        got_timeout = True
        handler.connection.settimeout(5)
        handler._sse()
        handler.close_connection = True
        instance = query.get("instance", [None])[0]
        stop = getattr(getattr(handler, "server", None), "log_stop", None)
        initial, heartbeat = True, time.monotonic()
        while stop is None or not stop.is_set():
            data = buf.snapshot(after, limit, instance)
            if initial or data["lines"] or data["reset"]:
                handler.wfile.write(b"event: logs\ndata: "
                                    + json.dumps(data, ensure_ascii=False).encode() + b"\n\n")
                handler.wfile.flush()
                after, instance = data["next"], data["instance_id"]
                initial, heartbeat = False, time.monotonic()
            elif time.monotonic() - heartbeat >= 10:
                handler.wfile.write(b": heartbeat\n\n")
                handler.wfile.flush()
                heartbeat = time.monotonic()
            if stop is not None:
                stop.wait(.2)
            else:
                time.sleep(.2)
    except OSError:
        pass                                              # the client closed the connection
    finally:
        try:
            if got_timeout:
                handler.connection.settimeout(timeout)
        except OSError:
            pass
        finally:
            buf.clients.release()
