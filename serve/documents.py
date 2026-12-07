"""Documents and images read from request bytes, a URL or a local path.

Two jobs live here, because a document's pages and an image source need the same guard rails:

- **Document parsing.** `is_document`, `has_document` and `expand_documents` turn the `document` /
  `file` / `input_file` parts of the three chat APIs into text and image items. `parse_uploaded_document`
  is the entry point for the web chat's attachment endpoint: bytes in, `{filename, mime, text, pages,
  images}` out. A PDF gives its text layer page by page and, for a sparse or scanned page, its main
  embedded image. Office OpenXML is read with `zipfile` and `ElementTree` under zip-bomb guards. Plain
  text, code, JSON, YAML, CSV and log files give their text. A PDF needs the optional `pypdf` package;
  without it the other formats still work and the error says what to install.
- **Image sources.** `ImageSources` is one request's policy: a remote request may name `data:` URLs and
  the hosts and directories the operator allowed. `load_image` reads exactly one image under that policy,
  with a byte cap, a deadline and a pinned connection so a name cannot resolve to another address between
  the check and the fetch. A caller that passes no policy gets the strict one: no local file, no URL.

Parsing the same bytes again is a cache hit (SHA-256, 32 entries), so a document resent on every turn
renders the same prompt and costs no second parse. `Semaphore(2)` bounds concurrent PDF work.
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import errno
import hashlib
import http.client
import io
import ipaddress
import logging
import ntpath
import os
import posixpath
import queue
import re
import socket
import ssl
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from xml.etree import ElementTree

# ------------------------------------------------------------------------------------------------ limits
MAX_DOCUMENT_BYTES = 64 << 20       # one document's bytes after base64
MAX_PAGES = 600                     # pages read from one PDF
MIN_SCAN_PIXELS = 64 * 64           # a smaller image on a page without text is decoration, not the page
SPARSE_TEXT = 200                   # a page with less text is read with its main image too (a stamped scan, a slide)
MIN_PICTURE_PIXELS = 512 * 512      # the main image of a page that has some text must be this large
_CACHE_ENTRIES = 32

MAX_PART_BYTES = 64 << 20           # one XML part of an Office file, unpacked
MAX_OFFICE_BYTES = 64 << 20         # all XML parts read from one Office file together, unpacked
MAX_OFFICE_ENTRIES = 10000          # archive entries allowed in one Office zip file
MAX_OFFICE_PARTS = 1000             # XML parts read from one Office file (guards repeated refs)

IMAGE_MAX_BYTES = 32 << 20          # one image's bytes, from any source
IMAGE_READ_S = 60.0                 # one source's whole read, name lookup and connect included
USER_AGENT = "4gbvramstrata-local"

DOCUMENT_PARTS = ("document", "file", "input_file")
_OFFICE_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word (.docx)",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint (.pptx)",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel (.xlsx)",
}
_TEXT_TYPES = ("application/json", "application/xml", "application/x-yaml", "application/yaml",
               "application/csv", "application/javascript", "application/x-sh", "application/toml")
_TEXT_EXTS = frozenset({
    "txt", "text", "md", "markdown", "rst", "tex", "py", "pyi", "ipynb", "js", "mjs", "cjs", "ts", "tsx",
    "jsx", "vue", "svelte", "json", "jsonl", "ndjson", "csv", "tsv", "log", "yaml", "yml", "toml", "ini",
    "cfg", "conf", "env", "xml", "html", "htm", "css", "scss", "less", "c", "cc", "cpp", "cxx", "h", "hh",
    "hpp", "hxx", "cu", "cuh", "rs", "go", "java", "kt", "kts", "swift", "rb", "php", "pl", "lua", "r",
    "jl", "scala", "sql", "sh", "bash", "zsh", "fish", "ps1", "psm1", "bat", "cmd", "diff", "patch",
    "gradle", "cmake", "mk", "proto", "graphql", "dockerfile", "gitignore",
})
_TEXT_NAMES = frozenset({"dockerfile", "makefile", "cmakelists.txt", "readme", "license", "notice"})

_cache: OrderedDict[str, tuple] = OrderedDict()
_cache_lock = threading.Lock()
_request = threading.local()                # the image-source policy of the request this thread serves
_parses = threading.Semaphore(2)            # PDF parsing is bounded; it runs outside the request turn


class DocumentError(ValueError):
    """A document that cannot be read, with a message written for the client."""


def _is_text(media: str, name: str) -> bool:
    """Whether the bytes are read as UTF-8 text: by media type or by a name a code/log file usually has."""
    if media.startswith("text/") or media in _TEXT_TYPES:
        return True
    ext = posixpath.splitext(name.replace("\\", "/"))[1].lower().lstrip(".")
    return ext in _TEXT_EXTS or name.lower() in _TEXT_NAMES


# ====================================================================================== image sources
POLICY = "image source refused by server policy"
USAGE = "an image must be a data: URL, an http(s) URL or a local file path"
DATA_WORKS = "A data: URL always works."
WHY_REMOTE = {"peer": "this client is not on the server's machine",
              "no-peer": "the client's address is unknown",
              "forwarded": "the request came through a proxy",
              "headers": "the request's headers are malformed",
              "host": "the request's Host is not a loopback name",
              "origin": "the request came from a web page",
              "remote-only": "the server treats every client as remote (--image-remote-only)"}
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]+://")     # two letters at least: `c://x` is a drive
_ENTRY = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(?::([0-9]{1,5}))?")
_UNSAFE_URL = re.compile(r"[^\x21-\x7e]|\\")
_WS = {ord(c): None for c in " \t\r\n\f\v"}
# not `ipaddress`'s is_global and friends: their answers differ between Python releases
_V4_NOT_PUBLIC = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24",
    "192.0.2.0/24", "192.31.196.0/24", "192.52.193.0/24", "192.88.99.0/24", "192.168.0.0/16", "192.175.48.0/24",
    "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4"))
_V6_UNICAST = ipaddress.ip_network("2000::/3")          # everything else is special: mapped, link- and site-local, NAT64...
_V6_NOT_PUBLIC = tuple(ipaddress.ip_network(n) for n in (
    "2001::/23", "2001:db8::/32", "2002::/16", "2620:4f:8000::/48", "3fff::/20"))   # IETF, docs, 6to4, AS112, docs
_NT_RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                *(f"{d}{n}" for d in ("COM", "LPT") for n in (*"0123456789", "\u00b9", "\u00b2", "\u00b3"))}


@dataclass(frozen=True)
class ImageSources:
    """What one request may name. `url_hosts`: (host, port or None for the scheme's default). `dirs`: real paths.
    `remote_only`: no request counts as local. `local`, `why` and `peer` come from the request's connection."""
    url_hosts: tuple[tuple[str, int | None], ...] = ()
    dirs: tuple[str, ...] = ()
    remote_only: bool = False
    local: bool = False
    why: str = "no-peer"
    peer: str = ""


class ImageRefused(ValueError):
    """A refused or failed source: the text is for the client, `log_line` for the operator."""

    def __init__(self, message: str, log_line: str):
        super().__init__(message)
        self.log_line = log_line


def shown(text) -> str:
    """Client-named text as one safe, short line: no line ends or terminal escapes get through."""
    return ascii(str(text)[:200])


def parse_url_host(text: str) -> tuple[str, int | None]:
    """A `--image-url-host` entry, HOST or HOST:PORT ([ADDR] for IPv6), as (host, port). No wildcards. ValueError."""
    m = _ENTRY.fullmatch(text.strip().lower())
    port = int(m.group(2)) if m and m.group(2) else None
    host = m.group(1) if m else ""
    if not host or host[0] == "." or host[-1] == "." or ".." in host or (port is not None and not 0 < port < 65536):
        raise ValueError(f"expected HOST or HOST:PORT, not {text!r}")
    if host.startswith("["):
        try:
            host = str(ipaddress.IPv6Address(host[1:-1]))
        except ValueError:
            raise ValueError(f"expected HOST or HOST:PORT, not {text!r}") from None
    return _canonical_host(host), port


def image_sources_of(hosts=(), dirs=(), remote_only: bool = False) -> ImageSources:
    """The operator's settings: `--image-url-host`, `--image-dir`, `--image-remote-only`. ValueError on a bad entry."""
    out = []
    for d in dirs:
        real = os.path.realpath(os.path.expanduser(d))
        if not os.path.isdir(real):
            raise ValueError(f"--image-dir {d}: not a directory")
        out.append(real)
    return ImageSources(url_hosts=tuple(dict.fromkeys(parse_url_host(h) for h in hosts)),
                        dirs=tuple(dict.fromkeys(out)), remote_only=remote_only)


def _canonical_host(host: str) -> str:
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host


def is_public_address(text: str) -> bool:
    """An address on the public internet, by this module's own tables, so the answer is the same on every Python."""
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    if ip.version == 4:
        return not any(ip in net for net in _V4_NOT_PUBLIC)
    return not ip.scope_id and ip in _V6_UNICAST and not any(ip in net for net in _V6_NOT_PUBLIC)


def _refused(allowed: ImageSources, what: str, detail: str = "") -> ImageRefused:
    why = WHY_REMOTE.get(allowed.why, WHY_REMOTE["no-peer"])
    return ImageRefused(f"{POLICY}: {why}, {what}. {DATA_WORKS}",
                        f"{POLICY}: peer={shown(allowed.peer)} why={allowed.why} {detail}".rstrip())


def _failed(allowed: ImageSources, message: str, detail: str = "") -> ImageRefused:
    return ImageRefused(message, f"{message}: peer={shown(allowed.peer)} {detail}".rstrip())


def _local_failed(allowed: ImageSources, message: str, source: str, reason: str = "") -> ImageRefused:
    """A local client's specific error: it names the source and the reason. The log, which other clients may read,
    does not."""
    said = f"{message} ({reason})" if reason else message
    return ImageRefused(f"{said}: {shown(source)}", f"{message}: peer={shown(allowed.peer)}")


def _url_host(source: str) -> str:
    """The host of a URL, for the log: never its credentials, path or query."""
    try:
        return shown(urllib.parse.urlsplit(source).hostname or "")
    except ValueError:
        return "''"


def _read_data(source: str) -> bytes:
    head, comma, payload = source.partition(",")
    if not comma:
        raise ValueError("a data: URL needs a comma before its payload")
    if ";base64" not in head.lower():
        raise ValueError("a data: URL must be base64")
    payload = payload.translate(_WS)                    # line-wrapped base64 is common
    if not payload:
        raise ValueError("a data: URL's payload is empty")
    if len(payload) > (IMAGE_MAX_BYTES + 2) // 3 * 4:   # checked before anything is decoded
        raise ValueError(f"the image is larger than {IMAGE_MAX_BYTES >> 20} MiB")
    try:
        return base64.b64decode(payload, validate=True)
    except ValueError:
        raise ValueError("a data: URL's payload is not valid base64") from None


def file_url_path(source: str, windows: bool = os.name == "nt", relative: bool = False,
                  decode: bool = True) -> str:
    """The path of a file: URL. `file://C:/x`, which harnesses build by joining strings, reads as the drive path.
    Anything else after `file://` is a host, a ValueError, unless `relative` reads it as a relative path."""
    rest = source[len("file:"):]
    if rest.startswith("//"):
        rest = rest[2:]
        drive = re.match(r"[A-Za-z]:[\\/]", rest)
        if rest[:10].lower() == "localhost/":
            rest = rest[9:]
        elif not rest.startswith("/") and not (windows and drive) and not relative:
            raise ValueError("a file: URL may not name another host")
    path = urllib.parse.unquote(rest) if decode else rest
    if windows and re.match(r"/[A-Za-z]:[\\/]", path):
        path = path[1:]
    return path


def windows_path_refused(path: str) -> bool:
    """Forms a remote request may not name on Windows: anything but a plain `C:\\...` path."""
    if not re.match(r"[A-Za-z]:[\\/]", path) or ntpath.splitdrive(path)[0][1:] != ":":
        return True
    for part in re.split(r"[\\/]", path[3:]):
        if part in ("", ".", ".."):
            continue
        if re.search(r'[:*?"<>|\x00-\x1f]', part) or part != part.rstrip(". "):
            return True
        if part.split(".")[0].rstrip(" ").upper() in _NT_RESERVED:
            return True
    return False


def _read_handle(fd: int, limit: int) -> bytes:
    """The bytes of an open regular file, at most the cap; the handle is closed. OverflowError past the cap, OSError
    for anything but a regular file."""
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        if info.st_size > limit:
            raise OverflowError
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as f:
        data = f.read(limit + 1)                        # also for a file that grew, or that reports no size
    if len(data) > limit:
        raise OverflowError
    return data


def _open_flags() -> int:
    # a FIFO's open would block without O_NONBLOCK; regular files ignore it
    return (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOINHERIT", 0))


def _read_local_file(source: str, allowed: ImageSources) -> bytes:
    path = source
    if source[:6].lower() == "file:/":
        # percent-decoded, as a URL is; a client that joined "file://" and a path means a `%` in a name literally
        path = file_url_path(source, relative=True)
        if "%" in source:
            literal = file_url_path(source, relative=True, decode=False)
            path = path if os.path.exists(path) or not os.path.exists(literal) else literal
    if not path:
        raise ValueError(USAGE)
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):     # before an open, which can have side effects on a device
            raise _local_failed(allowed, "the image path is not a regular file", path)
        return _read_handle(os.open(path, _open_flags()), IMAGE_MAX_BYTES)
    except FileNotFoundError:
        raise _local_failed(allowed, "the image file does not exist", path) from None
    except OverflowError:
        raise _local_failed(allowed, f"the image is larger than {IMAGE_MAX_BYTES >> 20} MiB", path) from None
    except OSError as e:
        raise _local_failed(allowed, "the image file could not be read", path, e.strerror or "error") from None


def _within(path: str, root: str) -> bool:
    path, root = os.path.normcase(path), os.path.normcase(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _open_under(root: str, real: str) -> int:
    """Open `real`, a path with no symlinks below `root`, so that a component swapped for a symlink after the check
    is refused. Fd-relative where the platform has it."""
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"):
        parts = [p for p in os.path.relpath(real, root).split(os.sep) if p != "."]
        through = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_CLOEXEC
        walk = through | os.O_NOFOLLOW
        at = os.open(root, through)
        try:
            for part in parts[:-1]:
                below = os.open(part, walk, dir_fd=at)
                os.close(at)
                at = below
            return os.open(parts[-1], _open_flags() | os.O_NOFOLLOW, dir_fd=at)
        finally:
            os.close(at)
    fd = os.open(real, _open_flags())
    try:
        if os.path.samestat(os.fstat(fd), os.stat(real)) and _within(os.path.realpath(real), root):
            return fd
    except OSError:
        pass
    os.close(fd)
    raise PermissionError(13, "the path changed while it was opened")


def _read_allowed_file(source: str, allowed: ImageSources, windows: bool = os.name == "nt") -> bytes:
    """A file a remote request names: it must resolve under an `--image-dir`. Every refusal reads the same, whether
    the file exists or not, and nothing outside the directories is opened."""
    refused = _refused(allowed, "and the path is not a file under the directories allowed with --image-dir"
                       if allowed.dirs else "so a file path needs --image-dir on the server", "kind=path")
    if not allowed.dirs:
        raise refused
    try:
        path = file_url_path(source, windows) if source[:6].lower() == "file:/" else source
        if "\x00" in path or not os.path.isabs(path) or (windows and windows_path_refused(path)):
            raise refused
        real = os.path.realpath(path)
        root = next((r for r in allowed.dirs if _within(real, r)), None)
        if root is None or real == root:
            raise refused
        return _read_handle(_open_under(root, real), IMAGE_MAX_BYTES)
    except OverflowError:
        raise _failed(allowed, f"the image is larger than {IMAGE_MAX_BYTES >> 20} MiB", "kind=path") from None
    except (OSError, ValueError) as e:
        if e is refused:
            raise
        raise refused from None


class _Watch:
    """The connections of one read. `close` ends them, also from another thread, so a read blocked on one returns.
    A duplicate of each socket does it: wrapping a socket in TLS takes the original's descriptor away."""

    def __init__(self):
        self.lock, self.socks, self.closed = threading.Lock(), [], False

    def add(self, sock: socket.socket) -> None:
        dup = sock.dup()
        with self.lock:
            if not self.closed:
                self.socks.append(dup)
                return
        self._end(dup)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            socks, self.socks = self.socks, []
        for sock in socks:
            self._end(sock)

    @staticmethod
    def _end(sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        sock.close()


class _Watched:
    """A urllib HTTP handler whose connections join a _Watch from the moment they exist."""
    watch: _Watch

    def do_open(self, http_class, req, **kw):
        def make(host, **args):
            conn = http_class(host, **args)
            create = conn._create_connection

            def watched(*a, **k):
                sock = create(*a, **k)
                self.watch.add(sock)
                return sock
            conn._create_connection = watched
            return conn
        return super().do_open(make, req, **kw)


class _WatchedHTTP(_Watched, urllib.request.HTTPHandler):
    pass


class _WatchedHTTPS(_Watched, urllib.request.HTTPSHandler):
    pass


def _read_response(r, limit: int) -> bytes:
    """The response's bytes up to the cap. At the deadline `_bounded` ends the connection, which ends this loop."""
    parts, total = [], 0
    while True:
        piece = r.read1(1 << 16)
        if not piece:
            if getattr(r, "length", None):              # read1 does not report a body cut short
                raise http.client.IncompleteRead(b"", r.length)
            return b"".join(parts)
        total += len(piece)
        if total > limit:
            raise OverflowError
        parts.append(piece)


def _read_local_url(source: str, allowed: ImageSources, watch: _Watch) -> bytes:
    req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
    handlers = _WatchedHTTP(), _WatchedHTTPS()
    for handler in handlers:
        handler.watch = watch
    try:
        with urllib.request.build_opener(*handlers).open(req, timeout=IMAGE_READ_S) as r:
            return _read_response(r, IMAGE_MAX_BYTES)
    except OverflowError:
        raise _local_failed(allowed, f"the image is larger than {IMAGE_MAX_BYTES >> 20} MiB", source) from None
    except urllib.error.HTTPError as e:
        e.close()
        raise _local_failed(allowed, f"the image URL answered HTTP {e.code}", source) from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        reason = getattr(e, "reason", None) or e
        raise _local_failed(allowed, "the image URL could not be read", source, shown(reason)) from None


def _resolve(host: str, port: int) -> list[str]:
    """The name's addresses, each once, in the resolver's order."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(info[4][0] for info in infos))


def _connect(ip: str, port: int, timeout: float) -> socket.socket:
    """A TCP connection to exactly this address; no name lookup happens here."""
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect((ip, port))
        return sock
    except BaseException:
        sock.close()
        raise


def _tls_context() -> ssl.SSLContext:
    return ssl.create_default_context()


class _PinnedConnection(http.client.HTTPConnection):
    """Connects to the addresses that were checked, all of them within the timeout. The Host header and the TLS name
    and certificate check stay on the original host."""

    def __init__(self, host: str, port: int, addresses: list[str], tls: ssl.SSLContext | None, timeout: float,
                 watch: _Watch):
        super().__init__(host, port=port, timeout=timeout)
        self.addresses, self.tls, self.watch = addresses, tls, watch

    def connect(self):
        last = OSError("no address")
        deadline = time.monotonic() + self.timeout
        for ip in self.addresses:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("the connect timed out")
            try:
                sock = _connect(ip, self.port, left)
                break
            except OSError as e:
                last = e
        else:
            raise last
        try:
            self.watch.add(sock)
            self.sock = self.tls.wrap_socket(sock, server_hostname=self.host) if self.tls else sock
        except BaseException:
            sock.close()
            raise


class _PinnedHandler(urllib.request.AbstractHTTPHandler):
    def __init__(self, host: str, port: int, addresses: list[str], watch: _Watch):
        super().__init__()
        self.target = (host, port, addresses, watch)

    def _pinned(self, req, tls):
        host, port, addresses, watch = self.target
        return self.do_open(lambda _, timeout: _PinnedConnection(host, port, addresses, tls, timeout, watch), req)

    def http_open(self, req):
        return self._pinned(req, None)

    def https_open(self, req):
        return self._pinned(req, _tls_context())

    http_request = urllib.request.AbstractHTTPHandler.do_request_
    https_request = urllib.request.AbstractHTTPHandler.do_request_


def _read_allowed_url(source: str, allowed: ImageSources, watch: _Watch) -> bytes:
    """A URL a remote request names: exactly an allowed host and port. A name must resolve to public addresses only,
    and the connection goes to those; an IP literal the operator named is taken as written. No proxy, no redirect."""
    refused = _refused(allowed, "and the URL's host and port are not among those allowed with --image-url-host"
                       if allowed.url_hosts else "so an http(s) URL needs --image-url-host HOST on the server",
                       f"kind=url host={_url_host(source)}")
    if _UNSAFE_URL.search(source):
        raise refused
    try:
        parts = urllib.parse.urlsplit(source)
        host, port = _canonical_host((parts.hostname or "").lower()), parts.port
    except ValueError:
        raise refused from None
    if parts.username is not None or parts.password is not None or not host:
        raise refused
    default = 443 if parts.scheme == "https" else 80
    if not any(h == host and (p or default) == (port or default) for h, p in allowed.url_hosts):
        raise refused
    port = port or default
    fetch_failed = _failed(allowed, "the image URL could not be fetched", f"host={shown(host)}")
    if is_ip(host):
        addresses = [host]
    else:
        try:
            addresses = _resolve(host, port)
        except (OSError, UnicodeError) as e:
            fetch_failed.log_line += f" reason={shown(e)}"
            raise fetch_failed from None
        if not addresses or not all(is_public_address(a) for a in addresses):
            raise ImageRefused(f"{POLICY}: the allowed host {shown(host)} resolves to a non-public address; name the "
                               f"address itself in --image-url-host to allow it. {DATA_WORKS}",
                               f"{POLICY}: peer={shown(allowed.peer)} host={shown(host)} non-public")
    opener = urllib.request.OpenerDirector()            # no proxy, redirect, ftp or file handler
    for handler in (_PinnedHandler(host, port, addresses, watch), urllib.request.HTTPDefaultErrorHandler(),
                    urllib.request.HTTPErrorProcessor()):
        opener.add_handler(handler)
    req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(req, timeout=IMAGE_READ_S) as r:
            return _read_response(r, IMAGE_MAX_BYTES)
    except OverflowError:
        raise _failed(allowed, f"the image is larger than {IMAGE_MAX_BYTES >> 20} MiB",
                      f"host={shown(host)}") from None
    except urllib.error.HTTPError as e:                 # with no redirect handler, every 3xx lands here too
        e.close()
        if 300 <= e.code < 400:
            raise ImageRefused(
                f"{POLICY}: the image URL redirected, and redirects are not followed for this client; "
                f"name the final URL's host with --image-url-host on the server. {DATA_WORKS}",
                f"{POLICY}: peer={shown(allowed.peer)} redirect={e.code} host={shown(host)}") from None
        raise _failed(allowed, f"the image URL answered HTTP {e.code}", f"host={shown(host)}") from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        fetch_failed.log_line += f" reason={shown(e)}"
        raise fetch_failed from None


def is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


_IMAGE_READ_SEM = threading.Semaphore(8)      # a page of images must not open 200 sockets at once


def _bounded(read, allowed: ImageSources, source: str) -> bytes:
    """`read(watch)` with a deadline, whatever blocks it. A slow host's connection is ended at the deadline."""
    done: queue.Queue = queue.Queue(1)
    watch = _Watch()

    def run():
        try:
            done.put((read(watch), None))
        except BaseException as e:  # noqa: BLE001 - raised again on the request's thread
            done.put((None, e))
        finally:
            watch.close()
            _IMAGE_READ_SEM.release()

    if not _IMAGE_READ_SEM.acquire(timeout=IMAGE_READ_S):
        watch.close()
        raise _failed(allowed, "too many concurrent image downloads")
    try:
        threading.Thread(target=run, daemon=True, name="image-read").start()
    except BaseException:                       # the slot never reached run(), so release it here
        watch.close()
        _IMAGE_READ_SEM.release()
        raise
    try:
        data, error = done.get(timeout=IMAGE_READ_S)
    except queue.Empty:
        watch.close()
        message = f"the image source did not answer within {IMAGE_READ_S:.0f} s"
        raise ImageRefused(message if not allowed.local else f"{message}: {shown(source)}",
                           f"{message}: peer={shown(allowed.peer)}") from None
    if error is not None:
        raise error
    return data


def load_image(source, allowed: ImageSources | None = None) -> bytes:
    """One image's bytes under the policy; no policy is the remote one with nothing allowed."""
    allowed = allowed or ImageSources()
    if not isinstance(source, str) or not source:
        raise ValueError(USAGE)
    low = source[:32].lower()
    if low.startswith("data:"):
        return _read_data(source)
    if low.startswith(("http://", "https://")):
        fetch = _read_local_url if allowed.local else _read_allowed_url
        return _bounded(lambda watch: fetch(source, allowed, watch), allowed, source)
    if _SCHEME.match(low) and not low.startswith("file://"):
        raise ValueError(USAGE)
    if allowed.local:
        return _bounded(lambda watch: _read_local_file(source, allowed), allowed, source)
    return _bounded(lambda watch: _read_allowed_file(source, allowed), allowed, source)


# ====================================================================================== document parts
def is_document(part) -> bool:
    return isinstance(part, dict) and part.get("type") in DOCUMENT_PARTS


def has_document(content) -> bool:
    return isinstance(content, list) and any(is_document(p) for p in content)


def expand_documents(content: list) -> list:
    """`content` with each document part replaced by its text and image items, in place. A document beside other
    parts is set off from them by blank lines, so a tool result's caption and the document text stay apart."""
    out = []
    for k, part in enumerate(content):
        if not is_document(part):
            out.append(part)
            continue
        items = [dict(i) for i in _document_items(part)]
        if items and items[0]["type"] == "text" and k > 0:
            items[0]["text"] = "\n\n" + items[0]["text"]
        if items and items[-1]["type"] == "text" and k < len(content) - 1:
            items[-1]["text"] += "\n\n"
        out.extend(items)
    return out


@contextlib.contextmanager
def document_sources(allowed: ImageSources):
    """While a request is turned into messages: a document named by URL or path is read under `allowed`, the policy
    its images get. Outside one, every such document is refused."""
    _request.allowed = allowed
    try:
        yield
    finally:
        _request.allowed = None


def _fetch(source: str, name: str) -> bytes:
    try:
        return load_image(source, getattr(_request, "allowed", None) or ImageSources())
    except ImageRefused as e:
        print(f"[server] error: document {_quoted(name)}: {e.log_line}", flush=True)
        raise DocumentError(f"document {name!r}: {e}") from None
    except ValueError as e:
        raise DocumentError(f"document {name!r}: {e}") from None


def _given(value) -> str:
    return value if isinstance(value, str) else ""


def _url_name(source: str) -> str:
    """The file name a URL or a path ends in (either separator)."""
    path = source
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]+://", source):
        try:
            parts = urllib.parse.urlsplit(source)
            path = urllib.parse.unquote(parts.path or (parts.netloc if parts.scheme.lower() == "file" else ""))
        except ValueError:
            path = ""
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1] or "document"


def _document_items(part: dict) -> tuple:
    kind = part["type"]
    if kind == "document":                                   # Anthropic Messages
        return _anthropic(part)
    spec = part.get("file") if kind == "file" else part      # Chat Completions nests the fields under "file"
    if not isinstance(spec, dict):
        raise DocumentError(f"a {kind} part needs a \"file\" object with file_data")
    name = _given(spec.get("filename")) or "document"
    if spec.get("file_data"):
        media, data = _data_url(spec["file_data"], kind)
        return _read(data, media, name, None, spec.get("pages"))
    if spec.get("file_id"):
        raise DocumentError(f"{kind}: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                            "as file_data (a data: URL)")
    if isinstance(spec.get("file_url"), str) and spec["file_url"]:
        name = _given(spec.get("filename")) or _url_name(spec["file_url"])
        return _read(_fetch(spec["file_url"], name), "", name, None, spec.get("pages"))
    raise DocumentError(f"a {kind} part needs file_data (a data: URL with the file's bytes) or file_url")


def _anthropic(part: dict) -> tuple:
    src = part.get("source")
    if not isinstance(src, dict):
        raise DocumentError("a document block needs a source object")
    name = _given(part.get("title")) or "document"
    context = part.get("context") if isinstance(part.get("context"), str) else None
    kind = src.get("type")
    if kind == "base64":
        media = src.get("media_type")
        if media is not None and not isinstance(media, str):
            raise DocumentError("a document's source.media_type must be a string")
        return _read(_b64(src.get("data"), "document source.data"), media or "", name, context,
                     part.get("pages"))
    if kind == "text":
        if not isinstance(src.get("data"), str):
            raise DocumentError("a text document's source.data must be a string")
        return (_text_item(_wrap(name, None, context, _clean(src["data"]))),)
    if kind == "content":                                   # the client's own text and image blocks
        body = src.get("content")
        if isinstance(body, str):
            return (_text_item(_wrap(name, None, context, body)),)
        if not isinstance(body, list):
            raise DocumentError("a content document's source.content must be a string or a list of blocks")
        head, tail = _header(name, None, context), "\n</document>"
        items = [_text_item(head)]
        for block in body:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if text is not None and not isinstance(text, str):
                    raise DocumentError("a content document's text block must have a string text")
                items.append(_text_item(text or ""))
            elif isinstance(block, dict) and block.get("type") == "image":
                items.append(block)
            else:
                raise DocumentError("a content document holds text and image blocks only")
        items.append(_text_item(tail))
        return tuple(items)
    if kind == "file":
        raise DocumentError("document: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                            "as a base64 source")
    if kind == "url":
        if not isinstance(src.get("url"), str) or not src["url"]:
            raise DocumentError("a url document needs source.url")
        name = _given(part.get("title")) or _url_name(src["url"])
        return _read(_fetch(src["url"], name), "", name, context, part.get("pages"))
    raise DocumentError(f"document source type {kind!r} is not supported (base64, text and content are)")


def _data_url(value, kind: str) -> tuple[str, bytes]:
    """file_data as (media type, bytes): a data: URL, or bare base64 as some clients send it."""
    if not isinstance(value, str):
        raise DocumentError(f"{kind}: file_data must be a string")
    m = re.match(r"data:([^;,]*)(;[^,]*)?,", value, re.IGNORECASE)
    if not m:
        return "", _b64(value, f"{kind} file_data")
    body = value[m.end():]
    params = [p.strip().lower() for p in (m.group(2) or "").split(";") if p.strip()]
    if "base64" not in params:
        from urllib.parse import unquote_to_bytes
        raw = unquote_to_bytes(body)
        if len(raw) > MAX_DOCUMENT_BYTES:
            raise DocumentError(f"{kind} file_data: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
        return m.group(1), raw
    return m.group(1), _b64(body, f"{kind} file_data")


def _b64(value, what: str) -> bytes:
    if not isinstance(value, str):
        raise DocumentError(f"{what} must be a base64 string")
    if len(value) > MAX_DOCUMENT_BYTES * 4 // 3 + 4:
        raise DocumentError(f"{what}: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise DocumentError(f"{what} is not valid base64") from None


def _read(data: bytes, media: str, name: str, context: str | None, want=None) -> tuple:
    """A document's items; `want` (a 4gbVramStrata extension: "1-5,8") names the PDF pages, None all of them."""
    if not isinstance(media, str):
        raise DocumentError(f"document {name!r}: media_type must be a string")
    media = media.split(";")[0].strip().lower()
    pdf = data[:1024].lstrip().startswith(b"%PDF-")
    if media == "application/pdf" or (pdf and media in ("", "application/octet-stream")):
        if not pdf:
            raise DocumentError(f"document {name!r} is not a PDF (it does not start with %PDF-)")
        pages, read, items = _pdf_items(data, name, want)
        return _framed(name, pages, read, context, items)
    if want is not None:
        raise DocumentError(f"document {name!r}: pages are named in PDF documents only")
    office = _office_kind(data) if media in _OFFICE_TYPES or media in ("", "application/octet-stream") else None
    if office:
        body, count = _read_office(data, name, office)
        return (_text_item(_wrap(name, None, context, body, count)),)
    if media in _OFFICE_TYPES:
        raise DocumentError(f"document {name!r} is not a {_OFFICE_TYPES[media]} file")
    if _is_text(media, name) or media in ("", "application/octet-stream"):
        text = _decode_text(data, name)
        return (_text_item(_wrap(name, None, context, _clean(text))),)
    raise DocumentError(f"document {name!r}: media type {media!r} is not read (PDF, Word, PowerPoint, Excel and "
                        "text documents are)")


def _decode_text(data: bytes, name: str) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentError(f"document {name!r} is not UTF-8 text") from None


def _pdf_items(data: bytes, name: str, want) -> tuple:
    """(pages, the pages read as named or None for all, items), through the SHA-256 cache and the parse semaphore."""
    key = f"pdf:{hashlib.sha256(data).hexdigest()}:{want!r}"
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
    if hit is None:
        with _parses:
            hit = _read_pdf(data, name, want)
        with _cache_lock:
            _cache[key] = hit
            while len(_cache) > _CACHE_ENTRIES:
                _cache.popitem(last=False)
    return hit


def _read_pdf(data: bytes, name: str, want) -> tuple[int, str | None, tuple]:
    """(pages, the pages read as named or None for all, items) for a PDF: a text item per run of text pages and an
    image item per page read as its image. Items carry page text only; _framed adds the frame."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise DocumentError("PDF extraction requires the optional 'pypdf' package "
                            "(pip install pypdf); plain text, code and Office files do not need it") from None
    logging.getLogger("pypdf").setLevel(logging.ERROR)     # damaged-but-readable files warn on every object
    t0 = time.monotonic()
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"document {name!r} is a password-protected PDF")
        n = len(reader.pages)
    except DocumentError:
        raise
    except Exception as e:  # noqa: BLE001  pypdf raises many kinds on a damaged file
        raise DocumentError(f"document {name!r} could not be read as a PDF: {e}") from None
    chosen, read = _page_list(want, n, name)
    if len(chosen) > MAX_PAGES:
        raise DocumentError(f"document {name!r}: {len(chosen)} pages; at most {MAX_PAGES} are read per document "
                            "(name the ones to read with \"pages\")")
    items, text, scans, chars = [], [], 0, 0
    for k in chosen:
        try:
            page = reader.pages[k]
            body = _clean(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001
            raise DocumentError(f"document {name!r}: page {k + 1} could not be read: {e}") from None
        chars += len(body)
        image = None if len(body) >= SPARSE_TEXT else _scan_of(page, MIN_PICTURE_PIXELS if body else MIN_SCAN_PIXELS)
        if image is None:
            text.append(f"[page {k + 1}]\n{body}\n" if body else f"[page {k + 1}: no text]\n")
            continue
        scans += 1
        text.append(f"[page {k + 1}, with its image]\n{body}\n" if body else f"[page {k + 1}: scanned, as an image]\n")
        items.append(_text_item("\n".join(text)))
        items.append({"type": "image_url", "image_url": image})
        text = []
    if text:
        items.append(_text_item("\n".join(text)))
    print(f"[server] document: {_quoted(name)} {n} pages" + (f", read {read}" if read else "") +
          f", {scans} as images, {chars} chars of text, {time.monotonic() - t0:.2f}s", flush=True)
    return n, read, tuple(items)


def _page_list(want, n: int, name: str) -> tuple[list[int], str | None]:
    """The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based
    ranges as text; None names every page."""
    if want is None:
        return list(range(n)), None
    if isinstance(want, int) and not isinstance(want, bool):
        want = str(want)
    usage = f"document {name!r}: pages must name pages and ranges such as \"1-5,8\", not {want!r}"
    if not isinstance(want, str) or not want.strip():
        raise DocumentError(usage)
    chosen = set()
    for piece in want.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", piece)
        if not m:
            raise DocumentError(usage)
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        if first < 1 or last < first:
            raise DocumentError(usage)
        if last > n:
            raise DocumentError(f"document {name!r}: page {last} is past its end ({n} pages)")
        chosen.update(range(first - 1, last))
    pages = sorted(chosen)
    runs, start = [], pages[0]
    for a, b in zip(pages, pages[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start + 1}" if start == a else f"{start + 1}-{a + 1}")
            start = b
    return pages, ",".join(runs)


def _scan_of(page, min_pixels: int) -> str | None:
    """The largest embedded image of a page as a data: URL, or None when it has fewer than `min_pixels`."""
    try:
        images = list(page.images)
    except Exception:  # noqa: BLE001  an image filter pypdf cannot decode
        return None
    best, size = None, 0
    for img in images:
        try:
            pil = img.image
        except Exception:  # noqa: BLE001
            continue
        if pil is None:
            continue
        pixels = pil.width * pil.height
        if pixels > size:
            best, size = (img, pil), pixels
    if best is None or size < min_pixels:
        return None
    img, pil = best
    if (pil.format or "").upper() == "JPEG" and img.data[:2] == b"\xff\xd8":
        raw, media = img.data, "image/jpeg"           # the scan's own bytes, not a second encoding
    else:
        out = io.BytesIO()
        if pil.mode not in ("RGB", "L", "RGBA", "LA"):
            pil = pil.convert("RGB")
        pil.save(out, format="PNG")
        raw, media = out.getvalue(), "image/png"
    return f"data:{media};base64,{base64.b64encode(raw).decode()}"


# ====================================================================================== Office files
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _office_kind(data: bytes) -> str | None:
    if not data.startswith(b"PK\x03\x04"):
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if len(infos) > MAX_OFFICE_ENTRIES:
                raise DocumentError(f"an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})")
            names = {i.filename for i in infos}
    except (zipfile.BadZipFile, ValueError) as e:
        if isinstance(e, DocumentError):
            raise
        return None
    for part, kind in (("word/document.xml", "docx"), ("ppt/presentation.xml", "pptx"),
                       ("xl/workbook.xml", "xlsx")):
        if part in names:
            return kind
    return None


def _read_office(data: bytes, name: str, kind: str) -> tuple[str, str]:
    """(text, the frame's count attribute) of a Word, PowerPoint or Excel file."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if len(infos) > MAX_OFFICE_ENTRIES:
                raise DocumentError(f"document {name!r}: too many entries in the {kind} archive "
                                    f"(limit {MAX_OFFICE_ENTRIES})")
            names = {i.filename for i in infos}
            state = [0, 0]   # [cumulative unpacked bytes read, XML parts read]
            part = lambda path: _xml(z, path, state)   # noqa: E731
            if kind == "docx":
                return _docx(part("word/document.xml")), ""
            if kind == "pptx":
                slides = _targets(part, "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels", "ppt/",
                                  f"{_PR}Relationship", "sldIdLst")
                body = "\n\n".join(f"[slide {k}]\n" + _paragraphs(part(path), f"{_A}p", f"{_A}t")
                                   for k, (_, path) in enumerate(slides, 1))
                return body, f'slides="{len(slides)}"'
            sheets = _targets(part, "xl/workbook.xml", "xl/_rels/workbook.xml.rels", "xl/",
                              f"{_PR}Relationship", "sheets")
            shared = [_text_of_node(si, f"{_S}t") for si in part("xl/sharedStrings.xml").iter(f"{_S}si")] \
                if "xl/sharedStrings.xml" in names else []
            body = "\n\n".join(f"[sheet {title}]\n" + _sheet(part(path), shared) for title, path in sheets)
            return body, f'sheets="{len(sheets)}"'
    except DocumentError:
        raise
    except Exception as e:  # noqa: BLE001  a damaged archive or XML part
        raise DocumentError(f"document {name!r} could not be read as a {kind} file: {e}") from None


def _xml(z: zipfile.ZipFile, path: str, state: list[int] | None = None):
    if state is not None:
        state[1] += 1
        if state[1] > MAX_OFFICE_PARTS:
            raise DocumentError(f"an Office file has more than {MAX_OFFICE_PARTS} XML parts")
    info = z.getinfo(path)
    if info.file_size > MAX_PART_BYTES:
        raise DocumentError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    remaining = MAX_OFFICE_BYTES - state[0] if state is not None else MAX_PART_BYTES
    if info.file_size > remaining:
        raise DocumentError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    cap = min(MAX_PART_BYTES, remaining)
    with z.open(info) as f:
        raw = f.read(cap + 1)
    if len(raw) > MAX_PART_BYTES:
        raise DocumentError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    if len(raw) > remaining:
        raise DocumentError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    if state is not None:
        state[0] += len(raw)
    return ElementTree.fromstring(raw)


def _resolve_ooxml_target(base: str, target: str) -> str:
    """Resolve an OOXML relationship Target against `base` (handling ./, ../, leading /, and backslashes)."""
    target = target.replace("\\", "/")
    raw = target.lstrip("/") if target.startswith("/") else base + target
    norm = posixpath.normpath(raw).lstrip("/")
    if norm in ("", ".", "..") or norm.startswith("../"):
        return ""
    return norm


def _targets(part, main: str, rels: str, base: str, rel_tag: str, list_tag: str) -> list[tuple[str, str]]:
    """(name, part path) of the slides or sheets `main` lists, in its order, through its relationships."""
    links = {r.get("Id"): r.get("Target", "") for r in part(rels).iter(rel_tag)
             if (r.get("TargetMode") or "").lower() != "external"}
    out = []
    for node in next((n for n in part(main).iter() if n.tag.endswith("}" + list_tag)), ElementTree.Element("x")):
        target = links.get(node.get(f"{_R}id"), "")
        if target:
            resolved = _resolve_ooxml_target(base, target)
            if resolved:
                out.append((node.get("name") or "", resolved))
    return out


def _text_of_node(node, tag: str) -> str:
    return "".join(t.text or "" for t in node.iter(tag))


def _paragraphs(root, p_tag: str, t_tag: str) -> str:
    return "\n".join(line for line in (_text_of_node(p, t_tag) for p in root.iter(p_tag)) if line.strip())


def _docx(root) -> str:
    def para(p) -> str:
        out = []
        for node in p.iter():
            if node.tag == f"{_W}t":
                out.append(node.text or "")
            elif node.tag == f"{_W}tab":
                out.append("\t")
            elif node.tag in (f"{_W}br", f"{_W}cr"):
                out.append("\n")
        return "".join(out)

    body = root.find(f"{_W}body")
    lines = []
    for block in (body if body is not None else []):
        if block.tag == f"{_W}p":
            lines.append(para(block))
        elif block.tag == f"{_W}tbl":
            for row in block.iter(f"{_W}tr"):
                lines.append(" | ".join(" ".join(para(p) for p in cell.iter(f"{_W}p")).strip()
                                        for cell in row.iter(f"{_W}tc")))
    return _clean("\n".join(lines))


def _sheet(root, shared: list[str]) -> str:
    rows = []
    for row in root.iter(f"{_S}row"):
        cells = []
        for c in row.iter(f"{_S}c"):
            kind, v = c.get("t"), c.find(f"{_S}v")
            if kind == "s" and v is not None and (v.text or "").isdigit() and int(v.text) < len(shared):
                cells.append(shared[int(v.text)])
            elif kind == "inlineStr":
                cells.append(_text_of_node(c, f"{_S}t"))
            elif kind == "b" and v is not None:
                cells.append("TRUE" if v.text == "1" else "FALSE")
            else:
                cells.append((v.text or "") if v is not None else "")
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


# ====================================================================================== upload entry
def parse_uploaded_document(filename: str, mime: str, raw_bytes: bytes, *, pages: str = "") -> dict:
    """Parse an uploaded attachment into `{filename, mime, text, pages, images}`.

    `text` is the document's readable text (page markers for a PDF), `pages` the 1-based page ranges a PDF
    gave (empty for every other format), and `images` the embedded scans/pictures as `data:` URLs. A PDF
    needs `pypdf`; without it `DocumentError` says so and the other formats still parse. The 64 MiB cap,
    the 600-page limit and the `pages` selector ("1-5,8") are the same as for API document parts.
    """
    name = (filename or "").strip() or "document"
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise DocumentError("the document's bytes must be bytes")
    data = bytes(raw_bytes)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentError(f"document {name!r}: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
    if pages is None:
        want = None
    elif isinstance(pages, int) and not isinstance(pages, bool):
        want = str(pages)
    elif isinstance(pages, str):
        want = pages.strip() or None
    else:
        raise DocumentError(f"document {name!r}: pages must be a string such as \"1-5,8\"")
    media = (mime or "").split(";")[0].strip().lower() or _mime_for_name(name)
    items, count, read = _uploaded_items(data, media, name, want)
    text = _clean("\n".join(item["text"] for item in items if item.get("type") == "text"))
    images = []
    for item in items:
        if item.get("type") != "image_url":
            continue
        url = item.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        if isinstance(url, str) and url:
            images.append(url)
    span = read or ("" if not count else "1" if count == 1 else f"1-{count}")
    return {"filename": name, "mime": media or "text/plain", "text": text,
            "pages": span, "images": images}


def _mime_for_name(name: str) -> str:
    """A best-effort media type for an upload that names none, from its extension."""
    ext = posixpath.splitext(name.replace("\\", "/"))[1].lower().lstrip(".")
    if ext == "pdf":
        return "application/pdf"
    if ext == "docx":
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if ext == "pptx":
        return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    if ext == "xlsx":
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if ext in ("json", "jsonl", "ndjson"):
        return "application/json"
    if ext in ("yaml", "yml"):
        return "application/yaml"
    if ext in ("csv", "tsv"):
        return "text/csv"
    if ext in _TEXT_EXTS or name.lower() in _TEXT_NAMES:
        return "text/plain"
    return ""


def _uploaded_items(data: bytes, media: str, name: str, want) -> tuple[tuple, int, str | None]:
    """(items without a document frame, page count, pages read) for uploaded bytes."""
    pdf = data[:1024].lstrip().startswith(b"%PDF-")
    if media == "application/pdf" or (pdf and media in ("", "application/octet-stream")):
        if not pdf:
            raise DocumentError(f"document {name!r} is not a PDF (it does not start with %PDF-)")
        pages, read, items = _pdf_items(data, name, want)
        return tuple(items), pages, read
    if want is not None:
        raise DocumentError(f"document {name!r}: pages are named in PDF documents only")
    office = _office_kind(data) if media in _OFFICE_TYPES or media in ("", "application/octet-stream") else None
    if office:
        body, _count = _read_office(data, name, office)
        return (_text_item(body),), 0, None
    if media in _OFFICE_TYPES:
        raise DocumentError(f"document {name!r} is not a {_OFFICE_TYPES[media]} file")
    if _is_text(media, name) or media in ("", "application/octet-stream"):
        return (_text_item(_decode_text(data, name)),), 0, None
    raise DocumentError(f"document {name!r}: media type {media!r} is not read (PDF, Word, PowerPoint, Excel and "
                        "text documents are); name the type, or send text")


# ====================================================================================== text helpers
def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _quoted(name: str) -> str:
    """A client-given name as one quoted line."""
    return '"' + re.sub(r"[\x00-\x1f\x7f]+", " ", name).replace('"', "'") + '"'


def _header(name: str, pages: int | None, context: str | None, read: str | None = None) -> str:
    head = (f"<document name={_quoted(name)}" + (f" pages=\"{pages}\"" if pages is not None else "") +
            (f" read=\"{read}\"" if read else "") + ">\n")
    return head + (f"<context>{context}</context>\n" if context else "")


def _wrap(name: str, pages: int | None, context: str | None, body: str, count: str = "") -> str:
    head = _header(name, pages, context)
    if count:
        head = head.replace(">\n", f" {count}>\n", 1)
    return f"{head}{body}\n</document>"


def _framed(name: str, pages: int, read: str | None, context: str | None, items: tuple) -> tuple:
    """A PDF's cached page items inside its document frame."""
    items = [dict(i) for i in items]
    head = _header(name, pages, context, read)
    if items and items[0]["type"] == "text":
        items[0]["text"] = head + items[0]["text"]
    else:
        items.insert(0, _text_item(head))
    if items[-1]["type"] == "text":
        items[-1]["text"] = items[-1]["text"].rstrip("\n") + "\n</document>"
    else:
        items.append(_text_item("</document>"))
    return tuple(items)


def _text_item(text: str) -> dict:
    return {"type": "text", "text": text}
