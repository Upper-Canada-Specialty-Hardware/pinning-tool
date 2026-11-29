"""The door finder's HTTP server, on the PC itself only (127.0.0.1).

  GET  /health                     {"ready", "model", "device", "reason"}
  POST /detect?confidence=<pct>    body: the base64 text of one 576 x 576 JPEG
                                   reply: {"predictions": [...], "image": {"width", "height"}},
                                   exactly as Roboflow's hosted API answers

Nothing is logged but one line a request: method, path, status and time. No piece and no box is
ever written anywhere.
"""
from __future__ import annotations

import base64
import binascii
import json
import math
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

from door_finder.model import PIECE_PX, Box

HOST = "127.0.0.1"                 # never 0.0.0.0: nothing outside the pc reaches the finder
PORT = 8731
MAX_BODY = 1024 * 1024             # a piece is 30 to 52 kb; 1 mib stops a runaway body
DEFAULT_PERCENT = 10.0             # the app asks from 10, its min
MIN_PERCENT = 10.0                 # the export keeps boxes from 0.1; under it its zero padded rows would show


class Finder(Protocol):
    """What the server needs from the detector."""

    label: str
    device: str
    reason: str

    @property
    def ready(self) -> bool:
        """Whether a piece can be read."""
        ...

    def detect(self, jpeg: bytes, confidence: float) -> list[Box]:
        """Reads one piece."""
        ...


def make_handler(finder: Finder, log: Any = sys.stderr) -> type[BaseHTTPRequestHandler]:
    """A request handler bound to one detector."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "door-finder"

        def log_message(self, format: str, *args: Any) -> None:   # noqa: A002  (the base class's name)
            pass                                                   # our own one line a request instead

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            log.write(f"{self.command} {urlparse(self.path).path} {status} {time.perf_counter() - self._start:.3f}s\n")

        def do_GET(self) -> None:  # noqa: N802  (the base class's name)
            self._start = time.perf_counter()
            if urlparse(self.path).path != "/health":
                self._send(404, {"error": "not found"})
                return
            self._send(200, {"ready": finder.ready, "model": finder.label if finder.ready else "",
                             "device": finder.device if finder.ready else "", "reason": finder.reason})

        def do_POST(self) -> None:  # noqa: N802  (the base class's name)
            self._start = time.perf_counter()
            url = urlparse(self.path)
            if url.path != "/detect":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self._send(400, {"error": "a bad content length"})
                return
            if length > MAX_BODY:
                self._send(413, {"error": "a piece is at most 1 mib"})
                return
            raw = self.rfile.read(length)
            try:
                percent = float(parse_qs(url.query).get("confidence", [DEFAULT_PERCENT])[0])
            except ValueError:
                percent = math.nan
            if not math.isfinite(percent):
                self._send(400, {"error": "confidence must be a number"})
                return
            percent = min(max(percent, MIN_PERCENT), 100.0)         # never under the export's own cut
            try:
                jpeg = base64.b64decode(b"".join(raw.split()), validate=True)   # wrapped lines are fine
            except (binascii.Error, ValueError):
                self._send(400, {"error": "not base64"})
                return
            if not finder.ready:
                self._send(503, {"error": finder.reason or "the model is not ready"})
                return
            try:
                boxes = finder.detect(jpeg, percent / 100.0)
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
                return
            except Exception as exc:                               # the model failed: keep serving
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            self._send(200, {"predictions": [b.reply() for b in boxes],
                             "image": {"width": PIECE_PX, "height": PIECE_PX}})

    return Handler


class _OnePerPort(ThreadingHTTPServer):
    """Refuses a port another program holds. HTTPServer sets SO_REUSEADDR, which on Windows lets a
    second finder bind the same port silently (checked 29 nov 2026); exclusive use stops that."""

    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)  # type: ignore[attr-defined]
        super().server_bind()


def make_server(finder: Finder, host: str = HOST, port: int = PORT, log: Any = sys.stderr) -> ThreadingHTTPServer:
    """The server, bound but not yet serving; its one line a request goes to `log`.

    Raises:
        OSError: When the port is in use, by another finder or anything else.
    """
    return _OnePerPort((host, port), make_handler(finder, log))
