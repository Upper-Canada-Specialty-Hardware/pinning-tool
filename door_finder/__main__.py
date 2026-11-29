"""Starts the door finder: `python -m door_finder`, or the installed `door-finder.exe`.

The model file is `%LOCALAPPDATA%\\UCSH\\door-finder\\door.onnx`. `settings.json` beside it,
`{"device": "cpu"}`, forces the CPU; missing means the faster device is chosen at start.

Run from source, the finder writes its start line and one line a request to stderr. The installed
exe has no console, so it writes them to `door-finder.log` in the same folder instead.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TextIO

from door_finder.model import CPU, Detector
from door_finder.server import HOST, PORT, make_server

LOG_NAME = "door-finder.log"
MAX_LOG = 1024 * 1024              # a log past 1 mib is started afresh at the next start


def home() -> Path:
    """The finder's folder: the model file and its settings."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "UCSH" / "door-finder"


def forced_device(folder: Path) -> str | None:
    """"cpu" when settings.json forces it; None (choose) when missing or unreadable."""
    try:
        data = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return CPU if isinstance(data, dict) and data.get("device") == CPU else None


def open_log(folder: Path) -> TextIO:
    """The log file the console-less exe writes to, one line at a time.

    Past 1 mib it starts afresh at the next start; a finder left running keeps appending.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / LOG_NAME
    mode = "w" if path.is_file() and path.stat().st_size > MAX_LOG else "a"
    return path.open(mode, encoding="utf-8", buffering=1)


def main() -> int:
    """Loads the model and serves until stopped."""
    folder = home()
    if sys.stderr is None or getattr(sys, "frozen", False):
        sys.stderr = open_log(folder)      # no console (the installed exe): the log file instead
    finder = Detector(folder / "door.onnx", forced=forced_device(folder))
    state = f"ready on the {finder.device}, model {finder.label}" if finder.ready else "not ready"
    print(f"door finder: {state}{'; ' + finder.reason if finder.reason else ''}", file=sys.stderr)
    try:
        server = make_server(finder, log=sys.stderr)
    except OSError as exc:
        print(f"door finder: cannot listen on {HOST}:{PORT}: {exc}", file=sys.stderr)
        return 1
    print(f"door finder: listening on http://{HOST}:{PORT}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
