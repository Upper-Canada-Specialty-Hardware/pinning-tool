"""Starts the door finder: `python -m door_finder`, or the installed `door-finder.exe`.

The model file is `%LOCALAPPDATA%\\UCSH\\door-finder\\door.onnx`. `settings.json` beside it,
`{"device": "cpu"}`, forces the CPU; missing means the faster device is chosen at start.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from door_finder.model import CPU, Detector
from door_finder.server import HOST, PORT, make_server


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


def main() -> int:
    """Loads the model and serves until stopped."""
    folder = home()
    finder = Detector(folder / "door.onnx", forced=forced_device(folder))
    state = f"ready on the {finder.device}, model {finder.label}" if finder.ready else "not ready"
    print(f"door finder: {state}{'; ' + finder.reason if finder.reason else ''}", file=sys.stderr)
    try:
        server = make_server(finder)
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
