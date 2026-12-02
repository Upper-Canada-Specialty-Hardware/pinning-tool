"""The door model: one 576 x 576 JPEG piece in, its door boxes out.

The model is an ONNX export of a YOLO door detector with its duplicate removal built in
(output ``[1, 300, 6]``: x0, y0, x1, y1, confidence, class, in piece pixels, kept from 0.1).
It runs through ONNX Runtime on the CPU, and on the CPU only (ruled 2 dec 2026): the work PCs
it runs on have no GPU worth using, so no GPU is ever asked for or opened.

The caller gives the model file's path. Nothing here looks for a file, opens a port or writes
a file.
"""
from __future__ import annotations

import hashlib
import io
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

PIECE_PX = 576                     # the app cuts every plan into pieces this size
CPU = "cpu"                        # the only device
_CPU_PROVIDER = "CPUExecutionProvider"


class ModelFileError(Exception):
    """The model file is missing, cannot be read, or is not an ONNX model the finder can run."""


class Session(Protocol):
    """What the finder needs from an ONNX Runtime session."""

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Runs the model on one input."""
        ...


@dataclass
class Box:
    """One door box as Roboflow's hosted API gives it: centre, size and confidence, in piece pixels."""

    x: float
    y: float
    width: float
    height: float
    confidence: float

    def reply(self) -> dict[str, Any]:
        """The box in Roboflow's prediction shape."""
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height,
                "confidence": self.confidence, "class": "door"}


def label_of(path: Path) -> str:
    """The model's label: the first 12 hex characters of the file's SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def piece_tensor(jpeg: bytes) -> np.ndarray:
    """A JPEG piece as the model's input: RGB, 0 to 1, channels first, a batch of one.

    Raises:
        ValueError: When the bytes are not an image, or the image is not 576 x 576.
    """
    try:
        image = Image.open(io.BytesIO(jpeg))                    # reads the header only
    except Exception as exc:       # PIL raises several types for bytes that are not an image
        raise ValueError("not a jpeg") from exc
    if image.size != (PIECE_PX, PIECE_PX):                      # before decoding: a huge picture is refused cheaply
        raise ValueError(f"a piece must be {PIECE_PX} x {PIECE_PX} px, this one is {image.size[0]} x {image.size[1]}")
    try:
        image = image.convert("RGB")
    except Exception as exc:
        raise ValueError("not a jpeg") from exc
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def boxes_from_rows(rows: np.ndarray, confidence: float) -> list[Box]:
    """The model's rows as boxes: kept from `confidence`, clipped to the piece, centre and size.

    Clipping matches what ultralytics does; without it a box at a piece's edge differed by up to
    17 px from the PyTorch model's (checked 28 nov 2026 on 200 pieces: 0.00 px with it).
    """
    out: list[Box] = []
    for x0, y0, x1, y1, conf, _cls in np.asarray(rows, dtype=np.float64).reshape(-1, 6):
        if conf < confidence or conf <= 0:
            continue                                            # under the cut, or the export's zero padding
        x0, x1 = (min(max(v, 0.0), PIECE_PX) for v in (x0, x1))
        y0, y1 = (min(max(v, 0.0), PIECE_PX) for v in (y0, y1))
        if x1 <= x0 or y1 <= y0:
            continue                                            # no size left once clipped
        out.append(Box(x=(x0 + x1) / 2, y=(y0 + y1) / 2, width=x1 - x0, height=y1 - y0, confidence=float(conf)))
    return out


def physical_cores() -> int:
    """About the number of physical cores: half the logical ones, at least one."""
    return max(1, (os.cpu_count() or 2) // 2)


def open_session(path: Path) -> Session:
    """An ONNX Runtime session on the CPU, on the PC's physical cores.

    Raises:
        ImportError: When ONNX Runtime is missing or cannot load.
    """
    import onnxruntime as ort  # imported here so the tests need no runtime

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = physical_cores()
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=[_CPU_PROVIDER])


class Detector:
    """The loaded model, and one piece at a time, on the CPU.

    Attributes:
        label: The model's label, the first 12 hex characters of the file's SHA-256.
        device: Always "cpu".
        reason: Always ""; kept so a caller written for an earlier version still reads it.

    Raises:
        ModelFileError: When the model file is missing, cannot be read, or is not an ONNX
            model that starts. The message names the path and ONNX Runtime's own error.
        ImportError: When ONNX Runtime itself is missing or cannot load. It is the runner at
            fault then, never the model file.
    """

    def __init__(self, path: Path, opener: Callable[[Path], Session] = open_session) -> None:
        self._lock = threading.Lock()
        self.device = CPU
        self.reason = ""
        if not path.is_file():
            raise ModelFileError(f"no model file at {path}")
        try:
            self.label = label_of(path)
        except OSError as exc:
            raise ModelFileError(f"the model file at {path} cannot be read: {exc}") from exc
        sample = np.zeros((1, 3, PIECE_PX, PIECE_PX), dtype=np.float32)
        try:
            self._session = opener(path)
            self._session.run(None, {"images": sample})        # a blank piece: the model starts, or it does not
        except ImportError:                                     # no onnx runtime: the runner, not the file
            raise
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}"
            raise ModelFileError(f"the model file at {path} is not an onnx model the finder can run: {why}") from exc

    def detect(self, jpeg: bytes, confidence: float) -> list[Box]:
        """Reads one piece. One at a time: pieces sent at once wait their turn.

        Raises:
            ValueError: When the bytes are not a 576 x 576 image.
            RuntimeError: When the model fails on the piece.
        """
        tensor = piece_tensor(jpeg)
        with self._lock:
            try:
                rows = self._session.run(None, {"images": tensor})[0]
            except Exception as exc:
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
        return boxes_from_rows(rows, confidence)
