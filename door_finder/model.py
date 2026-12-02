"""The door model: one 576 x 576 JPEG piece in, its door boxes out.

The model is an ONNX export of a YOLO door detector with its duplicate removal built in
(output ``[1, 300, 6]``: x0, y0, x1, y1, confidence, class, in piece pixels, kept from 0.1).
It runs through ONNX Runtime's DirectML build, which uses any DirectX 12 GPU on Windows
(AMD, NVIDIA or Intel) and falls back to the CPU.

The device is chosen at start, never assumed: a sample piece is timed on the GPU and on the
CPU and the faster is kept, so a weak built in GPU is never slower than the CPU. A GPU that
fails to start, or fails on any piece, drops the finder to the CPU for the rest of its life.

The caller gives the model file's path. Nothing here looks for a file, opens a port or writes
a file.
"""
from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

PIECE_PX = 576                     # the app cuts every plan into pieces this size
TIMED_RUNS = 3                     # runs a device is timed on at start; the middle one counts
WATCHED = 5                        # real pieces the gpu is judged on before it may be dropped
GPU, CPU = "gpu", "cpu"
_GPU_PROVIDER = "DmlExecutionProvider"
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


def open_session(path: Path, device: str) -> Session:
    """An ONNX Runtime session on one device.

    Raises:
        RuntimeError: When the device's provider is not available.
    """
    import onnxruntime as ort  # imported here so the tests need no runtime

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if device == CPU:
        options.intra_op_num_threads = physical_cores()
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), options, providers=[_CPU_PROVIDER])
    if _GPU_PROVIDER not in ort.get_available_providers():
        raise RuntimeError("no directml provider in this onnx runtime")
    return ort.InferenceSession(str(path), options, providers=[_GPU_PROVIDER, _CPU_PROVIDER])


class Detector:
    """The loaded model, its device, and one piece at a time.

    Attributes:
        label: The model's label, the first 12 hex characters of the file's SHA-256.
        device: "gpu" or "cpu".
        reason: A note for the caller to show on the device chosen (why the gpu is not used,
            the start timings, or a fall back to the cpu); "" otherwise.

    Raises:
        ModelFileError: When the model file is missing, cannot be read, or is not an ONNX
            model that starts on any device. The message names the path and each device's error.
        ImportError: When ONNX Runtime itself is missing or cannot load (not Windows, or a
            broken install). It is the runner at fault then, never the model file.
    """

    def __init__(self, path: Path, forced: str | None = None,
                 opener: Callable[[Path, str], Session] = open_session,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self._lock = threading.Lock()
        self._opener = opener
        self._clock = clock
        self._path = path
        self._cpu: Session | None = None      # kept beside the gpu, so a slow gpu can be dropped at once
        self._cpu_s: float | None = None      # the cpu's time a piece at start
        self._gpu_times: list[float] = []     # the gpu's last real pieces
        self.reason = ""
        if not path.is_file():
            raise ModelFileError(f"no model file at {path}")
        try:
            self.label = label_of(path)
        except OSError as exc:
            raise ModelFileError(f"the model file at {path} cannot be read: {exc}") from exc
        # A blank piece times the devices at start, the middle of three runs. It is only a first
        # guess: on 28 nov 2026 an intel built in gpu timed 0.46 s a piece at start and 1.95 s on
        # real pieces right after, slower than the cpu's 1.04 s. So the gpu is watched on real
        # pieces too (`detect`), and dropped for the cpu once it is slower.
        sample = np.zeros((1, 3, PIECE_PX, PIECE_PX), dtype=np.float32)
        choices = [CPU] if forced == CPU else [GPU, CPU]
        timed: list[tuple[float, str, Session]] = []
        failed: list[str] = []                                  # every device's own error, gpu first
        for device in choices:
            try:
                session = opener(path, device)
                session.run(None, {"images": sample})          # warm up
                runs = []
                for _ in range(TIMED_RUNS):
                    start = clock()
                    session.run(None, {"images": sample})
                    runs.append(clock() - start)
                timed.append((sorted(runs)[len(runs) // 2], device, session))
            except ImportError:                                 # no onnx runtime: the runner, not the file
                raise
            except Exception as exc:                            # the gpu may be missing or broken
                if device == GPU:
                    self.reason = f"gpu not used: {type(exc).__name__}: {exc}"
                else:
                    self.reason = f"cpu not available: {type(exc).__name__}: {exc}"
                failed.append(self.reason)
        if not timed:
            why = "; ".join(failed)
            raise ModelFileError(f"the model file at {path} is not an onnx model the finder can run: {why}")
        _, self.device, self._session = min(timed, key=lambda t: t[0])
        for took, device, session in timed:
            if device == CPU:
                self._cpu, self._cpu_s = session, took
        if len(timed) == 2:
            gpu_s = next(t for t, d, _ in timed if d == GPU)
            self.reason = f"gpu {gpu_s:.2f} s, cpu {self._cpu_s:.2f} s a piece at start: the {self.device} is used"

    def detect(self, jpeg: bytes, confidence: float) -> list[Box]:
        """Reads one piece. One at a time: pieces sent at once wait their turn.

        Raises:
            ValueError: When the bytes are not a 576 x 576 image.
            RuntimeError: When the model fails on the CPU too.
        """
        tensor = piece_tensor(jpeg)
        with self._lock:
            start = self._clock()
            try:
                rows = self._session.run(None, {"images": tensor})[0]
            except Exception as exc:
                if self.device != GPU:
                    raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
                try:                                            # the cpu, opened now when none was kept
                    self._to_cpu(f"gpu failed, now on the cpu: {type(exc).__name__}: {exc}")
                    rows = self._session.run(None, {"images": tensor})[0]
                except Exception as again:
                    raise RuntimeError(f"{type(again).__name__}: {again}") from again
            else:
                if self.device == GPU:
                    self._watch(self._clock() - start)
        return boxes_from_rows(rows, confidence)

    def _to_cpu(self, reason: str) -> None:
        """The cpu from now on, for the rest of the finder's life."""
        self._session = self._cpu if self._cpu is not None else self._opener(self._path, CPU)
        self.device = CPU
        self.reason = reason

    def _watch(self, took: float) -> None:
        """Drops the gpu once the middle of its last real pieces is slower than the cpu at start."""
        if self._cpu_s is None:
            return                                              # no cpu to compare with
        self._gpu_times = (self._gpu_times + [took])[-WATCHED:]
        if len(self._gpu_times) < WATCHED:
            return
        middle = sorted(self._gpu_times)[WATCHED // 2]
        if middle > self._cpu_s:
            self._to_cpu(f"gpu {middle:.2f} s a piece on real pieces, cpu {self._cpu_s:.2f} s: now on the cpu")
