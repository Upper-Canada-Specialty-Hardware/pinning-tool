"""The door finder with a fake model: the reply's shape, the device choice and failures."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from door_finder import Detector, ModelFileError, boxes_from_rows, piece_tensor
from door_finder.model import CPU, GPU


def _jpeg(size: tuple[int, int] = (576, 576)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "JPEG")
    return buffer.getvalue()


NOW = [0.0]                        # the fake clock: each run moves it on by its session's time


class FakeSession:
    """Answers fixed rows, takes `took` seconds on the fake clock, and can fail."""

    def __init__(self, rows: np.ndarray, took: float, fail: bool = False) -> None:
        self.rows, self.took, self.fail, self.calls = rows, took, fail, 0

    def run(self, _names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("device lost")
        assert feed["images"].shape == (1, 3, 576, 576)
        NOW[0] += self.took
        return [self.rows[None]]


ROWS = np.array([[100, 200, 160, 240, 0.9, 0], [500, 10, 600, 50, 0.4, 0], [0, 0, 10, 10, 0.05, 0]], dtype=np.float32)


def _detector(tmp_path: Path, sessions: dict[str, FakeSession], forced: str | None = None) -> Detector:
    model = tmp_path / "door.onnx"
    model.write_bytes(b"model bytes")

    def opener(_path: Path, device: str) -> FakeSession:
        return sessions[device]                                     # a failing session raises on its first run

    return Detector(model, forced=forced, opener=opener, clock=lambda: NOW[0])


def test_rows_become_roboflow_boxes_clipped_and_cut_at_the_confidence() -> None:
    boxes = boxes_from_rows(ROWS, 0.1)
    assert len(boxes) == 2                                          # 0.05 is under the cut
    assert boxes[0].reply() == {"x": 130.0, "y": 220.0, "width": 60.0, "height": 40.0,
                                "confidence": pytest.approx(0.9), "class": "door"}
    assert boxes[1].x == 538.0 and boxes[1].width == 76.0           # clipped at 576 on the right


def test_a_piece_must_be_a_576_jpeg() -> None:
    assert piece_tensor(_jpeg()).shape == (1, 3, 576, 576)
    with pytest.raises(ValueError, match="not a jpeg"):
        piece_tensor(b"hello")
    with pytest.raises(ValueError, match="576 x 576"):
        piece_tensor(_jpeg((640, 640)))


def test_no_model_file_is_one_error_naming_the_path(tmp_path: Path) -> None:
    with pytest.raises(ModelFileError, match="no model file at") as raised:
        Detector(tmp_path / "door.onnx")
    assert str(tmp_path / "door.onnx") in str(raised.value)


def test_a_model_that_starts_on_no_device_is_one_error_naming_the_path(tmp_path: Path) -> None:
    sessions = {GPU: FakeSession(ROWS, 0.1, fail=True), CPU: FakeSession(ROWS, 1.0, fail=True)}
    with pytest.raises(ModelFileError, match="not an onnx model") as raised:
        _detector(tmp_path, sessions)
    assert str(tmp_path / "door.onnx") in str(raised.value)


def test_both_devices_errors_are_in_the_message(tmp_path: Path) -> None:
    model = tmp_path / "door.onnx"
    model.write_bytes(b"model bytes")

    def opener(_path: Path, device: str) -> FakeSession:
        raise ValueError(f"{device} broke")

    with pytest.raises(ModelFileError) as raised:
        Detector(model, opener=opener)
    assert "gpu broke" in str(raised.value) and "cpu broke" in str(raised.value)


def test_a_missing_runtime_is_not_blamed_on_the_model_file(tmp_path: Path) -> None:
    model = tmp_path / "door.onnx"
    model.write_bytes(b"model bytes")

    def opener(_path: Path, _device: str) -> FakeSession:
        raise ModuleNotFoundError("No module named 'onnxruntime'")

    with pytest.raises(ImportError, match="onnxruntime"):
        Detector(model, opener=opener)


def test_a_gpu_failure_with_no_cpu_to_fall_to_is_a_runtime_error(tmp_path: Path) -> None:
    gpu = FakeSession(ROWS, 0.1)
    opened: list[str] = []

    def opener(_path: Path, device: str) -> FakeSession:
        opened.append(device)
        if device == CPU:
            raise ValueError("cpu will not open")
        return gpu

    model = tmp_path / "door.onnx"
    model.write_bytes(b"model bytes")
    detector = Detector(model, opener=opener, clock=lambda: NOW[0])   # the cpu failed at start: gpu only
    assert detector.device == GPU
    gpu.fail = True
    with pytest.raises(RuntimeError, match="cpu will not open"):
        detector.detect(_jpeg(), 0.1)


def test_a_file_that_is_not_onnx_is_one_error_naming_the_path(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")                               # the real runtime; windows only
    model = tmp_path / "door.onnx"
    model.write_bytes(b"not a model")
    with pytest.raises(ModelFileError, match="not an onnx model") as raised:
        Detector(model)
    assert str(model) in str(raised.value)


def test_the_faster_device_is_kept(tmp_path: Path) -> None:
    fast_gpu = _detector(tmp_path, {GPU: FakeSession(ROWS, 0.1), CPU: FakeSession(ROWS, 1.0)})
    assert fast_gpu.device == GPU and len(fast_gpu.label) == 12
    slow_gpu = _detector(tmp_path, {GPU: FakeSession(ROWS, 1.9), CPU: FakeSession(ROWS, 1.1)})
    assert slow_gpu.device == CPU                                    # a weak built in gpu loses to the cpu
    assert slow_gpu.reason == "gpu 1.90 s, cpu 1.10 s a piece at start: the cpu is used"


def test_a_gpu_that_will_not_start_leaves_the_cpu(tmp_path: Path) -> None:
    gpu = FakeSession(ROWS, 0.1, fail=True)
    detector = _detector(tmp_path, {GPU: gpu, CPU: FakeSession(ROWS, 1.0)})
    assert detector.device == CPU and detector.reason.startswith("gpu not used")


def test_settings_can_force_the_cpu(tmp_path: Path) -> None:
    gpu = FakeSession(ROWS, 0.1)
    detector = _detector(tmp_path, {GPU: gpu, CPU: FakeSession(ROWS, 1.0)}, forced=CPU)
    assert detector.device == CPU and gpu.calls == 0


def test_a_gpu_that_fails_on_a_piece_drops_to_the_cpu_and_still_answers(tmp_path: Path) -> None:
    gpu, cpu = FakeSession(ROWS, 0.1), FakeSession(ROWS, 1.0)
    detector = _detector(tmp_path, {GPU: gpu, CPU: cpu})
    detector._session, detector.device = gpu, GPU                   # pin the gpu, then break it
    gpu.fail = True
    boxes = detector.detect(_jpeg(), 0.1)
    assert len(boxes) == 2 and detector.device == CPU and detector.reason.startswith("gpu failed")


def test_a_gpu_fast_at_start_but_slow_on_real_pieces_drops_to_the_cpu_after_five(tmp_path: Path) -> None:
    """An intel built in gpu timed 0.46 s at start and 1.95 s on real pieces (28 nov 2026)."""
    gpu, cpu = FakeSession(ROWS, 0.46), FakeSession(ROWS, 1.04)
    detector = _detector(tmp_path, {GPU: gpu, CPU: cpu})
    assert detector.device == GPU
    gpu.took = 1.95                                                  # real pieces are slower
    for _ in range(4):
        detector.detect(_jpeg(), 0.1)
    assert detector.device == GPU                                    # four pieces are not enough to judge
    detector.detect(_jpeg(), 0.1)
    assert detector.device == CPU and detector.reason.startswith("gpu 1.95 s a piece on real pieces")
    before = cpu.calls
    detector.detect(_jpeg(), 0.1)
    assert cpu.calls == before + 1                                   # the cpu kept from the start answers


def test_a_gpu_that_stays_fast_is_never_dropped(tmp_path: Path) -> None:
    detector = _detector(tmp_path, {GPU: FakeSession(ROWS, 0.02), CPU: FakeSession(ROWS, 1.04)})
    for _ in range(12):
        detector.detect(_jpeg(), 0.1)
    assert detector.device == GPU


# --- the review of pinning-tool#3 ---------------------------------------------------------------


def test_zero_padded_rows_and_sizeless_boxes_are_never_doors() -> None:
    rows = np.array([[0, 0, 0, 0, 0.0, 0], [600, 10, 650, 50, 0.9, 0], [100, 100, 140, 140, 0.5, 0]], dtype=np.float32)
    boxes = boxes_from_rows(rows, 0.0)                               # even with no cut asked
    assert [round(b.confidence, 2) for b in boxes] == [0.5]          # padding and an off-piece box dropped
