"""The door finder with a fake model: the reply's shape, the cpu only start and failures."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from door_finder import Detector, ModelFileError, boxes_from_rows, piece_tensor
from door_finder.model import CPU


def _jpeg(size: tuple[int, int] = (576, 576)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "JPEG")
    return buffer.getvalue()


class FakeSession:
    """Answers fixed rows and can fail."""

    def __init__(self, rows: np.ndarray, fail: bool = False) -> None:
        self.rows, self.fail, self.calls = rows, fail, 0

    def run(self, _names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        if self.fail:
            raise ValueError("the model broke")
        assert feed["images"].shape == (1, 3, 576, 576)
        return [self.rows[None]]


ROWS = np.array([[100, 200, 160, 240, 0.9, 0], [500, 10, 600, 50, 0.4, 0], [0, 0, 10, 10, 0.05, 0]], dtype=np.float32)


def _model(tmp_path: Path) -> Path:
    model = tmp_path / "door.onnx"
    model.write_bytes(b"model bytes")
    return model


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


def test_the_detector_is_on_the_cpu_and_opens_one_session(tmp_path: Path) -> None:
    opened: list[Path] = []
    session = FakeSession(ROWS)

    def opener(path: Path) -> FakeSession:
        opened.append(path)
        return session

    detector = Detector(_model(tmp_path), opener=opener)
    assert detector.device == CPU and detector.reason == "" and len(detector.label) == 12
    assert len(opened) == 1                                          # one session, and no gpu asked for
    boxes = detector.detect(_jpeg(), 0.1)
    assert len(boxes) == 2 and len(opened) == 1


def test_a_model_that_does_not_start_is_one_error_naming_the_path_and_the_cause(tmp_path: Path) -> None:
    with pytest.raises(ModelFileError, match="not an onnx model") as raised:
        Detector(_model(tmp_path), opener=lambda _path: FakeSession(ROWS, fail=True))
    assert str(tmp_path / "door.onnx") in str(raised.value) and "the model broke" in str(raised.value)


def test_a_missing_runtime_is_not_blamed_on_the_model_file(tmp_path: Path) -> None:
    def opener(_path: Path) -> FakeSession:
        raise ModuleNotFoundError("No module named 'onnxruntime'")

    with pytest.raises(ImportError, match="onnxruntime"):
        Detector(_model(tmp_path), opener=opener)


def test_a_model_that_fails_on_a_piece_is_a_runtime_error(tmp_path: Path) -> None:
    session = FakeSession(ROWS)
    detector = Detector(_model(tmp_path), opener=lambda _path: session)
    session.fail = True
    with pytest.raises(RuntimeError, match="the model broke"):
        detector.detect(_jpeg(), 0.1)


def test_a_file_that_is_not_onnx_is_one_error_naming_the_path(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")                               # the real runtime
    model = tmp_path / "door.onnx"
    model.write_bytes(b"not a model")
    with pytest.raises(ModelFileError, match="not an onnx model") as raised:
        Detector(model)
    assert str(model) in str(raised.value)


def test_zero_padded_rows_and_sizeless_boxes_are_never_doors() -> None:
    rows = np.array([[0, 0, 0, 0, 0.0, 0], [600, 10, 650, 50, 0.9, 0], [100, 100, 140, 140, 0.5, 0]], dtype=np.float32)
    boxes = boxes_from_rows(rows, 0.0)                               # even with no cut asked
    assert [round(b.confidence, 2) for b in boxes] == [0.5]          # padding and an off-piece box dropped
