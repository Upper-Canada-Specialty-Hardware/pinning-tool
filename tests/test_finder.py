"""The door finder with a fake model: health, the reply's shape, the device choice and failures."""
from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from door_finder.model import CPU, GPU, Detector, boxes_from_rows, piece_tensor
from door_finder.server import make_server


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


def test_no_model_file_is_not_ready_with_where_to_put_it(tmp_path: Path) -> None:
    detector = Detector(tmp_path / "door.onnx")
    assert not detector.ready and "no model file at" in detector.reason and detector.label == ""


def test_the_faster_device_is_kept(tmp_path: Path) -> None:
    fast_gpu = _detector(tmp_path, {GPU: FakeSession(ROWS, 0.1), CPU: FakeSession(ROWS, 1.0)})
    assert fast_gpu.ready and fast_gpu.device == GPU and len(fast_gpu.label) == 12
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


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[str, Detector]]:
    detector = _detector(tmp_path, {GPU: FakeSession(ROWS, 0.1), CPU: FakeSession(ROWS, 1.0)})
    server = make_server(detector, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", detector
    server.shutdown()


def _post(url: str, body: bytes) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(url, data=body, method="POST")
    try:
        with urllib.request.urlopen(request) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_health_says_ready_with_the_model_and_device(served: tuple[str, Detector]) -> None:
    base, detector = served
    with urllib.request.urlopen(f"{base}/health") as reply:
        body = json.loads(reply.read())
    assert body["ready"] is True and body["model"] == detector.label and body["device"] in (GPU, CPU)


def test_detect_answers_like_roboflow_and_takes_the_percent(served: tuple[str, Detector]) -> None:
    base, _ = served
    status, body = _post(f"{base}/detect?confidence=50", base64.b64encode(_jpeg()))
    assert status == 200 and body["image"] == {"width": 576, "height": 576}
    assert [p["confidence"] for p in body["predictions"]] == [pytest.approx(0.9)]   # 0.4 is under 50%


def test_a_body_that_is_not_a_jpeg_is_400_and_the_server_keeps_serving(served: tuple[str, Detector]) -> None:
    base, _ = served
    assert _post(f"{base}/detect", b"%%%")[0] == 400
    assert _post(f"{base}/detect", base64.b64encode(b"hello"))[0] == 400
    assert _post(f"{base}/detect", base64.b64encode(_jpeg()))[0] == 200


def test_a_model_failure_is_500_and_the_server_keeps_serving(served: tuple[str, Detector]) -> None:
    base, detector = served
    detector._session, detector.device = FakeSession(ROWS, 1.0, fail=True), CPU
    status, body = _post(f"{base}/detect", base64.b64encode(_jpeg()))
    assert status == 500 and "device lost" in body["error"]
    with urllib.request.urlopen(f"{base}/health") as reply:
        assert reply.status == 200


def test_the_server_listens_on_the_pc_only(served: tuple[str, Detector]) -> None:
    base, _ = served
    assert base.startswith("http://127.0.0.1:")


# --- the review of pinning-tool#3 ---------------------------------------------------------------


def test_zero_padded_rows_and_sizeless_boxes_are_never_doors() -> None:
    rows = np.array([[0, 0, 0, 0, 0.0, 0], [600, 10, 650, 50, 0.9, 0], [100, 100, 140, 140, 0.5, 0]], dtype=np.float32)
    boxes = boxes_from_rows(rows, 0.0)                               # even with no cut asked
    assert [round(b.confidence, 2) for b in boxes] == [0.5]          # padding and an off-piece box dropped


def test_confidence_is_a_number_from_ten(served: tuple[str, Detector]) -> None:
    base, _ = served
    assert _post(f"{base}/detect?confidence=nan", base64.b64encode(_jpeg()))[0] == 400
    status, body = _post(f"{base}/detect?confidence=0", base64.b64encode(_jpeg()))
    assert status == 200 and all(p["confidence"] >= 0.1 for p in body["predictions"])   # 0 is raised to 10


def test_base64_wrapped_across_lines_is_read(served: tuple[str, Detector]) -> None:
    base, _ = served
    text = base64.encodebytes(_jpeg())                               # 76 columns a line
    assert b"\n" in text and _post(f"{base}/detect", text)[0] == 200


def test_a_bad_content_length_is_400(served: tuple[str, Detector]) -> None:
    import http.client
    base, _ = served
    host, port = base.removeprefix("http://").split(":")
    for value in ("abc", "-1"):
        conn = http.client.HTTPConnection(host, int(port), timeout=5)
        conn.putrequest("POST", "/detect")
        conn.putheader("Content-Length", value)
        conn.endheaders()
        assert conn.getresponse().status == 400
        conn.close()


def test_a_second_finder_on_the_same_port_is_refused(served: tuple[str, Detector]) -> None:
    base, detector = served
    port = int(base.rsplit(":", 1)[1])
    with pytest.raises(OSError):
        make_server(detector, port=port)
