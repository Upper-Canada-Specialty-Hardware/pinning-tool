"""Makes door.onnx from the trained YOLO weights. For developers only; not in the installer.

    pip install ultralytics==8.3.230 onnx onnxslim
    python tools/export.py <path to weights.pt>

The export bakes the duplicate removal in, with its confidence cut at 0.1 (the app's min).
Without conf=0.1 it cuts at 0.25 and drops the weaker doors (checked 28 nov 2026: 59 of 428
boxes lost). The output is [1, 300, 6]: x0, y0, x1, y1, confidence, class, in piece pixels.
door.onnx is written beside the weights; copy it to %LOCALAPPDATA%\\UCSH\\door-finder\\door.onnx.
"""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    """Exports the weights given on the command line."""
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    weights = Path(sys.argv[1])
    from ultralytics import YOLO  # developer only

    out = YOLO(str(weights)).export(format="onnx", imgsz=576, nms=True, conf=0.1, iou=0.7, simplify=True)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
