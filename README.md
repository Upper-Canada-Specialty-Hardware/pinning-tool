# Door Finder

A small Windows program that finds the doors on a plan piece with a YOLO door model, on the PC it
runs on. It answers exactly like Roboflow's hosted API, so an app that reads Roboflow's replies can
use it instead.

- One 576 x 576 JPEG piece in, its door boxes out.
- Listens on `127.0.0.1:8731` only: nothing outside the PC can reach it.
- Uses any DirectX 12 GPU through ONNX Runtime's DirectML build (AMD, NVIDIA or Intel), or the CPU.
  The faster is chosen at start, and a GPU that fails drops it to the CPU.
- Licensed AGPL-3.0, as the model's training framework requires.

**No model is included.** The repository holds code only: no weights, plans, pieces or
annotations. Put the model file at `%LOCALAPPDATA%\UCSH\door-finder\door.onnx`.

## Install

1. Download `DoorFinderSetup-<version>.exe` from this repository's
   [releases](https://github.com/Upper-Canada-Specialty-Hardware/pinning-tool/releases) and run it.
   It needs no admin and installs to `%LOCALAPPDATA%\Programs\UCSH Door Finder`.
2. Put `door.onnx` in `%LOCALAPPDATA%\UCSH\door-finder\` (the installer carries no model).
3. Start **Door Finder** from the Start menu. It has no window: it runs in the background and
   writes its log to `%LOCALAPPDATA%\UCSH\door-finder\door-finder.log`.
4. Check that it answers: open `http://127.0.0.1:8731/health` in a browser. `"ready": true`
   means the model loaded; otherwise `reason` says why.

Installing a newer version replaces the old one. Uninstalling (Windows Settings, Apps) leaves
`%LOCALAPPDATA%\UCSH\door-finder` and the model file in it.

## API

| | |
|---|---|
| `GET /health` | `{"ready", "model", "device", "reason"}`: `model` is the first 12 hex of the model file's SHA-256 |
| `POST /detect?confidence=<percent>` | Body: the base64 text of one 576 x 576 JPEG. Reply: `{"predictions": [{"x", "y", "width", "height", "confidence", "class"}], "image": {"width", "height"}}`, box centres and sizes in piece pixels |

One piece is read at a time; pieces sent at once wait their turn.

## Settings

`%LOCALAPPDATA%\UCSH\door-finder\settings.json` with `{"device": "cpu"}` forces the CPU. Missing,
the faster device is chosen.

## Run from source

```
pip install -e .[dev]
python -m door_finder
```

## Make the model file (developers)

`tools/export.py` turns the trained `weights.pt` into `door.onnx` with ultralytics 8.3.230. It is
not part of the program or its installer.
