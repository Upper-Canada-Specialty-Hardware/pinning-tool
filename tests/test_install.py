"""The built wheel, installed alone into a clean environment, gives the detector.

Marked `install`: it builds the wheel and installs it with its run time packages from the
network, so the default run skips it. Run it with `pytest -m install`. CI runs it on Windows,
the one system the DirectML build of ONNX Runtime installs on, so all three run time packages
are present there.
"""
from __future__ import annotations

import json
import subprocess
import sys
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_TIME = ["numpy", "onnxruntime-directml", "pillow"]

# Run by the clean environment's python, isolated (-I) from the repository and the user's packages.
PROBE = """
import importlib.metadata, importlib.util, json, re
import door_finder
from door_finder import Detector
needs = [r for r in importlib.metadata.requires("door-finder") or [] if "extra ==" not in r]
print(json.dumps({
    "file": door_finder.__file__,
    "detector": Detector.__name__,
    "needs": sorted(re.match(r"[A-Za-z0-9._-]+", r).group(0).lower().replace("_", "-") for r in needs),
    "found": [n for n in ("numpy", "PIL", "onnxruntime", "torch", "ultralytics") if importlib.util.find_spec(n)],
}))
"""


def _run(*args: str | Path, cwd: Path | None = None) -> str:
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=cwd)
    assert done.returncode == 0, f"{args} failed:\n{done.stdout}\n{done.stderr}"
    return done.stdout


@pytest.mark.install
def test_the_wheel_installs_into_a_clean_environment_with_only_its_run_time(tmp_path: Path) -> None:
    dist, env = tmp_path / "dist", tmp_path / "env"
    _run(sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "--wheel-dir", dist, ROOT)
    wheels = list(dist.glob("door_finder-*.whl"))
    assert len(wheels) == 1, wheels
    venv.create(env, with_pip=True)                                  # pip alone, no system packages
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    _run(python, "-m", "pip", "install", "--quiet", wheels[0])
    info = json.loads(_run(python, "-I", "-c", PROBE, cwd=tmp_path))
    assert Path(info["file"]).resolve().is_relative_to(env.resolve())   # the installed copy, not the source
    assert info["detector"] == "Detector"
    assert info["needs"] == RUN_TIME
    expected = ["numpy", "PIL", "onnxruntime"] if sys.platform == "win32" else ["numpy", "PIL"]
    assert info["found"] == expected                                 # and never pytorch or ultralytics
