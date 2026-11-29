# PyInstaller spec: the door finder as one folder, dist\door-finder\door-finder.exe, with no console
# (it runs in the background and logs to %LOCALAPPDATA%\UCSH\door-finder\door-finder.log).
#
# Build from the repository root:  pyinstaller packaging\door_finder.spec --noconfirm --clean
#
# It carries ONNX Runtime's DirectML build, numpy and pillow only. No pytorch, no ultralytics and
# no model file: the person puts door.onnx in %LOCALAPPDATA%\UCSH\door-finder. tools\ is for
# developers and is not imported, so it is not in the build.
from pathlib import Path

ROOT = Path(SPECPATH).parent  # PyInstaller defines SPECPATH, the folder this file is in

a = Analysis(
    [str(ROOT / "door_finder" / "__main__.py")],
    pathex=[str(ROOT)],
    excludes=["torch", "torchvision", "ultralytics", "tkinter"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="door-finder",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="door-finder", upx=False)
