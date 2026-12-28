# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ZeroSheen (fast-booting --onedir Windows x64 GUI build)."""
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "assets" / "zerosheen.ico"), "assets"),
]
# Bundle PortAudio (_sounddevice_data) & libsndfile (_soundfile_data) runtime DLLs/metadata
for pkg in ("_sounddevice_data", "_soundfile_data"):
    for src, dst in collect_data_files(pkg, include_py_files=True):
        s_low = src.lower()
        # Keep Windows x64 binaries & license files; drop macOS/32-bit/ARM64/CI bloat
        if any(skip in s_low for skip in (".dylib", "32bit", "arm64", ".github", "__pycache__")):
            continue
        datas.append((src, dst))

binaries = []
binaries += collect_dynamic_libs("_sounddevice_data")
binaries += collect_dynamic_libs("_soundfile_data")

hiddenimports = [
    # Lazy-loaded ZeroSheen modules (deferred in MainWindow for fast UI startup)
    "zerosheen.dsp.artifact_cleaner",
    "zerosheen.dsp.audio_io",
    "zerosheen.dsp.chain",
    "zerosheen.dsp.dynamics_dsp",
    "zerosheen.dsp.eq_filters",
    "zerosheen.dsp.fast_filters",
    "zerosheen.dsp.metering",
    "zerosheen.dsp.oversample",
    "zerosheen.dsp.polish_dsp",
    "zerosheen.dsp.stereo_dsp",
    "zerosheen.engine.analyzer",
    "zerosheen.engine.audio_engine",
    "zerosheen.engine.auto_deriver",
    "zerosheen.engine.exporter",
    "zerosheen.engine.stem_mixer",
    "zerosheen.ui.eq_spectrum_widget",
    "zerosheen.ui.meters_widget",
    # Native audio/DSP backends
    "sounddevice",
    "soundfile",
    "_sounddevice_data",
    "_soundfile_data",
    "miniaudio",
    "_miniaudio",
    "lameenc",
    "cffi",
    "_cffi_backend",
    "scipy.signal",
]

excludes = [
    # Unused giant Qt6 modules (ZeroSheen only uses QtCore, QtGui, QtWidgets)
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtConcurrent",
    "PySide6.QtDataVisualization",
    "PySide6.QtDBus",
    "PySide6.QtDesigner",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtHelp",
    "PySide6.QtHttpServer",
    "PySide6.QtLocation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtNetworkAuth",
    "PySide6.QtNfc",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtPrintSupport",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuickWidgets",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
    # Unused Python stdlib / third-party packages
    "tkinter",
    "matplotlib",
    "PIL",
    "IPython",
    "pytest",
    "setuptools",
    "wheel",
    "pip",
    "scipy.io",
    "scipy.odr",
    "scipy.cluster",
    "scipy.datasets",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

# Trim unused giant Qt translations & software OpenGL renderer if pulled transitively
_SKIP_BINARY_SUBSTRS = (
    "opengl32sw.dll",
    "d3dcompiler_47.dll",
    "qt6network.dll",
    "qt6qml",
    "qt6quick",
    "qt6pdf",
    "qt6svg",
    "qt6multimedia",
    "qt6webengine",
    "qt6opengl",
    "qt6sql",
    "qt6dbus",
    "qt6virtualkeyboard",
    "qt6printsupport",
    "qt6shadertools",
)
a.binaries = [
    b for b in a.binaries
    if not any(s in b[0].lower() for s in _SKIP_BINARY_SUBSTRS)
]
a.datas = [
    d for d in a.datas
    if not ("pyside6\\translations\\" in d[0].lower() or "pyside6/translations/" in d[0].lower())
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ZeroSheen",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Keep UPX disabled: avoids Windows Defender false positives & keeps launch instant
    console=False,  # Native windowed desktop app (no console window)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "zerosheen.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ZeroSheen",
)
