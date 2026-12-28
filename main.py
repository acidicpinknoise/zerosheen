"""ZeroSheen — Fast, Low-Memory Native Qt 6 Desktop Entry Point (100% Offline, Zero Browser)."""
from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Limit BLAS thread pools BEFORE importing NumPy/SciPy (saves ~450 MB virtual commit RAM!)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _resource_path(rel_path: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / rel_path


def _parse_smoke_log() -> Path | None:
    for arg in sys.argv[1:]:
        if arg.startswith("--smoke-log="):
            return Path(arg.split("=", 1)[1])
    return None


def main() -> int:
    smoke_exit = "--smoke-exit" in sys.argv
    smoke_log = _parse_smoke_log()
    t0 = time.perf_counter()

    def _emit(msg: str) -> None:
        if smoke_log is not None:
            with smoke_log.open("a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
        if sys.stdout is not None:
            print(msg, flush=True)

    if smoke_exit:
        _emit("SMOKE_STAGE: importing Qt")

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from zerosheen import APP_NAME
    from zerosheen.ui.theme import STUDIO_QSS
    from zerosheen.ui.main_window import MainWindow

    if smoke_exit:
        _emit("SMOKE_STAGE: creating QApplication")

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STUDIO_QSS)

    icon_path = _resource_path("assets/zerosheen.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    win = MainWindow()
    if smoke_exit:
        def _smoke_err(msg: str) -> None:
            _emit(f"EXE_SMOKE_UI_ERR: {msg}")
            win.close()
            app.exit(4)
        win._show_error = _smoke_err
    win.show()

    if smoke_exit:
        _emit("SMOKE_STAGE: window shown, waiting for engine warmup")

        # Automated verification hook for packaged ZeroSheen.exe builds
        def _check_ready() -> None:
            if win.engine is not None:
                try:
                    from zerosheen.dsp.audio_io import generate_demo_ai_track
                    from zerosheen.engine.analyzer import analyze_audio
                    import lameenc  # noqa: F401
                    import miniaudio  # noqa: F401
                    import soundfile  # noqa: F401
                    import sounddevice  # noqa: F401

                    audio, sr = generate_demo_ai_track(duration_sec=2.0, sr=48000)
                    diag = analyze_audio(audio, sr)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    _emit(
                        f"EXE_SMOKE_OK: startup+warmup={elapsed_ms:.0f}ms, "
                        f"cleanliness={diag.cleanliness_score:.1f}"
                    )
                    win.close()
                    app.quit()
                except Exception as exc:
                    _emit(f"EXE_SMOKE_ERR: {exc!r}\n{traceback.format_exc()}")
                    win.close()
                    app.exit(3)
            elif (time.perf_counter() - t0) > 45.0:
                _emit("EXE_SMOKE_TIMEOUT")
                win.close()
                app.exit(2)

        probe = QTimer()
        probe.setInterval(100)
        probe.timeout.connect(_check_ready)
        probe.start()
        return app.exec()

    for arg in sys.argv[1:]:
        if not arg.startswith("--") and Path(arg).is_file():
            win._load_single_file(arg)
            break

    return app.exec()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        sl = _parse_smoke_log()
        if sl is not None:
            sl.write_text(f"EXE_SMOKE_CRASH:\n{tb}", encoding="utf-8")
        try:
            (Path(tempfile.gettempdir()) / "zerosheen_crash.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        raise SystemExit(1)
