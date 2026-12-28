"""Native Qt 6 UI startup benchmark, Easy Mode & lazy Pro Studio verification, and screenshot capture."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

t_start = time.perf_counter()
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from zerosheen import APP_NAME
from zerosheen.ui.theme import STUDIO_QSS
from zerosheen.ui.main_window import MainWindow

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_smoke() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STUDIO_QSS)

    win = MainWindow()
    win._show_error = lambda msg: print("UI_ERROR:", msg, flush=True)
    win.show()
    app.processEvents()
    startup_ms = (time.perf_counter() - t_start) * 1000.0
    print(f"UI_STARTUP_MS: {startup_ms:.1f}", flush=True)
    assert not win._pro_built, "Pro widgets should be lazily deferred until Pro Studio is clicked!"

    # Wait cleanly for background DSP warmup
    t_warm = time.perf_counter()
    while win.engine is None and (time.perf_counter() - t_warm) < 30.0:
        app.processEvents()
        time.sleep(0.02)
    assert win.engine is not None, "Background DSP warmup timed out"
    print(f"DSP_WARMUP_MS: {(time.perf_counter() - t_start) * 1000.0:.1f}")

    from zerosheen.dsp.audio_io import generate_demo_ai_track, generate_demo_ai_stems
    from zerosheen.engine.analyzer import analyze_audio

    eng = win.engine
    assert not win._ui_timer.isActive(), "Idle UI timer should stay stopped when paused (~0% idle CPU)!"

    audio, sr = generate_demo_ai_track(duration_sec=10.0, sr=48000)
    diag = analyze_audio(audio, sr)
    win._on_single_loaded((audio, sr, "Demo_AI_Song.wav", diag))

    # Simulate live playback blocks (enable vis_enabled for Pro screenshot check!)
    eng.vis_enabled = True
    eng.playing = True
    for i in range(0, 1024 * 16, 1024):
        eng._rendered_pos = i
        eng._produce_one_block()
        eng._out_queue.clear()
    eng.play_pos = int(3.2 * sr)
    win.waveform._loop_start = 2.0
    win.waveform._loop_end = 6.5
    win.waveform._loop_enabled = True
    win._poll_telemetry()
    app.processEvents()

    # Screenshot 1: Ultra-clean Zero-Jargon Easy Mode!
    shot1 = OUT_DIR / "easy-mode.png"
    win.grab().save(str(shot1))
    print(f"SAVED: {shot1}")

    # Test Easy Mode styles, macros, and Overall Strength (Dry/Wet)
    win._apply_easy_style("clear")
    win.sl_m_cleanup.set_value(75, silent=False)
    win.sl_easy_mix.setValue(85)
    win._apply_easy_style("natural")
    win.sl_easy_mix.setValue(100)
    app.processEvents()

    # Switch to Pro Studio -> verifies lazy construction & all Pro controls!
    win._set_ui_complexity(True)
    assert win._pro_built, "Pro Studio should now be constructed!"
    win.pro_tabs.setCurrentIndex(0)
    win._poll_telemetry()
    app.processEvents()
    shot2 = OUT_DIR / "pro-cleanup.png"
    win.grab().save(str(shot2))
    print(f"SAVED: {shot2}")

    # Pro Studio Tab 2: Parametric EQ & Pre/Post Spectrum
    win.pro_tabs.setCurrentIndex(1)
    win._poll_telemetry()
    app.processEvents()
    shot3 = OUT_DIR / "pro-eq.png"
    win.grab().save(str(shot3))
    print(f"SAVED: {shot3}")

    # Pro Studio Tab 3: Mastering, Macro Leveler, Band Punch & Dry/Wet
    win.pro_tabs.setCurrentIndex(2)
    win._poll_telemetry()
    app.processEvents()
    shot4 = OUT_DIR / "pro-mastering.png"
    win.grab().save(str(shot4))
    print(f"SAVED: {shot4}")

    # Multi-Track Stem Mixer View
    stems = generate_demo_ai_stems(duration_sec=6.0, sr=48000)
    eng.mixer.clear()
    for name, st_audio in stems.items():
        st = eng.mixer.add_stem(name, st_audio, 48000)
        if st.role == "Vocals":
            st.cleanup_amount = 0.55
        elif st.role == "Drums":
            st.cleanup_amount = 0.45
        elif st.role == "Synth/Keys":
            st.cleanup_amount = 0.35
    win.tabs.setCurrentIndex(1)
    win._finish_stems_load()
    app.processEvents()
    shot5 = OUT_DIR / "stem-mixer.png"
    win.grab().save(str(shot5))
    print(f"SAVED: {shot5}")

    win.close()
    print("UI_SMOKE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_smoke())
