"""
ZeroSheen — Effortless Zero-Jargon Easy Mode + Full Lazy-Loaded Pro Studio.

Memory-streamlined & beginner-friendly design:
  - Easy Mode (Default): Fits cleanly on one screen with zero audio-engineer jargon
    (no LUFS/dBTP/STFT/Vectorscope/Dither clutter). 1-click Styles, 4 plain-English sliders,
    Global Mix Strength, simple What-We-Fixed checklist, simple L/R volume bars, and MP3/WAV/FLAC Save.
  - Pro Studio (1 click): Lazily constructs the full surgical DSP workspace (Reverb Tail Tamer,
    Auto Tone-Match Tilt, Macro Section Leveler, Band-Targeted Punch, Per-Module Solo Listen,
    Interactive 8-Band EQ + Live Pre/Post FFT Spectrum, Full BS.1770/GR/Vectorscope Meters,
    Presets, Dither/Sample-Rate & HTML/JSON Reports) with ZERO lost functionality.
  - Disk-backed AudioBuffer loading so multi-minute tracks & stems stay light on RAM.
"""
from __future__ import annotations

import gc
import json
import threading
from pathlib import Path
from typing import Callable, TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QSlider,
    QTabWidget,
    QStackedWidget,
    QScrollArea,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QProgressBar,
    QListWidget,
    QListWidgetItem,
)

from zerosheen import APP_NAME, __version__
from zerosheen.params import (
    MasterParams,
    SOURCE_PROFILES,
    VOICINGS,
    LOUDNESS_TARGETS,
    SUPPORTED_EXTENSIONS,
    build_builtin_presets,
    default_eq_bands,
)
from zerosheen.ui.widgets import StudioSlider, ArtifactMetricCard
from zerosheen.ui.waveform_widget import WaveformWidget
from zerosheen.ui.mixer_widget import StemMixerWidget

if TYPE_CHECKING:
    from zerosheen.engine.analyzer import TrackAnalysis
    from zerosheen.engine.audio_engine import NativeAudioEngine
    from zerosheen.engine.exporter import ExportResult
    from zerosheen.ui.eq_spectrum_widget import EQSpectrumWidget
    from zerosheen.ui.meters_widget import MetersCanvas


PRESETS_FILE = Path.home() / ".zerosheen_presets.json"
_IMPORT_LOCK = threading.Lock()


class _WorkerThread(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)
    progress = Signal(float, str)

    def __init__(self, fn: Callable, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn(lambda p, msg="": self.progress.emit(float(p), str(msg)))
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} — Offline AI Song Cleaner & Mixer")
        self.resize(1260, 820)
        self.setMinimumSize(1000, 680)
        self.setAcceptDrops(True)

        self.engine: "NativeAudioEngine | None" = None
        self._pending_actions: list[Callable] = []
        self.params = MasterParams()
        self._base_auto_params = MasterParams()
        self.analysis: "TrackAnalysis | None" = None
        self.last_export_after: "TrackAnalysis | None" = None
        self.decisions: list[str] = []
        self.batch_files: list[Path] = []
        self._workers: list[_WorkerThread] = []

        self._pro_mode = False
        self._pro_built = False
        self._active_style = "natural"

        # Lazy-constructed Pro UI references
        self.eq_widget: "EQSpectrumWidget | None" = None
        self.meters_canvas: "MetersCanvas | None" = None

        self.builtin_presets = build_builtin_presets()
        self.user_presets = self._load_user_presets()

        self._build_ui()
        self._bind_shortcuts()
        self._sync_easy_macros_from_params()

        # 20 fps UI meter/playhead timer ONLY while audio is actively playing (0.0% idle CPU!)
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(50)
        self._ui_timer.timeout.connect(self._poll_telemetry)

        self.lbl_status.setText("Warming audio engine…")
        QTimer.singleShot(15, self._warmup_engine_async)

    def _warmup_engine_async(self) -> None:
        def job(prog):
            with _IMPORT_LOCK:
                from zerosheen.engine.audio_engine import NativeAudioEngine
                import zerosheen.dsp.audio_io
                import zerosheen.engine.analyzer
                import zerosheen.engine.exporter
                return NativeAudioEngine()

        def done(eng):
            if self.engine is None:
                self.engine = eng
                self.engine.volume = self.sl_vol.value() / 100.0
                self.engine.update_params(self.params)
                self.mixer_widget.set_mixer(self.engine.mixer)
            self.lbl_status.setText("Ready (Offline)")
            queued = list(self._pending_actions)
            self._pending_actions.clear()
            for fn in queued:
                fn()

        self._spawn(job, done)

    def _ensure_engine_sync(self) -> "NativeAudioEngine":
        if self.engine is None:
            with _IMPORT_LOCK:
                from zerosheen.engine.audio_engine import NativeAudioEngine
                self.engine = NativeAudioEngine()
                self.engine.volume = self.sl_vol.value() / 100.0
                self.engine.update_params(self.params)
                self.mixer_widget.set_mixer(self.engine.mixer)
        return self.engine

    # ===================== UI CONSTRUCTION =====================
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- Top Bar (Calm & Minimal in Easy Mode) ----
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        tl = QHBoxLayout(topbar)
        tl.setContentsMargins(16, 10, 16, 10)
        tl.setSpacing(10)

        brand_title = QLabel("ZeroSheen")
        brand_title.setObjectName("BrandTitle")
        badge = QLabel("OFFLINE")
        badge.setObjectName("OfflineBadge")
        tl.addWidget(brand_title)
        tl.addWidget(badge)
        tl.addSpacing(12)

        self.btn_mode_easy = QPushButton("Easy Mode")
        self.btn_mode_easy.setObjectName("ModePill")
        self.btn_mode_easy.setCheckable(True)
        self.btn_mode_easy.setChecked(True)
        self.btn_mode_easy.setToolTip("Simple, jargon-free 1-screen cleaner")
        self.btn_mode_easy.clicked.connect(lambda: self._set_ui_complexity(False))

        self.btn_mode_pro = QPushButton("Pro Studio")
        self.btn_mode_pro.setObjectName("ModePill")
        self.btn_mode_pro.setCheckable(True)
        self.btn_mode_pro.setToolTip("Unlock all surgical sliders, EQ, Reverb Tail Tamer, Leveler & Studio Meters")
        self.btn_mode_pro.clicked.connect(lambda: self._set_ui_complexity(True))

        tl.addWidget(self.btn_mode_easy)
        tl.addWidget(self.btn_mode_pro)
        tl.addStretch(1)

        # Pro-only header widgets (hidden in Easy Mode so topbar stays uncluttered!)
        self.cmb_presets = QComboBox()
        self.cmb_presets.setMinimumWidth(205)
        self._refresh_preset_combo()
        self.cmb_presets.currentIndexChanged.connect(self._on_preset_selected)
        self.cmb_presets.setVisible(False)
        tl.addWidget(self.cmb_presets)

        self.btn_save_preset = QPushButton("Save Preset")
        self.btn_save_preset.clicked.connect(self._save_current_preset)
        self.btn_save_preset.setVisible(False)
        tl.addWidget(self.btn_save_preset)

        btn_reset = QPushButton("Reset")
        btn_reset.setToolTip("Reset all adjustments back to neutral")
        btn_reset.clicked.connect(self._reset_neutral)
        tl.addWidget(btn_reset)
        root.addWidget(topbar)

        # ---- Main Workspace Tabs ----
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(14, 10, 14, 10)
        bl.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_single_tab(), "Fix a Song")
        self.mixer_widget = StemMixerWidget(None)
        self.mixer_widget.filesDropped.connect(self._load_stem_files)
        self.mixer_widget.loadDemoStemsRequested.connect(self._load_demo_stems)
        self.mixer_widget.exportMixRequested.connect(self._export_mixed_master)
        self.mixer_widget.stemsChanged.connect(self._on_stems_changed)
        self.tabs.addTab(self.mixer_widget, "Mix Stems (0)")
        self.tabs.addTab(self._build_batch_tab(), "Batch Folder (0)")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        bl.addWidget(self.tabs)
        root.addWidget(body, 1)

        # ---- Sticky Bottom Player Bar ----
        root.addWidget(self._build_transport_bar())

    def _build_single_tab(self) -> QWidget:
        outer = QWidget()
        ol = QHBoxLayout(outer)
        ol.setContentsMargins(0, 8, 0, 0)
        ol.setSpacing(12)

        # ---- Left Column ----
        left_col = QWidget()
        left = QVBoxLayout(left_col)
        left.setContentsMargins(0, 0, 0, 4)
        left.setSpacing(10)

        # 1. Clean Song Loader Card
        file_card = QFrame()
        file_card.setObjectName("Card")
        fl = QHBoxLayout(file_card)
        fl.setContentsMargins(14, 11, 14, 11)
        fl.setSpacing(10)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(2)
        self.lbl_track_name = QLabel("Drop any song here to make it sound clean & real")
        self.lbl_track_name.setObjectName("SectionTitle")
        self.lbl_track_stats = QLabel("Works with MP3, WAV, FLAC, M4A, OGG • Runs 100% offline on your PC")
        self.lbl_track_stats.setObjectName("Muted")
        meta_col.addWidget(self.lbl_track_name)
        meta_col.addWidget(self.lbl_track_stats)
        fl.addLayout(meta_col, 1)

        self.btn_open_file = QPushButton("Open Song")
        self.btn_open_file.setObjectName("PrimaryBtn")
        self.btn_open_file.clicked.connect(self._browse_single_file)

        self.btn_demo_track = QPushButton("Try Demo Song")
        self.btn_demo_track.clicked.connect(self._load_demo_track)

        self.btn_auto_real = QPushButton("Auto-Fix")
        self.btn_auto_real.setEnabled(False)
        self.btn_auto_real.setToolTip("Re-scan this song and pick the best automatic settings")
        self.btn_auto_real.clicked.connect(self._run_auto_derive)

        fl.addWidget(self.btn_open_file)
        fl.addWidget(self.btn_demo_track)
        fl.addWidget(self.btn_auto_real)
        left.addWidget(file_card)

        # 2. Waveform & Loop Player
        wf_card = QFrame()
        wf_card.setObjectName("Card")
        wfl = QVBoxLayout(wf_card)
        wfl.setContentsMargins(12, 8, 12, 9)
        wfl.setSpacing(5)
        wf_top = QHBoxLayout()
        wf_title = QLabel("Song Timeline")
        wf_title.setStyleSheet("font-weight: 700; font-size: 12.5px;")
        wf_hint = QLabel("Click anywhere to jump • Drag across a chorus to repeat it while adjusting")
        wf_hint.setObjectName("Muted")
        self.btn_clear_loop = QPushButton("Clear Loop")
        self.btn_clear_loop.setVisible(False)
        self.btn_clear_loop.clicked.connect(self._clear_loop)
        wf_top.addWidget(wf_title)
        wf_top.addWidget(wf_hint, 1)
        wf_top.addWidget(self.btn_clear_loop)
        wfl.addLayout(wf_top)

        self.waveform = WaveformWidget()
        self.waveform.seekRequested.connect(self._on_seek)
        self.waveform.loopChanged.connect(self._on_loop_changed)
        wfl.addWidget(self.waveform)
        left.addWidget(wf_card)

        # 3. Left Controls Stack: Page 0 = Easy Mode (built now), Page 1 = Pro Studio (built lazily!)
        self.mode_stack = QStackedWidget()
        self.mode_stack.addWidget(self._build_easy_controls_page())
        self._pro_placeholder = QWidget()
        self.mode_stack.addWidget(self._pro_placeholder)
        left.addWidget(self.mode_stack, 1)

        ol.addWidget(left_col, 1)

        # ---- Right Column: Stacked Easy Sidebar (Page 0) vs Pro Meters Sidebar (Page 1, lazy) ----
        right_col = QWidget()
        right_col.setFixedWidth(296)
        rl = QVBoxLayout(right_col)
        rl.setContentsMargins(0, 0, 0, 4)
        rl.setSpacing(10)

        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(self._build_easy_sidebar())
        self._pro_sidebar_placeholder = QWidget()
        self.right_stack.addWidget(self._pro_sidebar_placeholder)
        rl.addWidget(self.right_stack, 1)

        # Save Song Card (Always clean & accessible; Pro export tweaks hide cleanly in Easy Mode!)
        ecard = QFrame()
        ecard.setObjectName("Card")
        ecl = QVBoxLayout(ecard)
        ecl.setContentsMargins(12, 11, 12, 11)
        ecl.setSpacing(8)

        et = QLabel("3. Save Your Song")
        et.setObjectName("SectionTitle")
        ecl.addWidget(et)

        self.cmb_exp_fmt = QComboBox()
        self.cmb_exp_fmt.addItem("MP3 — Easy Sharing (320 kbps)", ("MP3", 320))
        self.cmb_exp_fmt.addItem("MP3 — Smaller File (192 kbps)", ("MP3", 192))
        self.cmb_exp_fmt.addItem("WAV — Studio Quality (24-bit)", ("WAV", 24))
        self.cmb_exp_fmt.addItem("WAV — Standard CD / Web (16-bit)", ("WAV", 16))
        self.cmb_exp_fmt.addItem("FLAC — Lossless (24-bit)", ("FLAC", 24))
        self.cmb_exp_fmt.addItem("WAV — Archival Float (32-bit)", ("WAV", 32))
        ecl.addWidget(self.cmb_exp_fmt)

        # Pro-only export options (hidden in Easy Mode!)
        self.pro_export_opts = QWidget()
        peo = QVBoxLayout(self.pro_export_opts)
        peo.setContentsMargins(0, 0, 0, 0)
        peo.setSpacing(6)
        self.cmb_exp_sr = QComboBox()
        self.cmb_exp_sr.addItem("Sample Rate: Same as Original", 0)
        self.cmb_exp_sr.addItem("Sample Rate: 48,000 Hz", 48000)
        self.cmb_exp_sr.addItem("Sample Rate: 44,100 Hz", 44100)
        self.chk_dither = QCheckBox("Apply Studio TPDF Dither")
        self.chk_dither.setChecked(True)
        peo.addWidget(self.cmb_exp_sr)
        peo.addWidget(self.chk_dither)
        self.pro_export_opts.setVisible(False)
        ecl.addWidget(self.pro_export_opts)

        self.exp_prog = QProgressBar()
        self.exp_prog.setRange(0, 100)
        self.exp_prog.setValue(0)
        self.exp_prog.setVisible(False)
        ecl.addWidget(self.exp_prog)

        self.btn_export = QPushButton("Save Fixed Song")
        self.btn_export.setObjectName("PrimaryBtn")
        self.btn_export.setMinimumHeight(38)
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_single_track)
        ecl.addWidget(self.btn_export)

        self.pro_report_row = QWidget()
        rr = QHBoxLayout(self.pro_report_row)
        rr.setContentsMargins(0, 0, 0, 0)
        self.btn_rep_html = QPushButton("HTML Report")
        self.btn_rep_html.setEnabled(False)
        self.btn_rep_html.clicked.connect(self._export_html_report)
        self.btn_rep_json = QPushButton("JSON")
        self.btn_rep_json.setEnabled(False)
        self.btn_rep_json.clicked.connect(self._export_json_report)
        rr.addWidget(self.btn_rep_html, 2)
        rr.addWidget(self.btn_rep_json, 1)
        self.pro_report_row.setVisible(False)
        ecl.addWidget(self.pro_report_row)

        rl.addWidget(ecard)
        ol.addWidget(right_col)

        return outer

    def _build_easy_controls_page(self) -> QWidget:
        """Ultra-clean, zero-jargon 1-screen view for everyday users."""
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # Step 1: 5 Big Everyday Sound Style Cards
        style_card = QFrame()
        style_card.setObjectName("CleanupRack")
        stl = QVBoxLayout(style_card)
        stl.setContentsMargins(14, 12, 14, 12)
        stl.setSpacing(9)

        st_hdr = QHBoxLayout()
        st_title = QLabel("1. Pick a Sound Style")
        st_title.setObjectName("SectionTitle")
        st_sub = QLabel("Try clicking these while your song plays")
        st_sub.setObjectName("Muted")
        st_hdr.addWidget(st_title)
        st_hdr.addStretch(1)
        st_hdr.addWidget(st_sub)
        stl.addLayout(st_hdr)

        style_row = QHBoxLayout()
        style_row.setSpacing(8)
        self._style_buttons: dict[str, QPushButton] = {}
        styles = [
            ("natural", "Natural && Real\nBest all-around fix"),
            ("clear", "Clear Vocals\nLifts haze && echo"),
            ("warm", "Warm && Smooth\nSoftens harsh highs"),
            ("club", "Radio Ready\nLouder && punchier"),
            ("raw", "Fix Noise Only\nKeep exact tone"),
        ]
        for key, text in styles:
            btn = QPushButton(text)
            btn.setObjectName("StyleCard")
            btn.setCheckable(True)
            btn.setChecked(key == "natural")
            btn.setMinimumHeight(56)
            btn.clicked.connect(lambda _=False, k=key: self._apply_easy_style(k))
            self._style_buttons[key] = btn
            style_row.addWidget(btn)
        stl.addLayout(style_row)
        lay.addWidget(style_card)

        # Step 2: 4 Plain-English Sliders + Overall Mix Strength
        macro_card = QFrame()
        macro_card.setObjectName("Card")
        mcl = QVBoxLayout(macro_card)
        mcl.setContentsMargins(14, 12, 14, 14)
        mcl.setSpacing(10)

        mc_hdr = QHBoxLayout()
        mc_title = QLabel("2. Easy Sound Controls")
        mc_title.setObjectName("SectionTitle")
        mc_hint = QLabel("Double-click any slider to reset it")
        mc_hint.setObjectName("Muted")
        mc_hdr.addWidget(mc_title)
        mc_hdr.addStretch(1)
        mc_hdr.addWidget(mc_hint)
        mcl.addLayout(mc_hdr)

        mg = QGridLayout()
        mg.setSpacing(10)

        self.sl_m_cleanup = StudioSlider(
            "Fix AI Noise & Echo",
            "Removes metallic shimmer, digital fuzz, and washed-out room echo",
            0, 100, 60, 1, lambda v: f"{v:.0f}%", accent="cyan", highlight=True,
        )
        self.sl_m_realism = StudioSlider(
            "Warmth & Realism",
            "Adds natural studio warmth, crisp natural air, and live drum punch",
            0, 100, 50, 1, lambda v: f"{v:.0f}%", accent="amber",
        )
        self.sl_m_tone = StudioSlider(
            "Bass ↔ Clarity",
            "Slide left for warmer bass — slide right for brighter, clearer vocals",
            -100, 100, 0, 1,
            lambda v: "Balanced" if abs(v) < 6 else (f"Warmer {abs(v):.0f}%" if v < 0 else f"Clearer +{v:.0f}%"),
            accent="cyan",
        )
        self.sl_m_loud = StudioSlider(
            "Volume & Evenness",
            "Evens out quiet/loud sections and raises volume safely without distortion",
            0, 100, 50, 1, lambda v: f"{v:.0f}%", accent="amber",
        )

        for idx, sl in enumerate([self.sl_m_cleanup, self.sl_m_realism, self.sl_m_tone, self.sl_m_loud]):
            sl.valueChanged.connect(self._on_easy_macro_changed)
            mg.addWidget(sl, idx // 2, idx % 2)
        mcl.addLayout(mg)

        # Global Overall Strength (Dry/Wet Mix) — super intuitive!
        mix_box = QFrame()
        mix_box.setObjectName("InsetBox")
        mix_l = QHBoxLayout(mix_box)
        mix_l.setContentsMargins(12, 8, 12, 8)
        mix_l.setSpacing(10)
        mix_lbl = QLabel("Overall Strength")
        mix_lbl.setStyleSheet("font-weight: 700; font-size: 12px; background: transparent;")
        mix_desc = QLabel("Blend between original and fixed")
        mix_desc.setObjectName("Muted")
        mix_desc.setStyleSheet("font-size: 11px; color: #7d8da6; background: transparent;")
        self.sl_easy_mix = QSlider(Qt.Orientation.Horizontal)
        self.sl_easy_mix.setRange(0, 100)
        self.sl_easy_mix.setValue(100)
        self.sl_easy_mix.setFixedWidth(180)
        self.lbl_easy_mix = QLabel("100%")
        self.lbl_easy_mix.setObjectName("MonoValCyan")
        self.lbl_easy_mix.setStyleSheet("background: transparent;")
        self.lbl_easy_mix.setFixedWidth(40)
        self.sl_easy_mix.valueChanged.connect(self._on_easy_mix_changed)

        mix_l.addWidget(mix_lbl)
        mix_l.addWidget(mix_desc, 1)
        mix_l.addWidget(self.sl_easy_mix)
        mix_l.addWidget(self.lbl_easy_mix)
        mcl.addWidget(mix_box)

        mcl.addStretch(1)
        lay.addWidget(macro_card, 1)
        return page

    def _build_easy_sidebar(self) -> QWidget:
        """Calm, friendly right panel for Easy Mode — plain English summary + simple volume bars."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # Plain-English "What We Fixed" Card
        fix_card = QFrame()
        fix_card.setObjectName("Card")
        fl = QVBoxLayout(fix_card)
        fl.setContentsMargins(13, 12, 13, 12)
        fl.setSpacing(8)

        ft = QLabel("What We Fixed")
        ft.setObjectName("SectionTitle")
        fl.addWidget(ft)

        self.lbl_easy_fixes = QLabel("Open a song (or try the demo) and ZeroSheen will automatically scan and clean up AI artifacts for you.")
        self.lbl_easy_fixes.setWordWrap(True)
        self.lbl_easy_fixes.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_easy_fixes.setMinimumHeight(110)
        self.lbl_easy_fixes.setStyleSheet("color: #b7c6db; font-size: 12px; background: transparent;")
        fl.addWidget(self.lbl_easy_fixes)
        lay.addWidget(fix_card)

        # Simple Safe-Volume Bars (Zero scary engineering graphs!)
        lvl_card = QFrame()
        lvl_card.setObjectName("Card")
        ll = QVBoxLayout(lvl_card)
        ll.setContentsMargins(13, 11, 13, 11)
        ll.setSpacing(7)

        lh = QHBoxLayout()
        lt = QLabel("Volume Check")
        lt.setObjectName("SectionTitle")
        self.lbl_easy_safe = QLabel("Safe ✓")
        self.lbl_easy_safe.setObjectName("OfflineBadge")
        lh.addWidget(lt)
        lh.addStretch(1)
        lh.addWidget(self.lbl_easy_safe)
        ll.addLayout(lh)

        self.bar_easy_l = self._make_simple_bar(ll, "Left")
        self.bar_easy_r = self._make_simple_bar(ll, "Right")

        tip = QLabel("Press Space to play, switch between Fixed & Original below, or click 'Hear Removed Noise' to hear only the AI glitches being removed.")
        tip.setObjectName("Muted")
        tip.setWordWrap(True)
        ll.addWidget(tip)
        lay.addWidget(lvl_card)

        lay.addStretch(1)
        return w

    def _make_simple_bar(self, parent_lay: QVBoxLayout, label: str) -> QProgressBar:
        row = QHBoxLayout()
        row.setSpacing(8)
        lbl = QLabel(label)
        lbl.setFixedWidth(36)
        lbl.setStyleSheet("font-size: 11.5px; color: #8c9db8; background: transparent;")
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(8)
        bar.setStyleSheet(
            "QProgressBar { background-color: #0d111b; border: 1px solid #1f2a40; border-radius: 4px; }"
            "QProgressBar::chunk { background-color: #10b981; border-radius: 3px; }"
        )
        row.addWidget(lbl)
        row.addWidget(bar, 1)
        parent_lay.addLayout(row)
        return bar

    # ===================== LAZY PRO STUDIO CONSTRUCTION =====================
    def _ensure_pro_ui_built(self) -> None:
        """Build heavy Pro widgets ONLY when the user actually switches to Pro Studio (saves RAM!)."""
        if self._pro_built:
            return
        from zerosheen.ui.eq_spectrum_widget import EQSpectrumWidget
        from zerosheen.ui.meters_widget import MetersCanvas

        # 1. Build Left Pro Sub-Tabs
        pro_page = QWidget()
        lay = QVBoxLayout(pro_page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        smart_card = QFrame()
        smart_card.setObjectName("Card")
        sl = QHBoxLayout(smart_card)
        sl.setContentsMargins(12, 8, 12, 8)
        sl.setSpacing(10)

        self.cmb_source = QComboBox()
        for k, v in SOURCE_PROFILES.items():
            self.cmb_source.addItem(v, k)
        self.cmb_voicing = QComboBox()
        for k, v in VOICINGS.items():
            self.cmb_voicing.addItem(v, k)
        self.cmb_target = QComboBox()
        for k, v in LOUDNESS_TARGETS.items():
            self.cmb_target.addItem(v["label"], k)

        for lbl_txt, cmb in [("Source:", self.cmb_source), ("Voicing:", self.cmb_voicing), ("Target:", self.cmb_target)]:
            l = QLabel(lbl_txt)
            l.setObjectName("Muted")
            sl.addWidget(l)
            sl.addWidget(cmb, 1)
            cmb.currentIndexChanged.connect(self._on_smart_profile_changed)
        lay.addWidget(smart_card)

        self.pro_tabs = QTabWidget()

        # ---- Pro Tab 1: AI Cleanup & Reverb Tail Tamer ----
        t_clean_scroll = QScrollArea()
        t_clean_scroll.setWidgetResizable(True)
        t_clean = QWidget()
        cl = QVBoxLayout(t_clean)
        cl.setContentsMargins(0, 8, 4, 8)
        cl.setSpacing(9)

        clean_rack = QFrame()
        clean_rack.setObjectName("CleanupRack")
        crl = QVBoxLayout(clean_rack)
        crl.setContentsMargins(14, 11, 14, 11)
        crl.setSpacing(9)

        cr_top = QHBoxLayout()
        self.chk_cleanup = QCheckBox("AI Artifact Cleanup && Reverb Tail Tamer")
        self.chk_cleanup.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        self.chk_cleanup.setChecked(True)
        self.chk_cleanup.toggled.connect(self._on_pro_param_changed)

        self.cmb_fft = QComboBox()
        self.cmb_fft.addItem("2048-pt Fast", 2048)
        self.cmb_fft.addItem("4096-pt Surgical", 4096)
        self.cmb_fft.currentIndexChanged.connect(self._on_pro_param_changed)

        cr_top.addWidget(self.chk_cleanup)
        cr_top.addStretch(1)
        cr_top.addWidget(QLabel("Solo Band:"))
        self.cmb_solo = QComboBox()
        self.cmb_solo.addItem("Off (Full Mix)", "none")
        self.cmb_solo.addItem("Solo Shimmer (6–16 kHz)", "shimmer")
        self.cmb_solo.addItem("Solo Haze/Fog (350–3.5k)", "defog")
        self.cmb_solo.addItem("Solo Reverb Tail (250–6.5k)", "tail")
        self.cmb_solo.addItem("Solo Low Mud (100–400 Hz)", "mud")
        self.cmb_solo.currentIndexChanged.connect(self._on_pro_param_changed)
        cr_top.addWidget(self.cmb_solo)
        cr_top.addWidget(self.cmb_fft)
        crl.addLayout(cr_top)

        cg = QGridLayout()
        cg.setSpacing(8)
        self.sl_shimmer = StudioSlider("HF Shimmer Remove", "6–16 kHz metallic swirl", 0, 100, 45, 1, lambda v: f"{v:.0f}%")
        self.sl_defog = StudioSlider("Spectral De-Fog", "Midrange diffusion haze", 0, 100, 35, 1, lambda v: f"{v:.0f}%")
        self.sl_res = StudioSlider("Resonance Tamer", "Harsh whistling peaks", 0, 100, 35, 1, lambda v: f"{v:.0f}%")
        self.sl_phase = StudioSlider("Phase Stabilizer", "Vocoder stereo wobble", 0, 100, 25, 1, lambda v: f"{v:.0f}%")
        self.sl_tail = StudioSlider("Reverb Tail Tamer", "Tightens AI vocal echo tails", 0, 100, 25, 1, lambda v: f"{v:.0f}%", highlight=True)
        self.sl_tail_rel = StudioSlider("Tail Decay Window", "Reverb memory release", 60, 360, 160, 10, lambda v: f"{v:.0f} ms")
        self.sl_tprot = StudioSlider("Transient Protect", "Keeps drums & hats crisp", 0, 100, 75, 1, lambda v: f"{v:.0f}%")
        self.sl_deess = StudioSlider("Split De-Esser", "4–9 kHz vocal sibilance", 0, 100, 25, 1, lambda v: f"{v:.0f}%")
        self.sl_deess_f = StudioSlider("De-Ess Center", "Detector frequency", 4000, 9500, 6500, 100, lambda v: f"{v/1000:.1f} kHz")
        self.sl_air = StudioSlider("Clean Air Restore", "Natural analog sheen >7.5 kHz", 0, 100, 20, 1, lambda v: f"{v:.0f}%", highlight=True)

        pro_clean_sliders = [
            self.sl_shimmer, self.sl_defog, self.sl_res, self.sl_phase, self.sl_tail,
            self.sl_tail_rel, self.sl_tprot, self.sl_deess, self.sl_deess_f, self.sl_air,
        ]
        for idx, s in enumerate(pro_clean_sliders):
            s.valueChanged.connect(self._on_pro_param_changed)
            cg.addWidget(s, idx // 5, idx % 5)
        crl.addLayout(cg)
        cl.addWidget(clean_rack)

        # 6-Metric Scanner Details
        scan_card = QFrame()
        scan_card.setObjectName("Card")
        scl = QVBoxLayout(scan_card)
        scl.setContentsMargins(12, 10, 12, 10)
        scl.setSpacing(7)
        mgrid = QGridLayout()
        mgrid.setSpacing(7)
        self.mc_shimmer = ArtifactMetricCard("HF Metallic Shimmer", "6–16 kHz cymbal swirl")
        self.mc_fog = ArtifactMetricCard("Mid Spectral Fog", "350 Hz–3.5 kHz haze")
        self.mc_res = ArtifactMetricCard("Harsh Resonances", "1.5–9 kHz ringing")
        self.mc_phase = ArtifactMetricCard("Vocoder Phase Wobble", "2–14 kHz phase jitter")
        self.mc_mud = ArtifactMetricCard("Low-End Mud & Sub", "20–300 Hz boom/phase")
        self.mc_trans = ArtifactMetricCard("Transient Blur", "Flattened attacks")
        for idx, card in enumerate([self.mc_shimmer, self.mc_fog, self.mc_res, self.mc_phase, self.mc_mud, self.mc_trans]):
            mgrid.addWidget(card, idx // 3, idx % 3)
        scl.addLayout(mgrid)
        self.lbl_decisions = QLabel("Load a track to see full diagnostic reasoning.")
        self.lbl_decisions.setWordWrap(True)
        self.lbl_decisions.setStyleSheet("color: #9bb0cc; font-size: 11.5px;")
        scl.addWidget(self.lbl_decisions)
        cl.addWidget(scan_card)
        cl.addStretch(1)
        t_clean_scroll.setWidget(t_clean)
        self.pro_tabs.addTab(t_clean_scroll, "AI Cleanup && Reverb")

        # ---- Pro Tab 2: EQ, Auto Tone Match & Live Pre/Post Spectrum ----
        t_eq = QWidget()
        el = QVBoxLayout(t_eq)
        el.setContentsMargins(0, 8, 0, 0)
        el.setSpacing(8)
        eq_card = QFrame()
        eq_card.setObjectName("Card")
        eql = QVBoxLayout(eq_card)
        eql.setContentsMargins(14, 11, 14, 12)
        eql.setSpacing(8)

        eq_top = QHBoxLayout()
        self.chk_eq = QCheckBox("Parametric EQ && Pre/Post Spectrum")
        self.chk_eq.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        self.chk_eq.setChecked(True)
        self.chk_eq.toggled.connect(self._on_pro_param_changed)
        self.lbl_eq_hover = QLabel("Drag any band • Wheel adjusts Q • Double-click resets")
        self.lbl_eq_hover.setObjectName("MonoValCyan")
        btn_flat_eq = QPushButton("Flatten EQ")
        btn_flat_eq.clicked.connect(self._flatten_eq)
        eq_top.addWidget(self.chk_eq)
        eq_top.addStretch(1)
        eq_top.addWidget(self.lbl_eq_hover)
        eq_top.addWidget(btn_flat_eq)
        eql.addLayout(eq_top)

        self.eq_widget = EQSpectrumWidget()
        self.eq_widget.setMinimumHeight(230)
        self.eq_widget.bandsChanged.connect(self._on_eq_dragged)
        self.eq_widget.hoverTextChanged.connect(self.lbl_eq_hover.setText)
        eql.addWidget(self.eq_widget, 1)

        tm_row = QHBoxLayout()
        tm_row.setSpacing(8)
        self.sl_tone_match = StudioSlider("Auto Tone Match", "Blends toward -4.5 dB/oct studio curve", 0, 100, 50, 1, lambda v: f"{v:.0f}%", accent="cyan")
        self.sl_tone_tilt = StudioSlider("Studio Tilt Curve", "Warm (-) vs. Bright (+) spectral tilt", -4.5, 4.5, 0.0, 0.1, lambda v: f"{v:+.1f} dB", accent="cyan")
        self.sl_tone_match.valueChanged.connect(self._on_pro_param_changed)
        self.sl_tone_tilt.valueChanged.connect(self._on_pro_param_changed)
        tm_row.addWidget(self.sl_tone_match)
        tm_row.addWidget(self.sl_tone_tilt)
        eql.addLayout(tm_row)
        el.addWidget(eq_card, 1)
        self.pro_tabs.addTab(t_eq, "EQ && Tone Match")

        # ---- Pro Tab 3: Mastering, Macro Leveler, Band Punch & Dry/Wet ----
        t_master_scroll = QScrollArea()
        t_master_scroll.setWidgetResizable(True)
        t_master = QWidget()
        ml = QVBoxLayout(t_master)
        ml.setContentsMargins(0, 8, 4, 8)
        master_rack = QFrame()
        master_rack.setObjectName("MasterRack")
        mrl = QVBoxLayout(master_rack)
        mrl.setContentsMargins(14, 12, 14, 12)
        mrl.setSpacing(10)

        mr_top = QHBoxLayout()
        self.chk_master = QCheckBox("Mastering Dynamics, Leveler && Stereo")
        self.chk_master.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        self.chk_master.setChecked(True)
        self.chk_master.toggled.connect(self._on_pro_param_changed)
        mr_top.addWidget(self.chk_master)
        mr_top.addStretch(1)

        mr_top.addWidget(QLabel("Punch Band:"))
        self.cmb_punch_band = QComboBox()
        self.cmb_punch_band.addItem("Full Mix", "full")
        self.cmb_punch_band.addItem("Low Kick (<220 Hz)", "low")
        self.cmb_punch_band.addItem("Snare / Vox (220–4k)", "snare")
        self.cmb_punch_band.addItem("High Hats (>4 kHz)", "high")
        self.cmb_punch_band.currentIndexChanged.connect(self._on_pro_param_changed)
        mr_top.addWidget(self.cmb_punch_band)

        mr_top.addWidget(QLabel("Color:"))
        self.cmb_sat_mode = QComboBox()
        self.cmb_sat_mode.addItem("Warm Tape", "tape")
        self.cmb_sat_mode.addItem("Triode Tube", "tube")
        self.cmb_sat_mode.addItem("Clean", "clean")
        self.cmb_sat_mode.currentIndexChanged.connect(self._on_pro_param_changed)
        mr_top.addWidget(self.cmb_sat_mode)
        mrl.addLayout(mr_top)

        mg = QGridLayout()
        mg.setSpacing(8)
        self.sl_leveler = StudioSlider("Macro Leveler", "Evens verse vs. chorus loudness", 0, 100, 45, 1, lambda v: f"{v:.0f}%", accent="amber", highlight=True)
        self.sl_attack = StudioSlider("Punch Attack", "Drum/pluck transient snap", -100, 100, 0, 1, lambda v: f"{v:+.0f}%", accent="amber")
        self.sl_sustain = StudioSlider("Punch Sustain", "Tighten / open tails", -100, 100, 0, 1, lambda v: f"{v:+.0f}%", accent="amber")
        self.sl_sub = StudioSlider("Sub-Bass Warmth", "Low fundamental weight", 0, 100, 0, 1, lambda v: f"{v:.0f}%", accent="amber")
        self.sl_width = StudioSlider("Stereo Width", "Mid/Side stage width", 0, 200, 100, 1, lambda v: f"{v:.0f}%", accent="amber")
        self.sl_bmono = StudioSlider("Bass Mono", "Center sub phase below", 0, 220, 120, 5, lambda v: "Off" if v < 40 else f"{v:.0f} Hz", accent="amber")
        self.sl_drive = StudioSlider("Input Drive", "Push into glue & limiter", -6.0, 14.0, 0.0, 0.1, lambda v: f"{v:+.1f} dB", accent="amber")
        self.sl_comp = StudioSlider("4-Band Glue", "Multiband compressor", 0, 100, 30, 1, lambda v: f"{v:.0f}%", accent="amber")
        self.sl_sat = StudioSlider("Analog Saturation", "2x oversampled warmth", 0, 100, 15, 1, lambda v: f"{v:.0f}%", accent="amber")
        self.sl_ceil = StudioSlider("True-Peak Ceiling", "4x BS.1770 ceiling", -3.0, -0.1, -1.0, 0.1, lambda v: f"{v:.1f} dBTP", accent="amber")
        self.sl_pro_mix = StudioSlider("Global Dry/Wet", "Parallel blend (0=Dry, 100=Wet)", 0, 100, 100, 1, lambda v: f"{v:.0f}%", accent="cyan")

        pro_master_sliders = [
            self.sl_leveler, self.sl_attack, self.sl_sustain, self.sl_sub,
            self.sl_width, self.sl_bmono, self.sl_drive, self.sl_comp,
            self.sl_sat, self.sl_ceil, self.sl_pro_mix,
        ]
        for idx, s in enumerate(pro_master_sliders):
            s.valueChanged.connect(self._on_pro_param_changed)
            mg.addWidget(s, idx // 4, idx % 4)
        mrl.addLayout(mg)
        mrl.addStretch(1)
        ml.addWidget(master_rack)
        t_master_scroll.setWidget(t_master)
        self.pro_tabs.addTab(t_master_scroll, "Mastering && Leveler")

        lay.addWidget(self.pro_tabs, 1)

        # Swap left placeholder with real Pro page
        self.mode_stack.removeWidget(self._pro_placeholder)
        self._pro_placeholder.deleteLater()
        self.mode_stack.insertWidget(1, pro_page)

        # 2. Build Right Pro Metering Sidebar (LUFS, True Peak, Leveler, GR, Vectorscope)
        pro_side_wrap = QWidget()
        psl = QVBoxLayout(pro_side_wrap)
        psl.setContentsMargins(0, 0, 0, 0)
        psl.setSpacing(0)

        pro_side = QFrame()
        pro_side.setObjectName("Card")
        mcl = QVBoxLayout(pro_side)
        mcl.setContentsMargins(12, 10, 12, 10)
        mcl.setSpacing(7)

        mh = QHBoxLayout()
        mt = QLabel("Studio Meters")
        mt.setObjectName("SectionTitle")
        mt.setStyleSheet("background: transparent;")
        self.lbl_pro_mode_badge = QLabel("FIXED")
        self.lbl_pro_mode_badge.setObjectName("OfflineBadge")
        mh.addWidget(mt)
        mh.addStretch(1)
        mh.addWidget(self.lbl_pro_mode_badge)
        mcl.addLayout(mh)

        lgrid = QGridLayout()
        lgrid.setSpacing(6)
        self.lbl_m_short = self._make_lufs_tile(lgrid, 0, 0, "SHORT-TERM", "LUFS")
        self.lbl_m_tp = self._make_lufs_tile(lgrid, 0, 1, "TRUE PEAK", "dBTP")
        self.lbl_m_int = self._make_lufs_tile(lgrid, 1, 0, "INTEGRATED", "LUFS")
        self.lbl_m_gr = self._make_lufs_tile(lgrid, 1, 1, "LIM / LEV", "dB", amber=True)
        mcl.addLayout(lgrid)

        self.meters_canvas = MetersCanvas()
        self.meters_canvas.setFixedHeight(175)
        mcl.addWidget(self.meters_canvas)

        psl.addWidget(pro_side)
        psl.addStretch(1)

        self.right_stack.removeWidget(self._pro_sidebar_placeholder)
        self._pro_sidebar_placeholder.deleteLater()
        self.right_stack.insertWidget(1, pro_side_wrap)

        self._pro_built = True

        # Populate with current analysis & params immediately!
        if self.analysis is not None:
            self._update_pro_scanner_cards(self.analysis)
            self.eq_widget.set_artifact_hotspots(self.analysis.spec_freqs, self.analysis.hotspot_freqs_score)
        self._sync_pro_widgets_from_params()

    def _make_lufs_tile(self, grid: QGridLayout, r: int, c: int, label: str, unit: str, amber: bool = False) -> QLabel:
        box = QFrame()
        box.setObjectName("InsetBox")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(0)
        lt = QLabel(label)
        lt.setStyleSheet("font-size: 9px; font-weight: 700; color: #6e7f9a; background: transparent;")
        lv = QLabel("-∞" if not amber else "0.0")
        lv.setStyleSheet(
            f"font-family: Consolas, monospace; font-size: 15.5px; font-weight: 700; "
            f"color: {'#f59e0b' if amber else '#e8eef7'}; background: transparent;"
        )
        lu = QLabel(unit)
        lu.setStyleSheet("font-family: Consolas, monospace; font-size: 9px; color: #62718a; background: transparent;")
        lay.addWidget(lt)
        lay.addWidget(lv)
        lay.addWidget(lu)
        grid.addWidget(box, r, c)
        return lv

    def _build_batch_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(10)

        hdr = QFrame()
        hdr.setObjectName("Card")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(14, 11, 14, 11)
        txt = QVBoxLayout()
        t1 = QLabel("Fix Multiple Songs Offline")
        t1.setObjectName("SectionTitle")
        t2 = QLabel("Drop a whole album or folder — each song streams straight to disk with minimal RAM.")
        t2.setObjectName("Muted")
        txt.addWidget(t1)
        txt.addWidget(t2)
        hl.addLayout(txt, 1)

        self.cmb_batch_mode = QComboBox()
        self.cmb_batch_mode.addItem("Auto-Fix Each Song", "auto")
        self.cmb_batch_mode.addItem("Use Current Settings", "current")

        btn_add = QPushButton("+ Add Songs")
        btn_add.clicked.connect(self._browse_batch_files)
        self.btn_run_batch = QPushButton("Process All Songs")
        self.btn_run_batch.setObjectName("PrimaryBtn")
        self.btn_run_batch.setEnabled(False)
        self.btn_run_batch.clicked.connect(self._run_batch_queue)
        btn_clr = QPushButton("Clear")
        btn_clr.clicked.connect(self._clear_batch)

        hl.addWidget(self.cmb_batch_mode)
        hl.addWidget(btn_add)
        hl.addWidget(self.btn_run_batch)
        hl.addWidget(btn_clr)
        lay.addWidget(hdr)

        self.batch_list = QListWidget()
        self.batch_list.setStyleSheet("QListWidget { background-color: #141a28; border: 1px solid #222c40; border-radius: 10px; padding: 8px; } QListWidget::item { padding: 8px; border-bottom: 1px solid #1e273a; }")
        lay.addWidget(self.batch_list, 1)

        self.batch_prog = QProgressBar()
        self.batch_prog.setRange(0, 100)
        self.batch_prog.setValue(0)
        self.batch_prog.setVisible(False)
        lay.addWidget(self.batch_prog)
        return w

    def _build_transport_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TransportBar")
        bar.setFixedHeight(62)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 8, 16, 8)
        lay.setSpacing(10)

        self.btn_play = QPushButton("▶  Play")
        self.btn_play.setObjectName("PrimaryBtn")
        self.btn_play.setFixedWidth(92)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._toggle_play)

        self.btn_stop = QPushButton("■ Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_playback)

        self.btn_loop = QPushButton("↻ Loop")
        self.btn_loop.setObjectName("LoopBtn")
        self.btn_loop.setCheckable(True)
        self.btn_loop.setEnabled(False)
        self.btn_loop.toggled.connect(self._on_loop_btn)

        self.lbl_time = QLabel("00:00.0 / 00:00.0")
        self.lbl_time.setObjectName("Timecode")

        lay.addWidget(self.btn_play)
        lay.addWidget(self.btn_stop)
        lay.addWidget(self.btn_loop)
        lay.addWidget(self.lbl_time)
        lay.addStretch(1)

        # Just 3 super-clear listening pills (zero redundant buttons!)
        self.btn_ab_wet = QPushButton("Fixed")
        self.btn_ab_wet.setObjectName("ABBtn")
        self.btn_ab_wet.setCheckable(True)
        self.btn_ab_wet.setChecked(True)
        self.btn_ab_wet.setEnabled(False)
        self.btn_ab_wet.setToolTip("Listen to the cleaned song (Shortcut: A)")
        self.btn_ab_wet.clicked.connect(lambda: self._set_monitor_mode("wet"))

        self.btn_ab_dry = QPushButton("Original")
        self.btn_ab_dry.setObjectName("ABBtn")
        self.btn_ab_dry.setCheckable(True)
        self.btn_ab_dry.setEnabled(False)
        self.btn_ab_dry.setToolTip("Listen to the original song at matched loudness (Shortcut: A)")
        self.btn_ab_dry.clicked.connect(lambda: self._set_monitor_mode("dry"))

        self.btn_tp_delta = QPushButton("Hear Removed Noise")
        self.btn_tp_delta.setObjectName("DeltaBtn")
        self.btn_tp_delta.setCheckable(True)
        self.btn_tp_delta.setEnabled(False)
        self.btn_tp_delta.setToolTip("Hear ONLY the metallic shimmer, haze, and echo being removed (Shortcut: D)")
        self.btn_tp_delta.toggled.connect(self._on_delta_toggled)

        lay.addWidget(self.btn_ab_wet)
        lay.addWidget(self.btn_ab_dry)
        lay.addWidget(self.btn_tp_delta)
        lay.addStretch(1)

        lay.addWidget(QLabel("Vol"))
        self.sl_vol = QSlider(Qt.Orientation.Horizontal)
        self.sl_vol.setRange(0, 100)
        self.sl_vol.setValue(90)
        self.sl_vol.setFixedWidth(92)
        self.sl_vol.valueChanged.connect(lambda v: setattr(self.engine, "volume", v / 100.0) if self.engine else None)
        lay.addWidget(self.sl_vol)

        self.lbl_status = QLabel("Ready (Offline)")
        self.lbl_status.setObjectName("MonoValCyan")
        self.lbl_status.setMinimumWidth(135)
        self.lbl_status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.lbl_status)

        return bar

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(self._toggle_play)
        QShortcut(QKeySequence("A"), self).activated.connect(self._toggle_ab_shortcut)
        QShortcut(QKeySequence("D"), self).activated.connect(lambda: self.btn_tp_delta.toggle() if self.btn_tp_delta.isEnabled() else None)
        QShortcut(QKeySequence("L"), self).activated.connect(lambda: self.btn_loop.toggle() if self.btn_loop.isEnabled() else None)

    def _set_ui_complexity(self, pro: bool) -> None:
        self._pro_mode = bool(pro)
        if pro:
            self._ensure_pro_ui_built()
        self.btn_mode_easy.setChecked(not pro)
        self.btn_mode_pro.setChecked(pro)
        self.mode_stack.setCurrentIndex(1 if pro else 0)
        self.right_stack.setCurrentIndex(1 if pro else 0)
        self.cmb_presets.setVisible(pro)
        self.btn_save_preset.setVisible(pro)
        self.pro_export_opts.setVisible(pro)
        self.pro_report_row.setVisible(pro)
        if not pro and self.params.solo_module != "none":
            self.params.solo_module = "none"
            if self.engine is not None:
                self.engine.update_params(self.params)
        if self.engine is not None:
            self.engine.vis_enabled = pro
        self._sync_ui_from_params()

    # ===================== EASY MODE STYLES & MACROS =====================
    def _apply_easy_style(self, style_key: str) -> None:
        self._active_style = style_key
        for k, btn in self._style_buttons.items():
            btn.setChecked(k == style_key)

        voicing_map = {
            "natural": ("natural", "streaming"),
            "clear": ("clear", "streaming"),
            "warm": ("warm", "streaming"),
            "club": ("bright", "club"),
            "raw": ("raw", "preserve"),
        }
        voicing, target = voicing_map.get(style_key, ("natural", "streaming"))
        self.params.voicing = voicing
        self.params.target = target

        if self._pro_built:
            self.cmb_voicing.blockSignals(True)
            self.cmb_target.blockSignals(True)
            iv = self.cmb_voicing.findData(voicing)
            if iv >= 0:
                self.cmb_voicing.setCurrentIndex(iv)
            it = self.cmb_target.findData(target)
            if it >= 0:
                self.cmb_target.setCurrentIndex(it)
            self.cmb_voicing.blockSignals(False)
            self.cmb_target.blockSignals(False)

        if self.analysis is not None:
            self._run_auto_derive()
        else:
            self._sync_ui_from_params()
            if self.engine is not None:
                self.engine.update_params(self.params)

    def _on_easy_mix_changed(self, v: int) -> None:
        self.lbl_easy_mix.setText(f"{v}%")
        self.params.mix = v / 100.0
        if self._pro_built:
            self.sl_pro_mix.set_value(float(v))
        if self.engine is not None:
            self.engine.update_params(self.params)

    def _on_easy_macro_changed(self) -> None:
        """Map the 4 plain-English sliders smoothly onto all underlying DSP stages (zero glitches)."""
        base = self._base_auto_params
        clean_ratio = self.sl_m_cleanup.value() / 100.0
        real_ratio = self.sl_m_realism.value() / 100.0
        tone = self.sl_m_tone.value() / 100.0        # -1 warm .. +1 clear/bright
        loud_ratio = self.sl_m_loud.value() / 100.0  # 0 gentle .. 1 punchy/even

        c = self.params.cleanup
        bc = base.cleanup
        c.enabled = clean_ratio > 0.01
        scale = clean_ratio / 0.60
        c.shimmer = min(0.95, max(0.35, bc.shimmer) * scale)
        c.de_fog = min(0.88, max(0.28, bc.de_fog) * scale)
        c.resonance = min(0.88, max(0.28, bc.resonance) * scale)
        c.phase_clean = min(0.82, max(0.22, bc.phase_clean) * scale)
        c.tail_tame = min(0.80, max(0.24, bc.tail_tame) * scale)
        c.de_ess = min(0.75, max(0.20, bc.de_ess) * scale)

        # Warmth & Realism (Clean Air Re-Synth + Tape/Tube Warmth + Punch + Auto Tone Match)
        c.air_restore = min(0.60, real_ratio * 0.48)
        self.params.sculpt.attack = min(0.42, real_ratio * 0.36)
        self.params.sculpt.sub_enhance = min(0.30, real_ratio * 0.24)
        self.params.sculpt.tone_match = min(1.0, real_ratio * 1.1) if self._active_style != "raw" else 0.0
        self.params.dynamics.saturation = min(0.45, real_ratio * 0.38)
        self.params.dynamics.sat_mode = "tube" if tone < -0.25 else "tape"

        # Bass <-> Clarity balance (tilt + subtle shelf EQ)
        self.params.sculpt.tone_tilt_db = round(float(np.clip(base.sculpt.tone_tilt_db + tone * 2.5, -4.5, 4.5)), 2)
        self.params.eq_enabled = (self._active_style != "raw") or (abs(tone) > 0.05)
        self.params.eq_bands = [type(b)(b.name, b.freq, b.gain, b.q, b.kind) for b in base.eq_bands]
        if abs(tone) > 0.02:
            self.params.eq_bands[1].gain = round(float(np.clip(self.params.eq_bands[1].gain - tone * 2.0, -9, 9)), 1)
            self.params.eq_bands[6].gain = round(float(np.clip(self.params.eq_bands[6].gain + tone * 1.8, -9, 9)), 1)
            self.params.eq_bands[8].gain = round(float(np.clip(self.params.eq_bands[8].gain + tone * 2.4, -9, 9)), 1)

        # Volume & Evenness (Macro Section Leveler + Safe Drive + 4-Band Glue)
        self.params.dynamics.enabled = (self._active_style != "raw") or (loud_ratio > 0.05)
        self.params.dynamics.leveler_amount = round(min(0.85, loud_ratio * 0.90), 2)
        drive_offset = (loud_ratio - 0.50) * 10.0  # -5 .. +5 dB around auto loudness target
        self.params.dynamics.drive_db = round(float(np.clip(base.dynamics.drive_db + drive_offset, -5.0, 11.0)), 1)
        self.params.dynamics.comp_amount = round(min(0.60, loud_ratio * 0.58), 2)

        if self._pro_built:
            self._sync_pro_widgets_from_params()
        if self.engine is not None:
            self.engine.update_params(self.params)

    # ===================== LOADING & WORKERS =====================
    def _spawn(self, fn: Callable, on_ok: Callable, on_err: Callable | None = None, on_prog: Callable | None = None) -> None:
        worker = _WorkerThread(fn, self)
        self._workers.append(worker)
        worker.finished_ok.connect(on_ok)
        worker.failed.connect(on_err or self._show_error)
        if on_prog:
            worker.progress.connect(on_prog)
        worker.finished.connect(lambda w=worker: self._workers.remove(w) if w in self._workers else None)
        worker.start()

    def _show_error(self, msg: str) -> None:
        self.lbl_status.setText("Error")
        QMessageBox.warning(self, APP_NAME, msg)

    def _browse_single_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Song",
            "",
            "Audio Files (*.mp3 *.wav *.flac *.m4a *.ogg *.aiff *.aac);;All Files (*.*)",
        )
        if path:
            self._load_single_file(path)

    def _load_single_file(self, filepath: str) -> None:
        if self.engine is None:
            self._pending_actions.append(lambda fp=filepath: self._load_single_file(fp))
            self.lbl_status.setText("Warming audio engine…")
            return
        p = Path(filepath)
        self.lbl_status.setText(f"Scanning {p.name}…")

        def job(prog):
            from zerosheen.dsp.audio_io import load_audio_file
            from zerosheen.engine.analyzer import analyze_audio
            # Use disk-backed AudioBuffer so long tracks use almost zero private RAM!
            audio, sr = load_audio_file(p, disk_backed=True)
            diag = analyze_audio(audio, sr)
            return audio, sr, p.name, diag

        self._spawn(job, self._on_single_loaded)

    def _load_demo_track(self) -> None:
        if self.engine is None:
            self._pending_actions.append(self._load_demo_track)
            self.lbl_status.setText("Warming audio engine…")
            return
        self.lbl_status.setText("Loading demo song…")

        def job(prog):
            from zerosheen.dsp.audio_io import generate_demo_ai_track
            from zerosheen.engine.analyzer import analyze_audio
            audio, sr = generate_demo_ai_track(duration_sec=12.0, sr=48000)
            diag = analyze_audio(audio, sr)
            return audio, sr, "Demo_AI_Song.wav", diag

        self._spawn(job, self._on_single_loaded)

    def _on_single_loaded(self, payload) -> None:
        eng = self._ensure_engine_sync()
        audio, sr, name, diag = payload
        self.analysis = diag
        self.last_export_after = None
        eng.load_single_track(audio, sr, name=name)

        self.lbl_track_name.setText(name)
        self.lbl_track_stats.setText(f"Length: {_fmt_time(diag.duration_sec)} • Ready to play — auto-cleanup is active")
        self.lbl_time.setText(f"00:00.0 / {_fmt_time(diag.duration_sec)}")

        self.waveform.set_audio(audio, sr, hotspots=diag.timeline_hotspots)
        if self._pro_built:
            self._update_pro_scanner_cards(diag)
            if self.eq_widget is not None:
                self.eq_widget.set_artifact_hotspots(diag.spec_freqs, diag.hotspot_freqs_score)

        self._enable_audio_controls(True)
        self.btn_auto_real.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_rep_html.setEnabled(True)
        self.btn_rep_json.setEnabled(True)

        self._run_auto_derive()
        self.lbl_status.setText("Ready — Press Play")

    def _load_stem_files(self, paths: list[str]) -> None:
        if self.engine is None:
            self._pending_actions.append(lambda ps=list(paths): self._load_stem_files(ps))
            return
        self.lbl_status.setText(f"Loading {len(paths)} stem(s)…")

        def job(prog):
            from zerosheen.dsp.audio_io import load_audio_file
            loaded = []
            for fp in paths:
                p = Path(fp)
                audio, sr = load_audio_file(p, disk_backed=True)
                loaded.append((p.stem, audio, sr))
            return loaded

        def done(loaded):
            eng = self._ensure_engine_sync()
            for name, audio, sr in loaded:
                eng.mixer.add_stem(name, audio, sr)
            self._finish_stems_load()

        self._spawn(job, done)

    def _load_demo_stems(self) -> None:
        if self.engine is None:
            self._pending_actions.append(self._load_demo_stems)
            return
        self.lbl_status.setText("Generating 4-stem demo…")

        def job(prog):
            from zerosheen.dsp.audio_io import generate_demo_ai_stems
            return generate_demo_ai_stems(duration_sec=12.0, sr=48000)

        def done(stems: dict[str, np.ndarray]):
            eng = self._ensure_engine_sync()
            eng.mixer.clear()
            for name, audio in stems.items():
                st = eng.mixer.add_stem(name, audio, 48000)
                if st.role == "Vocals":
                    st.cleanup_amount = 0.55
                elif st.role == "Drums":
                    st.cleanup_amount = 0.45
                elif st.role == "Synth/Keys":
                    st.cleanup_amount = 0.35
            self._finish_stems_load()

        self._spawn(job, done)

    def _finish_stems_load(self) -> None:
        if self.engine is None:
            return
        self.mixer_widget.rebuild_strips()
        self.tabs.setTabText(1, f"Mix Stems ({len(self.engine.mixer.stems)})")
        if self.tabs.currentIndex() == 1:
            self.engine.set_source_mode("mixer")
        self._enable_audio_controls(self.engine.has_audio())
        self.lbl_status.setText(f"Loaded {len(self.engine.mixer.stems)} Stems")

    def _on_stems_changed(self) -> None:
        if self.engine is None:
            return
        self.tabs.setTabText(1, f"Mix Stems ({len(self.engine.mixer.stems)})")
        self._enable_audio_controls(self.engine.has_audio())

    def _on_tab_changed(self, idx: int) -> None:
        if self.engine is None:
            return
        if idx == 1 and len(self.engine.mixer.stems) > 0:
            self.engine.set_source_mode("mixer")
        elif idx == 0 and self.engine.track_audio is not None:
            self.engine.set_source_mode("single")
        self._enable_audio_controls(self.engine.has_audio())

    def _enable_audio_controls(self, on: bool) -> None:
        for b in (self.btn_play, self.btn_stop, self.btn_loop, self.btn_ab_wet, self.btn_ab_dry, self.btn_tp_delta):
            b.setEnabled(on)

    # ===================== PARAMS & SCANNER =====================
    def _update_pro_scanner_cards(self, diag: "TrackAnalysis") -> None:
        if not self._pro_built:
            return
        self.mc_shimmer.set_score(diag.shimmer_score)
        self.mc_fog.set_score(diag.fog_score)
        self.mc_res.set_score(diag.resonance_score)
        self.mc_phase.set_score(diag.phase_score)
        self.mc_mud.set_score(diag.mud_score)
        self.mc_trans.set_score(diag.transient_score)

    def _run_auto_derive(self) -> None:
        if self.analysis is None:
            return
        from zerosheen.engine.auto_deriver import derive_master_params
        src_prof = str(self.cmb_source.currentData()) if self._pro_built else self.params.source_profile
        voicing = str(self.cmb_voicing.currentData()) if self._pro_built else self.params.voicing
        target = str(self.cmb_target.currentData()) if self._pro_built else self.params.target
        fft_sz = int(self.cmb_fft.currentData() or 2048) if self._pro_built else self.params.cleanup.fft_size

        derived, decisions = derive_master_params(
            self.analysis,
            source_profile=src_prof,
            voicing=voicing,
            target=target,
            fft_size=fft_sz,
        )
        derived.monitor_mode = self.params.monitor_mode
        derived.bypass = self.params.bypass
        derived.mix = self.params.mix
        self.params = derived
        self._base_auto_params = derived.clone()
        self.decisions = decisions

        # Plain, welcoming Easy Mode checklist (3 crisp complete bullets that never clip)
        self.lbl_easy_fixes.setText("\n".join(f"✓  {d}" for d in decisions[:3]))
        if self._pro_built:
            self.lbl_decisions.setText("\n".join(f"• {d}" for d in decisions))
        self._sync_ui_from_params()
        if self.engine is not None:
            self.engine.update_params(self.params)

    def _on_smart_profile_changed(self) -> None:
        if self.analysis is not None:
            self._run_auto_derive()

    def _on_pro_param_changed(self) -> None:
        if not self._pro_built:
            return
        c = self.params.cleanup
        c.enabled = self.chk_cleanup.isChecked()
        c.fft_size = int(self.cmb_fft.currentData() or 2048)
        c.shimmer = self.sl_shimmer.value() / 100.0
        c.de_fog = self.sl_defog.value() / 100.0
        c.resonance = self.sl_res.value() / 100.0
        c.phase_clean = self.sl_phase.value() / 100.0
        c.tail_tame = self.sl_tail.value() / 100.0
        c.tail_release_ms = self.sl_tail_rel.value()
        c.transient_protect = self.sl_tprot.value() / 100.0
        c.de_ess = self.sl_deess.value() / 100.0
        c.de_ess_freq = self.sl_deess_f.value()
        c.air_restore = self.sl_air.value() / 100.0

        self.params.solo_module = str(self.cmb_solo.currentData() or "none")
        self.params.eq_enabled = self.chk_eq.isChecked()
        sr_cur = self.engine.sr if self.engine is not None else 48000
        if self.eq_widget is not None:
            self.eq_widget.set_bands(self.params.eq_bands, enabled=self.params.eq_enabled, sr=sr_cur)

        self.params.sculpt.tone_match = self.sl_tone_match.value() / 100.0
        self.params.sculpt.tone_tilt_db = self.sl_tone_tilt.value()
        self.params.sculpt.punch_band = str(self.cmb_punch_band.currentData() or "full")
        self.params.sculpt.attack = self.sl_attack.value() / 100.0
        self.params.sculpt.sustain = self.sl_sustain.value() / 100.0
        self.params.sculpt.sub_enhance = self.sl_sub.value() / 100.0

        self.params.stereo.width = self.sl_width.value() / 100.0
        bm = self.sl_bmono.value()
        self.params.stereo.bass_mono_freq = 0.0 if bm < 40.0 else bm

        d = self.params.dynamics
        d.enabled = self.chk_master.isChecked()
        d.leveler_amount = self.sl_leveler.value() / 100.0
        d.drive_db = self.sl_drive.value()
        d.comp_amount = self.sl_comp.value() / 100.0
        d.saturation = self.sl_sat.value() / 100.0
        d.sat_mode = str(self.cmb_sat_mode.currentData() or "tape")
        d.ceiling_db = self.sl_ceil.value()

        self.params.mix = self.sl_pro_mix.value() / 100.0
        self._sync_easy_macros_from_params()
        if self.engine is not None:
            self.engine.update_params(self.params)

    def _on_eq_dragged(self) -> None:
        if self.engine is not None:
            self.engine.update_params(self.params)

    def _flatten_eq(self) -> None:
        self.params.eq_bands = default_eq_bands()
        sr_cur = self.engine.sr if self.engine is not None else 48000
        if self.eq_widget is not None:
            self.eq_widget.set_bands(self.params.eq_bands, enabled=self.params.eq_enabled, sr=sr_cur)
        if self.engine is not None:
            self.engine.update_params(self.params)

    def _sync_pro_widgets_from_params(self) -> None:
        if not self._pro_built:
            return
        c = self.params.cleanup
        self.chk_cleanup.blockSignals(True)
        self.chk_cleanup.setChecked(c.enabled)
        self.chk_cleanup.blockSignals(False)

        self.cmb_fft.blockSignals(True)
        idx_fft = self.cmb_fft.findData(c.fft_size)
        if idx_fft >= 0:
            self.cmb_fft.setCurrentIndex(idx_fft)
        self.cmb_fft.blockSignals(False)

        self.cmb_solo.blockSignals(True)
        idx_s = self.cmb_solo.findData(self.params.solo_module)
        if idx_s >= 0:
            self.cmb_solo.setCurrentIndex(idx_s)
        self.cmb_solo.blockSignals(False)

        self.sl_shimmer.set_value(c.shimmer * 100.0)
        self.sl_defog.set_value(c.de_fog * 100.0)
        self.sl_res.set_value(c.resonance * 100.0)
        self.sl_phase.set_value(c.phase_clean * 100.0)
        self.sl_tail.set_value(c.tail_tame * 100.0)
        self.sl_tail_rel.set_value(c.tail_release_ms)
        self.sl_tprot.set_value(c.transient_protect * 100.0)
        self.sl_deess.set_value(c.de_ess * 100.0)
        self.sl_deess_f.set_value(c.de_ess_freq)
        self.sl_air.set_value(c.air_restore * 100.0)

        self.chk_eq.blockSignals(True)
        self.chk_eq.setChecked(self.params.eq_enabled)
        self.chk_eq.blockSignals(False)
        sr_cur = self.engine.sr if self.engine is not None else 48000
        if self.eq_widget is not None:
            self.eq_widget.set_bands(self.params.eq_bands, enabled=self.params.eq_enabled, sr=sr_cur)

        self.sl_tone_match.set_value(self.params.sculpt.tone_match * 100.0)
        self.sl_tone_tilt.set_value(self.params.sculpt.tone_tilt_db)

        self.cmb_punch_band.blockSignals(True)
        ipb = self.cmb_punch_band.findData(self.params.sculpt.punch_band)
        if ipb >= 0:
            self.cmb_punch_band.setCurrentIndex(ipb)
        self.cmb_punch_band.blockSignals(False)

        self.sl_attack.set_value(self.params.sculpt.attack * 100.0)
        self.sl_sustain.set_value(self.params.sculpt.sustain * 100.0)
        self.sl_sub.set_value(self.params.sculpt.sub_enhance * 100.0)
        self.sl_width.set_value(self.params.stereo.width * 100.0)
        self.sl_bmono.set_value(self.params.stereo.bass_mono_freq)

        d = self.params.dynamics
        self.chk_master.blockSignals(True)
        self.chk_master.setChecked(d.enabled)
        self.chk_master.blockSignals(False)
        self.cmb_sat_mode.blockSignals(True)
        idx_sm = self.cmb_sat_mode.findData(d.sat_mode)
        if idx_sm >= 0:
            self.cmb_sat_mode.setCurrentIndex(idx_sm)
        self.cmb_sat_mode.blockSignals(False)

        self.sl_leveler.set_value(d.leveler_amount * 100.0)
        self.sl_drive.set_value(d.drive_db)
        self.sl_comp.set_value(d.comp_amount * 100.0)
        self.sl_sat.set_value(d.saturation * 100.0)
        self.sl_ceil.set_value(d.ceiling_db)
        self.sl_pro_mix.set_value(self.params.mix * 100.0)

    def _sync_easy_macros_from_params(self) -> None:
        c = self.params.cleanup
        avg_clean = (c.shimmer + c.de_fog + c.resonance + c.phase_clean + c.tail_tame) * 20.0 if c.enabled else 0.0
        self.sl_m_cleanup.set_value(min(100.0, avg_clean * 1.25))
        realism = (c.air_restore * 0.45 + self.params.dynamics.saturation * 0.45 + max(0.0, self.params.sculpt.attack) * 0.35 + self.params.sculpt.tone_match * 0.25) * 145.0
        self.sl_m_realism.set_value(min(100.0, realism))
        tilt = (self.params.sculpt.tone_tilt_db * 18.0 + (self.params.eq_bands[8].gain - self.params.eq_bands[1].gain) * 12.0)
        self.sl_m_tone.set_value(max(-100.0, min(100.0, tilt)))
        loud = 50.0 + (self.params.dynamics.drive_db - self._base_auto_params.dynamics.drive_db) * 10.0
        self.sl_m_loud.set_value(max(0.0, min(100.0, loud)))

        mix_pct = int(round(self.params.mix * 100.0))
        self.sl_easy_mix.blockSignals(True)
        self.sl_easy_mix.setValue(mix_pct)
        self.lbl_easy_mix.setText(f"{mix_pct}%")
        self.sl_easy_mix.blockSignals(False)

    def _sync_ui_from_params(self) -> None:
        self._sync_pro_widgets_from_params()
        self._sync_easy_macros_from_params()

    # ===================== TRANSPORT & MONITORING =====================
    def _toggle_play(self) -> None:
        if self.engine is None or not self.engine.has_audio():
            return
        if self.engine.playing:
            self.engine.pause()
            self._ui_timer.stop()
            self.bar_easy_l.setValue(0)
            self.bar_easy_r.setValue(0)
            self.btn_play.setText("▶  Play")
        else:
            self.engine.vis_enabled = self._pro_mode
            self.engine.play()
            self._ui_timer.start()
            self.btn_play.setText("⏸ Pause")

    def _stop_playback(self) -> None:
        if self.engine is None:
            return
        self.engine.stop()
        self._ui_timer.stop()
        self.bar_easy_l.setValue(0)
        self.bar_easy_r.setValue(0)
        self.btn_play.setText("▶  Play")
        pos = self.engine.loop_start / float(self.engine.sr) if self.engine.loop_enabled else 0.0
        self.waveform.set_position(pos)
        self.lbl_time.setText(f"{_fmt_time(pos)} / {_fmt_time(self.engine.duration_sec)}")

    def _on_seek(self, sec: float) -> None:
        if self.engine is not None:
            self.engine.seek_seconds(sec)
            self.lbl_time.setText(f"{_fmt_time(sec)} / {_fmt_time(self.engine.duration_sec)}")

    def _on_loop_changed(self, s0: float, s1: float, enabled: bool) -> None:
        if self.engine is not None:
            self.engine.set_loop_region(s0, s1, enabled)
        self.btn_clear_loop.setVisible(enabled)
        self.btn_loop.blockSignals(True)
        self.btn_loop.setChecked(enabled)
        self.btn_loop.blockSignals(False)

    def _on_loop_btn(self, checked: bool) -> None:
        if self.engine is not None:
            self.engine.loop_enabled = checked
        if not checked:
            self.waveform.clear_loop()
            self.btn_clear_loop.setVisible(False)

    def _clear_loop(self) -> None:
        if self.engine is not None:
            self.engine.clear_loop()
        self.waveform.clear_loop()
        self.btn_clear_loop.setVisible(False)
        self.btn_loop.blockSignals(True)
        self.btn_loop.setChecked(False)
        self.btn_loop.blockSignals(False)

    def _set_monitor_mode(self, mode: str) -> None:
        self.params.monitor_mode = mode
        self.params.bypass = False
        self.btn_ab_wet.setChecked(mode == "wet")
        self.btn_ab_dry.setChecked(mode == "dry")
        self.btn_tp_delta.blockSignals(True)
        self.btn_tp_delta.setChecked(mode == "delta")
        self.btn_tp_delta.blockSignals(False)

        if self._pro_built:
            tag_map = {
                "wet": ("FIXED", "#10b981"),
                "dry": ("ORIGINAL", "#f59e0b"),
                "delta": ("REMOVED NOISE", "#f43f5e"),
            }
            txt, col = tag_map[mode]
            self.lbl_pro_mode_badge.setText(txt)
            self.lbl_pro_mode_badge.setStyleSheet(
                f"font-family: Consolas, monospace; font-size: 10px; font-weight: 700; "
                f"color: {col}; border: 1px solid {col}; border-radius: 8px; padding: 2px 7px;"
            )
        if self.engine is not None:
            self.engine.update_params(self.params)

    def _on_delta_toggled(self, checked: bool) -> None:
        self._set_monitor_mode("delta" if checked else "wet")

    def _toggle_ab_shortcut(self) -> None:
        if not self.btn_ab_wet.isEnabled():
            return
        self._set_monitor_mode("dry" if self.params.monitor_mode != "dry" else "wet")

    def _poll_telemetry(self) -> None:
        if self.engine is None:
            return
        need_fft = self._pro_mode and self._pro_built and (self.tabs.currentIndex() == 0) and (self.pro_tabs.currentIndex() == 1)
        tel = self.engine.get_telemetry(include_fft=need_fft)
        if not tel.playing:
            self._ui_timer.stop()
            self.bar_easy_l.setValue(0)
            self.bar_easy_r.setValue(0)
            if self.btn_play.text().startswith("⏸"):
                self.btn_play.setText("▶  Play")

        self.lbl_time.setText(f"{_fmt_time(tel.position_sec)} / {_fmt_time(tel.duration_sec)}")
        if self.engine.source_mode == "single":
            self.waveform.set_position(tel.position_sec)
        else:
            self.mixer_widget.update_meters()

        if self._pro_mode and self._pro_built:
            if need_fft and self.eq_widget is not None:
                self.eq_widget.set_live_spectra(tel.pre_fft_db, tel.post_fft_db, self.engine.vis_freqs)
            if self.meters_canvas is not None:
                self.meters_canvas.update_telemetry(tel)
            self.lbl_m_short.setText("-∞" if tel.short_term_lufs <= -69.5 else f"{tel.short_term_lufs:.1f}")
            self.lbl_m_int.setText("-∞" if tel.integrated_lufs <= -69.5 else f"{tel.integrated_lufs:.1f}")
            self.lbl_m_tp.setText("-∞" if tel.true_peak_dbtp <= -89.0 else f"{tel.true_peak_dbtp:.1f}")
            self.lbl_m_gr.setText(f"{tel.limiter_gr_db:.1f} / {tel.leveler_db:+.1f}")
        else:
            # Lightweight Easy Mode bars
            norm_l = int(max(0, min(100, round((tel.level_l_db + 54.0) / 54.0 * 100.0))))
            norm_r = int(max(0, min(100, round((tel.level_r_db + 54.0) / 54.0 * 100.0))))
            self.bar_easy_l.setValue(norm_l)
            self.bar_easy_r.setValue(norm_r)
            safe_txt = "Clipping Guard Active" if tel.limiter_gr_db < -3.5 else "Safe Volume ✓"
            self.lbl_easy_safe.setText(safe_txt)

    # ===================== PRESETS =====================
    def _load_user_presets(self) -> dict[str, dict]:
        if PRESETS_FILE.exists():
            try:
                return json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _refresh_preset_combo(self) -> None:
        self.cmb_presets.blockSignals(True)
        self.cmb_presets.clear()
        self.cmb_presets.addItem("Presets…", None)
        for name in self.builtin_presets:
            self.cmb_presets.addItem(f"★ {name}", ("builtin", name))
        for name in self.user_presets:
            self.cmb_presets.addItem(f"● {name}", ("user", name))
        self.cmb_presets.blockSignals(False)

    def _on_preset_selected(self, idx: int) -> None:
        data = self.cmb_presets.itemData(idx)
        if not data:
            return
        kind, name = data
        if kind == "builtin":
            self.params = self.builtin_presets[name].clone()
        else:
            self.params = MasterParams.from_dict(self.user_presets[name])
        self._base_auto_params = self.params.clone()
        self._sync_ui_from_params()
        if self.engine is not None:
            self.engine.update_params(self.params)
        self.lbl_status.setText(f"Preset: {name}")

    def _save_current_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save Local Preset", "Preset name:")
        if ok and name.strip():
            clean_name = name.strip()
            self.user_presets[clean_name] = self.params.to_dict()
            PRESETS_FILE.write_text(json.dumps(self.user_presets, indent=2), encoding="utf-8")
            self._refresh_preset_combo()
            self.lbl_status.setText(f"Saved '{clean_name}'")

    def _reset_neutral(self) -> None:
        self.params = MasterParams()
        self.params.cleanup.shimmer = 0.0
        self.params.cleanup.de_fog = 0.0
        self.params.cleanup.resonance = 0.0
        self.params.cleanup.phase_clean = 0.0
        self.params.cleanup.tail_tame = 0.0
        self.params.cleanup.de_ess = 0.0
        self.params.cleanup.air_restore = 0.0
        self.params.sculpt.tone_match = 0.0
        self.params.sculpt.tone_tilt_db = 0.0
        self.params.dynamics.leveler_amount = 0.0
        self.params.dynamics.comp_amount = 0.0
        self.params.dynamics.saturation = 0.0
        self.params.dynamics.drive_db = 0.0
        self.params.mix = 1.0
        self.params.solo_module = "none"
        self._base_auto_params = self.params.clone()
        self._sync_ui_from_params()
        if self.engine is not None:
            self.engine.update_params(self.params)
        self.lbl_status.setText("Reset to Original")

    # ===================== STREAMING LOW-RAM EXPORT & BATCH =====================
    def _export_single_track(self) -> None:
        if self.engine is None or self.engine.track_audio is None:
            return
        fmt, val = self.cmb_exp_fmt.currentData()
        ext = "mp3" if fmt == "MP3" else ("flac" if fmt == "FLAC" else "wav")
        default_name = f"{Path(self.engine.track_name or 'song').stem}_Fixed.{ext}"
        out_path, _ = QFileDialog.getSaveFileName(self, "Save Fixed Song", default_name, f"{fmt} Audio (*.{ext})")
        if not out_path:
            return

        # Pass track_audio directly WITHOUT .copy() (zero RAM duplication!)
        audio_ref = self.engine.track_audio
        sr = self.engine.sr
        params = self.params.clone()
        target_sr = int(self.cmb_exp_sr.currentData() or 0) or None
        dither = self.chk_dither.isChecked()
        bits = 24 if fmt == "MP3" else int(val)
        mp3_br = int(val) if fmt == "MP3" else 320
        before = self.analysis
        decisions = list(self.decisions)

        self.exp_prog.setValue(0)
        self.exp_prog.setVisible(True)
        self.btn_export.setEnabled(False)
        self.lbl_status.setText("Saving song…")

        def job(prog):
            from zerosheen.engine.exporter import export_audio_offline
            return export_audio_offline(
                audio=audio_ref,
                src_sr=sr,
                params=params,
                out_path=out_path,
                bit_depth=bits,
                fmt=fmt,
                target_sr=target_sr,
                dither=dither,
                mp3_bitrate=mp3_br,
                before_analysis=before,
                decisions=decisions,
                progress_cb=lambda p: prog(p, ""),
            )

        def done(res: "ExportResult"):
            self.exp_prog.setVisible(False)
            self.btn_export.setEnabled(True)
            self.last_export_after = res.after
            self.lbl_status.setText(f"Saved ({res.elapsed_sec:.1f}s)")
            QMessageBox.information(
                self,
                "Song Saved",
                f"Saved to: {res.output_path}\n"
                f"Finished in {res.elapsed_sec:.1f}s ({res.realtime_factor:.1f}x faster than real-time).\n\n"
                f"Audio Cleanliness improved: {res.before.cleanliness_score:.0f} → {res.after.cleanliness_score:.0f} / 100",
            )

        def err(msg: str):
            self.exp_prog.setVisible(False)
            self.btn_export.setEnabled(True)
            self._show_error(msg)

        self._spawn(job, done, on_err=err, on_prog=lambda p, _: self.exp_prog.setValue(int(p * 100)))

    def _export_mixed_master(self) -> None:
        if self.engine is None or not self.engine.mixer.stems:
            return
        fmt, val = self.cmb_exp_fmt.currentData()
        ext = "mp3" if fmt == "MP3" else ("flac" if fmt == "FLAC" else "wav")
        out_path, _ = QFileDialog.getSaveFileName(self, "Save Mixed Song", f"ZeroSheen_Mix.{ext}", f"{fmt} Audio (*.{ext})")
        if not out_path:
            return

        params = self.params.clone()
        target_sr = int(self.cmb_exp_sr.currentData() or 0) or None
        dither = self.chk_dither.isChecked()
        bits = 24 if fmt == "MP3" else int(val)
        mp3_br = int(val) if fmt == "MP3" else 320
        self.lbl_status.setText("Saving stem mix…")

        def job(prog):
            from zerosheen.engine.exporter import export_audio_offline
            mix_audio, mix_sr = self.engine.mixer.render_full_mix()
            try:
                return export_audio_offline(
                    audio=mix_audio,
                    src_sr=mix_sr,
                    params=params,
                    out_path=out_path,
                    bit_depth=bits,
                    fmt=fmt,
                    target_sr=target_sr,
                    dither=dither,
                    mp3_bitrate=mp3_br,
                    decisions=["Multi-Track Stem Mix cleaned and mastered."],
                )
            finally:
                del mix_audio
                gc.collect()

        def done(res: "ExportResult"):
            self.lbl_status.setText(f"Mix Saved ({res.elapsed_sec:.1f}s)")
            QMessageBox.information(self, "Stem Mix Saved", f"Saved to: {res.output_path}")

        self._spawn(job, done)

    def _export_html_report(self) -> None:
        if self.analysis is None:
            return
        from zerosheen.engine.exporter import generate_html_report
        out_path, _ = QFileDialog.getSaveFileName(self, "Save HTML Report", "ZeroSheen_Report.html", "HTML File (*.html)")
        if out_path:
            tname = self.engine.track_name if self.engine else "Untitled"
            report = generate_html_report(tname, self.analysis, self.last_export_after, self.params, self.decisions)
            Path(out_path).write_text(report, encoding="utf-8")
            self.lbl_status.setText("Report Saved")

    def _export_json_report(self) -> None:
        if self.analysis is None:
            return
        from zerosheen.engine.exporter import export_json_metrics
        out_path, _ = QFileDialog.getSaveFileName(self, "Save JSON Metrics", "ZeroSheen_Metrics.json", "JSON File (*.json)")
        if out_path:
            tname = self.engine.track_name if self.engine else "Untitled"
            txt = export_json_metrics(tname, self.analysis, self.last_export_after, self.params, self.decisions)
            Path(out_path).write_text(txt, encoding="utf-8")
            self.lbl_status.setText("JSON Saved")

    def _browse_batch_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Songs to Batch Queue",
            "",
            "Audio Files (*.mp3 *.wav *.flac *.m4a *.ogg *.aiff *.aac);;All Files (*.*)",
        )
        for fp in files:
            p = Path(fp)
            if p not in self.batch_files:
                self.batch_files.append(p)
                self.batch_list.addItem(QListWidgetItem(f"Queued — {p.name}"))
        self._update_batch_ui()

    def _clear_batch(self) -> None:
        self.batch_files.clear()
        self.batch_list.clear()
        self._update_batch_ui()

    def _update_batch_ui(self) -> None:
        n = len(self.batch_files)
        self.tabs.setTabText(2, f"Batch Folder ({n})")
        self.btn_run_batch.setEnabled(n > 0)

    def _run_batch_queue(self) -> None:
        if not self.batch_files:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Choose Output Folder for Fixed Songs")
        if not out_dir:
            return

        files = list(self.batch_files)
        mode = str(self.cmb_batch_mode.currentData() or "auto")
        base_params = self.params.clone()
        fmt, val = self.cmb_exp_fmt.currentData()
        bits = 24 if fmt == "MP3" else int(val)
        mp3_br = int(val) if fmt == "MP3" else 320
        target_sr = int(self.cmb_exp_sr.currentData() or 0) or None
        dither = self.chk_dither.isChecked()

        self.batch_prog.setValue(0)
        self.batch_prog.setVisible(True)
        self.btn_run_batch.setEnabled(False)
        self.lbl_status.setText(f"Processing {len(files)} songs…")

        def job(prog):
            from zerosheen.engine.exporter import process_batch_file
            results = []
            for idx, fp in enumerate(files):
                r = process_batch_file(
                    in_path=fp,
                    out_dir=out_dir,
                    mode=mode,
                    base_params=base_params,
                    bit_depth=bits,
                    fmt=fmt,
                    target_sr=target_sr,
                    dither=dither,
                    mp3_bitrate=mp3_br,
                )
                results.append((idx, r))
                prog((idx + 1) / float(len(files)), fp.name)
            return results

        def done(results):
            self.batch_prog.setVisible(False)
            self.btn_run_batch.setEnabled(True)
            for idx, res in results:
                item = self.batch_list.item(idx)
                if item:
                    item.setText(
                        f"✓ Done ({res.elapsed_sec:.1f}s) — {res.output_path.name} | "
                        f"Cleanliness {res.before.cleanliness_score:.0f}→{res.after.cleanliness_score:.0f}"
                    )
            self.lbl_status.setText(f"Batch Complete ({len(results)} songs)")

        self._spawn(job, done, on_prog=lambda p, name: self.batch_prog.setValue(int(p * 100)))

    # ===================== DRAG & DROP / LIFECYCLE =====================
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if Path(url.toLocalFile()).is_file() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not paths:
            return
        if self.tabs.currentIndex() == 2:
            for fp in paths:
                p = Path(fp)
                if p not in self.batch_files:
                    self.batch_files.append(p)
                    self.batch_list.addItem(QListWidgetItem(f"Queued — {p.name}"))
            self._update_batch_ui()
        elif self.tabs.currentIndex() == 1 or len(paths) > 1:
            self.tabs.setCurrentIndex(1)
            self._load_stem_files(paths)
        else:
            self._load_single_file(paths[0])

    def closeEvent(self, event):
        self._ui_timer.stop()
        for w in list(self._workers):
            if w.isRunning():
                w.wait(2500)
        if self.engine is not None:
            self.engine.shutdown()
        super().closeEvent(event)
