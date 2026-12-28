"""
Native Qt 6 Multi-Track Stem Mixer Console Widget.
Each stem gets its own channel strip: Role, Per-Stem AI Cleanup, 3-Band EQ, Pan, Gain Fader,
Live Peak Meter, and Mute/Solo switches feeding sample-aligned into the Master Bus.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QSlider,
    QProgressBar,
    QScrollArea,
    QFileDialog,
)

from zerosheen.params import SUPPORTED_EXTENSIONS, STEM_ROLES

if TYPE_CHECKING:
    from zerosheen.engine.stem_mixer import StemMixerEngine, StemTrack


class StemChannelStrip(QFrame):
    removed = Signal(str)
    changed = Signal()

    def __init__(self, stem: StemTrack, parent=None):
        super().__init__(parent)
        self.stem = stem
        self.setObjectName("InsetBox")
        self.setFixedWidth(205)
        self.setStyleSheet("QFrame#InsetBox { background-color: #0d111b; border: 1px solid #233049; border-top: 3px solid #22d3ee; border-radius: 9px; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 9, 10, 9)
        lay.setSpacing(7)

        # Header row: Name + Delete
        top = QHBoxLayout()
        lbl = QLabel(stem.name)
        lbl.setStyleSheet("font-weight: 700; font-size: 12.5px; background: transparent;")
        lbl.setToolTip(stem.name)
        btn_del = QPushButton("×")
        btn_del.setFixedSize(22, 22)
        btn_del.setStyleSheet("padding: 0px; font-size: 14px;")
        btn_del.clicked.connect(lambda: self.removed.emit(self.stem.id))
        top.addWidget(lbl, 1)
        top.addWidget(btn_del)
        lay.addLayout(top)

        # Role Selector
        self.cmb_role = QComboBox()
        self.cmb_role.addItems(list(STEM_ROLES))
        if stem.role in STEM_ROLES:
            self.cmb_role.setCurrentText(stem.role)
        self.cmb_role.currentTextChanged.connect(self._on_role)
        lay.addWidget(self.cmb_role)

        # Mute / Solo row
        ms_row = QHBoxLayout()
        self.btn_mute = QPushButton("MUTE")
        self.btn_mute.setObjectName("MuteBtn")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setChecked(stem.muted)
        self.btn_mute.clicked.connect(self._on_ms)

        self.btn_solo = QPushButton("SOLO")
        self.btn_solo.setObjectName("SoloBtn")
        self.btn_solo.setCheckable(True)
        self.btn_solo.setChecked(stem.solo)
        self.btn_solo.clicked.connect(self._on_ms)
        ms_row.addWidget(self.btn_mute)
        ms_row.addWidget(self.btn_solo)
        lay.addLayout(ms_row)

        # Per-Stem AI Artifact Cleanup slider
        self.lbl_clean, self.sl_clean = self._add_slider(lay, "AI Cleanup", 0, 100, int(round(stem.cleanup_amount * 100)), lambda v: f"{v}%")
        self.sl_clean.valueChanged.connect(self._on_clean)

        # 3-Band Channel EQ
        self.lbl_hi, self.sl_hi = self._add_slider(lay, "EQ High", -120, 120, int(round(stem.eq_high_db * 10)), lambda v: f"{v/10:+.1f} dB", amber=True)
        self.lbl_mid, self.sl_mid = self._add_slider(lay, "EQ Mid", -120, 120, int(round(stem.eq_mid_db * 10)), lambda v: f"{v/10:+.1f} dB", amber=True)
        self.lbl_lo, self.sl_lo = self._add_slider(lay, "EQ Low", -120, 120, int(round(stem.eq_low_db * 10)), lambda v: f"{v/10:+.1f} dB", amber=True)
        self.sl_hi.valueChanged.connect(self._on_eq)
        self.sl_mid.valueChanged.connect(self._on_eq)
        self.sl_lo.valueChanged.connect(self._on_eq)

        # Pan
        self.lbl_pan, self.sl_pan = self._add_slider(
            lay, "Pan", -100, 100, int(round(stem.pan * 100)),
            lambda v: "C" if abs(v) < 3 else (f"L{abs(v)}" if v < 0 else f"R{v}")
        )
        self.sl_pan.valueChanged.connect(self._on_pan)

        # Gain Fader
        self.lbl_gain, self.sl_gain = self._add_slider(
            lay, "Level", -360, 120, int(round(stem.gain_db * 10)),
            lambda v: "-∞" if v <= -355 else f"{v/10:+.1f} dB"
        )
        self.sl_gain.valueChanged.connect(self._on_gain)

        # Live Peak Meter
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setValue(0)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(6)
        lay.addWidget(self.meter)

    def _add_slider(self, parent_lay, name: str, lo: int, hi: int, val: int, fmt, amber: bool = False):
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        l_name = QLabel(name)
        l_name.setStyleSheet("font-size: 11px; color: #92a1b9; background: transparent;")
        l_val = QLabel(fmt(val))
        l_val.setObjectName("MonoValAmber" if amber else "MonoValCyan")
        l_val.setStyleSheet("font-size: 11px; background: transparent;")
        row.addWidget(l_name)
        row.addStretch(1)
        row.addWidget(l_val)
        parent_lay.addLayout(row)

        sl = QSlider(Qt.Orientation.Horizontal)
        if amber:
            sl.setProperty("accent", "amber")
        sl.setRange(lo, hi)
        sl.setValue(val)
        sl.valueChanged.connect(lambda v, lv=l_val, f=fmt: lv.setText(f(v)))
        parent_lay.addWidget(sl)
        return l_val, sl

    def _on_role(self, role: str) -> None:
        self.stem.role = role
        self.changed.emit()

    def _on_ms(self) -> None:
        self.stem.muted = self.btn_mute.isChecked()
        self.stem.solo = self.btn_solo.isChecked()
        self.changed.emit()

    def _on_clean(self, v: int) -> None:
        self.stem.cleanup_amount = v / 100.0
        self.changed.emit()

    def _on_eq(self) -> None:
        self.stem.eq_high_db = self.sl_hi.value() / 10.0
        self.stem.eq_mid_db = self.sl_mid.value() / 10.0
        self.stem.eq_low_db = self.sl_lo.value() / 10.0
        self.changed.emit()

    def _on_pan(self, v: int) -> None:
        self.stem.pan = v / 100.0
        self.changed.emit()

    def _on_gain(self, v: int) -> None:
        self.stem.gain_db = v / 10.0
        self.changed.emit()

    def update_meter(self) -> None:
        val = int(min(100, round(self.stem.peak_level * 100.0)))
        self.meter.setValue(val)


class StemMixerWidget(QWidget):
    filesDropped = Signal(list)
    loadDemoStemsRequested = Signal()
    exportMixRequested = Signal()
    stemsChanged = Signal()

    def __init__(self, mixer: "StemMixerEngine | None" = None, parent=None):
        super().__init__(parent)
        self.mixer = mixer
        self.setAcceptDrops(True)
        self._strips: list[StemChannelStrip] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # Header card
        hdr = QFrame()
        hdr.setObjectName("Card")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(14, 12, 14, 12)

        txt_box = QVBoxLayout()
        t1 = QLabel("Multi-Track Stem Mixer")
        t1.setObjectName("SectionTitle")
        t2 = QLabel("Drop separated stems (Vocals, Drums, Bass, Synths, Guitars). Each stem has independent EQ, Pan, Mute/Solo, and Role-Aware AI Cleanup feeding directly into the Master Bus.")
        t2.setObjectName("Muted")
        t2.setWordWrap(True)
        txt_box.addWidget(t1)
        txt_box.addWidget(t2)
        hl.addLayout(txt_box, 1)

        self.btn_add = QPushButton("+ Add Stems")
        self.btn_add.setObjectName("PrimaryBtn")
        self.btn_add.clicked.connect(self._browse_stems)

        self.btn_demo = QPushButton("Load Demo 4-Stem Mix")
        self.btn_demo.clicked.connect(self.loadDemoStemsRequested.emit)

        self.btn_clear = QPushButton("Clear All")
        self.btn_clear.clicked.connect(self._clear_all)

        hl.addWidget(self.btn_add)
        hl.addWidget(self.btn_demo)
        hl.addWidget(self.btn_clear)
        root.addWidget(hdr)

        # Scrollable Horizontal Channel Strips Console
        self.console_frame = QFrame()
        self.console_frame.setObjectName("Card")
        cl = QVBoxLayout(self.console_frame)
        cl.setContentsMargins(12, 12, 12, 12)

        self.lbl_empty = QLabel("Drop multiple audio stems here (WAV, FLAC, MP3, OGG, M4A) — or click 'Load Demo 4-Stem Mix' to test per-stem AI artifact cleanup & mixing.")
        self.lbl_empty.setObjectName("Muted")
        self.lbl_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_empty.setMinimumHeight(260)
        cl.addWidget(self.lbl_empty)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(370)
        self.scroll.hide()

        self.strip_host = QWidget()
        self.strip_lay = QHBoxLayout(self.strip_host)
        self.strip_lay.setContentsMargins(4, 4, 4, 4)
        self.strip_lay.setSpacing(10)
        self.strip_lay.addStretch(1)
        self.scroll.setWidget(self.strip_host)
        cl.addWidget(self.scroll)
        root.addWidget(self.console_frame, 1)

        # Footer Master Bus Notice + Export Mix button
        foot = QFrame()
        foot.setObjectName("Card")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(14, 10, 14, 10)
        note = QLabel("Master Bus Linked: All unmuted stems sum cleanly into the Master AI Cleanup, Parametric EQ, Dynamics & True-Peak Limiter racks. Use the bottom Transport for A/B & Δ Delta auditioning.")
        note.setObjectName("Muted")
        note.setWordWrap(True)
        self.btn_export_mix = QPushButton("Render Mixed Master WAV / FLAC")
        self.btn_export_mix.setObjectName("PrimaryBtn")
        self.btn_export_mix.setEnabled(False)
        self.btn_export_mix.clicked.connect(self.exportMixRequested.emit)
        fl.addWidget(note, 1)
        fl.addWidget(self.btn_export_mix)
        root.addWidget(foot)

    def _browse_stems(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Audio Stems",
            "",
            "Audio Files (*.wav *.flac *.mp3 *.ogg *.m4a *.aiff *.aac);;All Files (*.*)",
        )
        if files:
            self.filesDropped.emit(files)

    def _clear_all(self) -> None:
        if self.mixer is None:
            return
        self.mixer.clear()
        self.rebuild_strips()
        self.stemsChanged.emit()

    def _remove_stem(self, stem_id: str) -> None:
        if self.mixer is None:
            return
        self.mixer.remove_stem(stem_id)
        self.rebuild_strips()
        self.stemsChanged.emit()

    def set_mixer(self, mixer: "StemMixerEngine") -> None:
        self.mixer = mixer
        self.rebuild_strips()

    def rebuild_strips(self) -> None:
        for strip in self._strips:
            self.strip_lay.removeWidget(strip)
            strip.deleteLater()
        self._strips.clear()

        stems = self.mixer.stems if self.mixer is not None else []
        has_stems = len(stems) > 0
        self.lbl_empty.setVisible(not has_stems)
        self.scroll.setVisible(has_stems)
        self.btn_export_mix.setEnabled(has_stems)

        # Insert before trailing stretch
        for stem in stems:
            strip = StemChannelStrip(stem)
            strip.removed.connect(self._remove_stem)
            strip.changed.connect(self.stemsChanged.emit)
            self.strip_lay.insertWidget(self.strip_lay.count() - 1, strip)
            self._strips.append(strip)

    def update_meters(self) -> None:
        for s in self._strips:
            s.update_meter()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = []
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                paths.append(str(p))
        if paths:
            self.filesDropped.emit(paths)
