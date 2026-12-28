"""Custom reusable studio controls: double-click-reset StudioSlider and AI ArtifactMetricCard."""
from __future__ import annotations

from typing import Callable
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QProgressBar,
)


class _ResetSlider(QSlider):
    doubleClicked = Signal()

    def mouseDoubleClickEvent(self, event):
        self.doubleClicked.emit()
        super().mouseDoubleClickEvent(event)


class StudioSlider(QFrame):
    """Compact studio parameter slider with live formatted readout and double-click reset."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        description: str,
        min_val: float,
        max_val: float,
        default_val: float,
        step: float = 1.0,
        formatter: Callable[[float], str] | None = None,
        accent: str = "cyan",
        highlight: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("InsetHighlight" if highlight else "InsetBox")
        self.setMinimumHeight(74)
        self._min = float(min_val)
        self._max = float(max_val)
        self._default = float(default_val)
        self._step = float(step)
        self._steps = max(1, int(round((self._max - self._min) / self._step)))
        self._fmt = formatter or (lambda v: f"{v:.0f}")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 7, 9, 7)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.lbl_name = QLabel(label)
        self.lbl_name.setStyleSheet("font-weight: 600; font-size: 12px; background: transparent;")
        self.lbl_val = QLabel(self._fmt(default_val))
        self.lbl_val.setObjectName("MonoValAmber" if accent == "amber" else "MonoValCyan")
        self.lbl_val.setStyleSheet("background: transparent;")
        top.addWidget(self.lbl_name)
        top.addStretch(1)
        top.addWidget(self.lbl_val)
        lay.addLayout(top)

        self.slider = _ResetSlider(Qt.Orientation.Horizontal)
        self.slider.setProperty("accent", accent)
        self.slider.setRange(0, self._steps)
        self.slider.setValue(self._to_int(default_val))
        self.slider.setToolTip(f"{description} (Double-click slider to reset)")
        self.slider.valueChanged.connect(self._on_int_changed)
        self.slider.doubleClicked.connect(self.reset_default)
        lay.addWidget(self.slider)

        self.lbl_desc = QLabel(description)
        self.lbl_desc.setObjectName("Muted")
        self.lbl_desc.setStyleSheet("font-size: 10.5px; color: #6e7f9a; background: transparent;")
        lay.addWidget(self.lbl_desc)

    def _to_int(self, val: float) -> int:
        clamped = max(self._min, min(self._max, float(val)))
        return int(round((clamped - self._min) / self._step))

    def _from_int(self, iv: int) -> float:
        return self._min + iv * self._step

    def _on_int_changed(self, iv: int) -> None:
        v = self._from_int(iv)
        self.lbl_val.setText(self._fmt(v))
        self.valueChanged.emit(v)

    def value(self) -> float:
        return self._from_int(self.slider.value())

    def set_value(self, val: float, silent: bool = True) -> None:
        if silent:
            self.slider.blockSignals(True)
        iv = self._to_int(val)
        self.slider.setValue(iv)
        self.lbl_val.setText(self._fmt(self._from_int(iv)))
        if silent:
            self.slider.blockSignals(False)

    def reset_default(self) -> None:
        self.set_value(self._default, silent=False)


class ArtifactMetricCard(QFrame):
    """Diagnostic meter card showing one of the 6 AI audio artifact signatures + plain-English cue."""

    def __init__(self, title: str, subtitle: str, parent=None):
        super().__init__(parent)
        self.setObjectName("InsetBox")
        self.setMinimumHeight(64)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("font-weight: 600; font-size: 12px; background: transparent;")
        self.lbl_score = QLabel("—")
        self.lbl_score.setObjectName("MonoValCyan")
        self.lbl_score.setStyleSheet("background: transparent;")
        top.addWidget(self.lbl_title)
        top.addStretch(1)
        top.addWidget(self.lbl_score)
        lay.addLayout(top)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        lay.addWidget(self.bar)

        self.lbl_sub = QLabel(subtitle)
        self.lbl_sub.setStyleSheet("font-size: 10.5px; color: #6e7f9a; background: transparent;")
        lay.addWidget(self.lbl_sub)

    def set_score(self, score: float | None) -> None:
        if score is None:
            self.lbl_score.setText("—")
            self.bar.setValue(0)
            return
        s = max(0.0, min(100.0, float(score)))
        self.bar.setValue(int(round(s)))
        tag = "Low" if s < 25 else ("Mod" if s < 55 else "High")
        color = "#10b981" if s < 25 else ("#f59e0b" if s < 55 else "#f43f5e")
        self.lbl_score.setText(f"{s:.0f}% ({tag})")
        self.lbl_score.setStyleSheet(f"font-family: Consolas, monospace; font-weight: 700; font-size: 11.5px; color: {color}; background: transparent;")
        self.bar.setStyleSheet(
            f"QProgressBar {{ background-color: #161f30; border: none; border-radius: 3px; }}"
            f"QProgressBar::chunk {{ background-color: {color}; border-radius: 3px; }}"
        )
