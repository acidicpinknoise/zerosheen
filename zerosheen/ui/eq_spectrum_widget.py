"""
Hardware-Rendered Interactive 8-Band Parametric EQ + Live Pre/Post FFT Spectrum + AI Artifact Hotspot Canvas.
  - Drag any EQ node to adjust frequency & gain in real time
  - Scroll mouse wheel over a node to adjust Q factor
  - Double-click a node to flatten its gain back to 0 dB
  - Shows shaded coral AI artifact frequency zones directly behind the EQ curve
"""
from __future__ import annotations

import math
import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QPainterPath, QLinearGradient, QFont
from PySide6.QtWidgets import QWidget

from zerosheen.params import EQBand, default_eq_bands
from zerosheen.dsp.eq_filters import compute_eq_curve_db


class EQSpectrumWidget(QWidget):
    bandsChanged = Signal()
    hoverTextChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(235)
        self.setMouseTracking(True)

        self.sr = 48000
        self.bands: list[EQBand] = default_eq_bands()
        self.eq_enabled = True

        self._f_min = 24.0
        self._f_max = 19500.0
        self._db_range = 12.0
        self._pad_l = 36.0
        self._pad_r = 14.0
        self._pad_t = 14.0
        self._pad_b = 24.0

        self._grid_freqs = np.geomspace(self._f_min, self._f_max, 220).astype(np.float32)
        self._eq_curve_db = np.zeros_like(self._grid_freqs)

        # Live pre/post FFT spectra
        self._vis_freqs = np.geomspace(self._f_min, self._f_max, 128).astype(np.float32)
        self._pre_fft = np.full(128, -90.0, dtype=np.float32)
        self._post_fft = np.full(128, -90.0, dtype=np.float32)

        # Static scanner AI artifact hotspot intensity mapped to _vis_freqs
        self._hotspot_curve = np.zeros(128, dtype=np.float32)

        self._selected_idx = -1
        self._hover_idx = -1
        self._dragging = False
        self._recompute_curve()

    def set_bands(self, bands: list[EQBand], enabled: bool = True, sr: int = 48000) -> None:
        self.bands = bands
        self.eq_enabled = enabled
        self.sr = sr
        self._recompute_curve()
        self.update()

    def set_live_spectra(self, pre_db: np.ndarray, post_db: np.ndarray, vis_freqs: np.ndarray | None = None) -> None:
        if vis_freqs is not None and vis_freqs.size == pre_db.size:
            self._vis_freqs = vis_freqs
        self._pre_fft = pre_db
        self._post_fft = post_db
        self.update()

    def set_artifact_hotspots(self, freqs: np.ndarray, hotspot_scores: np.ndarray) -> None:
        if freqs.size > 0 and hotspot_scores.size == freqs.size:
            self._hotspot_curve = np.interp(self._vis_freqs, freqs, hotspot_scores).astype(np.float32)
        else:
            self._hotspot_curve.fill(0.0)
        self.update()

    def _recompute_curve(self) -> None:
        self._eq_curve_db = compute_eq_curve_db(self.bands, self._grid_freqs, self.sr, enabled=self.eq_enabled)

    def _freq_to_x(self, f: float) -> float:
        pw = max(1.0, self.width() - self._pad_l - self._pad_r)
        t = (math.log10(max(self._f_min, min(self._f_max, f))) - math.log10(self._f_min)) / (
            math.log10(self._f_max) - math.log10(self._f_min)
        )
        return self._pad_l + t * pw

    def _x_to_freq(self, x: float) -> float:
        pw = max(1.0, self.width() - self._pad_l - self._pad_r)
        t = max(0.0, min(1.0, (x - self._pad_l) / pw))
        return 10.0 ** (math.log10(self._f_min) + t * (math.log10(self._f_max) - math.log10(self._f_min)))

    def _gain_to_y(self, db: float) -> float:
        ph = max(1.0, self.height() - self._pad_t - self._pad_b)
        t = (self._db_range - max(-self._db_range, min(self._db_range, db))) / (2.0 * self._db_range)
        return self._pad_t + t * ph

    def _y_to_gain(self, y: float) -> float:
        ph = max(1.0, self.height() - self._pad_t - self._pad_b)
        t = max(0.0, min(1.0, (y - self._pad_t) / ph))
        return self._db_range - t * (2.0 * self._db_range)

    def _spec_to_y(self, db: float) -> float:
        ph = max(1.0, self.height() - self._pad_t - self._pad_b)
        # Map -84 dB .. -4 dB across plot height
        t = (-4.0 - max(-84.0, min(-4.0, float(db)))) / 80.0
        return self._pad_t + t * ph

    def _find_node_at(self, pos: QPointF) -> int:
        best_i = -1
        best_d = 15.0
        for i, b in enumerate(self.bands):
            nx = self._freq_to_x(b.freq)
            ny = self._gain_to_y(0.0 if b.kind == "highpass" else b.gain)
            d = math.hypot(pos.x() - nx, pos.y() - ny)
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    def _emit_hover_text(self, idx: int) -> None:
        if 0 <= idx < len(self.bands):
            b = self.bands[idx]
            f_txt = f"{b.freq/1000:.2f} kHz" if b.freq >= 1000 else f"{b.freq:.0f} Hz"
            if b.kind == "highpass":
                self.hoverTextChanged.emit(f"HPF: {f_txt} (Q {b.q:.2f})")
            else:
                self.hoverTextChanged.emit(f"{b.name}: {f_txt} | {b.gain:+.1f} dB | Q {b.q:.2f}")
        else:
            self.hoverTextChanged.emit("Drag any band • Wheel adjusts Q • Double-click resets")

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._find_node_at(event.position())
            if idx >= 0:
                self._selected_idx = idx
                self._dragging = True
                self._emit_hover_text(idx)
                self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._dragging and 0 <= self._selected_idx < len(self.bands):
            b = self.bands[self._selected_idx]
            freq = self._x_to_freq(pos.x())
            if b.kind == "highpass":
                b.freq = round(float(np.clip(freq, 18.0, 220.0)), 1)
            else:
                b.freq = round(float(np.clip(freq, 28.0, 18000.0)), 1)
                b.gain = round(float(np.clip(self._y_to_gain(pos.y()), -12.0, 12.0)), 1)
            self._recompute_curve()
            self._emit_hover_text(self._selected_idx)
            self.bandsChanged.emit()
            self.update()
        else:
            idx = self._find_node_at(pos)
            if idx != self._hover_idx:
                self._hover_idx = idx
                self.setCursor(Qt.CursorShape.OpenHandCursor if idx >= 0 else Qt.CursorShape.CrossCursor)
                self._emit_hover_text(idx)
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.update()

    def mouseDoubleClickEvent(self, event):
        idx = self._find_node_at(event.position())
        if idx >= 0:
            b = self.bands[idx]
            if b.kind == "highpass":
                b.freq = 30.0
            else:
                b.gain = 0.0
            self._recompute_curve()
            self._emit_hover_text(idx)
            self.bandsChanged.emit()
            self.update()

    def wheelEvent(self, event):
        idx = self._hover_idx if self._hover_idx >= 0 else self._selected_idx
        if 0 <= idx < len(self.bands):
            delta = event.angleDelta().y() / 120.0
            b = self.bands[idx]
            b.q = round(float(np.clip(b.q * (1.12 ** delta), 0.35, 8.0)), 2)
            self._recompute_curve()
            self._emit_hover_text(idx)
            self.bandsChanged.emit()
            self.update()
            event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        plot_rect = QRectF(self._pad_l, self._pad_t, w - self._pad_l - self._pad_r, h - self._pad_t - self._pad_b)

        p.fillRect(self.rect(), QColor("#0b0f18"))
        p.setPen(QPen(QColor("#222c40"), 1))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 8, 8)

        # Frequency vertical grid lines
        font_grid = QFont("Consolas", 8)
        p.setFont(font_grid)
        for f, lbl in [(30, "30"), (60, "60"), (125, "125"), (250, "250"), (500, "500"),
                       (1000, "1k"), (2000, "2k"), (4000, "4k"), (8000, "8k"), (16000, "16k")]:
            x = self._freq_to_x(f)
            p.setPen(QPen(QColor("#182234"), 1))
            p.drawLine(QPointF(x, plot_rect.top()), QPointF(x, plot_rect.bottom()))
            p.setPen(QColor("#60728f"))
            p.drawText(QRectF(x - 16, plot_rect.bottom() + 4, 32, 16), Qt.AlignmentFlag.AlignCenter, lbl)

        # dB horizontal grid lines
        for db in (-12, -6, 0, 6, 12):
            y = self._gain_to_y(db)
            p.setPen(QPen(QColor("#283752" if db == 0 else "#182234"), 1.2 if db == 0 else 1))
            p.drawLine(QPointF(plot_rect.left(), y), QPointF(plot_rect.right(), y))
            p.setPen(QColor("#60728f"))
            p.drawText(QRectF(2, y - 7, self._pad_l - 6, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{db:+d}")

        # Clip plotting to inner plot area
        p.save()
        p.setClipRect(plot_rect)

        # 1. Shaded Coral AI Artifact Hotspot Overlay (frequency zones where shimmer/fog/resonances live)
        if np.max(self._hotspot_curve) > 0.12:
            for i in range(len(self._vis_freqs) - 1):
                hs = float(self._hotspot_curve[i])
                if hs > 0.15:
                    x0 = self._freq_to_x(float(self._vis_freqs[i]))
                    x1 = self._freq_to_x(float(self._vis_freqs[i + 1]))
                    alpha = int(min(72, (hs - 0.12) * 85))
                    p.fillRect(QRectF(x0, plot_rect.top(), max(1.0, x1 - x0 + 0.5), plot_rect.height()), QColor(244, 63, 94, alpha))

        # 2. Pre-Processing Original Live FFT (dashed ghost curve)
        if np.max(self._pre_fft) > -82.0:
            path_pre = QPainterPath()
            for i in range(len(self._vis_freqs)):
                pt = QPointF(self._freq_to_x(float(self._vis_freqs[i])), self._spec_to_y(float(self._pre_fft[i])))
                if i == 0:
                    path_pre.moveTo(pt)
                else:
                    path_pre.lineTo(pt)
            pen_pre = QPen(QColor(148, 163, 184, 130), 1.3, Qt.PenStyle.DashLine)
            p.setPen(pen_pre)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path_pre)

        # 3. Post-Processing Cleaned Live FFT (soft cyan gradient fill)
        if np.max(self._post_fft) > -82.0:
            path_post = QPainterPath()
            fill_post = QPainterPath()
            first_x = self._freq_to_x(float(self._vis_freqs[0]))
            fill_post.moveTo(first_x, plot_rect.bottom())
            for i in range(len(self._vis_freqs)):
                pt = QPointF(self._freq_to_x(float(self._vis_freqs[i])), self._spec_to_y(float(self._post_fft[i])))
                if i == 0:
                    path_post.moveTo(pt)
                else:
                    path_post.lineTo(pt)
                fill_post.lineTo(pt)
            fill_post.lineTo(self._freq_to_x(float(self._vis_freqs[-1])), plot_rect.bottom())
            fill_post.closeSubpath()

            grad = QLinearGradient(0, plot_rect.top(), 0, plot_rect.bottom())
            grad.setColorAt(0.0, QColor(34, 211, 238, 68))
            grad.setColorAt(1.0, QColor(34, 211, 238, 6))
            p.fillPath(fill_post, QBrush(grad))
            p.setPen(QPen(QColor(34, 211, 238, 185), 1.5))
            p.drawPath(path_post)

        # 4. EQ Response Curve
        eq_path = QPainterPath()
        eq_fill = QPainterPath()
        y0 = self._gain_to_y(0.0)
        eq_fill.moveTo(self._freq_to_x(float(self._grid_freqs[0])), y0)
        for i in range(len(self._grid_freqs)):
            pt = QPointF(self._freq_to_x(float(self._grid_freqs[i])), self._gain_to_y(float(self._eq_curve_db[i])))
            if i == 0:
                eq_path.moveTo(pt)
            else:
                eq_path.lineTo(pt)
            eq_fill.lineTo(pt)
        eq_fill.lineTo(self._freq_to_x(float(self._grid_freqs[-1])), y0)
        eq_fill.closeSubpath()

        curve_col = QColor("#f59e0b") if self.eq_enabled else QColor("#475569")
        p.fillPath(eq_fill, QColor(245, 158, 11, 28) if self.eq_enabled else QColor(71, 85, 105, 16))
        p.setPen(QPen(curve_col, 2.2))
        p.drawPath(eq_path)

        p.restore()

        # 5. Draggable EQ Band Nodes
        for i, b in enumerate(self.bands):
            nx = self._freq_to_x(b.freq)
            ny = self._gain_to_y(0.0 if b.kind == "highpass" else b.gain)
            active = (i == self._selected_idx) or (i == self._hover_idx)
            r = 7.5 if active else 5.5
            fill_c = QColor("#22d3ee") if b.kind == "highpass" else (QColor("#fbbf24") if active else QColor("#f59e0b"))
            if not self.eq_enabled:
                fill_c = QColor("#4b5563")
            if active:
                p.setBrush(QColor(fill_c.red(), fill_c.green(), fill_c.blue(), 65))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(nx, ny), r + 4.5, r + 4.5)
            p.setBrush(fill_c)
            p.setPen(QPen(QColor("#09111c"), 1.6))
            p.drawEllipse(QPointF(nx, ny), r, r)
