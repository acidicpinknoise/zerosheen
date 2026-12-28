"""
60 fps Hardware-Rendered Studio Mastering Meters:
  - L/R True-Peak/Level vertical bars
  - 4-Band Multiband Compressor Gain Reduction bars (Low / Lo-Mid / Hi-Mid / High) + Limiter GR bar
  - Live Stereo Lissajous Vectorscope & Phase Correlation Bar
"""
from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QLinearGradient, QFont
from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from zerosheen.engine.audio_engine import LiveTelemetry


class MetersCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(215)
        self._vector_lr = np.zeros((0, 2), dtype=np.float32)
        self._smooth_l = -80.0
        self._smooth_r = -80.0
        self._smooth_gr = [0.0, 0.0, 0.0, 0.0, 0.0]

    def update_telemetry(self, tel: "LiveTelemetry") -> None:
        self._vector_lr = tel.vector_lr
        self._smooth_l = max(tel.level_l_db, self._smooth_l * 0.84 + tel.level_l_db * 0.16)
        self._smooth_r = max(tel.level_r_db, self._smooth_r * 0.84 + tel.level_r_db * 0.16)
        grs = list(tel.band_gr_db[:4]) + [tel.limiter_gr_db]
        for i in range(5):
            v = float(grs[i])
            self._smooth_gr[i] = min(v, self._smooth_gr[i] * 0.82 + v * 0.18)
        self.update()

    @staticmethod
    def _db_to_norm(db: float, floor_db: float = -60.0) -> float:
        return max(0.0, min(1.0, (db - floor_db) / (0.0 - floor_db)))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())

        p.fillRect(self.rect(), QColor("#0b0f18"))
        p.setPen(QPen(QColor("#222c40"), 1))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 8, 8)

        font = QFont("Consolas", 8)
        p.setFont(font)

        # ---- Left section: L / R Output Bars ----
        bar_top = 18.0
        bar_h = max(40.0, h - 44.0)
        grad = QLinearGradient(0, bar_top + bar_h, 0, bar_top)
        grad.setColorAt(0.0, QColor("#10b981"))
        grad.setColorAt(0.75, QColor("#22d3ee"))
        grad.setColorAt(0.90, QColor("#f59e0b"))
        grad.setColorAt(1.0, QColor("#f43f5e"))

        for idx, (lbl, db) in enumerate([("L", self._smooth_l), ("R", self._smooth_r)]):
            bx = 14.0 + idx * 18.0
            p.fillRect(QRectF(bx, bar_top, 12.0, bar_h), QColor("#151e30"))
            norm = self._db_to_norm(db)
            fh = norm * bar_h
            if fh > 0.5:
                p.fillRect(QRectF(bx, bar_top + bar_h - fh, 12.0, fh), QBrush(grad))
            p.setPen(QColor("#7d8da6"))
            p.drawText(QRectF(bx - 2, bar_top + bar_h + 4, 16, 14), Qt.AlignmentFlag.AlignCenter, lbl)

        # ---- Middle section: 4-Band Comp GR + Limiter GR (top-down orange/coral bars) ----
        gr_labels = ["LO", "LM", "HM", "HI", "LIM"]
        gr_x0 = 60.0
        for i, lbl in enumerate(gr_labels):
            gx = gr_x0 + i * 20.0
            p.fillRect(QRectF(gx, bar_top, 13.0, bar_h), QColor("#151e30"))
            gr_norm = min(1.0, abs(self._smooth_gr[i]) / 12.0)
            gh = gr_norm * bar_h
            if gh > 0.5:
                col = QColor("#f43f5e") if i == 4 else QColor("#f59e0b")
                p.fillRect(QRectF(gx, bar_top, 13.0, gh), col)
            p.setPen(QColor("#f43f5e" if i == 4 else "#7d8da6"))
            p.drawText(QRectF(gx - 4, bar_top + bar_h + 4, 21, 14), Qt.AlignmentFlag.AlignCenter, lbl)

        p.setPen(QColor("#62718a"))
        p.drawText(QRectF(gr_x0, 2, 100, 14), Qt.AlignmentFlag.AlignLeft, "GAIN REDUCT (dB)")

        # ---- Right section: Lissajous Stereo Vectorscope ----
        vx0 = 170.0
        vw = max(60.0, w - vx0 - 12.0)
        vh = min(vw, bar_h)
        cx = vx0 + vw * 0.5
        cy = bar_top + bar_h * 0.5
        rad = vh * 0.46

        p.setPen(QColor("#62718a"))
        p.drawText(QRectF(vx0, 2, vw, 14), Qt.AlignmentFlag.AlignCenter, "STEREO SCOPE")

        # Scope crosshairs & outer circle
        p.setPen(QPen(QColor("#1c273d"), 1))
        p.drawEllipse(QPointF(cx, cy), rad, rad)
        p.drawLine(QPointF(cx - rad, cy), QPointF(cx + rad, cy))
        p.drawLine(QPointF(cx, cy - rad), QPointF(cx, cy + rad))
        # Diagonal L / R axes
        d = rad * 0.707
        p.setPen(QPen(QColor("#162033"), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
        p.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))

        vec = self._vector_lr
        if vec.shape[0] > 0:
            p.setPen(QPen(QColor(34, 211, 238, 180), 1.4))
            # Rotate 45 deg: Mid = vertical (L+R), Side = horizontal (L-R)
            side = (vec[:, 0] - vec[:, 1]) * 0.707
            mid = (vec[:, 0] + vec[:, 1]) * 0.707
            pts = [
                QPointF(
                    cx + float(np.clip(side[k], -1.0, 1.0)) * rad,
                    cy - float(np.clip(mid[k], -1.0, 1.0)) * rad,
                )
                for k in range(0, vec.shape[0], 2)
            ]
            if len(pts) > 1:
                p.drawPolyline(pts)
