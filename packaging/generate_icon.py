"""Generate crisp multi-resolution ZeroSheen application icon (PNG + Windows ICO) using PySide6."""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QRectF, QPointF, QBuffer, QIODevice
from PySide6.QtGui import (
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QLinearGradient,
    QRadialGradient,
    QColor,
    QPen,
)


def render_icon(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    s = float(size)
    pad = s * 0.055
    rect = QRectF(pad, pad, s - 2 * pad, s - 2 * pad)
    radius = s * 0.22

    # Rounded dark studio tile with subtle radial depth
    bg_path = QPainterPath()
    bg_path.addRoundedRect(rect, radius, radius)

    bg_grad = QRadialGradient(s * 0.34, s * 0.28, s * 0.85)
    bg_grad.setColorAt(0.0, QColor("#18253F"))
    bg_grad.setColorAt(0.62, QColor("#0D1424"))
    bg_grad.setColorAt(1.0, QColor("#080C16"))
    p.fillPath(bg_path, bg_grad)

    # Subtle cyan/amber edge sheen rim
    rim_grad = QLinearGradient(0, 0, s, s)
    rim_grad.setColorAt(0.0, QColor(34, 211, 238, 170))
    rim_grad.setColorAt(0.55, QColor(56, 189, 248, 65))
    rim_grad.setColorAt(1.0, QColor(245, 158, 11, 145))
    p.setPen(QPen(rim_grad, max(1.0, s * 0.028)))
    p.drawPath(bg_path)

    # Subtle inner studio ring
    ring_r = s * 0.33
    center = QPointF(s * 0.50, s * 0.50)
    ring_pen = QPen(QColor(34, 211, 238, 46), max(1.0, s * 0.024))
    p.setPen(ring_pen)
    p.drawEllipse(center, ring_r, ring_r)

    # Clean harmonic waveform bars (symmetric audio pulse transitioning cyan -> bright teal -> warm amber)
    heights = [0.16, 0.34, 0.56, 0.40, 0.24]
    n_bars = len(heights)
    bar_w = s * 0.082
    gap = s * 0.052
    total_w = n_bars * bar_w + (n_bars - 1) * gap
    x0 = (s - total_w) * 0.5

    bar_grad = QLinearGradient(x0, s * 0.22, x0 + total_w, s * 0.78)
    bar_grad.setColorAt(0.0, QColor("#22D3EE"))
    bar_grad.setColorAt(0.55, QColor("#38BDF8"))
    bar_grad.setColorAt(1.0, QColor("#F59E0B"))

    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bar_grad)
    for idx, h_frac in enumerate(heights):
        bh = max(bar_w, s * h_frac)
        bx = x0 + idx * (bar_w + gap)
        by = (s - bh) * 0.5
        p.drawRoundedRect(QRectF(bx, by, bar_w, bh), bar_w * 0.5, bar_w * 0.5)

    # Crisp diagonal clean-sweep highlight arc ("Zero Sheen" clarity cue)
    sweep_path = QPainterPath()
    sweep_path.moveTo(s * 0.21, s * 0.74)
    sweep_path.cubicTo(s * 0.38, s * 0.62, s * 0.60, s * 0.36, s * 0.79, s * 0.25)
    sweep_grad = QLinearGradient(s * 0.21, s * 0.74, s * 0.79, s * 0.25)
    sweep_grad.setColorAt(0.0, QColor(34, 211, 238, 0))
    sweep_grad.setColorAt(0.45, QColor(232, 248, 255, 215))
    sweep_grad.setColorAt(1.0, QColor(245, 158, 11, 220))
    sweep_pen = QPen(sweep_grad, max(1.2, s * 0.036), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    p.setPen(sweep_pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(sweep_path)

    p.end()
    return img


def qimage_to_png_bytes(img: QImage) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


def write_ico(path: Path, png_entries: list[tuple[int, bytes]]) -> None:
    count = len(png_entries)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    directory = bytearray()
    payload = bytearray()
    for sz, data in png_entries:
        w = 0 if sz >= 256 else sz
        h = 0 if sz >= 256 else sz
        directory.extend(struct.pack("<BBBBHHII", w, h, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    path.write_bytes(header + bytes(directory) + bytes(payload))


def main() -> int:
    app = QGuiApplication(sys.argv)
    root = Path(__file__).resolve().parent.parent
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    sizes = [256, 128, 64, 48, 32, 16]
    entries: list[tuple[int, bytes]] = []
    for sz in sizes:
        img = render_icon(sz)
        png_data = qimage_to_png_bytes(img)
        entries.append((sz, png_data))
        if sz == 256:
            (assets / "zerosheen.png").write_bytes(png_data)

    write_ico(assets / "zerosheen.ico", entries)
    print(f"Generated {assets / 'zerosheen.ico'} ({(assets / 'zerosheen.ico').stat().st_size} bytes) and zerosheen.png")
    del app
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
