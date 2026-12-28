"""High-contrast dark mastering-console Qt 6 theme & palette (zero external dependencies)."""
from __future__ import annotations

COLORS = {
    "bg": "#0a0d13",
    "bg_elev": "#111622",
    "bg_card": "#141a28",
    "bg_inset": "#0d111b",
    "border": "#222c40",
    "border_hi": "#314261",
    "text": "#e8eef7",
    "text_dim": "#92a1b9",
    "text_muted": "#62718a",
    "cyan": "#22d3ee",
    "amber": "#f59e0b",
    "emerald": "#10b981",
    "coral": "#f43f5e",
}

STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #0a0d13;
    color: #e8eef7;
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: 13px;
}

QFrame#Card, QFrame#CleanupRack, QFrame#MasterRack, QFrame#TransportBar, QFrame#TopBar {
    background-color: #141a28;
    border: 1px solid #222c40;
    border-radius: 10px;
}

QFrame#TopBar {
    border-radius: 0px;
    border-left: none;
    border-right: none;
    border-top: none;
    background-color: #0e131e;
}

QFrame#TransportBar {
    border-radius: 0px;
    border-left: none;
    border-right: none;
    border-bottom: none;
    border-top: 1px solid #314261;
    background-color: #0e131e;
}

QFrame#CleanupRack {
    border-top: 2px solid #22d3ee;
}

QFrame#MasterRack {
    border-top: 2px solid #f59e0b;
}

QFrame#InsetBox {
    background-color: #0d111b;
    border: 1px solid #222c40;
    border-radius: 8px;
}

QFrame#InsetHighlight {
    background-color: #0d1522;
    border: 1px solid #1e5b6e;
    border-radius: 8px;
}

QLabel#BrandTitle {
    font-size: 16px;
    font-weight: 700;
    color: #e8eef7;
}

QLabel#OfflineBadge {
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 10px;
    font-weight: 700;
    color: #10b981;
    background-color: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 9px;
    padding: 2px 8px;
}

QLabel#SectionTitle {
    font-size: 14px;
    font-weight: 700;
    color: #e8eef7;
}

QLabel#SubSectionCyan {
    font-size: 11px;
    font-weight: 700;
    color: #22d3ee;
    letter-spacing: 0.6px;
}

QLabel#SubSectionAmber {
    font-size: 11px;
    font-weight: 700;
    color: #f59e0b;
    letter-spacing: 0.6px;
}

QLabel#Muted {
    color: #7d8da6;
    font-size: 11.5px;
}

QLabel#MonoValCyan {
    font-family: "Cascadia Code", Consolas, monospace;
    font-weight: 700;
    font-size: 12px;
    color: #22d3ee;
}

QLabel#MonoValAmber {
    font-family: "Cascadia Code", Consolas, monospace;
    font-weight: 700;
    font-size: 12px;
    color: #f59e0b;
}

QLabel#LufsBig {
    font-family: "Cascadia Code", Consolas, monospace;
    font-weight: 700;
    font-size: 19px;
    color: #e8eef7;
}

QLabel#Timecode {
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 13px;
    font-weight: 600;
    color: #e8eef7;
    background-color: #0d111b;
    border: 1px solid #222c40;
    border-radius: 7px;
    padding: 5px 10px;
}

QPushButton {
    background-color: #1a2235;
    color: #e8eef7;
    border: 1px solid #2d3c57;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #222e46;
    border-color: #3d5278;
}
QPushButton:disabled {
    color: #54627a;
    background-color: #121722;
    border-color: #1d2536;
}

QPushButton#PrimaryBtn {
    background-color: #14b8d4;
    color: #041219;
    border: 1px solid #22d3ee;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover {
    background-color: #22d3ee;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #163b45;
    color: #52737c;
    border-color: #1e4b57;
}

QPushButton#DeltaBtn {
    background-color: rgba(244, 63, 94, 0.16);
    color: #fda4af;
    border: 1px solid rgba(244, 63, 94, 0.48);
    font-weight: 700;
}
QPushButton#DeltaBtn:hover {
    background-color: rgba(244, 63, 94, 0.28);
}
QPushButton#DeltaBtn:checked {
    background-color: #f43f5e;
    color: #ffffff;
    border-color: #fb7185;
}

QPushButton#ABBtn {
    background-color: #0d111b;
    color: #92a1b9;
    border: 1px solid #2a3750;
    font-weight: 700;
    padding: 6px 12px;
}
QPushButton#ABBtn:checked {
    background-color: #22d3ee;
    color: #041219;
    border-color: #22d3ee;
}

QPushButton#BypassBtn:checked {
    background-color: #f59e0b;
    color: #0a0d13;
    border-color: #fbbf24;
}

QPushButton#LoopBtn:checked {
    background-color: rgba(245, 158, 11, 0.22);
    color: #fbbf24;
    border-color: #f59e0b;
}

QPushButton#MuteBtn:checked {
    background-color: #f43f5e;
    color: #ffffff;
    border-color: #f43f5e;
}
QPushButton#SoloBtn:checked {
    background-color: #f59e0b;
    color: #0a0d13;
    border-color: #f59e0b;
}

QPushButton#ModePill {
    background-color: #0d111b;
    color: #92a1b9;
    border: 1px solid #233049;
    border-radius: 7px;
    padding: 5px 14px;
    font-weight: 700;
    font-size: 12.5px;
}
QPushButton#ModePill:checked {
    background-color: #192940;
    color: #22d3ee;
    border: 1px solid #22d3ee;
}

QPushButton#StyleCard {
    background-color: #0d121d;
    color: #d6e0f0;
    border: 1px solid #24314a;
    border-radius: 10px;
    padding: 10px 10px;
    text-align: left;
    font-weight: 700;
    font-size: 12.5px;
}
QPushButton#StyleCard:hover {
    background-color: #151e30;
    border-color: #3a5078;
}
QPushButton#StyleCard:checked {
    background-color: #112636;
    color: #ffffff;
    border: 1.5px solid #22d3ee;
}

QTabWidget::pane {
    border: none;
    background-color: transparent;
}
QTabBar::tab {
    background-color: #0d111b;
    color: #92a1b9;
    border: 1px solid #222c40;
    border-radius: 7px;
    padding: 7px 16px;
    margin-right: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #192234;
    color: #22d3ee;
    border-color: #355075;
}

QComboBox {
    background-color: #0d111b;
    color: #e8eef7;
    border: 1px solid #26334a;
    border-radius: 6px;
    padding: 5px 10px;
}
QComboBox:hover { border-color: #3a4f73; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background-color: #141a28;
    color: #e8eef7;
    selection-background-color: #1e3a5f;
    border: 1px solid #314261;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #233047;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #22d3ee;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #22d3ee;
    border: 2px solid #07131c;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider[accent="amber"]::sub-page:horizontal {
    background: #f59e0b;
}
QSlider[accent="amber"]::handle:horizontal {
    background: #f59e0b;
}

QProgressBar {
    background-color: #0d111b;
    border: 1px solid #222c40;
    border-radius: 4px;
    text-align: center;
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 10px;
    height: 10px;
}
QProgressBar::chunk {
    background-color: #22d3ee;
    border-radius: 3px;
}

QCheckBox {
    spacing: 7px;
    color: #cfd9e8;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #334666;
    background-color: #0d111b;
}
QCheckBox::indicator:checked {
    background-color: #22d3ee;
    border-color: #22d3ee;
}

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical {
    background: #0a0d13;
    width: 9px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #26334a;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
"""
