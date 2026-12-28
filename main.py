"""ZeroSheen — Fast, Low-Memory Native Qt 6 Desktop Entry Point (100% Offline, Zero Browser)."""
from __future__ import annotations

import os
import sys

# Limit BLAS thread pools BEFORE importing NumPy/SciPy (saves ~450 MB virtual commit RAM!)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from zerosheen import APP_NAME
from zerosheen.ui.theme import STUDIO_QSS
from zerosheen.ui.main_window import MainWindow


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STUDIO_QSS)

    win = MainWindow()
    win.show()

    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        win._load_single_file(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
