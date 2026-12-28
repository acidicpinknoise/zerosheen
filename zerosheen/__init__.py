"""ZeroSheen — Clean-Room Offline Native AI Audio Cleanup, Stem Mixing & Mastering."""
import os

# Prevent OpenBLAS / MKL from reserving 250-450 MB of unused multi-thread virtual commit memory
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

__version__ = "1.0.0"
APP_NAME = "ZeroSheen"
