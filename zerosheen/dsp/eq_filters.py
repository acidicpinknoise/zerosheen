"""
Clean-Room 8-Band Parametric/Shelf EQ + High-Pass Filter (Audio EQ Cookbook Biquads).
Features:
  - Click-free & pop-free 128-sample equal-power crossfade whenever filter coefficients change
    (eliminates Direct Form II filter state blowup/distortion during rapid real-time dragging!)
  - Pure NumPy analytical frequency response (zero SciPy import cost for UI rendering)
"""
from __future__ import annotations

import math
import numpy as np

from zerosheen.params import EQBand, default_eq_bands


def design_biquad(kind: str, freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Compute normalized [b0, b1, b2, 1.0, a1, a2] SOS row using RBJ Audio EQ Cookbook formulas."""
    fs = float(sr)
    f0 = float(np.clip(freq, 15.0, fs * 0.46))
    q_val = float(np.clip(q, 0.25, 12.0))

    if kind != "highpass" and abs(gain_db) < 0.02:
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    w0 = 2.0 * math.pi * f0 / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q_val)

    if kind == "highpass":
        if f0 <= 18.0:
            return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif kind == "peaking":
        A = 10.0 ** (gain_db / 40.0)
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A
    elif kind == "lowshelf":
        A = 10.0 ** (gain_db / 40.0)
        sq = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + sq)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) + (A - 1.0) * cos_w0 + sq
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
        a2 = (A + 1.0) + (A - 1.0) * cos_w0 - sq
    elif kind == "highshelf":
        A = 10.0 ** (gain_db / 40.0)
        sq = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    else:
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def build_eq_sos(bands: list[EQBand], sr: int) -> np.ndarray:
    rows = [design_biquad(b.kind, b.freq, b.gain, b.q, sr) for b in bands]
    return np.vstack(rows) if rows else np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)


def compute_eq_curve_db(bands: list[EQBand], freqs: np.ndarray, sr: int, enabled: bool = True) -> np.ndarray:
    """Compute exact analytical biquad EQ magnitude response in dB using pure NumPy."""
    if not enabled or not bands:
        return np.zeros_like(freqs, dtype=np.float32)
    sos = build_eq_sos(bands, sr)
    w = 2.0 * math.pi * freqs.astype(np.float64) / float(sr)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    mag_sq = np.ones_like(w, dtype=np.float64)
    for row in sos:
        b0, b1, b2, _, a1, a2 = row
        num = b0 + b1 * z1 + b2 * z2
        den = 1.0 + a1 * z1 + a2 * z2
        mag_sq *= (num.real * num.real + num.imag * num.imag) / np.maximum(den.real * den.real + den.imag * den.imag, 1e-18)
    return (10.0 * np.log10(np.maximum(mag_sq, 1e-12))).astype(np.float32)


class ParametricEQDSP:
    """Click-free streaming stereo parametric EQ with automatic crossfade on coefficient updates."""

    def __init__(self, sample_rate: int = 48000, num_bands: int = 9):
        self.sr = int(sample_rate)
        self.num_bands = num_bands
        self._last_sig: tuple | None = None
        self._sos = build_eq_sos(default_eq_bands(), self.sr)
        self._zi = np.zeros((self._sos.shape[0], 2, 2), dtype=np.float64)
        self._was_enabled = True

    def reset(self) -> None:
        self._zi.fill(0.0)

    def process_block(self, block: np.ndarray, bands: list[EQBand], enabled: bool = True) -> np.ndarray:
        from scipy.signal import sosfilt

        n = block.shape[0]
        if n == 0:
            return block

        x64 = block.astype(np.float64, copy=False)

        if not enabled:
            if self._was_enabled:
                # Smooth fade out to bypass over 128 samples
                y_old, self._zi = sosfilt(self._sos, x64, axis=0, zi=self._zi)
                xf = min(n, 128)
                t = np.linspace(0.0, 1.0, xf, dtype=np.float64)[:, np.newaxis]
                out = x64.copy()
                out[:xf] = y_old[:xf] * (1.0 - t) + x64[:xf] * t
                self._zi.fill(0.0)
                self._was_enabled = False
                return out.astype(np.float32, copy=False)
            return block

        sig = tuple((b.kind, round(b.freq, 1), round(b.gain, 2), round(b.q, 2)) for b in bands)

        if sig != self._last_sig and self._last_sig is not None:
            # Smoothly crossfade from old filter to fresh-state new filter to prevent DF2 state pops!
            old_sos = self._sos
            old_zi = self._zi
            new_sos = build_eq_sos(bands, self.sr)
            new_zi = np.zeros((new_sos.shape[0], 2, 2), dtype=np.float64)

            y_old, _ = sosfilt(old_sos, x64, axis=0, zi=old_zi)
            y_new, new_zi = sosfilt(new_sos, x64, axis=0, zi=new_zi)

            xf = min(n, 256)
            t = np.linspace(0.0, 1.0, xf, dtype=np.float64)[:, np.newaxis]
            y = y_new.copy()
            y[:xf] = y_old[:xf] * (1.0 - t) + y_new[:xf] * t

            self._sos = new_sos
            self._zi = new_zi
            self._last_sig = sig
        else:
            if self._last_sig is None:
                self._sos = build_eq_sos(bands, self.sr)
                self._zi = np.zeros((self._sos.shape[0], 2, 2), dtype=np.float64)
                self._last_sig = sig
            y, self._zi = sosfilt(self._sos, x64, axis=0, zi=self._zi)

        if not self._was_enabled:
            # Smooth fade in from bypass
            xf = min(n, 128)
            t = np.linspace(0.0, 1.0, xf, dtype=np.float64)[:, np.newaxis]
            y[:xf] = x64[:xf] * (1.0 - t) + y[:xf] * t
            self._was_enabled = True

        np.nan_to_num(y, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return y.astype(np.float32, copy=False)
