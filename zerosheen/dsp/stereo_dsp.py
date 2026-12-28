"""
Stereo Field Processor (Glitch-Free Streaming):
  - Linkwitz-Riley LR4 Bass-Mono Crossover (60–220 Hz) with click-free crossfade on cutoff sweep
  - Per-sample ramped Mid/Side Stereo Width control (0% mono .. 100% neutral .. 200% wide)
  - Real-time Stereo Phase Correlation telemetry (-1.0 .. +1.0)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from zerosheen.params import StereoParams


def _lr4_pair(fc: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    fc_c = float(np.clip(fc, 35.0, sr * 0.42))
    lp2 = butter(2, fc_c, btype="lowpass", fs=sr, output="sos")
    hp2 = butter(2, fc_c, btype="highpass", fs=sr, output="sos")
    return np.vstack([lp2, lp2]), np.vstack([hp2, hp2])


class StereoFieldDSP:
    """Click-free streaming M/S stereo width + Linkwitz-Riley LR4 bass-mono processor."""

    def __init__(self, sample_rate: int = 48000):
        self.sr = int(sample_rate)
        self._bm_freq = 120.0
        self._lp_sos, self._hp_sos = _lr4_pair(self._bm_freq, self.sr)
        self.reset()

    def reset(self) -> None:
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2, 2), dtype=np.float64)
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2, 2), dtype=np.float64)
        self._prev_width = 1.0
        self.last_correlation = 1.0

    def _run_bm(self, x: np.ndarray, lp_sos, hp_sos, lp_zi, hp_zi, w_ramp: np.ndarray):
        low, new_lp_zi = sosfilt(lp_sos, x, axis=0, zi=lp_zi)
        high, new_hp_zi = sosfilt(hp_sos, x, axis=0, zi=hp_zi)
        low_m = 0.5 * (low[:, 0] + low[:, 1])
        low_mono = np.stack([low_m, low_m], axis=1)
        hm = 0.5 * (high[:, 0] + high[:, 1])
        hs = 0.5 * (high[:, 0] - high[:, 1]) * w_ramp
        high_w = np.stack([hm + hs, hm - hs], axis=1)
        return low_mono + high_w, new_lp_zi, new_hp_zi

    def process_block(self, block: np.ndarray, params: StereoParams, enabled: bool = True) -> np.ndarray:
        n = block.shape[0]
        if n == 0:
            return block
        x = block.astype(np.float64, copy=False)

        target_w = float(params.width) if enabled else 1.0
        w_ramp = np.linspace(self._prev_width, target_w, n, dtype=np.float64)
        self._prev_width = target_w

        if enabled and (params.bass_mono_freq >= 40.0 or abs(target_w - 1.0) > 1e-3 or abs(w_ramp[0] - 1.0) > 1e-3):
            if params.bass_mono_freq >= 40.0:
                if abs(params.bass_mono_freq - self._bm_freq) > 1.5:
                    # Smooth crossfade on crossover frequency change (prevents LR4 filter pop!)
                    y_old, _, _ = self._run_bm(x, self._lp_sos, self._hp_sos, self._lp_zi, self._hp_zi, w_ramp)
                    self._bm_freq = float(params.bass_mono_freq)
                    self._lp_sos, self._hp_sos = _lr4_pair(self._bm_freq, self.sr)
                    fresh_lp = np.zeros_like(self._lp_zi)
                    fresh_hp = np.zeros_like(self._hp_zi)
                    y_new, self._lp_zi, self._hp_zi = self._run_bm(x, self._lp_sos, self._hp_sos, fresh_lp, fresh_hp, w_ramp)
                    xf = min(n, 256)
                    t = np.linspace(0.0, 1.0, xf, dtype=np.float64)[:, np.newaxis]
                    out = y_new
                    out[:xf] = y_old[:xf] * (1.0 - t) + y_new[:xf] * t
                else:
                    out, self._lp_zi, self._hp_zi = self._run_bm(x, self._lp_sos, self._hp_sos, self._lp_zi, self._hp_zi, w_ramp)
            else:
                m = 0.5 * (x[:, 0] + x[:, 1])
                s = 0.5 * (x[:, 0] - x[:, 1]) * w_ramp
                out = np.stack([m + s, m - s], axis=1)
        else:
            out = x

        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        l = out[:, 0]
        r = out[:, 1]
        denom = float(np.sqrt(np.sum(l * l) * np.sum(r * r)))
        if denom > 1e-10:
            corr = float(np.sum(l * r) / denom)
            self.last_correlation = 0.72 * self.last_correlation + 0.28 * float(np.clip(corr, -1.0, 1.0))

        return out.astype(np.float32, copy=False)
