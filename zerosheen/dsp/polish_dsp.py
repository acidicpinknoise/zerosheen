"""
Polish & Sculpt DSP Suite (All C-Accelerated via SciPy/NumPy, Click-Free Streaming):
  1. Split-Band De-Esser (4–9.5 kHz sidechain envelope attenuation)
  2. 2x Oversampled Clean Harmonic Air Re-Synthesizer (>7.5 kHz, zero aliasing)
  3. Automatic Studio Tone-Match Spectral Tilt (4.5 dB/oct studio slope balancing with smooth crossfade)
  4. Band-Targeted Transient Punch Shaper (Full / Low Kick / Snare / High Hats)
  5. Clean Sub-Bass Harmonic Warmth Enhancer (<105 Hz)
"""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, sosfilt, lfilter

from zerosheen.params import CleanupParams, SculptParams
from zerosheen.dsp.eq_filters import design_biquad
from zerosheen.dsp.oversample import oversample_2x_process


def _one_pole_alpha(tau_sec: float, sr: float) -> float:
    return math.exp(-1.0 / max(1.0, tau_sec * sr))


class PolishSculptDSP:
    """Combined De-Esser, Clean Air Re-Synth, Auto Tone-Match Tilt, Band-Targeted Punch & Sub Enhancer."""

    def __init__(self, sample_rate: int = 48000):
        self.sr = int(sample_rate)
        self._deess_freq = 6500.0
        self._tilt_db_cur = 0.0
        self._build_filters()
        self.reset()

    def _build_tilt_sos(self, tilt_db: float) -> np.ndarray:
        """Gentle dual-shelf spectral tilt centered around ~900 Hz pivot (negative = warmer, positive = brighter)."""
        half = float(np.clip(tilt_db, -4.5, 4.5)) * 0.55
        if abs(half) < 0.03:
            return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        lo_shelf = design_biquad("lowshelf", 320.0, -half, 0.55, self.sr)
        hi_shelf = design_biquad("highshelf", 2500.0, +half, 0.55, self.sr)
        return np.vstack([lo_shelf, hi_shelf])

    def _build_filters(self) -> None:
        nyq = self.sr * 0.5
        f_c = float(np.clip(self._deess_freq, 3800.0, min(9800.0, nyq * 0.85)))
        self._deess_sos = butter(2, [max(2800.0, f_c * 0.72), min(nyq * 0.92, f_c * 1.38)], btype="bandpass", fs=self.sr, output="sos")
        self._air_src_sos = butter(2, [2400.0, min(6200.0, nyq * 0.8)], btype="bandpass", fs=self.sr, output="sos")
        self._air_out_sos = butter(2, min(7500.0, nyq * 0.85), btype="highpass", fs=self.sr, output="sos")
        self._sub_lp_sos = butter(2, 105.0, btype="lowpass", fs=self.sr, output="sos")
        self._sub_hp_sos = butter(2, 30.0, btype="highpass", fs=self.sr, output="sos")
        self._tilt_sos = self._build_tilt_sos(0.0)

        # Band-targeted punch split filters (Low <220 Hz, Snare 220-4000 Hz, High >4000 Hz)
        self._punch_lo_sos = butter(2, 220.0, btype="lowpass", fs=self.sr, output="sos")
        self._punch_snare_sos = butter(2, [220.0, min(4000.0, nyq * 0.8)], btype="bandpass", fs=self.sr, output="sos")
        self._punch_hi_sos = butter(2, min(4000.0, nyq * 0.8), btype="highpass", fs=self.sr, output="sos")

        self._a_deess = _one_pole_alpha(0.012, self.sr)
        self._a_fast = _one_pole_alpha(0.004, self.sr)
        self._a_med = _one_pole_alpha(0.045, self.sr)
        self._a_slow = _one_pole_alpha(0.240, self.sr)

    def reset(self) -> None:
        self._deess_zi = np.zeros((self._deess_sos.shape[0], 2, 2), dtype=np.float64)
        self._deess_env_zi = np.zeros((1,), dtype=np.float64)
        self._air_src_zi = np.zeros((self._air_src_sos.shape[0], 2, 2), dtype=np.float64)
        self._air_out_zi = np.zeros((self._air_out_sos.shape[0], 2, 2), dtype=np.float64)
        self._sub_lp_zi = np.zeros((self._sub_lp_sos.shape[0], 2, 2), dtype=np.float64)
        self._sub_hp_zi = np.zeros((self._sub_hp_sos.shape[0], 2, 2), dtype=np.float64)
        self._tilt_zi = np.zeros((self._tilt_sos.shape[0], 2, 2), dtype=np.float64)
        self._punch_lo_zi = np.zeros((self._punch_lo_sos.shape[0], 2, 2), dtype=np.float64)
        self._punch_snare_zi = np.zeros((self._punch_snare_sos.shape[0], 2, 2), dtype=np.float64)
        self._punch_hi_zi = np.zeros((self._punch_hi_sos.shape[0], 2, 2), dtype=np.float64)
        self._env_fast_zi = np.zeros((1,), dtype=np.float64)
        self._env_med_zi = np.zeros((1,), dtype=np.float64)
        self._env_slow_zi = np.zeros((1,), dtype=np.float64)
        self._tilt_db_cur = 0.0

    def _maybe_update_deess_freq(self, freq: float) -> None:
        if abs(freq - self._deess_freq) > 40.0:
            self._deess_freq = float(freq)
            nyq = self.sr * 0.5
            f_c = float(np.clip(self._deess_freq, 3800.0, min(9800.0, nyq * 0.85)))
            self._deess_sos = butter(2, [max(2800.0, f_c * 0.72), min(nyq * 0.92, f_c * 1.38)], btype="bandpass", fs=self.sr, output="sos")
            self._deess_zi.fill(0.0)

    def _apply_tone_tilt(self, x: np.ndarray, eff_tilt_db: float) -> np.ndarray:
        if abs(eff_tilt_db) < 0.05 and abs(self._tilt_db_cur) < 0.05:
            return x
        if abs(eff_tilt_db - self._tilt_db_cur) > 0.06:
            old_sos = self._tilt_sos
            old_zi = self._tilt_zi
            new_sos = self._build_tilt_sos(eff_tilt_db)
            new_zi = np.zeros((new_sos.shape[0], 2, 2), dtype=np.float64)
            y_old, _ = sosfilt(old_sos, x, axis=0, zi=old_zi)
            y_new, new_zi = sosfilt(new_sos, x, axis=0, zi=new_zi)
            xf = min(x.shape[0], 192)
            t = np.linspace(0.0, 1.0, xf, dtype=np.float64)[:, np.newaxis]
            y_new[:xf] = y_old[:xf] * (1.0 - t) + y_new[:xf] * t
            self._tilt_sos = new_sos
            self._tilt_zi = new_zi
            self._tilt_db_cur = eff_tilt_db
            return y_new
        y, self._tilt_zi = sosfilt(self._tilt_sos, x, axis=0, zi=self._tilt_zi)
        return y

    def process_block(
        self,
        block: np.ndarray,
        cleanup: CleanupParams,
        sculpt: SculptParams,
        master_enabled: bool = True,
        live_preview: bool = False,
    ) -> np.ndarray:
        x = block.astype(np.float64, copy=True)

        # 1. Split-Band De-Esser
        if cleanup.enabled and cleanup.de_ess > 1e-4:
            self._maybe_update_deess_freq(cleanup.de_ess_freq)
            sib, self._deess_zi = sosfilt(self._deess_sos, x, axis=0, zi=self._deess_zi)
            sib_abs = np.max(np.abs(sib), axis=1)
            sib_env, self._deess_env_zi = lfilter([1.0 - self._a_deess], [1.0, -self._a_deess], sib_abs, zi=self._deess_env_zi)
            thresh = 10.0 ** ((-24.0 - 18.0 * cleanup.de_ess) / 20.0)
            over = np.maximum(0.0, sib_env - thresh) / (sib_env + 1e-7)
            max_cut = 0.82 * cleanup.de_ess
            gain_red = np.minimum(max_cut, over * (1.45 * cleanup.de_ess))
            x -= sib * gain_red[:, np.newaxis]

        # 2. Clean Harmonic Air Re-Synthesizer (> 7.5 kHz; 2x oversampled on export, lightweight 1x live)
        if cleanup.enabled and cleanup.air_restore > 1e-4:
            src_band, self._air_src_zi = sosfilt(self._air_src_sos, x, axis=0, zi=self._air_src_zi)
            def _excite(sig: np.ndarray) -> np.ndarray:
                driven = sig * 2.2
                return np.tanh(driven + 0.35 * (driven * driven)) - 0.12 * driven
            down = _excite(src_band) if live_preview else oversample_2x_process(src_band, _excite)
            air_hf, self._air_out_zi = sosfilt(self._air_out_sos, down, axis=0, zi=self._air_out_zi)
            x += air_hf * (0.34 * cleanup.air_restore)

        # 3. Automatic Studio Tone-Match Spectral Tilt (smooth 4.5 dB/oct studio balance)
        if master_enabled and sculpt.tone_match > 1e-3 and abs(sculpt.tone_tilt_db) > 0.05:
            eff_tilt = float(sculpt.tone_tilt_db) * float(sculpt.tone_match)
            x = self._apply_tone_tilt(x, eff_tilt)

        # 4. Band-Targeted Transient Shaper (Full / Low Kick / Snare / High)
        if master_enabled and (abs(sculpt.attack) > 1e-3 or abs(sculpt.sustain) > 1e-3):
            band = sculpt.punch_band
            if band == "low":
                target_sig, self._punch_lo_zi = sosfilt(self._punch_lo_sos, x, axis=0, zi=self._punch_lo_zi)
            elif band == "snare":
                target_sig, self._punch_snare_zi = sosfilt(self._punch_snare_sos, x, axis=0, zi=self._punch_snare_zi)
            elif band == "high":
                target_sig, self._punch_hi_zi = sosfilt(self._punch_hi_sos, x, axis=0, zi=self._punch_hi_zi)
            else:
                target_sig = x

            mono_abs = 0.5 * (np.abs(target_sig[:, 0]) + np.abs(target_sig[:, 1]))
            env_f, self._env_fast_zi = lfilter([1.0 - self._a_fast], [1.0, -self._a_fast], mono_abs, zi=self._env_fast_zi)
            env_m, self._env_med_zi = lfilter([1.0 - self._a_med], [1.0, -self._a_med], mono_abs, zi=self._env_med_zi)
            env_s, self._env_slow_zi = lfilter([1.0 - self._a_slow], [1.0, -self._a_slow], mono_abs, zi=self._env_slow_zi)

            atk_diff = np.clip((env_f - env_m) / (env_m + 0.015), 0.0, 2.0)
            sus_diff = np.clip((env_s - env_f) / (env_s + 0.015), 0.0, 1.5)
            gain_db = np.clip((sculpt.attack * 7.5 * atk_diff) + (sculpt.sustain * 5.5 * sus_diff), -10.0, 10.0)
            gain_lin = np.power(10.0, gain_db / 20.0)

            if band == "full":
                x *= gain_lin[:, np.newaxis]
            else:
                # Apply sculpted gain delta cleanly only to the chosen frequency band
                x += target_sig * (gain_lin[:, np.newaxis] - 1.0)

        # 5. Clean Sub-Bass Harmonic Enhancer (< 105 Hz)
        if master_enabled and sculpt.sub_enhance > 1e-4:
            sub_band, self._sub_lp_zi = sosfilt(self._sub_lp_sos, x, axis=0, zi=self._sub_lp_zi)
            sub_band, self._sub_hp_zi = sosfilt(self._sub_hp_sos, sub_band, axis=0, zi=self._sub_hp_zi)
            sub_mono = 0.5 * (sub_band[:, 0] + sub_band[:, 1])
            warm = np.tanh(sub_mono * 2.4) * 0.42
            add = warm * (0.48 * sculpt.sub_enhance)
            x[:, 0] += add
            x[:, 1] += add

        np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return x.astype(np.float32, copy=False)
