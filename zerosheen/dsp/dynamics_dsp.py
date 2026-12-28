"""
Studio Mastering Dynamics Engine (Zero scipy.ndimage, Click-Free Streaming):
  1. Macro Section Leveler (1.2 s slow loudness rider evening out quiet verses & loud AI choruses)
  2. Per-sample ramped Input Drive
  3. 4-Band Linkwitz-Riley LR4 Multiband Compressor (140 Hz / 1.2 kHz / 5.5 kHz) with live per-band GR
  4. 2x Oversampled Analog Color Saturation (Warm Tape / Triode Tube / Transparent Clean)
  5. 4x Oversampled Lookahead True-Peak Limiter (exact 256-sample lookahead via pure-NumPy van Herk max)
"""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, sosfilt, lfilter

from zerosheen.params import DynamicsParams
from zerosheen.dsp.fast_filters import running_max_forward
from zerosheen.dsp.oversample import oversample_2x_process, true_peak_4x_per_sample


LOOKAHEAD_SAMPLES = 256  # Fixed ~5.33 ms @ 48 kHz for sample-exact latency compensation


def _lr4(fc: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    fc_c = float(np.clip(fc, 40.0, sr * 0.44))
    lp2 = butter(2, fc_c, btype="lowpass", fs=sr, output="sos")
    hp2 = butter(2, fc_c, btype="highpass", fs=sr, output="sos")
    return np.vstack([lp2, lp2]), np.vstack([hp2, hp2])


def _alpha(tau_sec: float, sr: float) -> float:
    return math.exp(-1.0 / max(1.0, tau_sec * sr))


class DynamicsLimiterDSP:
    """Macro Leveler + 4-Band LR4 Compressor + 2x Oversampled Saturation + 4x True-Peak Lookahead Limiter."""

    def __init__(self, sample_rate: int = 48000):
        self.sr = int(sample_rate)
        self.lookahead = LOOKAHEAD_SAMPLES

        self._mid_lp, self._mid_hp = _lr4(1200.0, self.sr)
        self._lo_lp, self._lo_hp = _lr4(140.0, self.sr)
        self._hi_lp, self._hi_hp = _lr4(5500.0, self.sr)

        self._band_taus = [0.045, 0.028, 0.018, 0.012]
        self._band_alphas = [_alpha(t, self.sr) for t in self._band_taus]
        self._band_base_thresh = [-20.0, -21.0, -22.0, -24.0]
        self._band_ratios = [2.6, 2.4, 2.2, 2.0]

        # Macro Leveler constants (~1.2 s slow musical RMS ride)
        self._lev_rms_sq = 0.015
        self._lev_gain_lin = 1.0
        self.last_leveler_db = 0.0

        self.reset()

    @property
    def latency_samples(self) -> int:
        return self.lookahead

    def reset(self) -> None:
        self._mid_lp_zi = np.zeros((self._mid_lp.shape[0], 2, 2), dtype=np.float64)
        self._mid_hp_zi = np.zeros((self._mid_hp.shape[0], 2, 2), dtype=np.float64)
        self._lo_lp_zi = np.zeros((self._lo_lp.shape[0], 2, 2), dtype=np.float64)
        self._lo_hp_zi = np.zeros((self._lo_hp.shape[0], 2, 2), dtype=np.float64)
        self._hi_lp_zi = np.zeros((self._hi_lp.shape[0], 2, 2), dtype=np.float64)
        self._hi_hp_zi = np.zeros((self._hi_hp.shape[0], 2, 2), dtype=np.float64)
        self._band_env_zi = [np.zeros((1,), dtype=np.float64) for _ in range(4)]

        self._lim_delay = np.zeros((self.lookahead, 2), dtype=np.float64)
        self._peak_hist = np.zeros(self.lookahead, dtype=np.float64)
        self._lim_gain_state = 1.0
        self._prev_drive_lin = 1.0
        self._lev_rms_sq = 0.015
        self._lev_gain_lin = 1.0
        self.last_leveler_db = 0.0

        self.last_band_gr_db = [0.0, 0.0, 0.0, 0.0]
        self.last_limiter_gr_db = 0.0

    def _apply_macro_leveler(self, x: np.ndarray, amount: float) -> np.ndarray:
        """
        Smooth macro loudness rider (~1.2 s response, ±4.0 dB range, silence-gated at -46 dBFS).
        Evens out quiet verses vs. sudden loud AI choruses cleanly before compression/limiting!
        """
        if amount <= 1e-4:
            self.last_leveler_db = 0.0
            self._lev_gain_lin = 1.0
            return x

        n = x.shape[0]
        blk_ms = float(np.mean(x * x))
        blk_db = 10.0 * math.log10(max(blk_ms, 1e-12))

        # Only adapt long-term leveler when music is playing (> -46 dBFS) so silence isn't boosted
        dt = n / float(self.sr)
        if blk_db > -46.0:
            a_rms = math.exp(-dt / 1.15)
            self._lev_rms_sq = a_rms * self._lev_rms_sq + (1.0 - a_rms) * blk_ms
            cur_db = 10.0 * math.log10(max(self._lev_rms_sq, 1e-10))
            target_db = -18.0  # comfortable studio RMS anchor before drive/limiter
            err_db = target_db - cur_db
            # Apply gentle deadband (±1.5 dB allowance) so musical micro-dynamics breathe naturally
            if abs(err_db) <= 1.5:
                corr_db = 0.0
            else:
                corr_db = math.copysign(abs(err_db) - 1.5, err_db) * (0.65 * amount)
            corr_db = float(np.clip(corr_db, -4.0 * amount, 4.0 * amount))
            tgt_gain = 10.0 ** (corr_db / 20.0)
        else:
            tgt_gain = 1.0

        # Ultra-smooth gain ramp across the block
        a_g = math.exp(-dt / 0.45)
        new_gain = a_g * self._lev_gain_lin + (1.0 - a_g) * tgt_gain
        ramp = np.linspace(self._lev_gain_lin, new_gain, n, dtype=np.float64)[:, np.newaxis]
        self._lev_gain_lin = new_gain
        self.last_leveler_db = 20.0 * math.log10(max(new_gain, 1e-4))
        return x * ramp

    def _compress_band(self, band: np.ndarray, idx: int, amount: float) -> tuple[np.ndarray, float]:
        if amount <= 1e-4:
            return band, 0.0
        level = np.sqrt(0.5 * (band[:, 0] ** 2 + band[:, 1] ** 2) + 1e-12)
        a = self._band_alphas[idx]
        env, self._band_env_zi[idx] = lfilter([1.0 - a], [1.0, -a], level, zi=self._band_env_zi[idx])
        env_db = 20.0 * np.log10(np.maximum(env, 1e-6))

        thresh = self._band_base_thresh[idx] + (1.0 - amount) * 10.0
        ratio = 1.0 + (self._band_ratios[idx] - 1.0) * (0.35 + 0.65 * amount)
        knee = 6.0
        over = env_db - thresh

        gr_db = np.zeros_like(env_db)
        in_knee = (over > -0.5 * knee) & (over < 0.5 * knee)
        above = over >= 0.5 * knee
        slope = 1.0 - 1.0 / ratio
        gr_db[in_knee] = -slope * ((over[in_knee] + 0.5 * knee) ** 2) / (2.0 * knee)
        gr_db[above] = -slope * over[above]

        makeup_db = amount * 1.4
        gain = np.power(10.0, (gr_db + makeup_db) / 20.0)
        return band * gain[:, np.newaxis], float(np.min(gr_db))

    def _apply_saturation(self, x: np.ndarray, amount: float, mode: str, live_preview: bool = False) -> np.ndarray:
        if amount <= 1e-4 or mode == "clean":
            return x
        if mode == "tape":
            drive = 1.0 + amount * 2.2
            inv_t = 1.0 / math.tanh(drive)
            mix = amount * 0.7
            fn = lambda up: (1.0 - mix) * up + mix * (np.tanh(up * drive) * inv_t)
            return fn(x) if live_preview else oversample_2x_process(x, fn)
        else:
            drive = 1.0 + amount * 1.9
            inv_t = 1.0 / math.tanh(drive)
            mix = amount * 0.65
            def _tube(up: np.ndarray) -> np.ndarray:
                d = up * drive
                sat = np.tanh(d + 0.14 * (d * d)) * inv_t
                sat = sat - np.mean(sat, axis=0, keepdims=True)
                return (1.0 - mix) * up + mix * sat
            return _tube(x) if live_preview else oversample_2x_process(x, _tube)

    def _apply_true_peak_limiter(self, x: np.ndarray, ceiling_db: float, active: bool, live_preview: bool = False) -> np.ndarray:
        n = x.shape[0]
        L = self.lookahead

        if n >= L:
            delayed = np.concatenate([self._lim_delay, x[:-L]], axis=0)
            self._lim_delay[:] = x[-L:]
        else:
            delayed = self._lim_delay[:n].copy()
            self._lim_delay[:-n] = self._lim_delay[n:]
            self._lim_delay[-n:] = x

        if not active:
            self._peak_hist.fill(0.0)
            self._lim_gain_state = 1.0
            self.last_limiter_gr_db = 0.0
            return delayed

        if live_preview:
            # Lightweight live peak detection (zero 8-tap polyphase overhead while auditioning)
            inst_peak = np.max(np.abs(x), axis=1)
        else:
            inst_peak = true_peak_4x_per_sample(x).astype(np.float64, copy=False)
        combined = np.concatenate([self._peak_hist, inst_peak])
        if n >= L:
            self._peak_hist[:] = inst_peak[-L:]
        else:
            self._peak_hist[:-n] = self._peak_hist[n:]
            self._peak_hist[-n:] = inst_peak

        # Exact O(N) forward sliding maximum over lookahead window L+1 (pure NumPy, zero scipy.ndimage!)
        win_max = running_max_forward(combined, L + 1)[:n]

        ceiling_lin = 10.0 ** (float(np.clip(ceiling_db, -6.0, -0.05)) / 20.0)
        safe_ceil = ceiling_lin * 0.991
        req_gain = np.minimum(1.0, safe_ceil / np.maximum(win_max, 1e-9))

        ctrl_step = 16
        n_ctrl = (n + ctrl_step - 1) // ctrl_step
        pad_len = n_ctrl * ctrl_step - n
        rg_pad = np.pad(req_gain, (0, pad_len), mode="edge") if pad_len > 0 else req_gain
        rg_ctrl = np.min(rg_pad.reshape(n_ctrl, ctrl_step), axis=1)

        rel_step = math.exp(-ctrl_step / max(1.0, 0.065 * self.sr))
        atk_step = math.exp(-ctrl_step / max(1.0, 0.0018 * self.sr))
        g_ctrl = np.empty(n_ctrl, dtype=np.float64)
        g = self._lim_gain_state
        for i in range(n_ctrl):
            tgt = float(rg_ctrl[i])
            if tgt < g:
                g = min(atk_step * g + (1.0 - atk_step) * tgt, tgt)
            else:
                g = rel_step * g + (1.0 - rel_step) * tgt
            g_ctrl[i] = g
        self._lim_gain_state = g

        idx_full = np.linspace(0.0, max(0, n_ctrl - 1), n)
        gain_full = np.minimum(np.interp(idx_full, np.arange(n_ctrl), g_ctrl), req_gain)

        out = delayed * gain_full[:, np.newaxis]
        np.clip(out, -ceiling_lin, ceiling_lin, out=out)

        self.last_limiter_gr_db = 20.0 * math.log10(max(float(np.min(gain_full)), 1e-4))
        return out

    def process_block(self, block: np.ndarray, params: DynamicsParams, live_preview: bool = False) -> np.ndarray:
        x = block.astype(np.float64, copy=False)

        if not params.enabled:
            self.last_band_gr_db = [0.0, 0.0, 0.0, 0.0]
            self.last_leveler_db = 0.0
            out = self._apply_true_peak_limiter(x, params.ceiling_db, active=False, live_preview=live_preview)
            return out.astype(np.float32, copy=False)

        # 1. Macro Section Leveler (smoothly balances verse/chorus loudness before compression)
        if params.leveler_amount > 1e-4:
            x = self._apply_macro_leveler(x, params.leveler_amount)
        else:
            self.last_leveler_db = 0.0

        # 2. Click-free per-sample ramped Input Drive
        target_drive = 10.0 ** (params.drive_db / 20.0)
        if abs(target_drive - 1.0) > 1e-4 or abs(self._prev_drive_lin - 1.0) > 1e-4:
            ramp = np.linspace(self._prev_drive_lin, target_drive, x.shape[0], dtype=np.float64)[:, np.newaxis]
            x = x * ramp
        self._prev_drive_lin = target_drive

        # 3. 4-Band Linkwitz-Riley Multiband Compression
        if params.comp_amount > 1e-4:
            lo_half, self._mid_lp_zi = sosfilt(self._mid_lp, x, axis=0, zi=self._mid_lp_zi)
            hi_half, self._mid_hp_zi = sosfilt(self._mid_hp, x, axis=0, zi=self._mid_hp_zi)

            b0, self._lo_lp_zi = sosfilt(self._lo_lp, lo_half, axis=0, zi=self._lo_lp_zi)
            b1, self._lo_hp_zi = sosfilt(self._lo_hp, lo_half, axis=0, zi=self._lo_hp_zi)
            b2, self._hi_lp_zi = sosfilt(self._hi_lp, hi_half, axis=0, zi=self._hi_lp_zi)
            b3, self._hi_hp_zi = sosfilt(self._hi_hp, hi_half, axis=0, zi=self._hi_hp_zi)

            c0, gr0 = self._compress_band(b0, 0, params.comp_amount)
            c1, gr1 = self._compress_band(b1, 1, params.comp_amount)
            c2, gr2 = self._compress_band(b2, 2, params.comp_amount)
            c3, gr3 = self._compress_band(b3, 3, params.comp_amount)
            self.last_band_gr_db = [gr0, gr1, gr2, gr3]
            x = c0 + c1 + c2 + c3
        else:
            self.last_band_gr_db = [0.0, 0.0, 0.0, 0.0]

        # 4. Analog Saturation (2x oversampled on export, fast 1x on live preview)
        x = self._apply_saturation(x, params.saturation, params.sat_mode, live_preview=live_preview)

        # 5. Lookahead True-Peak Limiter (4x oversampled on export, fast peak on live preview)
        out = self._apply_true_peak_limiter(x, params.ceiling_db, active=True, live_preview=live_preview)
        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32, copy=False)
