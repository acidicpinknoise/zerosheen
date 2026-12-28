"""
75%-Overlap Dual-Sqrt-Hann COLA STFT AI Artifact Cleanup Engine (Pure-NumPy FFT & Filters).

Multi-stage clean-room spectral processor targeting neural-codec & diffusion artifacts:
  1. HF Metallic Shimmer / Cymbal Swirl Suppressor (5.5–17 kHz)
  2. Midrange Inter-Harmonic Spectral De-Fogger (320 Hz – 3.8 kHz)
  3. Dynamic Narrowband Resonance Tamer (1.2–9.5 kHz)
  4. Vocal / AI Reverb Tail Tamer (250 Hz – 6.5 kHz spectral dereverberation)
  5. Cross-Spectral Vocoder Phase Coherence Stabilizer (1.8–15 kHz)
  6. Broadband Flux Transient Protection (preserves crisp drums & acoustic attacks)
  7. Exact N-sample aligned Delta Output (delayed_dry - cleaned_wet) & Per-Module Solo Listen
"""
from __future__ import annotations

import math
import numpy as np
from numpy.fft import rfft, irfft

from zerosheen.params import CleanupParams
from zerosheen.dsp.fast_filters import box_mean_1d, sliding_min_1d, sliding_max_1d


def _smooth_band_mask(freqs: np.ndarray, f_lo_start: float, f_lo_end: float, f_hi_start: float, f_hi_end: float) -> np.ndarray:
    mask = np.ones_like(freqs, dtype=np.float32)
    low_m = (freqs >= f_lo_start) & (freqs < f_lo_end)
    mask[freqs < f_lo_start] = 0.0
    if f_lo_end > f_lo_start:
        t = (freqs[low_m] - f_lo_start) / (f_lo_end - f_lo_start)
        mask[low_m] = 0.5 - 0.5 * np.cos(np.pi * t)
    hi_m = (freqs > f_hi_start) & (freqs <= f_hi_end)
    mask[freqs > f_hi_end] = 0.0
    if f_hi_end > f_hi_start:
        t = (freqs[hi_m] - f_hi_start) / (f_hi_end - f_hi_start)
        mask[hi_m] = 0.5 + 0.5 * np.cos(np.pi * t)
    return mask


class ArtifactCleanerDSP:
    """Streaming & offline 75%-overlap COLA STFT AI Artifact Cleaner with exact N-sample latency."""

    def __init__(self, sample_rate: int = 48000, fft_size: int = 2048):
        self.sr = int(sample_rate)
        self.fft_size = 4096 if fft_size >= 4096 else 2048
        self.hop = self.fft_size // 4
        self.nbins = self.fft_size // 2 + 1

        n_idx = np.arange(self.fft_size, dtype=np.float64)
        win = np.sin(np.pi * (n_idx + 0.5) / self.fft_size)
        self.win_a = win.astype(np.float32)
        self.win_s = (win * 0.5).astype(np.float32)

        self.freqs = np.linspace(0.0, self.sr * 0.5, self.nbins, dtype=np.float32)
        self.shimmer_mask = _smooth_band_mask(self.freqs, 5000.0, 6200.0, 16500.0, min(20000.0, self.sr * 0.48))
        self.fog_mask = _smooth_band_mask(self.freqs, 260.0, 400.0, 3200.0, 4200.0)
        self.res_mask = _smooth_band_mask(self.freqs, 1100.0, 1500.0, 8800.0, 11000.0)
        self.tail_mask = _smooth_band_mask(self.freqs, 220.0, 340.0, 5800.0, 7400.0)
        self.mud_mask = _smooth_band_mask(self.freqs, 95.0, 140.0, 340.0, 480.0)
        self.phase_mask = _smooth_band_mask(self.freqs, 1600.0, 2400.0, 14500.0, min(18500.0, self.sr * 0.47))

        self.flux_lo = int(np.searchsorted(self.freqs, 900.0))
        self.flux_hi = int(np.searchsorted(self.freqs, min(14000.0, self.sr * 0.45)))

        bin_hz = self.sr / float(self.fft_size)
        self.wide_k = max(15, int(round(1150.0 / bin_hz)) | 1)
        self.valley_k = max(5, int(round(240.0 / bin_hz)) | 1)
        self.peak_k = max(7, int(round(340.0 / bin_hz)) | 1)

        self.reset()

    @property
    def latency_samples(self) -> int:
        return self.fft_size

    def reset(self) -> None:
        self.in_buf = np.zeros((self.fft_size, 2), dtype=np.float32)
        self.out_acc = np.zeros((self.fft_size, 2), dtype=np.float32)
        self.ready = np.zeros((self.hop, 2), dtype=np.float32)
        self.dry_delay = np.zeros((self.fft_size, 2), dtype=np.float32)
        self.hop_pos = 0

        self.prev_log_mag = np.full(self.nbins, -90.0, dtype=np.float32)
        self.jitter_env = np.zeros(self.nbins, dtype=np.float32)
        self.tail_peak_env = np.zeros(self.nbins, dtype=np.float32)
        self.gain_smooth = np.ones(self.nbins, dtype=np.float32)
        self.flux_env = 1e-4
        self.cross_smooth = np.zeros(self.nbins, dtype=np.complex64)
        self.pow_smooth = np.full(self.nbins, 1e-9, dtype=np.float32)

        self.last_gain_db = np.zeros(self.nbins, dtype=np.float32)
        self.last_transient_prot = 0.0

    def reconfigure(self, sample_rate: int, fft_size: int) -> None:
        target_fft = 4096 if fft_size >= 4096 else 2048
        if int(sample_rate) != self.sr or target_fft != self.fft_size:
            self.__init__(sample_rate, target_fft)

    def _process_stft_frame(self, params: CleanupParams, solo_module: str = "none") -> np.ndarray:
        win_lr = self.in_buf.T * self.win_a[np.newaxis, :]
        spec = rfft(win_lr, axis=1)
        xl = spec[0]
        xr = spec[1]

        # Per-module solo band preview (lets Pro users hear exact band a module operates on)
        if solo_module in ("shimmer", "defog", "tail", "mud"):
            solo_mask_map = {
                "shimmer": self.shimmer_mask,
                "defog": self.fog_mask,
                "tail": self.tail_mask,
                "mud": self.mud_mask,
            }
            m = solo_mask_map[solo_module]
            out_spec = np.stack([xl * m, xr * m], axis=0)
            time_lr = irfft(out_spec, n=self.fft_size, axis=1).astype(np.float32, copy=False)
            return (time_lr * self.win_s[np.newaxis, :]).T

        active = (
            params.enabled
            and (
                params.shimmer > 1e-4
                or params.de_fog > 1e-4
                or params.resonance > 1e-4
                or params.tail_tame > 1e-4
                or params.phase_clean > 1e-4
            )
        )

        if active:
            mag_l = np.abs(xl).astype(np.float32, copy=False)
            mag_r = np.abs(xr).astype(np.float32, copy=False)
            mag = 0.5 * (mag_l + mag_r) + 1e-9
            log_mag = (20.0 * np.log10(mag)).astype(np.float32, copy=False)

            # 1. Transient Protection via broadband mid/high positive flux
            hf_energy = float(np.sum(mag[self.flux_lo:self.flux_hi]))
            onset_ratio = hf_energy / (self.flux_env + 1e-7)
            self.flux_env = 0.84 * self.flux_env + 0.16 * hf_energy
            trans_strength = float(np.clip((onset_ratio - 1.32) / 1.35, 0.0, 1.0))
            self.last_transient_prot = trans_strength
            relax = 1.0 - float(params.transient_protect) * 0.82 * trans_strength

            # 2. Local spectral envelopes (pure NumPy O(N) filters)
            mean_wide = box_mean_1d(log_mag, self.wide_k)
            min_wide = box_mean_1d(sliding_min_1d(log_mag, max(7, self.wide_k // 3)), self.wide_k)
            baseline_wide = 0.65 * mean_wide + 0.35 * min_wide
            total_atten_db = np.zeros(self.nbins, dtype=np.float32)

            diff_log = np.abs(log_mag - self.prev_log_mag)
            self.prev_log_mag = log_mag
            self.jitter_env = 0.70 * self.jitter_env + 0.30 * diff_log

            # Stage A: HF Metallic Shimmer / Cymbal Swirl Suppressor (5.5-17 kHz)
            if params.shimmer > 1e-4:
                hf_prom = np.maximum(0.0, log_mag - baseline_wide)
                prom_score = np.clip((hf_prom - 3.2) / 8.0, 0.0, 1.0)
                jitter_factor = 0.50 + 0.50 * np.clip((self.jitter_env - 1.0) / 4.0, 0.0, 1.0)
                whistle_boost = np.clip((hf_prom - 5.2) / 7.5, 0.0, 1.0)
                shimmer_score = np.maximum(prom_score * jitter_factor, whistle_boost)
                total_atten_db += (params.shimmer * 22.0 * relax) * shimmer_score * self.shimmer_mask

            # Stage B: Midrange Inter-Harmonic Spectral De-Fogger (320-3800 Hz)
            if params.de_fog > 1e-4:
                floor_est = box_mean_1d(sliding_min_1d(log_mag, self.valley_k), self.valley_k)
                peak_env = box_mean_1d(sliding_max_1d(log_mag, self.peak_k), self.peak_k)
                ridge_height = np.maximum(2.0, peak_env - floor_est)
                valley_closeness = 1.0 - np.clip((log_mag - floor_est) / (0.60 * ridge_height), 0.0, 1.0)
                fog_density = np.clip((floor_est - (peak_env - 30.0)) / 18.0, 0.0, 1.0)
                total_atten_db += (params.de_fog * 13.0 * relax) * (valley_closeness ** 1.35) * fog_density * self.fog_mask

            # Stage C: Dynamic Narrowband Resonance Tamer (1.2-9.5 kHz)
            if params.resonance > 1e-4:
                res_excess = np.maximum(0.0, log_mag - (baseline_wide + 4.2))
                total_atten_db += (params.resonance * np.minimum(15.0, res_excess * 0.90)) * self.res_mask

            # Stage D: Vocal / AI Reverb Tail Tamer (250-6500 Hz spectral dereverberation)
            hop_ms = (self.hop / float(self.sr)) * 1000.0
            rel_ms = float(np.clip(params.tail_release_ms, 55.0, 380.0))
            decay = math.exp(-hop_ms / rel_ms)
            # Decaying memory of recent direct energy; tails sit significantly below recent peak
            self.tail_peak_env = np.maximum(mag, self.tail_peak_env * decay)
            if params.tail_tame > 1e-4:
                # When current bin is decaying (0.06..0.65 of recent peak), attenuate late reverb wash
                ratio = mag / (self.tail_peak_env + 1e-9)
                is_tail = np.clip((0.68 - ratio) / 0.52, 0.0, 1.0) * np.clip((ratio - 0.04) / 0.14, 0.0, 1.0)
                total_atten_db += (params.tail_tame * 12.0 * relax) * is_tail * self.tail_mask

            # Smooth spectral skirts & temporal envelope (zero musical noise)
            np.minimum(total_atten_db, 24.0, out=total_atten_db)
            total_atten_db = box_mean_1d(total_atten_db, 3)
            g_target = np.power(10.0, -0.05 * total_atten_db).astype(np.float32)

            attack_mask = g_target < self.gain_smooth
            self.gain_smooth = np.where(
                attack_mask,
                0.42 * self.gain_smooth + 0.58 * g_target,
                0.76 * self.gain_smooth + 0.24 * g_target,
            )
            self.last_gain_db = (20.0 * np.log10(np.maximum(self.gain_smooth, 1e-4))).astype(np.float32)

            xl = xl * self.gain_smooth
            xr = xr * self.gain_smooth

            # Stage E: Vocoder / Stereo Phase Coherence Stabilizer (1.8-15 kHz)
            if params.phase_clean > 1e-4:
                cross = (xl * np.conj(xr)).astype(np.complex64)
                pwr = (np.abs(xl) ** 2 + np.abs(xr) ** 2).astype(np.float32)
                self.cross_smooth = 0.74 * self.cross_smooth + 0.26 * cross
                self.pow_smooth = 0.74 * self.pow_smooth + 0.26 * pwr
                coh = (2.0 * np.abs(self.cross_smooth)) / (self.pow_smooth + 1e-12)
                instability = np.clip((0.68 - coh) / 0.55, 0.0, 1.0) * self.phase_mask
                side_scale = (1.0 - float(params.phase_clean) * 0.78 * instability).astype(np.float32)
                mid = 0.5 * (xl + xr)
                side = 0.5 * (xl - xr) * side_scale
                xl = mid + side
                xr = mid - side
        else:
            self.gain_smooth = 0.7 * self.gain_smooth + 0.3
            self.last_gain_db.fill(0.0)
            self.last_transient_prot = 0.0

        out_spec = np.stack([xl, xr], axis=0)
        time_lr = irfft(out_spec, n=self.fft_size, axis=1).astype(np.float32, copy=False)
        synth_lr = time_lr * self.win_s[np.newaxis, :]
        return synth_lr.T

    def process_block(
        self,
        block: np.ndarray,
        params: CleanupParams,
        return_delta: bool = False,
        solo_module: str = "none",
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n_frames = block.shape[0]
        wet_out = np.empty((n_frames, 2), dtype=np.float32)
        delta_out = np.empty((n_frames, 2), dtype=np.float32) if return_delta else None

        pos = 0
        H = self.hop

        while pos < n_frames:
            step = min(H - self.hop_pos, n_frames - pos)
            chunk = block[pos:pos + step]
            wet_slice = self.ready[self.hop_pos:self.hop_pos + step]
            wet_out[pos:pos + step] = wet_slice

            if return_delta:
                delayed = self.dry_delay[:step].copy()
                self.dry_delay[:-step] = self.dry_delay[step:]
                self.dry_delay[-step:] = chunk
                delta_out[pos:pos + step] = delayed - wet_slice
            else:
                self.dry_delay[:-step] = self.dry_delay[step:]
                self.dry_delay[-step:] = chunk

            self.in_buf[:-step] = self.in_buf[step:]
            self.in_buf[-step:] = chunk

            self.hop_pos += step
            pos += step

            if self.hop_pos == H:
                self.hop_pos = 0
                synth = self._process_stft_frame(params, solo_module=solo_module)
                self.out_acc += synth
                self.ready[:] = self.out_acc[:H]
                self.out_acc[:-H] = self.out_acc[H:]
                self.out_acc[-H:] = 0.0

        return wet_out, delta_out

    def process_offline(self, audio: np.ndarray, params: CleanupParams, return_delta: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        self.reset()
        n_orig = audio.shape[0]
        pad = np.zeros((self.fft_size, 2), dtype=np.float32)
        padded = np.concatenate([audio.astype(np.float32, copy=False), pad], axis=0)

        chunk_sz = 32768
        wet_chunks = []
        delta_chunks = [] if return_delta else None
        for i in range(0, padded.shape[0], chunk_sz):
            w, d = self.process_block(padded[i:i + chunk_sz], params, return_delta=return_delta)
            wet_chunks.append(w)
            if return_delta and d is not None:
                delta_chunks.append(d)

        wet_full = np.concatenate(wet_chunks, axis=0)
        wet_aligned = wet_full[self.fft_size:self.fft_size + n_orig]

        if return_delta and delta_chunks is not None:
            delta_full = np.concatenate(delta_chunks, axis=0)
            delta_aligned = delta_full[self.fft_size:self.fft_size + n_orig]
            return wet_aligned, delta_aligned
        return wet_aligned, None
