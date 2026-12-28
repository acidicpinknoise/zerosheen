"""
Memory-Streamlined (< 10 MB Peak RAM) 6-Metric AI Audio Artifact & Realism Scanner.
Uses pure-NumPy FFT + chunked streaming BS.1770 LUFS + pure-NumPy filters (zero scipy.ndimage/fft).
Also measures:
  - Spectral Tilt Slope (dB/octave vs. -4.5 dB/oct studio reference for Automatic Tone Match)
  - Reverb Tail Wash score (for Vocal Reverb Tail Tamer)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
from numpy.fft import rfft

from zerosheen.dsp.fast_filters import box_mean_1d, sliding_min_1d, sliding_max_1d
from zerosheen.dsp.metering import measure_integrated_lufs


@dataclass
class TrackAnalysis:
    duration_sec: float = 0.0
    sample_rate: int = 48000
    channels: int = 2
    integrated_lufs: float = -70.0
    short_term_max: float = -70.0
    true_peak_dbtp: float = -120.0
    crest_db: float = 0.0
    rms_db: float = -120.0
    stereo_corr: float = 1.0
    sub_corr: float = 1.0

    # 6 AI Artifact Severity Scores (0 = clean, 100 = severe)
    shimmer_score: float = 0.0
    fog_score: float = 0.0
    resonance_score: float = 0.0
    phase_score: float = 0.0
    mud_score: float = 0.0
    transient_score: float = 0.0
    reverb_tail_score: float = 0.0
    spectral_slope_db_oct: float = -4.5
    cleanliness_score: float = 100.0

    band_levels_db: dict[str, float] = field(default_factory=dict)
    spec_freqs: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    spec_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    hotspot_freqs_score: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    timeline_hotspots: np.ndarray = field(default_factory=lambda: np.zeros(128, dtype=np.float32))

    def to_summary_dict(self) -> dict:
        return {
            "duration_sec": round(self.duration_sec, 2),
            "sample_rate": self.sample_rate,
            "integrated_lufs": round(self.integrated_lufs, 2),
            "short_term_max_lufs": round(self.short_term_max, 2),
            "true_peak_dbtp": round(self.true_peak_dbtp, 2),
            "crest_db": round(self.crest_db, 2),
            "stereo_correlation": round(self.stereo_corr, 3),
            "sub_correlation": round(self.sub_corr, 3),
            "spectral_slope_db_oct": round(self.spectral_slope_db_oct, 2),
            "cleanliness_score": round(self.cleanliness_score, 1),
            "artifacts": {
                "hf_metallic_shimmer": round(self.shimmer_score, 1),
                "mid_spectral_fog": round(self.fog_score, 1),
                "harsh_resonances": round(self.resonance_score, 1),
                "vocoder_phase_wobble": round(self.phase_score, 1),
                "low_end_mud_and_sub_phase": round(self.mud_score, 1),
                "transient_blur": round(self.transient_score, 1),
                "reverb_tail_wash": round(self.reverb_tail_score, 1),
            },
        }


def analyze_audio(audio, sr: int) -> TrackAnalysis:
    """Fast (< 0.4 s) constant-memory (< 10 MB working RAM) loudness + AI artifact scan."""
    n = int(audio.shape[0])
    res = TrackAnalysis(duration_sec=n / float(sr), sample_rate=int(sr), channels=int(audio.shape[1]))
    if n < 2048:
        return res

    # 1. Streaming constant-memory BS.1770-4 Loudness, True Peak & Crest Factor
    lufs_info = measure_integrated_lufs(audio, sr)
    res.integrated_lufs = lufs_info["integrated_lufs"]
    res.short_term_max = lufs_info["short_term_max"]
    res.true_peak_dbtp = lufs_info["true_peak_dbtp"]
    res.crest_db = lufs_info["crest_db"]
    res.rms_db = lufs_info["rms_db"]

    # Chunked stereo correlation (zero full-song float64 copy!)
    sum_ll = 0.0
    sum_rr = 0.0
    sum_lr = 0.0
    for i in range(0, n, 65536):
        seg = np.asarray(audio[i:i + 65536], dtype=np.float32)
        l = seg[:, 0].astype(np.float64)
        r = seg[:, 1].astype(np.float64)
        sum_ll += float(np.sum(l * l))
        sum_rr += float(np.sum(r * r))
        sum_lr += float(np.sum(l * r))
    res.stereo_corr = float(np.clip(sum_lr / (math.sqrt(sum_ll * sum_rr) + 1e-12), -1.0, 1.0))

    # 2. Sample ~130 consecutive frame pairs across the track (only ~2 MB total!)
    N = 2048
    hop = 512
    nbins = N // 2 + 1
    freqs = np.linspace(0.0, sr * 0.5, nbins, dtype=np.float32)
    win = np.hanning(N).astype(np.float32)

    max_start = n - N - hop
    if max_start <= 0:
        starts = np.array([0], dtype=np.int64)
    else:
        num_spots = min(130, max(16, max_start // (hop * 2)))
        starts = np.linspace(0, max_start, num_spots, dtype=np.int64)

    k = len(starts)
    frames_a_l = np.empty((k, N), dtype=np.float32)
    frames_a_r = np.empty((k, N), dtype=np.float32)
    frames_b_l = np.empty((k, N), dtype=np.float32)
    frames_b_r = np.empty((k, N), dtype=np.float32)

    for idx, s in enumerate(starts):
        si = int(s)
        blk = np.asarray(audio[si:si + N + hop], dtype=np.float32)
        frames_a_l[idx] = blk[:N, 0] * win
        frames_a_r[idx] = blk[:N, 1] * win
        frames_b_l[idx] = blk[hop:hop + N, 0] * win
        frames_b_r[idx] = blk[hop:hop + N, 1] * win

    spec_al = rfft(frames_a_l, axis=1)
    spec_ar = rfft(frames_a_r, axis=1)
    spec_bl = rfft(frames_b_l, axis=1)
    spec_br = rfft(frames_b_r, axis=1)

    mag_a = (0.5 * (np.abs(spec_al) + np.abs(spec_ar)) + 1e-8).astype(np.float32)
    mag_b = (0.5 * (np.abs(spec_bl) + np.abs(spec_br)) + 1e-8).astype(np.float32)
    log_a = (20.0 * np.log10(mag_a)).astype(np.float32)
    log_b = (20.0 * np.log10(mag_b)).astype(np.float32)

    frame_rms = np.sqrt(np.mean(frames_a_l ** 2 + frames_a_r ** 2, axis=1))
    active_mask = frame_rms > max(1e-4, float(np.percentile(frame_rms, 25)) * 0.3)
    if not np.any(active_mask):
        active_mask[:] = True

    m_sub = (freqs >= 25.0) & (freqs < 120.0)
    m_mud = (freqs >= 120.0) & (freqs < 320.0)
    m_fog = (freqs >= 350.0) & (freqs < 3500.0)
    m_midref = (freqs >= 250.0) & (freqs < 4000.0)
    m_res = (freqs >= 1500.0) & (freqs < 9200.0)
    m_hf = (freqs >= 5800.0) & (freqs < min(16500.0, sr * 0.46))
    m_phase = (freqs >= 2000.0) & (freqs < min(14500.0, sr * 0.45))

    base_a = box_mean_1d(log_a, 23, axis=1)
    prom_a = np.maximum(0.0, log_a - base_a)
    flicker = np.abs(log_b - log_a)

    # 1. HF Metallic Shimmer
    hf_prom = prom_a[active_mask][:, m_hf]
    hf_flick = flicker[active_mask][:, m_hf]
    hf_peak_prom = float(np.percentile(hf_prom, 93)) if hf_prom.size else 0.0
    hf_peak_flick = float(np.mean(hf_flick[hf_prom > 2.5])) if np.any(hf_prom > 2.5) else float(np.mean(hf_flick))
    res.shimmer_score = float(np.clip(max(0.0, hf_peak_prom - 2.6) * 8.5 + max(0.0, hf_peak_flick - 2.2) * 7.5, 0.0, 100.0))

    # 2. Midrange Spectral Fog & Reverb Tail Wash
    fog_log = log_a[active_mask][:, m_fog]
    if fog_log.size:
        floor_f = box_mean_1d(sliding_min_1d(fog_log, 9, axis=1), 9, axis=1)
        peak_f = box_mean_1d(sliding_max_1d(fog_log, 15, axis=1), 15, axis=1)
        valley_gap_db = float(np.median(peak_f - floor_f))
        fog_lin = mag_a[active_mask][:, m_fog]
        flatness = float(np.mean(np.exp(np.mean(np.log(fog_lin + 1e-9), axis=1)) / (np.mean(fog_lin, axis=1) + 1e-9)))
        res.fog_score = float(np.clip(max(0.0, (24.0 - valley_gap_db)) * 3.2 + max(0.0, flatness - 0.18) * 145.0, 0.0, 100.0))
        # Reverb tail indicator: slow frame-to-frame decay in 350-4500 Hz + elevated valley floor
        decay_drop = np.mean(np.maximum(0.0, log_a[active_mask][:, m_fog] - log_b[active_mask][:, m_fog]))
        res.reverb_tail_score = float(np.clip(0.55 * res.fog_score + max(0.0, 2.2 - float(decay_drop)) * 22.0, 0.0, 100.0))

    # 3. Harsh Narrowband Resonances
    res_prom = prom_a[active_mask][:, m_res]
    if res_prom.size:
        p97 = float(np.percentile(res_prom, 97))
        p99 = float(np.percentile(res_prom, 99.2))
        res.resonance_score = float(np.clip(max(0.0, p97 - 4.2) * 8.0 + max(0.0, p99 - 6.5) * 6.5, 0.0, 100.0))

    # 4. Vocoder / Stereo Phase Wobble
    cross_a = spec_al[active_mask][:, m_phase] * np.conj(spec_ar[active_mask][:, m_phase])
    cross_b = spec_bl[active_mask][:, m_phase] * np.conj(spec_br[active_mask][:, m_phase])
    pwr_ph = (np.abs(spec_al[active_mask][:, m_phase]) ** 2 + np.abs(spec_ar[active_mask][:, m_phase]) ** 2) + 1e-12
    coh_pair = np.abs(cross_a + cross_b) / (np.abs(cross_a) + np.abs(cross_b) + 1e-12)
    signed_corr = (2.0 * np.real(cross_a)) / pwr_ph
    antiphase_frac = np.clip((-signed_corr), 0.0, 1.0)
    w_ph = pwr_ph / (np.sum(pwr_ph, axis=1, keepdims=True) + 1e-12)
    weighted_coh = float(np.mean(np.sum(coh_pair * w_ph, axis=1)))
    weighted_anti = float(np.mean(np.sum(antiphase_frac * w_ph, axis=1)))
    res.phase_score = float(np.clip(max(0.0, (0.94 - weighted_coh) / 0.35) * 85.0 + weighted_anti * 95.0, 0.0, 100.0))

    # 5. Low-End Mud & Sub-Bass Phase Smear
    sub_cross = spec_al[active_mask][:, m_sub] * np.conj(spec_ar[active_mask][:, m_sub])
    sub_denom = np.sqrt((np.abs(spec_al[active_mask][:, m_sub]) ** 2) * (np.abs(spec_ar[active_mask][:, m_sub]) ** 2)) + 1e-12
    res.sub_corr = float(np.clip(np.mean(np.real(sub_cross) / sub_denom) if sub_cross.size else 1.0, -1.0, 1.0))

    mud_db = float(np.mean(log_a[active_mask][:, m_mud])) if np.any(m_mud) else -60.0
    mid_db = float(np.mean(log_a[active_mask][:, m_midref])) if np.any(m_midref) else -60.0
    res.mud_score = float(np.clip(max(0.0, (mud_db - mid_db) - 5.5) * 7.5 + max(0.0, (0.88 - res.sub_corr) * 95.0), 0.0, 100.0))

    # 6. Transient Blur
    flux_pos = np.mean(np.maximum(0.0, log_b[active_mask] - log_a[active_mask]), axis=1)
    p90_flux = float(np.percentile(flux_pos, 90)) if flux_pos.size else 2.0
    res.transient_score = float(np.clip(0.55 * max(0.0, (10.5 - res.crest_db) * 11.0) + 0.45 * max(0.0, (3.6 - p90_flux) * 16.0), 0.0, 100.0))

    weighted_art = (
        0.28 * res.shimmer_score + 0.22 * res.fog_score + 0.16 * res.resonance_score
        + 0.14 * res.phase_score + 0.11 * res.mud_score + 0.09 * res.transient_score
    )
    res.cleanliness_score = float(np.clip(100.0 - weighted_art, 0.0, 100.0))

    # Average spectrum + Studio 4.5 dB/octave spectral slope estimation (for Auto Tone Match)
    mean_spec_db = (np.mean(log_a[active_mask], axis=0) - 20.0 * math.log10(N * 0.25)).astype(np.float32)
    res.spec_freqs = freqs
    res.spec_db = mean_spec_db

    m_slope = (freqs >= 85.0) & (freqs <= min(10000.0, sr * 0.42))
    if np.sum(m_slope) > 10:
        log2_f = np.log2(freqs[m_slope].astype(np.float64))
        vals = mean_spec_db[m_slope].astype(np.float64)
        # Weight uniformly per octave by resampling onto 48 log-spaced points
        oct_grid = np.linspace(log2_f[0], log2_f[-1], 48)
        oct_vals = np.interp(oct_grid, log2_f, vals)
        slope = float(np.polyfit(oct_grid, oct_vals, 1)[0])
        res.spectral_slope_db_oct = float(np.clip(slope, -10.0, 2.0))

    mean_prom = np.mean(prom_a[active_mask], axis=0)
    hotspot_f = np.zeros(nbins, dtype=np.float32)
    hotspot_f[m_hf] = np.clip((mean_prom[m_hf] - 1.8) / 7.0, 0.0, 1.0)
    hotspot_f[m_res] = np.maximum(hotspot_f[m_res], np.clip((mean_prom[m_res] - 3.5) / 7.5, 0.0, 1.0))
    hotspot_f[m_fog] = np.maximum(hotspot_f[m_fog], float(res.fog_score / 180.0))
    res.hotspot_freqs_score = box_mean_1d(hotspot_f, 7)

    frame_hot = (
        0.60 * np.clip((np.percentile(prom_a[:, m_hf], 92, axis=1) - 2.5) / 8.5, 0.0, 1.0)
        + 0.40 * np.clip((np.percentile(prom_a[:, m_res], 95, axis=1) - 4.0) / 8.5, 0.0, 1.0)
    )
    res.timeline_hotspots = np.interp(
        np.linspace(0, max(0, len(frame_hot) - 1), 128),
        np.arange(len(frame_hot)),
        frame_hot,
    ).astype(np.float32)

    def _band_avg(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.mean(mean_spec_db[m])) if np.any(m) else -60.0

    res.band_levels_db = {
        "sub": _band_avg(30, 80),
        "bass": _band_avg(80, 180),
        "low_mid": _band_avg(180, 420),
        "mid": _band_avg(420, 1800),
        "presence": _band_avg(1800, 5000),
        "air": _band_avg(7500, min(16000, sr * 0.46)),
    }

    return res
