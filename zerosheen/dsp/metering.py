"""
Memory-Streamlined ITU-R BS.1770-4 Loudness & 4x Oversampled True-Peak Metering.
Uses chunked 65,536-sample streaming K-weighting (< 2 MB working RAM even on 30-minute songs!)
instead of casting full songs to float64 arrays.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import sosfilt

from zerosheen.dsp.oversample import true_peak_4x_max


def build_bs1770_k_filter(sr: int) -> np.ndarray:
    """Compute exact ITU-R BS.1770-4 K-weighting 2-stage SOS filter for arbitrary sample rates."""
    fs = float(sr)

    # Stage 1: Acoustic head-effect high-shelf
    db = 3.999843853973347
    f0 = 1681.974450955533
    Q = 0.7071752369554196
    K = math.tan(math.pi * f0 / fs)
    Vh = 10.0 ** (db / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b0_1 = (Vh + Vb * K / Q + K * K) / a0
    b1_1 = 2.0 * (K * K - Vh) / a0
    b2_1 = (Vh - Vb * K / Q + K * K) / a0
    a1_1 = 2.0 * (K * K - 1.0) / a0
    a2_1 = (1.0 - K / Q + K * K) / a0

    # Stage 2: RLB weighting high-pass
    f0_2 = 38.13547087602444
    Q_2 = 0.5003270373238773
    K2 = math.tan(math.pi * f0_2 / fs)
    a0_2 = 1.0 + K2 / Q_2 + K2 * K2
    b0_2 = 1.0 / a0_2
    b1_2 = -2.0 / a0_2
    b2_2 = 1.0 / a0_2
    a1_2 = 2.0 * (K2 * K2 - 1.0) / a0_2
    a2_2 = (1.0 - K2 / Q_2 + K2 * K2) / a0_2

    return np.array(
        [
            [b0_1, b1_1, b2_1, 1.0, a1_1, a2_1],
            [b0_2, b1_2, b2_2, 1.0, a1_2, a2_2],
        ],
        dtype=np.float64,
    )


def measure_true_peak_db(audio) -> float:
    """Measure 4x oversampled True Peak in dBTP using constant-memory 65,536-sample chunks."""
    n = audio.shape[0]
    if n == 0:
        return -120.0
    peak = 0.0
    chunk = 65536
    for i in range(0, n, chunk):
        seg = np.asarray(audio[i:i + chunk], dtype=np.float32)
        p = true_peak_4x_max(seg)
        if p > peak:
            peak = p
    if peak < 1e-9:
        return -120.0
    return 20.0 * math.log10(peak)


class StreamingBS1770Accumulator:
    """
    Zero-RAM-spike incremental BS.1770-4 Integrated LUFS, Short-Term Max, True Peak & Crest accumulator.
    Feed arbitrarily many chunks (streaming from disk or MasterChain) and call finalize().
    """

    def __init__(self, sr: int):
        self.sr = int(sr)
        self._sos = build_bs1770_k_filter(self.sr)
        self._zi = np.zeros((self._sos.shape[0], 2, 2), dtype=np.float64)
        self._step_len = max(1, int(round(0.100 * self.sr)))  # 100 ms sub-blocks
        self._acc_sq = 0.0
        self._acc_n = 0
        self._sub_ms: list[float] = []  # one float per 100 ms -> 10 min song = only 48 KB!
        self._tp_max = 0.0
        self._raw_peak = 0.0
        self._raw_sq_sum = 0.0
        self._total_samples = 0

    def update(self, chunk: np.ndarray) -> None:
        n = chunk.shape[0]
        if n == 0:
            return
        x32 = np.asarray(chunk, dtype=np.float32)
        self._raw_peak = max(self._raw_peak, float(np.max(np.abs(x32))))
        self._tp_max = max(self._tp_max, true_peak_4x_max(x32))
        self._raw_sq_sum += float(np.sum(x32.astype(np.float64) ** 2))
        self._total_samples += n * 2

        y, self._zi = sosfilt(self._sos, x32.astype(np.float64), axis=0, zi=self._zi)
        sq = y[:, 0] ** 2 + y[:, 1] ** 2

        pos = 0
        while pos < n:
            need = self._step_len - self._acc_n
            take = min(need, n - pos)
            self._acc_sq += float(np.sum(sq[pos:pos + take]))
            self._acc_n += take
            pos += take
            if self._acc_n >= self._step_len:
                self._sub_ms.append(self._acc_sq / float(self._acc_n))
                self._acc_sq = 0.0
                self._acc_n = 0

    def finalize(self) -> dict[str, float]:
        if self._total_samples == 0:
            return {"integrated_lufs": -70.0, "short_term_max": -70.0, "true_peak_dbtp": -120.0, "crest_db": 0.0, "rms_db": -120.0}

        if len(self._sub_ms) < 4:
            ms = (self._acc_sq / max(1, self._acc_n)) if not self._sub_ms else float(np.mean(self._sub_ms))
            int_lufs = -0.691 + 10.0 * math.log10(max(ms, 1e-12))
            st_max = int_lufs
        else:
            subs = np.asarray(self._sub_ms, dtype=np.float64)
            # Exact 400 ms sliding blocks (4 consecutive 100 ms sub-blocks, 75% overlap per BS.1770-4)
            csum = np.concatenate([[0.0], np.cumsum(subs)])
            block_ms = (csum[4:] - csum[:-4]) * 0.25
            block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_ms, 1e-12))

            abs_pass = block_ms[block_lufs > -70.0]
            if abs_pass.size == 0:
                int_lufs = -70.0
            else:
                ungated_mean = float(np.mean(abs_pass))
                rel_thresh = -0.691 + 10.0 * math.log10(max(ungated_mean, 1e-12)) - 10.0
                rel_pass = block_ms[block_lufs > max(-70.0, rel_thresh)]
                final_ms = float(np.mean(rel_pass)) if rel_pass.size > 0 else ungated_mean
                int_lufs = -0.691 + 10.0 * math.log10(max(final_ms, 1e-12))

            # Short-term (3.0 s = 30 consecutive 100 ms sub-blocks) max
            if subs.size >= 30:
                st_ms = (csum[30:] - csum[:-30]) / 30.0
                st_max = -0.691 + 10.0 * math.log10(max(float(np.max(st_ms)), 1e-12))
            else:
                st_max = int_lufs

        tp_db = -120.0 if self._tp_max < 1e-9 else 20.0 * math.log10(self._tp_max)
        rms = math.sqrt(self._raw_sq_sum / float(self._total_samples) + 1e-14)
        rms_db = 20.0 * math.log10(rms)
        peak_db = 20.0 * math.log10(max(self._raw_peak, 1e-9))
        crest_db = max(0.0, peak_db - rms_db)

        return {
            "integrated_lufs": float(int_lufs),
            "short_term_max": float(st_max),
            "true_peak_dbtp": float(tp_db),
            "crest_db": float(crest_db),
            "rms_db": float(rms_db),
        }


def measure_integrated_lufs(audio, sr: int) -> dict[str, float]:
    """Streaming constant-memory (< 2 MB) ITU-R BS.1770-4 Integrated LUFS & True Peak measurement."""
    acc = StreamingBS1770Accumulator(sr)
    n = audio.shape[0]
    for i in range(0, n, 65536):
        acc.update(audio[i:i + 65536])
    return acc.finalize()


class LiveLoudnessMeter:
    """Real-time BS.1770-4 Momentary (400 ms), Short-Term (3 s), Integrated, and True-Peak meter."""

    def __init__(self, sample_rate: int = 48000):
        self.sr = int(sample_rate)
        self._sos = build_bs1770_k_filter(self.sr)
        self._hop = max(1, int(round(0.100 * self.sr)))
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros((self._sos.shape[0], 2, 2), dtype=np.float64)
        self._acc_sq = 0.0
        self._acc_n = 0
        self._bins_400 = np.zeros(4, dtype=np.float64)
        self._bins_3000 = np.zeros(30, dtype=np.float64)
        self._bin_idx_4 = 0
        self._bin_idx_30 = 0
        self._int_blocks: list[float] = []

        self.momentary_lufs = -70.0
        self.short_term_lufs = -70.0
        self.integrated_lufs = -70.0
        self.true_peak_dbtp = -90.0
        self.peak_hold_dbtp = -90.0
        self.level_l_db = -90.0
        self.level_r_db = -90.0

    def process_block(self, block: np.ndarray, fast_peak: bool = False) -> None:
        if block.shape[0] == 0:
            return
        x = block.astype(np.float64, copy=False)
        pl = float(np.max(np.abs(x[:, 0])))
        pr = float(np.max(np.abs(x[:, 1])))
        self.level_l_db = max(-90.0, 20.0 * math.log10(max(pl, 1e-6)))
        self.level_r_db = max(-90.0, 20.0 * math.log10(max(pr, 1e-6)))

        tp = max(pl, pr) if fast_peak else max(pl, pr, true_peak_4x_max(block))
        tp_db = max(-90.0, 20.0 * math.log10(max(tp, 1e-6)))
        self.true_peak_dbtp = tp_db
        if tp_db > self.peak_hold_dbtp:
            self.peak_hold_dbtp = tp_db

        y, self._zi = sosfilt(self._sos, x, axis=0, zi=self._zi)
        sq = y[:, 0] ** 2 + y[:, 1] ** 2

        pos = 0
        n = sq.shape[0]
        while pos < n:
            need = self._hop - self._acc_n
            take = min(need, n - pos)
            self._acc_sq += float(np.sum(sq[pos:pos + take]))
            self._acc_n += take
            pos += take

            if self._acc_n >= self._hop:
                bin_ms = self._acc_sq / float(self._acc_n)
                self._acc_sq = 0.0
                self._acc_n = 0

                self._bins_400[self._bin_idx_4] = bin_ms
                self._bin_idx_4 = (self._bin_idx_4 + 1) % 4
                self._bins_3000[self._bin_idx_30] = bin_ms
                self._bin_idx_30 = (self._bin_idx_30 + 1) % 30

                m_ms = float(np.mean(self._bins_400))
                s_ms = float(np.mean(self._bins_3000))
                self.momentary_lufs = max(-70.0, -0.691 + 10.0 * math.log10(max(m_ms, 1e-12)))
                self.short_term_lufs = max(-70.0, -0.691 + 10.0 * math.log10(max(s_ms, 1e-12)))

                if self.momentary_lufs > -70.0:
                    self._int_blocks.append(m_ms)
                    if len(self._int_blocks) > 3000:
                        self._int_blocks = self._int_blocks[-3000:]
                    arr = np.asarray(self._int_blocks, dtype=np.float64)
                    mean_all = float(np.mean(arr))
                    gated = arr[arr >= mean_all * 0.1]
                    final_ms = float(np.mean(gated)) if gated.size > 0 else mean_all
                    self.integrated_lufs = max(-70.0, -0.691 + 10.0 * math.log10(max(final_ms, 1e-12)))
