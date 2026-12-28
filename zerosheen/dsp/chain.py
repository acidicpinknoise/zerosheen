"""
Unified MasterChain: runs the exact same DSP graph in both real-time streaming callbacks
and constant-memory streaming offline rendering, with:
  - Sample-exact latency compensation (stft_latency + 256 samples)
  - Smooth per-sample Global Dry/Wet parallel mix (params.mix)
  - Per-Module Solo Listen (shimmer / defog / tail / mud)
  - Loudness-matched A/B and exact Δ Delta Listen
"""
from __future__ import annotations

from typing import Callable
import numpy as np

from zerosheen.params import MasterParams
from zerosheen.dsp.artifact_cleaner import ArtifactCleanerDSP
from zerosheen.dsp.polish_dsp import PolishSculptDSP
from zerosheen.dsp.eq_filters import ParametricEQDSP
from zerosheen.dsp.stereo_dsp import StereoFieldDSP
from zerosheen.dsp.dynamics_dsp import DynamicsLimiterDSP
from zerosheen.dsp.metering import LiveLoudnessMeter


class MasterChain:
    """Complete ZeroSheen processing chain with deterministic total latency."""

    def __init__(self, sample_rate: int = 48000, fft_size: int = 2048):
        self.sr = int(sample_rate)
        self.cleaner = ArtifactCleanerDSP(self.sr, fft_size=fft_size)
        self.polish = PolishSculptDSP(self.sr)
        self.eq = ParametricEQDSP(self.sr)
        self.stereo = StereoFieldDSP(self.sr)
        self.dynamics = DynamicsLimiterDSP(self.sr)
        self.meter = LiveLoudnessMeter(self.sr)

        self._dry_delay_buf = np.zeros((self.total_latency_samples, 2), dtype=np.float32)
        self._delta_delay_buf = np.zeros((self.dynamics.latency_samples, 2), dtype=np.float32)
        self._prev_mix = 1.0

    @property
    def total_latency_samples(self) -> int:
        return self.cleaner.latency_samples + self.dynamics.latency_samples

    def reconfigure(self, sample_rate: int, fft_size: int) -> None:
        target_fft = 4096 if fft_size >= 4096 else 2048
        if int(sample_rate) != self.sr:
            self.__init__(sample_rate, target_fft)
        elif target_fft != self.cleaner.fft_size:
            self.cleaner.reconfigure(self.sr, target_fft)
            self._dry_delay_buf = np.zeros((self.total_latency_samples, 2), dtype=np.float32)

    def reset(self) -> None:
        self.cleaner.reset()
        self.polish.reset()
        self.eq.reset()
        self.stereo.reset()
        self.dynamics.reset()
        self.meter.reset()
        self._dry_delay_buf.fill(0.0)
        self._delta_delay_buf.fill(0.0)
        self._prev_mix = 1.0

    def _delay_buf(self, buf: np.ndarray, x: np.ndarray) -> np.ndarray:
        L = buf.shape[0]
        n = x.shape[0]
        if L == 0:
            return x
        if n >= L:
            out = np.concatenate([buf, x[:-L]], axis=0)
            buf[:] = x[-L:]
        else:
            out = buf[:n].copy()
            buf[:-n] = buf[n:]
            buf[-n:] = x
        return out

    def process_block(
        self,
        block: np.ndarray,
        params: MasterParams,
        ab_dry_gain: float = 1.0,
        update_meters: bool = True,
        live_preview: bool = False,
    ) -> dict[str, np.ndarray]:
        if params.cleanup.fft_size != self.cleaner.fft_size:
            self.reconfigure(self.sr, params.cleanup.fft_size)

        dry_aligned = self._delay_buf(self._dry_delay_buf, block)
        solo_mod = params.solo_module if params.solo_module in ("shimmer", "defog", "tail", "mud") else "none"

        # Stage 1: 75%-Overlap STFT AI Artifact Cleanup + Reverb Tail Tamer + exact Delta
        want_delta = (params.monitor_mode == "delta")
        cleaned, delta_raw = self.cleaner.process_block(
            block,
            params.cleanup,
            return_delta=want_delta,
            solo_module=solo_mod,
        )

        # If soloing a specific frequency/artifact module, route directly through lookahead delay for clean audition
        if solo_mod != "none":
            solo_out = self._delay_buf(self._delta_delay_buf, cleaned)
            if update_meters:
                self.meter.process_block(solo_out)
            return {
                "wet": solo_out,
                "dry": dry_aligned * float(ab_dry_gain),
                "dry_raw": dry_aligned,
                "delta": solo_out,
                "monitor": solo_out,
            }

        # Stage 2: Split De-Esser, Clean Air Re-Synth, Auto Tone-Match Tilt, Band-Targeted Punch, Sub Warmth
        x = self.polish.process_block(
            cleaned, params.cleanup, params.sculpt,
            master_enabled=params.dynamics.enabled, live_preview=live_preview,
        )

        # Stage 3: 8-Band Parametric EQ + HPF
        x = self.eq.process_block(x, params.eq_bands, enabled=params.eq_enabled)

        # Stage 4: M/S Stereo Width & Linkwitz-Riley Bass Mono
        x = self.stereo.process_block(x, params.stereo, enabled=params.dynamics.enabled)

        # Stage 5: Macro Leveler + 4-Band LR4 Multiband Comp + Saturation + Lookahead Limiter
        wet_full = self.dynamics.process_block(x, params.dynamics, live_preview=live_preview)

        # Stage 6: Global Dry/Wet Parallel Mix (click-free per-sample ramp, phase-exact!)
        tgt_mix = float(np.clip(params.mix, 0.0, 1.0))
        if abs(tgt_mix - 1.0) > 1e-4 or abs(self._prev_mix - 1.0) > 1e-4:
            m_ramp = np.linspace(self._prev_mix, tgt_mix, block.shape[0], dtype=np.float32)[:, np.newaxis]
            wet = wet_full * m_ramp + dry_aligned * (1.0 - m_ramp)
        else:
            wet = wet_full
        self._prev_mix = tgt_mix

        if delta_raw is not None:
            delta_aligned = self._delay_buf(self._delta_delay_buf, delta_raw)
        else:
            delta_aligned = np.zeros_like(wet)
            self._delta_delay_buf.fill(0.0)

        dry_matched = dry_aligned * float(ab_dry_gain)

        if params.bypass or params.monitor_mode == "dry":
            monitor = dry_matched
        elif params.monitor_mode == "delta":
            monitor = delta_aligned
        else:
            monitor = wet

        if update_meters:
            self.meter.process_block(monitor, fast_peak=live_preview)

        return {
            "wet": wet,
            "dry": dry_matched,
            "dry_raw": dry_aligned,
            "delta": delta_aligned,
            "monitor": monitor,
        }

    def stream_offline(
        self,
        audio,
        params: MasterParams,
        on_chunk: Callable[[np.ndarray], None],
        progress_cb: Callable[[float], None] | None = None,
        chunk_size: int = 16384,
    ) -> None:
        """
        Constant-memory streaming offline renderer (< 4 MB working RAM for ANY song length!).
        Trims exact `total_latency_samples` and emits sample-aligned stereo float32 chunks to `on_chunk`.
        """
        self.reconfigure(self.sr, params.cleanup.fft_size)
        self.reset()
        # Snap ramp states directly to target params so offline export starts exact at sample 0
        self._prev_mix = float(np.clip(params.mix, 0.0, 1.0))
        self.dynamics._prev_drive_lin = 10.0 ** (params.dynamics.drive_db / 20.0)
        self.stereo._prev_width = float(params.stereo.width) if params.dynamics.enabled else 1.0

        n_orig = int(audio.shape[0])
        latency = self.total_latency_samples
        total = n_orig + latency

        render_params = params.clone()
        render_params.bypass = False
        render_params.monitor_mode = "wet"
        render_params.solo_module = "none"

        zero_pad = np.zeros((chunk_size, 2), dtype=np.float32)
        emitted = 0
        discarded = 0

        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)
            n_blk = end - start

            if end <= n_orig:
                blk = np.asarray(audio[start:end], dtype=np.float32)
            elif start >= n_orig:
                blk = zero_pad[:n_blk]
            else:
                avail = n_orig - start
                blk = np.zeros((n_blk, 2), dtype=np.float32)
                blk[:avail] = np.asarray(audio[start:n_orig], dtype=np.float32)

            wet = self.process_block(blk, render_params, update_meters=False)["wet"]

            # Discard leading latency samples, then emit up to n_orig samples
            if discarded < latency:
                skip = min(latency - discarded, wet.shape[0])
                discarded += skip
                wet = wet[skip:]

            if wet.shape[0] > 0 and emitted < n_orig:
                take = min(n_orig - emitted, wet.shape[0])
                on_chunk(wet[:take])
                emitted += take

            if progress_cb is not None:
                progress_cb(min(1.0, end / float(max(1, total))))

    def process_offline(
        self,
        audio,
        params: MasterParams,
        progress_cb: Callable[[float], None] | None = None,
    ) -> np.ndarray:
        """Convenience wrapper returning a full stereo float32 array (for tests & short clips)."""
        out = np.empty((audio.shape[0], 2), dtype=np.float32)
        pos = 0

        def _collect(chunk: np.ndarray) -> None:
            nonlocal pos
            n = chunk.shape[0]
            out[pos:pos + n] = chunk
            pos += n

        self.stream_offline(audio, params, _collect, progress_cb=progress_cb)
        return out
