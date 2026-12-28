"""
Glitch-Free, Low-Memory Native Windows Audio Engine (Pre-Buffered Producer + Lock-Free Deque).
  - Supports disk-backed AudioBuffer (memmap) seamlessly so loaded songs don't bloat private RAM
  - Uses pure numpy.fft.rfft (zero scipy.fft overhead)
  - Zero-lock atomic parameter swap, real-time continuous A/B loudness match, and click-free transitions
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import gc
import math
import threading
import time
import numpy as np
from numpy.fft import rfft

try:
    import sounddevice as sd
except ImportError:
    sd = None

from zerosheen.params import MasterParams, CleanupParams, SculptParams, StereoParams, DynamicsParams, EQBand
from zerosheen.dsp.audio_io import AudioBuffer
from zerosheen.dsp.chain import MasterChain
from zerosheen.engine.stem_mixer import StemMixerEngine


def _fast_copy_params(p: MasterParams) -> MasterParams:
    """Fast flat copy — zero deepcopy stall during real-time slider drags."""
    c = p.cleanup
    sc = p.sculpt
    st = p.stereo
    dy = p.dynamics
    return MasterParams(
        cleanup=CleanupParams(
            c.enabled, c.fft_size, c.shimmer, c.de_fog, c.resonance,
            c.phase_clean, c.tail_tame, c.tail_release_ms,
            c.transient_protect, c.de_ess, c.de_ess_freq, c.air_restore,
        ),
        eq_enabled=p.eq_enabled,
        eq_bands=[EQBand(b.name, b.freq, b.gain, b.q, b.kind) for b in p.eq_bands],
        sculpt=SculptParams(sc.attack, sc.sustain, sc.punch_band, sc.sub_enhance, sc.tone_match, sc.tone_tilt_db),
        stereo=StereoParams(st.width, st.bass_mono_freq),
        dynamics=DynamicsParams(dy.enabled, dy.leveler_amount, dy.drive_db, dy.comp_amount, dy.saturation, dy.sat_mode, dy.ceiling_db),
        source_profile=p.source_profile,
        voicing=p.voicing,
        target=p.target,
        mix=p.mix,
        solo_module=p.solo_module,
        bypass=p.bypass,
        monitor_mode=p.monitor_mode,
    )


@dataclass
class LiveTelemetry:
    playing: bool = False
    position_sec: float = 0.0
    duration_sec: float = 0.0
    momentary_lufs: float = -70.0
    short_term_lufs: float = -70.0
    integrated_lufs: float = -70.0
    true_peak_dbtp: float = -90.0
    peak_hold_dbtp: float = -90.0
    level_l_db: float = -90.0
    level_r_db: float = -90.0
    band_gr_db: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    limiter_gr_db: float = 0.0
    leveler_db: float = 0.0
    correlation: float = 1.0
    ab_match_db: float = 0.0
    pre_fft_db: np.ndarray = field(default_factory=lambda: np.full(128, -90.0, dtype=np.float32))
    post_fft_db: np.ndarray = field(default_factory=lambda: np.full(128, -90.0, dtype=np.float32))
    vector_lr: np.ndarray = field(default_factory=lambda: np.zeros((256, 2), dtype=np.float32))
    xrun_count: int = 0


class NativeAudioEngine:
    """Glitch-free pre-buffered Windows audio engine hosting MasterChain + StemMixerEngine."""

    def __init__(self):
        self.sr = 48000
        self.block_size = 1024
        self._ctrl_lock = threading.RLock()

        self._latest_params: MasterParams = MasterParams()
        self.params: MasterParams = _fast_copy_params(self._latest_params)

        self.chain = MasterChain(self.sr, fft_size=self.params.cleanup.fft_size)
        self.mixer = StemMixerEngine(self.sr)

        self.source_mode = "single"
        self.track_audio: np.ndarray | AudioBuffer | None = None
        self.track_name: str = ""

        self.play_pos = 0
        self._rendered_pos = 0
        self.playing = False
        self.loop_enabled = False
        self.loop_start = 0
        self.loop_end = 0
        self.volume = 0.90
        self._prev_vol = 0.90

        self._dry_rms_ema = 0.05
        self._wet_rms_ema = 0.05
        self.ab_dry_gain = 1.0
        self.ab_match_db = 0.0

        self._target_queue_blocks = 4
        self._out_queue: deque[tuple[np.ndarray, int]] = deque()
        self._producer_stop = threading.Event()
        self._producer_wake = threading.Event()
        self._producer_thread: threading.Thread | None = None
        self._seek_req: int | None = None

        self._stream = None
        self._prev_mode = "wet"
        self._xfade_rem = 0
        self._xfade_len = 720
        self._xruns = 0

        self._fft_n = 2048
        self._fft_win = np.hanning(self._fft_n).astype(np.float32)
        self._pre_ring = np.zeros(self._fft_n, dtype=np.float32)
        self._post_ring = np.zeros(self._fft_n, dtype=np.float32)
        self._pre_smooth = np.full(128, -90.0, dtype=np.float32)
        self._post_smooth = np.full(128, -90.0, dtype=np.float32)
        self._vector_buf = np.zeros((256, 2), dtype=np.float32)
        self._last_vis_snap = (self._pre_ring.copy(), self._post_ring.copy(), self._vector_buf.copy())
        self.vis_enabled = False  # Only snapshot FFT/vectorscope buffers when Pro Studio visuals are active!
        self._rebuild_fft_bins()

    def _rebuild_fft_bins(self) -> None:
        nbins = self._fft_n // 2 + 1
        freqs = np.linspace(0.0, self.sr * 0.5, nbins, dtype=np.float32)
        self.vis_freqs = np.geomspace(24.0, min(19500.0, self.sr * 0.48), 128).astype(np.float32)
        self._bin_idx = np.clip(np.searchsorted(freqs, self.vis_freqs), 1, nbins - 1)

    @property
    def total_frames(self) -> int:
        if self.source_mode == "mixer":
            return self.mixer.max_frames
        return 0 if self.track_audio is None else int(self.track_audio.shape[0])

    @property
    def duration_sec(self) -> float:
        return self.total_frames / float(self.sr) if self.sr > 0 else 0.0

    def has_audio(self) -> bool:
        return self.total_frames > 0

    def _release_track(self) -> None:
        if isinstance(self.track_audio, AudioBuffer):
            self.track_audio.close()
        self.track_audio = None

    def load_single_track(self, audio: np.ndarray | AudioBuffer, sr: int, name: str = "") -> None:
        with self._ctrl_lock:
            was_playing = self.playing
            self._stop_playback_threads()
            self._release_track()
            self.track_audio = audio if isinstance(audio, AudioBuffer) else np.ascontiguousarray(audio, dtype=np.float32)
            self.track_name = name
            self.source_mode = "single"
            self._set_sample_rate(int(sr))
            self.play_pos = 0
            self._rendered_pos = 0
            self.loop_start = 0
            self.loop_end = int(self.track_audio.shape[0])
            self.loop_enabled = False
            self._dry_rms_ema = 0.05
            self._wet_rms_ema = 0.05
            self.ab_dry_gain = 1.0
            self.ab_match_db = 0.0
            self.chain.reset()
            self._out_queue.clear()
            gc.collect()
            if was_playing:
                self.play()

    def set_source_mode(self, mode: str) -> None:
        if mode not in ("single", "mixer") or mode == self.source_mode:
            return
        with self._ctrl_lock:
            was_playing = self.playing
            self._stop_playback_threads()
            self.source_mode = mode
            if mode == "mixer" and self.mixer.stems:
                self._set_sample_rate(self.mixer.sr)
            self.play_pos = 0
            self._rendered_pos = 0
            self.loop_start = 0
            self.loop_end = self.total_frames
            self.chain.reset()
            self.mixer.reset_all_dsp()
            self._out_queue.clear()
            if was_playing and self.has_audio():
                self.play()

    def _set_sample_rate(self, sr: int) -> None:
        if sr != self.sr:
            self.sr = int(sr)
            self._xfade_len = max(256, int(round(0.015 * self.sr)))
            self.chain.reconfigure(self.sr, self._latest_params.cleanup.fft_size)
            self._rebuild_fft_bins()

    def update_params(self, params: MasterParams) -> None:
        self._latest_params = _fast_copy_params(params)

    @staticmethod
    def _effective_mode(p: MasterParams) -> str:
        if p.bypass:
            return "dry"
        return p.monitor_mode

    def seek_seconds(self, sec: float) -> None:
        if not self.has_audio():
            return
        frame = int(np.clip(round(sec * self.sr), 0, max(0, self.total_frames - 1)))
        self._seek_req = frame
        self.play_pos = frame
        self._out_queue.clear()
        self._producer_wake.set()

    def set_loop_region(self, start_sec: float, end_sec: float, enabled: bool = True) -> None:
        total = self.total_frames
        if total == 0:
            return
        s0 = int(np.clip(round(start_sec * self.sr), 0, total - 1))
        s1 = int(np.clip(round(end_sec * self.sr), s0 + 1, total))
        self.loop_start = s0
        self.loop_end = s1
        self.loop_enabled = enabled

    def clear_loop(self) -> None:
        self.loop_enabled = False
        self.loop_start = 0
        self.loop_end = self.total_frames

    def play(self) -> None:
        with self._ctrl_lock:
            if not self.has_audio() or sd is None:
                return
            if self.playing and self._stream is not None:
                return
            if self.play_pos >= self.total_frames - 1:
                self.play_pos = self.loop_start if self.loop_enabled else 0
            self._rendered_pos = self.play_pos
            self._out_queue.clear()
            self.playing = True
            self._producer_stop.clear()

            for _ in range(3):
                if not self.playing:
                    break
                self._produce_one_block()

            self._producer_thread = threading.Thread(target=self._producer_loop, name="ZeroSheenDSP", daemon=True)
            self._producer_thread.start()
            self._open_stream()

    def pause(self) -> None:
        with self._ctrl_lock:
            self.playing = False
            self._stop_playback_threads()

    def stop(self) -> None:
        with self._ctrl_lock:
            self.playing = False
            self._stop_playback_threads()
            self.play_pos = self.loop_start if self.loop_enabled else 0
            self._rendered_pos = self.play_pos
            self.chain.reset()
            self.mixer.reset_all_dsp()
            self._out_queue.clear()

    def _stop_playback_threads(self) -> None:
        self._producer_stop.set()
        self._producer_wake.set()
        self._stop_stream()
        if self._producer_thread is not None and self._producer_thread.is_alive():
            self._producer_thread.join(timeout=0.4)
        self._producer_thread = None
        self._out_queue.clear()

    def _stop_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _open_stream(self) -> None:
        self._stop_stream()
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            blocksize=self.block_size,
            channels=2,
            dtype="float32",
            latency=0.065,
            callback=self._audio_callback,
        )
        self._stream.start()

    def _read_source_block(self, n_frames: int) -> tuple[np.ndarray, bool]:
        total = self.total_frames
        if total == 0:
            return np.zeros((n_frames, 2), dtype=np.float32), True

        lo = self.loop_start if (self.loop_enabled and self.loop_end > self.loop_start + 512) else 0
        hi = self.loop_end if (self.loop_enabled and self.loop_end > self.loop_start + 512) else total

        if self._rendered_pos < lo or self._rendered_pos >= hi:
            self._rendered_pos = lo

        out = np.zeros((n_frames, 2), dtype=np.float32)
        filled = 0
        reached_end = False
        while filled < n_frames:
            avail = hi - self._rendered_pos
            if avail <= 0:
                if self.loop_enabled:
                    self._rendered_pos = lo
                    avail = hi - self._rendered_pos
                else:
                    reached_end = True
                    break
            take = min(avail, n_frames - filled)
            if self.source_mode == "mixer":
                out[filled:filled + take] = self.mixer.render_block(self._rendered_pos, take)
            else:
                assert self.track_audio is not None
                out[filled:filled + take] = self.track_audio[self._rendered_pos:self._rendered_pos + take]
            self._rendered_pos += take
            filled += take
            if self._rendered_pos >= hi:
                if self.loop_enabled:
                    self._rendered_pos = lo
                else:
                    reached_end = True
                    break
        return out, reached_end

    def _produce_one_block(self) -> bool:
        seek = self._seek_req
        if seek is not None:
            self._seek_req = None
            self._rendered_pos = seek
            self.chain.reset()
            self.mixer.reset_all_dsp()

        new_p = self._latest_params
        old_mode = self._effective_mode(self.params)
        new_mode = self._effective_mode(new_p)
        if new_mode != old_mode:
            self._prev_mode = old_mode
            self._xfade_rem = self._xfade_len

        fft_changed = (new_p.cleanup.fft_size != self.chain.cleaner.fft_size)
        self.params = new_p

        src, reached_end = self._read_source_block(self.block_size)
        res = self.chain.process_block(
            src, self.params, ab_dry_gain=self.ab_dry_gain,
            update_meters=True, live_preview=True,
        )

        # Continuous zero-overhead live A/B loudness match tracking
        dry_r = float(np.sqrt(np.mean(res["dry_raw"] ** 2) + 1e-12))
        wet_r = float(np.sqrt(np.mean(res["wet"] ** 2) + 1e-12))
        if dry_r > 0.002 and wet_r > 0.002:
            self._dry_rms_ema = 0.94 * self._dry_rms_ema + 0.06 * dry_r
            self._wet_rms_ema = 0.94 * self._wet_rms_ema + 0.06 * wet_r
            ratio = float(np.clip(self._wet_rms_ema / max(self._dry_rms_ema, 1e-6), 0.25, 4.0))
            self.ab_dry_gain = 0.90 * self.ab_dry_gain + 0.10 * ratio
            self.ab_match_db = 20.0 * math.log10(max(self.ab_dry_gain, 1e-4))

        cur_mode = self._effective_mode(self.params)
        sig_map = {"wet": res["wet"], "dry": res["dry"], "delta": res["delta"]}
        sig_new = res["monitor"] if self.params.solo_module != "none" else sig_map.get(cur_mode, res["wet"])

        if self._xfade_rem > 0 and self.params.solo_module == "none":
            sig_old = sig_map.get(self._prev_mode, res["wet"])
            xf_n = min(self.block_size, self._xfade_rem)
            t0 = 1.0 - (self._xfade_rem / float(self._xfade_len))
            t1 = 1.0 - ((self._xfade_rem - xf_n) / float(self._xfade_len))
            t = np.linspace(t0, t1, xf_n, dtype=np.float32)
            w_new = np.sin(0.5 * math.pi * t)[:, np.newaxis]
            w_old = np.cos(0.5 * math.pi * t)[:, np.newaxis]
            mon = sig_new.copy()
            mon[:xf_n] = sig_old[:xf_n] * w_old + sig_new[:xf_n] * w_new
            self._xfade_rem -= xf_n
        else:
            mon = sig_new.copy()

        if fft_changed:
            xf = min(256, mon.shape[0])
            mon[:xf] *= np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, np.newaxis]

        np.nan_to_num(mon, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(mon, -1.0, 1.0, out=mon)
        self._out_queue.append((mon, self._rendered_pos))

        if self.vis_enabled:
            pre_mono = 0.5 * (res["dry_raw"][:, 0] + res["dry_raw"][:, 1])
            post_mono = 0.5 * (res["wet"][:, 0] + res["wet"][:, 1])
            n_shift = min(self.block_size, self._fft_n)
            self._pre_ring[:-n_shift] = self._pre_ring[n_shift:]
            self._pre_ring[-n_shift:] = pre_mono[-n_shift:]
            self._post_ring[:-n_shift] = self._post_ring[n_shift:]
            self._post_ring[-n_shift:] = post_mono[-n_shift:]
            self._vector_buf[:] = mon[:256]
            self._last_vis_snap = (self._pre_ring.copy(), self._post_ring.copy(), self._vector_buf.copy())

        return reached_end

    def _producer_loop(self) -> None:
        while not self._producer_stop.is_set():
            if not self.playing:
                self._producer_wake.wait(0.25)
                self._producer_wake.clear()
                continue

            if len(self._out_queue) < self._target_queue_blocks:
                ended = self._produce_one_block()
                if ended and not self.loop_enabled:
                    while len(self._out_queue) > 0 and not self._producer_stop.is_set():
                        time.sleep(0.015)
                    self.playing = False
            else:
                # Purely event-driven wake: PortAudio callback wakes us when it pops a block!
                self._producer_wake.wait(0.15)
                self._producer_wake.clear()

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            self._xruns += 1
        if not self.playing:
            outdata.fill(0.0)
            return

        try:
            blk, pos_after = self._out_queue.popleft()
            self._producer_wake.set()
            self.play_pos = pos_after

            v0 = self._prev_vol
            v1 = float(self.volume)
            self._prev_vol = v1
            if abs(v1 - v0) > 1e-4:
                ramp = np.linspace(v0, v1, frames, dtype=np.float32)[:, np.newaxis]
                np.multiply(blk[:frames], ramp, out=outdata)
            else:
                np.multiply(blk[:frames], v1, out=outdata)
        except IndexError:
            outdata.fill(0.0)
            self._producer_wake.set()

    def get_telemetry(self, include_fft: bool = True) -> LiveTelemetry:
        pre_r, post_r, vec = self._last_vis_snap
        m = self.chain.meter
        dyn = self.chain.dynamics
        st = self.chain.stereo

        if include_fft and self.playing:
            scale = 2.0 / (self._fft_n * 0.5)
            pre_mag = np.abs(rfft(pre_r * self._fft_win)) * scale
            post_mag = np.abs(rfft(post_r * self._fft_win)) * scale
            pre_db = np.clip(20.0 * np.log10(np.maximum(pre_mag[self._bin_idx], 1e-6)), -96.0, 6.0).astype(np.float32)
            post_db = np.clip(20.0 * np.log10(np.maximum(post_mag[self._bin_idx], 1e-6)), -96.0, 6.0).astype(np.float32)
            self._pre_smooth = np.maximum(pre_db, self._pre_smooth * 0.80 + pre_db * 0.20)
            self._post_smooth = np.maximum(post_db, self._post_smooth * 0.80 + post_db * 0.20)

        return LiveTelemetry(
            playing=self.playing,
            position_sec=self.play_pos / float(self.sr) if self.sr > 0 else 0.0,
            duration_sec=self.duration_sec,
            momentary_lufs=m.momentary_lufs,
            short_term_lufs=m.short_term_lufs,
            integrated_lufs=m.integrated_lufs,
            true_peak_dbtp=m.true_peak_dbtp,
            peak_hold_dbtp=m.peak_hold_dbtp,
            level_l_db=m.level_l_db,
            level_r_db=m.level_r_db,
            band_gr_db=list(dyn.last_band_gr_db),
            limiter_gr_db=dyn.last_limiter_gr_db,
            leveler_db=dyn.last_leveler_db,
            correlation=st.last_correlation,
            ab_match_db=self.ab_match_db,
            pre_fft_db=self._pre_smooth.copy(),
            post_fft_db=self._post_smooth.copy(),
            vector_lr=vec,
            xrun_count=self._xruns,
        )

    def shutdown(self) -> None:
        self.stop()
        self._release_track()
