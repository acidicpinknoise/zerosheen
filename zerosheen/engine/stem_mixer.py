"""
Multi-Track Stem Mixer Engine.
Supports unlimited sample-aligned stems (Vocals, Drums, Bass, Synth, Guitar, Other),
each with independent Gain, Pan, Mute/Solo, 3-Band Channel EQ, live peak level,
and per-stem AI Artifact Cleanup feeding cleanly into the Master Bus.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import math
import uuid
import numpy as np

from zerosheen.params import EQBand, CleanupParams, STEM_ROLES
from zerosheen.dsp.audio_io import AudioBuffer, ensure_stereo_f32, resample_audio, create_disk_backed_buffer
from zerosheen.dsp.eq_filters import ParametricEQDSP
from zerosheen.dsp.artifact_cleaner import ArtifactCleanerDSP


def _stem_eq_bands(low_db: float, mid_db: float, high_db: float) -> list[EQBand]:
    return [
        EQBand("Low", 120.0, low_db, 0.75, "lowshelf"),
        EQBand("Mid", 1200.0, mid_db, 1.0, "peaking"),
        EQBand("High", 6800.0, high_db, 0.75, "highshelf"),
    ]


@dataclass
class StemTrack:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = "Stem"
    role: str = "Other"
    audio: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    sample_rate: int = 48000
    gain_db: float = 0.0          # -36 .. +12 dB
    pan: float = 0.0              # -1.0 (L) .. +1.0 (R)
    muted: bool = False
    solo: bool = False
    eq_low_db: float = 0.0        # -12 .. +12 dB
    eq_mid_db: float = 0.0
    eq_high_db: float = 0.0
    cleanup_amount: float = 0.0   # 0..1 per-stem AI artifact cleanup
    peak_level: float = 0.0       # live UI meter peak (0..1)

    # Internal streaming processors (excluded from serialization)
    _eq: ParametricEQDSP | None = field(default=None, repr=False)
    _cleaner: ArtifactCleanerDSP | None = field(default=None, repr=False)

    def ensure_dsp(self, sr: int) -> None:
        if self._eq is None or self._eq.sr != sr:
            self._eq = ParametricEQDSP(sr, num_bands=3)
        if self._cleaner is None or self._cleaner.sr != sr:
            self._cleaner = ArtifactCleanerDSP(sr, fft_size=2048)

    def reset_dsp(self) -> None:
        if self._eq is not None:
            self._eq.reset()
        if self._cleaner is not None:
            self._cleaner.reset()

    def build_cleanup_params(self) -> CleanupParams:
        amt = float(self.cleanup_amount)
        if amt <= 1e-4:
            return CleanupParams(enabled=False)
        # Role-aware cleanup shaping: Vocals focus on shimmer+resonance+fog, Drums maximize transient protection!
        if self.role == "Vocals":
            return CleanupParams(
                enabled=True, fft_size=2048,
                shimmer=amt * 0.85, de_fog=amt * 0.70, resonance=amt * 0.75,
                phase_clean=amt * 0.55, transient_protect=0.65,
            )
        if self.role == "Drums":
            return CleanupParams(
                enabled=True, fft_size=2048,
                shimmer=amt * 0.90, de_fog=amt * 0.30, resonance=amt * 0.45,
                phase_clean=amt * 0.40, transient_protect=0.92,
            )
        if self.role == "Bass":
            return CleanupParams(
                enabled=True, fft_size=2048,
                shimmer=amt * 0.40, de_fog=amt * 0.65, resonance=amt * 0.50,
                phase_clean=amt * 0.50, transient_protect=0.80,
            )
        return CleanupParams(
            enabled=True, fft_size=2048,
            shimmer=amt * 0.80, de_fog=amt * 0.55, resonance=amt * 0.55,
            phase_clean=amt * 0.45, transient_protect=0.78,
        )


def guess_role_from_name(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("vox", "vocal", "voice", "lead", "sing")):
        return "Vocals"
    if any(k in low for k in ("drum", "kick", "snare", "perc", "hat", "beat")):
        return "Drums"
    if any(k in low for k in ("bass", "sub", "808")):
        return "Bass"
    if any(k in low for k in ("synth", "pad", "key", "piano", "organ")):
        return "Synth/Keys"
    if any(k in low for k in ("guitar", "gtr", "strum", "acoustic")):
        return "Guitar"
    return "Other"


class StemMixerEngine:
    """Manages sample-aligned multi-track stem playback and offline stereo bus summing."""

    def __init__(self, sample_rate: int = 48000):
        self.sr = int(sample_rate)
        self.stems: list[StemTrack] = []

    @property
    def max_frames(self) -> int:
        return max((s.audio.shape[0] for s in self.stems), default=0)

    def add_stem(self, name: str, audio: np.ndarray | AudioBuffer, sr: int, role: str | None = None) -> StemTrack:
        if not self.stems:
            self.sr = int(sr)
        if isinstance(audio, AudioBuffer) and int(sr) == self.sr:
            data = audio
        else:
            data = ensure_stereo_f32(audio)
            if int(sr) != self.sr:
                data = resample_audio(data, int(sr), self.sr)
        track = StemTrack(
            name=name,
            role=role or guess_role_from_name(name),
            audio=data,
            sample_rate=self.sr,
        )
        track.ensure_dsp(self.sr)
        self.stems.append(track)
        return track

    def remove_stem(self, stem_id: str) -> None:
        kept = []
        for s in self.stems:
            if s.id == stem_id:
                if isinstance(s.audio, AudioBuffer):
                    s.audio.close()
            else:
                kept.append(s)
        self.stems = kept
        gc.collect()

    def clear(self) -> None:
        for s in self.stems:
            if isinstance(s.audio, AudioBuffer):
                s.audio.close()
        self.stems.clear()
        gc.collect()

    def reset_all_dsp(self) -> None:
        for s in self.stems:
            s.reset_dsp()

    def _active_stems(self) -> list[StemTrack]:
        any_solo = any(s.solo for s in self.stems)
        if any_solo:
            return [s for s in self.stems if s.solo and not s.muted]
        return [s for s in self.stems if not s.muted]

    def render_block(self, start_frame: int, n_frames: int) -> np.ndarray:
        """Render a sample-aligned stereo sum block (n_frames, 2) for real-time WASAPI playback."""
        mix = np.zeros((n_frames, 2), dtype=np.float32)
        active = set(s.id for s in self._active_stems())

        for stem in self.stems:
            if stem.id not in active:
                stem.peak_level *= 0.7
                continue
            stem.ensure_dsp(self.sr)
            end = start_frame + n_frames
            slen = stem.audio.shape[0]
            if start_frame >= slen:
                blk = np.zeros((n_frames, 2), dtype=np.float32)
            elif end <= slen:
                blk = stem.audio[start_frame:end].copy()
            else:
                avail = slen - start_frame
                blk = np.zeros((n_frames, 2), dtype=np.float32)
                blk[:avail] = stem.audio[start_frame:slen]

            # Per-stem AI cleanup (note: when active on a stem, adds N-sample align only if > 0;
            # keep active when user dials cleanup > 0)
            if stem.cleanup_amount > 1e-4 and stem._cleaner is not None:
                blk, _ = stem._cleaner.process_block(blk, stem.build_cleanup_params(), return_delta=False)

            # Per-stem 3-band EQ
            if (
                abs(stem.eq_low_db) > 0.05
                or abs(stem.eq_mid_db) > 0.05
                or abs(stem.eq_high_db) > 0.05
            ) and stem._eq is not None:
                blk = stem._eq.process_block(
                    blk,
                    _stem_eq_bands(stem.eq_low_db, stem.eq_mid_db, stem.eq_high_db),
                    enabled=True,
                )

            # Constant-power pan + gain
            gain = 0.0 if stem.gain_db <= -35.5 else (10.0 ** (stem.gain_db / 20.0))
            angle = (float(np.clip(stem.pan, -1.0, 1.0)) + 1.0) * (math.pi * 0.25)
            gl = gain * math.cos(angle) * math.sqrt(2.0)
            gr = gain * math.sin(angle) * math.sqrt(2.0)
            blk[:, 0] *= gl
            blk[:, 1] *= gr

            pk = float(np.max(np.abs(blk)))
            stem.peak_level = max(pk, stem.peak_level * 0.72)
            mix += blk

        return mix

    def render_full_mix(self, progress_cb=None) -> tuple[np.ndarray, int]:
        """Render complete sample-aligned stereo stem sum offline (with exact per-stem STFT latency trim!)."""
        total = self.max_frames
        if total == 0:
            return np.zeros((0, 2), dtype=np.float32), self.sr

        active_stems = self._active_stems()
        mix = np.zeros((total, 2), dtype=np.float32)
        if not active_stems:
            return mix, self.sr

        for idx, stem in enumerate(active_stems):
            buf = np.zeros((total, 2), dtype=np.float32)
            buf[:stem.audio.shape[0]] = stem.audio

            # Offline per-stem AI cleanup trims latency exactly so stems stay 100% phase-locked!
            if stem.cleanup_amount > 1e-4:
                cleaner = ArtifactCleanerDSP(self.sr, fft_size=2048)
                buf, _ = cleaner.process_offline(buf, stem.build_cleanup_params(), return_delta=False)

            if abs(stem.eq_low_db) > 0.05 or abs(stem.eq_mid_db) > 0.05 or abs(stem.eq_high_db) > 0.05:
                eq = ParametricEQDSP(self.sr, num_bands=3)
                buf = eq.process_block(buf, _stem_eq_bands(stem.eq_low_db, stem.eq_mid_db, stem.eq_high_db), enabled=True)

            gain = 0.0 if stem.gain_db <= -35.5 else (10.0 ** (stem.gain_db / 20.0))
            angle = (float(np.clip(stem.pan, -1.0, 1.0)) + 1.0) * (math.pi * 0.25)
            gl = gain * math.cos(angle) * math.sqrt(2.0)
            gr = gain * math.sin(angle) * math.sqrt(2.0)
            buf[:, 0] *= gl
            buf[:, 1] *= gr
            mix += buf

            if progress_cb is not None:
                progress_cb((idx + 1) / float(len(active_stems)))

        return np.ascontiguousarray(mix, dtype=np.float32), self.sr
