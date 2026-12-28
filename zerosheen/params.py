"""Canonical parameter structures, profiles, loudness targets, and built-in presets."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from copy import deepcopy
from typing import Any

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3", ".m4a", ".aac", ".opus"}
STEM_ROLES = ("Vocals", "Drums", "Bass", "Synth/Keys", "Guitar", "Other")
PUNCH_BANDS = ("full", "low", "snare", "high")
SOLO_MODULES = ("none", "shimmer", "defog", "tail", "mud")


@dataclass
class EQBand:
    name: str
    freq: float       # Hz
    gain: float       # dB (-12 .. +12)
    q: float          # 0.3 .. 8.0
    kind: str = "peaking"  # 'highpass', 'lowshelf', 'peaking', 'highshelf'


def default_eq_bands() -> list[EQBand]:
    return [
        EQBand("HPF", 30.0, 0.0, 0.71, "highpass"),
        EQBand("Sub", 55.0, 0.0, 0.75, "lowshelf"),
        EQBand("Bass", 115.0, 0.0, 1.0, "peaking"),
        EQBand("Lo-Mid", 280.0, 0.0, 1.1, "peaking"),
        EQBand("Body", 680.0, 0.0, 1.1, "peaking"),
        EQBand("Mid", 1500.0, 0.0, 1.2, "peaking"),
        EQBand("Pres", 3200.0, 0.0, 1.2, "peaking"),
        EQBand("Bril", 6400.0, 0.0, 1.1, "peaking"),
        EQBand("Air", 11500.0, 0.0, 0.75, "highshelf"),
    ]


@dataclass
class CleanupParams:
    enabled: bool = True
    fft_size: int = 2048             # 2048 (Fast, 42.6ms @48k) or 4096 (Surgical, 85.3ms @48k)
    shimmer: float = 0.45            # 0..1 HF metallic shimmer/swirl suppression (6-16 kHz)
    de_fog: float = 0.35             # 0..1 Midrange inter-harmonic spectral de-fog (350-3500 Hz)
    resonance: float = 0.35          # 0..1 Dynamic narrowband resonance tamer (1.5-9 kHz)
    phase_clean: float = 0.25        # 0..1 Vocoder / stereo HF phase-wobble stabilizer
    tail_tame: float = 0.25          # 0..1 Vocal / AI Reverb Tail Tamer (250-6500 Hz)
    tail_release_ms: float = 160.0   # 60..360 ms reverb tail decay window
    transient_protect: float = 0.75  # 0..1 Protects drum/percussion attacks from spectral gating
    de_ess: float = 0.25             # 0..1 Split-band de-esser amount
    de_ess_freq: float = 6500.0      # Hz (4000..9500)
    air_restore: float = 0.20        # 0..1 Clean 2x-oversampled harmonic air re-synthesis (>7.5 kHz)


@dataclass
class SculptParams:
    attack: float = 0.0              # -1..+1 Transient attack punch
    sustain: float = 0.0             # -1..+1 Transient sustain body
    punch_band: str = "full"         # 'full', 'low', 'snare', 'high'
    sub_enhance: float = 0.0         # 0..1 Sub-bass harmonic warmth
    tone_match: float = 0.50         # 0..1 Auto 4.5 dB/oct studio tilt balance amount
    tone_tilt_db: float = 0.0        # -4.5..+4.5 dB measured/manual studio tilt correction


@dataclass
class StereoParams:
    width: float = 1.0               # 0..2.0 (1.0 = neutral)
    bass_mono_freq: float = 120.0    # 0 (off) or 60..220 Hz


@dataclass
class DynamicsParams:
    enabled: bool = True
    leveler_amount: float = 0.45     # 0..1 Macro section loudness leveler (evens verse/chorus jumps)
    drive_db: float = 0.0            # -6..+14 dB pre-dynamics input drive
    comp_amount: float = 0.30        # 0..1 4-band Linkwitz-Riley multiband glue
    saturation: float = 0.15         # 0..1 2x oversampled analog color
    sat_mode: str = "tape"           # 'tape', 'tube', 'clean'
    ceiling_db: float = -1.0         # -3.0..-0.1 dBTP 4x oversampled true-peak ceiling


@dataclass
class MasterParams:
    cleanup: CleanupParams = field(default_factory=CleanupParams)
    eq_enabled: bool = True
    eq_bands: list[EQBand] = field(default_factory=default_eq_bands)
    sculpt: SculptParams = field(default_factory=SculptParams)
    stereo: StereoParams = field(default_factory=StereoParams)
    dynamics: DynamicsParams = field(default_factory=DynamicsParams)
    source_profile: str = "ai_music"    # ai_music, vocals, electronic, acoustic, lofi
    voicing: str = "natural"            # natural, clear, warm, bright, raw
    target: str = "streaming"           # streaming, apple, club, broadcast, preserve
    mix: float = 1.0                    # 0..1 Global Dry/Wet parallel blend
    solo_module: str = "none"           # 'none', 'shimmer', 'defog', 'tail', 'mud'
    bypass: bool = False
    monitor_mode: str = "wet"           # 'wet', 'dry', 'delta'

    def clone(self) -> "MasterParams":
        return deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MasterParams":
        p = cls()
        if "cleanup" in data:
            p.cleanup = CleanupParams(**{k: v for k, v in data["cleanup"].items() if hasattr(p.cleanup, k)})
        if "eq_enabled" in data:
            p.eq_enabled = bool(data["eq_enabled"])
        if "eq_bands" in data and isinstance(data["eq_bands"], list):
            p.eq_bands = [EQBand(**b) for b in data["eq_bands"]]
        if "sculpt" in data:
            p.sculpt = SculptParams(**{k: v for k, v in data["sculpt"].items() if hasattr(p.sculpt, k)})
        if "stereo" in data:
            p.stereo = StereoParams(**{k: v for k, v in data["stereo"].items() if hasattr(p.stereo, k)})
        if "dynamics" in data:
            p.dynamics = DynamicsParams(**{k: v for k, v in data["dynamics"].items() if hasattr(p.dynamics, k)})
        for key in ("source_profile", "voicing", "target", "mix"):
            if key in data:
                setattr(p, key, data[key])
        return p


LOUDNESS_TARGETS: dict[str, dict[str, Any]] = {
    "streaming": {"label": "Streaming (-14 LUFS / -1.0 dBTP)", "lufs": -14.0, "ceiling": -1.0},
    "apple": {"label": "Apple / Podcast (-16 LUFS / -1.0 dBTP)", "lufs": -16.0, "ceiling": -1.0},
    "club": {"label": "Club / Loud (-9 LUFS / -0.8 dBTP)", "lufs": -9.0, "ceiling": -0.8},
    "broadcast": {"label": "Broadcast (-23 LUFS / -1.0 dBTP)", "lufs": -23.0, "ceiling": -1.0},
    "preserve": {"label": "Preserve Original Loudness", "lufs": None, "ceiling": -1.0},
}

SOURCE_PROFILES: dict[str, str] = {
    "ai_music": "AI Music (Suno / Udio)",
    "vocals": "Vocals / Podcast",
    "electronic": "Electronic / Club",
    "acoustic": "Acoustic / Live Band",
    "lofi": "Compressed / Lo-Fi Codec",
}

VOICINGS: dict[str, str] = {
    "natural": "Natural & Pure",
    "clear": "Studio Clear",
    "warm": "Analog Warm",
    "bright": "Modern Bright",
    "raw": "Cleanup Only (Flat EQ)",
}


def build_builtin_presets() -> dict[str, MasterParams]:
    """Built-in clean-room studio presets tailored to real-world AI cleanup & mastering scenarios."""
    presets: dict[str, MasterParams] = {}

    p1 = MasterParams()
    p1.cleanup = CleanupParams(
        enabled=True, fft_size=2048, shimmer=0.62, de_fog=0.45, resonance=0.42,
        phase_clean=0.35, tail_tame=0.32, tail_release_ms=160.0,
        transient_protect=0.78, de_ess=0.30, de_ess_freq=6600.0, air_restore=0.28,
    )
    p1.sculpt = SculptParams(attack=0.18, sustain=-0.05, punch_band="full", sub_enhance=0.12, tone_match=0.55, tone_tilt_db=0.0)
    p1.stereo = StereoParams(width=1.05, bass_mono_freq=125.0)
    p1.dynamics = DynamicsParams(enabled=True, leveler_amount=0.50, drive_db=1.0, comp_amount=0.32, saturation=0.18, sat_mode="tape", ceiling_db=-1.0)
    p1.eq_bands[0].freq = 32.0
    p1.eq_bands[3].gain = -1.2
    p1.eq_bands[6].gain = 0.6
    presets["AI Music Rescue (Suno / Udio)"] = p1

    p2 = MasterParams()
    p2.cleanup = CleanupParams(
        enabled=True, fft_size=4096, shimmer=0.82, de_fog=0.62, resonance=0.58,
        phase_clean=0.50, tail_tame=0.48, tail_release_ms=180.0,
        transient_protect=0.72, de_ess=0.42, de_ess_freq=6200.0, air_restore=0.36,
    )
    p2.sculpt = SculptParams(attack=0.24, sustain=-0.10, punch_band="snare", sub_enhance=0.15, tone_match=0.65, tone_tilt_db=0.0)
    p2.stereo = StereoParams(width=1.02, bass_mono_freq=140.0)
    p2.dynamics = DynamicsParams(enabled=True, leveler_amount=0.55, drive_db=0.5, comp_amount=0.28, saturation=0.22, sat_mode="tape", ceiling_db=-1.0)
    p2.eq_bands[0].freq = 35.0
    p2.eq_bands[3].gain = -1.6
    presets["Heavy AI Shimmer & Reverb Surgical"] = p2

    p3 = MasterParams()
    p3.source_profile = "vocals"
    p3.target = "apple"
    p3.cleanup = CleanupParams(
        enabled=True, fft_size=4096, shimmer=0.55, de_fog=0.55, resonance=0.52,
        phase_clean=0.45, tail_tame=0.62, tail_release_ms=145.0,
        transient_protect=0.65, de_ess=0.55, de_ess_freq=6400.0, air_restore=0.22,
    )
    p3.sculpt = SculptParams(attack=0.08, sustain=0.0, punch_band="full", sub_enhance=0.0, tone_match=0.50, tone_tilt_db=0.6)
    p3.stereo = StereoParams(width=0.95, bass_mono_freq=160.0)
    p3.dynamics = DynamicsParams(enabled=True, leveler_amount=0.65, drive_db=1.5, comp_amount=0.42, saturation=0.12, sat_mode="tube", ceiling_db=-1.0)
    p3.eq_bands[0].freq = 80.0
    p3.eq_bands[3].gain = -1.5
    p3.eq_bands[6].gain = 1.2
    presets["AI Vocal & Dry-Booth Clarity"] = p3

    p4 = MasterParams()
    p4.voicing = "raw"
    p4.target = "preserve"
    p4.cleanup = CleanupParams(
        enabled=True, fft_size=2048, shimmer=0.55, de_fog=0.40, resonance=0.40,
        phase_clean=0.30, tail_tame=0.25, tail_release_ms=160.0,
        transient_protect=0.82, de_ess=0.20, de_ess_freq=6800.0, air_restore=0.18,
    )
    p4.sculpt = SculptParams(tone_match=0.0, tone_tilt_db=0.0)
    p4.eq_enabled = False
    p4.dynamics = DynamicsParams(enabled=False, leveler_amount=0.0, drive_db=0.0, comp_amount=0.0, saturation=0.0, sat_mode="clean", ceiling_db=-1.0)
    p4.stereo = StereoParams(width=1.0, bass_mono_freq=0.0)
    presets["Pure AI Cleanup Only"] = p4

    p5 = MasterParams()
    p5.source_profile = "electronic"
    p5.target = "club"
    p5.cleanup = CleanupParams(
        enabled=True, fft_size=2048, shimmer=0.45, de_fog=0.30, resonance=0.35,
        phase_clean=0.25, tail_tame=0.20, tail_release_ms=140.0,
        transient_protect=0.85, de_ess=0.20, de_ess_freq=7200.0, air_restore=0.30,
    )
    p5.sculpt = SculptParams(attack=0.30, sustain=-0.08, punch_band="low", sub_enhance=0.28, tone_match=0.50, tone_tilt_db=0.4)
    p5.stereo = StereoParams(width=1.14, bass_mono_freq=135.0)
    p5.dynamics = DynamicsParams(enabled=True, leveler_amount=0.40, drive_db=3.5, comp_amount=0.45, saturation=0.24, sat_mode="tape", ceiling_db=-0.8)
    p5.eq_bands[0].freq = 28.0
    p5.eq_bands[1].gain = 1.0
    p5.eq_bands[8].gain = 1.0
    presets["Club & Electronic Punch"] = p5

    return presets
