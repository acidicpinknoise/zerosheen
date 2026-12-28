"""
Transparent Auto-Clean & Realism Mastering Deriver.
Maps TrackAnalysis (including Spectral Slope & Reverb Tail Wash) + Source Profile + Voicing + Loudness Target
into clean, musical MasterParams with plain-English everyday explanations.
"""
from __future__ import annotations

from zerosheen.params import (
    MasterParams,
    CleanupParams,
    SculptParams,
    StereoParams,
    DynamicsParams,
    LOUDNESS_TARGETS,
    default_eq_bands,
)
from zerosheen.engine.analyzer import TrackAnalysis


def derive_master_params(
    analysis: TrackAnalysis,
    source_profile: str = "ai_music",
    voicing: str = "natural",
    target: str = "streaming",
    fft_size: int = 2048,
) -> tuple[MasterParams, list[str]]:
    """Derive clean-room cleanup + realism mastering parameters and plain-English reasoning."""
    p = MasterParams()
    p.source_profile = source_profile
    p.voicing = voicing
    p.target = target
    p.mix = 1.0
    p.solo_module = "none"
    decisions: list[str] = []

    sh = analysis.shimmer_score / 100.0
    fg = analysis.fog_score / 100.0
    rs = analysis.resonance_score / 100.0
    ph = analysis.phase_score / 100.0
    md = analysis.mud_score / 100.0
    tr = analysis.transient_score / 100.0
    rv = analysis.reverb_tail_score / 100.0

    prof_mult = {
        "ai_music": 1.08,
        "lofi": 1.15,
        "vocals": 1.0,
        "electronic": 0.90,
        "acoustic": 0.80,
    }.get(source_profile, 1.0)

    shimmer_amt = min(0.92, max(0.0, (sh * 0.85 + 0.08) * prof_mult)) if sh > 0.12 else 0.0
    fog_amt = min(0.85, max(0.0, (fg * 0.78 + 0.05) * prof_mult)) if fg > 0.14 else 0.0
    res_amt = min(0.85, max(0.0, (rs * 0.80 + 0.05) * prof_mult)) if rs > 0.14 else 0.0
    phase_amt = min(0.80, max(0.0, (ph * 0.78) * prof_mult)) if ph > 0.15 else 0.0
    tail_amt = min(0.75, max(0.0, (rv * 0.65) * prof_mult)) if rv > 0.20 else 0.0
    if source_profile == "vocals":
        tail_amt = min(0.80, tail_amt + 0.15)

    de_ess_amt = min(0.75, 0.35 * rs + 0.25 * sh + (0.20 if source_profile == "vocals" else 0.0))
    de_ess_freq = 6200.0 if source_profile == "vocals" else 6700.0

    air_restore = min(0.55, shimmer_amt * 0.45 + (0.12 if voicing == "bright" else 0.04))
    if voicing == "raw":
        air_restore = min(0.28, shimmer_amt * 0.32)

    transient_prot = 0.84 if source_profile in ("electronic", "acoustic") else 0.76

    p.cleanup = CleanupParams(
        enabled=True,
        fft_size=fft_size,
        shimmer=round(shimmer_amt, 2),
        de_fog=round(fog_amt, 2),
        resonance=round(res_amt, 2),
        phase_clean=round(phase_amt, 2),
        tail_tame=round(tail_amt, 2),
        tail_release_ms=155.0 if source_profile == "vocals" else 175.0,
        transient_protect=transient_prot,
        de_ess=round(de_ess_amt, 2),
        de_ess_freq=de_ess_freq,
        air_restore=round(air_restore, 2),
    )

    if shimmer_amt > 0.15:
        decisions.append("Softened metallic high-frequency shimmer & replaced it with clean natural air.")
    if fog_amt > 0.15 or tail_amt > 0.18:
        decisions.append("Cleared cloudy midrange haze and tightened washed-out room echo tails.")
    if res_amt > 0.15:
        decisions.append("Tamed harsh ringing peaks and sharp vocal sibilance.")
    if phase_amt > 0.15:
        decisions.append("Stabilized stereo phase wobble so vocals and highs feel solid.")

    # --- 2. Automatic Tone Match Tilt (toward natural -4.5 dB/oct studio balance) ---
    slope_err = (-4.5) - analysis.spectral_slope_db_oct  # positive = track too dark -> brighten; negative = too thin/bright -> warm
    auto_tilt = round(float(max(-3.6, min(3.6, slope_err * 0.75))), 2)
    tone_match_amt = 0.0 if voicing == "raw" else 0.65
    if voicing != "raw" and abs(auto_tilt) >= 0.6:
        direction = "opened up a dark balance" if auto_tilt > 0 else "warmed up a thin/bright balance"
        decisions.append(f"Auto Tone Match gently {direction} toward a natural studio curve.")

    # --- 3. Corrective + Voicing Parametric EQ ---
    bands = default_eq_bands()
    bands[0].freq = 75.0 if source_profile == "vocals" else (32.0 if md > 0.30 else 26.0)

    if voicing != "raw":
        bl = analysis.band_levels_db
        mid_ref = bl.get("mid", -30.0)
        low_mid_rel = bl.get("low_mid", mid_ref) - mid_ref
        pres_rel = bl.get("presence", mid_ref) - mid_ref
        air_rel = bl.get("air", mid_ref) - mid_ref

        if md > 0.25 or low_mid_rel > 4.5:
            cut = -min(2.8, 0.8 + md * 1.8)
            bands[3].gain = round(cut, 1)
            decisions.append("Cleaned up muddy low-mids and centered the sub-bass for tighter punch.")

        if pres_rel < -9.0:
            bands[6].gain = round(min(1.8, (-9.0 - pres_rel) * 0.22), 1)

        if voicing == "clear":
            bands[3].gain = round(bands[3].gain - 0.7, 1)
            bands[6].gain = round(bands[6].gain + 1.1, 1)
            bands[8].gain = round(bands[8].gain + 0.8, 1)
        elif voicing == "warm":
            bands[1].gain = round(bands[1].gain + 1.0, 1)
            bands[2].gain = round(bands[2].gain + 0.7, 1)
            bands[7].gain = round(bands[7].gain - 0.6, 1)
        elif voicing == "bright":
            bands[6].gain = round(bands[6].gain + 0.9, 1)
            bands[8].gain = round(bands[8].gain + 1.6, 1)
        elif voicing == "natural" and air_rel < -16.0:
            bands[8].gain = 0.8
        p.eq_enabled = True
    else:
        p.eq_enabled = False

    p.eq_bands = bands

    # --- 4. Realism Sculpting (Band-Targeted Punch, Sub Weight, Tone Match) ---
    attack_boost = round(min(0.38, tr * 0.42), 2) if (tr > 0.20 and voicing != "raw") else 0.0
    punch_band = "low" if source_profile == "electronic" else ("snare" if source_profile == "ai_music" else "full")
    sub_enh = round(0.18 if (source_profile in ("ai_music", "electronic") and voicing != "raw") else 0.0, 2)
    p.sculpt = SculptParams(
        attack=attack_boost,
        sustain=-0.04 if md > 0.45 else 0.0,
        punch_band=punch_band,
        sub_enhance=sub_enh,
        tone_match=tone_match_amt,
        tone_tilt_db=auto_tilt,
    )

    if attack_boost > 0.08:
        decisions.append("Restored crisp drum & instrument punch so the mix feels alive.")

    bass_mono = 140.0 if (analysis.sub_corr < 0.75 or md > 0.40) else (115.0 if source_profile != "vocals" else 150.0)
    if voicing == "raw":
        bass_mono = 120.0 if analysis.sub_corr < 0.65 else 0.0
    width = 1.0
    if voicing != "raw":
        if analysis.stereo_corr > 0.88 and source_profile != "vocals":
            width = 1.10
        elif analysis.stereo_corr < 0.25:
            width = 0.86
    p.stereo = StereoParams(width=width, bass_mono_freq=bass_mono)

    # --- 5. Macro Section Leveler + Multiband Glue + Tape/Tube Warmth + True-Peak Ceiling ---
    tgt_info = LOUDNESS_TARGETS.get(target, LOUDNESS_TARGETS["streaming"])
    tgt_lufs = tgt_info["lufs"]
    ceiling = float(tgt_info["ceiling"])

    if target == "preserve":
        drive_db = 0.0
        leveler_amt = 0.0 if voicing == "raw" else 0.25
        comp_amt = 0.12 if voicing != "raw" else 0.0
        sat_amt = 0.12 if voicing in ("warm", "natural") else 0.0
        dyn_enabled = (voicing != "raw") or (analysis.true_peak_dbtp > ceiling)
    else:
        diff_lufs = float(tgt_lufs) - analysis.integrated_lufs
        drive_db = round(float(max(-5.0, min(11.0, diff_lufs * 0.90))), 1)
        leveler_amt = 0.50 if target != "club" else 0.40
        comp_amt = 0.32 if target != "club" else 0.46
        sat_amt = 0.24 if voicing == "warm" else (0.16 if voicing != "raw" else 0.0)
        dyn_enabled = True
        decisions.append("Evened out quiet/loud song sections and set safe streaming volume with zero clipping.")

    sat_mode = "tube" if (voicing == "warm" or source_profile == "vocals") else ("tape" if sat_amt > 0 else "clean")
    p.dynamics = DynamicsParams(
        enabled=dyn_enabled,
        leveler_amount=leveler_amt,
        drive_db=drive_db,
        comp_amount=comp_amt,
        saturation=sat_amt,
        sat_mode=sat_mode,
        ceiling_db=ceiling,
    )

    if not decisions:
        decisions.append("Track already sounded clean — applied gentle studio polish.")

    return p, decisions
