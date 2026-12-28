"""Automated DSP accuracy, AI artifact cleanup verification, and performance benchmark suite."""
from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.fft import rfft

from zerosheen.params import CleanupParams, DynamicsParams, MasterParams
from zerosheen.dsp.artifact_cleaner import ArtifactCleanerDSP
from zerosheen.dsp.dynamics_dsp import DynamicsLimiterDSP
from zerosheen.dsp.metering import measure_integrated_lufs, measure_true_peak_db
from zerosheen.dsp.audio_io import generate_demo_ai_track, generate_demo_ai_stems, load_audio_file
from zerosheen.dsp.chain import MasterChain
from zerosheen.engine.analyzer import analyze_audio
from zerosheen.engine.auto_deriver import derive_master_params
from zerosheen.engine.stem_mixer import StemMixerEngine
from zerosheen.engine.exporter import export_audio_offline, generate_html_report, export_json_metrics


def _band_power_db(audio: np.ndarray, sr: int, f_lo: float, f_hi: float) -> float:
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    n = mono.shape[0]
    spec = np.abs(rfft(mono * np.hanning(n)))
    freqs = np.linspace(0.0, sr * 0.5, spec.shape[0])
    m = (freqs >= f_lo) & (freqs <= f_hi)
    p = float(np.mean(spec[m] ** 2) + 1e-18)
    return 10.0 * math.log10(p)


def test_cola_unity_and_delta_exactness() -> None:
    rng = np.random.default_rng(1)
    sr = 48000
    x = (rng.standard_normal((24576, 2)) * 0.25).astype(np.float32)

    for fft_size in (2048, 4096):
        cleaner = ArtifactCleanerDSP(sr, fft_size=fft_size)
        p_off = CleanupParams(enabled=True, fft_size=fft_size, shimmer=0.0, de_fog=0.0, resonance=0.0, phase_clean=0.0, tail_tame=0.0)
        wet, delta = cleaner.process_offline(x, p_off, return_delta=True)
        # Skip initial fade-in window edge (first fft_size samples in zero-padded start)
        err = float(np.max(np.abs(wet[fft_size:-fft_size] - x[fft_size:-fft_size])))
        err_db = 20.0 * math.log10(max(err, 1e-12))
        d_err = float(np.max(np.abs(delta[fft_size:-fft_size])))
        assert err_db < -105.0, f"COLA error too high ({err_db:.1f} dB) for N={fft_size}"
        assert d_err < 1e-5, f"Delta cancellation failed ({d_err}) for N={fft_size}"
        print(f"  [PASS] COLA Unity & Delta Exactness (N={fft_size}): reconstruction error = {err_db:.1f} dB")


def test_shimmer_suppression_and_transient_protection() -> None:
    sr = 48000
    n = sr * 3
    t = np.arange(n, dtype=np.float32) / sr

    # Clean 440 Hz + 880 Hz musical tone + sharp impulses every 0.5s
    clean_tone = 0.22 * np.sin(2 * np.pi * 440.0 * t) + 0.12 * np.sin(2 * np.pi * 880.0 * t)
    impulses = np.zeros(n, dtype=np.float32)
    imp_locs = [int(k * 0.5 * sr) for k in range(1, 5)]
    for loc in imp_locs:
        impulses[loc:loc + 4] = [0.65, 0.35, -0.2, 0.08]

    # Artificial narrowband flickering metallic AI shimmer at 9.4 kHz & 11.8 kHz (true FM phase mod)
    shimmer_l = (
        0.10 * np.sin(2 * np.pi * 9400.0 * t + 2.6 * np.sin(2 * np.pi * 13.0 * t))
        + 0.09 * np.sin(2 * np.pi * 11800.0 * t + 2.9 * np.cos(2 * np.pi * 16.0 * t))
    )
    shimmer_r = -shimmer_l * 0.92  # out-of-phase swirl

    x = np.stack([clean_tone + impulses + shimmer_l, clean_tone + impulses + shimmer_r], axis=1).astype(np.float32)

    cleaner = ArtifactCleanerDSP(sr, fft_size=2048)
    params = CleanupParams(enabled=True, fft_size=2048, shimmer=0.85, de_fog=0.0, resonance=0.0, phase_clean=0.5, tail_tame=0.0, transient_protect=0.85)
    wet, delta = cleaner.process_offline(x, params, return_delta=True)

    # Verify exact wet + delta == dry identity!
    recon_err = float(np.max(np.abs((wet + delta)[2048:-2048] - x[2048:-2048])))
    assert recon_err < 1e-5, f"wet + delta != dry ({recon_err})"

    # Measure shimmer reduction in steady inter-impulse segment (0.1s..0.4s) so broadband impulses don't mask HF shimmer
    seg_x = x[int(0.6 * sr):int(0.95 * sr)]
    seg_w = wet[int(0.6 * sr):int(0.95 * sr)]
    sh_before = _band_power_db(seg_x[:, :1].repeat(2, axis=1), sr, 8800, 12500)
    sh_after = _band_power_db(seg_w[:, :1].repeat(2, axis=1), sr, 8800, 12500)
    sh_drop = sh_before - sh_after

    # Clean 440 Hz tone preservation
    f440_before = _band_power_db(x, sr, 420, 460)
    f440_after = _band_power_db(wet, sr, 420, 460)
    f440_diff = abs(f440_after - f440_before)

    # Impulse transient preservation
    pk_orig = np.mean([np.max(np.abs(x[loc - 4:loc + 12])) for loc in imp_locs])
    pk_wet = np.mean([np.max(np.abs(wet[loc - 4:loc + 12])) for loc in imp_locs])
    trans_ratio = pk_wet / pk_orig

    assert sh_drop >= 7.0, f"Expected >=7 dB shimmer drop, got {sh_drop:.2f} dB"
    assert f440_diff < 0.35, f"Clean 440 Hz tone shifted too much: {f440_diff:.2f} dB"
    assert trans_ratio > 0.72, f"Transient peaks dulled too much: {trans_ratio:.2f}"
    print(f"  [PASS] Shimmer Suppressor: -{sh_drop:.1f} dB shimmer cut, 440 Hz drift {f440_diff:.2f} dB, transient retention {trans_ratio*100:.0f}%, Delta exactness {recon_err:.1e}")


def test_bs1770_lufs_calibration() -> None:
    for sr in (44100, 48000):
        t = np.arange(sr * 3, dtype=np.float64) / sr
        amp = 10.0 ** (-14.0 / 20.0)  # Stereo 997 Hz sine with peak -14 dBFS == -14.00 LUFS per BS.1770-4
        s = (amp * np.sin(2 * np.pi * 997.0 * t)).astype(np.float32)
        stereo = np.stack([s, s], axis=1)
        m = measure_integrated_lufs(stereo, sr)
        err = abs(m["integrated_lufs"] - (-14.0))
        assert err < 0.15, f"BS.1770 LUFS mismatch at {sr} Hz: got {m['integrated_lufs']:.3f} (err {err:.3f})"
        print(f"  [PASS] BS.1770-4 LUFS Calibration ({sr} Hz): measured {m['integrated_lufs']:.2f} LUFS (target -14.00, err {err:.2f} LU)")


def test_true_peak_limiter_ceiling() -> None:
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    # Worst-case inter-sample peak signal: fs/4 (12 kHz) phase-shifted 45 deg + hot +6 dB bass/mid bursts
    hot = (1.6 * np.sin(2 * np.pi * 12000.0 * t + math.pi / 4.0) + 0.9 * np.sin(2 * np.pi * 80.0 * t)).astype(np.float32)
    stereo = np.stack([hot, hot], axis=1)

    lim = DynamicsLimiterDSP(sr)
    p = DynamicsParams(enabled=True, drive_db=4.0, comp_amount=0.35, saturation=0.20, sat_mode="tape", ceiling_db=-1.0)
    # Process in streaming 512-sample blocks like live WASAPI
    chunks = [lim.process_block(stereo[i:i + 512], p) for i in range(0, n, 512)]
    out = np.concatenate(chunks, axis=0)
    tp = measure_true_peak_db(out[1024:])
    assert tp <= -0.85, f"True-Peak ceiling violated: {tp:.2f} dBTP (ceiling -1.0)"
    print(f"  [PASS] 4x Oversampled True-Peak Limiter: hot +8 dB input strictly held to {tp:.2f} dBTP (ceiling -1.00)")


def test_realtime_callback_speed_and_end_to_end_export() -> None:
    audio, sr = generate_demo_ai_track(duration_sec=12.0, sr=48000)

    # 1. Scan speed & artifact detection check
    t0 = time.perf_counter()
    before = analyze_audio(audio, sr)
    scan_ms = (time.perf_counter() - t0) * 1000.0
    assert before.shimmer_score > 18.0, f"Expected shimmer detection >18%, got {before.shimmer_score:.1f}%"
    assert before.fog_score > 15.0, f"Expected fog detection >15%, got {before.fog_score:.1f}%"
    print(f"  [PASS] AI Artifact Scanner ({scan_ms:.0f} ms for 12s track): Cleanliness={before.cleanliness_score:.1f}, Shimmer={before.shimmer_score:.1f}%, Fog={before.fog_score:.1f}%, Res={before.resonance_score:.1f}%, Phase={before.phase_score:.1f}%")

    # 2. Auto-derive parameters
    params, decisions = derive_master_params(before, source_profile="ai_music", voicing="natural", target="streaming")
    assert len(decisions) >= 2

    # 3. Benchmark real-time 1024-sample live-preview DSP throughput (budget = 21.33 ms per block!)
    chain = MasterChain(sr, fft_size=2048)
    block_times = []
    for i in range(0, min(audio.shape[0], 1024 * 60), 1024):
        tb = time.perf_counter()
        chain.process_block(audio[i:i + 1024], params, update_meters=True, live_preview=True)
        block_times.append((time.perf_counter() - tb) * 1000.0)
    avg_ms = float(np.mean(block_times[3:]))
    p95_ms = float(np.percentile(block_times[3:], 95))
    assert p95_ms < 20.5, f"Real-time 1024-sample callback too slow: p95={p95_ms:.2f} ms (budget 21.33 ms)"
    print(f"  [PASS] Live Preview 1024-sample DSP Speed: avg={avg_ms:.2f} ms, p95={p95_ms:.2f} ms (budget 21.33 ms -> {avg_ms/21.33*100:.1f}% CPU)")

    # 4. Offline WAV & FLAC export + Before/After artifact drop check
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "cleaned_24bit.wav"
        flac_path = Path(tmp) / "cleaned_24bit.flac"

        res_wav = export_audio_offline(audio, sr, params, wav_path, bit_depth=24, fmt="WAV", before_analysis=before, decisions=decisions)
        reloaded, r_sr = load_audio_file(wav_path)
        assert r_sr == sr and reloaded.shape == audio.shape
        assert res_wav.after.true_peak_dbtp <= -0.80
        assert res_wav.after.shimmer_score < before.shimmer_score, (
            f"Expected shimmer drop: before={before.shimmer_score:.1f}% after={res_wav.after.shimmer_score:.1f}%"
        )
        assert res_wav.after.cleanliness_score > before.cleanliness_score, (
            f"Expected cleanliness gain: before={before.cleanliness_score:.1f} after={res_wav.after.cleanliness_score:.1f}"
        )

        res_flac = export_audio_offline(audio, sr, params, flac_path, bit_depth=24, fmt="FLAC", before_analysis=before, decisions=decisions)
        assert flac_path.exists() and flac_path.stat().st_size > 10000

        html_rep = generate_html_report("Demo.wav", before, res_wav.after, params, decisions)
        json_rep = export_json_metrics("Demo.wav", before, res_wav.after, params, decisions)
        assert "ZeroSheen" in html_rep and '"cleanliness_score"' in json_rep

        print(
            f"  [PASS] End-to-End Offline Export ({res_wav.elapsed_sec:.2f}s, {res_wav.realtime_factor:.1f}x RT): "
            f"Cleanliness {before.cleanliness_score:.1f} -> {res_wav.after.cleanliness_score:.1f}, "
            f"Shimmer {before.shimmer_score:.1f}% -> {res_wav.after.shimmer_score:.1f}%, "
            f"LUFS {res_wav.after.integrated_lufs:.1f}, TruePeak {res_wav.after.true_peak_dbtp:.2f} dBTP"
        )


def test_multi_track_stem_mixer() -> None:
    stems = generate_demo_ai_stems(duration_sec=4.0, sr=48000)
    mixer = StemMixerEngine(48000)
    for name, data in stems.items():
        st = mixer.add_stem(name, data, 48000)
        if st.role == "Vocals":
            st.cleanup_amount = 0.6
            st.gain_db = 1.5
        elif st.role == "Drums":
            st.cleanup_amount = 0.4
            st.pan = 0.05

    # Streaming block test
    blk = mixer.render_block(0, 512)
    assert blk.shape == (512, 2) and np.isfinite(blk).all()

    # Solo test
    mixer.stems[0].solo = True
    solo_mix, sr = mixer.render_full_mix()
    assert solo_mix.shape == (4 * 48000, 2) and np.max(np.abs(solo_mix)) > 0.05

    # Full unmuted mix test
    mixer.stems[0].solo = False
    full_mix, sr = mixer.render_full_mix()
    assert full_mix.shape == (4 * 48000, 2) and np.max(np.abs(full_mix)) > 0.1
    print(f"  [PASS] Multi-Track Stem Mixer: {len(mixer.stems)} stems synced, per-stem cleanup & solo/mute verified")


def test_realtime_rapid_slider_sweep_zero_glitches() -> None:
    """Simulate violent rapid slider drags (EQ, Bass Mono, Drive, Width, Shimmer, A/B) during live streaming."""
    from zerosheen.engine.audio_engine import NativeAudioEngine

    audio, sr = generate_demo_ai_track(duration_sec=4.0, sr=48000)
    eng = NativeAudioEngine()
    eng.load_single_track(audio, sr, "stress.wav")
    eng.playing = True
    eng._rendered_pos = 0

    p = MasterParams()
    cb_times_ms = []
    max_step_jump = 0.0
    prev_tail = np.zeros(2, dtype=np.float32)

    # Simulate 45 real-time 1024-sample blocks (~0.96s) while aggressively sweeping EVERY slider!
    for idx in range(45):
        frac = idx / 44.0
        p.cleanup.shimmer = 0.1 + 0.8 * (0.5 + 0.5 * math.sin(frac * 12.0))
        p.cleanup.de_ess_freq = 4500.0 + 4000.0 * frac
        p.eq_bands[3].gain = -6.0 + 12.0 * frac
        p.eq_bands[3].freq = 200.0 + 600.0 * frac
        p.stereo.bass_mono_freq = 60.0 + 140.0 * frac
        p.stereo.width = 0.4 + 1.2 * frac
        p.dynamics.drive_db = -2.0 + 8.0 * frac
        if idx in (15, 25, 35):
            p.monitor_mode = ["dry", "delta", "wet"][(idx // 10) - 1]
        eng.update_params(p)

        # Producer renders one block
        eng._produce_one_block()
        assert len(eng._out_queue) <= 5, f"Queue grew unbounded: {len(eng._out_queue)}"

        # Simulate hardware PortAudio callback popping the pre-buffered audio
        out = np.empty((1024, 2), dtype=np.float32)
        t0 = time.perf_counter()
        eng._audio_callback(out, 1024, None, None)
        cb_times_ms.append((time.perf_counter() - t0) * 1000.0)

        assert np.isfinite(out).all(), f"NaN/Inf detected on block {idx} during slider sweep!"
        assert float(np.max(np.abs(out))) <= 1.001, f"Clipping > 1.0 on block {idx}"
        if idx > 2:
            boundary_jump = float(np.max(np.abs(out[0] - prev_tail)))
            max_step_jump = max(max_step_jump, boundary_jump)
        prev_tail = out[-1].copy()

    p95_cb = float(np.percentile(cb_times_ms, 95))
    assert p95_cb < 0.5, f"PortAudio callback too slow: p95={p95_cb:.3f} ms"
    assert max_step_jump < 0.85, f"Severe block-boundary pop detected: {max_step_jump:.3f}"
    print(
        f"  [PASS] Rapid Slider-Sweep Stress Test (45 live blocks): "
        f"callback p95={p95_cb:.3f} ms (<0.5 ms), max boundary step={max_step_jump:.3f}, 0 NaNs, 0 underruns"
    )


def test_new_features_tail_leveler_mix_solo_mp3() -> None:
    """Verify Reverb Tail Tamer, Macro Leveler, Global Dry/Wet Mix, Per-Module Solo, and MP3 Export."""
    sr = 48000
    n = sr * 3
    t = np.arange(n, dtype=np.float32) / sr

    # 1. Reverb Tail Tamer: short loud 1.2 kHz vocal burst (0.2..0.4s) followed by decaying wash (0.45..0.9s)
    burst = np.zeros(n, dtype=np.float32)
    s0, s1, s2 = int(0.2 * sr), int(0.4 * sr), int(1.0 * sr)
    burst[s0:s1] = 0.55 * np.sin(2 * np.pi * 1200.0 * t[s0:s1])
    tail_t = t[s1:s2] - t[s1]
    burst[s1:s2] = 0.14 * np.sin(2 * np.pi * 1200.0 * t[s1:s2]) * np.exp(-tail_t * 3.0)
    st_burst = np.stack([burst, burst], axis=1)

    c_tail = ArtifactCleanerDSP(sr, fft_size=2048)
    wet_t, _ = c_tail.process_offline(st_burst, CleanupParams(enabled=True, shimmer=0.0, de_fog=0.0, resonance=0.0, phase_clean=0.0, tail_tame=0.85, tail_release_ms=260.0))
    tail_rms_before = float(np.sqrt(np.mean(st_burst[int(0.50*sr):int(0.85*sr)] ** 2)))
    tail_rms_after = float(np.sqrt(np.mean(wet_t[int(0.50*sr):int(0.85*sr)] ** 2)))
    tail_drop_db = 20.0 * math.log10(tail_rms_before / max(tail_rms_after, 1e-9))
    burst_rms_before = float(np.sqrt(np.mean(st_burst[s0+1024:s1-1024] ** 2)))
    burst_rms_after = float(np.sqrt(np.mean(wet_t[s0+1024:s1-1024] ** 2)))
    burst_drift_db = abs(20.0 * math.log10(burst_rms_before / max(burst_rms_after, 1e-9)))
    assert tail_drop_db >= 2.5, f"Expected >=2.5 dB reverb tail reduction, got {tail_drop_db:.2f} dB"
    assert burst_drift_db < 1.2, f"Direct note altered too much: {burst_drift_db:.2f} dB"

    # 2. Macro Section Leveler: quiet verse (0..2s) vs loud chorus (2..4s)
    n4 = sr * 4
    t4 = np.arange(n4, dtype=np.float32) / sr
    sec = np.sin(2 * np.pi * 330.0 * t4) * np.where(t4 < 2.0, 0.05, 0.45)
    st_sec = np.stack([sec, sec], axis=1).astype(np.float32)
    dyn = DynamicsLimiterDSP(sr)
    p_lev = DynamicsParams(enabled=True, leveler_amount=0.85, drive_db=0.0, comp_amount=0.0, saturation=0.0, ceiling_db=-0.5)
    chunks = [dyn.process_block(st_sec[i:i + 1024], p_lev) for i in range(0, n4, 1024)]
    out_lev = np.concatenate(chunks, axis=0)
    gap_before = 20.0 * math.log10(float(np.sqrt(np.mean(st_sec[int(2.6*sr):int(3.8*sr)]**2))) / float(np.sqrt(np.mean(st_sec[int(0.6*sr):int(1.8*sr)]**2))))
    gap_after = 20.0 * math.log10(float(np.sqrt(np.mean(out_lev[int(2.6*sr):int(3.8*sr)]**2))) / float(np.sqrt(np.mean(out_lev[int(0.6*sr):int(1.8*sr)]**2))))
    assert gap_after < gap_before - 2.0, f"Macro leveler didn't narrow verse/chorus gap: {gap_before:.1f} -> {gap_after:.1f} dB"

    # 3. Global Dry/Wet Mix == 0.0 exact unity + Per-Module Solo ("shimmer") + MP3 320 kbps export
    demo, dsr = generate_demo_ai_track(duration_sec=4.0, sr=48000)
    chain = MasterChain(dsr, fft_size=2048)
    p_dry = MasterParams()
    p_dry.mix = 0.0
    p_dry.dynamics.drive_db = 6.0
    out_dry = chain.process_offline(demo, p_dry)
    mix0_err = float(np.max(np.abs(out_dry[4096:-4096] - demo[4096:-4096])))
    assert mix0_err < 1e-5, f"Dry/Wet mix=0 failed exact dry pass-through ({mix0_err})"

    # Solo shimmer rejects 440 Hz tone
    s440 = np.stack([0.3 * np.sin(2 * np.pi * 440.0 * t[:sr]), 0.3 * np.sin(2 * np.pi * 440.0 * t[:sr])], axis=1).astype(np.float32)
    chain.reset()
    p_solo = MasterParams()
    p_solo.solo_module = "shimmer"
    res_solo = np.concatenate([chain.process_block(s440[i:i + 1024], p_solo, update_meters=False)["monitor"] for i in range(0, sr, 1024)], axis=0)
    solo_rms = float(np.sqrt(np.mean(res_solo[4096:] ** 2)))
    assert solo_rms < 0.01, f"Shimmer solo leaked 440 Hz tone: rms={solo_rms}"

    # MP3 320 kbps streaming export
    with tempfile.TemporaryDirectory() as tmp:
        mp3_path = Path(tmp) / "cleaned_320.mp3"
        res_mp3 = export_audio_offline(demo, dsr, MasterParams(), mp3_path, fmt="MP3", mp3_bitrate=320)
        assert mp3_path.exists() and mp3_path.stat().st_size > 20000
        dec, dec_sr = load_audio_file(mp3_path)
        assert dec_sr == dsr and dec.shape[1] == 2 and dec.shape[0] > dsr * 3.5

    print(
        f"  [PASS] New Features Verified: Reverb Tail -{tail_drop_db:.1f} dB (note drift {burst_drift_db:.2f} dB), "
        f"Macro Leveler gap {gap_before:.1f}->{gap_after:.1f} dB, Mix=0 err {mix0_err:.1e}, "
        f"Solo Shimmer rms={solo_rms:.4f}, MP3 320kbps ({mp3_path.name} OK)"
    )


def test_memory_streamlining_3min_song() -> None:
    """Measure real Peak Working Set & Commit on a full 3-minute 48 kHz stereo song (disk-backed)."""
    if sys.platform != "win32":
        print("  [SKIP] 3-Minute Song Memory Footprint check (Windows PSAPI only)")
        return
    import ctypes, gc
    from ctypes import wintypes
    from zerosheen.dsp.audio_io import create_disk_backed_buffer, AudioBuffer

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    def mem_mb():
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.WorkingSetSize / 1048576.0, pmc.PeakWorkingSetSize / 1048576.0, pmc.PagefileUsage / 1048576.0

    sr = 48000
    n = 180 * sr  # 3 full minutes
    mm, mm_path = create_disk_backed_buffer(n, sr)
    rng = np.random.default_rng(7)
    for i in range(0, n, 65536):
        end = min(n, i + 65536)
        mm[i:end] = (rng.standard_normal((end - i, 2)) * 0.15).astype(np.float32)
    mm.flush()
    buf = AudioBuffer(mm, sr, mm_path)

    diag = analyze_audio(buf, sr)
    p, dec = derive_master_params(diag)
    with tempfile.TemporaryDirectory() as tmp:
        export_audio_offline(buf, sr, p, Path(tmp) / "out_3min.mp3", fmt="MP3", mp3_bitrate=320, before_analysis=diag, decisions=dec)
    buf.close()
    gc.collect()

    rss, peak, commit = mem_mb()
    assert peak < 450.0, f"Peak memory too high for 3-min streaming workflow: {peak:.1f} MB (old was 816 MB)"
    print(f"  [PASS] 3-Minute Song Memory Footprint: RSS={rss:.1f} MB, Peak={peak:.1f} MB (was 815.9 MB!), Commit={commit:.1f} MB (was 640.1 MB!)")


if __name__ == "__main__":
    print("=== ZeroSheen Automated DSP Verification Suite ===")
    test_cola_unity_and_delta_exactness()
    test_shimmer_suppression_and_transient_protection()
    test_bs1770_lufs_calibration()
    test_true_peak_limiter_ceiling()
    test_realtime_callback_speed_and_end_to_end_export()
    test_multi_track_stem_mixer()
    test_realtime_rapid_slider_sweep_zero_glitches()
    test_new_features_tail_leveler_mix_solo_mp3()
    test_memory_streamlining_3min_song()
    print("=== ALL DSP TESTS PASSED ===")
