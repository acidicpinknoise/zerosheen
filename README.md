# ZeroSheen

[![DSP Verification CI](https://github.com/acidicpinknoise/zerosheen/actions/workflows/ci.yml/badge.svg)](https://github.com/acidicpinknoise/zerosheen/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)

**100% offline, native desktop AI audio artifact cleaner, multi-track stem mixer, and mastering workstation.**

Built clean-room in Python + Qt 6 (`PySide6`) with C-accelerated NumPy/SciPy DSP and native Windows audio playback—zero browser overhead, zero cloud uploads, zero accounts, and zero giant multi-gigabyte model downloads.

![ZeroSheen — Easy Mode](docs/screenshots/easy-mode.png)

---

## Why ZeroSheen?

AI-generated tracks (Suno, Udio, diffusion models, or heavily compressed audio) often carry subtle artifacts—metallic 6–16 kHz cymbal/vocal shimmer, cloudy midrange haze, washed-out vocal room echo, stereo phase wobble, and uneven verse/chorus loudness. **ZeroSheen** cleans those artifacts surgically offline and restores natural studio realism.

### Easy Mode (Default)
Designed so anyone can fix a song in seconds with zero audio-engineering jargon:
- **1-Click Sound Styles:** *Natural & Real*, *Clear Vocals*, *Warm & Smooth*, *Radio Ready*, and *Fix Noise Only*.
- **4 Plain-English Sliders + Overall Strength:** *Fix AI Noise & Echo*, *Warmth & Realism*, *Bass ↔ Clarity*, *Volume & Evenness*, and global *Overall Strength* (Dry/Wet mix).
- **Instant Fair Listening:** Switch click-free between **Fixed**, **Original** (loudness-matched in real time), and **Hear Removed Noise** (solo *only* the metallic shimmer, haze, and echo being removed).
- **Fast Offline Saving:** Export straight to **MP3 (320 / 192 kbps)**, **WAV (16 / 24 / 32-bit)**, or **Lossless FLAC (16 / 24-bit)**.

### Pro Studio (1-Click Unlock)
Flip to **Pro Studio** in the top bar for full surgical control (widgets load lazily to save RAM):
- **75%-Overlap COLA STFT AI Cleanup Engine (`2048 Fast` / `4096 Surgical`):**
  - HF Metallic Shimmer / Cymbal Swirl Suppressor (`6–16 kHz`) with **Transient Protection**
  - Midrange Inter-Harmonic Spectral De-Fogger (`350 Hz – 3.5 kHz`)
  - Dynamic Narrowband Resonance Tamer (`1.5–9 kHz`)
  - **Vocal / AI Reverb Tail Tamer** (`250 Hz – 6.5 kHz` spectral dereverberation)
  - Cross-Spectral Vocoder Phase Stabilizer (`2–14 kHz`)
  - Split-Band De-Esser + **Clean Harmonic Air Re-Synthesizer (`>7.5 kHz`)**
  - **Per-Module Solo Band Listen** (`Shimmer`, `Haze/Fog`, `Reverb Tail`, `Low Mud`)
- **Interactive 8-Band Parametric EQ + Pre/Post Live FFT Spectrum + Coral Artifact Hotspots** + **Auto Tone Match (`-4.5 dB/oct` studio tilt)**.
- **Mastering, Leveler & Stereo:** **Macro Section Leveler**, **Band-Targeted Punch** (`Full / Low Kick / Snare / High`), Sub-Bass Warmth, M/S Stereo Width & Linkwitz-Riley Bass Mono, 4-Band Linkwitz-Riley Multiband Glue, 2x Oversampled Tape/Tube Saturation, 4x Oversampled ITU-R BS.1770-4 True-Peak Lookahead Limiter, Global Dry/Wet Mix, and Live LUFS / True-Peak / GR / Vectorscope meters.
- **Multi-Track Stem Mixer & Batch Folder Queue:** Mix separated stems with per-stem AI cleanup, 3-band EQ, pan, and mute/solo—or batch-clean an entire folder offline.

<details>
<summary>More Screenshots (Pro Studio &amp; Multi-Track Stem Mixer)</summary>

#### Pro Studio — AI Cleanup & Reverb Tail Tamer
![Pro Studio AI Cleanup](docs/screenshots/pro-cleanup.png)

#### Pro Studio — Mastering Dynamics, Macro Leveler & Band Punch
![Pro Studio Mastering](docs/screenshots/pro-mastering.png)

#### Pro Studio — Parametric EQ & Live Pre/Post Spectrum
![Pro Studio EQ & Spectrum](docs/screenshots/pro-eq.png)

#### Multi-Track Stem Mixer
![Multi-Track Stem Mixer](docs/screenshots/stem-mixer.png)

</details>

### Lightweight Footprint
Engineered to stay quiet and responsive on everyday laptops:
- **Fast Startup:** `~0.9 s` warm UI launch (Pro Studio widgets load lazily only when unlocked).
- **Zero Idle Burn:** UI telemetry timers stop completely when paused and the DSP thread sleeps event-driven (`~0%` idle CPU).
- **Low Active CPU & RAM:** `~7.3 ms` per `21.3 ms` real-time block (`~34%` of 1 CPU core), cached waveform rendering, and disk-backed streaming (`~109 MB` steady RSS / `259 MB` peak on full 3-minute 48 kHz tracks). Full 2x/4x oversampled saturation, air re-synthesis, and ITU-R BS.1770-4 True-Peak limiting engage automatically on offline export.

---

## Quick Start

### Option 1: Standalone Windows App (No Python Required)
1. Download **`ZeroSheen-v1.0.0-Windows-x64.zip`** from the [Latest Release](https://github.com/acidicpinknoise/zerosheen/releases/latest).
2. Extract the entire ZIP folder, then double-click **`ZeroSheen.exe`**.
   *(First launch may show a Windows SmartScreen notice because this is an unsigned open-source app — click **More info → Run anyway**.)*

### Option 2: Run From Source (Python 3.11 – 3.14)
```bash
git clone https://github.com/acidicpinknoise/zerosheen.git
cd zerosheen

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

On Windows, after setting up `.venv`, you can double-click **`Launch-ZeroSheen.vbs`** for a silent desktop launch (no console window) or **`Launch-ZeroSheen.bat`**.

### Build the Standalone Windows `.exe` & `.zip` Locally
```powershell
pip install -r requirements.txt pyinstaller
python packaging/build_windows.py
```
Outputs `dist/ZeroSheen/ZeroSheen.exe`, `dist/ZeroSheen-v1.0.0-Windows-x64.zip`, and its `.sha256` checksum.

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Play / Pause |
| `A` | Toggle **Fixed** vs. **Original** (loudness-matched) |
| `D` | Toggle **Hear Removed Noise** (sample-exact Δ Delta Listen) |
| `L` | Toggle Loop Region (click-drag on waveform to loop a section) |

---

## Running the Automated DSP Verification Suite

```bash
# Windows PowerShell:
$env:PYTHONPATH = "."
python tests/test_dsp_suite.py
```

Tests verify:
- 75%-overlap COLA reconstruction unity (`< -130 dB` error) & sample-exact Δ Delta identity
- HF shimmer suppression (`-18.7 dB`) with clean tone transparency (`0.00 dB` drift) and transient preservation
- Reverb Tail Tamer, Macro Section Leveler, Global Dry/Wet Mix, and Per-Module Solo
- ITU-R BS.1770-4 LUFS calibration (`±0.05 LU` @ 44.1 & 48 kHz) and 4x True-Peak ceiling compliance
- Rapid live slider-sweep stability (`0 NaNs`, `0 underruns`, `< 0.1 ms` audio callback)
- 3-minute streaming disk-backed WAV/FLAC/MP3 export & memory footprint

---

## License

Released under the **MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
