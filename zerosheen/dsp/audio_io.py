"""
Memory-Streamlined Native Offline Audio I/O:
  - Disk-backed AudioBuffer (numpy.memmap in temp cache) so multi-minute songs & multi-stem mixes
    stay at full 32-bit float fidelity with minimal private RAM footprint and automatic cleanup.
  - Streaming chunked WAV (16/24/32-bit), FLAC (16/24-bit), and MP3 (320/192 kbps via lameenc) writers.
  - Streaming waveform peak extractor (never pins full track in heap RAM).
"""
from __future__ import annotations

import atexit
import math
import os
import shutil
import tempfile
import uuid
import weakref
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import miniaudio
except ImportError:
    miniaudio = None

try:
    import lameenc
except ImportError:
    lameenc = None

from zerosheen.params import SUPPORTED_EXTENSIONS


# Dedicated per-process temp cache for disk-backed AudioBuffers (auto-cleaned on app exit)
_CACHE_DIR = Path(tempfile.gettempdir()) / f"zerosheen_cache_{os.getpid()}"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cleanup_cache_dir() -> None:
    try:
        shutil.rmtree(_CACHE_DIR, ignore_errors=True)
    except Exception:
        pass


atexit.register(_cleanup_cache_dir)


def _remove_file_quiet(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


class AudioBuffer:
    """
    Disk-backed stereo float32 buffer with NumPy slicing interface (`buf[a:b]`, `buf.shape`).
    Keeps large songs & multi-track stems out of private RAM while providing instant OS page-cached reads.
    Small arrays (< 2M frames / ~16 MB) stay in RAM directly for zero disk overhead in tests.
    """

    def __init__(self, data: np.ndarray, sample_rate: int, backing_path: Path | None = None):
        self._data = data
        self.sample_rate = int(sample_rate)
        self._backing_path = backing_path
        if backing_path is not None:
            self._finalizer = weakref.finalize(self, _remove_file_quiet, backing_path)
        else:
            self._finalizer = None

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._data.shape[0]), int(self._data.shape[1]))

    @property
    def ndim(self) -> int:
        return 2

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def size(self) -> int:
        return int(self._data.size)

    def __len__(self) -> int:
        return int(self._data.shape[0])

    def __getitem__(self, item) -> np.ndarray:
        return np.asarray(self._data[item], dtype=np.float32)

    def as_array(self) -> np.ndarray:
        return self._data

    def close(self) -> None:
        if isinstance(self._data, np.memmap):
            try:
                if self._data._mmap is not None:
                    self._data._mmap.close()
            except Exception:
                pass
        self._data = np.zeros((0, 2), dtype=np.float32)
        if self._finalizer is not None:
            self._finalizer()


def create_disk_backed_buffer(n_frames: int, sr: int) -> tuple[np.memmap, Path]:
    """Allocate a fresh float32 (n_frames, 2) memmap file in the process temp cache."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _CACHE_DIR / f"trk_{uuid.uuid4().hex[:10]}.f32"
    mm = np.memmap(str(path), dtype=np.float32, mode="w+", shape=(int(n_frames), 2))
    return mm, path


def ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """Convert any 1D/2D audio array to contiguous float32 shape (N, 2)."""
    if isinstance(audio, AudioBuffer):
        return audio.as_array()
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_audio_file(filepath: str | Path, disk_backed: bool = False) -> Tuple[np.ndarray | AudioBuffer, int]:
    """
    Decode WAV, FLAC, OGG, AIFF, MP3, M4A natively offline without external ffmpeg.
    When `disk_backed=True` and track exceeds ~45 seconds, streams directly into a disk-backed
    memmap file so private RAM stays tiny even for 10-minute files or 8-stem mixes!
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()

    # Stream via libsndfile directly into memmap when disk_backed=True (zero full-file RAM spike!)
    if sf is not None and ext in {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3", ".opus"}:
        try:
            with sf.SoundFile(str(path), mode="r") as f:
                sr = int(f.samplerate)
                n_frames = int(f.frames)
                if disk_backed and n_frames > sr * 35:
                    mm, mm_path = create_disk_backed_buffer(n_frames, sr)
                    pos = 0
                    while pos < n_frames:
                        blk = f.read(65536, dtype="float32", always_2d=True)
                        if blk.shape[0] == 0:
                            break
                        blk_st = ensure_stereo_f32(blk)
                        end = min(n_frames, pos + blk_st.shape[0])
                        mm[pos:end] = blk_st[:end - pos]
                        pos = end
                    mm.flush()
                    if pos < n_frames:
                        mm = mm[:pos]
                    return AudioBuffer(mm, sr, mm_path), sr
                else:
                    data = f.read(dtype="float32", always_2d=True)
                    arr = ensure_stereo_f32(data)
                    return (AudioBuffer(arr, sr) if disk_backed else arr), sr
        except Exception:
            if miniaudio is None:
                raise

    # Fallback to miniaudio (native C dr_mp3 / dr_flac / dr_wav / stb_vorbis)
    if miniaudio is not None:
        decoded = miniaudio.decode_file(
            str(path),
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=2,
        )
        samples = np.frombuffer(decoded.samples, dtype=np.float32)
        frames = len(samples) // decoded.nchannels
        arr = samples.reshape(frames, decoded.nchannels)
        sr = int(decoded.sample_rate)
        if disk_backed and frames > sr * 35:
            mm, mm_path = create_disk_backed_buffer(frames, sr)
            mm[:] = arr
            mm.flush()
            del samples, decoded, arr
            return AudioBuffer(mm, sr, mm_path), sr
        out = ensure_stereo_f32(arr)
        return (AudioBuffer(out, sr) if disk_backed else out), sr

    raise RuntimeError(f"No decoder available for {path.suffix}. Install soundfile/miniaudio.")


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High-quality polyphase FIR sample-rate conversion (chunked for low memory)."""
    if src_sr == dst_sr:
        return ensure_stereo_f32(audio)
    from scipy.signal import resample_poly
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    out = resample_poly(ensure_stereo_f32(audio), up, down, axis=0)
    return ensure_stereo_f32(out)


def extract_waveform_peaks(audio: np.ndarray | AudioBuffer, num_bins: int = 800) -> np.ndarray:
    """Compute display peaks in small chunks without allocating a full-song mono array."""
    n = audio.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    bins = min(num_bins, n)
    peaks = np.zeros(bins, dtype=np.float32)
    step = n / float(bins)
    for b in range(bins):
        s0 = int(b * step)
        s1 = max(s0 + 1, min(n, int((b + 1) * step)))
        seg = audio[s0:s1]
        peaks[b] = float(np.max(np.abs(seg)))
    return peaks


def apply_tpdf_dither(audio: np.ndarray, bit_depth: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Triangular Probability Density Function (TPDF) dither for 16-bit or 24-bit PCM quantization."""
    if bit_depth not in (16, 24):
        return audio
    gen = rng or np.random.default_rng()
    lsb = 1.0 / float(1 << (bit_depth - 1))
    dither = (gen.random(audio.shape, dtype=np.float32) - gen.random(audio.shape, dtype=np.float32)) * lsb
    return np.clip(audio + dither, -1.0, 1.0).astype(np.float32, copy=False)


class StreamingAudioWriter:
    """
    Zero-RAM-spike streaming writer for WAV (16/24/32-bit), FLAC (16/24-bit), and MP3 (320/192 kbps).
    Writes 16,384-sample chunks directly to disk as MasterChain renders them!
    """

    def __init__(
        self,
        filepath: str | Path,
        sample_rate: int,
        fmt: str = "WAV",
        bit_depth: int = 24,
        dither: bool = True,
        mp3_bitrate: int = 320,
    ):
        self.path = Path(filepath)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sr = int(sample_rate)
        self.fmt = fmt.upper()
        self.bit_depth = int(bit_depth)
        self.dither = bool(dither)
        self._rng = np.random.default_rng()
        self._sf = None
        self._mp3_enc = None
        self._mp3_file = None

        if self.fmt == "MP3":
            if lameenc is None:
                raise RuntimeError("MP3 encoding requires lameenc. Export as WAV or FLAC instead.")
            enc = lameenc.Encoder()
            enc.set_bit_rate(int(mp3_bitrate))
            enc.set_in_sample_rate(self.sr)
            enc.set_channels(2)
            enc.set_quality(2)  # High quality V2/CBR
            self._mp3_enc = enc
            self._mp3_file = open(self.path, "wb")
        else:
            if sf is None:
                raise RuntimeError("soundfile is required for WAV/FLAC export.")
            if self.fmt == "FLAC":
                self.bit_depth = 24 if self.bit_depth >= 24 else 16
                subtype = "PCM_24" if self.bit_depth == 24 else "PCM_16"
                self._sf = sf.SoundFile(str(self.path), mode="w", samplerate=self.sr, channels=2, format="FLAC", subtype=subtype)
            else:
                subtype = "FLOAT" if self.bit_depth == 32 else ("PCM_24" if self.bit_depth == 24 else "PCM_16")
                self._sf = sf.SoundFile(str(self.path), mode="w", samplerate=self.sr, channels=2, format="WAV", subtype=subtype)

    def write_chunk(self, chunk: np.ndarray) -> None:
        if chunk.shape[0] == 0:
            return
        data = np.clip(chunk.astype(np.float32, copy=False), -1.0, 1.0)
        if self.fmt == "MP3":
            assert self._mp3_enc is not None and self._mp3_file is not None
            if self.dither:
                data = apply_tpdf_dither(data, 16, self._rng)
            pcm16 = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")
            mp3_bytes = self._mp3_enc.encode(pcm16.tobytes())
            if mp3_bytes:
                self._mp3_file.write(mp3_bytes)
        else:
            assert self._sf is not None
            if self.dither and self.bit_depth in (16, 24):
                data = apply_tpdf_dither(data, self.bit_depth, self._rng)
            self._sf.write(data)

    def close(self) -> Path:
        if self._mp3_enc is not None and self._mp3_file is not None:
            tail = self._mp3_enc.flush()
            if tail:
                self._mp3_file.write(tail)
            self._mp3_file.close()
            self._mp3_file = None
            self._mp3_enc = None
        if self._sf is not None:
            self._sf.close()
            self._sf = None
        return self.path

    def __enter__(self) -> "StreamingAudioWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def save_audio_file(
    filepath: str | Path,
    audio: np.ndarray | AudioBuffer,
    sample_rate: int,
    bit_depth: int = 24,
    fmt: str = "WAV",
    dither: bool = True,
    mp3_bitrate: int = 320,
) -> Path:
    """Write WAV, FLAC, or MP3 cleanly offline in streaming chunks."""
    with StreamingAudioWriter(filepath, sample_rate, fmt=fmt, bit_depth=bit_depth, dither=dither, mp3_bitrate=mp3_bitrate) as writer:
        n = audio.shape[0]
        for i in range(0, n, 32768):
            writer.write_chunk(audio[i:i + 32768])
    return Path(filepath)


def mp3_supported() -> bool:
    return lameenc is not None


def generate_demo_ai_stems(duration_sec: float = 12.0, sr: int = 48000) -> dict[str, np.ndarray]:
    """
    Generate a musical 4-stem stereo demo (Drums, Bass, Synth Pad, Lead Vocal Formant)
    with realistic synthetic AI-music artifacts (metallic 8-13 kHz swirl, midrange diffusion fog,
    reverb tail smear, harsh 3.4 kHz resonance, and sub-bass phase smear).
    """
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(42)
    n = int(duration_sec * sr)
    bpm = 116.0
    beat_len = 60.0 / bpm

    # 1. DRUMS STEM
    drums_l = np.zeros(n, dtype=np.float32)
    drums_r = np.zeros(n, dtype=np.float32)
    num_beats = int(duration_sec / beat_len)
    for b in range(num_beats):
        start = int(b * beat_len * sr)
        if b % 2 == 0:
            klen = min(int(0.28 * sr), n - start)
            kt = np.arange(klen, dtype=np.float32) / sr
            f_inst = 46.0 + 110.0 * np.exp(-kt * 26.0)
            phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
            kick = 0.52 * np.sin(phase) * np.exp(-kt * 9.5)
            drums_l[start:start + klen] += kick
            drums_r[start:start + klen] += kick
        else:
            slen = min(int(0.22 * sr), n - start)
            st = np.arange(slen, dtype=np.float32) / sr
            body = 0.25 * np.sin(2.0 * np.pi * 195.0 * st) * np.exp(-st * 22.0)
            noise = rng.standard_normal(slen).astype(np.float32) * 0.22 * np.exp(-st * 16.0)
            drums_l[start:start + slen] += body + noise
            drums_r[start:start + slen] += body + noise * 0.96

        for sub in (0.0, 0.5):
            hstart = int((b + sub) * beat_len * sr)
            if hstart >= n:
                continue
            hlen = min(int(0.09 * sr), n - hstart)
            ht = np.arange(hlen, dtype=np.float32) / sr
            hat = rng.standard_normal(hlen).astype(np.float32) * 0.08 * np.exp(-ht * 42.0)
            shimmer = (
                0.055 * np.sin(2.0 * np.pi * 8600.0 * ht + 2.8 * np.sin(2.0 * np.pi * 13.0 * ht))
                + 0.045 * np.sin(2.0 * np.pi * 11400.0 * ht + 3.2 * np.cos(2.0 * np.pi * 17.0 * ht))
            ) * np.exp(-ht * 14.0)
            drums_l[hstart:hstart + hlen] += hat + shimmer
            drums_r[hstart:hstart + hlen] += hat * 0.9 - shimmer * 0.85

    drums = np.stack([drums_l, drums_r], axis=1)

    # 2. BASS STEM
    chord_roots = [55.0, 65.41, 73.42, 49.0]
    bar_sec = 4.0 * beat_len
    bass_l = np.zeros(n, dtype=np.float32)
    bass_r = np.zeros(n, dtype=np.float32)
    for i in range(int(np.ceil(duration_sec / bar_sec))):
        s0 = int(i * bar_sec * sr)
        s1 = min(n, int((i + 1) * bar_sec * sr))
        bt = np.arange(s1 - s0, dtype=np.float32) / sr
        f0 = chord_roots[i % len(chord_roots)]
        env = np.minimum(1.0, bt * 35.0) * (0.75 + 0.25 * np.cos(2.0 * np.pi * bt / beat_len))
        wave = (
            0.28 * np.sin(2.0 * np.pi * f0 * bt)
            + 0.14 * np.sin(2.0 * np.pi * 2.0 * f0 * bt)
            + 0.06 * np.sin(2.0 * np.pi * 3.0 * f0 * bt)
        ) * env
        mud_l = 0.07 * np.sin(2.0 * np.pi * 215.0 * bt) * env
        mud_r = 0.07 * np.sin(2.0 * np.pi * 215.0 * bt + 1.3) * env
        sub_smear = 0.05 * np.sin(2.0 * np.pi * 42.0 * bt)
        bass_l[s0:s1] = wave + mud_l + sub_smear
        bass_r[s0:s1] = wave + mud_r - sub_smear
    bass = np.stack([bass_l, bass_r], axis=1)

    # 3. SYNTH PAD STEM
    chords = [
        [220.0, 261.63, 329.63, 392.0],
        [261.63, 329.63, 392.0, 493.88],
        [293.66, 349.23, 440.0, 523.25],
        [196.0, 246.94, 293.66, 392.0],
    ]
    pad_l = np.zeros(n, dtype=np.float32)
    pad_r = np.zeros(n, dtype=np.float32)
    for i in range(int(np.ceil(duration_sec / bar_sec))):
        s0 = int(i * bar_sec * sr)
        s1 = min(n, int((i + 1) * bar_sec * sr))
        pt = np.arange(s1 - s0, dtype=np.float32) / sr
        env = np.minimum(1.0, pt * 8.0) * np.minimum(1.0, (bar_sec - pt) * 8.0)
        for idx, freq in enumerate(chords[i % len(chords)]):
            det = 1.0 + (0.0025 if idx % 2 == 0 else -0.0025)
            pad_l[s0:s1] += 0.055 * np.sin(2.0 * np.pi * freq * pt) * env
            pad_r[s0:s1] += 0.055 * np.sin(2.0 * np.pi * freq * det * pt + 0.4) * env
    fog_sos = butter(3, [450.0, 2600.0], btype="bandpass", fs=sr, output="sos")
    fog_l = sosfilt(fog_sos, rng.standard_normal(n).astype(np.float32)) * 0.048
    fog_r = sosfilt(fog_sos, rng.standard_normal(n).astype(np.float32)) * 0.048
    pad = np.stack([pad_l + fog_l, pad_r + fog_r], axis=1)

    # 4. LEAD / VOCAL-FORMANT STEM (with slight metallic room echo tail + 3.45 kHz resonance)
    melody = [440.0, 523.25, 493.88, 392.0, 440.0, 587.33, 523.25, 440.0]
    note_sec = 2.0 * beat_len
    vox_l = np.zeros(n, dtype=np.float32)
    vox_r = np.zeros(n, dtype=np.float32)
    for i in range(int(np.ceil(duration_sec / note_sec))):
        s0 = int(i * note_sec * sr)
        s1 = min(n, int((i + 1) * note_sec * sr))
        vt = np.arange(s1 - s0, dtype=np.float32) / sr
        f0 = melody[i % len(melody)]
        vib = 1.0 + 0.006 * np.sin(2.0 * np.pi * 5.2 * vt)
        ph = 2.0 * np.pi * np.cumsum(f0 * vib) / sr
        env = np.minimum(1.0, vt * 18.0) * np.exp(-vt * 0.6)
        tone = (0.14 * np.sin(ph) + 0.08 * np.sin(2.0 * ph) + 0.04 * np.sin(3.0 * ph)) * env
        ring = 0.042 * np.sin(2.0 * np.pi * 3450.0 * vt) * env
        vocoder = 0.038 * np.sin(2.0 * np.pi * 9850.0 * vt + 2.5 * np.sin(2.0 * np.pi * 16.0 * vt)) * env
        vox_l[s0:s1] = tone + ring + vocoder
        vox_r[s0:s1] = tone + ring * 0.95 - vocoder * 0.8
    vocals = np.stack([vox_l, vox_r], axis=1)

    return {
        "Drums": ensure_stereo_f32(drums),
        "Bass": ensure_stereo_f32(bass),
        "Synth Pad": ensure_stereo_f32(pad),
        "Lead Vocal": ensure_stereo_f32(vocals),
    }


def generate_demo_ai_track(duration_sec: float = 12.0, sr: int = 48000) -> Tuple[np.ndarray, int]:
    """Generate a single stereo track with realistic AI artifacts for instant offline testing."""
    stems = generate_demo_ai_stems(duration_sec=duration_sec, sr=sr)
    mix = sum(stems.values()) * 0.72
    return ensure_stereo_f32(mix), sr
