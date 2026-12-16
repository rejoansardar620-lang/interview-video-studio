"""
AGENT 06 — Broadcast-Grade Audio Mastering & Sound Design Module (V3.0 Studio)

Target specifications:
- Integrated Loudness : -14.0 LUFS (+/- 0.5 LU)
- True Peak           : <= -1.0 dBTP (two-pass loudnorm target TP=-1.2 dBTP)
- Loudness Range (LRA): ~7.0 LU
- Sample Rate / Ch    : 48,000 Hz Stereo (float32 internal DSP)
- Delivery Codecs     : 320 kbps AAC-LC (.m4a/.aac) or 48 kHz PCM WAV (.wav)

Designed for low-memory execution (2 CPU cores, 7.8 GB RAM) using chunked
float32 NumPy/SciPy synthesis and two-pass FFmpeg EBU R128 loudnorm.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

SAMPLE_RATE = 48_000
CHANNELS = 2
TARGET_I = -14.0
TARGET_TP = -1.2
TARGET_LRA = 7.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class VoiceProfile:
    """EQ & dynamics parameters tuned per narrator/speaker stem."""
    name: str
    hpf_hz: float = 80.0
    presence_hz: float = 3200.0
    presence_gain_db: float = 1.5
    presence_q: float = 1.1
    warmth_hz: float = 200.0
    warmth_gain_db: float = 0.0
    warmth_q: float = 1.0
    deess_hz: float = 6800.0
    deess_gain_db: float = -1.2
    comp_threshold_db: float = -20.0
    comp_ratio: float = 2.4
    comp_knee_db: float = 6.0
    comp_attack_ms: float = 12.0
    comp_release_ms: float = 130.0
    target_rms_dbfs: float = -18.5


VOICE_PROFILES: Dict[str, VoiceProfile] = {
    "puck": VoiceProfile(
        name="puck",
        hpf_hz=80.0,
        presence_hz=3000.0,
        presence_gain_db=1.6,
        presence_q=1.1,
        warmth_hz=185.0,
        warmth_gain_db=-0.8,  # gently tame chest muddiness
        warmth_q=1.0,
        deess_hz=6500.0,
        deess_gain_db=-1.0,
        comp_threshold_db=-20.0,
        comp_ratio=2.5,
        comp_knee_db=6.0,
        comp_attack_ms=10.0,
        comp_release_ms=120.0,
        target_rms_dbfs=-18.0,
    ),
    "kore": VoiceProfile(
        name="kore",
        hpf_hz=85.0,
        presence_hz=3400.0,
        presence_gain_db=1.3,
        presence_q=1.2,
        warmth_hz=230.0,
        warmth_gain_db=0.8,   # subtle body warmth for clear female voice
        warmth_q=1.0,
        deess_hz=7200.0,
        deess_gain_db=-1.5,
        comp_threshold_db=-20.5,
        comp_ratio=2.3,
        comp_knee_db=6.0,
        comp_attack_ms=12.0,
        comp_release_ms=130.0,
        target_rms_dbfs=-18.0,
    ),
    "default": VoiceProfile(name="default"),
}


@dataclass
class LoudnessReport:
    """EBU R128 + silence + astats verification results."""
    path: str
    integrated_lufs: float
    true_peak_dbtp: float
    lra_lu: float
    threshold_lufs: float
    target_offset: float
    rms_dbfs: Optional[float] = None
    peak_dbfs: Optional[float] = None
    noise_floor_dbfs: Optional[str] = None
    silence_count: int = 0
    silence_total_sec: float = 0.0
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    bit_rate: Optional[int] = None
    codec_name: Optional[str] = None
    duration_sec: Optional[float] = None

    @property
    def passes_spec(self) -> bool:
        return (
            abs(self.integrated_lufs - TARGET_I) <= 0.5
            and self.true_peak_dbtp <= -1.0
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "integrated_lufs": self.integrated_lufs,
            "true_peak_dbtp": self.true_peak_dbtp,
            "lra_lu": self.lra_lu,
            "threshold_lufs": self.threshold_lufs,
            "target_offset": self.target_offset,
            "rms_dbfs": self.rms_dbfs,
            "peak_dbfs": self.peak_dbfs,
            "noise_floor_dbfs": self.noise_floor_dbfs,
            "silence_count": self.silence_count,
            "silence_total_sec": round(self.silence_total_sec, 3),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_rate": self.bit_rate,
            "codec_name": self.codec_name,
            "duration_sec": round(self.duration_sec, 3) if self.duration_sec is not None else None,
            "passes_spec": self.passes_spec,
        }


# ---------------------------------------------------------------------------
# Low-level DSP helpers (float32, memory-safe)
# ---------------------------------------------------------------------------

def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(lin: float, floor_db: float = -120.0) -> float:
    if lin <= 0.0:
        return floor_db
    return max(floor_db, float(20.0 * math.log10(lin)))


def _peaking_eq_sos(freq_hz: float, gain_db: float, q: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """RBJ Audio EQ Cookbook peaking filter returned as a 1x6 SOS array."""
    if abs(gain_db) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _high_shelf_sos(freq_hz: float, gain_db: float, slope: float = 0.7, sr: int = SAMPLE_RATE) -> np.ndarray:
    """RBJ high-shelf filter returned as a 1x6 SOS array."""
    if abs(gain_db) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha

    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def highpass_filter(stereo: np.ndarray, cutoff_hz: float = 80.0, order: int = 4, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter on (N, 2) float32 stereo audio."""
    sos = butter(order, cutoff_hz / (sr * 0.5), btype="highpass", output="sos")
    out = np.empty_like(stereo, dtype=np.float32)
    for ch in range(stereo.shape[1]):
        out[:, ch] = sosfiltfilt(sos, stereo[:, ch]).astype(np.float32)
    return out


def soft_knee_compress(
    stereo: np.ndarray,
    threshold_db: float = -20.0,
    ratio: float = 2.4,
    knee_db: float = 6.0,
    attack_ms: float = 12.0,
    release_ms: float = 130.0,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Smooth linked-stereo RMS-envelope soft-knee compressor.
    Computes envelope on 5 ms frames (fast, vectorized, very low RAM).
    """
    n_samples = stereo.shape[0]
    if n_samples == 0:
        return stereo.copy()

    hop = max(1, int(0.005 * sr))  # 5 ms control frame
    n_frames = (n_samples + hop - 1) // hop
    pad = n_frames * hop - n_samples

    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    if pad > 0:
        mono = np.pad(mono, (0, pad), mode="constant")
    frames = mono.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)
    level_db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    # One-pole attack/release smoothing on control rate (200 Hz)
    ctrl_sr = sr / hop
    a_att = math.exp(-1.0 / max(1e-4, (attack_ms * 0.001) * ctrl_sr))
    a_rel = math.exp(-1.0 / max(1e-4, (release_ms * 0.001) * ctrl_sr))

    env_db = np.empty_like(level_db)
    cur = float(level_db[0])
    for i in range(n_frames):
        x = float(level_db[i])
        if x > cur:
            cur = a_att * cur + (1.0 - a_att) * x
        else:
            cur = a_rel * cur + (1.0 - a_rel) * x
        env_db[i] = cur

    # Soft-knee gain computer
    half_knee = knee_db * 0.5
    over = env_db - threshold_db
    gain_red_db = np.zeros_like(env_db)

    above = over >= half_knee
    in_knee = (over > -half_knee) & (~above)

    gain_red_db[above] = over[above] * (1.0 - 1.0 / ratio)
    if np.any(in_knee):
        x = over[in_knee] + half_knee
        gain_red_db[in_knee] = (1.0 - 1.0 / ratio) * (x * x) / (2.0 * knee_db)

    gain_ctrl = np.power(10.0, -gain_red_db / 20.0).astype(np.float32)

    # Linearly interpolate control gain back to audio rate
    x_ctrl = np.arange(n_frames, dtype=np.float32) * hop + hop * 0.5
    x_audio = np.arange(n_samples, dtype=np.float32)
    gain_audio = np.interp(x_audio, x_ctrl, gain_ctrl).astype(np.float32)

    out = stereo * gain_audio[:, None]
    return out.astype(np.float32)


def active_speech_rms_dbfs(stereo: np.ndarray, gate_db: float = -42.0, sr: int = SAMPLE_RATE) -> float:
    """Measures RMS level (dBFS) over active frames above gate_db."""
    hop = int(0.020 * sr)  # 20 ms
    n_frames = stereo.shape[0] // hop
    if n_frames == 0:
        return lin_to_db(float(np.sqrt(np.mean(stereo * stereo) + 1e-12)))
    mono = 0.5 * (stereo[: n_frames * hop, 0] + stereo[: n_frames * hop, 1])
    frames = mono.reshape(n_frames, hop)
    rms_sq = np.mean(frames * frames, axis=1)
    gate_sq = db_to_lin(gate_db) ** 2
    active = rms_sq[rms_sq >= gate_sq]
    if active.size == 0:
        return lin_to_db(float(np.sqrt(np.mean(rms_sq) + 1e-12)))
    return lin_to_db(float(np.sqrt(np.mean(active) + 1e-12)))


# ---------------------------------------------------------------------------
# 1. Voice Stem Loading & Processing (Puck & Kore)
# ---------------------------------------------------------------------------

def load_audio_48k_stereo(
    path: str,
    max_duration_sec: Optional[float] = None,
    start_sec: float = 0.0,
) -> np.ndarray:
    """
    Loads any audio file via FFmpeg as 48 kHz stereo float32 ndarray of shape (N, 2).
    """
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start_sec > 0.0:
        cmd += ["-ss", f"{start_sec:.6f}"]
    cmd += ["-i", path]
    if max_duration_sec is not None:
        cmd += ["-t", f"{max_duration_sec:.6f}"]
    cmd += [
        "-vn",
        "-ac", str(CHANNELS),
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = raw.size // CHANNELS
    return raw[: n_frames * CHANNELS].reshape(n_frames, CHANNELS).copy()


def process_voice_stem(
    path: str,
    speaker: str = "puck",
    pad_start_sec: float = 0.0,
    pad_end_sec: float = 0.0,
    max_duration_sec: Optional[float] = None,
    start_sec: float = 0.0,
    profile: Optional[VoiceProfile] = None,
) -> np.ndarray:
    """
    Loads, resamples (48 kHz stereo float32), high-pass filters (80 Hz),
    shapes presence/de-ess EQ, gently compresses, and levels a voice stem.
    """
    prof = profile or VOICE_PROFILES.get(speaker.lower(), VOICE_PROFILES["default"])
    audio = load_audio_48k_stereo(path, max_duration_sec=max_duration_sec, start_sec=start_sec)

    # 1. Remove DC offset & apply 80 Hz zero-phase Butterworth HPF
    audio -= np.mean(audio, axis=0, keepdims=True)
    audio = highpass_filter(audio, cutoff_hz=prof.hpf_hz, order=4, sr=SAMPLE_RATE)

    # 2. Gentle voice presence, warmth, and sibilance shelf EQ
    sos_chain = np.vstack([
        _peaking_eq_sos(prof.warmth_hz, prof.warmth_gain_db, prof.warmth_q, SAMPLE_RATE),
        _peaking_eq_sos(prof.presence_hz, prof.presence_gain_db, prof.presence_q, SAMPLE_RATE),
        _high_shelf_sos(prof.deess_hz, prof.deess_gain_db, slope=0.7, sr=SAMPLE_RATE),
    ])
    for ch in range(CHANNELS):
        audio[:, ch] = sosfilt(sos_chain, audio[:, ch]).astype(np.float32)

    # 3. Gentle soft-knee compression for consistent dialogue presence
    audio = soft_knee_compress(
        audio,
        threshold_db=prof.comp_threshold_db,
        ratio=prof.comp_ratio,
        knee_db=prof.comp_knee_db,
        attack_ms=prof.comp_attack_ms,
        release_ms=prof.comp_release_ms,
        sr=SAMPLE_RATE,
    )

    # 4. Active-speech RMS leveling so Puck & Kore sit at matched dialogue level
    cur_rms_db = active_speech_rms_dbfs(audio, gate_db=-42.0, sr=SAMPLE_RATE)
    gain_db = np.clip(prof.target_rms_dbfs - cur_rms_db, -12.0, 12.0)
    audio *= db_to_lin(float(gain_db))

    # 5. Soft safety ceiling at -1.5 dBFS before bus mixing
    peak = float(np.max(np.abs(audio))) + 1e-9
    ceiling = db_to_lin(-1.5)
    if peak > ceiling:
        audio = np.tanh(audio / peak * 1.15) / math.tanh(1.15) * ceiling

    # 6. Short 8 ms edge fades to prevent click at cut boundaries
    fade_n = min(int(0.008 * SAMPLE_RATE), audio.shape[0] // 4)
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        audio[:fade_n] *= ramp
        audio[-fade_n:] *= ramp[::-1]

    # 7. Optional leading/trailing padding
    pre = np.zeros((int(pad_start_sec * SAMPLE_RATE), CHANNELS), dtype=np.float32)
    post = np.zeros((int(pad_end_sec * SAMPLE_RATE), CHANNELS), dtype=np.float32)
    if pre.shape[0] > 0 or post.shape[0] > 0:
        audio = np.concatenate([pre, audio, post], axis=0)

    return audio.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Netflix-Documentary Ambient Underscore & Dynamic Ducking
# ---------------------------------------------------------------------------

# Musical chord progressions (Hz) strictly in key, warm low-register voicings
_CHORD_PROGRESSIONS: Dict[str, List[List[float]]] = {
    # A natural minor / Dorian investigative documentary feel:
    # Am9 -> Fmaj7 -> Dm9 -> Em7
    "investigative": [
        [110.00, 164.81, 196.00, 246.94, 261.63],  # Am9  (A2, E3, G3, B3, C4)
        [87.31,  130.81, 164.81, 220.00, 261.63],  # Fmaj7 (F2, C3, E3, A3, C4)
        [73.42,  146.83, 174.61, 220.00, 261.63],  # Dm7  (D2, D3, F3, A3, C4)
        [82.41,  123.47, 164.81, 196.00, 246.94],  # Em7  (E2, B2, E3, G3, B3)
    ],
    # Warm confident C major9 / A minor9 resolution for feedback & outro:
    # Cmaj9 -> Am9 -> Fmaj9 -> G6
    "resolution": [
        [65.41,  130.81, 164.81, 196.00, 246.94],  # Cmaj7 (C2, C3, E3, G3, B3)
        [110.00, 164.81, 196.00, 246.94, 261.63],  # Am9   (A2, E3, G3, B3, C4)
        [87.31,  130.81, 164.81, 196.00, 220.00],  # Fmaj9 (F2, C3, E3, G3, A3)
        [98.00,  146.83, 164.81, 196.00, 246.94],  # G6    (G2, D3, E3, G3, B3)
    ],
}


def synthesize_underscore(
    duration_sec: float,
    mood: str = "investigative",
    bpm: float = 70.0,
    chord_bars: float = 2.0,
    seed: int = 42,
    base_rms_dbfs: float = -24.0,
) -> np.ndarray:
    """
    Synthesizes a warm, non-fatiguing Netflix-documentary ambient underscore:
    - Low-passed harmonic pad chords strictly in musical key (smooth crossfades)
    - Subtle muted documentary pulse (soft felt low-mid pulse, zero harshness)
    - Chunked float32 rendering to keep peak RAM tiny even on 15-minute episodes.
    """
    n_total = int(round(duration_sec * SAMPLE_RATE))
    if n_total <= 0:
        return np.zeros((0, CHANNELS), dtype=np.float32)

    chords = _CHORD_PROGRESSIONS.get(mood, _CHORD_PROGRESSIONS["investigative"])
    chord_dur = (60.0 / bpm) * 4.0 * chord_bars  # e.g. 2 bars of 4/4 at 70 BPM = 6.857 s
    beat_dur = 60.0 / bpm

    out = np.zeros((n_total, CHANNELS), dtype=np.float32)
    chunk_samples = int(15.0 * SAMPLE_RATE)  # 15 s chunks for low RAM

    # Pre-build smooth low-pass filter for warm pad & muted pulse
    sos_pad_lp = butter(4, 520.0 / (SAMPLE_RATE * 0.5), btype="lowpass", output="sos")
    sos_pad_hp = butter(2, 42.0 / (SAMPLE_RATE * 0.5), btype="highpass", output="sos")
    zi_lp_l = np.zeros((sos_pad_lp.shape[0], 2), dtype=np.float64)
    zi_lp_r = np.zeros((sos_pad_lp.shape[0], 2), dtype=np.float64)
    zi_hp_l = np.zeros((sos_pad_hp.shape[0], 2), dtype=np.float64)
    zi_hp_r = np.zeros((sos_pad_hp.shape[0], 2), dtype=np.float64)

    # Subtle filtered warm air texture
    rng = np.random.default_rng(seed)

    # Render chord pads with 1.8 s equal-power crossfades between chords
    xfade_sec = min(1.8, chord_dur * 0.35)
    for start_idx in range(0, n_total, chunk_samples):
        end_idx = min(n_total, start_idx + chunk_samples)
        m = end_idx - start_idx
        t = (np.arange(start_idx, end_idx, dtype=np.float64) / SAMPLE_RATE)

        pad_l = np.zeros(m, dtype=np.float64)
        pad_r = np.zeros(m, dtype=np.float64)

        # Determine chord index & smooth crossfade into next chord
        pos_in_prog = t / chord_dur
        c_idx = np.floor(pos_in_prog).astype(np.int64) % len(chords)
        c_next = (c_idx + 1) % len(chords)
        local_t = t - np.floor(pos_in_prog) * chord_dur

        # Smooth cosine crossfade during last xfade_sec of each chord
        fade_alpha = np.clip((local_t - (chord_dur - xfade_sec)) / xfade_sec, 0.0, 1.0)
        w_next = np.sin(0.5 * np.pi * fade_alpha)
        w_cur = np.cos(0.5 * np.pi * fade_alpha)

        # Gentle slow breathing LFO
        lfo_l = 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.09 * t)
        lfo_r = 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.09 * t + 1.1)

        # Evaluate only the chords present in this chunk
        unique_chords = np.unique(np.concatenate([c_idx, c_next]))
        chord_sigs_l: Dict[int, np.ndarray] = {}
        chord_sigs_r: Dict[int, np.ndarray] = {}
        voice_weights = [0.34, 0.24, 0.18, 0.13, 0.11]

        for cid in unique_chords:
            freqs = chords[int(cid)]
            sl = np.zeros(m, dtype=np.float64)
            sr_sig = np.zeros(m, dtype=np.float64)
            for k, f0 in enumerate(freqs):
                w = voice_weights[k] if k < len(voice_weights) else 0.08
                # Subtle stereo micro-detuning (+/- 0.12%) for lush non-phasy width
                fl = f0 * (1.0 - 0.0009 * ((k % 2) * 2 - 1))
                fr = f0 * (1.0 + 0.0009 * ((k % 2) * 2 - 1))
                # Warm fundamental + gentle 2nd harmonic (soft electric-piano/pad tone)
                sl += w * (0.84 * np.sin(2.0 * np.pi * fl * t) + 0.16 * np.sin(4.0 * np.pi * fl * t + 0.3))
                sr_sig += w * (0.84 * np.sin(2.0 * np.pi * fr * t + 0.25) + 0.16 * np.sin(4.0 * np.pi * fr * t + 0.7))
            chord_sigs_l[int(cid)] = sl
            chord_sigs_r[int(cid)] = sr_sig

        for cid in unique_chords:
            mask_cur = (c_idx == cid)
            if np.any(mask_cur):
                pad_l[mask_cur] += chord_sigs_l[int(cid)][mask_cur] * w_cur[mask_cur]
                pad_r[mask_cur] += chord_sigs_r[int(cid)][mask_cur] * w_cur[mask_cur]
            mask_nxt = (c_next == cid)
            if np.any(mask_nxt):
                pad_l[mask_nxt] += chord_sigs_l[int(cid)][mask_nxt] * w_next[mask_nxt]
                pad_r[mask_nxt] += chord_sigs_r[int(cid)][mask_nxt] * w_next[mask_nxt]

        pad_l *= lfo_l
        pad_r *= lfo_r

        # Gentle documentary felt pulse on quarter-note beats (root note of current chord)
        beat_phase = (t % beat_dur) / beat_dur
        # Soft attack (25ms), smooth exponential decay
        beat_t = t % beat_dur
        pulse_env = (1.0 - np.exp(-beat_t / 0.025)) * np.exp(-beat_t / 0.24)
        # Accent downbeat slightly more than beats 2, 3, 4
        beat_num = np.floor(t / beat_dur).astype(np.int64) % 4
        beat_accent = np.where(beat_num == 0, 1.0, np.where(beat_num == 2, 0.72, 0.45))
        root_freq = np.array([chords[int(i)][0] for i in c_idx], dtype=np.float64)
        pulse_wave = np.sin(2.0 * np.pi * root_freq * t) * pulse_env * beat_accent * 0.22

        # Soft stereo low-passed warmth
        raw_l = pad_l + pulse_wave
        raw_r = pad_r + pulse_wave

        # Subtle organic tape/air warmth (very low level)
        air_l = rng.standard_normal(m) * 0.015
        air_r = rng.standard_normal(m) * 0.015
        raw_l += air_l
        raw_r += air_r

        # Filter chunk continuously with state preservation
        filt_l, zi_lp_l = sosfilt(sos_pad_lp, raw_l, zi=zi_lp_l)
        filt_r, zi_lp_r = sosfilt(sos_pad_lp, raw_r, zi=zi_lp_r)
        filt_l, zi_hp_l = sosfilt(sos_pad_hp, filt_l, zi=zi_hp_l)
        filt_r, zi_hp_r = sosfilt(sos_pad_hp, filt_r, zi=zi_hp_r)

        out[start_idx:end_idx, 0] = filt_l.astype(np.float32)
        out[start_idx:end_idx, 1] = filt_r.astype(np.float32)

    # Normalize underscore to base_rms_dbfs (prior to dynamic ducking)
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    target_rms = db_to_lin(base_rms_dbfs)
    out *= np.float32(target_rms / rms)

    # Smooth 0.6s fade-in and 0.8s fade-out at track edges
    fi = min(int(0.6 * SAMPLE_RATE), n_total // 4)
    fo = min(int(0.8 * SAMPLE_RATE), n_total // 4)
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    return out


def apply_dynamic_ducking(
    underscore: np.ndarray,
    voice_bus: np.ndarray,
    duck_below_speech_db: float = 20.0,
    swell_gain_db: float = 6.0,
    speech_thresh_db: float = -36.0,
    attack_ms: float = 45.0,
    release_ms: float = 420.0,
    hold_ms: float = 140.0,
    swell_regions: Optional[Sequence[Tuple[float, float]]] = None,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Dynamically ducks the underscore so it sits `duck_below_speech_db` (default -20 dB,
    within the -18 to -22 dB spec) below active dialogue, and gently swells during
    pauses, chapter transitions, intro, and outro.
    """
    n = min(underscore.shape[0], voice_bus.shape[0])
    if n == 0:
        return underscore.copy()

    # Measure active speech RMS and underscore RMS to calibrate exact ducked level
    speech_rms_db = active_speech_rms_dbfs(voice_bus[:n], gate_db=-42.0, sr=sr)
    bed_rms_db = lin_to_db(float(np.sqrt(np.mean(underscore[:n] ** 2) + 1e-12)))

    # Target bed level during active speech: speech_rms_db - duck_below_speech_db
    target_ducked_db = speech_rms_db - duck_below_speech_db
    # Target bed level during non-speech / transitions: swell_gain_db above ducked level
    target_swell_db = min(speech_rms_db - 10.5, target_ducked_db + swell_gain_db)

    duck_gain_db = target_ducked_db - bed_rms_db
    swell_gain_rel_db = target_swell_db - bed_rms_db

    # Frame-level voice activity detector (10 ms frames)
    hop = int(0.010 * sr)
    n_frames = (n + hop - 1) // hop
    pad = n_frames * hop - n

    mono_v = 0.5 * (voice_bus[:n, 0] + voice_bus[:n, 1])
    if pad > 0:
        mono_v = np.pad(mono_v, (0, pad), mode="constant")
    v_rms = np.sqrt(np.mean(mono_v.reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    v_db = 20.0 * np.log10(np.maximum(v_rms, 1e-6))

    # Binary activity + hold hangover so bed doesn't pump between words
    active = v_db > speech_thresh_db
    hold_frames = max(1, int(round(hold_ms / 10.0)))
    held = np.zeros(n_frames, dtype=np.float32)
    rem = 0
    for i in range(n_frames):
        if active[i]:
            rem = hold_frames
            held[i] = 1.0
        elif rem > 0:
            rem -= 1
            held[i] = 1.0

    # Target gain curve in dB at control rate (100 Hz)
    target_db = np.where(held > 0.5, duck_gain_db, swell_gain_rel_db).astype(np.float32)

    # Extra gentle +2.5 dB boost in explicit intro/outro/chapter swell_regions when silent
    if swell_regions:
        t_frames = (np.arange(n_frames, dtype=np.float32) * hop) / sr
        for t0, t1 in swell_regions:
            in_reg = (t_frames >= t0) & (t_frames <= t1) & (held < 0.5)
            target_db[in_reg] = swell_gain_rel_db + 2.5

    # Smooth gain curve with fast attack (duck down) and gentle release (swell up)
    ctrl_sr = sr / hop
    a_att = math.exp(-1.0 / max(1e-4, (attack_ms * 0.001) * ctrl_sr))
    a_rel = math.exp(-1.0 / max(1e-4, (release_ms * 0.001) * ctrl_sr))

    smooth_db = np.empty_like(target_db)
    cur = float(target_db[0])
    for i in range(n_frames):
        tgt = float(target_db[i])
        if tgt < cur:  # ducking down -> fast attack
            cur = a_att * cur + (1.0 - a_att) * tgt
        else:          # swelling back up -> gentle release
            cur = a_rel * cur + (1.0 - a_rel) * tgt
        smooth_db[i] = cur

    gain_ctrl = np.power(10.0, smooth_db / 20.0).astype(np.float32)
    x_ctrl = np.arange(n_frames, dtype=np.float32) * hop + hop * 0.5
    x_audio = np.arange(n, dtype=np.float32)
    gain_audio = np.interp(x_audio, x_ctrl, gain_ctrl).astype(np.float32)

    out = underscore.copy()
    out[:n] *= gain_audio[:, None]
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Natural Interview-Room Ambience (-46 dBFS Pink/Brown Room Tone)
# ---------------------------------------------------------------------------

def _pink_noise_chunk(n: int, rng: np.random.Generator) -> np.ndarray:
    """Paul Kellet's pink noise filter (-3 dB/octave) in float64 -> float32."""
    white = rng.standard_normal(n).astype(np.float64)
    # Vectorized approximation via SOS filter matching -3 dB/oct + brown tilt
    # Using cascaded 1-pole IIR via scipy.signal.sosfilt is ~50x faster than Python loop
    b0, b1, b2 = 0.049922035, -0.095993537, 0.050612699
    a1, a2 = -2.494956002, 2.017265875
    # Stable 2-stage pink/brown room-tone shaping using Butterworth low-shelf/low-pass
    sos = butter(1, [45.0 / (SAMPLE_RATE * 0.5), 1800.0 / (SAMPLE_RATE * 0.5)], btype="bandpass", output="sos")
    shaped = sosfilt(sos, white)
    # Add gentle brown warmth below 240 Hz
    sos_brown = butter(2, 240.0 / (SAMPLE_RATE * 0.5), btype="lowpass", output="sos")
    brown = sosfilt(sos_brown, white) * 0.55
    return (shaped * 0.65 + brown).astype(np.float32)


def generate_room_tone(
    duration_sec: float,
    level_dbfs: float = -46.0,
    seed: int = 106,
    live_regions: Optional[Sequence[Tuple[float, float]]] = None,
    fade_sec: float = 0.25,
) -> np.ndarray:
    """
    Generates ultra-subtle natural interview-room ambience (-46 dBFS pink/brown
    room tone) with gentle stereo decorrelation so edits never drop to digital zero.
    If `live_regions` is provided, applies room tone only across those intervals
    with smooth crossfades; otherwise fills the full duration continuously.
    """
    n_total = int(round(duration_sec * SAMPLE_RATE))
    if n_total <= 0:
        return np.zeros((0, CHANNELS), dtype=np.float32)

    rng = np.random.default_rng(seed)
    out = np.zeros((n_total, CHANNELS), dtype=np.float32)

    # Generate independent decorrelated L/R channels (with 35% shared center room air)
    chunk_samples = int(20.0 * SAMPLE_RATE)
    for start in range(0, n_total, chunk_samples):
        end = min(n_total, start + chunk_samples)
        m = end - start
        c_mid = _pink_noise_chunk(m, rng)
        c_l = _pink_noise_chunk(m, rng)
        c_r = _pink_noise_chunk(m, rng)
        out[start:end, 0] = 0.35 * c_mid + 0.65 * c_l
        out[start:end, 1] = 0.35 * c_mid + 0.65 * c_r

    # High-pass at 35 Hz to remove sub-audible rumble
    sos_hp = butter(2, 35.0 / (SAMPLE_RATE * 0.5), btype="highpass", output="sos")
    for ch in range(CHANNELS):
        out[:, ch] = sosfilt(sos_hp, out[:, ch]).astype(np.float32)

    # Calibrate exact RMS to level_dbfs (default -46.0 dBFS)
    cur_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    out *= np.float32(db_to_lin(level_dbfs) / cur_rms)

    # Optional region masking with smooth fades
    if live_regions is not None:
        mask = np.zeros(n_total, dtype=np.float32)
        fade_n = max(1, int(fade_sec * SAMPLE_RATE))
        for t0, t1 in live_regions:
            i0 = max(0, int(round(t0 * SAMPLE_RATE)))
            i1 = min(n_total, int(round(t1 * SAMPLE_RATE)))
            if i1 <= i0:
                continue
            seg = np.ones(i1 - i0, dtype=np.float32)
            fn = min(fade_n, (i1 - i0) // 2)
            if fn > 1:
                ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)
                seg[:fn] *= ramp
                seg[-fn:] *= ramp[::-1]
            mask[i0:i1] = np.maximum(mask[i0:i1], seg)
        out *= mask[:, None]
    else:
        fn = min(int(0.08 * SAMPLE_RATE), n_total // 4)
        if fn > 1:
            ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
            out[:fn] *= ramp
            out[-fn:] *= ramp[::-1]

    return out


# ---------------------------------------------------------------------------
# 4. Restrained, Tasteful Documentary SFX
# ---------------------------------------------------------------------------

def sfx_chapter_whoosh(duration_sec: float = 0.42, seed: int = 7) -> np.ndarray:
    """Subtle soft air whoosh for chapter transitions (stereo float32, peak-normalized)."""
    m = int(round(duration_sec * SAMPLE_RATE))
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration_sec, m, dtype=np.float32)

    # Soft asymmetric swell envelope (peaks around 42% of duration)
    norm_t = t / max(duration_sec, 1e-6)
    env = (np.maximum(0.0, np.sin(np.pi * np.power(norm_t, 0.85))) ** 2.2).astype(np.float32)

    # Warm band-limited pink-ish noise (160 Hz - 1600 Hz) + gentle low body
    sos_bp = butter(3, [160.0 / (SAMPLE_RATE * 0.5), 1600.0 / (SAMPLE_RATE * 0.5)], btype="bandpass", output="sos")
    n_l = sosfiltfilt(sos_bp, rng.standard_normal(m)).astype(np.float32)
    n_r = sosfiltfilt(sos_bp, rng.standard_normal(m)).astype(np.float32)

    # Subtle sub-body sweep (115 Hz -> 68 Hz)
    f_sweep = 115.0 - 47.0 * norm_t
    phase = 2.0 * np.pi * np.cumsum(f_sweep) / SAMPLE_RATE
    body = (np.sin(phase) * 0.28).astype(np.float32)

    sig = np.stack([(n_l * 0.85 + body) * env, (n_r * 0.85 + body) * env], axis=1)
    peak = float(np.max(np.abs(sig))) + 1e-9
    return (sig / peak).astype(np.float32)


def sfx_card_tick(duration_sec: float = 0.055, seed: int = 11) -> np.ndarray:
    """Muted crisp accent tick for UI/evidence card reveals (stereo float32, peak-normalized)."""
    m = int(round(duration_sec * SAMPLE_RATE))
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration_sec, m, dtype=np.float32)

    # Short damped woody/glass resonant transient + band-limited soft click
    tone = (
        0.55 * np.sin(2.0 * np.pi * 1180.0 * t) * np.exp(-t * 90.0)
        + 0.30 * np.sin(2.0 * np.pi * 2360.0 * t) * np.exp(-t * 135.0)
    )
    sos_bp = butter(2, [1100.0 / (SAMPLE_RATE * 0.5), 3600.0 / (SAMPLE_RATE * 0.5)], btype="bandpass", output="sos")
    click = sosfilt(sos_bp, rng.standard_normal(m)).astype(np.float32) * np.exp(-t * 140.0) * 0.45

    mono = (tone + click).astype(np.float32)
    # 1.5 ms attack ramp to avoid harsh impulse click
    att = min(int(0.0015 * SAMPLE_RATE), m // 4)
    if att > 1:
        mono[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) + 1e-9
    mono /= peak
    return np.stack([mono, mono], axis=1).astype(np.float32)


def sfx_intro_outro_swell(
    duration_sec: float = 1.8,
    root_hz: float = 55.0,
    seed: int = 19,
) -> np.ndarray:
    """Gentle low harmonic swell for intro/outro bookends (stereo float32, peak-normalized)."""
    m = int(round(duration_sec * SAMPLE_RATE))
    t = np.linspace(0.0, duration_sec, m, dtype=np.float32)
    norm_t = t / max(duration_sec, 1e-6)

    # Smooth bell-shaped documentary swell
    env = (np.maximum(0.0, np.sin(np.pi * np.power(norm_t, 0.78))) ** 1.8).astype(np.float32)

    # Warm root + fifth + octave harmonic bloom
    sig_l = (
        0.52 * np.sin(2.0 * np.pi * root_hz * t)
        + 0.30 * np.sin(2.0 * np.pi * (root_hz * 1.498) * t)
        + 0.18 * np.sin(2.0 * np.pi * (root_hz * 2.002) * t)
    )
    sig_r = (
        0.52 * np.sin(2.0 * np.pi * (root_hz * 1.002) * t + 0.2)
        + 0.30 * np.sin(2.0 * np.pi * (root_hz * 1.500) * t + 0.35)
        + 0.18 * np.sin(2.0 * np.pi * (root_hz * 1.998) * t + 0.5)
    )

    sos_lp = butter(3, 340.0 / (SAMPLE_RATE * 0.5), btype="lowpass", output="sos")
    sig_l = sosfiltfilt(sos_lp, sig_l).astype(np.float32) * env
    sig_r = sosfiltfilt(sos_lp, sig_r).astype(np.float32) * env

    sig = np.stack([sig_l, sig_r], axis=1)
    peak = float(np.max(np.abs(sig))) + 1e-9
    return (sig / peak).astype(np.float32)


def place_sfx(
    bus: np.ndarray,
    sfx: np.ndarray,
    time_sec: float,
    gain_db: float = -18.0,
    pan: float = 0.0,
    sr: int = SAMPLE_RATE,
) -> None:
    """In-place adds a stereo SFX into `bus` at `time_sec` with equal-power panning."""
    n = bus.shape[0]
    idx = int(round(time_sec * sr))
    if idx >= n or idx + sfx.shape[0] <= 0:
        return
    src_start = max(0, -idx)
    dst_start = max(0, idx)
    length = min(n - dst_start, sfx.shape[0] - src_start)
    if length <= 0:
        return

    gain = db_to_lin(gain_db)
    pan_clamped = float(np.clip(pan, -1.0, 1.0))
    gl = math.sqrt(0.5 * (1.0 - pan_clamped)) * gain
    gr = math.sqrt(0.5 * (1.0 + pan_clamped)) * gain

    seg = sfx[src_start : src_start + length]
    bus[dst_start : dst_start + length, 0] += seg[:, 0] * gl
    bus[dst_start : dst_start + length, 1] += seg[:, 1] * gr


# ---------------------------------------------------------------------------
# 5. Bus Mixing, WAV I/O & Two-Pass FFmpeg Loudnorm Mastering
# ---------------------------------------------------------------------------

def save_wav_pcm(path: str, stereo: np.ndarray, bit_depth: int = 16, sr: int = SAMPLE_RATE) -> None:
    """Writes (N, 2) float32 stereo array to 16-bit or 24-bit PCM WAV with soft headroom check."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    peak = float(np.max(np.abs(stereo))) + 1e-9
    out = stereo
    if peak > 0.96:
        out = stereo * np.float32(0.96 / peak)

    if bit_depth == 16:
        pcm = np.clip(out * 32767.0, -32768.0, 32767.0).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
    elif bit_depth == 24:
        # Use ffmpeg to write clean 24-bit PCM from f32le stdin
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "f32le", "-ar", str(sr), "-ac", str(CHANNELS), "-i", "pipe:0",
            "-c:a", "pcm_s24le", path,
        ]
        subprocess.run(cmd, input=out.astype(np.float32).tobytes(), check=True)
    else:
        raise ValueError(f"Unsupported bit_depth={bit_depth}; use 16 or 24.")


def _parse_loudnorm_json(stderr_text: str) -> Dict[str, str]:
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not matches:
        raise RuntimeError(f"Failed to parse loudnorm JSON from ffmpeg output:\n{stderr_text[-800:]}")
    return json.loads(matches[-1])


def measure_audio_file(
    path: str,
    silence_thresh_db: float = -50.0,
    silence_min_dur: float = 0.5,
) -> LoudnessReport:
    """
    Full broadcast measurement using FFmpeg `astats`, `silencedetect`, `loudnorm`, and `ffprobe`.
    """
    # 1. ffprobe stream info
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels,bit_rate,duration",
            "-show_entries", "format=duration",
            "-of", "json", path,
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pdata = json.loads(probe.stdout)
    stream = pdata.get("streams", [{}])[0]
    fmt = pdata.get("format", {})

    # 2. Single-pass astats + silencedetect + loudnorm
    af = (
        f"astats=metadata=0:reset=0,"
        f"silencedetect=noise={silence_thresh_db}dB:d={silence_min_dur},"
        f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json"
    )
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", af, "-f", "null", "-"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    err = proc.stderr
    ln = _parse_loudnorm_json(err)

    # Parse overall astats section
    overall_idx = err.rfind("Overall")
    overall_text = err[overall_idx:] if overall_idx != -1 else err

    def _grab_float(pattern: str) -> Optional[float]:
        m = re.search(pattern, overall_text)
        return float(m.group(1)) if m else None

    rms_db = _grab_float(r"RMS level dB:\s*([-\d.]+)")
    peak_db = _grab_float(r"Peak level dB:\s*([-\d.]+)")
    nf_match = re.search(r"Noise floor dB:\s*([^\s]+)", overall_text)
    noise_floor = nf_match.group(1) if nf_match else None

    silences = [float(d) for d in re.findall(r"silence_duration:\s*([\d.]+)", err)]

    dur_val = stream.get("duration") or fmt.get("duration")
    return LoudnessReport(
        path=path,
        integrated_lufs=float(ln["input_i"]),
        true_peak_dbtp=float(ln["input_tp"]),
        lra_lu=float(ln["input_lra"]),
        threshold_lufs=float(ln["input_thresh"]),
        target_offset=float(ln["target_offset"]),
        rms_dbfs=rms_db,
        peak_dbfs=peak_db,
        noise_floor_dbfs=noise_floor,
        silence_count=len(silences),
        silence_total_sec=sum(silences),
        sample_rate=int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        channels=int(stream["channels"]) if stream.get("channels") else None,
        bit_rate=int(stream["bit_rate"]) if stream.get("bit_rate") else None,
        codec_name=stream.get("codec_name"),
        duration_sec=float(dur_val) if dur_val is not None else None,
    )


def master_audio_two_pass(
    input_path: str,
    output_path: str,
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
    output_format: str = "aac",
    aac_bitrate: str = "320k",
    wav_codec: str = "pcm_s24le",
) -> Tuple[str, Dict[str, str], LoudnessReport]:
    """
    Two-pass FFmpeg EBU R128 `loudnorm` mastering at 48 kHz stereo.

    Parameters
    ----------
    input_path    : Pre-master WAV/audio file.
    output_path   : Destination file path (.m4a/.aac for AAC, .wav for PCM WAV).
    output_format : "aac" (320 kbps AAC-LC) or "wav" (48 kHz PCM WAV master).

    Returns
    -------
    (output_path, pass1_measurements, verified_post_master_report)
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Pass 1: Measure loudness parameters
    p1 = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", input_path, "-vn",
            "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
            "-f", "null", "-",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    m = _parse_loudnorm_json(p1.stderr)

    # Pass 2: Apply exact measured two-pass loudnorm + resample back to 48 kHz stereo
    af_pass2 = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
        f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
        f"offset={m['target_offset']}:linear=true:print_format=summary,"
        f"aresample={SAMPLE_RATE}:resampler=soxr"
    )

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", input_path, "-vn",
        "-af", af_pass2,
        "-ar", str(SAMPLE_RATE),
        "-ac", str(CHANNELS),
    ]
    fmt_lower = output_format.lower()
    if fmt_lower == "aac":
        cmd += ["-c:a", "aac", "-b:a", aac_bitrate, "-movflags", "+faststart"]
    elif fmt_lower == "wav":
        cmd += ["-c:a", wav_codec]
    else:
        raise ValueError(f"Unsupported output_format={output_format!r}; use 'aac' or 'wav'.")

    cmd.append(output_path)
    subprocess.run(cmd, check=True)

    # Verify mastered output
    verified = measure_audio_file(output_path)
    return output_path, m, verified


def mix_documentary_segment(
    voice_bus: np.ndarray,
    mood: str = "investigative",
    bpm: float = 70.0,
    duck_below_speech_db: float = 20.0,
    room_tone_dbfs: float = -46.0,
    live_regions: Optional[Sequence[Tuple[float, float]]] = None,
    swell_regions: Optional[Sequence[Tuple[float, float]]] = None,
    sfx_events: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    seed: int = 42,
) -> np.ndarray:
    """
    High-level convenience mixer combining:
    - processed voice bus
    - dynamically ducked Netflix-documentary underscore
    - -46 dBFS natural interview room tone
    - restrained documentary SFX events: list of (kind, time_sec, gain_db, pan)
      where kind in {"whoosh", "tick", "swell"}.
    """
    n_samples = voice_bus.shape[0]
    dur_sec = n_samples / SAMPLE_RATE

    bed = synthesize_underscore(dur_sec, mood=mood, bpm=bpm, seed=seed)
    bed_ducked = apply_dynamic_ducking(
        bed,
        voice_bus,
        duck_below_speech_db=duck_below_speech_db,
        swell_regions=swell_regions,
        sr=SAMPLE_RATE,
    )
    room = generate_room_tone(
        dur_sec,
        level_dbfs=room_tone_dbfs,
        seed=seed + 64,
        live_regions=live_regions,
    )

    sfx_bus = np.zeros((n_samples, CHANNELS), dtype=np.float32)
    if sfx_events:
        bank = {
            "whoosh": sfx_chapter_whoosh(),
            "tick": sfx_card_tick(),
            "swell": sfx_intro_outro_swell(root_hz=55.0 if mood == "investigative" else 65.41),
        }
        for kind, t_sec, g_db, pan in sfx_events:
            if kind in bank:
                place_sfx(sfx_bus, bank[kind], t_sec, gain_db=g_db, pan=pan)

    mix = voice_bus + bed_ducked + room + sfx_bus
    return mix.astype(np.float32)


# ---------------------------------------------------------------------------
# Self-Test CLI
# ---------------------------------------------------------------------------

def run_self_test(
    puck_wav_path: str,
    out_dir: str,
    clip_duration_sec: float = 15.0,
) -> Dict[str, object]:
    """
    Runs a 15-second end-to-end mastering self-test using `doc_q1_narrator_puck.wav`
    (first 15s) + underscore + dynamic ducking + -46 dBFS room tone + SFX,
    then masters to both 320 kbps AAC and 48 kHz 24-bit WAV and verifies specs.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Load first ~13.0s of Puck speech with 1.0s intro pad & 1.0s outro pad => 15.0s total
    speech_dur = max(1.0, clip_duration_sec - 2.0)
    voice = process_voice_stem(
        puck_wav_path,
        speaker="puck",
        pad_start_sec=1.0,
        pad_end_sec=1.0,
        max_duration_sec=speech_dur,
    )

    sfx_events = [
        ("swell", 0.05, -20.0, 0.0),    # gentle intro low swell
        ("whoosh", 0.72, -22.0, -0.15), # soft chapter transition into speech
        ("tick", 3.60, -24.0, 0.15),    # muted crisp card reveal tick
        ("tick", 7.40, -24.0, -0.10),   # second card reveal tick
        ("whoosh", 13.75, -22.0, 0.10), # transition into outro
        ("swell", 13.15, -21.0, 0.0),   # gentle outro swell
    ]

    pre_mix = mix_documentary_segment(
        voice_bus=voice,
        mood="investigative",
        bpm=70.0,
        duck_below_speech_db=20.0,
        room_tone_dbfs=-46.0,
        live_regions=None,  # continuous natural room tone floor
        swell_regions=[(0.0, 0.95), (14.0, clip_duration_sec)],
        sfx_events=sfx_events,
    )

    pre_wav = os.path.join(out_dir, "selftest_15s_premaster.wav")
    master_wav = os.path.join(out_dir, "selftest_15s_master_48k.wav")
    master_aac = os.path.join(out_dir, "selftest_15s_master_320k.m4a")

    save_wav_pcm(pre_wav, pre_mix, bit_depth=24)
    pre_metrics = measure_audio_file(pre_wav)

    _, p1_wav, wav_report = master_audio_two_pass(
        pre_wav, master_wav, output_format="wav", wav_codec="pcm_s24le"
    )
    _, p1_aac, aac_report = master_audio_two_pass(
        pre_wav, master_aac, output_format="aac", aac_bitrate="320k"
    )

    result = {
        "premaster": pre_metrics.to_dict(),
        "master_wav_48k": wav_report.to_dict(),
        "master_aac_320k": aac_report.to_dict(),
        "all_passed": bool(wav_report.passes_spec and aac_report.passes_spec),
    }
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AGENT 06 Audio Mastering Self-Test")
    parser.add_argument(
        "--puck-wav",
        default="assets/tts_wavs/doc_q1_narrator_puck.wav",
    )
    parser.add_argument(
        "--out-dir",
        default="studio_work/audio",
    )
    parser.add_argument("--duration", type=float, default=15.0)
    args = parser.parse_args()

    res = run_self_test(args.puck_wav, args.out_dir, clip_duration_sec=args.duration)
    print(json.dumps(res, indent=2))
    if not res["all_passed"]:
        raise SystemExit(1)
