# Gemini TTS & Audio Mastering Guide (For Neon & Contributors)

This guide documents the **exact built-in Gemini TTS settings, voices, pacing targets, and audio mastering chain** used to generate all 15 interview videos (`Q01–Q15`) so Neon and any other AI agent or human contributor can reproduce identical studio-grade results in a fresh session.

---

## 1. Voice Casting & Act Mapping

All speech audio is generated using **Gemini Built-in TTS** (`text_to_speech:generate_speech`), which outputs native **`24,000 Hz`, Mono (`1 ch`), 16-bit PCM WAV** files.

| Act | Role | Gemini TTS Voice | Target Words | Target Duration | Padding (`start` / `end`) | Filename Pattern |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Act 1** | Interviewer Question | **`Kore`** | 5–14 words | `1.5–4.3s` | `0.15s` / `0.30s` | `v6_qXX_act1_kore.wav` |
| **Act 2** | Documentary Coach | **`Puck`** | 75–95 words | `30.0–39.0s` | `0.00s` / `0.00s` | `qXX_explainer_puck.wav` |
| **Act 3** | Candidate Example Answer | **`Puck`** | 75–86 words | `28.5–36.0s` | `0.15s` / `0.55s` | `v6_qXX_act3_30s_puck.wav` |

Machine-readable config: [`configs/tts_settings.json`](../configs/tts_settings.json).

---

## 2. Script Formatting Rules (Critical for TTS + 20ms Word Sync)

1. **Spell out all numbers and units in plain English** (`"sixty-five percent"`, `"thirty-minute rule"`, `"two-hour"`). Never use raw `%`, `&`, or digits — this guarantees both natural Gemini TTS pronunciation and 100% character-level alignment in `scripts/align_ctc_words.py` (`facebook/wav2vec2-base-960h`).
2. **Use clean punctuation for breath pauses**: Periods (`.`) and commas (`,`) trigger natural `0.35s–0.65s` pauses in Gemini TTS, which `complete_assembler_v6.py` uses to split kinetic subtitle chunks cleanly and insert brief `P1` thinking pauses.
3. **Standard Act 2 handoff**: Every Act 2 documentary script ends with `"Now, let's take an example."` to cue the golden play-card transition into Act 3.

---

## 3. Audio Mastering & Sync Pipeline

1. **Raw TTS Input**: `24 kHz`, 16-bit mono WAV from Gemini TTS.
2. **Forced Word Alignment**: Run `scripts/align_ctc_words.py` on all Act 1 and Act 3 WAVs (resamples internally to `16 kHz` for `Wav2Vec2ForCTC`, outputs 20ms-accurate word timestamps to JSON).
3. **Loudness Normalization**: `ffmpeg` two-pass EBU R128 mastering (`loudnorm=I=-14.0:TP=-1.5:LRA=7.0`), upsampled to **`48,000 Hz` Stereo**, encoded as **`320 kbps AAC-LC`**.
4. **Act 2 Zero-Drift Rule**: Act 2 documentary animations use `0.00s` start/end padding and preserve their pre-mastered `-14.0 LUFS` audio track bit-for-bit during Act 1 + Act 2 + Act 3 assembly.
5. **Series Merge**: `scripts/merge_series.py` keeps H.264 video lossless (`-c:v copy`) and re-encodes only the concatenated audio stream with `aresample=async=1:first_pts=0` (`320k AAC 48kHz stereo`) to guarantee zero boundary clicks or DTS warnings.
