# Architecture & Technical Specification

## 1. Three-Act Episode Structure

Every episode (`~62–86s`) follows a strict 3-Act architecture with zero A/V drift:

- **Act 1 — Interviewer Question (`~2–4s`)**
  - Clip: `Q2.mp4` (`SHOT_INTERVIEWER_MEDIUM`)
  - HUD: Top-left `QUESTION XX | INTERVIEW` pill
  - Captions: Cyan `INTERVIEWER` badge + 20ms CTC word-synced Electric Gold (`#FACC15`) active-word pill
- **Act 2 — Documentary Explainer (`30–40s`)**
  - Direct frame-accurate passthrough of the pre-rendered standalone 1080p documentary animation (`qXX_*_animation_30s_1080p.mp4`) and its mastered `-14.0 LUFS` stereo PCM audio (`0.000s` drift).
- **Act 3 — Candidate Example Answer (`~29–37s`)**
  - Clips: Strictly candidate-only verified shots (`A4` wide/medium, `A3` medium/close-up, `A5` alternate medium) + `P1` mouth-closed pause during silence gaps (`>= 0.45s`). `Q2`/`Q3` are strictly excluded.
  - HUD: Top-left `EXAMPLE ANSWER | LIVE` emerald badge + top-right 3-step live progress pills (`01` -> `02` -> `03`).
  - Captions: Emerald `CANDIDATE` badge + 20ms Wav2Vec2 CTC single-active-word Electric Gold highlighting.
  - Outro: Clean `0.55s` fade-to-black and audio fade-out.

## 2. Broadcast Encoding & Audio Mastering Spec

| Parameter | Standard |
| :--- | :--- |
| Resolution & FPS | `1920x1080` progressive @ `24 fps` |
| Video Codec | `H.264 (libx264)`, `High@L4.1`, `yuv420p`, `CRF 17`, `BT.709` |
| Audio Codec | `AAC-LC`, `320 kbps`, `48 kHz`, Stereo |
| Loudness Target | `-14.0 LUFS` integrated, `<= -1.2 dBTP` true peak (EBU R128) |
| Series Merge | Lossless video (`-c:v copy`) + gapless resampled AAC (`aresample=async=1:first_pts=0`) + embedded MP4 chapter markers |

## 3. Single-Word Kinetic Subtitle Sync

1. `scripts/align_ctc_words.py` runs `facebook/wav2vec2-base-960h` CTC emissions through `torchaudio.functional.forced_align` to recover 20ms-accurate `(start_sec, end_sec)` bounds for every spoken word.
2. `complete_assembler_v6.py` groups words into 1–2 line chunks (`max_words_per_chunk=11`), breaking naturally on sentence boundaries (`.?!`) and acoustic pauses (`>= 0.42s`).
3. At each video frame `now_t`, exactly **one** word index satisfies `ws - 0.015 <= now_t < next_ws - 0.015`, ensuring crisp single-word Electric Gold highlighting that never jumps ahead of speech.

## 4. Multi-Agent Memory Sharing (`/dev/shm` Zero-Copy Cache)

Decoding 5 live-action 720p clips (`Q2`, `A4`, `A3`, `A5`, `P1` = 370 frames) independently in 5 Python processes consumes `~5 GB+` RAM. By pre-saving them once to `/dev/shm/v6_clips/*.npy` (`975.6 MB` total) and opening them with `np.load(..., mmap_mode="r")`, all concurrent agents share the exact same physical memory pages with `0.01s` startup and zero OOM risk.
