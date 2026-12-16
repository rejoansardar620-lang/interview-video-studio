# AGENTS.md — Multi-Agent Production Playbook

This repository is engineered so an orchestrator agent + parallel subagents can produce complete 1080p interview-coaching series end-to-end with **minimal user prompting** and **zero recurring visual/sync regressions**.

---

## Mandatory Production Workflow (Order of Operations)

Always follow this exact sequence for every new batch of questions:

1. **Stage 1 — Standalone Documentary Explainers (Act 2, 30s+ each)**
   - Generate the coach narration WAV (`~30–38s`) and align phrase/word timings.
   - Render each standalone `1920x1080 @ 24fps` documentary animation (`qXX_<slug>_animation_30s_1080p.mp4` + `_en.srt`) with mastered `-14.0 LUFS` audio.
   - Visually inspect a 6-frame QA contact sheet for every explainer before moving to Stage 2.

2. **Stage 2 — Live-Action Dialogue TTS (Act 1 + Act 3)**
   - Generate Act 1 (`Kore` voice — crisp question, `~1.5–4.0s`) and Act 3 (`Puck` voice — concrete example answer, `~28–36s`).
   - Run **20ms Wav2Vec2 CTC Forced Alignment** (`scripts/align_ctc_words.py`) on ALL Act 1 and Act 3 WAVs to produce exact word-level timestamps (`v6_forced_alignments.json`).
   - Clean up temporary HuggingFace cache (`/dev/shm/hf_cache`) immediately after alignment finishes.

3. **Stage 3 — Shared RAM Cache + Parallel Multi-Agent Assembly**
   - Run `python3 scripts/prepare_shm_cache.py --clips-dir assets/ext_clips` ONCE before spawning parallel workers.
   - Split questions across Main Agent + up to 4 Subagents (e.g., 2–3 episodes per agent).
   - Because `load_clip()` memory-maps `/dev/shm/v6_clips/*.npy` (`mmap_mode="r"`), all 5 concurrent processes share a single **~975 MB** physical RAM footprint — full speed, zero OOM, no slow seeking.

4. **Stage 4 — Automated & Visual QA**
   - Verify every output MP4 with `ffprobe`: `1920x1080`, `24fps`, `48000Hz stereo AAC`, duration `>= 60s`, and final SRT cue strictly `<= duration`.
   - Visually inspect QA contact sheets (especially Act 3 frames!) to verify:
     - **Candidate's mouth is active** and **Interviewer's mouth is completely closed**.
     - **Single-word Electric Gold highlight** matches the exact spoken word.
     - Zero Unicode tofu (`✕` / `✓` must always be drawn as PIL vector geometry).

5. **Stage 5 — Lossless Series Merge**
   - Run `python3 scripts/merge_series.py` to produce the full 1080p master (`-c:v copy` lossless video + gapless `aresample=async=1:first_pts=0` 320k AAC audio + embedded MP4 chapters + merged SRT).
   - Clean up `/dev/shm/v6_clips` after all renders complete.

---

## Hard Rules & Hard-Won Lessons (DO NOT VIOLATE)

1. **NEVER use `Q3.mp4` or `Q2.mp4` during Act 3 (Candidate Answer)**:
   - Both `Q2` and `Q3` contain interviewer lip movement. Using `Q3` as a "reaction cutaway" makes the interviewer's lips move while the candidate is speaking.
   - Act 3 MUST strictly use verified candidate-only clips: `A4` (wide/medium), `A3` (close-up), `A5` (alternate medium), and `P1` (candidate pause with both mouths closed).

2. **NEVER use naive linear/RMS word estimation for 30s Act 3 subtitles**:
   - Cumulative RMS energy drifts 1–3 seconds ahead of actual speech across natural breath pauses.
   - Always use **Wav2Vec2 CTC forced alignment** (`scripts/align_ctc_words.py`) + single-active-word highlight logic in `src/studio/complete_assembler_v6.py`.

3. **NEVER use `LazyClipReader` (random H.264 reverse seeking)**:
   - Random `cv2.VideoCapture.set(CAP_PROP_POS_FRAMES, ...)` on H.264 is ~100x slower and causes render timeouts.
   - Always use full-speed `/dev/shm/v6_clips/*.npy` read-only `mmap` shared memory (`scripts/prepare_shm_cache.py`).

4. **NEVER include the old 11s Intro or Act 4 Interviewer Praise**:
   - Standard episode structure is strictly 3 Acts: **Act 1 (Question) -> Act 2 (30s+ Documentary Explainer) -> Act 3 (~30s Live Example Answer + 0.55s fade-to-black)**.

5. **Always keep `ffmpeg -threads 1` per parallel worker** and use unique `/dev/shm/v6_qXX_*` temp filenames so concurrent agents never collide.


## Built-in Gemini TTS Settings

Always load [`configs/tts_settings.json`](configs/tts_settings.json) and follow [`docs/TTS_GUIDE.md`](docs/TTS_GUIDE.md) (`Kore` for Act 1 Interviewer, `Puck` for Act 2 Documentary Coach and Act 3 Candidate Example Answer, native `24kHz` mono 16-bit WAV -> mastered `-14.0 LUFS` `48kHz` stereo AAC).
