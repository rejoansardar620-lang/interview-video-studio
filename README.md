# Interview Video Studio — 1080p Documentary & Live-Action Video Pipeline

A programmatic, multi-agent-ready **1080p @ 24fps** video production studio in Python that builds complete interview-coaching episodes combining:

1. **Act 1 — Live-Action Interviewer Question**: Interviewer asks the question (`Kore` voice, `Q2` shot, `QUESTION XX | INTERVIEW` HUD, cyan speaker badge, Electric Gold active-word kinetic captions).
2. **Act 2 — 30+ Second Documentary Motion-Graphics Explainer**: Programmatic 1080p RGBA vector motion graphics with word-synchronized kinetic reveals, custom SFX, and `-14.0 LUFS` mastered underscore.
3. **Act 3 — ~30-Second Candidate Example Answer**: Candidate delivers a concrete model answer (`Puck` voice, verified candidate-only `A4`/`A3`/`A5` + pause `P1` shots with **zero interviewer lip movement**), live 3-step top-right HUD tracker, and **20ms Wav2Vec2 CTC forced-aligned** single-word kinetic captions.

---

## Repository Layout

```text
interview-video-studio/
├── README.md                          # Project overview, quickstart, and episode index
├── AGENTS.md                          # Playbook for AI agents & multi-agent parallel rendering
├── CONTRIBUTING.md                    # Guide for adding new questions or series
├── requirements.txt                   # Python dependencies
├── src/studio/                        # Core reusable studio engine
│   ├── config.py                      # Portable env-var path & broadcast spec config
│   ├── complete_assembler_v6.py       # 3-Act episode assembler (CTC word sync + Q3-free Act 3)
│   ├── audio_mastering.py             # -14.0 LUFS EBU R128 mastering & SFX mixing
│   ├── character_director.py          # Verified clip routing & silence-dwell hysteresis
│   ├── cinematography.py              # 1080p shot framing & documentary color grading
│   ├── dialogue_sync.py               # Dialogue timing & manifest utilities
│   ├── motion_graphics_1080p.py       # 1080p RGBA vector primitives & collision-safe cards
│   └── subtitles_1080p.py             # SRT generator & validator
├── scripts/                           # Production CLI utilities
│   ├── align_ctc_words.py             # 20ms Wav2Vec2 CTC forced word aligner
│   ├── prepare_shm_cache.py           # Zero-copy /dev/shm shared RAM clip cache builder
│   ├── merge_series.py                # Lossless 1080p video + gapless 320k AAC merger w/ chapters
│   ├── validate_master.py             # Automated ffprobe / loudness / SRT QA validator
│   └── build_thumbnail.py             # 1080p YouTube thumbnail generator
├── episodes/
│   ├── explainers/                    # Standalone 30s+ Act 2 documentary animations (Q01–Q15)
│   └── runners/                       # Batch 3-Act complete video builders (Q01–Q15)
├── configs/
│   └── forced_alignments_q02_q15.json # Pre-computed 20ms CTC word timestamps for Q02–Q15
└── docs/
    └── ARCHITECTURE.md                # Broadcast specs, sync math, and pipeline internals
```

---

## Quickstart

### 1. Prerequisites
- Python 3.10+
- `ffmpeg` and `ffprobe` on `PATH`
- Source live-action clips (`Q2.mp4`, `A4.mp4`, `A3.mp4`, `A5.mp4`, `P1.mp4`) in `assets/ext_clips/`
- TTS voiceover WAV files in `assets/tts_wavs/`

```bash
pip install -r requirements.txt
```

### 2. Build Zero-Copy Shared RAM Clip Cache (Recommended for Parallel Agents)
```bash
python3 scripts/prepare_shm_cache.py --clips-dir assets/ext_clips
```

### 3. Run 20ms Wav2Vec2 CTC Forced Word Alignment (When Adding New TTS WAVs)
```bash
python3 scripts/align_ctc_words.py \
  --manifest configs/align_input.json \
  --output configs/forced_alignments.json
```

### 4. Render Documentary Explainers & Complete Episodes
```bash
# Example: render Q02 documentary explainer, then assemble complete Q02–Q03 episodes
python3 episodes/explainers/render_q02_explainer_30s_v6.py
python3 episodes/runners/run_complete_q02_q03.py
```

### 5. Merge Full Series (Q01–Q15) Losslessly with Chapters & Merged SRT
```bash
python3 scripts/merge_series.py \
  --input-dir output \
  --output-mp4 output/interview_q01_to_q15_full_complete_1080p.mp4 \
  --output-srt output/interview_q01_to_q15_full_complete_en.srt
```

---

## Included Series Index (Q01–Q15 — 17m 27s Full Master)

| Chapter | Start | Question | Duration |
| :--- | :--- | :--- | :--- |
| Q01 | `00:00` | Tell Me About Yourself | `85.92s` |
| Q02 | `01:26` | What Are Your Greatest Strengths? | `72.42s` |
| Q03 | `02:38` | What Is Your Biggest Weakness? | `64.75s` |
| Q04 | `03:43` | Why Are You Interested in This Role? | `62.00s` |
| Q05 | `04:45` | What Do You Know About Our Company? | `65.50s` |
| Q06 | `05:51` | Why Should We Hire You? | `64.17s` |
| Q07 | `06:55` | How Do You Handle Stress and Pressure? | `69.04s` |
| Q08 | `08:04` | Do You Prefer Working in a Team or Solo? | `67.17s` |
| Q09 | `09:11` | How Would Others Describe You? | `71.62s` |
| Q10 | `10:23` | What Motivates You? | `70.96s` |
| Q11 | `11:34` | Tell Me About Overcoming a Challenge | `65.17s` |
| Q12 | `12:39` | Tell Me About Owning a Mistake | `70.17s` |
| Q13 | `13:49` | Handling a Team Disagreement | `73.46s` |
| Q14 | `15:02` | Your Proudest Achievement | `70.83s` |
| Q15 | `16:13` | Prioritizing Competing Deadlines | `73.96s` |

---


---

## Reference Videos (Git LFS) & Gemini TTS Configuration

- **Reference 1080p Videos (`examples/`, tracked via Git LFS)**:
  - `examples/q02_greatest_strengths_animation_30s_1080p.mp4` — Standalone 33.67s Act 2 Documentary Animation explainer
  - `examples/interview_q02_greatest_strengths_complete_v6_1080p.mp4` — Complete 3-Act Episode (`72.42s`)
  - `examples/interview_q03_biggest_weakness_complete_v6_1080p.mp4` — Complete 3-Act Episode (`64.75s`)
- **Built-in Gemini TTS Settings (For Neon & AI Agents)**:
  - Human-readable guide: [`docs/TTS_GUIDE.md`](docs/TTS_GUIDE.md)
  - Machine-readable config: [`configs/tts_settings.json`](configs/tts_settings.json)

## Contributing & AI Agents
- **AI Agents**: Read [`AGENTS.md`](AGENTS.md) before running or modifying the pipeline.
- **Contributors**: Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
