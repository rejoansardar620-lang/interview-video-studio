# Contributing to Interview Video Studio

Contributions from both human developers and AI coding agents are welcome!

## Adding a New Episode (`Q16+`)

1. **Create the Documentary Explainer (`episodes/explainers/render_q16_<slug>_30s_v6.py`)**
   - Follow the pattern in `episodes/explainers/render_q15_explainer_30s_v6.py`.
   - Use true RGBA alpha compositing (`Image.new("RGBA", ...)` -> `Image.alpha_composite`).
   - Draw all checkmarks, crosses, arrows, and play icons with PIL vector primitives (never Unicode symbols that may render as tofu boxes).
   - Output `1920x1080 @ 24fps`, `CRF 17`, `BT.709`, `48kHz stereo AAC`, mastered to `-14.0 LUFS` (`<= -1.2 dBTP`).

2. **Generate & Force-Align Act 1 / Act 3 Voiceovers**
   - Place `v6_q16_act1_kore.wav` and `v6_q16_act3_30s_puck.wav` in `assets/tts_wavs/`.
   - Run `scripts/align_ctc_words.py` to add their 20ms word timestamps to `configs/forced_alignments.json`.

3. **Add a Batch Runner (`episodes/runners/run_complete_q16_...py`)**
   - Import `assemble_complete_question` from `src.studio.complete_assembler_v6`.
   - Define the 3-step `hud_steps` tuple (`CYAN`, `EMERALD`, `VIOLET`) matching your Act 3 answer structure.

4. **Verify Before Opening a Pull Request**
   - Run `python3 -m py_compile` on all modified Python files.
   - Ensure no large `.mp4`, `.wav`, or `.npy` binaries are staged (`git status`).
   - Never commit hardcoded local paths or API tokens.
