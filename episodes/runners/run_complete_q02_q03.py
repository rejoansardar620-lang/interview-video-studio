#!/usr/bin/env python3
"""Assemble complete 1080p V6 interview videos for Q02 and Q03 using fixed aligner."""

import os
import sys

STUDIO_DIR = os.environ.get("STUDIO_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
if STUDIO_DIR not in sys.path:
    sys.path.insert(0, STUDIO_DIR)

from complete_assembler_v6 import (
    assemble_complete_question,
    load_clip,
    EXT_CLIPS,
    OUT_DIR,
    CYAN,
    EMERALD,
    VIOLET,
)

TTS_DIR = os.environ.get("STUDIO_TTS_DIR", os.path.abspath("assets/tts_wavs"))


def main():
    print("Loading shared live-action clips cache (full speed)...", flush=True)
    clips_cache = {
        k: load_clip(os.path.join(EXT_CLIPS, f"{k}.mp4"))
        for k in ("Q2", "A4", "A3", "P1", "A5")
    }
    print(f"Loaded clips: { {k: len(v) for k, v in clips_cache.items()} }", flush=True)

    jobs = [
        {
            "q_num": 2,
            "act1_wav": os.path.join(TTS_DIR, "v6_q02_act1_kore.wav"),
            "act1_text": "What are your greatest strengths?",
            "act2_mp4": f"{OUT_DIR}/q02_greatest_strengths_animation_30s_1080p.mp4",
            "act2_srt": f"{OUT_DIR}/q02_greatest_strengths_animation_30s_en.srt",
            "act3_wav": os.path.join(TTS_DIR, "v6_q02_act3_30s_puck.wav"),
            "act3_text": (
                "My greatest strength is breaking down messy, ambiguous engineering problems into clean, maintainable systems. "
                "During my last full-stack project, our checkout API kept timing out under heavy traffic. "
                "Instead of guessing, I profiled every database query, redesigned the indexing strategy, and added a lightweight caching layer. "
                "That single refactor cut average response latency by sixty-five percent and completely eliminated failed orders during our launch week. "
                "I would bring that same calm, data-driven debugging mindset straight to your backend team from day one."
            ),
            "hud_steps": [
                ("01 STRENGTHS", CYAN),
                ("02 PROOF", EMERALD),
                ("03 TEAM IMPACT", VIOLET),
            ],
            "out_base": "interview_q02_greatest_strengths_complete_v6",
        },
        {
            "q_num": 3,
            "act1_wav": os.path.join(TTS_DIR, "v6_q03_act1_kore.wav"),
            "act1_text": "What is your biggest weakness?",
            "act2_mp4": f"{OUT_DIR}/q03_biggest_weakness_animation_30s_1080p.mp4",
            "act2_srt": f"{OUT_DIR}/q03_biggest_weakness_animation_30s_en.srt",
            "act3_wav": os.path.join(TTS_DIR, "v6_q03_act3_30s_puck.wav"),
            "act3_text": (
                "Earlier in my projects, I sometimes spent too long trying to solve a tricky bug completely on my own before asking for a second pair of eyes. "
                "To fix that, I built a strict thirty-minute rule. "
                "Whenever I hit a hard blocker, I spend thirty focused minutes reproducing the bug, checking logs, and documenting what I have already tested. "
                "If I am still stuck, I share that concise summary with a teammate. "
                "It has cut my debugging time in half and made my collaboration much sharper."
            ),
            "hud_steps": [
                ("01 PAST STRUGGLE", CYAN),
                ("02 30-MIN RULE", EMERALD),
                ("03 RESULT", VIOLET),
            ],
            "out_base": "interview_q03_biggest_weakness_complete_v6",
        },
    ]

    results = []
    for job in jobs:
        print(f"\n=== RENDERING Q{job['q_num']:02d} ===", flush=True)
        out_mp4, qa_p, dur = assemble_complete_question(
            q_num=job["q_num"],
            act1_wav=job["act1_wav"],
            act1_text=job["act1_text"],
            act2_mp4=job["act2_mp4"],
            act2_srt=job["act2_srt"],
            act3_wav=job["act3_wav"],
            act3_text=job["act3_text"],
            hud_steps=job["hud_steps"],
            out_base=job["out_base"],
            clips_cache=clips_cache,
        )
        results.append((job["q_num"], out_mp4, qa_p, dur))

    print("\n=== SUMMARY ===", flush=True)
    for qn, mp4, qa, dur in results:
        print(f"Q{qn:02d} | {mp4} | {dur:.2f}s | QA: {qa}", flush=True)


if __name__ == "__main__":
    main()
