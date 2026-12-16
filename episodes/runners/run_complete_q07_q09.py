#!/usr/bin/env python3
"""
Assemble complete V6 1080p interview videos for Questions 07, 08, and 09.
Act 1 (Interviewer) + Approved 30s Act 2 (Documentary Animation) + ~30s Act 3 (Candidate Example Answer).
"""

import os
import sys

STUDIO_DIR = os.environ.get("STUDIO_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
TTS_DIR = os.environ.get("STUDIO_TTS_DIR", os.path.abspath("assets/tts_wavs"))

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


def main():
    print("Loading live-action clip cache once...", flush=True)
    clips_cache = {
        k: load_clip(os.path.join(EXT_CLIPS, f"{k}.mp4"))
        for k in ("Q2", "A4", "A3", "P1", "A5")
    }
    print(f"Loaded clips: { {k: len(v) for k, v in clips_cache.items()} }", flush=True)

    jobs = [
        dict(
            q_num=7,
            act1_wav=os.path.join(TTS_DIR, "v6_q07_act1_kore.wav"),
            act1_text="How do you handle stress and pressure?",
            act2_mp4=f"{OUT_DIR}/q07_stress_and_pressure_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q07_stress_and_pressure_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q07_act3_30s_puck.wav"),
            act3_text=(
                "I definitely feel pressure during high-stakes deadlines, so I rely on a calm, "
                "repeatable process to stay sharp. First, I step back for five minutes to list "
                "every open issue, separate critical blockers from nice-to-haves, and assign "
                "clear milestones. For example, two days before a major project demo, our "
                "authentication service broke after a dependency upgrade. Instead of panicking, "
                "I isolated the failing module, rolled back safely, and patched the root cause "
                "overnight. We shipped on time with zero regressions."
            ),
            hud_steps=[
                ("01 STAY CALM", CYAN),
                ("02 BREAK DOWN", EMERALD),
                ("03 REAL PROOF", VIOLET),
            ],
            out_base="interview_q07_stress_and_pressure_complete_v6",
        ),
        dict(
            q_num=8,
            act1_wav=os.path.join(TTS_DIR, "v6_q08_act1_kore.wav"),
            act1_text="Do you prefer working independently or in a team?",
            act2_mp4=f"{OUT_DIR}/q08_team_vs_solo_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q08_team_vs_solo_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q08_act3_30s_puck.wav"),
            act3_text=(
                "I genuinely enjoy both modes because strong engineering needs each one at "
                "different stages. I love collaborating with teammates during architecture "
                "planning, design reviews, and code reviews, where diverse perspectives catch "
                "blind spots early. Once our approach and interfaces are clear, I enjoy taking "
                "full independent ownership of my module and executing cleanly without needing "
                "constant hand-holding. Along the way, I post brief proactive updates so "
                "everyone stays aligned and nothing becomes a last-minute surprise."
            ),
            hud_steps=[
                ("01 COLLABORATION", CYAN),
                ("02 OWNERSHIP", EMERALD),
                ("03 CLEAR UPDATES", VIOLET),
            ],
            out_base="interview_q08_team_vs_solo_complete_v6",
        ),
        dict(
            q_num=9,
            act1_wav=os.path.join(TTS_DIR, "v6_q09_act1_kore.wav"),
            act1_text="How would your teachers, friends, or former colleagues describe you?",
            act2_mp4=f"{OUT_DIR}/q09_how_others_see_you_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q09_how_others_see_you_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q09_act3_30s_puck.wav"),
            act3_text=(
                "Teammates and mentors usually describe me as dependable and clear under "
                "deadlines. Whenever we work on group engineering projects, I am the person "
                "who keeps documentation clean, tests edge cases before merging, and follows "
                "through on every task I commit to. On my last capstone project, our frontend "
                "lead actually thanked me after demo day because I stayed up to write clear "
                "API integration guides that unblocked her entire UI sprint. That kind of "
                "practical reliability is what I aim for."
            ),
            hud_steps=[
                ("01 TWO TRAITS", CYAN),
                ("02 REAL BEHAVIOR", EMERALD),
                ("03 CONCRETE MOMENT", VIOLET),
            ],
            out_base="interview_q09_how_others_see_you_complete_v6",
        ),
    ]

    results = []
    for job in jobs:
        out_mp4, qa_p, total_dur = assemble_complete_question(
            **job, clips_cache=clips_cache
        )
        results.append((job["q_num"], out_mp4, qa_p, total_dur))

    print("\n=== SUMMARY ===", flush=True)
    for q_num, out_mp4, qa_p, total_dur in results:
        print(f"Q{q_num:02d}: mp4={out_mp4} | dur={total_dur:.2f}s | qa={qa_p}", flush=True)


if __name__ == "__main__":
    main()
