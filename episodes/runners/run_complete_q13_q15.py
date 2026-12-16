#!/usr/bin/env python3
import gc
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
    selected = set(int(a) for a in sys.argv[1:]) if len(sys.argv) > 1 else {13, 14, 15}
    print(f"Loading zero-copy shared clips_cache for Q{sorted(selected)}...", flush=True)
    clips_cache = {
        k: load_clip(os.path.join(EXT_CLIPS, f"{k}.mp4"))
        for k in ("Q2", "A4", "A3", "P1", "A5")
    }
    print("Clips ready:", {k: len(v) for k, v in clips_cache.items()}, flush=True)

    jobs = [
        dict(
            q_num=13,
            act1_wav=os.path.join(TTS_DIR, "v6_q13_act1_kore.wav"),
            act1_text="Describe a time you had a disagreement with a teammate or peer.",
            act2_mp4=f"{OUT_DIR}/q13_team_disagreement_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q13_team_disagreement_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q13_act3_30s_puck.wav"),
            act3_text=(
                "On a college web application, a teammate and I disagreed on which database to choose. "
                "He favored a NoSQL store for quick prototyping, while I preferred a relational database "
                "for our tightly linked user permissions. Instead of arguing opinions, I listened to his "
                "speed concerns and suggested we write a quick one-page trade-off matrix comparing query "
                "complexity, data integrity, and setup time. Seeing the data objectively, we aligned on "
                "PostgreSQL with clean ORM migrations and shipped smoothly ahead of schedule."
            ),
            hud_steps=[
                ("01 LISTEN FIRST", CYAN),
                ("02 OBJECTIVE DATA", EMERALD),
                ("03 TEAM ALIGNMENT", VIOLET),
            ],
            out_base="interview_q13_team_disagreement_complete_v6",
        ),
        dict(
            q_num=14,
            act1_wav=os.path.join(TTS_DIR, "v6_q14_act1_kore.wav"),
            act1_text="Tell me about an achievement you are most proud of.",
            act2_mp4=f"{OUT_DIR}/q14_proudest_achievement_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q14_proudest_achievement_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q14_act3_30s_puck.wav"),
            act3_text=(
                "I am most proud of designing and shipping a full-stack study and task tracker completely "
                "from scratch over my summer break. I started with almost zero experience in backend "
                "authentication or cloud deployment, so I taught myself REST APIs, database migrations, "
                "and automated CI pipelines over six intense weeks of nightly builds. When I shared it "
                "with my campus community, over two hundred students actively used it during finals week, "
                "which showed me how rewarding end-to-end engineering truly is."
            ),
            hud_steps=[
                ("01 FROM SCRATCH", CYAN),
                ("02 FOCUSED EFFORT", EMERALD),
                ("03 REAL IMPACT", VIOLET),
            ],
            out_base="interview_q14_proudest_achievement_complete_v6",
        ),
        dict(
            q_num=15,
            act1_wav=os.path.join(TTS_DIR, "v6_q15_act1_kore.wav"),
            act1_text="How do you prioritize tasks when you have multiple deadlines?",
            act2_mp4=f"{OUT_DIR}/q15_prioritizing_deadlines_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q15_prioritizing_deadlines_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q15_act3_30s_puck.wav"),
            act3_text=(
                "I use a structured urgency-and-impact system so nothing slips through the cracks. "
                "Each morning, I review every task and immediately clear anything that is blocking a "
                "teammate or carries the nearest hard deadline. Next, I protect two-hour deep-focus "
                "blocks on my calendar to tackle complex coding work without context switching. "
                "Whenever two high-priority deadlines genuinely clash, I flag the trade-off early to my "
                "lead with a clear recommendation so we stay aligned and protect quality."
            ),
            hud_steps=[
                ("01 URGENCY & IMPACT", CYAN),
                ("02 FOCUS BLOCKS", EMERALD),
                ("03 EARLY UPDATES", VIOLET),
            ],
            out_base="interview_q15_prioritizing_deadlines_complete_v6",
        ),
    ]

    results = []
    for job in jobs:
        if job["q_num"] not in selected:
            continue
        out_mp4, qa_p, dur = assemble_complete_question(clips_cache=clips_cache, **job)
        results.append((job["q_num"], out_mp4, qa_p, dur))
        gc.collect()

    print("\n=== COMPLETED ===", flush=True)
    for q_num, out_mp4, qa_p, dur in results:
        print(f"Q{q_num:02d}: mp4={out_mp4} | qa={qa_p} | dur={dur:.2f}s", flush=True)


if __name__ == "__main__":
    main()
