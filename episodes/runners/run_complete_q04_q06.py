#!/usr/bin/env python3
"""Assemble complete 1080p V6 interview videos for Q04, Q05, and Q06."""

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
    print("Loading shared live-action clips cache...", flush=True)
    clips_cache = {
        k: load_clip(os.path.join(EXT_CLIPS, f"{k}.mp4"))
        for k in ("Q2", "A4", "A3", "P1", "A5")
    }
    print(f"Loaded clips: { {k: len(v) for k, v in clips_cache.items()} }", flush=True)

    jobs = [
        {
            "q_num": 4,
            "act1_wav": os.path.join(TTS_DIR, "v6_q04_act1_kore.wav"),
            "act1_text": "Why are you interested in this role?",
            "act2_mp4": f"{OUT_DIR}/q04_why_this_role_animation_30s_1080p.mp4",
            "act2_srt": f"{OUT_DIR}/q04_why_this_role_animation_30s_en.srt",
            "act3_wav": os.path.join(TTS_DIR, "v6_q04_act3_30s_puck.wav"),
            "act3_text": (
                "I genuinely enjoy building fast, reliable backend services and clean developer tools, "
                "which is exactly why this role stood out to me. When I studied your engineering blog, "
                "I saw your team is scaling real-time APIs using modern cloud architecture and automated observability. "
                "That matches the exact stack I have been building projects in over the past year. "
                "Joining this team lets me contribute cleanly right away while learning production-scale system design "
                "from experienced engineers."
            ),
            "hud_steps": [
                ("01 WHAT YOU ENJOY", CYAN),
                ("02 TECH STACK", EMERALD),
                ("03 GROWTH PATH", VIOLET),
            ],
            "out_base": "interview_q04_why_this_role_complete_v6",
        },
        {
            "q_num": 5,
            "act1_wav": os.path.join(TTS_DIR, "v6_q05_act1_kore.wav"),
            "act1_text": "What do you know about our company?",
            "act2_mp4": f"{OUT_DIR}/q05_company_research_animation_30s_1080p.mp4",
            "act2_srt": f"{OUT_DIR}/q05_company_research_animation_30s_en.srt",
            "act3_wav": os.path.join(TTS_DIR, "v6_q05_act3_30s_puck.wav"),
            "act3_text": (
                "I spent time researching both your product and your engineering culture. "
                "You have built a developer-first platform that simplifies complex workflows for thousands of "
                "growing teams without sacrificing speed. I was especially impressed by your recent launch of "
                "real-time analytics and how your engineering team openly shares post-mortems and performance benchmarks. "
                "That transparency shows a culture that values craftsmanship and continuous improvement, "
                "which is the exact environment where I want to grow and ship meaningful work."
            ),
            "hud_steps": [
                ("01 CORE PRODUCT", CYAN),
                ("02 RECENT LAUNCH", EMERALD),
                ("03 CULTURE FIT", VIOLET),
            ],
            "out_base": "interview_q05_company_research_complete_v6",
        },
        {
            "q_num": 6,
            "act1_wav": os.path.join(TTS_DIR, "v6_q06_act1_kore.wav"),
            "act1_text": "Why should we hire you?",
            "act2_mp4": f"{OUT_DIR}/q06_why_hire_you_animation_30s_1080p.mp4",
            "act2_srt": f"{OUT_DIR}/q06_why_hire_you_animation_30s_en.srt",
            "act3_wav": os.path.join(TTS_DIR, "v6_q06_act3_30s_puck.wav"),
            "act3_text": (
                "You should hire me because I bring solid production fundamentals, high ownership, and a fast learning curve. "
                "In my recent projects, I did not just write isolated features—I designed the database schemas, wrote automated tests, "
                "debugged deployment failures, and monitored latency after launch. When I hit an unfamiliar framework, I read the docs, "
                "build a small prototype, and ramp up within days. That means lower onboarding risk for your team and reliable execution "
                "from week one."
            ),
            "hud_steps": [
                ("01 FUNDAMENTALS", CYAN),
                ("02 OWNERSHIP", EMERALD),
                ("03 FAST LEARNER", VIOLET),
            ],
            "out_base": "interview_q06_why_hire_you_complete_v6",
        },
    ]

    results = []
    for job in jobs:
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
