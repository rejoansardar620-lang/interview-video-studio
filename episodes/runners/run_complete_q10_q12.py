#!/usr/bin/env python3
"""Assemble complete 1080p interview videos for Q10, Q11, and Q12 using complete_assembler_v6."""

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
    print("Loading shared live-action clips cache...", flush=True)
    clips_cache = {
        k: load_clip(os.path.join(EXT_CLIPS, f"{k}.mp4"))
        for k in ("Q2", "A4", "A3", "P1", "A5")
    }
    print({k: len(v) for k, v in clips_cache.items()}, flush=True)

    jobs = [
        dict(
            q_num=10,
            act1_wav=os.path.join(TTS_DIR, "v6_q10_act1_kore.wav"),
            act1_text="What motivates you to do your best work?",
            act2_mp4=f"{OUT_DIR}/q10_what_motivates_you_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q10_what_motivates_you_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q10_act3_30s_puck.wav"),
            act3_text=(
                "What truly motivates me is seeing software I built remove real friction for everyday users. "
                "I get a huge burst of energy when I tackle a stubborn performance bottleneck or architectural puzzle "
                "and watch the system become noticeably faster and cleaner. Equally important is craftsmanship—"
                "shipping well-tested code I can be proud of months later. "
                "That is why your mission of streamlining developer workflows excites me so much; "
                "it directly connects my technical curiosity to real user impact."
            ),
            hud_steps=[("01 USER PROBLEMS", CYAN), ("02 TECH MASTERY", EMERALD), ("03 TEAM MISSION", VIOLET)],
            out_base="interview_q10_what_motivates_you_complete_v6",
        ),
        dict(
            q_num=11,
            act1_wav=os.path.join(TTS_DIR, "v6_q11_act1_kore.wav"),
            act1_text="Tell me about a challenge you faced and how you overcame it.",
            act2_mp4=f"{OUT_DIR}/q11_overcoming_challenge_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q11_overcoming_challenge_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q11_act3_30s_puck.wav"),
            act3_text=(
                "During a university hackathon, our real-time data pipeline started dropping nearly forty percent "
                "of incoming requests just six hours before judging. "
                "I took ownership of diagnosing the bottleneck, profiled our worker threads, and discovered "
                "synchronous database writes were locking the event loop. I quickly organized the team—one teammate "
                "refactored the UI retry state while I moved writes into an asynchronous queue. "
                "Error rates dropped to zero, throughput tripled, and we won first place while learning the value "
                "of load testing early."
            ),
            hud_steps=[("01 SITUATION", CYAN), ("02 YOUR ACTIONS", EMERALD), ("03 RESULT", VIOLET)],
            out_base="interview_q11_overcoming_challenge_complete_v6",
        ),
        dict(
            q_num=12,
            act1_wav=os.path.join(TTS_DIR, "v6_q12_act1_kore.wav"),
            act1_text="Tell me about a time you made a mistake. How did you fix it?",
            act2_mp4=f"{OUT_DIR}/q12_owning_a_mistake_animation_30s_1080p.mp4",
            act2_srt=f"{OUT_DIR}/q12_owning_a_mistake_animation_30s_en.srt",
            act3_wav=os.path.join(TTS_DIR, "v6_q12_act3_30s_puck.wav"),
            act3_text=(
                "During my internship, I pushed a quick CSS styling fix to our shared staging branch without running "
                "the full mobile regression suite, and it broke our navigation drawer on smaller screens. "
                "As soon as I spotted the bug, I owned it openly in our team channel, reverted the faulty commit "
                "within ten minutes, and shipped a properly tested responsive fix that afternoon. "
                "Afterward, I added a pre-push automated visual check to my workflow, and I never shipped a layout "
                "regression again."
            ),
            hud_steps=[("01 OWN IT FAST", CYAN), ("02 CONCRETE FIX", EMERALD), ("03 PREVENT REPEAT", VIOLET)],
            out_base="interview_q12_owning_a_mistake_complete_v6",
        ),
    ]

    results = []
    for job in jobs:
        out_mp4, qa_p, dur = assemble_complete_question(clips_cache=clips_cache, **job)
        results.append((job["q_num"], out_mp4, qa_p, dur))

    print("\n=== ALL 3 COMPLETE VIDEOS BUILT ===", flush=True)
    for q_num, out_mp4, qa_p, dur in results:
        print(f"Q{q_num:02d}: mp4={out_mp4} | qa={qa_p} | dur={dur:.2f}s", flush=True)


if __name__ == "__main__":
    main()
