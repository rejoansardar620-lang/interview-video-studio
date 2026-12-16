#!/usr/bin/env python3
"""
Q12 Standalone 30+ Second Word-Synchronized Documentary Animation (V6)
Built directly by the main agent in parallel with Q13, Q14, Q15 subagents.
  - Q12: "Tell me about a time you made a mistake. How did you fix it?" (35.14s)
"""

import sys

WORKSPACE = "."
STUDIO_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio"
sys.path.insert(0, STUDIO_DIR)

from render_q6_q7_explainers_30s_v6 import (
    make_base_bg,
    render_question_doc,
    CYAN, CYAN_DARK,
    EMERALD, EMERALD_DARK,
    VIOLET, VIOLET_DARK,
    GOLD,
    draw_icon_shield,
    draw_icon_check,
    draw_icon_code,
    draw_icon_bolt,
    draw_icon_bars,
    draw_icon_target,
)


def main():
    base_bg = make_base_bg()

    Q12_CFG = {
        "q_num": 12,
        "wav": f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q12_explainer_30s_puck.wav",
        "out_base": "q12_owning_a_mistake_animation_30s",
        "phrases": [
            ("P01", 0.01, 5.18, "When an interviewer asks about a mistake you made, never blame teammates or hide the error."),
            ("P02", 5.64, 7.80, "They already know everyone ships bugs."),
            ("P03", 8.39, 10.92, "What matters is your accountability under pressure."),
            ("P04", 11.87, 16.61, "First, own the mistake immediately and transparently without making excuses."),
            ("P05", 17.49, 22.85, "Second, walk through the fast, concrete steps you took to diagnose and fix the issue."),
            ("P06", 23.90, 28.73, "Third, share the new habit or automated check you built so it never happens again."),
            ("P07", 29.72, 30.83, "Keep your story honest,"),
            ("P08", 31.17, 31.71, "proactive,"),
            ("P09", 32.07, 32.97, "and growth-focused."),
            ("P10", 33.81, 35.06, "Now, let's take an example."),
        ],
        "t_shift": 2.50,
        "t_q_show": 1.20,
        "t_bad_show": 2.85,
        "t_bad2": 4.00,
        "t_slash": 4.65,
        "t_s1_end": 5.45,
        "t_s2_sub": 8.45,
        "t_s2_end": 11.35,
        "t_s3_end": 29.25,
        "t_play": 33.75,
        "q_line1": "“A MISTAKE",
        "q_line2": "YOU MADE?”",
        "bad_hdr": "NEVER DO THIS",
        "bad_1": "BLAME TEAMMATES",
        "bad_2": "HIDE THE ERROR",
        "s2_line1": "EVERYONE SHIPS BUGS",
        "s2_line2": "ACCOUNTABILITY UNDER PRESSURE",
        "hud_steps": [
            ("01 OWN IT FAST", 11.87, 17.20, CYAN),
            ("02 CONCRETE FIX", 17.49, 23.60, EMERALD),
            ("03 PREVENT REPEAT", 23.90, 29.20, VIOLET),
        ],
        "pillars": [
            {
                "col": CYAN, "dk": CYAN_DARK,
                "t_on": 11.87, "t_end": 17.20, "t_hdr": 12.60,
                "hdr": "OWN IT\nIMMEDIATELY",
                "b1_t": 13.00, "b1_icon": draw_icon_shield, "b1_txt": "IMMEDIATELY &\nTRANSPARENTLY",
                "b2_t": 15.15, "b2_icon": draw_icon_check, "b2_txt": "WITHOUT MAKING\nEXCUSES",
            },
            {
                "col": EMERALD, "dk": EMERALD_DARK,
                "t_on": 17.49, "t_end": 23.60, "t_hdr": 18.25,
                "hdr": "FAST\nCONCRETE FIX",
                "b1_t": 19.20, "b1_icon": draw_icon_bolt, "b1_txt": "CONCRETE STEPS\nYOU TOOK",
                "b2_t": 21.10, "b2_icon": draw_icon_code, "b2_txt": "DIAGNOSE &\nFIX THE ISSUE",
            },
            {
                "col": VIOLET, "dk": VIOLET_DARK,
                "t_on": 23.90, "t_end": 29.25, "t_hdr": 24.65,
                "hdr": "PREVENT\nA REPEAT",
                "b1_t": 25.15, "b1_icon": draw_icon_bars, "b1_txt": "NEW HABIT OR\nAUTOMATED CHECK",
                "b2_t": 27.00, "b2_icon": draw_icon_target, "b2_txt": "NEVER HAPPENS\nAGAIN",
            },
        ],
        "pills": [
            ("HONEST", 30.25, EMERALD, 275),
            ("PROACTIVE", 31.17, CYAN, 445),
            ("GROWTH-FOCUSED", 32.25, GOLD, 615),
        ],
        "whooshes": [2.80, 5.55, 11.55, 17.49, 23.90, 29.40, 33.75],
        "ticks": [1.20, 4.65, 8.45, 13.00, 15.15, 19.20, 21.10, 25.15, 27.00, 30.25, 31.17, 32.25],
        "qa_stamps": [4.9, 9.8, 16.0, 28.0, 32.6, 34.6],
    }

    render_question_doc(Q12_CFG, base_bg)


if __name__ == "__main__":
    main()
