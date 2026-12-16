#!/usr/bin/env python3
"""
merge_series.py — Lossless 1080p Series Merger with Embedded MP4 Chapters & Merged SRT.

Concatenates Q01–Q15 standalone complete 1080p videos with:
- Lossless H.264 video stream copy (`-c:v copy`) — zero visual re-encoding loss
- Clean gapless 320 kbps 48 kHz stereo AAC audio (`aresample=async=1:first_pts=0`)
- Embedded MP4 chapter markers for every question
- Synchronized full-length English `.srt` subtitle file

Usage:
    python3 scripts/merge_series.py \
        --input-dir output \
        --output-mp4 output/interview_q01_to_q15_full_complete_1080p.mp4 \
        --output-srt output/interview_q01_to_q15_full_complete_en.srt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile


DEFAULT_EPISODES = [
    ("Q01: Tell Me About Yourself", "interview_q01_tell_me_about_yourself_complete_1080p.mp4", "interview_q01_tell_me_about_yourself_complete_en.srt"),
    ("Q02: What Are Your Greatest Strengths?", "interview_q02_greatest_strengths_complete_v6_1080p.mp4", "interview_q02_greatest_strengths_complete_v6_en.srt"),
    ("Q03: What Is Your Biggest Weakness?", "interview_q03_biggest_weakness_complete_v6_1080p.mp4", "interview_q03_biggest_weakness_complete_v6_en.srt"),
    ("Q04: Why Are You Interested in This Role?", "interview_q04_why_this_role_complete_v6_1080p.mp4", "interview_q04_why_this_role_complete_v6_en.srt"),
    ("Q05: What Do You Know About Our Company?", "interview_q05_company_research_complete_v6_1080p.mp4", "interview_q05_company_research_complete_v6_en.srt"),
    ("Q06: Why Should We Hire You?", "interview_q06_why_hire_you_complete_v6_1080p.mp4", "interview_q06_why_hire_you_complete_v6_en.srt"),
    ("Q07: How Do You Handle Stress and Pressure?", "interview_q07_stress_and_pressure_complete_v6_1080p.mp4", "interview_q07_stress_and_pressure_complete_v6_en.srt"),
    ("Q08: Do You Prefer Working in a Team or Solo?", "interview_q08_team_vs_solo_complete_v6_1080p.mp4", "interview_q08_team_vs_solo_complete_v6_en.srt"),
    ("Q09: How Would Others Describe You?", "interview_q09_how_others_see_you_complete_v6_1080p.mp4", "interview_q09_how_others_see_you_complete_v6_en.srt"),
    ("Q10: What Motivates You?", "interview_q10_what_motivates_you_complete_v6_1080p.mp4", "interview_q10_what_motivates_you_complete_v6_en.srt"),
    ("Q11: Tell Me About Overcoming a Challenge", "interview_q11_overcoming_challenge_complete_v6_1080p.mp4", "interview_q11_overcoming_challenge_complete_v6_en.srt"),
    ("Q12: Tell Me About Owning a Mistake", "interview_q12_owning_a_mistake_complete_v6_1080p.mp4", "interview_q12_owning_a_mistake_complete_v6_en.srt"),
    ("Q13: Handling a Team Disagreement", "interview_q13_team_disagreement_complete_v6_1080p.mp4", "interview_q13_team_disagreement_complete_v6_en.srt"),
    ("Q14: Your Proudest Achievement", "interview_q14_proudest_achievement_complete_v6_1080p.mp4", "interview_q14_proudest_achievement_complete_v6_en.srt"),
    ("Q15: Prioritizing Competing Deadlines", "interview_q15_prioritizing_deadlines_complete_v6_1080p.mp4", "interview_q15_prioritizing_deadlines_complete_v6_en.srt"),
]


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    return f"{ms // 3600000:02d}:{(ms % 3600000) // 60000:02d}:{(ms % 60000) // 1000:02d},{ms % 1000:03d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Q01–Q15 1080p interview videos into one full master")
    parser.add_argument("--input-dir", default="output", help="Directory containing Q01–Q15 MP4/SRT files")
    parser.add_argument("--output-mp4", default="output/interview_q01_to_q15_full_complete_1080p.mp4")
    parser.add_argument("--output-srt", default="output/interview_q01_to_q15_full_complete_en.srt")
    args = parser.parse_args()

    pat = re.compile(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)")
    concat_lines = []
    meta_lines = [";FFMETADATA1", "title=Top 15 Software Engineering Interview Questions - Complete 1080p Guide"]
    srt_blocks = []
    srt_idx = 1
    offset = 0.0

    for title, mp4_name, srt_name in DEFAULT_EPISODES:
        mp4_p = os.path.abspath(os.path.join(args.input_dir, mp4_name))
        srt_p = os.path.abspath(os.path.join(args.input_dir, srt_name))
        if not os.path.exists(mp4_p):
            raise FileNotFoundError(f"Missing episode video: {mp4_p}")
        info = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", mp4_p]
            ).decode()
        )
        dur = float(info["format"]["duration"])
        concat_lines.append(f"file '{mp4_p}'")
        meta_lines += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={int(round(offset * 1000))}",
            f"END={int(round((offset + dur) * 1000))}",
            f"title={title}",
        ]
        if os.path.exists(srt_p):
            raw = open(srt_p, "r", encoding="utf-8").read().strip()
            for blk in re.split(r"\n\s*\n", raw):
                ls = [l.strip() for l in blk.splitlines() if l.strip()]
                if len(ls) < 3:
                    continue
                m = pat.search(ls[1])
                if not m:
                    continue
                h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
                t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0 + offset
                t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0 + offset
                srt_blocks.append(f"{srt_idx}\n{fmt_srt_time(t0)} --> {fmt_srt_time(t1)}\n" + "\n".join(ls[2:]))
                srt_idx += 1
        print(f"  {int(offset)//60:02d}:{int(offset)%60:02d}  {title} ({dur:.2f}s)")
        offset += dur

    with tempfile.TemporaryDirectory() as tmp:
        concat_txt = os.path.join(tmp, "concat.txt")
        meta_txt = os.path.join(tmp, "chapters.txt")
        open(concat_txt, "w", encoding="utf-8").write("\n".join(concat_lines) + "\n")
        open(meta_txt, "w", encoding="utf-8").write("\n".join(meta_lines) + "\n")

        os.makedirs(os.path.dirname(os.path.abspath(args.output_mp4)), exist_ok=True)
        subprocess.check_call([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-i", meta_txt,
            "-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "1",
            "-c:v", "copy",
            "-af", "aresample=async=1:first_pts=0", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            args.output_mp4,
        ])

    os.makedirs(os.path.dirname(os.path.abspath(args.output_srt)), exist_ok=True)
    open(args.output_srt, "w", encoding="utf-8").write("\n\n".join(srt_blocks) + "\n")
    print(f"\nMerged 15 episodes ({offset:.2f}s) -> {args.output_mp4}")
    print(f"Merged {srt_idx - 1} subtitle cues -> {args.output_srt}")


if __name__ == "__main__":
    main()
