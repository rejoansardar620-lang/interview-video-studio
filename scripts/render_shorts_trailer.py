#!/usr/bin/env python3
"""
render_shorts_trailer.py — 1-Minute YouTube Shorts Trailer (1080x1920, 9:16, 24fps)

Builds a 59-second vertical 9:16 YouTube Shorts trailer directly from the merged
Q01–Q15 1080p master video plus a bespoke Gemini TTS Puck CTA outro.

Usage:
    python3 scripts/render_shorts_trailer.py \
        --master output/interview_q01_to_q15_full_complete_1080p.mp4 \
        --cta-wav assets/tts_wavs/shorts_trailer_cta_puck.wav \
        --output output/shorts/interview_top15_youtube_shorts_trailer_9x16.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from studio import audio_mastering as m_aud

W, H = 1080, 1920
FPS = 24
SR = 48000

FONT_BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
FONT_BOLD = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

BG_DARK = (7, 11, 24)
CYAN = (56, 189, 248)
GOLD = (250, 204, 21)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
ROSE = (251, 113, 133)
WHITE = (248, 250, 252)
SLATE = (148, 163, 184)

_FC = {}


def get_font(path: str, size: int):
    k = (path, size)
    if k not in _FC:
        _FC[k] = ImageFont.truetype(path, size)
    return _FC[k]


VIDEO_BEATS = [
    ("hook", 0.00, 11.65, "SOFTWARE ENGINEER INTERVIEW", "15 QUESTIONS THAT", "DECIDE THE OFFER", CYAN, "LIVE MOCK  •  FRAMEWORKS  •  REAL ANSWERS"),
    ("q01", 11.95, 13.30, "QUESTION 01  •  OPENING", "THE 60-SECOND", "PITCH TRAP", GOLD, "INTERVIEWER PROMPT  01 / 15"),
    ("q03", 158.35, 160.35, "QUESTION 03  •  PRESSURE", "THE WEAKNESS", "TRAP", ROSE, "INTERVIEWER PROMPT  03 / 15"),
    ("q06", 350.65, 352.25, "QUESTION 06  •  VALUE", "WHY SHOULD WE", "HIRE YOU?", VIOLET, "INTERVIEWER PROMPT  06 / 15"),
    ("q15", 973.30, 977.15, "QUESTION 15  •  DEADLINES", "COMPETING", "DEADLINES", CYAN, "INTERVIEWER PROMPT  15 / 15"),
    ("anim1", 13.85, 24.90, "Q01  •  ANIMATED FRAMEWORK", "DECODE EVERY", "INTERVIEW TRAP", CYAN, "STEP-BY-STEP VISUAL BREAKDOWN"),
    ("anim3", 160.55, 169.85, "Q03  •  ANIMATED FRAMEWORK", "SKIP FAKE", "CLICHÉS", ROSE, "WHAT RECRUITERS ACTUALLY WANT"),
    ("ans1", 50.95, 61.05, "Q01  •  LIVE MODEL ANSWER", "HEAR WINNING", "REAL ANSWERS", EMERALD, "WORD-SYNCED EXAMPLE RESPONSE"),
]


def extract_audio_slice(mp4_path: str, t0: float, t1: float) -> np.ndarray:
    dur = max(0.05, t1 - t0)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t0:.4f}", "-t", f"{dur:.4f}", "-i", mp4_path,
        "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def extract_video_frames(mp4_path: str, t0: float, nf: int, target_w: int, target_h: int) -> List[np.ndarray]:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t0:.4f}", "-i", mp4_path,
        "-frames:v", str(nf),
        "-vf", f"scale={target_w}:{target_h}:flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    fb = target_w * target_h * 3
    actual = len(raw) // fb
    frames = [np.frombuffer(raw[i * fb : (i + 1) * fb], dtype=np.uint8).reshape(target_h, target_w, 3) for i in range(actual)]
    while len(frames) < nf:
        frames.append(frames[-1])
    return frames[:nf]


def make_studio_bg(accent: Tuple[int, int, int]) -> np.ndarray:
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = 7.0 + 7.0 * (1.0 - np.abs(yy - 0.45) * 1.6)
    base[:, :, 1] = 11.0 + 11.0 * (1.0 - np.abs(yy - 0.45) * 1.6)
    base[:, :, 2] = 24.0 + 20.0 * (1.0 - np.abs(yy - 0.45) * 1.6)

    d1 = np.sqrt(((xx - 0.5) * 1.15) ** 2 + ((yy - 0.20) * 2.0) ** 2)
    g1 = np.clip(1.0 - d1 * 1.35, 0.0, 1.0) ** 2.2 * 0.22
    d2 = np.sqrt(((xx - 0.5) * 1.0) ** 2 + ((yy - 0.44) * 2.2) ** 2)
    g2 = np.clip(1.0 - d2 * 1.25, 0.0, 1.0) ** 2.0 * 0.14
    glow = g1 + g2
    for c in range(3):
        base[:, :, c] += glow * accent[c]
    return np.clip(base, 0, 255).astype(np.uint8)


def make_rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    return (np.asarray(im, dtype=np.float32) / 255.0)[:, :, None]


def render_static_overlay(badge: str, h1: str, h2: str, accent: Tuple[int, int, int], sub_tag: str,
                          card_x: int, card_y: int, card_w: int, card_h: int) -> Image.Image:
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov, "RGBA")
    f_badge = get_font(FONT_MONO, 24)
    f_h = get_font(FONT_BLACK, 64)
    f_sub = get_font(FONT_MONO, 22)

    bb = d.textbbox((0, 0), badge, font=f_badge)
    bw = (bb[2] - bb[0]) + 64
    bx0 = (W - bw) / 2
    by0 = 210
    d.rounded_rectangle([bx0, by0, bx0 + bw, by0 + 54], radius=27,
                        fill=(accent[0] // 5, accent[1] // 5, accent[2] // 5, 230),
                        outline=accent + (255,), width=3)
    d.ellipse([bx0 + 22, by0 + 20, bx0 + 36, by0 + 34], fill=accent + (255,))
    d.text((bx0 + 46, by0 + 13), badge, font=f_badge, fill=WHITE + (255,))

    b1 = d.textbbox((0, 0), h1, font=f_h)
    d.text(((W - (b1[2] - b1[0])) / 2, 294), h1, font=f_h, fill=WHITE + (255,))
    b2 = d.textbbox((0, 0), h2, font=f_h)
    d.text(((W - (b2[2] - b2[0])) / 2, 374), h2, font=f_h, fill=accent + (255,))

    d.rounded_rectangle([card_x - 4, card_y - 4, card_x + card_w + 4, card_y + card_h + 4],
                        radius=30, fill=None, outline=accent + (235,), width=4)

    sb = d.textbbox((0, 0), sub_tag, font=f_sub)
    sw = (sb[2] - sb[0]) + 56
    sx0 = (W - sw) / 2
    sy0 = card_y + card_h + 44
    d.rounded_rectangle([sx0, sy0, sx0 + sw, sy0 + 52], radius=26,
                        fill=(12, 20, 40, 230), outline=(72, 98, 148, 220), width=2)
    d.text((sx0 + 28, sy0 + 13), sub_tag, font=f_sub, fill=SLATE + (255,))

    cta_hint = "FULL 17-MIN GUIDE  •  ALL 15 QUESTIONS"
    f_cta = get_font(FONT_BOLD, 24)
    cb = d.textbbox((0, 0), cta_hint, font=f_cta)
    d.text(((W - (cb[2] - cb[0])) / 2, sy0 + 82), cta_hint, font=f_cta, fill=GOLD + (235,))
    return ov


def draw_progress_bar(rgb: np.ndarray, progress: float, accent: Tuple[int, int, int]) -> np.ndarray:
    out = rgb.copy()
    x0, x1 = 90, W - 90
    y0, y1 = 1442, 1450
    out[y0:y1, x0:x1] = (26, 38, 66)
    fill_x = x0 + int((x1 - x0) * max(0.0, min(1.0, progress)))
    if fill_x > x0:
        out[y0:y1, x0:fill_x] = accent
    return out


def render_cta_frame(lt: float, bg: np.ndarray) -> np.ndarray:
    img = Image.fromarray(bg.copy()).convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    f_badge = get_font(FONT_MONO, 25)
    f_big = get_font(FONT_BLACK, 74)
    f_med = get_font(FONT_BLACK, 58)
    f_card = get_font(FONT_BOLD, 34)
    f_btn = get_font(FONT_BLACK, 38)

    badge = "FULL 17-MINUTE MASTERCLASS"
    bb = d.textbbox((0, 0), badge, font=f_badge)
    bw = (bb[2] - bb[0]) + 64
    bx0 = (W - bw) / 2
    d.rounded_rectangle([bx0, 260, bx0 + bw, 318], radius=29, fill=(14, 48, 72, 235), outline=CYAN + (255,), width=3)
    d.text((bx0 + 32, 275), badge, font=f_badge, fill=CYAN + (255,))

    for txt, y, col, fnt in [
        ("TOP 15", 370, WHITE, f_big),
        ("SOFTWARE ENGINEER", 464, GOLD, f_med),
        ("INTERVIEW QUESTIONS", 542, WHITE, f_med),
    ]:
        tb = d.textbbox((0, 0), txt, font=fnt)
        d.text(((W - (tb[2] - tb[0])) / 2, y), txt, font=fnt, fill=col + (255,))

    cards = [
        (0.25, "01", "ALL 15 REAL INTERVIEW QUESTIONS", CYAN),
        (1.65, "02", "ANIMATED STEP-BY-STEP FRAMEWORKS", GOLD),
        (3.05, "03", "WORD-SYNCED WINNING ANSWERS", EMERALD),
    ]
    for t_in, num, label, col in cards:
        if lt < t_in:
            continue
        p = min(1.0, (lt - t_in) / 0.30)
        ease = 1.0 - (1.0 - p) ** 3
        alpha = int(255 * ease)
        idx = int(num) - 1
        cy = 685 + idx * 145 + int((1.0 - ease) * 28)
        d.rounded_rectangle([96, cy, W - 96, cy + 114], radius=24,
                            fill=(12, 22, 44, int(235 * ease)),
                            outline=col + (alpha,), width=3)
        d.rounded_rectangle([120, cy + 25, 194, cy + 89], radius=16, fill=col + (alpha,))
        nb = d.textbbox((0, 0), num, font=f_card)
        d.text((157 - (nb[2] - nb[0]) / 2, cy + 37), num, font=f_card, fill=BG_DARK + (alpha,))
        d.text((222, cy + 37), label, font=f_card, fill=WHITE + (alpha,))

    if lt >= 4.0:
        p = min(1.0, (lt - 4.0) / 0.35)
        pulse = 1.0 + 0.025 * math.sin((lt - 4.0) * 7.0)
        bw_btn = int(760 * pulse)
        bh_btn = int(106 * pulse)
        bx = (W - bw_btn) // 2
        by = 1230 - (bh_btn - 106) // 2
        a = int(255 * p)
        d.rounded_rectangle([bx, by, bx + bw_btn, by + bh_btn], radius=53,
                            fill=GOLD + (a,), outline=WHITE + (a,), width=4)
        btn_txt = "WATCH FULL VIDEO NOW"
        tb = d.textbbox((0, 0), btn_txt, font=f_btn)
        d.text(((W - (tb[2] - tb[0])) / 2, by + (bh_btn - (tb[3] - tb[1])) / 2 - 4),
               btn_txt, font=f_btn, fill=BG_DARK + (a,))
        arr_y = 1368 + int(8 * math.sin((lt - 4.0) * 6.0))
        d.polygon([(W // 2 - 22, arr_y), (W // 2 + 22, arr_y), (W // 2, arr_y + 22)], fill=GOLD + (a,))

    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 59-second 9:16 YouTube Shorts trailer")
    parser.add_argument("--master", default="output/interview_q01_to_q15_full_complete_1080p.mp4")
    parser.add_argument("--cta-wav", default="assets/tts_wavs/shorts_trailer_cta_puck.wav")
    parser.add_argument("--output", default="output/shorts/interview_top15_youtube_shorts_trailer_9x16.mp4")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    beat_specs = []
    audio_parts = []
    whoosh_times = []
    cur_f = 0

    for bid, s0, s1, badge, h1, h2, col, sub_tag in VIDEO_BEATS:
        aud = extract_audio_slice(args.master, s0, s1)
        nf = int(round((s1 - s0) * FPS))
        ts = int(round(nf * SR / FPS))
        if len(aud) < ts:
            aud = np.vstack([aud, np.zeros((ts - len(aud), 2), dtype=np.float32)])
        aud = aud[:ts]
        fn = min(int(0.015 * SR), len(aud) // 4)
        if fn > 0:
            aud[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
            aud[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)[:, None]
        if cur_f > 0:
            whoosh_times.append(cur_f / FPS)
        beat_specs.append((bid, s0, nf, badge, h1, h2, col, sub_tag))
        audio_parts.append(aud)
        cur_f += nf

    cta_voice = m_aud.process_voice_stem(args.cta_wav, speaker="puck", pad_start_sec=0.15, pad_end_sec=0.45)
    max_cta_nf = max(48, int(59.0 * FPS) - cur_f)
    cta_nf = min(max_cta_nf, int(round((len(cta_voice) / SR) * FPS)))
    cta_ts = int(round(cta_nf * SR / FPS))
    if len(cta_voice) < cta_ts:
        cta_voice = np.vstack([cta_voice, np.zeros((cta_ts - len(cta_voice), 2), dtype=np.float32)])
    cta_voice = cta_voice[:cta_ts]
    cta_under = m_aud.synthesize_underscore(duration_sec=cta_ts / SR + 0.5, mood="investigative", bpm=74.0, seed=101, base_rms_dbfs=-23.5)[:cta_ts]
    cta_duck = m_aud.apply_dynamic_ducking(cta_under, cta_voice, duck_below_speech_db=18.0, swell_gain_db=4.5,
                                           swell_regions=[(0.0, 0.4), (cta_ts / SR - 0.9, cta_ts / SR)], sr=SR)
    cta_mix = cta_voice + cta_duck
    fade_out_n = min(int(0.5 * SR), len(cta_mix))
    cta_mix[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)[:, None]

    whoosh_times.append(cur_f / FPS)
    audio_parts.append(cta_mix)
    total_frames = cur_f + cta_nf
    total_dur = total_frames / FPS

    full_audio = np.vstack(audio_parts)
    for idx, wt in enumerate(whoosh_times):
        m_aud.place_sfx(full_audio, m_aud.sfx_chapter_whoosh(duration_sec=0.24, seed=200 + idx), max(0.0, wt - 0.08), gain_db=-16.5, sr=SR)

    premix_wav = "/dev/shm/shorts_trailer_premix.wav"
    master_m4a = "/dev/shm/shorts_trailer_master.m4a"
    m_aud.save_wav_pcm(premix_wav, full_audio, sr=SR)
    m_aud.master_audio_two_pass(premix_wav, master_m4a, target_i=-14.0, target_tp=-1.5, target_lra=7.0, output_format="aac", aac_bitrate="320k")
    os.remove(premix_wav)

    card_w, card_h = 1024, 576
    card_x = (W - card_w) // 2
    card_y = 540
    mask = make_rounded_mask(card_w, card_h, radius=26)

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "pipe:0", "-i", master_m4a,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-threads", "2",
        "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p",
        "-crf", "17", "-maxrate", "12000k", "-bufsize", "18000k",
        "-g", "48", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest",
        args.output,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    gf = 0
    for bid, s0, nf, badge, h1, h2, col, sub_tag in beat_specs:
        bg = make_studio_bg(col)
        ov_rgba = np.asarray(render_static_overlay(badge, h1, h2, col, sub_tag, card_x, card_y, card_w, card_h), dtype=np.uint8)
        ov_rgb = ov_rgba[:, :, :3].astype(np.float32)
        ov_a = ov_rgba[:, :, 3:4].astype(np.float32) / 255.0
        canvas_base = np.clip(ov_rgb * ov_a + bg.astype(np.float32) * (1.0 - ov_a), 0, 255).astype(np.uint8)
        roi_bg = canvas_base[card_y : card_y + card_h, card_x : card_x + card_w].astype(np.float32)

        for lf, fr in enumerate(extract_video_frames(args.master, s0, nf, card_w, card_h)):
            out = canvas_base.copy()
            out[card_y : card_y + card_h, card_x : card_x + card_w] = np.clip(
                fr.astype(np.float32) * mask + roi_bg * (1.0 - mask), 0, 255
            ).astype(np.uint8)
            if lf < 2 and bid != "hook":
                out = np.clip(out.astype(np.float32) * (1.0 + (2 - lf) * 0.08), 0, 255).astype(np.uint8)
            out = draw_progress_bar(out, gf / max(1, total_frames - 1), col)
            proc.stdin.write(out.tobytes())
            gf += 1

    cta_bg = make_studio_bg(GOLD)
    for lf in range(cta_nf):
        out = render_cta_frame(lf / FPS, cta_bg)
        out = draw_progress_bar(out, gf / max(1, total_frames - 1), GOLD)
        rem = cta_nf - 1 - lf
        if rem < 10:
            out = (out.astype(np.float32) * (rem / 10.0)).astype(np.uint8)
        proc.stdin.write(out.tobytes())
        gf += 1

    proc.stdin.close()
    rc = proc.wait()
    os.remove(master_m4a)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}")
    print(f"[DONE] Saved {args.output} ({total_dur:.2f}s) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
