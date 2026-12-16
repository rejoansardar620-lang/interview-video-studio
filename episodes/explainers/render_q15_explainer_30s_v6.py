#!/usr/bin/env python3
"""
Q15 Standalone 30+ Second (39.90s) Word-Synchronized Documentary Animation (V6)
Question 15: "How do you prioritize tasks when you have multiple deadlines?"
"""

import os
import sys
import re
import math
import wave
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = "."
MOD_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/modules"
OUT_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/output"
sys.path.insert(0, MOD_DIR)
import audio_mastering as am

W, H, FPS = 1920, 1080, 24

BG_TOP = (7, 11, 24)
BG_BOT = (13, 21, 42)
CYAN = (56, 189, 248)
CYAN_DARK = (14, 65, 98)
GOLD = (250, 204, 21)
GOLD_DARK = (92, 68, 8)
EMERALD = (52, 211, 153)
EMERALD_DARK = (14, 72, 54)
CRIMSON = (244, 63, 94)
CRIMSON_DARK = (88, 18, 34)
VIOLET = (167, 139, 250)
VIOLET_DARK = (56, 36, 104)
WHITE = (248, 250, 252)
SLATE = (148, 163, 184)
CARD_BG = (16, 24, 44)
CARD_BORDER = (45, 62, 95)

FONT_BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
FONT_BOLD = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

_FC = {}


def get_font(path, size):
    k = (path, size)
    if k not in _FC:
        _FC[k] = ImageFont.truetype(path, size)
    return _FC[k]


def est_syllables(word):
    w = re.sub(r"[^a-zA-Z0-9]", "", word).lower()
    if not w:
        return 1.0
    vowels = re.findall(r"[aeiouy]+", w)
    cnt = max(1, len(vowels))
    if w.endswith("e") and cnt > 1 and not w.endswith("le"):
        cnt -= 1
    return cnt + (0.45 if any(c in word for c in ",;—") else 0.0) + 0.35


def build_word_timings(wav_path, phrases):
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(pcm) / sr
    hop = int(sr * 0.010)
    n_f = len(pcm) // hop
    rms = np.array([np.sqrt(np.mean(pcm[i * hop : (i + 1) * hop] ** 2)) for i in range(n_f)])
    phrase_words, wm = [], {}
    for pid, t0, t1, text in phrases:
        words = text.split()
        i0, i1 = max(0, int(round(t0 * 100))), min(n_f, int(round(t1 * 100)))
        act = np.maximum(rms[i0:i1], 0.008) ** 0.65
        cum = np.cumsum(act) / np.sum(act)
        weights = np.array([est_syllables(w) for w in words], dtype=np.float64)
        cum_w = np.cumsum(weights) / np.sum(weights)
        w_list, prev_t = [], t0
        for idx, w in enumerate(words):
            end_t = (
                t1
                if idx == len(words) - 1
                else max(prev_t + 0.06, min(t1 - 0.05, (i0 + int(np.searchsorted(cum, cum_w[idx]))) / 100.0))
            )
            w_list.append((w, prev_t, end_t))
            wm[f"{pid}_{idx}"] = prev_t
            prev_t = end_t
        phrase_words.append({"id": pid, "t0": t0, "t1": t1, "text": text, "words": w_list})
    return dur, phrase_words, wm


def write_srt(phrase_words, path):
    def fmt(s):
        ms = int(round(s * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        sec, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{i}\n{fmt(p['t0'])} --> {fmt(p['t1'])}\n{p['text']}\n" for i, p in enumerate(phrase_words, 1)))


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease_out_cubic(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x, s=1.55):
    x = clamp(x)
    x1 = x - 1.0
    return 1.0 + (s + 1.0) * (x1 ** 3) + s * (x1 ** 2)


def prog(t, ts, d=0.28):
    return clamp((t - ts) / max(0.01, d))


def alpha_c(rgb, a):
    return (rgb[0], rgb[1], rgb[2], int(clamp(a) * 255))


def text_size(draw, text, font):
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]


def draw_centered_text(draw, cx, cy, text, font, fill_rgba):
    w, h = text_size(draw, text, font)
    draw.text((cx - w / 2, cy - h / 2 - 2), text, font=font, fill=fill_rgba)


def draw_glow_box(draw, box, radius, fill_rgb, border_rgb, alpha=1.0, border_w=3, glow_rgb=None):
    if alpha <= 0.01:
        return
    x0, y0, x1, y1 = box
    if glow_rgb is not None:
        for pad, ga in [(14, 0.07), (8, 0.13), (4, 0.20)]:
            draw.rounded_rectangle(
                [x0 - pad, y0 - pad, x1 + pad, y1 + pad],
                radius=radius + pad // 2,
                outline=alpha_c(glow_rgb, alpha * ga),
                width=3,
            )
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius,
        fill=alpha_c(fill_rgb, alpha * 0.92),
        outline=alpha_c(border_rgb, alpha),
        width=border_w,
    )


def make_base_bg():
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    r = BG_TOP[0] * (1 - y) + BG_BOT[0] * y
    g = BG_TOP[1] * (1 - y) + BG_BOT[1] * y
    b = BG_TOP[2] * (1 - y) + BG_BOT[2] * y
    glow = np.exp(-((x * 0.9) ** 2 + ((y - 0.35) * 1.4) ** 2) * 2.2) * 18.0
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(r + glow * 0.35, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(g + glow * 0.75, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(b + glow * 1.35, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for gx in range(0, W, 64):
        od.line([(gx, 0), (gx, H)], fill=(56, 189, 248, 12), width=1)
    for gy in range(0, H, 64):
        od.line([(0, gy), (W, gy)], fill=(56, 189, 248, 12), width=1)
    return Image.alpha_composite(img, ov)


def draw_icon_person(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    hr = r * 0.34
    draw.ellipse([cx - hr, cy - r * 0.58, cx + hr, cy - r * 0.58 + 2 * hr], outline=c, width=4)
    draw.arc([cx - r * 0.65, cy - r * 0.02, cx + r * 0.65, cy + r * 0.95], 195, 345, fill=c, width=4)


def draw_icon_code(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    draw.line([(cx - r * 0.35, cy - r * 0.38), (cx - r * 0.72, cy), (cx - r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.35, cy - r * 0.38), (cx + r * 0.72, cy), (cx + r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.12, cy - r * 0.45), (cx - r * 0.12, cy + r * 0.45)], fill=c, width=3)


def draw_icon_bars(draw, cx, cy, r, col, a, grow=1.0):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    bw = r * 0.28
    base_y = cy + r * 0.52
    for bx, bh in zip([cx - r * 0.55, cx, cx + r * 0.55], [0.42, 0.72, 1.05]):
        hn = r * bh * clamp(grow)
        draw.rounded_rectangle(
            [bx - bw / 2, base_y - hn, bx + bw / 2, base_y],
            radius=3,
            fill=alpha_c(col, a * 0.35),
            outline=c,
            width=3,
        )


def draw_icon_target(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    draw.ellipse([cx - r * 0.65, cy - r * 0.65, cx + r * 0.65, cy + r * 0.65], outline=c, width=3)
    draw.ellipse([cx - r * 0.36, cy - r * 0.36, cx + r * 0.36, cy + r * 0.36], outline=c, width=3)
    draw.ellipse([cx - r * 0.12, cy - r * 0.12, cx + r * 0.12, cy + r * 0.12], fill=c)


def draw_icon_check(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=alpha_c(col, a))
    draw.line(
        [(cx - r * 0.40, cy + r * 0.02), (cx - r * 0.10, cy + r * 0.34), (cx + r * 0.44, cy - r * 0.30)],
        fill=alpha_c(BG_TOP, a),
        width=6,
    )


def draw_icon_bolt(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    pts = [
        (cx + r * 0.10, cy - r * 0.68),
        (cx - r * 0.42, cy + r * 0.06),
        (cx + r * 0.02, cy + r * 0.06),
        (cx - r * 0.14, cy + r * 0.68),
        (cx + r * 0.44, cy - r * 0.10),
        (cx - r * 0.02, cy - r * 0.10),
    ]
    draw.polygon(pts, fill=alpha_c(col, a * 0.25), outline=c)
    draw.line(pts + [pts[0]], fill=c, width=3)


def draw_icon_calendar(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    x0, y0, x1, y1 = cx - r * 0.62, cy - r * 0.48, cx + r * 0.62, cy + r * 0.58
    draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=alpha_c(col, a * 0.18), outline=c, width=3)
    draw.line([(x0, y0 + r * 0.30), (x1, y0 + r * 0.30)], fill=c, width=3)
    draw.line([(cx - r * 0.28, y0 - r * 0.16), (cx - r * 0.28, y0 + r * 0.10)], fill=c, width=4)
    draw.line([(cx + r * 0.28, y0 - r * 0.16), (cx + r * 0.28, y0 + r * 0.10)], fill=c, width=4)
    # Focus time block highlight inside calendar
    draw.rounded_rectangle(
        [x0 + r * 0.18, y0 + r * 0.44, x1 - r * 0.18, y1 - r * 0.18],
        radius=4,
        fill=alpha_c(col, a * 0.55),
    )


def draw_icon_chat(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    x0, y0, x1, y1 = cx - r * 0.66, cy - r * 0.50, cx + r * 0.66, cy + r * 0.34
    draw.rounded_rectangle([x0, y0, x1, y1], radius=9, fill=alpha_c(col, a * 0.20), outline=c, width=3)
    draw.polygon(
        [(cx - r * 0.28, y1), (cx - r * 0.02, y1), (cx - r * 0.32, cy + r * 0.64)],
        fill=alpha_c(col, a * 0.45),
        outline=c,
    )
    draw.line([(cx - r * 0.36, cy - r * 0.18), (cx + r * 0.36, cy - r * 0.18)], fill=c, width=3)
    draw.line([(cx - r * 0.36, cy + r * 0.06), (cx + r * 0.14, cy + r * 0.06)], fill=c, width=3)


def draw_icon_clock(draw, cx, cy, r, col, a):
    if a <= 0.01:
        return
    c = alpha_c(col, a)
    rad = r * 0.64
    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=alpha_c(col, a * 0.18), outline=c, width=3)
    draw.line([(cx, cy), (cx, cy - rad * 0.58)], fill=c, width=4)
    draw.line([(cx, cy), (cx + rad * 0.45, cy + rad * 0.22)], fill=c, width=4)
    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=c)


def draw_kinetic_captions(draw, t, phrase_words):
    active_p = None
    for p in phrase_words:
        if p["t0"] - 0.02 <= t <= p["t1"] + 0.22:
            active_p = p
            break
    if active_p is None or not any(t >= ws - 0.01 for (_, ws, _) in active_p["words"]):
        return
    f_cap = get_font(FONT_BOLD, 38)
    space_w, _ = text_size(draw, " ", f_cap)
    space_w = max(13, space_w)
    lines, cur_line, cur_w = [], [], 0
    for w, ws, we in active_p["words"]:
        ww, _ = text_size(draw, w, f_cap)
        add_w = ww if not cur_line else space_w + ww
        if cur_line and cur_w + add_w > 1520:
            lines.append((cur_line, cur_w))
            cur_line, cur_w = [(w, ws, we, ww)], ww
        else:
            cur_line.append((w, ws, we, ww))
            cur_w += add_w
    if cur_line:
        lines.append((cur_line, cur_w))
    n_lines = len(lines)
    dock_h = 82 if n_lines == 1 else (136 if n_lines == 2 else 188)
    dock_w = min(1620, max(lw for _, lw in lines) + 108)
    dx0, dy0 = (W - dock_w) / 2, H - dock_h - 40
    draw_glow_box(draw, (dx0, dy0, dx0 + dock_w, dy0 + dock_h), 24, (10, 16, 32), (56, 82, 128), alpha=0.92, border_w=2)
    start_y = dy0 + (dock_h - n_lines * 52) / 2 + 4
    for li, (line_items, lw) in enumerate(lines):
        x, y = (W - lw) / 2, start_y + li * 52
        for w, ws, we, ww in line_items:
            if t >= ws - 0.01:
                if ws - 0.01 <= t <= we + 0.06:
                    yo = (1.0 - ease_out_back(prog(t, ws, 0.14))) * 7.0
                    draw.rounded_rectangle([x - 11, y - 4 + yo, x + ww + 11, y + 45 + yo], radius=10, fill=GOLD + (255,))
                    draw.text((x, y + yo), w, font=f_cap, fill=BG_TOP + (255,))
                else:
                    draw.text((x, y), w, font=f_cap, fill=WHITE + (245,))
            x += ww + space_w


def render_question_doc(cfg, base_bg):
    qn = cfg["q_num"]
    wav_path = cfg["wav"]
    inter_dir = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/q{qn}_doc30_v6"
    qa_dir = f"{inter_dir}/qa"
    os.makedirs(qa_dir, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_mp4 = f"{OUT_DIR}/{cfg['out_base']}_1080p.mp4"
    out_srt = f"{OUT_DIR}/{cfg['out_base']}_en.srt"

    dur, phrase_words, wm = build_word_timings(wav_path, cfg["phrases"])
    total_frames = int(math.ceil(dur * FPS))
    write_srt(phrase_words, out_srt)

    # Audio mix (exact 39.900s, pad_start_sec=0.0, pad_end_sec=0.0)
    voice = am.process_voice_stem(wav_path, speaker="puck", pad_start_sec=0.0, pad_end_sec=0.0)
    n_s = len(voice)
    bed = am.synthesize_underscore(dur + 0.5, mood="investigative", bpm=74.0, seed=200 + qn, base_rms_dbfs=-26.0)[:n_s]
    if len(bed) < n_s:
        bed = np.pad(bed, ((0, n_s - len(bed)), (0, 0)))
    mix = voice + am.apply_dynamic_ducking(bed, voice, duck_below_speech_db=21.0, swell_gain_db=3.5)
    for i, wt in enumerate(cfg["whooshes"]):
        am.place_sfx(mix, am.sfx_chapter_whoosh(duration_sec=0.34, seed=20 + i), wt, gain_db=-17.5)
    for i, tt in enumerate(cfg["ticks"]):
        am.place_sfx(mix, am.sfx_card_tick(duration_sec=0.05, seed=50 + i), tt, gain_db=-15.5)

    raw_w = f"{inter_dir}/raw.wav"
    mast_m4a = "/dev/shm/v6_q15_30s_audio.m4a"
    am.save_wav_pcm(raw_w, mix, bit_depth=16)
    _, _, report = am.master_audio_two_pass(
        raw_w,
        mast_m4a,
        target_i=-14.0,
        target_tp=-1.5,
        target_lra=7.0,
        output_format="aac",
        aac_bitrate="320k",
    )
    print(f"[Q{qn:02d} 30s Audio] {report}", flush=True)

    rng = np.random.default_rng(300 + qn)
    particles = [
        (
            float(rng.uniform(0, W)),
            float(rng.uniform(0, H)),
            float(rng.uniform(1.5, 4.0)),
            float(rng.uniform(8, 22)),
            float(rng.uniform(0, 6.28)),
            CYAN if i % 3 == 0 else (GOLD if i % 3 == 1 else EMERALD),
        )
        for i in range(28)
    ]

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", mast_m4a,
        "-c:v", "libx264", "-preset", "medium", "-threads", "1", "-crf", "17", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "copy",
        "-movflags", "+faststart", "-shortest", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    t_s1_end = cfg["t_s1_end"]
    t_s2_end = cfg["t_s2_end"]
    t_s3_end = cfg["t_s3_end"]
    t_play = cfg["t_play"]

    for f_idx in range(total_frames):
        t = f_idx / FPS
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov, "RGBA")

        # Ambient floating particles
        for px, py, rad, spd, ph, col in particles:
            cx_p = (px + math.sin(t * 0.45 + ph) * 28) % W
            cy_p = (py - t * spd) % H
            d.ellipse(
                [cx_p - rad, cy_p - rad, cx_p + rad, cy_p + rad],
                fill=alpha_c(col, 0.14 + 0.12 * math.sin(t * 1.8 + ph)),
            )

        # Top progress bar & Q15 badge
        d.rectangle([0, 0, W, 6], fill=(22, 33, 56, 200))
        d.rectangle([0, 0, int(W * clamp(t / dur)), 6], fill=CYAN + (255,))
        draw_glow_box(d, (56, 30, 385, 74), 22, (15, 25, 48), (45, 75, 115), alpha=0.92, border_w=2)
        d.ellipse([74, 46, 86, 58], fill=CYAN + (255,))
        d.text((98, 40), f"Q{qn:02d}  |  INTERVIEW GUIDE", font=get_font(FONT_MONO, 20), fill=WHITE + (235,))

        # Top-right 3-step HUD (visible during P03-P05)
        if t_s2_end - 0.05 <= t < t_s3_end + 0.1:
            ha = ease_out_cubic(prog(t, t_s2_end - 0.05, 0.30)) * (
                1.0 - prog(t, t_s3_end - 0.35, 0.35) if t > t_s3_end - 0.35 else 1.0
            )
            pw = 252
            sx = W - (3 * pw + 2 * 16) - 56
            for lbl, s0, s1, col in cfg["hud_steps"]:
                act, done = (s0 <= t <= s1), (t > s1)
                bg = (col[0] // 5, col[1] // 5, col[2] // 5) if act else (14, 22, 40)
                bd = col if act else ((col[0] // 2, col[1] // 2, col[2] // 2) if done else CARD_BORDER)
                tc = WHITE if act else (col if done else SLATE)
                draw_glow_box(d, (sx, 30, sx + pw, 74), 22, bg, bd, alpha=ha, border_w=2, glow_rgb=col if act else None)
                draw_centered_text(d, sx + pw / 2, 52, lbl, get_font(FONT_BOLD, 16), alpha_c(tc, ha))
                sx += pw + 16

        # SCENE 1 (0.00-7.20s, P01): Interviewer Bubble + Crimson Warning Card + Vector X Slash
        if t < t_s1_end + 0.08:
            fo = 1.0 - prog(t, t_s1_end - 0.30, 0.32) if t > t_s1_end - 0.30 else 1.0
            shift = ease_out_cubic(prog(t, cfg["t_shift"], 0.40))
            lcx = 960 - shift * 430
            p_int = ease_out_back(prog(t, 0.15, 0.28))
            if p_int > 0.01:
                a = clamp(p_int) * fo
                draw_glow_box(d, (lcx - 190, 186, lcx + 190, 274), 44, (16, 28, 52), CYAN, alpha=a, border_w=2, glow_rgb=CYAN)
                draw_icon_person(d, lcx - 135, 230, 26, CYAN, a)
                d.text((lcx - 90, 214), "INTERVIEWER", font=get_font(FONT_BOLD, 26), fill=alpha_c(WHITE, a))
            if t >= cfg["t_q_show"]:
                a = clamp(ease_out_back(prog(t, cfg["t_q_show"], 0.28))) * fo
                draw_glow_box(d, (lcx - 335, 325, lcx + 335, 585), 30, CARD_BG, CYAN, alpha=a, border_w=3, glow_rgb=CYAN)
                d.polygon([(lcx - 18, 325), (lcx + 18, 325), (lcx, 303)], fill=alpha_c(CYAN, a))
                draw_centered_text(d, lcx, 415, cfg["q_line1"], get_font(FONT_BLACK, 50), alpha_c(WHITE, a))
                draw_centered_text(d, lcx, 495, cfg["q_line2"], get_font(FONT_BLACK, 50), alpha_c(GOLD, a))
            if t >= cfg["t_bad_show"]:
                an = clamp(ease_out_back(prog(t, cfg["t_bad_show"], 0.28))) * fo
                rcx = 1390
                rx0, ry0, rx1, ry1 = rcx - 355, 245, rcx + 355, 640
                draw_glow_box(d, (rx0, ry0, rx1, ry1), 30, (34, 14, 24), CRIMSON, alpha=an, border_w=3, glow_rgb=CRIMSON)
                draw_glow_box(d, (rcx - 190, ry0 - 25, rcx + 190, ry0 + 25), 25, CRIMSON_DARK, CRIMSON, alpha=an, border_w=2)
                vx = rcx - 140
                d.line([(vx - 8, ry0 - 8), (vx + 8, ry0 + 8)], fill=alpha_c(CRIMSON, an), width=4)
                d.line([(vx + 8, ry0 - 8), (vx - 8, ry0 + 8)], fill=alpha_c(CRIMSON, an), width=4)
                d.text((rcx - 110, ry0 - 15), cfg["bad_hdr"], font=get_font(FONT_BLACK, 24), fill=alpha_c(WHITE, an))
                if t >= cfg["t_bad1"]:
                    a1 = clamp(ease_out_back(prog(t, cfg["t_bad1"], 0.24))) * fo
                    draw_glow_box(d, (rcx - 295, 355, rcx + 295, 445), 18, (56, 18, 32), CRIMSON, alpha=a1, border_w=2)
                    draw_centered_text(d, rcx, 400, cfg["bad_1"], get_font(FONT_BLACK, 31), alpha_c(WHITE, a1))
                if t >= cfg["t_bad2"]:
                    a2 = clamp(ease_out_back(prog(t, cfg["t_bad2"], 0.24))) * fo
                    draw_glow_box(d, (rcx - 295, 475, rcx + 295, 565), 18, (56, 18, 32), CRIMSON, alpha=a2, border_w=2)
                    draw_centered_text(d, rcx, 520, cfg["bad_2"], get_font(FONT_BLACK, 32), alpha_c(GOLD, a2))
                if t >= cfg["t_slash"]:
                    ps = ease_out_cubic(prog(t, cfg["t_slash"], 0.28))
                    s1, s2 = clamp(ps * 2.0), clamp((ps - 0.5) * 2.0)
                    sx0_l, sy0_l, sx1_l, sy1_l = rx0 + 48, ry0 + 60, rx1 - 48, ry1 - 44
                    d.line(
                        [(sx0_l, sy0_l), (sx0_l + (sx1_l - sx0_l) * s1, sy0_l + (sy1_l - sy0_l) * s1)],
                        fill=alpha_c(CRIMSON, 0.88 * fo),
                        width=10,
                    )
                    if s2 > 0.01:
                        d.line(
                            [(sx1_l, sy0_l), (sx1_l - (sx1_l - sx0_l) * s2, sy0_l + (sy1_l - sy0_l) * s2)],
                            fill=alpha_c(CRIMSON, 0.88 * fo),
                            width=10,
                        )

        # SCENE 2 (7.20-13.95s, P02): Glowing Gold Hero Panel
        if t_s1_end <= t < t_s2_end + 0.08:
            fi = ease_out_cubic(prog(t, t_s1_end, 0.26))
            fo = 1.0 - prog(t, t_s2_end - 0.30, 0.32) if t > t_s2_end - 0.30 else 1.0
            a_s = fi * fo
            draw_glow_box(d, (230, 325, 1690, 610), 34, CARD_BG, GOLD, alpha=a_s, border_w=4, glow_rgb=GOLD)
            draw_icon_target(d, 960, 405, 42, GOLD, a_s)
            if t >= cfg["t_s2_main"]:
                am1 = clamp(ease_out_back(prog(t, cfg["t_s2_main"], 0.24))) * fo
                draw_centered_text(d, 960, 492, cfg["s2_line1"], get_font(FONT_BLACK, 46), alpha_c(WHITE, am1))
            if t >= cfg["t_s2_sub"]:
                am2 = clamp(ease_out_back(prog(t, cfg["t_s2_sub"], 0.24))) * fo
                draw_centered_text(d, 960, 558, cfg["s2_line2"], get_font(FONT_BLACK, 36), alpha_c(GOLD, am2))

        # SCENE 3 (13.95-33.85s, P03-P05): 3-Part Structure (ZERO premature text on unlit pillars!)
        if t_s2_end - 0.05 <= t < t_s3_end + 0.08:
            fo = 1.0 - prog(t, t_s3_end - 0.35, 0.38) if t > t_s3_end - 0.35 else 1.0
            pt = ease_out_back(prog(t, t_s2_end, 0.30))
            draw_centered_text(
                d, 960, 145 + (1 - pt) * 16, "3-PART STRUCTURE", get_font(FONT_BLACK, 52), alpha_c(WHITE, clamp(pt) * fo)
            )

            col_w, gap = 530, 55
            sx0 = (W - (3 * col_w + 2 * gap)) / 2
            py0, py1 = 218, 795
            pillars = cfg["pillars"]

            # Animated connector beams
            if t >= pillars[1]["t_on"]:
                b12 = ease_out_cubic(prog(t, pillars[1]["t_on"], 0.34))
                d.line([(sx0 + col_w, 330), (sx0 + col_w + gap * b12, 330)], fill=alpha_c(EMERALD, fo), width=6)
            if t >= pillars[2]["t_on"]:
                b23 = ease_out_cubic(prog(t, pillars[2]["t_on"], 0.34))
                xa = sx0 + 2 * col_w + gap
                d.line([(xa, 330), (xa + gap * b23, 330)], fill=alpha_c(VIOLET, fo), width=6)

            for idx, pil in enumerate(pillars):
                ps = ease_out_back(prog(t, t_s2_end + 0.16 + idx * 0.18, 0.26))
                if ps <= 0.01:
                    continue
                x0 = sx0 + idx * (col_w + gap)
                x1 = x0 + col_w
                col, dk = pil["col"], pil["dk"]
                act = pil["t_on"] <= t < pil["t_end"]
                lit = t >= pil["t_on"]
                a = clamp(ps) * fo * (1.0 if act else (0.78 if lit else 0.45))
                bd = col if lit else CARD_BORDER
                draw_glow_box(
                    d, (x0, py0, x1, py1), 28, CARD_BG, bd, alpha=a, border_w=4 if act else 2, glow_rgb=col if act else None
                )
                draw_glow_box(
                    d, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, dk if lit else (24, 34, 58), bd, alpha=a, border_w=2
                )
                draw_centered_text(d, x0 + 68, py0 + 52, f"0{idx + 1}", get_font(FONT_BLACK, 30), alpha_c(col if lit else SLATE, a))

                if t >= pil["t_hdr"]:
                    d.multiline_text(
                        (x0 + 128, py0 + 24), pil["hdr"], font=get_font(FONT_BLACK, 31), fill=alpha_c(WHITE, a), spacing=4
                    )

                # Sub-card 1
                if t >= pil["b1_t"]:
                    pb = ease_out_back(prog(t, pil["b1_t"], 0.24))
                    ab = clamp(pb) * a
                    by = py0 + 175 + (1 - pb) * 18
                    draw_glow_box(d, (x0 + 28, by, x1 - 28, by + 145), 20, (16, 30, 54), col, alpha=ab, border_w=2)
                    pil["b1_icon"](d, x0 + 96, by + 72, 34, col, ab)
                    d.multiline_text(
                        (x0 + 158, by + 38), pil["b1_txt"], font=get_font(FONT_BOLD, 27), fill=alpha_c(WHITE, ab), spacing=6
                    )

                # Sub-card 2
                if t >= pil["b2_t"]:
                    pb = ease_out_back(prog(t, pil["b2_t"], 0.24))
                    ab = clamp(pb) * a
                    by = py0 + 352 + (1 - pb) * 18
                    b2_col = GOLD if idx == 2 else col
                    draw_glow_box(d, (x0 + 28, by, x1 - 28, by + 155), 20, (16, 30, 54), b2_col, alpha=ab, border_w=2)
                    pil["b2_icon"](d, x0 + 96, by + 78, 34, b2_col, ab)
                    d.multiline_text(
                        (x0 + 158, by + 40), pil["b2_txt"], font=get_font(FONT_BOLD, 27), fill=alpha_c(WHITE, ab), spacing=6
                    )

        # SCENE 4 (33.85-39.90s, P06-P07): 3 Stacked Glowing Summary Pills -> Hero Gold CTA Card
        if t >= t_s3_end:
            if t < t_play + 0.05:
                pf = 1.0 - prog(t, t_play - 0.35, 0.35) if t > t_play - 0.35 else 1.0
                for lbl, ts, col, cy in cfg["pills"]:
                    pp = ease_out_back(prog(t, ts, 0.24))
                    if pp > 0.01:
                        ap = clamp(pp) * pf
                        x0, y0, x1, y1 = 960 - 390, cy - 56 + (1 - pp) * 22, 960 + 390, cy + 56 + (1 - pp) * 22
                        draw_glow_box(d, (x0, y0, x1, y1), 56, CARD_BG, col, alpha=ap, border_w=4, glow_rgb=col)
                        draw_icon_check(d, x0 + 78, (y0 + y1) / 2, 30, col, ap)
                        d.text((x0 + 145, (y0 + y1) / 2 - 26), lbl, font=get_font(FONT_BLACK, 46), fill=alpha_c(WHITE, ap))
            if t >= t_play:
                pe = ease_out_back(prog(t, t_play, 0.28))
                ae = clamp(pe)
                cx, cy = 960, 440 + (1 - pe) * 24
                draw_glow_box(d, (cx - 480, cy - 125, cx + 480, cy + 125), 36, (18, 28, 56), GOLD, alpha=ae, border_w=4, glow_rgb=GOLD)
                pr = 44 * (1.0 + 0.06 * math.sin((t - t_play) * 9.0))
                pcx = cx - 355
                d.ellipse([pcx - pr, cy - pr, pcx + pr, cy + pr], fill=alpha_c(GOLD, ae))
                d.polygon([(pcx - 12, cy - 20), (pcx - 12, cy + 20), (pcx + 22, cy)], fill=alpha_c(BG_TOP, ae))
                d.multiline_text(
                    (cx - 270, cy - 58), "NOW, LET'S TAKE\nAN EXAMPLE", font=get_font(FONT_BLACK, 52), fill=alpha_c(WHITE, ae), spacing=8
                )

        draw_kinetic_captions(d, t, phrase_words)
        proc.stdin.write(Image.alpha_composite(base_bg, ov).convert("RGB").tobytes())

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on Q{qn}")

    # 6-frame QA contact sheet
    imgs = []
    for i, ts in enumerate(cfg["qa_stamps"]):
        p = f"{qa_dir}/f{i}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", out_mp4, "-vframes", "1", "-q:v", "2", p],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        imgs.append(Image.open(p).resize((960, 540), Image.LANCZOS))
    sheet = Image.new("RGB", (1920, 1620), (0, 0, 0))
    for i, im in enumerate(imgs):
        r, c = divmod(i, 2)
        sheet.paste(im, (c * 960, r * 540))
    qa_p = f"{qa_dir}/qa_q{qn:02d}_30s_v6.png"
    sheet.save(qa_p)
    print(f"[DONE] Q{qn:02d} 30s -> {out_mp4} ({dur:.2f}s) | QA={qa_p}", flush=True)


def main():
    base_bg = make_base_bg()

    Q15_CFG = {
        "q_num": 15,
        "wav": f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q15_explainer_30s_puck.wav",
        "out_base": "q15_prioritizing_deadlines_animation_30s",
        "phrases": [
            ("P01", 0.00, 6.89, "When an interviewer asks how you prioritize multiple deadlines, never say you just work longer hours."),
            ("P02", 7.52, 13.36, "Hiring managers want a calm, repeatable decision system that protects quality every week."),
            ("P03", 14.52, 20.23, "First, rank every task by urgency and impact, clearing teammate blockers right away."),
            ("P04", 21.21, 26.32, "Second, protect focused time blocks on your calendar to finish deep engineering work."),
            ("P05", 27.40, 33.47, "Third, communicate early and transparently whenever two high-priority deadlines start to clash."),
            ("P06", 34.27, 37.79, "Keep your approach structured, transparent, and reliable."),
            ("P07", 38.81, 39.71, "Now, let's take an example."),
        ],
        # Scene 1 timings (0.00-7.20s, P01)
        "t_q_show": 1.95,
        "t_shift": 4.30,
        "t_bad_show": 4.53,
        "t_bad1": 5.40,
        "t_bad2": 6.15,
        "t_slash": 6.45,
        "t_s1_end": 7.20,
        "q_line1": "“PRIORITIZE",
        "q_line2": "DEADLINES?”",
        "bad_hdr": "NEVER SAY THIS",
        "bad_1": "JUST WORK LONGER HOURS",
        "bad_2": "NO REAL SYSTEM",
        # Scene 2 timings (7.20-13.95s, P02)
        "t_s2_main": 8.65,
        "t_s2_sub": 11.15,
        "t_s2_end": 13.95,
        "s2_line1": "REPEATABLE DECISION SYSTEM",
        "s2_line2": "CALM EXECUTION   +   PROTECTS QUALITY",
        # Scene 3 timings (13.95-33.85s, P03-P05)
        "t_s3_end": 33.85,
        "hud_steps": [
            ("01 URGENCY & IMPACT", 14.52, 21.15, CYAN),
            ("02 FOCUS BLOCKS", 21.21, 27.32, EMERALD),
            ("03 EARLY UPDATES", 27.40, 33.80, VIOLET),
        ],
        "pillars": [
            {
                "col": CYAN,
                "dk": CYAN_DARK,
                "t_on": 14.52,
                "t_end": 21.15,
                "t_hdr": 14.76,
                "hdr": "URGENCY &\nIMPACT",
                "b1_t": 14.85,
                "b1_icon": draw_icon_bars,
                "b1_txt": "RANK EVERY\nTASK",
                "b2_t": 17.88,
                "b2_icon": draw_icon_bolt,
                "b2_txt": "CLEAR TEAM\nBLOCKERS",
            },
            {
                "col": EMERALD,
                "dk": EMERALD_DARK,
                "t_on": 21.21,
                "t_end": 27.32,
                "t_hdr": 22.00,
                "hdr": "FOCUS\nBLOCKS",
                "b1_t": 22.35,
                "b1_icon": draw_icon_calendar,
                "b1_txt": "PROTECT\nCALENDAR",
                "b2_t": 24.92,
                "b2_icon": draw_icon_code,
                "b2_txt": "DEEP ENGINEERING\nWORK",
            },
            {
                "col": VIOLET,
                "dk": VIOLET_DARK,
                "t_on": 27.40,
                "t_end": 33.85,
                "t_hdr": 27.60,
                "hdr": "EARLY\nUPDATES",
                "b1_t": 27.75,
                "b1_icon": draw_icon_chat,
                "b1_txt": "COMMUNICATE\nEARLY",
                "b2_t": 31.30,
                "b2_icon": draw_icon_clock,
                "b2_txt": "WHEN DEADLINES\nCLASH",
            },
        ],
        # Scene 4 timings (33.85-39.90s, P06-P07)
        "t_play": 38.30,
        "pills": [
            ("STRUCTURED", 34.92, EMERALD, 275),
            ("TRANSPARENT", 35.54, CYAN, 445),
            ("RELIABLE", 37.21, GOLD, 615),
        ],
        # Synchronized SFX
        "whooshes": [4.53, 7.20, 13.95, 21.21, 27.40, 33.85, 38.30],
        "ticks": [1.95, 5.40, 6.45, 11.15, 14.85, 17.88, 22.35, 24.92, 27.75, 31.30, 34.92, 35.54, 37.21],
        # 6-frame QA contact sheet timestamps covering every scene & sync check
        "qa_stamps": [6.70, 12.10, 19.20, 25.60, 37.45, 39.35],
    }

    render_question_doc(Q15_CFG, base_bg)


if __name__ == "__main__":
    main()
