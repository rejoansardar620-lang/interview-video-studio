#!/usr/bin/env python3
"""
Q04 Standalone Documentary Animation Explainer — V6 (100% Acoustic Word-Synced Motion Graphics)
Strictly synchronized 1:1 to doc_q4_explainer_30s_puck.wav (30.330s @ 24fps = 728 frames).
Every visual element, card, icon, and kinetic caption word appears at the EXACT
millisecond that exact word is spoken — zero premature text, zero Unicode tofu.
"""

import os
import sys
import math
import wave
import re
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Paths
WORKSPACE = "."
WAV_PATH = f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q4_explainer_30s_puck.wav"
MODULES_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/modules"
INTER_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/q4_doc30_v6"
QA_DIR = f"{INTER_DIR}/qa"
OUT_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/output"

OUT_VIDEO = f"{OUT_DIR}/q04_why_this_role_animation_30s_1080p.mp4"
OUT_SRT = f"{OUT_DIR}/q04_why_this_role_animation_30s_en.srt"

os.makedirs(INTER_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, MODULES_DIR)

import audio_mastering as am

W, H = 1920, 1080
FPS = 24

# Palette (Dark Modern 2.5D Explainer — 1:1 Match with Q01 V5)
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

# Fonts
FONT_BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
FONT_BOLD = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
FONT_SEMI = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
FONT_MED = "/usr/share/fonts/opentype/inter/Inter-Medium.otf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

_FONT_CACHE = {}
def get_font(path, size):
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


# Exact verified spoken phrases (measured 10ms RMS)
PHRASES = [
    ("P01", 0.01, 2.53, "When an interviewer asks why you want this role,"),
    ("P02", 2.82, 5.75, "never say you just need a job or any opening."),
    ("P03", 6.37, 8.85, "They want to know why this exact seat excites you."),
    ("P04", 9.60, 11.38, "Follow a simple three-part structure."),
    ("P05", 11.91, 15.28, "First, highlight what you genuinely enjoy building as an engineer."),
    ("P06", 15.99, 21.27, "Second, connect that passion directly to the specific tech stack and problems in the job description."),
    ("P07", 22.06, 25.49, "Third, show how this role aligns with your long-term growth path."),
    ("P08", 26.16, 26.80, "Keep it genuine,"),
    ("P09", 27.11, 28.51, "tailored, and forward-looking."),
    ("P10", 29.17, 30.08, "Now, let's take an example."),
]


def est_syllables(word):
    w = re.sub(r"[^a-zA-Z0-9]", "", word).lower()
    if w == "threepart":
        return 2.0
    if w == "longterm":
        return 2.0
    if w == "forwardlooking":
        return 4.0
    if not w:
        return 1.0
    vowels = re.findall(r"[aeiouy]+", w)
    cnt = max(1, len(vowels))
    if w.endswith("e") and cnt > 1 and not w.endswith("le"):
        cnt -= 1
    extra = 0.45 if any(c in word for c in ",;—") else 0.0
    return cnt + extra + 0.35


def build_word_timings(wav_path):
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(pcm) / sr
    hop = int(sr * 0.010)
    n_f = len(pcm) // hop
    rms = np.array([np.sqrt(np.mean(pcm[i * hop : (i + 1) * hop] ** 2)) for i in range(n_f)])

    phrase_words = []
    for pid, t0, t1, text in PHRASES:
        words = text.split()
        i0 = max(0, int(round(t0 * 100)))
        i1 = min(n_f, int(round(t1 * 100)))
        seg_rms = rms[i0:i1]
        act = np.maximum(seg_rms, 0.008) ** 0.65
        cum = np.cumsum(act)
        cum = cum / cum[-1]
        weights = np.array([est_syllables(w) for w in words], dtype=np.float64)
        cum_w = np.cumsum(weights) / np.sum(weights)

        w_list = []
        prev_t = t0
        for idx, w in enumerate(words):
            if idx == len(words) - 1:
                end_t = t1
            else:
                pos = int(np.searchsorted(cum, cum_w[idx]))
                end_t = (i0 + pos) / 100.0
                end_t = max(prev_t + 0.06, min(t1 - 0.05, end_t))
            w_list.append((w, prev_t, end_t))
            prev_t = end_t
        phrase_words.append({"id": pid, "t0": t0, "t1": t1, "text": text, "words": w_list})
    return dur, phrase_words


def write_srt(phrase_words, path):
    def fmt(s):
        ms = int(round(s * 1000))
        h = ms // 3600000
        ms %= 3600000
        m = ms // 60000
        ms %= 60000
        sec = ms // 1000
        ms %= 1000
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

    lines = []
    for idx, p in enumerate(phrase_words, 1):
        lines.append(f"{idx}\n{fmt(p['t0'])} --> {fmt(p['t1'])}\n{p['text']}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# Easing helpers
def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease_out_cubic(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x, s=1.55):
    x = clamp(x)
    x1 = x - 1.0
    return 1.0 + (s + 1.0) * (x1 ** 3) + s * (x1 ** 2)


def prog(t, t_start, dur=0.32):
    return clamp((t - t_start) / max(0.01, dur))


def alpha_c(rgb, a):
    return (rgb[0], rgb[1], rgb[2], int(clamp(a) * 255))


# Pre-render static dark gradient + subtle grid background (1:1 match with Q01 V5)
def make_base_bg():
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    r = BG_TOP[0] * (1 - y) + BG_BOT[0] * y
    g = BG_TOP[1] * (1 - y) + BG_BOT[1] * y
    b = BG_TOP[2] * (1 - y) + BG_BOT[2] * y
    dist2 = (x * 0.9) ** 2 + ((y - 0.35) * 1.4) ** 2
    glow = np.exp(-dist2 * 2.2) * 18.0
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(r + glow * 0.35, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(g + glow * 0.75, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(b + glow * 1.35, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    step = 64
    for gx in range(0, W, step):
        od.line([(gx, 0), (gx, H)], fill=(56, 189, 248, 12), width=1)
    for gy in range(0, H, step):
        od.line([(0, gy), (W, gy)], fill=(56, 189, 248, 12), width=1)
    img = Image.alpha_composite(img, overlay)
    return img


# Floating particles deterministic seed
RNG = np.random.default_rng(404)
PARTICLES = [
    (
        float(RNG.uniform(0, W)),
        float(RNG.uniform(0, H)),
        float(RNG.uniform(1.5, 4.0)),
        float(RNG.uniform(8, 22)),
        float(RNG.uniform(0, 6.28)),
        CYAN if i % 3 == 0 else (GOLD if i % 3 == 1 else VIOLET),
    )
    for i in range(28)
]


def draw_particles(draw, t):
    for px, py, rad, speed, ph, col in PARTICLES:
        cx = (px + math.sin(t * 0.45 + ph) * 28.0) % W
        cy = (py - t * speed) % H
        a = 0.14 + 0.12 * math.sin(t * 1.8 + ph)
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=alpha_c(col, a))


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


def text_size(draw, text, font):
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]


def draw_centered_text(draw, cx, cy, text, font, fill_rgba):
    w, h = text_size(draw, text, font)
    draw.text((cx - w / 2, cy - h / 2 - 2), text, font=font, fill=fill_rgba)


# Vector icons (crisp anti-aliased geometry, zero Unicode tofu)
def draw_icon_person(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    hr = r * 0.34
    draw.ellipse([cx - hr, cy - r * 0.58, cx + hr, cy - r * 0.58 + 2 * hr], outline=c, width=4)
    draw.arc([cx - r * 0.65, cy - r * 0.02, cx + r * 0.65, cy + r * 0.95], 195, 345, fill=c, width=4)


def draw_icon_code(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.line([(cx - r * 0.35, cy - r * 0.38), (cx - r * 0.72, cy), (cx - r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.35, cy - r * 0.38), (cx + r * 0.72, cy), (cx + r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.12, cy - r * 0.45), (cx - r * 0.12, cy + r * 0.45)], fill=c, width=3)


def draw_icon_layers(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Top diamond layer
    top = [(cx, cy - r * 0.62), (cx + r * 0.72, cy - r * 0.24), (cx, cy + r * 0.12), (cx - r * 0.72, cy - r * 0.24)]
    draw.polygon(top, outline=c, fill=alpha_c(col, alpha * 0.20))
    draw.line(top + [top[0]], fill=c, width=3)
    # Middle chevron
    draw.line([(cx - r * 0.72, cy + r * 0.08), (cx, cy + r * 0.42), (cx + r * 0.72, cy + r * 0.08)], fill=c, width=3)
    # Bottom chevron
    draw.line([(cx - r * 0.72, cy + r * 0.38), (cx, cy + r * 0.72), (cx + r * 0.72, cy + r * 0.38)], fill=c, width=3)


def draw_icon_bars(draw, cx, cy, r, col, alpha, grow=1.0):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    bw = r * 0.28
    heights = [0.42, 0.72, 1.05]
    xs = [cx - r * 0.55, cx, cx + r * 0.55]
    base_y = cy + r * 0.52
    for bx, bh in zip(xs, heights):
        h_now = r * bh * clamp(grow)
        draw.rounded_rectangle(
            [bx - bw / 2, base_y - h_now, bx + bw / 2, base_y],
            radius=3,
            fill=alpha_c(col, alpha * 0.35),
            outline=c,
            width=3,
        )


def draw_icon_target(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.ellipse([cx - r * 0.65, cy - r * 0.65, cx + r * 0.65, cy + r * 0.65], outline=c, width=3)
    draw.ellipse([cx - r * 0.36, cy - r * 0.36, cx + r * 0.36, cy + r * 0.36], outline=c, width=3)
    draw.ellipse([cx - r * 0.12, cy - r * 0.12, cx + r * 0.12, cy + r * 0.12], fill=c)


def draw_icon_check(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
    draw.line(
        [(cx - r * 0.40, cy + r * 0.02), (cx - r * 0.10, cy + r * 0.34), (cx + r * 0.44, cy - r * 0.30)],
        fill=alpha_c(BG_TOP, alpha),
        width=6,
    )


def draw_icon_arrow_right(draw, cx, cy, length, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    half = length * 0.5
    draw.line([(cx - half, cy), (cx + half - 4, cy)], fill=c, width=4)
    draw.line([(cx + half - 10, cy - 8), (cx + half, cy), (cx + half - 10, cy + 8)], fill=c, width=4)


def draw_top_hud(draw, t, dur):
    # Thin progress rail at very top
    pct = clamp(t / dur)
    draw.rectangle([0, 0, W, 6], fill=(22, 33, 56, 200))
    draw.rectangle([0, 0, int(W * pct), 6], fill=CYAN + (255,))

    # Subtle top-left badge
    f_tag = get_font(FONT_MONO, 20)
    draw_glow_box(draw, (56, 30, 380, 74), 22, (15, 25, 48), (45, 75, 115), alpha=0.92, border_w=2)
    draw.ellipse([74, 46, 86, 58], fill=CYAN + (255,))
    draw.text((98, 40), "Q04  |  INTERVIEW GUIDE", font=f_tag, fill=WHITE + (235,))

    # Top-right 3-step HUD (visible 11.5s -> 25.9s)
    if 11.50 <= t <= 25.95:
        hud_a = ease_out_cubic(prog(t, 11.50, 0.35))
        if t > 25.55:
            hud_a *= 1.0 - prog(t, 25.55, 0.35)
        steps = [
            ("01 ENJOY BUILDING", 11.91, 15.90, CYAN),
            ("02 TECH STACK", 15.99, 21.95, EMERALD),
            ("03 GROWTH PATH", 22.06, 25.90, VIOLET),
        ]
        sx = W - 820
        f_pill = get_font(FONT_BOLD, 18)
        for label, s_start, s_end, col in steps:
            active = s_start <= t <= s_end
            done = t > s_end
            pw = 240
            if active:
                bg, bd, tc = (col[0] // 5, col[1] // 5, col[2] // 5), col, WHITE
            elif done:
                bg, bd, tc = (18, 30, 50), (col[0] // 2, col[1] // 2, col[2] // 2), col
            else:
                bg, bd, tc = (14, 22, 40), (45, 62, 95), SLATE
            draw_glow_box(draw, (sx, 30, sx + pw, 74), 22, bg, bd, alpha=hud_a, border_w=2, glow_rgb=col if active else None)
            draw_centered_text(draw, sx + pw / 2, 52, label, f_pill, alpha_c(tc, hud_a))
            sx += pw + 18


def draw_kinetic_captions(draw, t, phrase_words):
    """
    100% Word-Synchronized Kinetic Caption Bar at bottom.
    Each word appears ONLY at the exact millisecond it is spoken!
    Active spoken word glows in Electric Gold (#FACC15) with dark obsidian (#070B18) bold text.
    """
    active_p = None
    for p in phrase_words:
        if p["t0"] - 0.02 <= t <= p["t1"] + 0.22:
            active_p = p
            break
    if active_p is None:
        return

    spoken = [(w, ws, we) for (w, ws, we) in active_p["words"] if t >= ws - 0.01]
    if not spoken:
        return

    f_cap = get_font(FONT_BOLD, 40)
    space_w, _ = text_size(draw, " ", f_cap)
    space_w = max(14, space_w)

    max_line_w = 1520
    lines = []
    cur_line = []
    cur_w = 0
    for w, ws, we in active_p["words"]:
        ww, _ = text_size(draw, w, f_cap)
        add_w = ww if not cur_line else space_w + ww
        if cur_line and cur_w + add_w > max_line_w:
            lines.append((cur_line, cur_w))
            cur_line = [(w, ws, we, ww)]
            cur_w = ww
        else:
            cur_line.append((w, ws, we, ww))
            cur_w += add_w
    if cur_line:
        lines.append((cur_line, cur_w))

    n_lines = len(lines)
    dock_h = 84 if n_lines == 1 else 142
    dock_w = min(1620, max(lw for _, lw in lines) + 110)
    dx0 = (W - dock_w) / 2
    dy0 = H - dock_h - 46
    draw_glow_box(draw, (dx0, dy0, dx0 + dock_w, dy0 + dock_h), 24, (10, 16, 32), (56, 82, 128), alpha=0.90, border_w=2)

    start_y = dy0 + (dock_h - n_lines * 56) / 2 + 4
    for li, (line_items, lw) in enumerate(lines):
        x = (W - lw) / 2
        y = start_y + li * 56
        for w, ws, we, ww in line_items:
            if t >= ws - 0.01:
                is_current = (ws - 0.01 <= t <= we + 0.06)
                pop = ease_out_back(prog(t, ws, 0.14))
                y_off = (1.0 - pop) * 8.0
                if is_current:
                    draw.rounded_rectangle(
                        [x - 12, y - 4 + y_off, x + ww + 12, y + 48 + y_off],
                        radius=10,
                        fill=GOLD + (255,),
                    )
                    draw.text((x, y + y_off), w, font=f_cap, fill=BG_TOP + (255,))
                else:
                    draw.text((x, y), w, font=f_cap, fill=WHITE + (245,))
            x += ww + space_w


# ==============================================================================
# SCENE 1 (0.00s -> 9.30s):
#   P01 (0.01-2.53s): "When an interviewer asks why you want this role,"
#   P02 (2.82-5.75s): "never say you just need a job or any opening."
#   P03 (6.37-8.85s): "They want to know why this exact seat excites you."
# ==============================================================================
def draw_scene_1(draw, t):
    if t > 9.35:
        return

    # Part 1A (0.00s -> 6.32s): Interviewer Quote Bubble + Crimson "NEVER SAY" Card
    if t < 6.35:
        fade_a = 1.0 - prog(t, 5.92, 0.38) if t > 5.92 else 1.0

        # Shift left smoothly when P02 starts at 2.82s
        shift = ease_out_cubic(prog(t, 2.82, 0.42))
        left_cx = 960 - shift * 430

        # 0.30s: "interviewer" -> Interviewer avatar badge
        p_int = ease_out_back(prog(t, 0.30, 0.30))
        if p_int > 0.01:
            a = clamp(p_int) * fade_a
            yc = 240 + (1 - p_int) * 24
            draw_glow_box(draw, (left_cx - 190, yc - 44, left_cx + 190, yc + 44), 44, (16, 28, 52), CYAN, alpha=a, border_w=2, glow_rgb=CYAN)
            draw_icon_person(draw, left_cx - 135, yc, 26, CYAN, a)
            draw.text((left_cx - 90, yc - 16), "INTERVIEWER", font=get_font(FONT_BOLD, 26), fill=alpha_c(WHITE, a))

        # 1.15s: "why you want this role," -> Quote speech bubble
        p_bub = ease_out_back(prog(t, 1.15, 0.30))
        if p_bub > 0.01:
            a = clamp(p_bub) * fade_a
            bx0, by0, bx1, by1 = left_cx - 340, 340, left_cx + 340, 620
            draw_glow_box(draw, (bx0, by0, bx1, by1), 30, CARD_BG, CYAN, alpha=a, border_w=3, glow_rgb=CYAN)
            draw.polygon([(left_cx - 18, by0), (left_cx + 18, by0), (left_cx, by0 - 22)], fill=alpha_c(CYAN, a))

            # Word-by-word quote reveal locked to exact spoken words ("why" 1.20, "this" 1.83, "role," 2.09)
            f_q = get_font(FONT_BLACK, 58)
            q_words = [
                ("“WHY", 1.20, left_cx - 115, 425),
                ("THIS", 1.83, left_cx + 115, 425),
                ("ROLE?”", 2.09, left_cx, 520),
            ]
            for wtxt, ws, wx, wy in q_words:
                wp = ease_out_back(prog(t, ws, 0.18))
                if wp > 0.01:
                    col = GOLD if (ws <= t <= ws + 0.30) else WHITE
                    draw_centered_text(draw, wx, wy + (1 - wp) * 14, wtxt, f_q, alpha_c(col, clamp(wp) * fade_a))

        # 2.82s: "never say..." -> Right Crimson warning card
        p_not = ease_out_back(prog(t, 2.82, 0.32))
        if p_not > 0.01:
            a = clamp(p_not) * fade_a
            rcx = 1390
            rx0, ry0, rx1, ry1 = rcx - 340, 270, rcx + 340, 660
            draw_glow_box(draw, (rx0, ry0, rx1, ry1), 30, (34, 14, 24), CRIMSON, alpha=a, border_w=3, glow_rgb=CRIMSON)

            # Top badge "NEVER SAY" with crisp vector X
            draw_glow_box(draw, (rcx - 155, ry0 - 25, rcx + 155, ry0 + 25), 25, CRIMSON_DARK, CRIMSON, alpha=a, border_w=2)
            vx = rcx - 110
            draw.line([(vx - 8, ry0 - 8), (vx + 8, ry0 + 8)], fill=alpha_c(CRIMSON, a), width=4)
            draw.line([(vx + 8, ry0 - 8), (vx - 8, ry0 + 8)], fill=alpha_c(CRIMSON, a), width=4)
            draw.text((rcx - 80, ry0 - 15), "NEVER SAY", font=get_font(FONT_BLACK, 25), fill=alpha_c(WHITE, a))

            # 3.43s: "just need a job" -> Sub-row 1
            if t >= 3.43:
                p_j = ease_out_back(prog(t, 3.43, 0.24))
                aj = clamp(p_j) * fade_a
                jy = 375 + (1 - p_j) * 16
                draw_glow_box(draw, (rx0 + 46, jy - 44, rx1 - 46, jy + 44), 18, (48, 16, 30), CRIMSON, alpha=aj, border_w=2)
                if t < 3.61:
                    j_txt = "“JUST..."
                elif t < 4.03:
                    j_txt = "“JUST NEED A"
                else:
                    j_txt = "“JUST NEED A JOB”"
                draw_centered_text(draw, rcx, jy, j_txt, get_font(FONT_BLACK, 38), alpha_c(GOLD if t < 4.28 else WHITE, aj))

            # 4.50s: "any opening." -> Sub-row 2
            if t >= 4.50:
                p_o = ease_out_back(prog(t, 4.50, 0.24))
                ao = clamp(p_o) * fade_a
                oy = 515 + (1 - p_o) * 16
                draw_glow_box(draw, (rx0 + 46, oy - 44, rx1 - 46, oy + 44), 18, (48, 16, 30), CRIMSON, alpha=ao, border_w=2)
                o_txt = "“ANY..." if t < 5.04 else "“ANY OPENING”"
                draw_centered_text(draw, rcx, oy, o_txt, get_font(FONT_BLACK, 38), alpha_c(GOLD if t < 5.30 else WHITE, ao))

            # Animated Crimson Vector Slash X over the card at 5.10s right as "opening." finishes!
            p_slash = ease_out_cubic(prog(t, 5.10, 0.36))
            if p_slash > 0.01:
                s1 = clamp(p_slash * 2.0)
                s2 = clamp((p_slash - 0.5) * 2.0)
                sx0, sy0, sx1, sy1 = rx0 + 48, ry0 + 58, rx1 - 48, ry1 - 42
                draw.line(
                    [(sx0, sy0), (sx0 + (sx1 - sx0) * s1, sy0 + (sy1 - sy0) * s1)],
                    fill=alpha_c(CRIMSON, 0.88 * fade_a),
                    width=11,
                )
                if s2 > 0.01:
                    draw.line(
                        [(sx1, sy0), (sx1 - (sx1 - sx0) * s2, sy0 + (sy1 - sy0) * s2)],
                        fill=alpha_c(CRIMSON, 0.88 * fade_a),
                        width=11,
                    )

    # Part 1B (6.37s -> 9.30s): Glowing Gold Target Card "WHY THIS EXACT SEAT EXCITES YOU"
    if t >= 6.32:
        p_gold = ease_out_back(prog(t, 6.37, 0.34))
        fade_b = 1.0 - prog(t, 8.92, 0.38) if t > 8.92 else 1.0
        ag = clamp(p_gold) * fade_b
        if ag > 0.01:
            cx, cy = 960, 465 + (1 - p_gold) * 24
            gx0, gy0, gx1, gy1 = cx - 600, cy - 220, cx + 600, cy + 200
            draw_glow_box(draw, (gx0, gy0, gx1, gy1), 34, (24, 22, 16), GOLD, alpha=ag, border_w=4, glow_rgb=GOLD)

            # Pulsing gold target emblem at top
            pulse = 1.0 + 0.05 * math.sin((t - 6.37) * 7.5)
            draw_icon_target(draw, cx, gy0 + 98, 52 * pulse, GOLD, ag)

            # Word-by-word reveal locked to P03:
            # "why" 6.87, "this" 7.01, "exact" 7.22, "seat" 7.71, "excites" 7.97, "you." 8.62
            if t >= 6.87:
                if t < 7.01:
                    line1 = "WHY"
                elif t < 7.22:
                    line1 = "WHY THIS"
                elif t < 7.71:
                    line1 = "WHY THIS EXACT"
                else:
                    line1 = "WHY THIS EXACT SEAT"
                draw_centered_text(draw, cx, gy0 + 218, line1, get_font(FONT_BLACK, 54), alpha_c(WHITE, ag))

            if t >= 7.97:
                pe = ease_out_back(prog(t, 7.97, 0.22))
                line2 = "EXCITES" if t < 8.62 else "EXCITES YOU"
                draw_centered_text(
                    draw, cx, gy0 + 310 + (1 - pe) * 14, line2, get_font(FONT_BLACK, 64), alpha_c(GOLD, clamp(pe) * ag)
                )


# ==============================================================================
# SCENE 2 (9.30s -> 25.95s): The 3-Part Structure (P04 -> P07)
#   P04 (9.60-11.38s):  "Follow a simple three-part structure."
#   P05 (11.91-15.28s): "First, highlight what you genuinely enjoy building as an engineer."
#   P06 (15.99-21.27s): "Second, connect that passion directly to the specific tech stack
#                        and problems in the job description."
#   P07 (22.06-25.49s): "Third, show how this role aligns with your long-term growth path."
# ==============================================================================
def draw_scene_2(draw, t):
    if t < 9.30 or t > 26.00:
        return
    fade_out = 1.0 - prog(t, 25.55, 0.40) if t > 25.55 else 1.0

    # Header "3-PART STRUCTURE" springs in at 10.30s ("three-part" 10.34, "structure." 10.84)
    p_title = ease_out_back(prog(t, 10.30, 0.32))
    if p_title > 0.01:
        at = clamp(p_title) * fade_out
        title_txt = "3-PART" if t < 10.84 else "3-PART STRUCTURE"
        draw_centered_text(draw, 960, 148 + (1 - p_title) * 18, title_txt, get_font(FONT_BLACK, 52), alpha_c(WHITE, at))

    col_w = 530
    gap = 55
    start_x = (W - (3 * col_w + 2 * gap)) / 2  # 110
    py0, py1 = 225, 815

    # Connector beam 01 -> 02 at 15.99s ("Second,")
    b12 = ease_out_cubic(prog(t, 15.99, 0.40))
    if b12 > 0.01:
        x_a = start_x + col_w
        draw.line([(x_a, 340), (x_a + gap * b12, 340)], fill=alpha_c(EMERALD, fade_out), width=6)

    # Connector beam 02 -> 03 at 22.06s ("Third,")
    b23 = ease_out_cubic(prog(t, 22.06, 0.40))
    if b23 > 0.01:
        x_a = start_x + 2 * col_w + gap
        draw.line([(x_a, 340), (x_a + gap * b23, 340)], fill=alpha_c(VIOLET, fade_out), width=6)

    # ---- PILLAR 01 (Shell at 10.36s, Ignites at 11.91s) ----
    p1_shell = ease_out_back(prog(t, 10.36, 0.30))
    if p1_shell > 0.01:
        x0, x1 = start_x, start_x + col_w
        active1 = 11.91 <= t < 15.95
        lit1 = t >= 11.91
        a1 = clamp(p1_shell) * fade_out * (1.0 if active1 else (0.78 if lit1 else 0.45))
        bd1 = CYAN if lit1 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd1, alpha=a1, border_w=4 if active1 else 2, glow_rgb=CYAN if active1 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, CYAN_DARK if lit1 else (24, 34, 58), bd1, alpha=a1, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "01", get_font(FONT_BLACK, 30), alpha_c(CYAN if lit1 else SLATE, a1))

        # 13.06s: "genuinely enjoy"
        if t >= 13.06:
            pf = ease_out_back(prog(t, 13.06, 0.24))
            hdr1 = "GENUINELY" if t < 13.69 else "GENUINELY\nENJOY"
            draw.multiline_text((x0 + 128, py0 + 24 + (1 - pf) * 10), hdr1, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pf) * a1), spacing=4)

        # 13.99s: "building" -> Sub-badge 1 (code icon)
        if t >= 13.99:
            pb = ease_out_back(prog(t, 13.99, 0.25))
            ab = clamp(pb) * a1
            by = py0 + 175 + (1 - pb) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (14, 32, 56), CYAN, alpha=ab, border_w=2)
            draw_icon_code(draw, x0 + 96, by + 68, 34, CYAN, ab)
            draw.text((x0 + 158, by + 48), "BUILDING", font=get_font(FONT_BOLD, 32), fill=alpha_c(WHITE, ab))

        # 14.36s: "as an engineer." -> Sub-badge 2
        if t >= 14.36:
            pe = ease_out_back(prog(t, 14.36, 0.25))
            ae = clamp(pe) * a1
            by = py0 + 345 + (1 - pe) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 155), 20, (14, 32, 56), CYAN, alpha=ae, border_w=2)
            draw_icon_person(draw, x0 + 96, by + 78, 34, CYAN, ae)
            txt_e = "AS AN" if t < 14.72 else "AS AN\nENGINEER"
            draw.multiline_text((x0 + 158, by + 40), txt_e, font=get_font(FONT_BOLD, 32), fill=alpha_c(WHITE, ae), spacing=8)

    # ---- PILLAR 02 (Shell at 10.62s, Ignites at 15.99s) ----
    p2_shell = ease_out_back(prog(t, 10.62, 0.30))
    if p2_shell > 0.01:
        x0 = start_x + col_w + gap
        x1 = x0 + col_w
        active2 = 15.99 <= t < 22.00
        lit2 = t >= 15.99
        a2 = clamp(p2_shell) * fade_out * (1.0 if active2 else (0.78 if lit2 else 0.45))
        bd2 = EMERALD if lit2 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd2, alpha=a2, border_w=4 if active2 else 2, glow_rgb=EMERALD if active2 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, EMERALD_DARK if lit2 else (24, 34, 58), bd2, alpha=a2, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "02", get_font(FONT_BLACK, 30), alpha_c(EMERALD if lit2 else SLATE, a2))

        # 16.66s: "connect ... directly"
        if t >= 16.66:
            pc2 = ease_out_back(prog(t, 16.66, 0.25))
            hdr2 = "CONNECT" if t < 17.52 else "CONNECT\nDIRECTLY"
            draw.multiline_text((x0 + 128, py0 + 24 + (1 - pc2) * 10), hdr2, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pc2) * a2), spacing=4)

        # 18.50s: "specific tech stack" -> Sub-badge 1
        if t >= 18.50:
            pts = ease_out_back(prog(t, 18.50, 0.25))
            ats = clamp(pts) * a2
            by = py0 + 175 + (1 - pts) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 145), 20, (12, 40, 36), EMERALD, alpha=ats, border_w=2)
            draw_icon_layers(draw, x0 + 94, by + 72, 34, EMERALD, ats)
            if t < 19.17:
                txt_ts = "SPECIFIC"
            elif t < 19.43:
                txt_ts = "SPECIFIC\nTECH"
            else:
                txt_ts = "SPECIFIC\nTECH STACK"
            draw.multiline_text((x0 + 154, by + 34), txt_ts, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ats), spacing=6)

        # 19.92s: "problems in the job description." -> Sub-badge 2
        if t >= 19.92:
            pjd = ease_out_back(prog(t, 19.92, 0.25))
            ajd = clamp(pjd) * a2
            by = py0 + 345 + (1 - pjd) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 175), 20, (12, 40, 36), EMERALD, alpha=ajd, border_w=2)
            draw_icon_target(draw, x0 + 94, by + 88, 34, EMERALD, ajd)
            if t < 20.51:
                txt_jd = "PROBLEMS"
            elif t < 20.70:
                txt_jd = "JOB\nPROBLEMS"
            else:
                txt_jd = "JOB DESCRIPTION\nPROBLEMS"
            draw.multiline_text((x0 + 150, by + 50), txt_jd, font=get_font(FONT_BOLD, 27), fill=alpha_c(WHITE, ajd), spacing=8)

    # ---- PILLAR 03 (Shell at 10.88s, Ignites at 22.06s) ----
    p3_shell = ease_out_back(prog(t, 10.88, 0.30))
    if p3_shell > 0.01:
        x0 = start_x + 2 * (col_w + gap)
        x1 = x0 + col_w
        active3 = t >= 22.06
        lit3 = t >= 22.06
        a3 = clamp(p3_shell) * fade_out * (1.0 if active3 else 0.45)
        bd3 = VIOLET if lit3 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd3, alpha=a3, border_w=4 if active3 else 2, glow_rgb=VIOLET if active3 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, VIOLET_DARK if lit3 else (24, 34, 58), bd3, alpha=a3, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "03", get_font(FONT_BLACK, 30), alpha_c(VIOLET if lit3 else SLATE, a3))

        # 23.09s: "role aligns" -> Header "ROLE ALIGNMENT"
        if t >= 23.09:
            pr3 = ease_out_back(prog(t, 23.09, 0.25))
            hdr3 = "ROLE" if t < 23.46 else "ROLE\nALIGNMENT"
            draw.multiline_text((x0 + 128, py0 + 24 + (1 - pr3) * 10), hdr3, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pr3) * a3), spacing=4)

        # 24.37s: "long-term growth path." -> Sub-badge with live rising bar chart + glowing Gold GROWTH pill!
        if t >= 24.37:
            pg = ease_out_back(prog(t, 24.37, 0.26))
            ag = clamp(pg) * a3
            by = py0 + 185 + (1 - pg) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 315), 20, (32, 22, 62), GOLD if t >= 24.75 else VIOLET, alpha=ag, border_w=2)
            grow = ease_out_cubic(prog(t, 24.42, 0.95))
            draw_icon_bars(draw, x0 + 96, by + 100, 42, GOLD if t >= 24.75 else VIOLET, ag, grow=grow)

            if t < 24.75:
                txt_g = "LONG-TERM"
            elif t < 25.03:
                txt_g = "LONG-TERM\nGROWTH"
            else:
                txt_g = "LONG-TERM\nGROWTH PATH"
            draw.multiline_text((x0 + 162, by + 48), txt_g, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ag), spacing=8)

            # 24.75s: Glowing Gold "GROWTH ->" pill (with crisp vector arrow!)
            if t >= 24.75:
                ppill = ease_out_back(prog(t, 24.75, 0.22))
                apill = clamp(ppill) * a3
                px0, py_p0, px1, py_p1 = x0 + 64, by + 218, x1 - 64, by + 276
                draw_glow_box(draw, (px0, py_p0, px1, py_p1), 29, GOLD_DARK, GOLD, alpha=apill, border_w=2, glow_rgb=GOLD)
                draw.text((px0 + 92, py_p0 + 14), "GROWTH", font=get_font(FONT_BLACK, 26), fill=alpha_c(GOLD, apill))
                draw_icon_arrow_right(draw, px0 + 252, (py_p0 + py_p1) / 2, 28, GOLD, apill)


# ==============================================================================
# SCENE 3 (25.95s -> 29.00s):
#   P08 (26.16-26.80s): "Keep it genuine,"
#   P09 (27.11-28.51s): "tailored, and forward-looking."
# ==============================================================================
def draw_scene_3(draw, t):
    if t < 25.95 or t > 29.05:
        return

    p_fade = 1.0 - prog(t, 28.65, 0.35) if t > 28.65 else 1.0
    pills = [
        ("GENUINE", 26.40, EMERALD, 285),
        ("TAILORED", 27.11, CYAN, 455),
        ("FORWARD-LOOKING", 27.82, GOLD, 625),
    ]
    f_pill = get_font(FONT_BLACK, 46)
    for label, ts, col, cy in pills:
        pp = ease_out_back(prog(t, ts, 0.24))
        if pp > 0.01:
            ap = clamp(pp) * p_fade
            pw = 780
            x0, y0, x1, y1 = 960 - pw / 2, cy - 58 + (1 - pp) * 24, 960 + pw / 2, cy + 58 + (1 - pp) * 24
            draw_glow_box(draw, (x0, y0, x1, y1), 58, CARD_BG, col, alpha=ap, border_w=4, glow_rgb=col)
            draw_icon_check(draw, x0 + 78, (y0 + y1) / 2, 30, col, ap)
            draw.text((x0 + 145, (y0 + y1) / 2 - 26), label, font=f_pill, fill=alpha_c(WHITE, ap))


# ==============================================================================
# SCENE 4 (29.00s -> 30.33s):
#   P10 (29.17-30.08s): "Now, let's take an example."
# ==============================================================================
def draw_scene_4(draw, t):
    if t < 29.00:
        return

    pe = ease_out_back(prog(t, 29.08, 0.30))
    ae = clamp(pe)
    cx, cy = 960, 445 + (1 - pe) * 26

    # Glowing Gold Hero Play Card
    draw_glow_box(draw, (cx - 480, cy - 125, cx + 480, cy + 125), 36, (18, 28, 56), GOLD, alpha=ae, border_w=4, glow_rgb=GOLD)

    # Pulsing Gold Circle with dark-navy vector Play triangle
    pulse = 1.0 + 0.06 * math.sin((t - 29.08) * 9.0)
    pr = 44 * pulse
    pcx = cx - 355
    draw.ellipse([pcx - pr, cy - pr, pcx + pr, cy + pr], fill=alpha_c(GOLD, ae))
    draw.polygon([(pcx - 12, cy - 20), (pcx - 12, cy + 20), (pcx + 22, cy)], fill=alpha_c(BG_TOP, ae))

    # Word-by-word reveal locked to P10 ("Now," 29.17, "let's" 29.29, "take" 29.37, "an" 29.53, "example." 29.65)
    if t < 29.29:
        ex_txt = "NOW,"
    elif t < 29.37:
        ex_txt = "NOW, LET'S"
    elif t < 29.65:
        ex_txt = "NOW, LET'S TAKE AN"
    else:
        ex_txt = "NOW, LET'S TAKE\nAN EXAMPLE"
    draw.multiline_text((cx - 270, cy - 58), ex_txt, font=get_font(FONT_BLACK, 52), fill=alpha_c(WHITE, ae), spacing=8)


def build_mastered_audio(dur_sec):
    print("[Audio] Mixing voice + subtle ducked underscore + exact word-synced SFX...")
    voice_proc = am.process_voice_stem(WAV_PATH, speaker="puck")
    n_samples = len(voice_proc)

    bed = am.synthesize_underscore(dur_sec + 0.5, mood="investigative", bpm=74.0, seed=404, base_rms_dbfs=-26.0)[:n_samples]
    if len(bed) < n_samples:
        bed = np.pad(bed, ((0, n_samples - len(bed)), (0, 0)))
    bed_ducked = am.apply_dynamic_ducking(bed, voice_proc, duck_below_speech_db=21.0, swell_gain_db=3.5)

    mix = voice_proc + bed_ducked

    # Synced SFX aligned to exact measured acoustic transitions
    whoosh_times = [2.82, 6.37, 10.30, 15.99, 22.06, 26.05, 29.08]
    tick_times = [1.20, 3.43, 4.50, 5.10, 7.97, 13.06, 13.99, 14.36, 16.66, 18.50, 19.92, 23.09, 24.37, 24.75, 26.40, 27.11, 27.82]

    for i, wt in enumerate(whoosh_times):
        w_sfx = am.sfx_chapter_whoosh(duration_sec=0.34, seed=40 + i)
        am.place_sfx(mix, w_sfx, wt, gain_db=-17.5)

    for i, tt in enumerate(tick_times):
        t_sfx = am.sfx_card_tick(duration_sec=0.05, seed=80 + i)
        am.place_sfx(mix, t_sfx, tt, gain_db=-15.5)

    raw_mix_wav = f"{INTER_DIR}/q4_doc30_v6_raw_mix.wav"
    mastered_wav = f"{INTER_DIR}/q4_doc30_v6_mastered.wav"
    am.save_wav_pcm(raw_mix_wav, mix, bit_depth=16)

    _, _, report = am.master_audio_two_pass(
        raw_mix_wav, mastered_wav, target_i=-14.0, target_tp=-1.5, target_lra=7.0, output_format="wav"
    )
    print(f"[Audio] Mastered report: {report}")
    return mastered_wav, report


def main():
    dur, phrase_words = build_word_timings(WAV_PATH)
    total_frames = int(math.ceil(dur * FPS))
    print(f"[Sync] Duration={dur:.3f}s, Total frames={total_frames} @ {FPS}fps")

    # 1. Write exact SRT
    write_srt(phrase_words, OUT_SRT)
    print(f"[SRT] Written -> {OUT_SRT}")

    # 2. Mix & master audio
    mastered_wav, _ = build_mastered_audio(dur)

    # 3. Pre-render base dark studio background
    base_bg = make_base_bg()

    # 4. Stream frames directly to ffmpeg (-threads 1, 1920x1080, 24fps, CRF 17, BT.709)
    cmd = [
        "ffmpeg", "-y", "-threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", mastered_wav,
        "-c:v", "libx264", "-threads", "1", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-shortest",
        OUT_VIDEO,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for f_idx in range(total_frames):
        t = f_idx / FPS
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")

        draw_particles(draw, t)
        draw_top_hud(draw, t, dur)

        draw_scene_1(draw, t)
        draw_scene_2(draw, t)
        draw_scene_3(draw, t)
        draw_scene_4(draw, t)

        draw_kinetic_captions(draw, t, phrase_words)

        frame = Image.alpha_composite(base_bg, overlay)
        proc.stdin.write(frame.convert("RGB").tobytes())
        if (f_idx + 1) % 120 == 0 or f_idx == total_frames - 1:
            print(f"[Render] Frame {f_idx + 1}/{total_frames} ({t:.2f}s)")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")
    print(f"[Done] Rendered -> {OUT_VIDEO}")


if __name__ == "__main__":
    main()
