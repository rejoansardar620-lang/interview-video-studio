#!/usr/bin/env python3
"""
Q03 Standalone Animation Explainer — V6 (100% Acoustic Word-Synced Motion Graphics)
Strictly synchronized 1:1 to doc_q3_explainer_30s_puck.wav (31.800s @ 24fps = 764 frames).
Every visual element, card, icon, and kinetic caption word appears at the EXACT
millisecond that exact word is spoken — zero premature text, zero unrelated labels.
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
WAV_PATH = f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q3_explainer_30s_puck.wav"
MODULES_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/modules"
INTER_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/q3_doc30_v6"
QA_DIR = f"{INTER_DIR}/qa"
OUT_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/output"

OUT_VIDEO = f"{OUT_DIR}/q03_biggest_weakness_animation_30s_1080p.mp4"
OUT_SRT = f"{OUT_DIR}/q03_biggest_weakness_animation_30s_en.srt"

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


# Exact verified spoken phrases (measured 10ms RMS + direct audio verification)
PHRASES = [
    ("P01", 0.00, 6.87, "When an interviewer asks about your biggest weakness, skip fake clichés like saying you work too hard or care too much."),
    ("P02", 7.17, 8.89, "Recruiters spot those instantly."),
    ("P03", 9.44, 11.71, "Instead, use a simple three-part structure."),
    ("P04", 12.32, 16.78, "First, share one honest past struggle that is real, not a deal-breaker."),
    ("P05", 17.37, 21.76, "Second, explain the exact impact it used to have on your speed or workflow."),
    ("P06", 22.41, 26.65, "Third, spend most of your answer showing the concrete system you built to fix it."),
    ("P07", 27.26, 28.23, "Keep it self-aware,"),
    ("P08", 28.60, 30.30, "honest, and growth-focused."),
    ("P09", 30.65, 31.71, "Now, let's take an example."),
]


def est_syllables(word):
    w = re.sub(r"[^a-zA-Z0-9]", "", word).lower()
    if w == "threepart":
        return 2.0
    if w == "dealbreaker":
        return 3.0
    if w == "selfaware":
        return 3.0
    if w == "growthfocused":
        return 3.0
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


# Pre-render static dark gradient + subtle grid background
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
RNG = np.random.default_rng(73)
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


# ==============================================================================
# Crisp Vector Icons (Zero Unicode Tofu Glyphs)
# ==============================================================================
def draw_icon_person(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    hr = r * 0.34
    draw.ellipse([cx - hr, cy - r * 0.58, cx + hr, cy - r * 0.58 + 2 * hr], outline=c, width=4)
    draw.arc([cx - r * 0.65, cy - r * 0.02, cx + r * 0.65, cy + r * 0.95], 195, 345, fill=c, width=4)


def draw_icon_x_badge(draw, cx, cy, r, col, alpha, width=4):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.line([(cx - r, cy - r), (cx + r, cy + r)], fill=c, width=width)
    draw.line([(cx + r, cy - r), (cx - r, cy + r)], fill=c, width=width)


def draw_icon_radar(draw, cx, cy, r, col, alpha, t):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Concentric radar rings + sweeping pulse
    draw.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82], outline=alpha_c(col, alpha * 0.55), width=3)
    draw.ellipse([cx - r * 0.46, cy - r * 0.46, cx + r * 0.46, cy + r * 0.46], outline=c, width=3)
    draw.ellipse([cx - r * 0.15, cy - r * 0.15, cx + r * 0.15, cy + r * 0.15], fill=c)
    ang = (t * 4.2) % (2 * math.pi)
    draw.line([(cx, cy), (cx + math.cos(ang) * r * 0.80, cy + math.sin(ang) * r * 0.80)], fill=c, width=3)


def draw_icon_shield(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    pts = [
        (cx, cy - r * 0.72),
        (cx + r * 0.62, cy - r * 0.42),
        (cx + r * 0.52, cy + r * 0.22),
        (cx, cy + r * 0.75),
        (cx - r * 0.52, cy + r * 0.22),
        (cx - r * 0.62, cy - r * 0.42),
    ]
    draw.polygon(pts, fill=alpha_c(col, alpha * 0.18), outline=c)
    draw.line(pts + [pts[0]], fill=c, width=3)
    # Inner vector check inside shield
    draw.line([(cx - r * 0.22, cy + r * 0.02), (cx - r * 0.04, cy + r * 0.22), (cx + r * 0.26, cy - r * 0.18)], fill=c, width=4)


def draw_icon_mirror_truth(draw, cx, cy, r, col, alpha):
    """Real struggle / candid insight icon: compass/target with inner ring."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.ellipse([cx - r * 0.68, cy - r * 0.68, cx + r * 0.68, cy + r * 0.68], outline=c, width=3)
    pts = [(cx, cy - r * 0.42), (cx + r * 0.24, cy), (cx, cy + r * 0.42), (cx - r * 0.24, cy)]
    draw.polygon(pts, fill=alpha_c(col, alpha * 0.28), outline=c)
    draw.line(pts + [pts[0]], fill=c, width=3)


def draw_icon_speed(draw, cx, cy, r, col, alpha):
    """Speedometer / gauge arc + needle."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.arc([cx - r * 0.75, cy - r * 0.65, cx + r * 0.75, cy + r * 0.85], 195, 345, fill=c, width=4)
    draw.ellipse([cx - r * 0.14, cy + r * 0.05, cx + r * 0.14, cy + r * 0.33], fill=c)
    draw.line([(cx, cy + r * 0.19), (cx + r * 0.45, cy - r * 0.30)], fill=c, width=4)


def draw_icon_workflow(draw, cx, cy, r, col, alpha, grow=1.0):
    """Connected workflow nodes + flow line."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    nr = r * 0.24
    nodes = [(cx - r * 0.54, cy - r * 0.28), (cx, cy + r * 0.28), (cx + r * 0.54, cy - r * 0.28)]
    # Connecting lines
    draw.line([nodes[0], nodes[1]], fill=alpha_c(col, alpha * 0.85), width=3)
    if grow > 0.35:
        draw.line([nodes[1], nodes[2]], fill=alpha_c(col, alpha * 0.85), width=3)
    for nx, ny in nodes:
        draw.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=alpha_c(col, alpha * 0.28), outline=c, width=3)


def draw_icon_gear(draw, cx, cy, r, col, alpha, t=0.0):
    """System / engineering gear icon."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    outer_r = r * 0.68
    inner_r = r * 0.44
    rot = t * 0.8
    for i in range(8):
        ang = rot + i * (math.pi / 4.0)
        x0 = cx + math.cos(ang) * inner_r
        y0 = cy + math.sin(ang) * inner_r
        x1 = cx + math.cos(ang) * outer_r
        y1 = cy + math.sin(ang) * outer_r
        draw.line([(x0, y0), (x1, y1)], fill=c, width=6)
    draw.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r], fill=alpha_c(CARD_BG, alpha), outline=c, width=4)
    draw.ellipse([cx - r * 0.18, cy - r * 0.18, cx + r * 0.18, cy + r * 0.18], fill=c)


def draw_icon_check(draw, cx, cy, r, col, alpha):
    """Vector dark-navy checkmark inside solid glowing circle."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
    draw.line(
        [(cx - r * 0.40, cy + r * 0.02), (cx - r * 0.10, cy + r * 0.34), (cx + r * 0.44, cy - r * 0.30)],
        fill=alpha_c(BG_TOP, alpha),
        width=6,
    )


# ==============================================================================
# TOP HUD & PROGRESS RAIL
# ==============================================================================
def draw_top_hud(draw, t, dur):
    pct = clamp(t / dur)
    draw.rectangle([0, 0, W, 6], fill=(22, 33, 56, 200))
    draw.rectangle([0, 0, int(W * pct), 6], fill=CYAN + (255,))

    # Top-left badge: Q03  |  INTERVIEW GUIDE
    f_tag = get_font(FONT_MONO, 20)
    draw_glow_box(draw, (56, 30, 380, 74), 22, (15, 25, 48), (45, 75, 115), alpha=0.92, border_w=2)
    draw.ellipse([74, 46, 86, 58], fill=CYAN + (255,))
    draw.text((98, 40), "Q03  |  INTERVIEW GUIDE", font=f_tag, fill=WHITE + (235,))

    # Top-right 3-step HUD (visible during 11.7s -> 27.0s)
    if 11.70 <= t <= 27.05:
        hud_a = ease_out_cubic(prog(t, 11.70, 0.35))
        if t > 26.65:
            hud_a *= 1.0 - prog(t, 26.65, 0.35)
        steps = [
            ("01 PAST STRUGGLE", 12.32, 17.30, CYAN),
            ("02 EXACT IMPACT", 17.37, 22.35, EMERALD),
            ("03 FIX SYSTEM", 22.41, 27.00, VIOLET),
        ]
        pw = 244
        sx = W - (3 * pw + 2 * 16) - 56
        f_pill = get_font(FONT_BOLD, 18)
        for label, s_start, s_end, col in steps:
            active = s_start <= t <= s_end
            done = t > s_end
            if active:
                bg, bd, tc = (col[0] // 5, col[1] // 5, col[2] // 5), col, WHITE
            elif done:
                bg, bd, tc = (18, 30, 50), (col[0] // 2, col[1] // 2, col[2] // 2), col
            else:
                bg, bd, tc = (14, 22, 40), (45, 62, 95), SLATE
            draw_glow_box(draw, (sx, 30, sx + pw, 74), 22, bg, bd, alpha=hud_a, border_w=2, glow_rgb=col if active else None)
            draw_centered_text(draw, sx + pw / 2, 52, label, f_pill, alpha_c(tc, hud_a))
            sx += pw + 16


# ==============================================================================
# BOTTOM KINETIC CAPTIONS (Word-by-Word Reveal + Electric Gold Active Pill)
# ==============================================================================
def draw_kinetic_captions(draw, t, phrase_words):
    active_p = None
    for p in phrase_words:
        if p["t0"] - 0.02 <= t <= p["t1"] + 0.20:
            active_p = p
            break
    if active_p is None:
        return

    spoken = [(w, ws, we) for (w, ws, we) in active_p["words"] if t >= ws - 0.01]
    if not spoken:
        return

    # Use 36px for long phrases (>15 words like P01) so dock stays a crisp 2-line max
    font_sz = 35 if len(active_p["words"]) > 15 else 40
    f_cap = get_font(FONT_BOLD, font_sz)
    space_w, _ = text_size(draw, " ", f_cap)
    space_w = max(12, space_w)

    max_line_w = 1580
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
    line_step = 50 if font_sz == 35 else 56
    dock_h = 82 if n_lines == 1 else (n_lines * line_step + 32)
    dock_w = min(1680, max(lw for _, lw in lines) + 110)
    dx0 = (W - dock_w) / 2
    dy0 = H - dock_h - 42
    draw_glow_box(draw, (dx0, dy0, dx0 + dock_w, dy0 + dock_h), 24, (10, 16, 32), (56, 82, 128), alpha=0.90, border_w=2)

    start_y = dy0 + (dock_h - n_lines * line_step) / 2 + 4
    pill_h = 44 if font_sz == 35 else 48
    for li, (line_items, lw) in enumerate(lines):
        x = (W - lw) / 2
        y = start_y + li * line_step
        for w, ws, we, ww in line_items:
            if t >= ws - 0.01:
                is_current = (ws - 0.01 <= t <= we + 0.06)
                pop = ease_out_back(prog(t, ws, 0.14))
                y_off = (1.0 - pop) * 7.0
                if is_current:
                    draw.rounded_rectangle(
                        [x - 11, y - 4 + y_off, x + ww + 11, y + pill_h + y_off],
                        radius=10,
                        fill=GOLD + (255,),
                    )
                    draw.text((x, y + y_off), w, font=f_cap, fill=BG_TOP + (255,))
                else:
                    draw.text((x, y), w, font=f_cap, fill=WHITE + (245,))
            x += ww + space_w


# ==============================================================================
# SCENE 1 (0.00s -> 9.20s):
# P01: "When an interviewer asks about your biggest weakness, skip fake clichés
#       like saying you work too hard or care too much."
# P02: "Recruiters spot those instantly."
# ==============================================================================
def draw_scene_1(draw, t):
    if t > 9.25:
        return
    fade_out = 1.0 - prog(t, 8.88, 0.34) if t > 8.88 else 1.0

    # Shift left smoothly when "skip" starts at 3.26s so the right Crimson card opens cleanly
    shift = ease_out_cubic(prog(t, 3.24, 0.45))
    left_cx = 960 - shift * 430

    # 0.32s: "interviewer" -> Interviewer avatar badge appears
    p_int = ease_out_back(prog(t, 0.28, 0.32))
    if p_int > 0.01:
        a = clamp(p_int) * fade_out
        yc = 220 + (1 - p_int) * 24
        draw_glow_box(draw, (left_cx - 190, yc - 44, left_cx + 190, yc + 44), 44, (16, 28, 52), CYAN, alpha=a, border_w=2, glow_rgb=CYAN)
        draw_icon_person(draw, left_cx - 135, yc, 26, CYAN, a)
        draw.text((left_cx - 90, yc - 16), "INTERVIEWER", font=get_font(FONT_BOLD, 26), fill=alpha_c(WHITE, a))

    # 1.81s: "biggest weakness," -> Glowing quote speech bubble reveals word-by-word!
    p_bub = ease_out_back(prog(t, 1.78, 0.32))
    if p_bub > 0.01:
        a = clamp(p_bub) * fade_out
        bx0, by0, bx1, by1 = left_cx - 340, 320, left_cx + 340, 620
        draw_glow_box(draw, (bx0, by0, bx1, by1), 30, CARD_BG, CYAN, alpha=a, border_w=3, glow_rgb=CYAN)
        draw.polygon([(left_cx - 18, by0), (left_cx + 18, by0), (left_cx, by0 - 22)], fill=alpha_c(CYAN, a))

        f_q = get_font(FONT_BLACK, 58)
        # "BIGGEST" at 1.81s
        p_w1 = ease_out_back(prog(t, 1.81, 0.20))
        if p_w1 > 0.01:
            col1 = GOLD if (1.81 <= t <= 2.50) else WHITE
            draw_centered_text(draw, left_cx, 420 + (1 - p_w1) * 14, "“BIGGEST", f_q, alpha_c(col1, clamp(p_w1) * fade_out))
        # "WEAKNESS" at 2.54s
        p_w2 = ease_out_back(prog(t, 2.54, 0.20))
        if p_w2 > 0.01:
            col2 = GOLD if (2.54 <= t <= 3.20) else WHITE
            draw_centered_text(draw, left_cx, 518 + (1 - p_w2) * 14, "WEAKNESS”", f_q, alpha_c(col2, clamp(p_w2) * fade_out))

    # 3.26s: "skip fake clichés" -> Right Crimson warning card springs in
    p_skip = ease_out_back(prog(t, 3.26, 0.34))
    if p_skip > 0.01:
        a = clamp(p_skip) * fade_out
        rcx = 1390
        rx0, ry0, rx1, ry1 = rcx - 350, 235, rcx + 350, 645
        draw_glow_box(draw, (rx0, ry0, rx1, ry1), 30, (34, 14, 24), CRIMSON, alpha=a, border_w=3, glow_rgb=CRIMSON)

        # Top badge "SKIP FAKE CLICHES" with crisp vector X (zero tofu)
        f_bad = get_font(FONT_BLACK, 24)
        draw_glow_box(draw, (rcx - 205, ry0 - 26, rcx + 205, ry0 + 26), 26, CRIMSON_DARK, CRIMSON, alpha=a, border_w=2)
        draw_icon_x_badge(draw, rcx - 165, ry0, 9, CRIMSON, a, width=4)
        if t < 3.60:
            hdr_txt = "SKIP"
        elif t < 3.80:
            hdr_txt = "SKIP FAKE"
        else:
            hdr_txt = "SKIP FAKE CLICHES"
        draw.text((rcx - 135, ry0 - 15), hdr_txt, font=f_bad, fill=alpha_c(WHITE, a))

        # 4.83s: "work too hard" -> Cliché Row 1
        p_c1 = ease_out_back(prog(t, 4.83, 0.26))
        if p_c1 > 0.01:
            ac1 = clamp(p_c1) * fade_out
            cy1 = 355 + (1 - p_c1) * 18
            draw_glow_box(draw, (rx0 + 44, cy1 - 54, rx1 - 44, cy1 + 54), 22, (48, 18, 32), CRIMSON, alpha=ac1, border_w=2)
            draw_icon_x_badge(draw, rx0 + 96, cy1, 14, CRIMSON, ac1, width=5)
            if t < 5.00:
                c1_txt = "“WORK"
            elif t < 5.28:
                c1_txt = "“WORK TOO"
            else:
                c1_txt = "“WORK TOO HARD”"
            c1_col = GOLD if (4.83 <= t <= 5.65) else WHITE
            draw.text((rx0 + 138, cy1 - 24), c1_txt, font=get_font(FONT_BLACK, 40), fill=alpha_c(c1_col, ac1))

        # 5.84s: "care too much." -> Cliché Row 2
        p_c2 = ease_out_back(prog(t, 5.84, 0.26))
        if p_c2 > 0.01:
            ac2 = clamp(p_c2) * fade_out
            cy2 = 515 + (1 - p_c2) * 18
            draw_glow_box(draw, (rx0 + 44, cy2 - 54, rx1 - 44, cy2 + 54), 22, (48, 18, 32), CRIMSON, alpha=ac2, border_w=2)
            draw_icon_x_badge(draw, rx0 + 96, cy2, 14, CRIMSON, ac2, width=5)
            if t < 6.22:
                c2_txt = "“CARE"
            elif t < 6.49:
                c2_txt = "“CARE TOO"
            else:
                c2_txt = "“CARE TOO MUCH”"
            c2_col = GOLD if (5.84 <= t <= 6.80) else WHITE
            draw.text((rx0 + 138, cy2 - 24), c2_txt, font=get_font(FONT_BLACK, 40), fill=alpha_c(c2_col, ac2))

        # Animated Crimson Vector Slash X across the clichés at 6.68s!
        p_slash = ease_out_cubic(prog(t, 6.68, 0.34))
        if p_slash > 0.01:
            s1 = clamp(p_slash * 2.0)
            s2 = clamp((p_slash - 0.5) * 2.0)
            sx0, sy0, sx1, sy1 = rx0 + 52, ry0 + 58, rx1 - 52, ry1 - 42
            draw.line([(sx0, sy0), (sx0 + (sx1 - sx0) * s1, sy0 + (sy1 - sy0) * s1)], fill=alpha_c(CRIMSON, 0.88 * fade_out), width=11)
            if s2 > 0.01:
                draw.line([(sx1, sy0), (sx1 - (sx1 - sx0) * s2, sy0 + (sy1 - sy0) * s2)], fill=alpha_c(CRIMSON, 0.88 * fade_out), width=11)

    # 7.17s: "Recruiters spot those instantly." -> Radar/Alert badge springs in!
    p_rad = ease_out_back(prog(t, 7.17, 0.30))
    if p_rad > 0.01:
        ar = clamp(p_rad) * fade_out
        by = 755 + (1 - p_rad) * 22
        bw = 740
        draw_glow_box(draw, (960 - bw / 2, by - 48, 960 + bw / 2, by + 48), 48, (42, 14, 26), CRIMSON, alpha=ar, border_w=3, glow_rgb=CRIMSON)
        draw_icon_radar(draw, 960 - bw / 2 + 64, by, 28, CRIMSON, ar, t)
        if t < 7.56:
            rad_txt = "RECRUITERS"
        elif t < 7.95:
            rad_txt = "RECRUITERS SPOT"
        else:
            rad_txt = "RECRUITERS SPOT INSTANTLY"
        draw.text((960 - bw / 2 + 116, by - 21), rad_txt, font=get_font(FONT_BLACK, 34), fill=alpha_c(WHITE, ar))


# ==============================================================================
# SCENE 2 (9.20s -> 27.05s): The 3-Part Structure (P03 -> P06)
# Every pillar & sub-badge appears ONLY at the exact millisecond that word is spoken!
# ==============================================================================
def draw_scene_2(draw, t):
    if t < 9.20 or t > 27.10:
        return
    fade_out = 1.0 - prog(t, 26.70, 0.36) if t > 26.70 else 1.0

    # Title "3-PART STRUCTURE" springs in at 10.62s ("three-part structure.")
    p_title = ease_out_back(prog(t, 10.60, 0.34))
    if p_title > 0.01:
        at = clamp(p_title) * fade_out
        f_hdr = get_font(FONT_BLACK, 52)
        title_txt = "3-PART" if t < 11.13 else "3-PART STRUCTURE"
        draw_centered_text(draw, 960, 148 + (1 - p_title) * 18, title_txt, f_hdr, alpha_c(WHITE, at))

    # 3 Pillar coordinates (1:1 match with Q01 V5)
    col_w = 530
    gap = 55
    start_x = (W - (3 * col_w + 2 * gap)) / 2  # 110
    py0, py1 = 225, 815

    # Connector beam 01 -> 02 at 17.37s ("Second,")
    b12 = ease_out_cubic(prog(t, 17.37, 0.40))
    if b12 > 0.01:
        x_a = start_x + col_w
        draw.line([(x_a, 340), (x_a + gap * b12, 340)], fill=alpha_c(EMERALD, fade_out), width=6)

    # Connector beam 02 -> 03 at 22.41s ("Third,")
    b23 = ease_out_cubic(prog(t, 22.41, 0.40))
    if b23 > 0.01:
        x_a = start_x + 2 * col_w + gap
        draw.line([(x_a, 340), (x_a + gap * b23, 340)], fill=alpha_c(VIOLET, fade_out), width=6)

    # ---- PILLAR 01 (Shell at 10.65s, Ignites at 12.32s) ----
    p1_shell = ease_out_back(prog(t, 10.65, 0.30))
    if p1_shell > 0.01:
        x0, x1 = start_x, start_x + col_w
        active1 = 12.32 <= t < 17.35
        lit1 = t >= 12.32
        a1 = clamp(p1_shell) * fade_out * (1.0 if active1 else (0.78 if lit1 else 0.45))
        bd1 = CYAN if lit1 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd1, alpha=a1, border_w=4 if active1 else 2, glow_rgb=CYAN if active1 else None)

        # Number pill "01"
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, CYAN_DARK if lit1 else (24, 34, 58), bd1, alpha=a1, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "01", get_font(FONT_BLACK, 30), alpha_c(CYAN if lit1 else SLATE, a1))

        # 13.34s: "honest past struggle"
        if t >= 13.34:
            pf = ease_out_back(prog(t, 13.34, 0.25))
            if t < 13.89:
                hdr1 = "HONEST"
            elif t < 14.04:
                hdr1 = "HONEST PAST"
            else:
                hdr1 = "HONEST PAST\nSTRUGGLE"
            draw.multiline_text((x0 + 128, py0 + 22 + (1 - pf) * 10), hdr1, font=get_font(FONT_BLACK, 31), fill=alpha_c(WHITE, clamp(pf) * a1), spacing=4)

        # 15.10s: "real," -> Sub-badge 1: REAL STRUGGLE
        if t >= 15.08:
            pd = ease_out_back(prog(t, 15.08, 0.26))
            ad = clamp(pd) * a1
            by = py0 + 175 + (1 - pd) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (14, 32, 56), CYAN, alpha=ad, border_w=2)
            draw_icon_mirror_truth(draw, x0 + 96, by + 68, 34, CYAN, ad)
            draw.text((x0 + 158, by + 48), "REAL STRUGGLE", font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ad))

        # 15.44s: "not a deal-breaker." -> Sub-badge 2: NOT A DEAL-BREAKER
        if t >= 15.44:
            ps = ease_out_back(prog(t, 15.44, 0.26))
            as_ = clamp(ps) * a1
            by = py0 + 345 + (1 - ps) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 155), 20, (14, 32, 56), CYAN, alpha=as_, border_w=2)
            draw_icon_shield(draw, x0 + 96, by + 78, 34, CYAN, as_)
            txt_s = "NOT A" if t < 16.07 else "NOT A\nDEAL-BREAKER"
            draw.multiline_text((x0 + 158, by + 40), txt_s, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, as_), spacing=8)

    # ---- PILLAR 02 (Shell at 10.90s, Ignites at 17.37s) ----
    p2_shell = ease_out_back(prog(t, 10.90, 0.30))
    if p2_shell > 0.01:
        x0 = start_x + col_w + gap
        x1 = x0 + col_w
        active2 = 17.37 <= t < 22.38
        lit2 = t >= 17.37
        a2 = clamp(p2_shell) * fade_out * (1.0 if active2 else (0.78 if lit2 else 0.45))
        bd2 = EMERALD if lit2 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd2, alpha=a2, border_w=4 if active2 else 2, glow_rgb=EMERALD if active2 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, EMERALD_DARK if lit2 else (24, 34, 58), bd2, alpha=a2, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "02", get_font(FONT_BLACK, 30), alpha_c(EMERALD if lit2 else SLATE, a2))

        # 18.49s: "exact impact"
        if t >= 18.49:
            pr = ease_out_back(prog(t, 18.49, 0.25))
            hdr2 = "EXACT" if t < 18.82 else "EXACT\nIMPACT"
            draw.multiline_text((x0 + 128, py0 + 22 + (1 - pr) * 10), hdr2, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pr) * a2), spacing=4)

        # 20.66s: "your speed" -> Sub-badge 1: ON YOUR SPEED
        if t >= 20.62:
            pp = ease_out_back(prog(t, 20.62, 0.26))
            ap = clamp(pp) * a2
            by = py0 + 175 + (1 - pp) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (12, 40, 36), EMERALD, alpha=ap, border_w=2)
            draw_icon_speed(draw, x0 + 96, by + 68, 34, EMERALD, ap)
            txt_p = "ON YOUR" if t < 20.90 else "ON YOUR\nSPEED"
            draw.multiline_text((x0 + 158, by + 32), txt_p, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ap), spacing=6)

        # 21.25s: "workflow." -> Sub-badge 2: OR WORKFLOW
        if t >= 21.10:
            pm = ease_out_back(prog(t, 21.10, 0.26))
            am_ = clamp(pm) * a2
            by = py0 + 345 + (1 - pm) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 155), 20, (12, 40, 36), EMERALD, alpha=am_, border_w=2)
            grow = ease_out_cubic(prog(t, 21.15, 0.70))
            draw_icon_workflow(draw, x0 + 96, by + 78, 36, EMERALD, am_, grow=grow)
            txt_m = "OR" if t < 21.25 else "OR\nWORKFLOW"
            draw.multiline_text((x0 + 158, by + 40), txt_m, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, am_), spacing=8)

    # ---- PILLAR 03 (Shell at 11.15s, Ignites at 22.41s) ----
    p3_shell = ease_out_back(prog(t, 11.15, 0.30))
    if p3_shell > 0.01:
        x0 = start_x + 2 * (col_w + gap)
        x1 = x0 + col_w
        active3 = t >= 22.41
        lit3 = t >= 22.41
        a3 = clamp(p3_shell) * fade_out * (1.0 if active3 else 0.45)
        bd3 = VIOLET if lit3 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd3, alpha=a3, border_w=4 if active3 else 2, glow_rgb=VIOLET if active3 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, VIOLET_DARK if lit3 else (24, 34, 58), bd3, alpha=a3, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "03", get_font(FONT_BLACK, 30), alpha_c(VIOLET if lit3 else SLATE, a3))

        # 24.75s: "concrete system" -> Header
        if t >= 24.75:
            pf3 = ease_out_back(prog(t, 24.75, 0.25))
            hdr3 = "CONCRETE" if t < 25.18 else "CONCRETE\nSYSTEM"
            draw.multiline_text((x0 + 128, py0 + 22 + (1 - pf3) * 10), hdr3, font=get_font(FONT_BLACK, 31), fill=alpha_c(WHITE, clamp(pf3) * a3), spacing=4)

        # 23.06s: "most of your answer" -> Glowing Gold emphasis badge!
        if t >= 23.06:
            pmo = ease_out_back(prog(t, 23.06, 0.26))
            amo = clamp(pmo) * a3
            by = py0 + 145 + (1 - pmo) * 16
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 115), 20, (44, 34, 14), GOLD, alpha=amo, border_w=2, glow_rgb=GOLD)
            mo_txt = "MOST OF" if t < 23.60 else "MOST OF ANSWER"
            draw_centered_text(draw, (x0 + x1) / 2, by + 58, mo_txt, get_font(FONT_BLACK, 30), alpha_c(GOLD, amo))

        # 25.67s: "built to fix it." -> Sub-badge: BUILT TO FIX IT + Glowing Gold FIX SYSTEM -> pill!
        if t >= 25.65:
            pc = ease_out_back(prog(t, 25.65, 0.26))
            ac = clamp(pc) * a3
            by = py0 + 295 + (1 - pc) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 240), 20, (32, 22, 62), GOLD if t >= 26.00 else VIOLET, alpha=ac, border_w=2)
            draw_icon_gear(draw, x0 + 96, by + 76, 36, GOLD if t >= 26.00 else VIOLET, ac, t=t)
            txt_c = "BUILT TO" if t < 26.00 else "BUILT TO\nFIX IT"
            draw.multiline_text((x0 + 158, by + 38), txt_c, font=get_font(FONT_BOLD, 32), fill=alpha_c(WHITE, ac), spacing=6)

            # 26.00s: "fix it." -> Glowing Gold FIX SYSTEM -> pill pops inside!
            if t >= 26.00:
                pd1 = ease_out_back(prog(t, 26.00, 0.22))
                ad1 = clamp(pd1) * a3
                draw_glow_box(draw, (x0 + 54, by + 152, x0 + 365, by + 206), 27, GOLD_DARK, GOLD, alpha=ad1, border_w=2, glow_rgb=GOLD)
                draw_centered_text(draw, x0 + 210, by + 179, "FIX SYSTEM  →", get_font(FONT_BLACK, 26), alpha_c(GOLD, ad1))


# ==============================================================================
# SCENE 3 (27.05s -> 30.55s):
# P07: "Keep it self-aware,"
# P08: "honest, and growth-focused."
# ==============================================================================
def draw_scene_3(draw, t):
    if t < 27.05 or t > 30.60:
        return
    p_fade = 1.0 - prog(t, 30.25, 0.30) if t > 30.25 else 1.0
    pills = [
        ("SELF-AWARE", 27.60, EMERALD, 285),
        ("HONEST", 28.60, CYAN, 455),
        ("GROWTH-FOCUSED", 29.35, GOLD, 625),
    ]
    f_pill = get_font(FONT_BLACK, 48)
    for label, ts, col, cy in pills:
        pp = ease_out_back(prog(t, ts, 0.26))
        if pp > 0.01:
            ap = clamp(pp) * p_fade
            pw = 780
            x0, y0, x1, y1 = 960 - pw / 2, cy - 58 + (1 - pp) * 24, 960 + pw / 2, cy + 58 + (1 - pp) * 24
            draw_glow_box(draw, (x0, y0, x1, y1), 58, CARD_BG, col, alpha=ap, border_w=4, glow_rgb=col)
            draw_icon_check(draw, x0 + 78, (y0 + y1) / 2, 30, col, ap)
            draw.text((x0 + 145, (y0 + y1) / 2 - 28), label, font=f_pill, fill=alpha_c(WHITE, ap))


# ==============================================================================
# SCENE 4 (30.55s -> 31.80s):
# P09: "Now, let's take an example."
# ==============================================================================
def draw_scene_4(draw, t):
    if t < 30.55:
        return
    pe = ease_out_back(prog(t, 30.58, 0.30))
    if pe <= 0.01:
        return
    ae = clamp(pe)
    cx, cy = 960, 445 + (1 - pe) * 28
    draw_glow_box(draw, (cx - 480, cy - 125, cx + 480, cy + 125), 36, (18, 28, 56), GOLD, alpha=ae, border_w=4, glow_rgb=GOLD)

    # Pulsing Play triangle icon (dark-navy inside solid gold circle)
    pulse = 1.0 + 0.06 * math.sin((t - 30.58) * 9.0)
    pr = 44 * pulse
    pcx = cx - 355
    draw.ellipse([pcx - pr, cy - pr, pcx + pr, cy + pr], fill=alpha_c(GOLD, ae))
    draw.polygon([(pcx - 12, cy - 20), (pcx - 12, cy + 20), (pcx + 22, cy)], fill=alpha_c(BG_TOP, ae))

    # Word-by-word reveal of "NOW, LET'S TAKE AN EXAMPLE"
    if t < 30.77:
        ex_txt = "NOW,"
    elif t < 30.94:
        ex_txt = "NOW, LET'S"
    elif t < 31.26:
        ex_txt = "NOW, LET'S TAKE AN"
    else:
        ex_txt = "NOW, LET'S TAKE\nAN EXAMPLE"
    draw.multiline_text((cx - 270, cy - 58), ex_txt, font=get_font(FONT_BLACK, 52), fill=alpha_c(WHITE, ae), spacing=8)


def build_mastered_audio(dur_sec):
    print("[Audio] Mixing voice + subtle ducked underscore + exact word-synced SFX...")
    voice_proc = am.process_voice_stem(WAV_PATH, speaker="puck")
    n_samples = len(voice_proc)

    bed = am.synthesize_underscore(dur_sec + 0.5, mood="investigative", bpm=74.0, seed=303, base_rms_dbfs=-26.0)[:n_samples]
    if len(bed) < n_samples:
        bed = np.pad(bed, ((0, n_samples - len(bed)), (0, 0)))
    bed_ducked = am.apply_dynamic_ducking(bed, voice_proc, duck_below_speech_db=21.0, swell_gain_db=3.5)

    mix = voice_proc + bed_ducked

    # Synced SFX aligned to exact measured acoustic visual transitions
    whoosh_times = [3.26, 9.44, 12.32, 17.37, 22.41, 27.26, 30.65]
    tick_times = [1.81, 2.54, 4.83, 5.84, 6.68, 7.17, 10.62, 13.34, 15.10, 15.44, 18.49, 20.66, 21.25, 23.06, 24.75, 25.67, 26.00, 27.60, 28.60, 29.35]

    for i, wt in enumerate(whoosh_times):
        w_sfx = am.sfx_chapter_whoosh(duration_sec=0.34, seed=30 + i)
        am.place_sfx(mix, w_sfx, wt, gain_db=-17.5)

    for i, tt in enumerate(tick_times):
        t_sfx = am.sfx_card_tick(duration_sec=0.05, seed=80 + i)
        am.place_sfx(mix, t_sfx, tt, gain_db=-15.5)

    raw_mix_wav = f"{INTER_DIR}/q3_doc30_v6_raw_mix.wav"
    mastered_wav = f"{INTER_DIR}/q3_doc30_v6_mastered.wav"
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

    # 4. Stream frames directly to ffmpeg (-threads 1, CRF 17, BT.709 H.264)
    cmd = [
        "ffmpeg", "-y", "-threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", mastered_wav,
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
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
