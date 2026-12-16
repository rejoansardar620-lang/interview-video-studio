#!/usr/bin/env python3
"""
Q05 Standalone Documentary Animation Explainer — V6 (30.50s @ 24fps = 732 frames)
Topic: "What do you know about our company?"
Strictly synchronized 1:1 to doc_q5_explainer_30s_puck.wav (29.990s + 0.51s end pad = 30.500s).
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
WAV_PATH = f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q5_explainer_30s_puck.wav"
MODULES_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/modules"
INTER_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/q5_doc30_v6"
QA_DIR = f"{INTER_DIR}/qa"
OUT_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/output"

OUT_VIDEO = f"{OUT_DIR}/q05_company_research_animation_30s_1080p.mp4"
OUT_SRT = f"{OUT_DIR}/q05_company_research_animation_30s_en.srt"

os.makedirs(INTER_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, MODULES_DIR)

import audio_mastering as am

W, H = 1920, 1080
FPS = 24
PAD_START_SEC = 0.0
PAD_END_SEC = 0.51
TARGET_DUR_SEC = 30.50
TOTAL_FRAMES = 732  # 30.50 * 24 = 732 frames exactly

# Palette (Dark Modern 2.5D Explainer — 1:1 match with render_q1_explainer_synced_v5.py)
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


# Exact verified spoken phrases (measured 10ms RMS phrase map)
PHRASES = [
    ("P01", 0.00, 2.51, "When an interviewer asks what you know about their company,"),
    ("P02", 2.85, 6.78, "never recite the first line from their homepage or admit you did not check."),
    ("P03", 7.18, 8.75, "Show you actually did your homework."),
    ("P04", 9.20, 11.30, "Follow a simple three-part structure."),
    ("P05", 11.88, 16.12, "First, explain clearly what core products the company builds and who they help."),
    ("P06", 16.85, 21.49, "Second, mention one recent product launch, update, or milestone you noticed."),
    ("P07", 22.16, 25.62, "Third, share why their engineering culture genuinely excites you."),
    ("P08", 26.14, 27.75, "Keep it researched, specific,"),
    ("P09", 27.99, 28.53, "and authentic."),
    ("P10", 29.01, 29.91, "Now, let's take an example."),
]


def est_syllables(word):
    w = re.sub(r"[^a-zA-Z0-9]", "", word).lower()
    if w == "60second":
        return 4.0
    if w == "threepart":
        return 2.0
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
    raw_dur = len(pcm) / sr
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
    return raw_dur, phrase_words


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


# Pre-render static dark gradient + subtle tech grid background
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
RNG = np.random.default_rng(105)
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
# Crisp Vector Icons (Zero Unicode Tofu!)
# ==============================================================================
def draw_icon_person(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    hr = r * 0.34
    draw.ellipse([cx - hr, cy - r * 0.58, cx + hr, cy - r * 0.58 + 2 * hr], outline=c, width=4)
    draw.arc([cx - r * 0.65, cy - r * 0.02, cx + r * 0.65, cy + r * 0.95], 195, 345, fill=c, width=4)


def draw_icon_users(draw, cx, cy, r, col, alpha):
    """Two-person user/customer icon for WHO THEY HELP."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Primary person (left-center)
    lx = cx - r * 0.22
    hr = r * 0.28
    draw.ellipse([lx - hr, cy - r * 0.55, lx + hr, cy - r * 0.55 + 2 * hr], outline=c, width=3)
    draw.arc([lx - r * 0.52, cy - r * 0.02, lx + r * 0.52, cy + r * 0.85], 195, 345, fill=c, width=3)
    # Secondary person (right, slightly smaller)
    rx = cx + r * 0.36
    hr2 = r * 0.22
    draw.ellipse([rx - hr2, cy - r * 0.42, rx + hr2, cy - r * 0.42 + 2 * hr2], outline=c, width=3)
    draw.arc([rx - r * 0.38, cy + r * 0.04, rx + r * 0.38, cy + r * 0.72], 210, 345, fill=c, width=3)


def draw_icon_cube(draw, cx, cy, r, col, alpha):
    """Isometric 3D product cube icon for WHAT THEY BUILD."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    dx = r * 0.64
    dy = r * 0.34
    top = (cx, cy - r * 0.68)
    tr = (cx + dx, cy - dy)
    br = (cx + dx, cy + dy)
    bot = (cx, cy + r * 0.68)
    bl = (cx - dx, cy + dy)
    tl = (cx - dx, cy - dy)
    mid = (cx, cy)
    # Top face subtle tint
    draw.polygon([top, tr, mid, tl], fill=alpha_c(col, alpha * 0.22))
    # Outer hexagon
    draw.line([top, tr, br, bot, bl, tl, top], fill=c, width=3)
    # Inner cube edges
    draw.line([tl, mid, tr], fill=c, width=3)
    draw.line([mid, bot], fill=c, width=3)


def draw_icon_rocket(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    pts = [
        (cx, cy - r * 0.72),
        (cx + r * 0.35, cy - r * 0.1),
        (cx + r * 0.25, cy + r * 0.45),
        (cx - r * 0.25, cy + r * 0.45),
        (cx - r * 0.35, cy - r * 0.1),
    ]
    draw.polygon(pts, outline=c, fill=alpha_c(col, alpha * 0.18))
    draw.line(pts + [pts[0]], fill=c, width=3)
    draw.ellipse([cx - r * 0.14, cy - r * 0.26, cx + r * 0.14, cy + r * 0.02], outline=c, width=3)


def draw_icon_pulse_star(draw, cx, cy, r, col, alpha):
    """Upward trend / milestone beacon icon for UPDATE YOU NOTICED."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.rounded_rectangle([cx - r * 0.65, cy - r * 0.55, cx + r * 0.65, cy + r * 0.55], radius=8, outline=c, width=3)
    draw.line(
        [
            (cx - r * 0.42, cy + r * 0.25),
            (cx - r * 0.12, cy - r * 0.05),
            (cx + r * 0.10, cy + r * 0.12),
            (cx + r * 0.42, cy - r * 0.28),
        ],
        fill=c,
        width=4,
    )
    # Arrowhead at top-right
    draw.line([(cx + r * 0.20, cy - r * 0.28), (cx + r * 0.42, cy - r * 0.28), (cx + r * 0.42, cy - r * 0.06)], fill=c, width=3)


def draw_icon_spark(draw, cx, cy, r, col, alpha):
    """4-point energy spark icon for GENUINELY EXCITES YOU."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    pts = [
        (cx, cy - r * 0.72),
        (cx + r * 0.22, cy - r * 0.22),
        (cx + r * 0.72, cy),
        (cx + r * 0.22, cy + r * 0.22),
        (cx, cy + r * 0.72),
        (cx - r * 0.22, cy + r * 0.22),
        (cx - r * 0.72, cy),
        (cx - r * 0.22, cy - r * 0.22),
    ]
    draw.polygon(pts, fill=alpha_c(col, alpha * 0.24), outline=c)
    draw.line(pts + [pts[0]], fill=c, width=3)


def draw_icon_browser(draw, cx, cy, r, col, alpha):
    """Browser window icon for RECITE HOMEPAGE LINE."""
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.rounded_rectangle([cx - r * 0.72, cy - r * 0.54, cx + r * 0.72, cy + r * 0.54], radius=6, outline=c, width=3)
    draw.line([(cx - r * 0.72, cy - r * 0.22), (cx + r * 0.72, cy - r * 0.22)], fill=c, width=2)
    draw.line([(cx - r * 0.45, cy + r * 0.05), (cx + r * 0.45, cy + r * 0.05)], fill=c, width=3)
    draw.line([(cx - r * 0.45, cy + r * 0.28), (cx + r * 0.15, cy + r * 0.28)], fill=c, width=3)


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


def draw_vector_x(draw, cx, cy, r, col, alpha, width=4):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.line([(cx - r, cy - r), (cx + r, cy + r)], fill=c, width=width)
    draw.line([(cx + r, cy - r), (cx - r, cy + r)], fill=c, width=width)


def draw_vector_arrow_right(draw, cx, cy, length, col, alpha, width=3):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    x0 = cx - length / 2
    x1 = cx + length / 2
    draw.line([(x0, cy), (x1, cy)], fill=c, width=width)
    draw.line([(x1 - 7, cy - 6), (x1, cy), (x1 - 7, cy + 6)], fill=c, width=width)


# ==============================================================================
# TOP HUD
# ==============================================================================
def draw_top_hud(draw, t, dur):
    # Thin progress rail at very top
    pct = clamp(t / dur)
    draw.rectangle([0, 0, W, 6], fill=(22, 33, 56, 200))
    draw.rectangle([0, 0, int(W * pct), 6], fill=CYAN + (255,))

    # Top-left badge: Q05  |  INTERVIEW GUIDE
    f_tag = get_font(FONT_MONO, 20)
    draw_glow_box(draw, (56, 30, 386, 74), 22, (15, 25, 48), (45, 75, 115), alpha=0.92, border_w=2)
    draw.ellipse([74, 46, 86, 58], fill=CYAN + (255,))
    draw.text((98, 40), "Q05  |  INTERVIEW GUIDE", font=f_tag, fill=WHITE + (235,))

    # Top-right 3-step HUD (visible during 11.4s -> 25.9s)
    if 11.40 <= t <= 25.95:
        hud_a = ease_out_cubic(prog(t, 11.40, 0.35))
        if t > 25.55:
            hud_a *= 1.0 - prog(t, 25.55, 0.38)
        steps = [
            ("01 CORE PRODUCTS", 11.88, 16.80, CYAN, 255),
            ("02 RECENT UPDATE", 16.85, 22.10, EMERALD, 255),
            ("03 CULTURE", 22.16, 25.90, VIOLET, 200),
        ]
        total_w = sum(s[4] for s in steps) + 16 * 2
        sx = W - 56 - total_w
        f_pill = get_font(FONT_BOLD, 18)
        for label, s_start, s_end, col, pw in steps:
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
# BOTTOM KINETIC CAPTIONS (100% Word-Synchronized)
# ==============================================================================
def draw_kinetic_captions(draw, t, phrase_words):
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
# SCENE 1 (0.00s -> 9.00s):
#   P01 (0.00-2.51): "When an interviewer asks what you know about their company,"
#   P02 (2.85-6.78): "never recite the first line from their homepage or admit you did not check."
#   P03 (7.18-8.75): "Show you actually did your homework."
# ==============================================================================
def draw_scene_1(draw, t):
    if t > 9.05:
        return
    fade_out = 1.0 - prog(t, 8.65, 0.36) if t > 8.65 else 1.0

    # Shift left smoothly when P02 starts at 2.85s; lift slightly at 7.18s for Gold Homework badge
    shift = ease_out_cubic(prog(t, 2.85, 0.45))
    lift = ease_out_cubic(prog(t, 7.18, 0.35))
    left_cx = 960 - shift * 430
    top_y_shift = -lift * 28

    # Dim upper cards slightly once Gold badge takes spotlight at 7.18s
    dim_upper = 1.0 - 0.35 * lift

    # 0.30s: "interviewer" -> Interviewer avatar badge
    p_int = ease_out_back(prog(t, 0.28, 0.32))
    if p_int > 0.01:
        a = clamp(p_int) * fade_out * dim_upper
        yc = 205 + top_y_shift + (1 - p_int) * 24
        draw_glow_box(draw, (left_cx - 190, yc - 42, left_cx + 190, yc + 42), 42, (16, 28, 52), CYAN, alpha=a, border_w=2, glow_rgb=CYAN)
        draw_icon_person(draw, left_cx - 135, yc, 25, CYAN, a)
        draw.text((left_cx - 90, yc - 16), "INTERVIEWER", font=get_font(FONT_BOLD, 26), fill=alpha_c(WHITE, a))

    # 0.84s: "what you know about their company" -> Glowing Cyan speech bubble
    p_bub = ease_out_back(prog(t, 0.84, 0.32))
    if p_bub > 0.01:
        a = clamp(p_bub) * fade_out * dim_upper
        bx0, by0, bx1, by1 = left_cx - 340, 295 + top_y_shift, left_cx + 340, 575 + top_y_shift
        draw_glow_box(draw, (bx0, by0, bx1, by1), 30, CARD_BG, CYAN, alpha=a, border_w=3, glow_rgb=CYAN)
        draw.polygon([(left_cx - 18, by0), (left_cx + 18, by0), (left_cx, by0 - 22)], fill=alpha_c(CYAN, a))

        # Top kicker "WHAT DO YOU KNOW" locked to 0.84s ("what you know")
        f_kicker = get_font(FONT_BOLD, 24)
        k_txt = "WHAT" if t < 1.01 else ("WHAT YOU" if t < 1.24 else "WHAT YOU KNOW")
        draw_centered_text(draw, left_cx, by0 + 52, k_txt, f_kicker, alpha_c(CYAN, a))

        # Hero quote "ABOUT OUR COMPANY?" locked to 1.46s / 1.72s / 1.86s
        f_q = get_font(FONT_BLACK, 54)
        q_words = [
            ("“ABOUT", 1.46, left_cx - 88, by0 + 132),
            ("OUR", 1.72, left_cx + 112, by0 + 132),
            ("COMPANY?”", 1.86, left_cx, by0 + 212),
        ]
        for wtxt, ws, wx, wy in q_words:
            wp = ease_out_back(prog(t, ws, 0.18))
            if wp > 0.01:
                col = GOLD if (ws <= t <= ws + 0.32) else WHITE
                draw_centered_text(draw, wx, wy + (1 - wp) * 14, wtxt, f_q, alpha_c(col, clamp(wp) * fade_out * dim_upper))

    # 2.85s: "never" -> Right Crimson warning card "NEVER DO THIS"
    p_not = ease_out_back(prog(t, 2.85, 0.34))
    if p_not > 0.01:
        a = clamp(p_not) * fade_out * dim_upper
        rcx = 1390
        rx0, ry0, rx1, ry1 = rcx - 355, 225 + top_y_shift, rcx + 355, 600 + top_y_shift
        draw_glow_box(draw, (rx0, ry0, rx1, ry1), 30, (34, 14, 24), CRIMSON, alpha=a, border_w=3, glow_rgb=CRIMSON)

        # Top badge "NEVER DO THIS" with crisp vector X
        f_bad = get_font(FONT_BLACK, 25)
        draw_glow_box(draw, (rcx - 175, ry0 - 25, rcx + 175, ry0 + 25), 25, CRIMSON_DARK, CRIMSON, alpha=a, border_w=2)
        draw_vector_x(draw, rcx - 125, ry0, 8, CRIMSON, a, width=4)
        draw.text((rcx - 98, ry0 - 15), "NEVER DO THIS", font=f_bad, fill=alpha_c(WHITE, a))

        # Row 1 (3.19s: "recite ... homepage"): RECITE HOMEPAGE LINE
        p_r1 = ease_out_back(prog(t, 3.19, 0.26))
        if p_r1 > 0.01:
            ar1 = clamp(p_r1) * a
            y_r1 = ry0 + 68 + (1 - p_r1) * 16
            draw_glow_box(draw, (rx0 + 36, y_r1, rx1 - 36, y_r1 + 112), 20, (52, 18, 32), CRIMSON, alpha=ar1, border_w=2)
            draw_icon_browser(draw, rx0 + 100, y_r1 + 56, 30, CRIMSON, ar1)
            if t < 4.47:
                r1_txt = "RECITE" if t < 3.62 else "RECITE FIRST LINE"
            else:
                r1_txt = "RECITE HOMEPAGE LINE"
            draw.text((rx0 + 154, y_r1 + 38), r1_txt, font=get_font(FONT_BLACK, 34), fill=alpha_c(GOLD if 4.47 <= t <= 5.05 else WHITE, ar1))

        # Row 2 (5.48s: "admit you did not check"): DID NOT CHECK
        p_r2 = ease_out_back(prog(t, 5.48, 0.26))
        if p_r2 > 0.01:
            ar2 = clamp(p_r2) * a
            y_r2 = ry0 + 206 + (1 - p_r2) * 16
            draw_glow_box(draw, (rx0 + 36, y_r2, rx1 - 36, y_r2 + 112), 20, (52, 18, 32), CRIMSON, alpha=ar2, border_w=2)
            draw_vector_x(draw, rx0 + 100, y_r2 + 56, 18, CRIMSON, ar2, width=5)
            if t < 6.01:
                r2_txt = "ADMIT YOU..."
            elif t < 6.21:
                r2_txt = "DID"
            elif t < 6.43:
                r2_txt = "DID NOT"
            else:
                r2_txt = "DID NOT CHECK"
            draw.text((rx0 + 154, y_r2 + 38), r2_txt, font=get_font(FONT_BLACK, 36), fill=alpha_c(GOLD if 6.01 <= t <= 6.75 else WHITE, ar2))

        # Animated Crimson vector X slash across warning card at 6.38s -> 6.78s
        p_slash = ease_out_cubic(prog(t, 6.38, 0.36))
        if p_slash > 0.01:
            s1 = clamp(p_slash * 2.0)
            s2 = clamp((p_slash - 0.5) * 2.0)
            sx0, sy0, sx1, sy1 = rx0 + 44, ry0 + 52, rx1 - 44, ry1 - 38
            draw.line([(sx0, sy0), (sx0 + (sx1 - sx0) * s1, sy0 + (sy1 - sy0) * s1)], fill=alpha_c(CRIMSON, 0.88 * fade_out * dim_upper), width=11)
            if s2 > 0.01:
                draw.line([(sx1, sy0), (sx1 - (sx1 - sx0) * s2, sy0 + (sy1 - sy0) * s2)], fill=alpha_c(CRIMSON, 0.88 * fade_out * dim_upper), width=11)

    # 7.18s: P03 "Show you actually did your homework." -> Glowing Gold Hero Badge
    p_hw = ease_out_back(prog(t, 7.18, 0.34))
    if p_hw > 0.01:
        ah = clamp(p_hw) * fade_out
        cx, cy = 960, 735 + (1 - p_hw) * 32
        bw = 820
        draw_glow_box(draw, (cx - bw / 2, cy - 72, cx + bw / 2, cy + 72), 36, (38, 30, 12), GOLD, alpha=ah, border_w=4, glow_rgb=GOLD)
        draw_icon_check(draw, cx - bw / 2 + 78, cy, 34, GOLD, ah)

        # Kicker at 7.18s ("Show you actually"), Hero "DID YOUR HOMEWORK" at 7.96s / 8.11s / 8.28s
        k_hw = "SHOW" if t < 7.34 else ("SHOW YOU" if t < 7.46 else "SHOW YOU ACTUALLY")
        draw.text((cx - bw / 2 + 142, cy - 48), k_hw, font=get_font(FONT_BOLD, 24), fill=alpha_c(GOLD, ah))

        if t >= 7.96:
            hw_txt = "DID" if t < 8.11 else ("DID YOUR" if t < 8.28 else "DID YOUR HOMEWORK")
            draw.text((cx - bw / 2 + 142, cy - 12), hw_txt, font=get_font(FONT_BLACK, 48), fill=alpha_c(WHITE, ah))


# ==============================================================================
# SCENE 2 (9.00s -> 25.95s): The 3-Part Structure (P04 -> P07)
#   P04 (9.20-11.30): "Follow a simple three-part structure."
#   P05 (11.88-16.12): "First, explain clearly what core products the company builds and who they help."
#   P06 (16.85-21.49): "Second, mention one recent product launch, update, or milestone you noticed."
#   P07 (22.16-25.62): "Third, share why their engineering culture genuinely excites you."
# ==============================================================================
def draw_scene_2(draw, t):
    if t < 8.95 or t > 26.00:
        return
    fade_out = 1.0 - prog(t, 25.60, 0.36) if t > 25.60 else 1.0

    # Header "3-PART STRUCTURE" springs in right at 10.43s ("three-part structure.")
    p_title = ease_out_back(prog(t, 10.35, 0.34))
    if p_title > 0.01:
        at = clamp(p_title) * fade_out
        f_hdr = get_font(FONT_BLACK, 52)
        title_txt = "3-PART" if t < 10.77 else "3-PART STRUCTURE"
        draw_centered_text(draw, 960, 146 + (1 - p_title) * 18, title_txt, f_hdr, alpha_c(WHITE, at))

    col_w = 530
    gap = 55
    start_x = (W - (3 * col_w + 2 * gap)) / 2  # 110
    py0, py1 = 220, 810

    # Connector beams between pillars (shoot ONLY when narrator transitions!)
    # Beam 01 -> 02 at 16.85s ("Second,")
    b12 = ease_out_cubic(prog(t, 16.85, 0.40))
    if b12 > 0.01:
        x_a = start_x + col_w
        draw.line([(x_a, 340), (x_a + gap * b12, 340)], fill=alpha_c(EMERALD, fade_out), width=6)

    # Beam 02 -> 03 at 22.16s ("Third,")
    b23 = ease_out_cubic(prog(t, 22.16, 0.40))
    if b23 > 0.01:
        x_a = start_x + 2 * col_w + gap
        draw.line([(x_a, 340), (x_a + gap * b23, 340)], fill=alpha_c(VIOLET, fade_out), width=6)

    # ---- PILLAR 01: CORE PRODUCTS (Shell at 10.43s, Ignites at 11.88s) ----
    p1_shell = ease_out_back(prog(t, 10.43, 0.30))
    if p1_shell > 0.01:
        x0, x1 = start_x, start_x + col_w
        active1 = 11.88 <= t < 16.80
        lit1 = t >= 11.88
        a1 = clamp(p1_shell) * fade_out * (1.0 if active1 else (0.78 if lit1 else 0.45))
        bd1 = CYAN if lit1 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd1, alpha=a1, border_w=4 if active1 else 2, glow_rgb=CYAN if active1 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, CYAN_DARK if lit1 else (24, 34, 58), bd1, alpha=a1, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "01", get_font(FONT_BLACK, 30), alpha_c(CYAN if lit1 else SLATE, a1))

        # 13.42s: "core products" -> Pillar header
        if t >= 13.40:
            pf1 = ease_out_back(prog(t, 13.40, 0.24))
            hdr1 = "CORE" if t < 13.60 else "CORE\nPRODUCTS"
            draw.multiline_text((x0 + 128, py0 + 22 + (1 - pf1) * 10), hdr1, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pf1) * a1), spacing=4)

        # 14.26s: "company builds" -> Sub-badge 1: WHAT THEY BUILD (cube icon)
        if t >= 14.26:
            pb1 = ease_out_back(prog(t, 14.26, 0.26))
            ab1 = clamp(pb1) * a1
            by = py0 + 175 + (1 - pb1) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 150), 20, (14, 32, 56), CYAN, alpha=ab1, border_w=2)
            draw_icon_cube(draw, x0 + 96, by + 75, 34, CYAN, ab1)
            txt_b1 = "WHAT THEY" if t < 14.89 else "WHAT THEY\nBUILD"
            draw.multiline_text((x0 + 158, by + 38), txt_b1, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ab1), spacing=8)

        # 15.30s: "who they help." -> Sub-badge 2: WHO THEY HELP (users icon)
        if t >= 15.30:
            pb2 = ease_out_back(prog(t, 15.30, 0.26))
            ab2 = clamp(pb2) * a1
            by = py0 + 355 + (1 - pb2) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 150), 20, (14, 32, 56), CYAN, alpha=ab2, border_w=2)
            draw_icon_users(draw, x0 + 96, by + 75, 34, CYAN, ab2)
            txt_b2 = "WHO" if t < 15.76 else ("WHO THEY" if t < 15.92 else "WHO THEY\nHELP")
            draw.multiline_text((x0 + 158, by + 38), txt_b2, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ab2), spacing=8)

    # ---- PILLAR 02: RECENT MILESTONE (Shell at 10.68s, Ignites at 16.85s) ----
    p2_shell = ease_out_back(prog(t, 10.68, 0.30))
    if p2_shell > 0.01:
        x0 = start_x + col_w + gap
        x1 = x0 + col_w
        active2 = 16.85 <= t < 22.10
        lit2 = t >= 16.85
        a2 = clamp(p2_shell) * fade_out * (1.0 if active2 else (0.78 if lit2 else 0.45))
        bd2 = EMERALD if lit2 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd2, alpha=a2, border_w=4 if active2 else 2, glow_rgb=EMERALD if active2 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, EMERALD_DARK if lit2 else (24, 34, 58), bd2, alpha=a2, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "02", get_font(FONT_BLACK, 30), alpha_c(EMERALD if lit2 else SLATE, a2))

        # 18.16s: "recent" -> 20.20s: "milestone"
        if t >= 18.16:
            pf2 = ease_out_back(prog(t, 18.16, 0.25))
            hdr2 = "RECENT" if t < 20.20 else "RECENT\nMILESTONE"
            draw.multiline_text((x0 + 128, py0 + 22 + (1 - pf2) * 10), hdr2, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pf2) * a2), spacing=4)

        # 18.64s: "product launch," -> Sub-badge 1: PRODUCT LAUNCH (rocket icon)
        if t >= 18.64:
            pl1 = ease_out_back(prog(t, 18.64, 0.26))
            al1 = clamp(pl1) * a2
            by = py0 + 175 + (1 - pl1) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 150), 20, (12, 40, 36), EMERALD, alpha=al1, border_w=2)
            draw_icon_rocket(draw, x0 + 96, by + 75, 34, EMERALD, al1)
            txt_l1 = "PRODUCT" if t < 18.98 else "PRODUCT\nLAUNCH"
            draw.multiline_text((x0 + 158, by + 38), txt_l1, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, al1), spacing=8)

        # 19.30s: "update, ... you noticed." -> Sub-badge 2: UPDATE YOU NOTICED
        if t >= 19.30:
            pl2 = ease_out_back(prog(t, 19.30, 0.26))
            al2 = clamp(pl2) * a2
            by = py0 + 355 + (1 - pl2) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 150), 20, (12, 40, 36), EMERALD, alpha=al2, border_w=2)
            draw_icon_pulse_star(draw, x0 + 96, by + 75, 34, EMERALD, al2)
            txt_l2 = "UPDATE" if t < 20.65 else "UPDATE\nYOU NOTICED"
            draw.multiline_text((x0 + 158, by + 38), txt_l2, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, al2), spacing=8)

    # ---- PILLAR 03: ENGINEERING CULTURE (Shell at 10.93s, Ignites at 22.16s) ----
    p3_shell = ease_out_back(prog(t, 10.93, 0.30))
    if p3_shell > 0.01:
        x0 = start_x + 2 * (col_w + gap)
        x1 = x0 + col_w
        active3 = t >= 22.16
        lit3 = t >= 22.16
        a3 = clamp(p3_shell) * fade_out * (1.0 if active3 else 0.45)
        bd3 = VIOLET if lit3 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd3, alpha=a3, border_w=4 if active3 else 2, glow_rgb=VIOLET if active3 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, VIOLET_DARK if lit3 else (24, 34, 58), bd3, alpha=a3, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "03", get_font(FONT_BLACK, 30), alpha_c(VIOLET if lit3 else SLATE, a3))

        # 23.21s: "engineering culture" -> Pillar header
        if t >= 23.21:
            pf3 = ease_out_back(prog(t, 23.21, 0.25))
            hdr3 = "ENGINEERING" if t < 23.74 else "ENGINEERING\nCULTURE"
            draw.multiline_text((x0 + 128, py0 + 22 + (1 - pf3) * 10), hdr3, font=get_font(FONT_BLACK, 30), fill=alpha_c(WHITE, clamp(pf3) * a3), spacing=4)

        # 24.04s: "genuinely excites you." -> Sub-badge: GENUINELY EXCITES YOU + glowing gold WHY HERE -> pill
        if t >= 24.04:
            pc1 = ease_out_back(prog(t, 24.04, 0.26))
            ac1 = clamp(pc1) * a3
            by = py0 + 175 + (1 - pc1) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 160), 20, (32, 22, 62), VIOLET, alpha=ac1, border_w=2)
            draw_icon_spark(draw, x0 + 96, by + 80, 34, VIOLET, ac1)
            txt_c1 = "GENUINELY" if t < 24.87 else "GENUINELY\nEXCITES YOU"
            draw.multiline_text((x0 + 158, by + 42), txt_c1, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ac1), spacing=8)

        # 24.87s: "excites you." -> Glowing Gold pill WHY HERE ->
        if t >= 24.87:
            pw1 = ease_out_back(prog(t, 24.87, 0.26))
            aw1 = clamp(pw1) * a3
            by = py0 + 380 + (1 - pw1) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 115), 24, (36, 28, 14), GOLD, alpha=aw1, border_w=3, glow_rgb=GOLD)
            draw_glow_box(draw, (x0 + 88, by + 26, x1 - 88, by + 88), 30, GOLD_DARK, GOLD, alpha=aw1, border_w=2, glow_rgb=GOLD)
            draw.text((x0 + 132, by + 42), "WHY HERE", font=get_font(FONT_BLACK, 28), fill=alpha_c(GOLD, aw1))
            draw_vector_arrow_right(draw, x0 + 345, by + 57, 26, GOLD, aw1, width=4)


# ==============================================================================
# SCENE 3 (25.95s -> 28.85s):
#   P08 (26.14-27.75): "Keep it researched, specific,"
#   P09 (27.99-28.53): "and authentic."
# ==============================================================================
def draw_scene_3(draw, t):
    if t < 25.95 or t > 28.92:
        return
    p_fade = 1.0 - prog(t, 28.56, 0.34) if t > 28.56 else 1.0

    pills = [
        ("RESEARCHED", 26.52, EMERALD, 285),
        ("SPECIFIC", 27.22, CYAN, 455),
        ("AUTHENTIC", 28.05, GOLD, 625),
    ]
    f_pill = get_font(FONT_BLACK, 48)
    for label, ts, col, cy in pills:
        pp = ease_out_back(prog(t, ts, 0.24))
        if pp > 0.01:
            ap = clamp(pp) * p_fade
            pw = 780
            x0, y0, x1, y1 = 960 - pw / 2, cy - 58 + (1 - pp) * 24, 960 + pw / 2, cy + 58 + (1 - pp) * 24
            draw_glow_box(draw, (x0, y0, x1, y1), 58, CARD_BG, col, alpha=ap, border_w=4, glow_rgb=col)
            draw_icon_check(draw, x0 + 78, (y0 + y1) / 2, 30, col, ap)
            draw.text((x0 + 145, (y0 + y1) / 2 - 28), label, font=f_pill, fill=alpha_c(WHITE, ap))


# ==============================================================================
# SCENE 4 (28.85s -> 30.50s):
#   P10 (29.01-29.91): "Now, let's take an example."
# ==============================================================================
def draw_scene_4(draw, t):
    if t < 28.85:
        return
    pe = ease_out_back(prog(t, 28.88, 0.32))
    ae = clamp(pe)
    cx, cy = 960, 445 + (1 - pe) * 28

    draw_glow_box(draw, (cx - 485, cy - 125, cx + 485, cy + 125), 36, (18, 28, 56), GOLD, alpha=ae, border_w=4, glow_rgb=GOLD)

    # Pulsing Play triangle inside solid gold circle
    pulse = 1.0 + 0.06 * math.sin((t - 28.88) * 9.0)
    pr = 44 * pulse
    pcx = cx - 355
    draw.ellipse([pcx - pr, cy - pr, pcx + pr, cy + pr], fill=alpha_c(GOLD, ae))
    draw.polygon([(pcx - 12, cy - 20), (pcx - 12, cy + 20), (pcx + 22, cy)], fill=alpha_c(BG_TOP, ae))

    # Word-by-word reveal locked to P10 (29.01 -> 29.91s)
    if t < 29.00:
        ex_txt = ""
    elif t < 29.16:
        ex_txt = "NOW,"
    elif t < 29.25:
        ex_txt = "NOW, LET'S"
    elif t < 29.55:
        ex_txt = "NOW, LET'S TAKE AN"
    else:
        ex_txt = "NOW, LET'S TAKE\nAN EXAMPLE"

    if ex_txt:
        draw.multiline_text((cx - 270, cy - 58), ex_txt, font=get_font(FONT_BLACK, 52), fill=alpha_c(WHITE, ae), spacing=8)


# ==============================================================================
# AUDIO MASTERING (pad_start_sec=0.0, pad_end_sec=0.51 -> exact 30.50s)
# ==============================================================================
def build_mastered_audio():
    print("[Audio] Processing voice stem (speaker='puck', pad_start_sec=0.0, pad_end_sec=0.51)...")
    voice_proc = am.process_voice_stem(WAV_PATH, speaker="puck", pad_start_sec=PAD_START_SEC, pad_end_sec=PAD_END_SEC)
    target_samples = int(round(TARGET_DUR_SEC * am.SAMPLE_RATE))
    if len(voice_proc) < target_samples:
        voice_proc = np.pad(voice_proc, ((0, target_samples - len(voice_proc)), (0, 0)))
    else:
        voice_proc = voice_proc[:target_samples]
    n_samples = len(voice_proc)

    bed = am.synthesize_underscore(TARGET_DUR_SEC + 0.5, mood="investigative", bpm=74.0, seed=105, base_rms_dbfs=-26.0)[:n_samples]
    if len(bed) < n_samples:
        bed = np.pad(bed, ((0, n_samples - len(bed)), (0, 0)))
    bed_ducked = am.apply_dynamic_ducking(bed, voice_proc, duck_below_speech_db=21.0, swell_gain_db=3.5)

    # Gentle tail fade-out on bed over final 0.35s so ending is studio-clean
    fade_n = int(0.35 * am.SAMPLE_RATE)
    if fade_n < n_samples:
        ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
        bed_ducked[-fade_n:] *= ramp

    mix = voice_proc + bed_ducked

    # Exact word-synced SFX
    whoosh_times = [2.85, 7.18, 9.20, 16.85, 22.16, 26.00, 28.88]
    tick_times = [0.84, 3.19, 5.48, 6.38, 10.43, 13.42, 14.26, 15.30, 18.64, 19.30, 23.21, 24.04, 24.87, 26.52, 27.22, 28.05]

    for i, wt in enumerate(whoosh_times):
        w_sfx = am.sfx_chapter_whoosh(duration_sec=0.34, seed=120 + i)
        am.place_sfx(mix, w_sfx, wt, gain_db=-17.5)

    for i, tt in enumerate(tick_times):
        t_sfx = am.sfx_card_tick(duration_sec=0.05, seed=150 + i)
        am.place_sfx(mix, t_sfx, tt, gain_db=-15.5)

    raw_mix_wav = f"{INTER_DIR}/q5_doc30_v6_raw_mix.wav"
    mastered_wav = f"{INTER_DIR}/q5_doc30_v6_mastered.wav"
    am.save_wav_pcm(raw_mix_wav, mix, bit_depth=16)

    _, _, report = am.master_audio_two_pass(
        raw_mix_wav, mastered_wav, target_i=-14.0, target_tp=-1.5, target_lra=7.0, output_format="wav"
    )
    print(f"[Audio] Mastered report: {report}")
    return mastered_wav, report


def build_qa_contact_sheet(video_path, out_png):
    timestamps = [2.10, 6.65, 8.45, 25.30, 28.35, 29.75]
    labels = [
        "02.10s | S1 Quote",
        "06.65s | S1 Crimson X",
        "08.45s | S1 Homework",
        "25.30s | S2 3-Pillars",
        "28.35s | S3 Checkmarks",
        "29.75s | S4 Hero Play",
    ]
    tw, th = 640, 360
    sheet = Image.new("RGB", (tw * 3, th * 2), (7, 11, 24))
    draw = ImageDraw.Draw(sheet)
    f_lbl = get_font(FONT_MONO, 18)

    for idx, (ts, lbl) in enumerate(zip(timestamps, labels)):
        frame_png = f"{QA_DIR}/frame_{idx + 1}.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-threads", "1",
                "-ss", f"{ts:.2f}", "-i", video_path,
                "-frames:v", "1", "-vf", f"scale={tw}:{th}",
                frame_png,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        im = Image.open(frame_png).convert("RGB")
        col = idx % 3
        row = idx // 3
        sheet.paste(im, (col * tw, row * th))
        draw.rectangle([col * tw + 8, row * th + 8, col * tw + 275, row * th + 38], fill=(7, 11, 24))
        draw.text((col * tw + 16, row * th + 13), lbl, font=f_lbl, fill=GOLD)

    sheet.save(out_png)
    print(f"[QA] 6-frame contact sheet saved -> {out_png}")


def main():
    raw_dur, phrase_words = build_word_timings(WAV_PATH)
    print(f"[Sync] Raw WAV={raw_dur:.3f}s -> Padded Target={TARGET_DUR_SEC:.3f}s, Total frames={TOTAL_FRAMES} @ {FPS}fps")

    # 1. Write exact SRT
    write_srt(phrase_words, OUT_SRT)
    print(f"[SRT] Written -> {OUT_SRT}")

    # 2. Mix & master audio
    mastered_wav, _ = build_mastered_audio()

    # 3. Pre-render base dark studio background
    base_bg = make_base_bg()

    # 4. Stream frames directly to ffmpeg (-threads 1, 1920x1080, 24fps, CRF 17, BT.709, 320k AAC 48kHz stereo)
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

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / FPS
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")

        draw_particles(draw, t)
        draw_top_hud(draw, t, TARGET_DUR_SEC)

        draw_scene_1(draw, t)
        draw_scene_2(draw, t)
        draw_scene_3(draw, t)
        draw_scene_4(draw, t)

        draw_kinetic_captions(draw, t, phrase_words)

        frame = Image.alpha_composite(base_bg, overlay)
        proc.stdin.write(frame.convert("RGB").tobytes())
        if (f_idx + 1) % 120 == 0 or f_idx == TOTAL_FRAMES - 1:
            print(f"[Render] Frame {f_idx + 1}/{TOTAL_FRAMES} ({t:.2f}s)")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")
    print(f"[Done] Rendered -> {OUT_VIDEO}")

    # 5. Extract 6-frame QA contact sheet
    qa_png = f"{QA_DIR}/qa_q05_30s_v6.png"
    build_qa_contact_sheet(OUT_VIDEO, qa_png)


if __name__ == "__main__":
    main()
