#!/usr/bin/env python3
"""
Q1 Standalone Animation Explainer — V5 (100% Acoustic Word-Synced Motion Graphics)
Strictly synchronized 1:1 to doc_q1_narrator_puck.wav (37.010s @ 24fps = 888 frames).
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
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# Paths
WORKSPACE = "."
WAV_PATH = f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q1_narrator_puck.wav"
MODULES_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/modules"
INTER_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/q1_v5_sync"
OUT_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/output"

OUT_VIDEO = f"{OUT_DIR}/q01_tell_me_about_yourself_animation_synced_1080p.mp4"
OUT_SRT = f"{OUT_DIR}/q01_tell_me_about_yourself_animation_synced_en.srt"

os.makedirs(INTER_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, MODULES_DIR)

import audio_mastering as am

W, H = 1920, 1080
FPS = 24

# Palette (Dark Modern 2.5D Explainer — Techno Vedant / Studio Motion Graphics)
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
    ("P01", 0.02, 2.46, "When an interviewer says, 'Tell me about yourself,'"),
    ("P02", 2.70, 5.34, "they are not asking for your entire life story."),
    ("P03", 5.81, 10.60, "They want a crisp, 60-second pitch that connects your background directly to this role."),
    ("P04", 11.62, 13.34, "Follow a simple three-part structure."),
    ("P05", 13.82, 15.31, "Start with your current foundation,"),
    ("P06", 15.51, 17.62, "your degree and core technical skills."),
    ("P07", 18.30, 19.88, "Then back it up with real proof,"),
    ("P08", 20.12, 23.16, "like a standout project and measurable internship impact."),
    ("P09", 23.70, 25.42, "Finally, connect the dots to the future."),
    ("P10", 25.89, 28.69, "Show why you want this exact Software Engineer role,"),
    ("P11", 28.97, 31.27, "and how you plan to contribute to the team from day one."),
    ("P12", 32.17, 32.94, "Keep it confident,"),
    ("P13", 33.16, 33.84, "structured,"),
    ("P14", 34.05, 35.04, "and under one minute."),
    ("P15", 35.58, 36.55, "Now, let's take an example."),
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


# Pre-render static dark gradient + subtle grid background (fast!)
def make_base_bg():
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    r = BG_TOP[0] * (1 - y) + BG_BOT[0] * y
    g = BG_TOP[1] * (1 - y) + BG_BOT[1] * y
    b = BG_TOP[2] * (1 - y) + BG_BOT[2] * y
    # Subtle center-top radial glow
    dist2 = (x * 0.9) ** 2 + ((y - 0.35) * 1.4) ** 2
    glow = np.exp(-dist2 * 2.2) * 18.0
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(r + glow * 0.35, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(g + glow * 0.75, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(b + glow * 1.35, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    # Subtle tech grid
    step = 64
    for gx in range(0, W, step):
        od.line([(gx, 0), (gx, H)], fill=(56, 189, 248, 12), width=1)
    for gy in range(0, H, step):
        od.line([(0, gy), (W, gy)], fill=(56, 189, 248, 12), width=1)
    img = Image.alpha_composite(img, overlay)
    return img


# Floating particles deterministic seed
RNG = np.random.default_rng(42)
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


# Vector icons (crisp anti-aliased geometry)
def draw_icon_person(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Head
    hr = r * 0.34
    draw.ellipse([cx - hr, cy - r * 0.58, cx + hr, cy - r * 0.58 + 2 * hr], outline=c, width=4)
    # Shoulders arc
    draw.arc([cx - r * 0.65, cy - r * 0.02, cx + r * 0.65, cy + r * 0.95], 195, 345, fill=c, width=4)


def draw_icon_book(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Open book pages
    draw.rounded_rectangle([cx - r * 0.75, cy - r * 0.55, cx - 2, cy + r * 0.55], radius=6, outline=c, width=3)
    draw.rounded_rectangle([cx + 2, cy - r * 0.55, cx + r * 0.75, cy + r * 0.55], radius=6, outline=c, width=3)
    for dy in (-0.25, 0.0, 0.25):
        draw.line([(cx - r * 0.58, cy + r * dy), (cx - r * 0.16, cy + r * dy)], fill=c, width=2)
        draw.line([(cx + r * 0.16, cy + r * dy), (cx + r * 0.58, cy + r * dy)], fill=c, width=2)


def draw_icon_gradcap(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    pts = [(cx, cy - r * 0.45), (cx + r * 0.85, cy - r * 0.05), (cx, cy + r * 0.35), (cx - r * 0.85, cy - r * 0.05)]
    draw.polygon(pts, outline=c, fill=alpha_c(col, alpha * 0.18))
    draw.line([pts[0], pts[1], pts[2], pts[3], pts[0]], fill=c, width=3)
    draw.arc([cx - r * 0.48, cy + r * 0.05, cx + r * 0.48, cy + r * 0.65], 10, 170, fill=c, width=3)


def draw_icon_code(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.line([(cx - r * 0.35, cy - r * 0.38), (cx - r * 0.72, cy), (cx - r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.35, cy - r * 0.38), (cx + r * 0.72, cy), (cx + r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.12, cy - r * 0.45), (cx - r * 0.12, cy + r * 0.45)], fill=c, width=3)


def draw_icon_rocket(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Diamond/rocket nose
    pts = [(cx, cy - r * 0.72), (cx + r * 0.35, cy - r * 0.1), (cx + r * 0.25, cy + r * 0.45),
           (cx - r * 0.25, cy + r * 0.45), (cx - r * 0.35, cy - r * 0.1)]
    draw.polygon(pts, outline=c, fill=alpha_c(col, alpha * 0.18))
    draw.line(pts + [pts[0]], fill=c, width=3)
    draw.ellipse([cx - r * 0.14, cy - r * 0.26, cx + r * 0.14, cy + r * 0.02], outline=c, width=3)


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
        draw.rounded_rectangle([bx - bw / 2, base_y - h_now, bx + bw / 2, base_y], radius=3, fill=alpha_c(col, alpha * 0.35), outline=c, width=3)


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
    draw.line([(cx - r * 0.40, cy + r * 0.02), (cx - r * 0.10, cy + r * 0.34), (cx + r * 0.44, cy - r * 0.30)], fill=alpha_c(BG_TOP, alpha), width=6)


def draw_top_hud(draw, t, dur):
    # Thin progress rail at very top
    pct = clamp(t / dur)
    draw.rectangle([0, 0, W, 6], fill=(22, 33, 56, 200))
    draw.rectangle([0, 0, int(W * pct), 6], fill=CYAN + (255,))

    # Subtle top-left badge
    f_tag = get_font(FONT_MONO, 20)
    draw_glow_box(draw, (56, 30, 380, 74), 22, (15, 25, 48), (45, 75, 115), alpha=0.92, border_w=2)
    draw.ellipse([74, 46, 86, 58], fill=CYAN + (255,))
    draw.text((98, 40), "Q01  |  INTERVIEW GUIDE", font=f_tag, fill=WHITE + (235,))

    # Top-right 3-step HUD — only lights up once Step 1 / 2 / 3 are actually reached!
    if t >= 11.55 and t < 32.0:
        hud_a = ease_out_cubic(prog(t, 11.55, 0.35))
        if t > 31.6:
            hud_a *= 1.0 - prog(t, 31.6, 0.35)
        steps = [
            ("01 FOUNDATION", 13.82, 18.20, CYAN),
            ("02 REAL PROOF", 18.30, 23.60, EMERALD),
            ("03 THE FUTURE", 23.70, 31.80, VIOLET),
        ]
        sx = W - 790
        f_pill = get_font(FONT_BOLD, 18)
        for label, s_start, s_end, col in steps:
            active = s_start <= t <= s_end
            done = t > s_end
            pw = 230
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
    The active spoken word glows in Electric Gold (#FACC15) with a highlight pill;
    already-spoken words in the current phrase remain crisp white.
    """
    active_p = None
    for p in phrase_words:
        # Hold phrase briefly (0.18s) after last word finishes for clean readability
        if p["t0"] - 0.02 <= t <= p["t1"] + 0.22:
            active_p = p
            break
    if active_p is None:
        return

    # Only include words whose onset has arrived! (Zero premature words!)
    spoken = [(w, ws, we) for (w, ws, we) in active_p["words"] if t >= ws - 0.01]
    if not spoken:
        return

    f_cap = get_font(FONT_BOLD, 40)
    # Measure full phrase layout so words stay anchored in clean positions without jitter!
    all_words = [w for (w, _, _) in active_p["words"]]
    space_w, line_h = text_size(draw, " ", f_cap)
    space_w = max(14, space_w)

    # Wrap into max 2 lines (max width 1520px)
    max_line_w = 1520
    lines = []
    cur_line = []
    cur_w = 0
    for idx, (w, ws, we) in enumerate(active_p["words"]):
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

    # Draw subtle dark frosted caption dock
    n_lines = len(lines)
    dock_h = 84 if n_lines == 1 else 142
    dock_w = min(1620, max(lw for _, lw in lines) + 110)
    dx0 = (W - dock_w) / 2
    dy0 = H - dock_h - 46
    draw_glow_box(draw, (dx0, dy0, dx0 + dock_w, dy0 + dock_h), 24, (10, 16, 32), (56, 82, 128), alpha=0.90, border_w=2)

    # Render ONLY spoken words at their exact anchored positions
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
                    # High-contrast Electric Gold pill with crisp dark obsidian text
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
# SCENE 1 (0.00s -> 5.65s): "When an interviewer says, 'Tell me about yourself,'
#                           they are not asking for your entire life story."
# ==============================================================================
def draw_scene_1(draw, t):
    if t > 5.75:
        return
    fade_out = 1.0 - prog(t, 5.40, 0.35) if t > 5.40 else 1.0

    # Shift left smoothly when P02 starts at 2.70s so the right card opens cleanly
    shift = ease_out_cubic(prog(t, 2.70, 0.45))
    left_cx = 960 - shift * 430

    # 0.33s: "interviewer" -> Interviewer avatar badge appears
    p_int = ease_out_back(prog(t, 0.28, 0.32))
    if p_int > 0.01:
        a = clamp(p_int) * fade_out
        yc = 240 + (1 - p_int) * 24
        draw_glow_box(draw, (left_cx - 190, yc - 44, left_cx + 190, yc + 44), 44, (16, 28, 52), CYAN, alpha=a, border_w=2, glow_rgb=CYAN)
        draw_icon_person(draw, left_cx - 135, yc, 26, CYAN, a)
        f_lbl = get_font(FONT_BOLD, 26)
        draw.text((left_cx - 90, yc - 16), "INTERVIEWER", font=f_lbl, fill=alpha_c(WHITE, a))

    # 1.03s: "'Tell me about yourself,'" -> Glowing quote speech bubble reveals word-by-word!
    p_bub = ease_out_back(prog(t, 1.00, 0.32))
    if p_bub > 0.01:
        a = clamp(p_bub) * fade_out
        bx0, by0, bx1, by1 = left_cx - 340, 340, left_cx + 340, 620
        draw_glow_box(draw, (bx0, by0, bx1, by1), 30, CARD_BG, CYAN, alpha=a, border_w=3, glow_rgb=CYAN)
        # Speech pointer triangle on top
        draw.polygon([(left_cx - 18, by0), (left_cx + 18, by0), (left_cx, by0 - 22)], fill=alpha_c(CYAN, a))

        # Word-by-word quote reveal locked to exact spoken words!
        f_q = get_font(FONT_BLACK, 54)
        q_words = [
            ("“TELL", 1.03, left_cx - 130, 420),
            ("ME", 1.20, left_cx + 95, 420),
            ("ABOUT", 1.53, left_cx - 145, 515),
            ("YOURSELF”", 1.77, left_cx + 125, 515),
        ]
        for wtxt, ws, wx, wy in q_words:
            wp = ease_out_back(prog(t, ws, 0.18))
            if wp > 0.01:
                col = GOLD if (ws <= t <= ws + 0.30) else WHITE
                draw_centered_text(draw, wx, wy + (1 - wp) * 14, wtxt, f_q, alpha_c(col, clamp(wp) * fade_out))

    # 3.15s: "not asking" -> Right card frame springs in with Crimson X warning
    p_not = ease_out_back(prog(t, 3.12, 0.34))
    if p_not > 0.01:
        a = clamp(p_not) * fade_out
        rcx = 1390
        rx0, ry0, rx1, ry1 = rcx - 340, 270, rcx + 340, 660
        draw_glow_box(draw, (rx0, ry0, rx1, ry1), 30, (34, 14, 24), CRIMSON, alpha=a, border_w=3, glow_rgb=CRIMSON)

        # Top badge "NOT ASKING FOR" at 3.15s (clean vector X, zero tofu)
        f_bad = get_font(FONT_BLACK, 25)
        draw_glow_box(draw, (rcx - 175, ry0 - 25, rcx + 175, ry0 + 25), 25, CRIMSON_DARK, CRIMSON, alpha=a, border_w=2)
        vx = rcx - 135
        draw.line([(vx - 8, ry0 - 8), (vx + 8, ry0 + 8)], fill=alpha_c(CRIMSON, a), width=4)
        draw.line([(vx + 8, ry0 - 8), (vx - 8, ry0 + 8)], fill=alpha_c(CRIMSON, a), width=4)
        draw.text((rcx - 108, ry0 - 15), "NOT ASKING FOR", font=f_bad, fill=alpha_c(WHITE, a))

        # Book / biography icon at 4.15s ("entire life story")
        p_life = ease_out_back(prog(t, 4.15, 0.26))
        if p_life > 0.01:
            al = clamp(p_life) * fade_out
            draw_icon_book(draw, rcx, 385, 54, CRIMSON, al)

            f_big = get_font(FONT_BLACK, 48)
            if t >= 4.20:
                draw_centered_text(draw, rcx, 495, "ENTIRE", f_big, alpha_c(GOLD if t < 4.58 else WHITE, al))
            if t >= 4.60:
                life_txt = "LIFE" if t < 4.79 else "LIFE STORY"
                draw_centered_text(draw, rcx, 565, life_txt, f_big, alpha_c(GOLD if t < 5.20 else WHITE, al))

        # Animated Crimson Slash X over the card at 4.85s right as "story." finishes!
        p_slash = ease_out_cubic(prog(t, 4.82, 0.32))
        if p_slash > 0.01:
            s1 = clamp(p_slash * 2.0)
            s2 = clamp((p_slash - 0.5) * 2.0)
            sx0, sy0, sx1, sy1 = rx0 + 48, ry0 + 62, rx1 - 48, ry1 - 44
            draw.line([(sx0, sy0), (sx0 + (sx1 - sx0) * s1, sy0 + (sy1 - sy0) * s1)], fill=alpha_c(CRIMSON, 0.85 * fade_out), width=10)
            if s2 > 0.01:
                draw.line([(sx1, sy0), (sx1 - (sx1 - sx0) * s2, sy0 + (sy1 - sy0) * s2)], fill=alpha_c(CRIMSON, 0.85 * fade_out), width=10)


# ==============================================================================
# SCENE 2 (5.65s -> 11.45s): "They want a crisp, 60-second pitch that connects
#                             your background directly to this role."
# ==============================================================================
def draw_scene_2(draw, t):
    if t < 5.60 or t > 11.55:
        return
    fade_in = ease_out_cubic(prog(t, 5.65, 0.28))
    fade_out = 1.0 - prog(t, 11.10, 0.40) if t > 11.10 else 1.0
    a_scene = fade_in * fade_out

    # Chronometer shifts slightly up once "connects" begins at 8.19s
    lift = ease_out_cubic(prog(t, 8.15, 0.42))
    dial_cy = 435 - lift * 155
    dial_r = 165 - lift * 45

    # 6.44s: "crisp, 60-second pitch" -> Animated 60-second glowing chronometer ring
    p_dial = ease_out_back(prog(t, 6.40, 0.35))
    if p_dial > 0.01:
        ad = clamp(p_dial) * a_scene
        # Outer dark ring
        draw.ellipse([960 - dial_r, dial_cy - dial_r, 960 + dial_r, dial_cy + dial_r], fill=alpha_c(CARD_BG, ad * 0.92), outline=alpha_c(CARD_BORDER, ad), width=8)
        # Animated golden arc sweep (0 -> 360 deg from 6.84s to 7.85s)
        sweep = ease_out_cubic(prog(t, 6.84, 0.95))
        if sweep > 0.01:
            draw.arc([960 - dial_r, dial_cy - dial_r, 960 + dial_r, dial_cy + dial_r], -90, -90 + 360 * sweep, fill=alpha_c(GOLD, ad), width=10)
        # Center counter "60s" at 6.84s
        if t >= 6.84:
            sec_val = int(round(60 * clamp(prog(t, 6.84, 0.60))))
            f_num = get_font(FONT_BLACK, int(74 - lift * 18))
            draw_centered_text(draw, 960, dial_cy - 14, f"{sec_val}s", f_num, alpha_c(GOLD, ad))
        # "PITCH" label inside ring at 7.63s
        if t >= 7.63:
            p_pit = ease_out_back(prog(t, 7.63, 0.22))
            f_pit = get_font(FONT_BOLD, int(30 - lift * 6))
            draw_centered_text(draw, 960, dial_cy + int(44 - lift * 10), "PITCH", f_pit, alpha_c(WHITE, clamp(p_pit) * ad))

    # 8.85s: "your background" -> Left anchor card springs in
    p_bg = ease_out_back(prog(t, 8.82, 0.30))
    if p_bg > 0.01:
        ab = clamp(p_bg) * a_scene
        lx0, ly0, lx1, ly1 = 230, 500, 740, 720
        draw_glow_box(draw, (lx0, ly0, lx1, ly1), 28, CARD_BG, CYAN, alpha=ab, border_w=3, glow_rgb=CYAN)
        draw_icon_code(draw, 330, 610, 44, CYAN, ab)
        f_c = get_font(FONT_BLACK, 38)
        draw.text((405, 562), "YOUR", font=get_font(FONT_BOLD, 24), fill=alpha_c(CYAN, ab))
        draw.text((405, 594), "BACKGROUND", font=f_c, fill=alpha_c(WHITE, ab))

    # 9.23s: "directly to" -> Animated glowing energy beam shoots left -> right!
    p_beam = ease_out_cubic(prog(t, 9.20, 0.72))
    if p_beam > 0.01:
        bx_start, bx_end, by = 748, 1170, 610
        cur_x = bx_start + (bx_end - bx_start) * p_beam
        draw.line([(bx_start, by), (cur_x, by)], fill=alpha_c(CYAN, 0.28 * a_scene), width=18)
        draw.line([(bx_start, by), (cur_x, by)], fill=alpha_c(GOLD, a_scene), width=6)
        # Arrowhead at tip
        draw.polygon([(cur_x + 12, by), (cur_x - 14, by - 14), (cur_x - 14, by + 14)], fill=alpha_c(GOLD, a_scene))
        # Pill label "DIRECTLY" on beam
        if t >= 9.23:
            f_dir = get_font(FONT_BOLD, 22)
            draw_glow_box(draw, (875, 540, 1045, 582), 20, GOLD_DARK, GOLD, alpha=clamp(p_beam * 1.6) * a_scene, border_w=2)
            draw_centered_text(draw, 960, 561, "DIRECTLY", f_dir, alpha_c(GOLD, clamp(p_beam * 1.6) * a_scene))

    # 10.04s: "this role." -> Right anchor card ignites in Emerald/Gold!
    p_role = ease_out_back(prog(t, 10.00, 0.30))
    if p_role > 0.01:
        ar = clamp(p_role) * a_scene
        rx0, ry0, rx1, ry1 = 1180, 500, 1690, 720
        draw_glow_box(draw, (rx0, ry0, rx1, ry1), 28, CARD_BG, EMERALD, alpha=ar, border_w=3, glow_rgb=EMERALD)
        draw_icon_target(draw, 1280, 610, 44, EMERALD, ar)
        draw.text((1355, 562), "THIS", font=get_font(FONT_BOLD, 24), fill=alpha_c(EMERALD, ar))
        draw.text((1355, 594), "ROLE", font=get_font(FONT_BLACK, 46), fill=alpha_c(WHITE, ar))


# ==============================================================================
# SCENE 3 (11.50s -> 31.95s): The 3-Part Structure (P04 -> P11)
# Every pillar & sub-badge appears ONLY at the exact millisecond that word is spoken!
# ==============================================================================
def draw_scene_3(draw, t):
    if t < 11.45 or t > 32.00:
        return
    fade_out = 1.0 - prog(t, 31.55, 0.42) if t > 31.55 else 1.0

    # Title "3-PART STRUCTURE" springs in right at 12.39s ("three-part structure.")
    p_title = ease_out_back(prog(t, 12.25, 0.35))
    if p_title > 0.01:
        at = clamp(p_title) * fade_out
        f_hdr = get_font(FONT_BLACK, 52)
        title_txt = "3-PART" if t < 12.82 else "3-PART STRUCTURE"
        draw_centered_text(draw, 960, 148 + (1 - p_title) * 18, title_txt, f_hdr, alpha_c(WHITE, at))

    # 3 Pillar coordinates
    col_w = 530
    gap = 55
    start_x = (W - (3 * col_w + 2 * gap)) / 2  # 110
    py0, py1 = 225, 815

    # Connector beams between pillars (shoot ONLY when narrator transitions!)
    # Beam 1->2 at 18.30s ("Then back it up")
    b12 = ease_out_cubic(prog(t, 18.30, 0.40))
    if b12 > 0.01:
        x_a = start_x + col_w
        x_b = x_a + gap
        draw.line([(x_a, 340), (x_a + gap * b12, 340)], fill=alpha_c(EMERALD, fade_out), width=6)

    # Beam 2->3 at 24.27s ("connect the dots to the future")
    b23 = ease_out_cubic(prog(t, 24.20, 0.45))
    if b23 > 0.01:
        x_a = start_x + 2 * col_w + gap
        draw.line([(x_a, 340), (x_a + gap * b23, 340)], fill=alpha_c(VIOLET, fade_out), width=6)

    # ---- PILLAR 01 (Shell at 12.39s, Ignites at 13.82s) ----
    p1_shell = ease_out_back(prog(t, 12.39, 0.30))
    if p1_shell > 0.01:
        x0, x1 = start_x, start_x + col_w
        active1 = 13.82 <= t < 18.25
        lit1 = t >= 13.82
        a1 = clamp(p1_shell) * fade_out * (1.0 if active1 else (0.78 if lit1 else 0.45))
        bd1 = CYAN if lit1 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd1, alpha=a1, border_w=4 if active1 else 2, glow_rgb=CYAN if active1 else None)

        # Number pill "01"
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, CYAN_DARK if lit1 else (24, 34, 58), bd1, alpha=a1, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "01", get_font(FONT_BLACK, 30), alpha_c(CYAN if lit1 else SLATE, a1))

        # 14.32s: "current foundation,"
        if t >= 14.32:
            pf = ease_out_back(prog(t, 14.32, 0.25))
            hdr1 = "CURRENT" if t < 14.81 else "CURRENT\nFOUNDATION"
            draw.multiline_text((x0 + 128, py0 + 24 + (1 - pf) * 10), hdr1, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pf) * a1), spacing=4)

        # 15.89s: "your degree" -> Sub-badge 1
        if t >= 15.85:
            pd = ease_out_back(prog(t, 15.85, 0.26))
            ad = clamp(pd) * a1
            by = py0 + 175 + (1 - pd) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (14, 32, 56), CYAN, alpha=ad, border_w=2)
            draw_icon_gradcap(draw, x0 + 96, by + 68, 34, CYAN, ad)
            draw.text((x0 + 158, by + 48), "YOUR DEGREE", font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ad))

        # 16.31s: "core technical skills." -> Sub-badge 2
        if t >= 16.31:
            ps = ease_out_back(prog(t, 16.31, 0.26))
            as_ = clamp(ps) * a1
            by = py0 + 345 + (1 - ps) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 155), 20, (14, 32, 56), CYAN, alpha=as_, border_w=2)
            draw_icon_code(draw, x0 + 96, by + 78, 34, CYAN, as_)
            txt_s = "CORE" if t < 16.66 else ("CORE TECHNICAL" if t < 17.37 else "CORE TECHNICAL\nSKILLS")
            draw.multiline_text((x0 + 158, by + 42), txt_s, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, as_), spacing=8)

    # ---- PILLAR 02 (Shell at 12.64s, Ignites at 18.30s) ----
    p2_shell = ease_out_back(prog(t, 12.64, 0.30))
    if p2_shell > 0.01:
        x0 = start_x + col_w + gap
        x1 = x0 + col_w
        active2 = 18.30 <= t < 23.65
        lit2 = t >= 18.30
        a2 = clamp(p2_shell) * fade_out * (1.0 if active2 else (0.78 if lit2 else 0.45))
        bd2 = EMERALD if lit2 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd2, alpha=a2, border_w=4 if active2 else 2, glow_rgb=EMERALD if active2 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, EMERALD_DARK if lit2 else (24, 34, 58), bd2, alpha=a2, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "02", get_font(FONT_BLACK, 30), alpha_c(EMERALD if lit2 else SLATE, a2))

        # 19.30s: "real proof,"
        if t >= 19.25:
            pr = ease_out_back(prog(t, 19.25, 0.25))
            hdr2 = "REAL" if t < 19.43 else "REAL\nPROOF"
            draw.multiline_text((x0 + 128, py0 + 24 + (1 - pr) * 10), hdr2, font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pr) * a2), spacing=4)

        # 20.59s: "standout project" -> Sub-badge 1
        if t >= 20.55:
            pp = ease_out_back(prog(t, 20.55, 0.26))
            ap = clamp(pp) * a2
            by = py0 + 175 + (1 - pp) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (12, 40, 36), EMERALD, alpha=ap, border_w=2)
            draw_icon_rocket(draw, x0 + 96, by + 68, 34, EMERALD, ap)
            txt_p = "STANDOUT" if t < 20.90 else "STANDOUT\nPROJECT"
            draw.multiline_text((x0 + 158, by + 32), txt_p, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ap), spacing=6)

        # 21.27s: "measurable internship impact." -> Sub-badge 2 with live rising bars!
        if t >= 21.27:
            pm = ease_out_back(prog(t, 21.27, 0.26))
            am_ = clamp(pm) * a2
            by = py0 + 345 + (1 - pm) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 185), 20, (12, 40, 36), EMERALD, alpha=am_, border_w=2)
            grow = ease_out_cubic(prog(t, 21.35, 1.35))
            draw_icon_bars(draw, x0 + 96, by + 94, 38, EMERALD, am_, grow=grow)
            if t < 22.07:
                txt_m = "MEASURABLE"
            elif t < 22.61:
                txt_m = "MEASURABLE\nINTERNSHIP"
            else:
                txt_m = "MEASURABLE\nINTERNSHIP\nIMPACT"
            draw.multiline_text((x0 + 158, by + 32), txt_m, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, am_), spacing=8)

    # ---- PILLAR 03 (Shell at 12.90s, Ignites at 23.70s) ----
    p3_shell = ease_out_back(prog(t, 12.90, 0.30))
    if p3_shell > 0.01:
        x0 = start_x + 2 * (col_w + gap)
        x1 = x0 + col_w
        active3 = t >= 23.70
        lit3 = t >= 23.70
        a3 = clamp(p3_shell) * fade_out * (1.0 if active3 else 0.45)
        bd3 = VIOLET if lit3 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd3, alpha=a3, border_w=4 if active3 else 2, glow_rgb=VIOLET if active3 else None)

        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, VIOLET_DARK if lit3 else (24, 34, 58), bd3, alpha=a3, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "03", get_font(FONT_BLACK, 30), alpha_c(VIOLET if lit3 else SLATE, a3))

        # 25.11s: "the future."
        if t >= 25.00:
            pf3 = ease_out_back(prog(t, 25.00, 0.25))
            draw.multiline_text((x0 + 128, py0 + 24 + (1 - pf3) * 10), "THE\nFUTURE", font=get_font(FONT_BLACK, 32), fill=alpha_c(WHITE, clamp(pf3) * a3), spacing=4)

        # 27.29s: "Software Engineer role," -> Sub-badge 1
        if t >= 27.25:
            pse = ease_out_back(prog(t, 27.25, 0.26))
            ase = clamp(pse) * a3
            by = py0 + 175 + (1 - pse) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 145), 20, (32, 22, 62), VIOLET, alpha=ase, border_w=2)
            draw_icon_target(draw, x0 + 96, by + 72, 34, VIOLET, ase)
            if t < 27.72:
                txt_se = "SOFTWARE"
            elif t < 28.28:
                txt_se = "SOFTWARE\nENGINEER"
            else:
                txt_se = "SOFTWARE\nENGINEER ROLE"
            draw.multiline_text((x0 + 158, by + 36), txt_se, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ase), spacing=6)

        # 29.79s: "contribute to the team from day one." -> Sub-badge 2 + DAY ONE pill
        if t >= 29.75:
            pc = ease_out_back(prog(t, 29.75, 0.26))
            ac = clamp(pc) * a3
            by = py0 + 350 + (1 - pc) * 20
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 185), 20, (32, 22, 62), GOLD if t >= 31.01 else VIOLET, alpha=ac, border_w=2)
            txt_c = "CONTRIBUTE" if t < 30.76 else "CONTRIBUTE\nTO THE TEAM"
            draw.multiline_text((x0 + 54, by + 26), txt_c, font=get_font(FONT_BOLD, 30), fill=alpha_c(WHITE, ac), spacing=6)

            # 31.01s: "day one." -> Glowing Gold pill pops inside!
            if t >= 30.98:
                pd1 = ease_out_back(prog(t, 30.98, 0.22))
                ad1 = clamp(pd1) * a3
                draw_glow_box(draw, (x0 + 54, by + 114, x0 + 280, by + 162), 24, GOLD_DARK, GOLD, alpha=ad1, border_w=2, glow_rgb=GOLD)
                draw_centered_text(draw, x0 + 167, by + 138, "DAY ONE  →", get_font(FONT_BLACK, 24), alpha_c(GOLD, ad1))


# ==============================================================================
# SCENE 4 (32.05s -> 37.01s): "Keep it confident, structured, and under one minute.
#                              Now, let's take an example."
# ==============================================================================
def draw_scene_4(draw, t):
    if t < 32.00:
        return

    # Pills fade out smoothly at 35.40s when "Now, let's take an example." launches!
    if t < 35.65:
        p_fade = 1.0 - prog(t, 35.25, 0.35) if t > 35.25 else 1.0
        pills = [
            ("CONFIDENT", 32.52, EMERALD, 285),
            ("STRUCTURED", 33.14, CYAN, 455),
            ("UNDER ONE MINUTE", 34.16, GOLD, 625),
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

    # 35.55s: "Now, let's take an example." -> Full spotlight transition card!
    if t >= 35.52:
        pe = ease_out_back(prog(t, 35.52, 0.34))
        ae = clamp(pe)
        cx, cy = 960, 445 + (1 - pe) * 28
        # Glowing hero button card
        draw_glow_box(draw, (cx - 480, cy - 125, cx + 480, cy + 125), 36, (18, 28, 56), GOLD, alpha=ae, border_w=4, glow_rgb=GOLD)

        # Pulsing Play triangle icon on left
        pulse = 1.0 + 0.06 * math.sin((t - 35.55) * 9.0)
        pr = 44 * pulse
        pcx = cx - 355
        draw.ellipse([pcx - pr, cy - pr, pcx + pr, cy + pr], fill=alpha_c(GOLD, ae))
        draw.polygon([(pcx - 12, cy - 20), (pcx - 12, cy + 20), (pcx + 22, cy)], fill=alpha_c(BG_TOP, ae))

        # Word-by-word reveal of "NOW, LET'S TAKE AN EXAMPLE"
        if t < 35.77:
            ex_txt = "NOW,"
        elif t < 35.95:
            ex_txt = "NOW, LET'S"
        elif t < 36.21:
            ex_txt = "NOW, LET'S TAKE AN"
        else:
            ex_txt = "NOW, LET'S TAKE\nAN EXAMPLE"
        draw.multiline_text((cx - 270, cy - 58), ex_txt, font=get_font(FONT_BLACK, 52), fill=alpha_c(WHITE, ae), spacing=8)


def build_mastered_audio(dur_sec):
    print("[Audio] Mixing voice + subtle ducked underscore + exact word-synced SFX...")
    voice_proc = am.process_voice_stem(WAV_PATH, speaker="puck")
    n_samples = len(voice_proc)

    # Subtle modern synth underscore ducked cleanly under Puck's narration
    bed = am.synthesize_underscore(dur_sec + 0.5, mood="investigative", bpm=74.0, seed=101, base_rms_dbfs=-26.0)[:n_samples]
    if len(bed) < n_samples:
        bed = np.pad(bed, ((0, n_samples - len(bed)), (0, 0)))
    bed_ducked = am.apply_dynamic_ducking(bed, voice_proc, duck_below_speech_db=21.0, swell_gain_db=3.5)

    mix = voice_proc + bed_ducked

    # Synced SFX aligned to exact measured acoustic visual transitions!
    whoosh_times = [2.70, 5.65, 11.55, 18.30, 23.70, 32.05, 35.55]
    tick_times = [1.03, 4.82, 6.84, 8.85, 10.04, 14.32, 15.89, 16.31, 20.59, 21.27, 27.29, 29.79, 31.01, 32.56, 33.16, 34.19]

    for i, wt in enumerate(whoosh_times):
        w_sfx = am.sfx_chapter_whoosh(duration_sec=0.34, seed=20 + i)
        am.place_sfx(mix, w_sfx, wt, gain_db=-17.5)

    for i, tt in enumerate(tick_times):
        t_sfx = am.sfx_card_tick(duration_sec=0.05, seed=50 + i)
        am.place_sfx(mix, t_sfx, tt, gain_db=-15.5)

    raw_mix_wav = f"{INTER_DIR}/q1_v5_raw_mix.wav"
    mastered_wav = f"{INTER_DIR}/q1_v5_mastered.wav"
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

    # 4. Stream frames directly to ffmpeg (low RAM, crisp CRF 17 BT.709 H.264)
    cmd = [
        "ffmpeg", "-y",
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
