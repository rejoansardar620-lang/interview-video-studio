#!/usr/bin/env python3
"""
Q08 Standalone 31.99-Second Word-Synchronized Documentary Animation Explainer (V6)
"Do you prefer working independently or in a team?" — Strictly synced 1:1 to doc_q8_explainer_30s_puck.wav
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
WAV_PATH = f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q8_explainer_30s_puck.wav"
MOD_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/modules"
INTER_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/q8_doc30_v6"
QA_DIR = f"{INTER_DIR}/qa"
OUT_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/output"

OUT_VIDEO = f"{OUT_DIR}/q08_team_vs_solo_animation_30s_1080p.mp4"
OUT_SRT = f"{OUT_DIR}/q08_team_vs_solo_animation_30s_en.srt"

os.makedirs(QA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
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


PHRASES = [
    ("P01", 0.00, 5.43, "When an interviewer asks whether you prefer working independently or in a team, never pick only one extreme."),
    ("P02", 5.83, 9.25, "Modern software engineering demands both modes every single week."),
    ("P03", 9.79, 11.16, "Follow a simple three-part structure."),
    ("P04", 11.76, 16.62, "First, show that you thrive in collaborative planning, design discussions, and constructive code reviews."),
    ("P05", 17.42, 22.49, "Second, prove you can take full ownership of independent coding execution without constant hand-holding."),
    ("P06", 23.45, 27.69, "Third, emphasize clear proactive updates so teammates always stay aligned."),
    ("P07", 28.24, 30.35, "Keep it balanced, collaborative, and dependable."),
    ("P08", 31.04, 31.91, "Now, let's take an example."),
]


def est_syllables(word):
    w = re.sub(r"[^a-zA-Z0-9]", "", word).lower()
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

    phrase_words, wm = [], {}
    for pid, t0, t1, text in PHRASES:
        words = text.split()
        i0, i1 = max(0, int(round(t0 * 100))), min(n_f, int(round(t1 * 100)))
        act = np.maximum(rms[i0:i1], 0.008) ** 0.65
        cum = np.cumsum(act) / np.sum(act)
        weights = np.array([est_syllables(w) for w in words], dtype=np.float64)
        cum_w = np.cumsum(weights) / np.sum(weights)

        w_list, prev_t = [], t0
        for idx, w in enumerate(words):
            end_t = t1 if idx == len(words) - 1 else max(prev_t + 0.06, min(t1 - 0.05, (i0 + int(np.searchsorted(cum, cum_w[idx]))) / 100.0))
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


def prog(t, ts, d=0.30):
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
            draw.rounded_rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], radius=radius + pad // 2, outline=alpha_c(glow_rgb, alpha * ga), width=3)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=alpha_c(fill_rgb, alpha * 0.92), outline=alpha_c(border_rgb, alpha), width=border_w)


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


RNG = np.random.default_rng(808)
PARTICLES = [
    (float(RNG.uniform(0, W)), float(RNG.uniform(0, H)), float(RNG.uniform(1.5, 4.0)),
     float(RNG.uniform(8, 22)), float(RNG.uniform(0, 6.28)),
     CYAN if i % 3 == 0 else (GOLD if i % 3 == 1 else EMERALD))
    for i in range(28)
]


def draw_particles(draw, t):
    for px, py, rad, speed, ph, col in PARTICLES:
        cx = (px + math.sin(t * 0.45 + ph) * 28.0) % W
        cy = (py - t * speed) % H
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=alpha_c(col, 0.14 + 0.12 * math.sin(t * 1.8 + ph)))


# Vector Icons (zero Unicode tofu)
def draw_icon_person(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    hr = r * 0.34
    draw.ellipse([cx - hr, cy - r * 0.58, cx + hr, cy - r * 0.58 + 2 * hr], outline=c, width=4)
    draw.arc([cx - r * 0.65, cy - r * 0.02, cx + r * 0.65, cy + r * 0.95], 195, 345, fill=c, width=4)


def draw_icon_team(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Center person
    hr = r * 0.25
    draw.ellipse([cx - hr, cy - r * 0.55, cx + hr, cy - r * 0.55 + 2 * hr], outline=c, width=3)
    draw.arc([cx - r * 0.44, cy - r * 0.04, cx + r * 0.44, cy + r * 0.72], 195, 345, fill=c, width=3)
    # Left & right teammates
    sr = r * 0.19
    for dx in (-r * 0.58, r * 0.58):
        draw.ellipse([cx + dx - sr, cy - r * 0.36, cx + dx + sr, cy - r * 0.36 + 2 * sr], outline=c, width=3)
        draw.arc([cx + dx - r * 0.32, cy + r * 0.06, cx + dx + r * 0.32, cy + r * 0.68], 200, 340, fill=c, width=3)


def draw_icon_code(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.line([(cx - r * 0.35, cy - r * 0.38), (cx - r * 0.72, cy), (cx - r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.35, cy - r * 0.38), (cx + r * 0.72, cy), (cx + r * 0.35, cy + r * 0.38)], fill=c, width=4)
    draw.line([(cx + r * 0.12, cy - r * 0.45), (cx - r * 0.12, cy + r * 0.45)], fill=c, width=3)


def draw_icon_chat(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.rounded_rectangle([cx - r * 0.65, cy - r * 0.48, cx + r * 0.65, cy + r * 0.32], radius=8, fill=alpha_c(col, alpha * 0.18), outline=c, width=3)
    draw.polygon([(cx - r * 0.25, cy + r * 0.32), (cx - r * 0.45, cy + r * 0.62), (cx + r * 0.05, cy + r * 0.32)], fill=c)
    draw.line([(cx - r * 0.36, cy - r * 0.16), (cx + r * 0.36, cy - r * 0.16)], fill=c, width=3)
    draw.line([(cx - r * 0.36, cy + r * 0.06), (cx + r * 0.18, cy + r * 0.06)], fill=c, width=3)


def draw_icon_signal(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.ellipse([cx - r * 0.14, cy - r * 0.14, cx + r * 0.14, cy + r * 0.14], fill=c)
    for k in (0.42, 0.70):
        draw.arc([cx - r * k, cy - r * k, cx + r * k, cy + r * k], 315, 45, fill=c, width=4)
        draw.arc([cx - r * k, cy - r * k, cx + r * k, cy + r * k], 135, 225, fill=c, width=4)


def draw_icon_check(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=alpha_c(col, alpha))
    draw.line([(cx - r * 0.40, cy + r * 0.02), (cx - r * 0.10, cy + r * 0.34), (cx + r * 0.44, cy - r * 0.30)], fill=alpha_c(BG_TOP, alpha), width=6)


def draw_top_hud(draw, t, dur):
    draw.rectangle([0, 0, W, 6], fill=(22, 33, 56, 200))
    draw.rectangle([0, 0, int(W * clamp(t / dur)), 6], fill=CYAN + (255,))
    draw_glow_box(draw, (56, 30, 385, 74), 22, (15, 25, 48), (45, 75, 115), alpha=0.92, border_w=2)
    draw.ellipse([74, 46, 86, 58], fill=CYAN + (255,))
    draw.text((98, 40), "Q08  |  INTERVIEW GUIDE", font=get_font(FONT_MONO, 20), fill=WHITE + (235,))

    if 9.75 <= t < 28.10:
        ha = ease_out_cubic(prog(t, 9.75, 0.32)) * (1.0 - prog(t, 27.70, 0.35) if t > 27.70 else 1.0)
        steps = [
            ("01 COLLABORATION", 11.76, 17.35, CYAN),
            ("02 OWNERSHIP", 17.42, 23.38, EMERALD),
            ("03 CLEAR UPDATES", 23.45, 28.05, VIOLET),
        ]
        sx = W - 800
        f_p = get_font(FONT_BOLD, 17)
        for lbl, s0, s1, col in steps:
            act, done, pw = (s0 <= t <= s1), (t > s1), 236
            bg = (col[0] // 5, col[1] // 5, col[2] // 5) if act else (14, 22, 40)
            bd = col if act else ((col[0] // 2, col[1] // 2, col[2] // 2) if done else CARD_BORDER)
            tc = WHITE if act else (col if done else SLATE)
            draw_glow_box(draw, (sx, 30, sx + pw, 74), 22, bg, bd, alpha=ha, border_w=2, glow_rgb=col if act else None)
            draw_centered_text(draw, sx + pw / 2, 52, lbl, f_p, alpha_c(tc, ha))
            sx += pw + 16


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
                    pop = ease_out_back(prog(t, ws, 0.14))
                    yo = (1.0 - pop) * 7.0
                    draw.rounded_rectangle([x - 11, y - 4 + yo, x + ww + 11, y + 45 + yo], radius=10, fill=GOLD + (255,))
                    draw.text((x, y + yo), w, font=f_cap, fill=BG_TOP + (255,))
                else:
                    draw.text((x, y), w, font=f_cap, fill=WHITE + (245,))
            x += ww + space_w


# SCENE 1 (0.00s -> 5.65s): Left quote bubble "TEAM OR SOLO?" -> Right Crimson warning "NEVER PICK ONE EXTREME"
def draw_scene_1(draw, t, wm):
    if t > 5.70:
        return
    fo = 1.0 - prog(t, 5.38, 0.27) if t > 5.38 else 1.0
    t_ind = wm.get("P01_8", 2.13)
    t_or = wm.get("P01_9", 2.88)
    t_nev = wm.get("P01_13", 3.74)
    t_only = wm.get("P01_15", 4.57)
    t_one = wm.get("P01_16", 4.80)
    t_ext = wm.get("P01_17", 4.97)

    shift = ease_out_cubic(prog(t, t_nev - 0.20, 0.40))
    lcx = 960 - shift * 430

    p_int = ease_out_back(prog(t, 0.20, 0.30))
    if p_int > 0.01:
        a = clamp(p_int) * fo
        yc = 230 + (1 - p_int) * 20
        draw_glow_box(draw, (lcx - 190, yc - 44, lcx + 190, yc + 44), 44, (16, 28, 52), CYAN, alpha=a, border_w=2, glow_rgb=CYAN)
        draw_icon_person(draw, lcx - 135, yc, 26, CYAN, a)
        draw.text((lcx - 90, yc - 16), "INTERVIEWER", font=get_font(FONT_BOLD, 26), fill=alpha_c(WHITE, a))

    p_b = ease_out_back(prog(t, t_ind - 0.25, 0.30))
    if p_b > 0.01:
        a = clamp(p_b) * fo
        draw_glow_box(draw, (lcx - 335, 325, lcx + 335, 585), 30, CARD_BG, CYAN, alpha=a, border_w=3, glow_rgb=CYAN)
        draw.polygon([(lcx - 18, 325), (lcx + 18, 325), (lcx, 303)], fill=alpha_c(CYAN, a))
        draw_centered_text(draw, lcx, 415, '"TEAM OR', get_font(FONT_BLACK, 54), alpha_c(GOLD if t < t_or else WHITE, a))
        if t >= t_or:
            draw_centered_text(draw, lcx, 495, 'SOLO?"', get_font(FONT_BLACK, 54), alpha_c(GOLD if t < t_nev else WHITE, a))

    # Right Crimson Warning Card
    if t >= t_nev:
        pn = ease_out_back(prog(t, t_nev, 0.28))
        an = clamp(pn) * fo
        rcx = 1390
        rx0, ry0, rx1, ry1 = rcx - 350, 245, rcx + 350, 640
        draw_glow_box(draw, (rx0, ry0, rx1, ry1), 30, (34, 14, 24), CRIMSON, alpha=an, border_w=3, glow_rgb=CRIMSON)
        draw_glow_box(draw, (rcx - 245, ry0 - 25, rcx + 245, ry0 + 25), 25, CRIMSON_DARK, CRIMSON, alpha=an, border_w=2)
        vx = rcx - 205
        draw.line([(vx - 8, ry0 - 8), (vx + 8, ry0 + 8)], fill=alpha_c(CRIMSON, an), width=4)
        draw.line([(vx + 8, ry0 - 8), (vx - 8, ry0 + 8)], fill=alpha_c(CRIMSON, an), width=4)
        draw.text((rcx - 180, ry0 - 14), "NEVER PICK ONE EXTREME", font=get_font(FONT_BLACK, 23), fill=alpha_c(WHITE, an))

        if t >= t_nev + 0.35:
            draw_centered_text(draw, rcx, 355, "AVOID EXTREMES", get_font(FONT_BLACK, 38), alpha_c(WHITE, an))
        if t >= t_only - 0.18:
            draw_glow_box(draw, (rcx - 250, 415, rcx + 250, 488), 18, (56, 18, 32), CRIMSON, alpha=an, border_w=2)
            draw_centered_text(draw, rcx, 452, '"SOLO ONLY"', get_font(FONT_BLACK, 34), alpha_c(GOLD if t < t_one else WHITE, an))
        if t >= t_one - 0.12:
            draw_glow_box(draw, (rcx - 250, 512, rcx + 250, 585), 18, (56, 18, 32), CRIMSON, alpha=an, border_w=2)
            draw_centered_text(draw, rcx, 548, '"TEAM ONLY"', get_font(FONT_BLACK, 34), alpha_c(GOLD, an))

        if t >= t_ext - 0.05:
            ps = ease_out_cubic(prog(t, t_ext - 0.05, 0.30))
            s1, s2 = clamp(ps * 2.0), clamp((ps - 0.5) * 2.0)
            sx0, sy0, sx1, sy1 = rx0 + 48, ry0 + 60, rx1 - 48, ry1 - 44
            draw.line([(sx0, sy0), (sx0 + (sx1 - sx0) * s1, sy0 + (sy1 - sy0) * s1)], fill=alpha_c(CRIMSON, 0.88 * fo), width=10)
            if s2 > 0.01:
                draw.line([(sx1, sy0), (sx1 - (sx1 - sx0) * s2, sy0 + (sy1 - sy0) * s2)], fill=alpha_c(CRIMSON, 0.88 * fo), width=10)


# SCENE 2 (5.65s -> 9.65s): TEAM MODE + SOLO MODE -> "BOTH MODES EVERY WEEK"
def draw_scene_2(draw, t, wm):
    if t < 5.65 or t > 9.70:
        return
    fi = ease_out_cubic(prog(t, 5.70, 0.25))
    fo = 1.0 - prog(t, 9.30, 0.35) if t > 9.30 else 1.0
    a_s = fi * fo

    t_eng = wm.get("P02_1", 6.07)
    t_dem = wm.get("P02_3", 6.97)
    t_both = wm.get("P02_4", 7.34)
    t_every = wm.get("P02_6", 8.01)

    if t >= t_eng:
        p1 = ease_out_back(prog(t, t_eng, 0.28))
        a1 = clamp(p1) * a_s
        draw_glow_box(draw, (220, 285, 760, 535), 28, CARD_BG, CYAN, alpha=a1, border_w=3, glow_rgb=CYAN)
        draw_icon_team(draw, 330, 410, 44, CYAN, a1)
        draw.text((405, 360), "COLLABORATE", font=get_font(FONT_BOLD, 25), fill=alpha_c(CYAN, a1))
        draw.text((405, 396), "TEAM MODE", font=get_font(FONT_BLACK, 46), fill=alpha_c(WHITE, a1))

    if t >= t_dem - 0.15:
        pb = ease_out_cubic(prog(t, t_dem - 0.15, 0.42))
        bx0, bx1, by = 770, 1150, 410
        cx = bx0 + (bx1 - bx0) * pb
        draw.line([(bx0, by), (cx, by)], fill=alpha_c(GOLD, a_s), width=6)
        draw.polygon([(bx0 - 10, by), (bx0 + 14, by - 13), (bx0 + 14, by + 13)], fill=alpha_c(GOLD, a_s))
        draw.polygon([(cx + 10, by), (cx - 14, by - 13), (cx - 14, by + 13)], fill=alpha_c(GOLD, a_s))
        if pb > 0.55:
            mp = clamp((pb - 0.55) / 0.45) * a_s
            draw.ellipse([930, by - 30, 990, by + 30], fill=alpha_c(GOLD_DARK, mp), outline=alpha_c(GOLD, mp), width=3)
            draw.line([(948, by), (972, by)], fill=alpha_c(GOLD, mp), width=5)
            draw.line([(960, by - 12), (960, by + 12)], fill=alpha_c(GOLD, mp), width=5)

    if t >= t_both - 0.12:
        p2 = ease_out_back(prog(t, t_both - 0.12, 0.28))
        a2 = clamp(p2) * a_s
        draw_glow_box(draw, (1160, 285, 1700, 535), 28, CARD_BG, EMERALD, alpha=a2, border_w=3, glow_rgb=EMERALD)
        draw_icon_code(draw, 1270, 410, 44, EMERALD, a2)
        draw.text((1345, 360), "OWNERSHIP", font=get_font(FONT_BOLD, 25), fill=alpha_c(EMERALD, a2))
        draw.text((1345, 396), "SOLO MODE", font=get_font(FONT_BLACK, 46), fill=alpha_c(WHITE, a2))

    if t >= t_every:
        p3 = ease_out_back(prog(t, t_every, 0.28))
        a3 = clamp(p3) * a_s
        yc = 655 + (1 - p3) * 20
        draw_glow_box(draw, (460, yc - 54, 1460, yc + 54), 28, (22, 28, 52), GOLD, alpha=a3, border_w=3, glow_rgb=GOLD)
        draw_centered_text(draw, 960, yc, "BOTH MODES EVERY WEEK", get_font(FONT_BLACK, 44), alpha_c(GOLD, a3))


# SCENE 3 (9.65s -> 28.15s): 3-Part Structure
def draw_scene_3(draw, t, wm):
    if t < 9.65 or t > 28.20:
        return
    fo = 1.0 - prog(t, 27.75, 0.38) if t > 27.75 else 1.0

    t_3p = wm.get("P03_3", 10.46)
    t_st = wm.get("P03_4", 10.73)
    pt = ease_out_back(prog(t, t_3p - 0.18, 0.30))
    if pt > 0.01:
        draw_centered_text(draw, 960, 145 + (1 - pt) * 16, "3-PART" if t < t_st else "3-PART STRUCTURE", get_font(FONT_BLACK, 52), alpha_c(WHITE, clamp(pt) * fo))

    col_w, gap = 530, 55
    sx0 = (W - (3 * col_w + 2 * gap)) / 2
    py0, py1 = 218, 795

    # Beams
    b12 = ease_out_cubic(prog(t, 17.42, 0.36))
    if b12 > 0.01:
        draw.line([(sx0 + col_w, 330), (sx0 + col_w + gap * b12, 330)], fill=alpha_c(EMERALD, fo), width=6)
    b23 = ease_out_cubic(prog(t, 23.45, 0.36))
    if b23 > 0.01:
        xa = sx0 + 2 * col_w + gap
        draw.line([(xa, 330), (xa + gap * b23, 330)], fill=alpha_c(VIOLET, fo), width=6)

    # Pillar 01: COLLABORATIVE WORK (11.76s)
    p1s = ease_out_back(prog(t, t_3p, 0.30))
    if p1s > 0.01:
        x0, x1 = sx0, sx0 + col_w
        act1, lit1 = (11.76 <= t < 17.38), (t >= 11.76)
        a1 = clamp(p1s) * fo * (1.0 if act1 else (0.78 if lit1 else 0.45))
        bd1 = CYAN if lit1 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd1, alpha=a1, border_w=4 if act1 else 2, glow_rgb=CYAN if act1 else None)
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, CYAN_DARK if lit1 else (24, 34, 58), bd1, alpha=a1, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "01", get_font(FONT_BLACK, 30), alpha_c(CYAN if lit1 else SLATE, a1))

        if t >= wm.get("P04_6", 13.01):
            draw.multiline_text((x0 + 128, py0 + 24), "COLLABORATIVE\nWORK", font=get_font(FONT_BLACK, 30), fill=alpha_c(WHITE, a1), spacing=4)

        t_dd = wm.get("P04_8", 14.29)
        if t >= t_dd:
            pb1 = ease_out_back(prog(t, t_dd, 0.24))
            ab1 = clamp(pb1) * a1
            by = py0 + 175 + (1 - pb1) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (14, 32, 56), CYAN, alpha=ab1, border_w=2)
            draw_icon_chat(draw, x0 + 96, by + 68, 34, CYAN, ab1)
            draw.multiline_text((x0 + 158, by + 32), "DESIGN\nDISCUSSIONS", font=get_font(FONT_BOLD, 28), fill=alpha_c(WHITE, ab1), spacing=6)

        t_cr = wm.get("P04_12", 15.95)
        if t >= t_cr:
            pb2 = ease_out_back(prog(t, t_cr, 0.24))
            ab2 = clamp(pb2) * a1
            by = py0 + 345 + (1 - pb2) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (14, 32, 56), CYAN, alpha=ab2, border_w=2)
            draw_icon_code(draw, x0 + 96, by + 68, 34, GOLD, ab2)
            draw.text((x0 + 158, by + 48), "CODE REVIEWS", font=get_font(FONT_BOLD, 28), fill=alpha_c(WHITE, ab2))

    # Pillar 02: FULL OWNERSHIP (17.42s)
    p2s = ease_out_back(prog(t, t_3p + 0.22, 0.30))
    if p2s > 0.01:
        x0 = sx0 + col_w + gap
        x1 = x0 + col_w
        act2, lit2 = (17.42 <= t < 23.40), (t >= 17.42)
        a2 = clamp(p2s) * fo * (1.0 if act2 else (0.78 if lit2 else 0.45))
        bd2 = EMERALD if lit2 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd2, alpha=a2, border_w=4 if act2 else 2, glow_rgb=EMERALD if act2 else None)
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, EMERALD_DARK if lit2 else (24, 34, 58), bd2, alpha=a2, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "02", get_font(FONT_BLACK, 30), alpha_c(EMERALD if lit2 else SLATE, a2))

        if t >= wm.get("P05_5", 18.84):
            draw.multiline_text((x0 + 128, py0 + 24), "FULL\nOWNERSHIP", font=get_font(FONT_BLACK, 31), fill=alpha_c(WHITE, a2), spacing=4)

        t_ic = wm.get("P05_8", 19.44)
        if t >= t_ic:
            pb = ease_out_back(prog(t, t_ic, 0.24))
            ab = clamp(pb) * a2
            by = py0 + 175 + (1 - pb) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 135), 20, (12, 40, 36), EMERALD, alpha=ab, border_w=2)
            draw_icon_code(draw, x0 + 96, by + 68, 34, EMERALD, ab)
            draw.multiline_text((x0 + 158, by + 32), "INDEPENDENT\nCODING", font=get_font(FONT_BOLD, 28), fill=alpha_c(WHITE, ab), spacing=6)

        t_nh = wm.get("P05_11", 21.22)
        if t >= t_nh:
            pf = ease_out_back(prog(t, t_nh, 0.24))
            af = clamp(pf) * a2
            by = py0 + 345 + (1 - pf) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 145), 20, (12, 40, 36), EMERALD, alpha=af, border_w=2)
            draw_icon_check(draw, x0 + 96, by + 72, 30, EMERALD, af)
            draw.text((x0 + 158, by + 54), "NO HAND-HOLDING", font=get_font(FONT_BOLD, 27), fill=alpha_c(WHITE, af))

    # Pillar 03: PROACTIVE UPDATES (23.45s)
    p3s = ease_out_back(prog(t, t_3p + 0.44, 0.30))
    if p3s > 0.01:
        x0 = sx0 + 2 * (col_w + gap)
        x1 = x0 + col_w
        act3, lit3 = (t >= 23.45), (t >= 23.45)
        a3 = clamp(p3s) * fo * (1.0 if act3 else 0.45)
        bd3 = VIOLET if lit3 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd3, alpha=a3, border_w=4 if act3 else 2, glow_rgb=VIOLET if act3 else None)
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, VIOLET_DARK if lit3 else (24, 34, 58), bd3, alpha=a3, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "03", get_font(FONT_BLACK, 30), alpha_c(VIOLET if lit3 else SLATE, a3))

        if t >= wm.get("P06_3", 24.78):
            draw.multiline_text((x0 + 128, py0 + 24), "PROACTIVE\nUPDATES", font=get_font(FONT_BLACK, 31), fill=alpha_c(WHITE, a3), spacing=4)

        t_tm = wm.get("P06_6", 25.93)
        t_al = wm.get("P06_8", 26.96)
        if t >= t_tm:
            pc = ease_out_back(prog(t, t_tm, 0.24))
            ac = clamp(pc) * a3
            by = py0 + 185 + (1 - pc) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 290), 22, (32, 22, 62), GOLD if t >= t_al else VIOLET, alpha=ac, border_w=2)
            draw_icon_signal(draw, x0 + col_w / 2, by + 84, 48, GOLD if t >= t_al else VIOLET, ac)
            draw_centered_text(draw, x0 + col_w / 2, by + 178, "TEAMMATES STAY ALIGNED" if t >= t_al else "CLEAR TEAM SYNC", get_font(FONT_BLACK, 27), alpha_c(WHITE, ac))
            if t >= t_al:
                draw_glow_box(draw, (x0 + 120, by + 220, x1 - 120, by + 268), 24, GOLD_DARK, GOLD, alpha=ac, border_w=2)
                draw_centered_text(draw, x0 + col_w / 2, by + 244, "ALIGNED ->", get_font(FONT_BLACK, 22), alpha_c(GOLD, ac))


# SCENE 4 (28.15s -> 31.99s): 3 Vector Checkmark Pills + Hero Gold Play Card
def draw_scene_4(draw, t, wm):
    if t < 28.15:
        return
    if t < 31.02:
        pf = 1.0 - prog(t, 30.55, 0.38) if t > 30.55 else 1.0
        pills = [
            ("BALANCED", wm.get("P07_2", 28.59), EMERALD, 275),
            ("COLLABORATIVE", wm.get("P07_3", 29.04), CYAN, 445),
            ("DEPENDABLE", wm.get("P07_5", 29.65), GOLD, 615),
        ]
        f_p = get_font(FONT_BLACK, 46)
        for lbl, ts, col, cy in pills:
            pp = ease_out_back(prog(t, ts, 0.24))
            if pp > 0.01:
                ap = clamp(pp) * pf
                x0, y0, x1, y1 = 960 - 390, cy - 56 + (1 - pp) * 22, 960 + 390, cy + 56 + (1 - pp) * 22
                draw_glow_box(draw, (x0, y0, x1, y1), 56, CARD_BG, col, alpha=ap, border_w=4, glow_rgb=col)
                draw_icon_check(draw, x0 + 78, (y0 + y1) / 2, 30, col, ap)
                draw.text((x0 + 145, (y0 + y1) / 2 - 26), lbl, font=f_p, fill=alpha_c(WHITE, ap))

    if t >= 30.98:
        pe = ease_out_back(prog(t, 30.98, 0.28))
        ae = clamp(pe)
        cx, cy = 960, 440 + (1 - pe) * 24
        draw_glow_box(draw, (cx - 480, cy - 125, cx + 480, cy + 125), 36, (18, 28, 56), GOLD, alpha=ae, border_w=4, glow_rgb=GOLD)
        pr = 44 * (1.0 + 0.06 * math.sin((t - 30.98) * 9.0))
        pcx = cx - 355
        draw.ellipse([pcx - pr, cy - pr, pcx + pr, cy + pr], fill=alpha_c(GOLD, ae))
        draw.polygon([(pcx - 12, cy - 20), (pcx - 12, cy + 20), (pcx + 22, cy)], fill=alpha_c(BG_TOP, ae))
        ex = (
            "NOW," if t < wm.get("P08_1", 31.18)
            else ("NOW, LET'S" if t < wm.get("P08_2", 31.29)
            else ("NOW, LET'S TAKE AN" if t < wm.get("P08_4", 31.51)
            else "NOW, LET'S TAKE\nAN EXAMPLE"))
        )
        draw.multiline_text((cx - 270, cy - 58), ex, font=get_font(FONT_BLACK, 52), fill=alpha_c(WHITE, ae), spacing=8)


def main():
    dur, phrase_words, wm = build_word_timings(WAV_PATH)
    total_frames = int(math.ceil(dur * FPS))
    write_srt(phrase_words, OUT_SRT)

    # Audio mix & two-pass mastering (-14.0 LUFS)
    voice = am.process_voice_stem(WAV_PATH, speaker="puck")
    n_s = len(voice)
    bed = am.synthesize_underscore(dur + 0.5, mood="investigative", bpm=74.0, seed=808, base_rms_dbfs=-26.0)[:n_s]
    if len(bed) < n_s:
        bed = np.pad(bed, ((0, n_s - len(bed)), (0, 0)))
    mix = voice + am.apply_dynamic_ducking(bed, voice, duck_below_speech_db=21.0, swell_gain_db=3.5)

    for i, wt in enumerate([3.70, 5.70, 9.75, 17.42, 23.45, 28.20, 30.98]):
        am.place_sfx(mix, am.sfx_chapter_whoosh(duration_sec=0.34, seed=80 + i), wt, gain_db=-17.5)
    for i, tt in enumerate([2.13, 4.39, 6.07, 7.24, 8.01, 11.76, 14.29, 15.95, 19.44, 21.22, 26.96, 28.59, 29.04, 29.65]):
        am.place_sfx(mix, am.sfx_card_tick(duration_sec=0.05, seed=110 + i), tt, gain_db=-15.5)

    raw_wav = f"{INTER_DIR}/q8_30s_raw.wav"
    mast_wav = f"{INTER_DIR}/q8_30s_mastered.wav"
    am.save_wav_pcm(raw_wav, mix, bit_depth=16)
    _, _, report = am.master_audio_two_pass(raw_wav, mast_wav, target_i=-14.0, target_tp=-1.5, target_lra=7.0, output_format="wav")
    print(f"[Q08 30s Audio] {report}", flush=True)

    base_bg = make_base_bg()
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", mast_wav,
        "-c:v", "libx264", "-preset", "medium", "-threads", "1", "-crf", "17", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-shortest",
        OUT_VIDEO,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f_idx in range(total_frames):
        t = f_idx / FPS
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov, "RGBA")
        draw_particles(d, t)
        draw_top_hud(d, t, dur)
        draw_scene_1(d, t, wm)
        draw_scene_2(d, t, wm)
        draw_scene_3(d, t, wm)
        draw_scene_4(d, t, wm)
        draw_kinetic_captions(d, t, phrase_words)
        proc.stdin.write(Image.alpha_composite(base_bg, ov).convert("RGB").tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")

    # 6-frame QA contact sheet covering all 4 scenes + all 3 pillars
    stamps = [5.25, 8.80, 16.40, 27.35, 30.15, 31.75]
    imgs = []
    for i, ts in enumerate(stamps):
        p = f"{QA_DIR}/q08_30s_f{i}.png"
        subprocess.run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", OUT_VIDEO, "-vframes", "1", "-q:v", "2", p], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        imgs.append(Image.open(p).resize((960, 540), Image.LANCZOS))
    sheet = Image.new("RGB", (1920, 1620), (0, 0, 0))
    for i, im in enumerate(imgs):
        r, c = divmod(i, 2)
        sheet.paste(im, (c * 960, r * 540))
    qa_p = f"{QA_DIR}/qa_q08_30s_v6.png"
    sheet.save(qa_p)
    print(f"[DONE] Q08 30s Animation -> {OUT_VIDEO} ({dur:.2f}s) | QA={qa_p}", flush=True)


if __name__ == "__main__":
    main()
