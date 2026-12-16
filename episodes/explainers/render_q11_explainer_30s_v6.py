#!/usr/bin/env python3
"""
Q11 Standalone 30.40-Second Word-Synchronized Documentary Animation Explainer (V6)
"Tell me about a challenge you faced and how you overcame it"
Strictly synced 1:1 to doc_q11_explainer_30s_puck.wav (30.03s + 0.37s end pad = 30.40s).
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
WAV_PATH = f"{WORKSPACE}/user_uploaded_files/ttl=63d/tool_generated/doc_q11_explainer_30s_puck.wav"
MOD_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/modules"
INTER_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/intermediate/v3_studio/q11_doc30_v6"
QA_DIR = f"{INTER_DIR}/qa"
OUT_DIR = f"{WORKSPACE}/artifacts/file_generation/ttl=63d/output"

OUT_VIDEO = f"{OUT_DIR}/q11_overcoming_challenge_animation_30s_1080p.mp4"
OUT_SRT = f"{OUT_DIR}/q11_overcoming_challenge_animation_30s_en.srt"

os.makedirs(QA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, MOD_DIR)
import audio_mastering as am

W, H, FPS = 1920, 1080, 24
PAD_START_SEC = 0.0
PAD_END_SEC = 0.37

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
    ("P01", 0.01, 2.72, "When an interviewer asks about a challenge you overcame,"),
    ("P02", 3.12, 6.19, "never blame teammates or ramble without a clear point."),
    ("P03", 6.73, 9.98, "Use the classic three-part STAR structure to sound sharp."),
    ("P04", 10.73, 14.97, "First, briefly set the crisis or technical blocker in just one or two sentences."),
    ("P05", 15.47, 20.74, "Second, focus heavily on the exact actions you took to diagnose the issue and organize the team."),
    ("P06", 21.41, 24.93, "Third, close with the measurable winning outcome and what you learned."),
    ("P07", 25.62, 26.37, "Keep it structured,"),
    ("P08", 26.67, 28.34, "accountable, and results-focused."),
    ("P09", 28.78, 29.77, "Now, let's take an example."),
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
    raw_dur = len(pcm) / sr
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
    return raw_dur, phrase_words, wm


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


RNG = np.random.default_rng(1111)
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


def draw_icon_alert(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    pts = [(cx, cy - r * 0.68), (cx + r * 0.72, cy + r * 0.56), (cx - r * 0.72, cy + r * 0.56)]
    draw.polygon(pts, fill=alpha_c(col, alpha * 0.20), outline=c)
    draw.line(pts + [pts[0]], fill=c, width=3)
    draw.line([(cx, cy - r * 0.24), (cx, cy + r * 0.16)], fill=c, width=4)
    draw.ellipse([cx - 3, cy + r * 0.30, cx + 3, cy + r * 0.30 + 6], fill=c)


def draw_icon_brief(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    draw.rounded_rectangle([cx - r * 0.62, cy - r * 0.54, cx + r * 0.62, cy + r * 0.54], radius=7, fill=alpha_c(col, alpha * 0.16), outline=c, width=3)
    draw.line([(cx - r * 0.38, cy - r * 0.16), (cx + r * 0.38, cy - r * 0.16)], fill=c, width=4)
    draw.line([(cx - r * 0.38, cy + r * 0.16), (cx + r * 0.16, cy + r * 0.16)], fill=c, width=4)


def draw_icon_diagnose(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    lr = r * 0.44
    lcx, lcy = cx - r * 0.14, cy - r * 0.14
    draw.ellipse([lcx - lr, lcy - lr, lcx + lr, lcy + lr], fill=alpha_c(col, alpha * 0.18), outline=c, width=4)
    draw.line([(lcx + lr * 0.70, lcy + lr * 0.70), (cx + r * 0.64, cy + r * 0.64)], fill=c, width=5)


def draw_icon_team(draw, cx, cy, r, col, alpha):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    # Center person
    hr = r * 0.24
    draw.ellipse([cx - hr, cy - r * 0.56, cx + hr, cy - r * 0.56 + 2 * hr], outline=c, width=3)
    draw.arc([cx - r * 0.42, cy - r * 0.06, cx + r * 0.42, cy + r * 0.70], 195, 345, fill=c, width=3)
    # Side nodes
    sr = r * 0.18
    for sx in (cx - r * 0.56, cx + r * 0.56):
        draw.ellipse([sx - sr, cy - r * 0.36, sx + sr, cy - r * 0.36 + 2 * sr], outline=c, width=3)
        draw.arc([sx - r * 0.28, cy + r * 0.06, sx + r * 0.28, cy + r * 0.64], 200, 340, fill=c, width=3)


def draw_icon_bars(draw, cx, cy, r, col, alpha, grow=1.0):
    if alpha <= 0.01:
        return
    c = alpha_c(col, alpha)
    bw = r * 0.28
    base_y = cy + r * 0.52
    for bx, bh in zip([cx - r * 0.55, cx, cx + r * 0.55], [0.42, 0.72, 1.05]):
        hn = r * bh * clamp(grow)
        draw.rounded_rectangle([bx - bw / 2, base_y - hn, bx + bw / 2, base_y], radius=3, fill=alpha_c(col, alpha * 0.35), outline=c, width=3)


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
    draw.text((98, 40), "Q11  |  INTERVIEW GUIDE", font=get_font(FONT_MONO, 20), fill=WHITE + (235,))

    if 6.70 <= t < 25.45:
        ha = ease_out_cubic(prog(t, 6.70, 0.32)) * (1.0 - prog(t, 25.05, 0.35) if t > 25.05 else 1.0)
        steps = [
            ("01 SITUATION", 10.73, 15.42, CYAN),
            ("02 ACTION", 15.47, 21.35, EMERALD),
            ("03 RESULT", 21.41, 25.40, VIOLET),
        ]
        pw = 220
        sx = W - (3 * pw + 2 * 16 + 56)
        f_p = get_font(FONT_BOLD, 17)
        for lbl, s0, s1, col in steps:
            act, done = (s0 <= t <= s1), (t > s1)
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


# SCENE 1 (0.00s -> 6.55s): Left quote bubble "CHALLENGE YOU OVERCAME" -> Right Crimson warning "NEVER DO THIS"
def draw_scene_1(draw, t, wm):
    if t > 6.60:
        return
    fo = 1.0 - prog(t, 6.20, 0.35) if t > 6.20 else 1.0
    t_nev = wm.get("P02_0", 3.12)
    shift = ease_out_cubic(prog(t, t_nev - 0.25, 0.42))
    lcx = 960 - shift * 430

    p_int = ease_out_back(prog(t, 0.20, 0.30))
    if p_int > 0.01:
        a = clamp(p_int) * fo
        yc = 230 + (1 - p_int) * 20
        draw_glow_box(draw, (lcx - 190, yc - 44, lcx + 190, yc + 44), 44, (16, 28, 52), CYAN, alpha=a, border_w=2, glow_rgb=CYAN)
        draw_icon_person(draw, lcx - 135, yc, 26, CYAN, a)
        draw.text((lcx - 90, yc - 16), "INTERVIEWER", font=get_font(FONT_BOLD, 26), fill=alpha_c(WHITE, a))

    t_ch = wm.get("P01_6", 1.55)
    t_ov = wm.get("P01_7", 1.95)
    p_b = ease_out_back(prog(t, t_ch - 0.25, 0.30))
    if p_b > 0.01:
        a = clamp(p_b) * fo
        draw_glow_box(draw, (lcx - 345, 325, lcx + 345, 585), 30, CARD_BG, CYAN, alpha=a, border_w=3, glow_rgb=CYAN)
        draw.polygon([(lcx - 18, 325), (lcx + 18, 325), (lcx, 303)], fill=alpha_c(CYAN, a))
        if t >= t_ch:
            draw_centered_text(draw, lcx, 415, "“CHALLENGE", get_font(FONT_BLACK, 52), alpha_c(GOLD if t < t_ov else WHITE, a))
        if t >= t_ov:
            draw_centered_text(draw, lcx, 495, "YOU OVERCAME”", get_font(FONT_BLACK, 52), alpha_c(GOLD if t < t_nev else WHITE, a))

    # Right Crimson Warning Card
    if t >= t_nev:
        pn = ease_out_back(prog(t, t_nev, 0.30))
        an = clamp(pn) * fo
        rcx = 1390
        rx0, ry0, rx1, ry1 = rcx - 360, 245, rcx + 360, 640
        draw_glow_box(draw, (rx0, ry0, rx1, ry1), 30, (34, 14, 24), CRIMSON, alpha=an, border_w=3, glow_rgb=CRIMSON)
        draw_glow_box(draw, (rcx - 175, ry0 - 25, rcx + 175, ry0 + 25), 25, CRIMSON_DARK, CRIMSON, alpha=an, border_w=2)
        vx = rcx - 125
        draw.line([(vx - 8, ry0 - 8), (vx + 8, ry0 + 8)], fill=alpha_c(CRIMSON, an), width=4)
        draw.line([(vx + 8, ry0 - 8), (vx - 8, ry0 + 8)], fill=alpha_c(CRIMSON, an), width=4)
        draw.text((rcx - 95, ry0 - 15), "NEVER DO THIS", font=get_font(FONT_BLACK, 24), fill=alpha_c(WHITE, an))

        t_bl = wm.get("P02_1", 3.45)
        t_rm = wm.get("P02_4", 4.45)
        t_pt = wm.get("P02_8", 5.55)
        if t >= t_bl:
            pb1 = ease_out_back(prog(t, t_bl, 0.24))
            ab1 = clamp(pb1) * an
            by1 = 355 + (1 - pb1) * 16
            draw_glow_box(draw, (rcx - 285, by1, rcx + 285, by1 + 92), 20, (56, 18, 32), CRIMSON, alpha=ab1, border_w=2)
            draw_centered_text(draw, rcx, by1 + 46, '"BLAME TEAMMATES"', get_font(FONT_BLACK, 32), alpha_c(GOLD if t < t_rm else WHITE, ab1))
        if t >= t_rm:
            pb2 = ease_out_back(prog(t, t_rm, 0.24))
            ab2 = clamp(pb2) * an
            by2 = 478 + (1 - pb2) * 16
            draw_glow_box(draw, (rcx - 285, by2, rcx + 285, by2 + 92), 20, (56, 18, 32), CRIMSON, alpha=ab2, border_w=2)
            draw_centered_text(draw, rcx, by2 + 46, '"RAMBLE WITHOUT A POINT"', get_font(FONT_BLACK, 30), alpha_c(GOLD, ab2))

        if t >= t_pt - 0.15:
            ps = ease_out_cubic(prog(t, t_pt - 0.15, 0.34))
            s1, s2 = clamp(ps * 2.0), clamp((ps - 0.5) * 2.0)
            sx0, sy0, sx1, sy1 = rx0 + 48, ry0 + 60, rx1 - 48, ry1 - 44
            draw.line([(sx0, sy0), (sx0 + (sx1 - sx0) * s1, sy0 + (sy1 - sy0) * s1)], fill=alpha_c(CRIMSON, 0.88 * fo), width=10)
            if s2 > 0.01:
                draw.line([(sx1, sy0), (sx1 - (sx1 - sx0) * s2, sy0 + (sy1 - sy0) * s2)], fill=alpha_c(CRIMSON, 0.88 * fo), width=10)


# SCENE 2 (6.55s -> 25.45s): "3-PART STAR STRUCTURE" + 3 Pillars
def draw_scene_2(draw, t, wm):
    if t < 6.55 or t > 25.50:
        return
    fo = 1.0 - prog(t, 25.08, 0.37) if t > 25.08 else 1.0

    t_3p = wm.get("P03_3", 7.60)
    t_star = wm.get("P03_4", 8.15)
    t_st = wm.get("P03_5", 8.55)
    pt = ease_out_back(prog(t, t_3p - 0.15, 0.30))
    if pt > 0.01:
        hdr = "3-PART" if t < t_star else ("3-PART STAR" if t < t_st else "3-PART STAR STRUCTURE")
        draw_centered_text(draw, 960, 145 + (1 - pt) * 16, hdr, get_font(FONT_BLACK, 52), alpha_c(WHITE, clamp(pt) * fo))

    col_w, gap = 530, 55
    sx0 = (W - (3 * col_w + 2 * gap)) / 2
    py0, py1 = 218, 795

    # Connecting Beams
    b12 = ease_out_cubic(prog(t, 15.47, 0.36))
    if b12 > 0.01:
        draw.line([(sx0 + col_w, 330), (sx0 + col_w + gap * b12, 330)], fill=alpha_c(EMERALD, fo), width=6)
    b23 = ease_out_cubic(prog(t, 21.41, 0.36))
    if b23 > 0.01:
        xa = sx0 + 2 * col_w + gap
        draw.line([(xa, 330), (xa + gap * b23, 330)], fill=alpha_c(VIOLET, fo), width=6)

    # Pillar 01: SITUATION (Cyan, 10.73s)
    p1s = ease_out_back(prog(t, t_3p, 0.30))
    if p1s > 0.01:
        x0, x1 = sx0, sx0 + col_w
        act1, lit1 = (10.73 <= t < 15.42), (t >= 10.73)
        a1 = clamp(p1s) * fo * (1.0 if act1 else (0.78 if lit1 else 0.45))
        bd1 = CYAN if lit1 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd1, alpha=a1, border_w=4 if act1 else 2, glow_rgb=CYAN if act1 else None)
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, CYAN_DARK if lit1 else (24, 34, 58), bd1, alpha=a1, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "01", get_font(FONT_BLACK, 30), alpha_c(CYAN if lit1 else SLATE, a1))

        if t >= 10.73:
            draw.text((x0 + 128, py0 + 34), "SITUATION", font=get_font(FONT_BLACK, 34), fill=alpha_c(WHITE, a1))

        t_cr = wm.get("P04_4", 11.95)
        if t >= t_cr:
            pb1 = ease_out_back(prog(t, t_cr, 0.24))
            ab1 = clamp(pb1) * a1
            by = py0 + 175 + (1 - pb1) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 140), 20, (14, 32, 56), CYAN, alpha=ab1, border_w=2)
            draw_icon_alert(draw, x0 + 96, by + 70, 34, CYAN, ab1)
            draw.multiline_text((x0 + 158, by + 34), "THE CRISIS /\nBLOCKER", font=get_font(FONT_BOLD, 28), fill=alpha_c(WHITE, ab1), spacing=6)

        t_12 = wm.get("P04_10", 13.70)
        if t >= t_12:
            pb2 = ease_out_back(prog(t, t_12, 0.24))
            ab2 = clamp(pb2) * a1
            by = py0 + 350 + (1 - pb2) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 140), 20, (14, 32, 56), CYAN, alpha=ab2, border_w=2)
            draw_icon_brief(draw, x0 + 96, by + 70, 34, GOLD, ab2)
            draw.text((x0 + 158, by + 52), "1-2 SENTENCES", font=get_font(FONT_BOLD, 28), fill=alpha_c(WHITE, ab2))

    # Pillar 02: YOUR ACTIONS (Emerald, 15.47s)
    p2s = ease_out_back(prog(t, t_3p + 0.22, 0.30))
    if p2s > 0.01:
        x0 = sx0 + col_w + gap
        x1 = x0 + col_w
        act2, lit2 = (15.47 <= t < 21.35), (t >= 15.47)
        a2 = clamp(p2s) * fo * (1.0 if act2 else (0.78 if lit2 else 0.45))
        bd2 = EMERALD if lit2 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd2, alpha=a2, border_w=4 if act2 else 2, glow_rgb=EMERALD if act2 else None)
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, EMERALD_DARK if lit2 else (24, 34, 58), bd2, alpha=a2, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "02", get_font(FONT_BLACK, 30), alpha_c(EMERALD if lit2 else SLATE, a2))

        if t >= wm.get("P05_5", 17.00):
            draw.multiline_text((x0 + 128, py0 + 22), "YOUR\nACTIONS", font=get_font(FONT_BLACK, 31), fill=alpha_c(WHITE, a2), spacing=4)

        t_dg = wm.get("P05_10", 18.25)
        if t >= t_dg:
            pb = ease_out_back(prog(t, t_dg, 0.24))
            ab = clamp(pb) * a2
            by = py0 + 175 + (1 - pb) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 140), 20, (12, 40, 36), EMERALD, alpha=ab, border_w=2)
            draw_icon_diagnose(draw, x0 + 96, by + 70, 34, EMERALD, ab)
            draw.multiline_text((x0 + 158, by + 34), "DIAGNOSE\nTHE ISSUE", font=get_font(FONT_BOLD, 28), fill=alpha_c(WHITE, ab), spacing=6)

        t_or = wm.get("P05_14", 19.65)
        if t >= t_or:
            pf = ease_out_back(prog(t, t_or, 0.24))
            af = clamp(pf) * a2
            by = py0 + 350 + (1 - pf) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 140), 20, (12, 40, 36), EMERALD, alpha=af, border_w=2)
            draw_icon_team(draw, x0 + 96, by + 70, 34, EMERALD, af)
            draw.multiline_text((x0 + 158, by + 34), "ORGANIZE\nTHE TEAM", font=get_font(FONT_BOLD, 28), fill=alpha_c(WHITE, af), spacing=6)

    # Pillar 03: WINNING RESULT (Violet/Gold, 21.41s)
    p3s = ease_out_back(prog(t, t_3p + 0.44, 0.30))
    if p3s > 0.01:
        x0 = sx0 + 2 * (col_w + gap)
        x1 = x0 + col_w
        act3, lit3 = (t >= 21.41), (t >= 21.41)
        a3 = clamp(p3s) * fo * (1.0 if act3 else 0.45)
        bd3 = VIOLET if lit3 else CARD_BORDER
        draw_glow_box(draw, (x0, py0, x1, py1), 28, CARD_BG, bd3, alpha=a3, border_w=4 if act3 else 2, glow_rgb=VIOLET if act3 else None)
        draw_glow_box(draw, (x0 + 28, py0 + 26, x0 + 108, py0 + 78), 16, VIOLET_DARK if lit3 else (24, 34, 58), bd3, alpha=a3, border_w=2)
        draw_centered_text(draw, x0 + 68, py0 + 52, "03", get_font(FONT_BLACK, 30), alpha_c(VIOLET if lit3 else SLATE, a3))

        if t >= wm.get("P06_1", 21.80):
            draw.multiline_text((x0 + 128, py0 + 22), "WINNING\nRESULT", font=get_font(FONT_BLACK, 31), fill=alpha_c(WHITE, a3), spacing=4)

        t_ms = wm.get("P06_4", 22.45)
        t_lr = wm.get("P06_8", 23.95)
        if t >= t_ms:
            pc = ease_out_back(prog(t, t_ms, 0.24))
            ac = clamp(pc) * a3
            by = py0 + 185 + (1 - pc) * 18
            draw_glow_box(draw, (x0 + 28, by, x1 - 28, by + 295), 22, (32, 22, 62), GOLD if t >= t_lr else VIOLET, alpha=ac, border_w=2)
            draw_icon_bars(draw, x0 + col_w / 2, by + 92, 52, GOLD if t >= t_lr else VIOLET, ac, grow=ease_out_cubic(prog(t, t_ms, 0.72)))
            draw_centered_text(draw, x0 + col_w / 2, by + 186, "MEASURABLE OUTCOME", get_font(FONT_BLACK, 28), alpha_c(WHITE, ac))
            if t >= t_lr:
                pl = ease_out_back(prog(t, t_lr, 0.22))
                al = clamp(pl) * ac
                draw_glow_box(draw, (x0 + 102, by + 222, x1 - 102, by + 272), 25, GOLD_DARK, GOLD, alpha=al, border_w=2)
                draw_centered_text(draw, x0 + col_w / 2, by + 247, "KEY LEARNING ->", get_font(FONT_BLACK, 22), alpha_c(GOLD, al))


# SCENE 3 (25.45s -> 28.65s): 3 Vector Checkmark Pills (STRUCTURED, ACCOUNTABLE, RESULTS-FOCUSED)
def draw_scene_3(draw, t, wm):
    if t < 25.45 or t > 28.70:
        return
    pf = 1.0 - prog(t, 28.30, 0.35) if t > 28.30 else 1.0
    pills = [
        ("STRUCTURED", wm.get("P07_2", 25.95), EMERALD, 275),
        ("ACCOUNTABLE", wm.get("P08_0", 26.67), CYAN, 445),
        ("RESULTS-FOCUSED", wm.get("P08_2", 27.45), GOLD, 615),
    ]
    f_p = get_font(FONT_BLACK, 46)
    for lbl, ts, col, cy in pills:
        pp = ease_out_back(prog(t, ts, 0.24))
        if pp > 0.01:
            ap = clamp(pp) * pf
            x0, y0, x1, y1 = 960 - 405, cy - 56 + (1 - pp) * 22, 960 + 405, cy + 56 + (1 - pp) * 22
            draw_glow_box(draw, (x0, y0, x1, y1), 56, CARD_BG, col, alpha=ap, border_w=4, glow_rgb=col)
            draw_icon_check(draw, x0 + 78, (y0 + y1) / 2, 30, col, ap)
            draw.text((x0 + 145, (y0 + y1) / 2 - 26), lbl, font=f_p, fill=alpha_c(WHITE, ap))


# SCENE 4 (28.65s -> 30.40s): Hero Gold Play Card
def draw_scene_4(draw, t, wm):
    if t < 28.65:
        return
    pe = ease_out_back(prog(t, 28.65, 0.30))
    ae = clamp(pe)
    cx, cy = 960, 440 + (1 - pe) * 24
    draw_glow_box(draw, (cx - 480, cy - 125, cx + 480, cy + 125), 36, (18, 28, 56), GOLD, alpha=ae, border_w=4, glow_rgb=GOLD)
    pr = 44 * (1.0 + 0.06 * math.sin((t - 28.65) * 9.0))
    pcx = cx - 355
    draw.ellipse([pcx - pr, cy - pr, pcx + pr, cy + pr], fill=alpha_c(GOLD, ae))
    draw.polygon([(pcx - 12, cy - 20), (pcx - 12, cy + 20), (pcx + 22, cy)], fill=alpha_c(BG_TOP, ae))

    t0 = wm.get("P09_0", 28.78)
    t1 = wm.get("P09_1", 28.98)
    t2 = wm.get("P09_2", 29.18)
    t3 = wm.get("P09_3", 29.36)
    t4 = wm.get("P09_4", 29.50)
    if t >= t0:
        if t < t1:
            ex = "NOW,"
        elif t < t2:
            ex = "NOW, LET'S"
        elif t < t3:
            ex = "NOW, LET'S TAKE"
        elif t < t4:
            ex = "NOW, LET'S TAKE AN"
        else:
            ex = "NOW, LET'S TAKE\nAN EXAMPLE"
        draw.multiline_text((cx - 270, cy - 58), ex, font=get_font(FONT_BLACK, 52), fill=alpha_c(WHITE, ae), spacing=8)


def main():
    raw_dur, phrase_words, wm = build_word_timings(WAV_PATH)
    write_srt(phrase_words, OUT_SRT)

    # Audio mix & two-pass mastering (-14.0 LUFS), padded to 30.40s
    voice = am.process_voice_stem(WAV_PATH, speaker="puck", pad_start_sec=PAD_START_SEC, pad_end_sec=PAD_END_SEC)
    n_s = len(voice)
    dur = n_s / 48000.0
    total_frames = int(math.ceil(dur * FPS))

    bed = am.synthesize_underscore(dur + 0.5, mood="investigative", bpm=74.0, seed=1111, base_rms_dbfs=-26.0)[:n_s]
    if len(bed) < n_s:
        bed = np.pad(bed, ((0, n_s - len(bed)), (0, 0)))
    mix = voice + am.apply_dynamic_ducking(bed, voice, duck_below_speech_db=21.0, swell_gain_db=3.5)

    whoosh_times = [3.10, 6.65, 10.73, 15.47, 21.41, 25.50, 28.68]
    for i, wt in enumerate(whoosh_times):
        am.place_sfx(mix, am.sfx_chapter_whoosh(duration_sec=0.34, seed=110 + i), wt, gain_db=-17.5)

    tick_times = [
        wm.get("P01_6", 1.55),
        wm.get("P02_1", 3.45),
        wm.get("P02_4", 4.45),
        wm.get("P04_4", 11.95),
        wm.get("P04_10", 13.70),
        wm.get("P05_10", 18.25),
        wm.get("P05_14", 19.65),
        wm.get("P06_4", 22.45),
        wm.get("P06_8", 23.95),
        wm.get("P07_2", 25.95),
        wm.get("P08_0", 26.67),
        wm.get("P08_2", 27.45),
    ]
    for i, tt in enumerate(tick_times):
        am.place_sfx(mix, am.sfx_card_tick(duration_sec=0.05, seed=150 + i), tt, gain_db=-15.5)

    raw_wav = f"{INTER_DIR}/q11_30s_raw.wav"
    mast_wav = f"{INTER_DIR}/q11_30s_mastered.wav"
    am.save_wav_pcm(raw_wav, mix, bit_depth=16)
    _, _, report = am.master_audio_two_pass(raw_wav, mast_wav, target_i=-14.0, target_tp=-1.5, target_lra=7.0, output_format="wav")
    print(f"[Q11 30s Audio] raw_dur={raw_dur:.3f}s -> padded_dur={dur:.3f}s | {report}", flush=True)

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

    # 6-frame QA contact sheet
    stamps = [5.95, 14.30, 20.10, 24.55, 28.05, 29.85]
    imgs = []
    for i, ts in enumerate(stamps):
        p = f"{QA_DIR}/q11_30s_f{i}.png"
        subprocess.run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", OUT_VIDEO, "-vframes", "1", "-q:v", "2", p], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        imgs.append(Image.open(p).resize((960, 540), Image.LANCZOS))
    sheet = Image.new("RGB", (1920, 1620), (0, 0, 0))
    for i, im in enumerate(imgs):
        r, c = divmod(i, 2)
        sheet.paste(im, (c * 960, r * 540))
    qa_p = f"{QA_DIR}/qa_q11_30s_v6.png"
    sheet.save(qa_p)
    print(f"[DONE] Q11 30s Animation -> {OUT_VIDEO} ({dur:.2f}s) | QA={qa_p}", flush=True)


if __name__ == "__main__":
    main()
