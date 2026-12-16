"""
Native 1920x1080 Collision-Free Motion Graphics & Visual Design System
MASTER PRODUCTION PROMPT V3.0 — AGENT 05 (Motion Graphics & Visual Design Lead)

Eliminates:
  - BUG-003 / BUG-007 / BUG-009 / BUG-010 / BUG-011: Dedicated non-overlapping stamp badge zone
    with programmatic 1-pixel bounding-box collision validation (assert_no_bbox_overlap).
  - BUG-004: High-contrast WCAG AAA typography (>=36px Inter Medium/SemiBold #F8FAFC on
    obsidian glass rgba(15, 23, 42, 0.92), >15:1 contrast ratio).
  - BUG-006: Uncropped Act 4 Feedback Panel (left speaker unobscured x=0..1060; right-side
    evaluation card strictly within x=1140..1840, y=120..840).
  - BUG-015: Cinematic 15-20s closing outro card with YouTube end-screen safe boxes.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# 1. NATIVE 1080p CANVAS & STRICT SAFE-AREA GEOMETRY
# ---------------------------------------------------------------------------
W: int = 1920
H: int = 1080

# Mandatory global safe-area reservations (x1, y1, x2, y2)
TOP_HEADER_BOX: Tuple[int, int, int, int] = (0, 0, W, 88)
PROGRESS_BAR_BOX: Tuple[int, int, int, int] = (0, 82, W, 88)
SUBTITLE_SAFE_ZONE: Tuple[int, int, int, int] = (0, 880, W, H)  # Strict y > 880 ban (subs y=900..1040)

# Act 2 dedicated zones
ACT2_STILL_CARD_BOX: Tuple[int, int, int, int] = (64, 116, 496, 840)
ACT2_MAIN_CARD_BOX: Tuple[int, int, int, int] = (528, 116, 1856, 840)
ACT2_WIDE_CARD_BOX: Tuple[int, int, int, int] = (104, 116, 1816, 840)
ACT2_STAMP_SLOT_BOX: Tuple[int, int, int, int] = (1420, 130, 1790, 195)
ACT2_HEADER_TITLE_BOX: Tuple[int, int, int, int] = (564, 130, 1396, 195)
ACT2_WIDE_TITLE_BOX: Tuple[int, int, int, int] = (144, 130, 1396, 195)
ACT2_BODY_BOX: Tuple[int, int, int, int] = (564, 220, 1820, 820)
ACT2_WIDE_BODY_BOX: Tuple[int, int, int, int] = (144, 220, 1776, 820)

# Act 4 dedicated zones (uncropped speaker on left, evaluation card on right)
ACT4_SPEAKER_SAFE_BOX: Tuple[int, int, int, int] = (120, 96, 1060, 872)
ACT4_PANEL_BOX: Tuple[int, int, int, int] = (1140, 120, 1840, 840)
ACT4_HEADER_TITLE_BOX: Tuple[int, int, int, int] = (1172, 138, 1456, 202)
ACT4_STAMP_SLOT_BOX: Tuple[int, int, int, int] = (1472, 138, 1808, 202)
ACT4_BODY_BOX: Tuple[int, int, int, int] = (1172, 232, 1808, 760)
ACT4_FOOTER_BOX: Tuple[int, int, int, int] = (1172, 774, 1808, 822)

# Outro YouTube end-screen safe zones (all strictly above y=880)
OUTRO_HERO_BOX: Tuple[int, int, int, int] = (120, 116, 1800, 444)
OUTRO_YT_VIDEO_LEFT: Tuple[int, int, int, int] = (120, 480, 760, 840)     # 640x360 (16:9)
OUTRO_YT_VIDEO_RIGHT: Tuple[int, int, int, int] = (800, 480, 1440, 840)   # 640x360 (16:9)
OUTRO_YT_SUBSCRIBE: Tuple[int, int, int, int] = (1500, 510, 1800, 810)    # 300x300 circle

# ---------------------------------------------------------------------------
# 2. DESIGN TOKENS (COLOR PALETTE & TYPOGRAPHY)
# ---------------------------------------------------------------------------
FONT_INTER_BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
FONT_INTER_BOLD = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
FONT_INTER_SEMIBOLD = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
FONT_INTER_MEDIUM = "/usr/share/fonts/opentype/inter/Inter-Medium.otf"
FONT_INTER_REGULAR = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# RGBA color tokens
C_OBSIDIAN_BAR = (11, 17, 32, 240)       # #0B1120 @ 94%
C_GLASS_CARD = (15, 23, 42, 235)         # rgba(15, 23, 42, 0.92) -> 235/255
C_GLASS_INNER = (30, 41, 59, 225)        # #1E293B @ 88%
C_BORDER_SUBTLE = (148, 163, 184, 82)    # #94A3B8 @ 32%
C_BORDER_STRONG = (148, 163, 184, 140)
C_TEXT_WHITE = (248, 250, 252, 255)      # #F8FAFC (pure crisp white)
C_TEXT_PURE = (255, 255, 255, 255)       # #FFFFFF
C_TEXT_MUTED = (203, 213, 225, 255)      # #CBD5E1
C_AMBER = (245, 158, 11, 255)            # #F59E0B
C_AMBER_LIGHT = (252, 211, 77, 255)      # #FCD34D
C_AMBER_DIM = (52, 34, 10, 240)
C_CRIMSON = (220, 38, 38, 255)           # #DC2626 (AVOID badge)
C_EMERALD = (22, 163, 74, 255)           # #16A34A (STRONG ANSWER badge)
C_PROGRESS_BG = (30, 41, 59, 240)        # #1E293B

CHAPTER_MAP: Dict[int, Tuple[int, str]] = {
    1: (1, "CORE IDENTITY & VALUE"),
    2: (1, "CORE IDENTITY & VALUE"),
    3: (1, "CORE IDENTITY & VALUE"),
    4: (2, "ROLE & COMPANY FIT"),
    5: (2, "ROLE & COMPANY FIT"),
    6: (2, "ROLE & COMPANY FIT"),
    7: (3, "PRESSURE & EXECUTION"),
    8: (3, "PRESSURE & EXECUTION"),
    9: (3, "PRESSURE & EXECUTION"),
    10: (4, "TEAMWORK & CONFLICT"),
    11: (4, "TEAMWORK & CONFLICT"),
    12: (4, "TEAMWORK & CONFLICT"),
    13: (5, "LEADERSHIP & CLOSING"),
    14: (5, "LEADERSHIP & CLOSING"),
    15: (5, "LEADERSHIP & CLOSING"),
}

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, int(size))
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, int(size))
    return _FONT_CACHE[key]


# ---------------------------------------------------------------------------
# 3. COLLISION VALIDATION & WCAG CONTRAST UTILITIES
# ---------------------------------------------------------------------------
class LayoutCollisionError(ValueError):
    """Raised whenever two reserved layout bounding boxes overlap by >= 1 pixel."""


BBox = Tuple[int, int, int, int]


def assert_no_bbox_overlap(
    boxes: Union[Dict[str, BBox], Sequence[Tuple[str, BBox]]],
    canvas_w: int = W,
    canvas_h: int = H,
) -> bool:
    """
    Programmatically verify that NO two bounding boxes overlap by even 1 pixel,
    and that every box has positive area and stays within [0..canvas_w, 0..canvas_h].
    Raises LayoutCollisionError on any overlap or out-of-bounds geometry.
    """
    items: List[Tuple[str, BBox]] = list(boxes.items()) if isinstance(boxes, dict) else list(boxes)

    for name, (x1, y1, x2, y2) in items:
        if x2 <= x1 or y2 <= y1:
            raise LayoutCollisionError(f"Invalid degenerate bbox '{name}': {(x1, y1, x2, y2)}")
        if x1 < 0 or y1 < 0 or x2 > canvas_w or y2 > canvas_h:
            raise LayoutCollisionError(
                f"Out-of-bounds bbox '{name}': {(x1, y1, x2, y2)} outside ({canvas_w}x{canvas_h})"
            )

    n = len(items)
    for i in range(n):
        n1, (ax1, ay1, ax2, ay2) = items[i]
        for j in range(i + 1, n):
            n2, (bx1, by1, bx2, by2) = items[j]
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            if ix2 > ix1 and iy2 > iy1:
                overlap_area = (ix2 - ix1) * (iy2 - iy1)
                raise LayoutCollisionError(
                    f"BBOX COLLISION between '{n1}' {(ax1, ay1, ax2, ay2)} and "
                    f"'{n2}' {(bx1, by1, bx2, by2)} -> overlap {(ix1, iy1, ix2, iy2)} "
                    f"({ix2 - ix1}x{iy2 - iy1} = {overlap_area} px^2)"
                )
    return True


def relative_luminance(rgb: Tuple[int, int, int]) -> float:
    def _lin(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb[:3]
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def wcag_contrast_ratio(fg_rgb: Tuple[int, int, int], bg_rgb: Tuple[int, int, int]) -> float:
    l1 = relative_luminance(fg_rgb)
    l2 = relative_luminance(bg_rgb)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


# ---------------------------------------------------------------------------
# 4. EASING, IMAGE & TEXT PRIMITIVES
# ---------------------------------------------------------------------------
def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def _ensure_1080p_rgb(img: Optional[np.ndarray], is_bgr: bool = True) -> np.ndarray:
    """Convert BGR/RGB/PIL input to a native 1920x1080 RGB uint8 numpy array."""
    if img is None:
        return np.full((H, W, 3), (11, 17, 32), dtype=np.uint8)
    if isinstance(img, Image.Image):
        arr = np.array(img.convert("RGB"))
    else:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB if is_bgr else cv2.COLOR_RGBA2RGB)
        elif is_bgr:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    if arr.shape[1] != W or arr.shape[0] != H:
        arr = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LANCZOS4)
    return arr


def _ken_burns_bg(bg_img: Optional[np.ndarray], t: float, duration: float, is_bgr: bool = False) -> Image.Image:
    """Apply subtle documentary Ken Burns drift + dark vignette to evidence board."""
    base = _ensure_1080p_rgb(bg_img, is_bgr=is_bgr)
    prog = max(0.0, min(1.0, t / max(duration, 0.001)))
    zoom = 1.02 + 0.045 * prog
    cw = int(round(W / zoom))
    ch = int(round(H / zoom))
    x0 = int(round((W - cw) * (0.35 + 0.30 * prog)))
    y0 = int(round((H - ch) * (0.45 - 0.15 * prog)))
    crop = base[y0 : y0 + ch, x0 : x0 + cw]
    zoomed = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)

    yy, xx = np.ogrid[:H, :W]
    nx = (xx - W * 0.5) / (W * 0.5)
    ny = (yy - H * 0.5) / (H * 0.5)
    vig = np.clip(1.0 - 0.36 * (nx * nx + ny * ny), 0.42, 1.0)
    darkened = (zoomed.astype(np.float32) * 0.55 * vig[..., None]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(darkened, mode="RGB").convert("RGBA")


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    max_lines: Optional[int] = None,
) -> List[str]:
    words = text.strip().split()
    if not words:
        return []
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        if draw.textlength(cand, font=font) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while len(last) > 4 and draw.textlength(last + "...", font=font) > max_width:
            last = last[:-1].rstrip()
        lines[-1] = last + "..."
    return lines


def _draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    box: BBox,
    fill: Tuple[int, int, int, int] = C_GLASS_CARD,
    outline: Tuple[int, int, int, int] = C_BORDER_SUBTLE,
    radius: int = 20,
    outline_width: int = 2,
    top_accent: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=fill, outline=outline, width=outline_width)
    if top_accent is not None:
        draw.rounded_rectangle([x1 + 2, y1 + 1, x2 - 2, y1 + 7], radius=3, fill=top_accent)


def _draw_stamp_badge(
    draw: ImageDraw.ImageDraw,
    box: BBox,
    label: str,
    bg_color: Tuple[int, int, int, int],
    scale: float = 1.0,
) -> BBox:
    """Render a high-contrast stamp pill strictly inside its reserved bounding box."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    s = max(0.05, min(1.0, scale))
    hw = (x2 - x1) * 0.5 * s
    hh = (y2 - y1) * 0.5 * s
    rx1, ry1 = max(x1, int(round(cx - hw))), max(y1, int(round(cy - hh)))
    rx2, ry2 = min(x2, int(round(cx + hw))), min(y2, int(round(cy + hh)))
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return box

    draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=12, fill=bg_color, outline=(255, 255, 255, 200), width=2)
    max_w = (rx2 - rx1) - 28
    fsize = 28 if len(label) <= 8 else 24
    font = get_font(FONT_INTER_BLACK, fsize)
    while fsize > 18 and draw.textlength(label, font=font) > max_w:
        fsize -= 2
        font = get_font(FONT_INTER_BLACK, fsize)

    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text((int(round(cx - tw * 0.5)) - tb[0], int(round(cy - th * 0.5)) - tb[1]), label, font=font, fill=C_TEXT_PURE)
    return (rx1, ry1, rx2, ry2)


def _draw_top_header_bar(
    draw: ImageDraw.ImageDraw,
    q_idx: int,
    chapter_num: Optional[int] = None,
    chapter_title: Optional[str] = None,
    total_q: int = 15,
    right_pill_text: Optional[str] = None,
) -> None:
    """Draw the y=0..88 documentary header bar with 15-segment progress bar."""
    if chapter_num is None or chapter_title is None:
        ch_n, ch_t = CHAPTER_MAP.get(max(1, min(total_q, q_idx)), (1, "INTERVIEW BREAKDOWN"))
        chapter_num = chapter_num if chapter_num is not None else ch_n
        chapter_title = chapter_title if chapter_title is not None else ch_t

    draw.rectangle([0, 0, W, 82], fill=C_OBSIDIAN_BAR)

    f_ch_tag = get_font(FONT_MONO_BOLD, 24)
    f_ch_title = get_font(FONT_INTER_BOLD, 28)
    tag_str = f"CH {chapter_num:02d}"
    draw.rounded_rectangle([64, 20, 174, 62], radius=8, fill=C_AMBER_DIM, outline=C_AMBER, width=2)
    tb = draw.textbbox((0, 0), tag_str, font=f_ch_tag)
    draw.text((119 - (tb[2] - tb[0]) // 2 - tb[0], 41 - (tb[3] - tb[1]) // 2 - tb[1]), tag_str, font=f_ch_tag, fill=C_AMBER_LIGHT)
    draw.text((196, 23), f"//  {chapter_title.upper()}", font=f_ch_title, fill=C_TEXT_WHITE)

    pill_text = right_pill_text or f"QUESTION {q_idx:02d} / {total_q:02d}"
    f_pill = get_font(FONT_MONO_BOLD, 24)
    ptb = draw.textbbox((0, 0), pill_text, font=f_pill)
    pw = (ptb[2] - ptb[0]) + 48
    px2 = W - 64
    px1 = px2 - pw
    draw.rounded_rectangle([px1, 18, px2, 64], radius=22, fill=C_GLASS_INNER, outline=C_AMBER, width=2)
    draw.text((px1 + 24 - ptb[0], 41 - (ptb[3] - ptb[1]) // 2 - ptb[1]), pill_text, font=f_pill, fill=C_TEXT_WHITE)

    draw.rectangle([0, 82, W, 88], fill=(9, 13, 24, 255))
    gap = 4
    seg_w = (W - gap * (total_q + 1)) / total_q
    for i in range(1, total_q + 1):
        sx1 = int(round(gap + (i - 1) * (seg_w + gap)))
        sx2 = int(round(sx1 + seg_w))
        col = C_AMBER if i < q_idx else (C_AMBER_LIGHT if i == q_idx else C_PROGRESS_BG)
        draw.rectangle([sx1, 82, sx2, 88], fill=col)


def _normalize_q_data(q_idx: int, q_data: Dict) -> Dict:
    """Normalize both legacy render_all_15_documentary dicts and custom V3 dicts."""
    title = str(q_data.get("title", f"QUESTION {q_idx}")).upper()
    question_quote = str(q_data.get("question", q_data.get("ex_sub", f'"{title}"')))
    tag = str(q_data.get("tag", f"CASE FILE {q_idx:02d}")).upper()

    raw_trap = q_data.get("trap", "Avoid generic, rehearsed answers without concrete technical proof.")
    if isinstance(raw_trap, list):
        trap_lines = [t[0] if isinstance(t, (tuple, list)) else str(t) for t in raw_trap]
        trap_text = " ".join(s.strip() for s in trap_lines if s.strip())
    else:
        trap_text = str(raw_trap).strip()

    trap_sub = str(
        q_data.get(
            "trap_detail",
            "Hiring managers filter out vague buzzwords immediately. Replace empty claims with one concrete engineering outcome.",
        )
    )

    raw_steps = q_data.get("framework", q_data.get("pillars", []))
    steps: List[Tuple[str, str]] = []
    for idx, item in enumerate(raw_steps[:3], start=1):
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            steps.append((str(item[0]).strip(), str(item[1]).strip()))
        else:
            steps.append((f"{idx:02d} STEP", str(item).strip()))
    while len(steps) < 3:
        k = len(steps) + 1
        steps.append((f"{k:02d} PILLAR", "Deliver a clear, structured, proof-backed response."))

    raw_score = q_data.get("takeaways", q_data.get("score", []))
    takeaways: List[Tuple[str, str]] = []
    for idx, item in enumerate(raw_score[:3], start=1):
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            takeaways.append((str(item[0]).strip(), str(item[1]).strip()))
        else:
            takeaways.append((f"TAKEAWAY {idx:02d}", str(item).strip()))
    while len(takeaways) < 3:
        k = len(takeaways) + 1
        takeaways.append((f"SIGNAL {k:02d}", "Clear structure backed by verifiable technical ownership."))

    ch_n, ch_t = CHAPTER_MAP.get(q_idx, (1, "INTERVIEW BREAKDOWN"))
    return {
        "q": q_idx,
        "title": title,
        "question": question_quote,
        "tag": tag,
        "trap_text": trap_text,
        "trap_sub": trap_sub,
        "steps": steps,
        "takeaways": takeaways,
        "chapter_num": int(q_data.get("chapter_num", ch_n)),
        "chapter_title": str(q_data.get("chapter_title", ch_t)),
    }


def _place_framed_still(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    still_img: Optional[np.ndarray],
    card_box: BBox,
    norm: Dict,
) -> None:
    """Render the left-side documentary evidence card with clean still + case metadata."""
    x1, y1, x2, y2 = card_box
    _draw_rounded_card(draw, card_box, fill=C_GLASS_CARD, outline=C_BORDER_SUBTLE, radius=20, top_accent=C_AMBER)

    px1, py1, px2, py2 = x1 + 20, y1 + 24, x2 - 20, y1 + 370
    pw, ph = px2 - px1, py2 - py1

    if still_img is not None:
        rgb = (
            np.array(still_img.convert("RGB"))
            if isinstance(still_img, Image.Image)
            else (cv2.cvtColor(still_img, cv2.COLOR_BGR2RGB) if still_img.ndim == 3 else cv2.cvtColor(still_img, cv2.COLOR_GRAY2RGB))
        )
        sh, sw = rgb.shape[:2]
        target_ar = pw / ph
        crop_h = sh
        crop_w = int(round(crop_h * target_ar))
        if crop_w > sw:
            crop_w = sw
            crop_h = int(round(crop_w / target_ar))
        cx = int(sw * 0.34)
        sx1 = max(0, min(sw - crop_w, cx - crop_w // 2))
        sy1 = max(0, min(sh - crop_h, int(sh * 0.04)))
        cropped = rgb[sy1 : sy1 + crop_h, sx1 : sx1 + crop_w]
        resized = cv2.resize(cropped, (pw, ph), interpolation=cv2.INTER_LANCZOS4)
        photo_pil = Image.fromarray(resized, mode="RGB").convert("RGBA")

        mask = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw, ph], radius=14, fill=255)
        canvas.paste(photo_pil, (px1, py1), mask)
        draw.rounded_rectangle([px1, py1, px2, py2], radius=14, outline=C_BORDER_STRONG, width=2)
    else:
        draw.rounded_rectangle([px1, py1, px2, py2], radius=14, fill=C_GLASS_INNER, outline=C_BORDER_SUBTLE, width=2)

    f_tag = get_font(FONT_MONO_BOLD, 20)
    f_q = get_font(FONT_INTER_BOLD, 30)
    f_title = get_font(FONT_INTER_SEMIBOLD, 24)

    tag_s = norm["tag"]
    while f_tag.size > 14 and draw.textlength(tag_s, font=f_tag) > (x2 - x1) - 48:
        f_tag = get_font(FONT_MONO_BOLD, f_tag.size - 1)
    draw.text((x1 + 24, py2 + 24), tag_s, font=f_tag, fill=C_AMBER)
    draw.rectangle([x1 + 24, py2 + 58, x1 + 110, py2 + 62], fill=C_AMBER)

    q_lines = _wrap_text(draw, norm["question"], f_q, (x2 - x1) - 48, max_lines=4)
    cy = py2 + 78
    for line in q_lines:
        draw.text((x1 + 24, cy), line, font=f_q, fill=C_TEXT_WHITE)
        cy += 40

    draw.rounded_rectangle([x1 + 24, y2 - 64, x2 - 24, y2 - 22], radius=10, fill=C_GLASS_INNER, outline=C_BORDER_SUBTLE, width=1)
    t_str = norm["title"][:24]
    tb = draw.textbbox((0, 0), t_str, font=f_title)
    draw.text(((x1 + x2) // 2 - (tb[2] - tb[0]) // 2 - tb[0], y2 - 43 - (tb[3] - tb[1]) // 2 - tb[1]), t_str, font=f_title, fill=C_AMBER_LIGHT)


# ---------------------------------------------------------------------------
# 5. PUBLIC RENDER FUNCTIONS
# ---------------------------------------------------------------------------
def render_intro_title_card(
    frame_bgr: Optional[np.ndarray],
    t: float,
    duration: float,
    validate: bool = True,
) -> np.ndarray:
    """Cinematic Netflix-style lower-third / centered title reveal."""
    base_rgb = _ensure_1080p_rgb(frame_bgr, is_bgr=True)
    canvas = Image.fromarray(base_rgb, mode="RGB").convert("RGBA")

    scrim_arr = np.zeros((H, W, 4), dtype=np.uint8)
    grad = np.linspace(0.35, 0.88, H).reshape(H, 1)
    scrim_arr[:, :, 0], scrim_arr[:, :, 1], scrim_arr[:, :, 2] = 9, 14, 28
    scrim_arr[:, :, 3] = (grad * 255).astype(np.uint8)
    canvas = Image.alpha_composite(canvas, Image.fromarray(scrim_arr, mode="RGBA"))

    draw = ImageDraw.Draw(canvas, "RGBA")
    p_in = ease_out_cubic(min(1.0, t / max(0.75, duration * 0.25)))
    fade_out = 1.0 - ease_out_cubic(max(0.0, (t - (duration - 0.5)) / 0.5)) if duration > 1.0 else 1.0
    alpha_scale = max(0.0, min(1.0, p_in * fade_out))

    card_box: BBox = (160, 480, 1760, 820)
    kicker_box: BBox = (204, 512, 920, 560)
    title_box: BBox = (204, 576, 1716, 680)
    sub_box: BBox = (204, 696, 1716, 788)

    if validate:
        assert_no_bbox_overlap(
            {
                "top_header_reserve": TOP_HEADER_BOX,
                "kicker": kicker_box,
                "title": title_box,
                "subtitle_line": sub_box,
                "subtitle_safe_zone": SUBTITLE_SAFE_ZONE,
            }
        )

    slide_y = int(round((1.0 - p_in) * 32))
    cx1, cy1, cx2, cy2 = card_box
    _draw_rounded_card(
        draw,
        (cx1, cy1 + slide_y, cx2, cy2 + slide_y),
        fill=(15, 23, 42, int(235 * alpha_scale)),
        outline=(245, 158, 11, int(190 * alpha_scale)),
        radius=22,
        outline_width=2,
        top_accent=(245, 158, 11, int(255 * alpha_scale)),
    )

    f_kicker = get_font(FONT_MONO_BOLD, 26)
    f_title = get_font(FONT_INTER_BLACK, 78)
    f_sub = get_font(FONT_INTER_MEDIUM, 36)

    draw.text((kicker_box[0], kicker_box[1] + slide_y), "CAREER DOCUMENTARY SERIES  //  FULL EDITION", font=f_kicker, fill=(245, 158, 11, int(255 * alpha_scale)))
    draw.text((title_box[0], title_box[1] + slide_y), "15 REAL INTERVIEW QUESTIONS", font=f_title, fill=(248, 250, 252, int(255 * alpha_scale)))

    bar_w = int(round(1480 * p_in))
    draw.rectangle([204, 684 + slide_y, 204 + bar_w, 690 + slide_y], fill=(245, 158, 11, int(235 * alpha_scale)))
    draw.text((sub_box[0], sub_box[1] + 10 + slide_y), "Common Traps  •  Winning Frameworks  •  Live Examples  •  Interviewer Feedback", font=f_sub, fill=(203, 213, 225, int(255 * alpha_scale)))

    return cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)


def render_chapter_bumper(
    chapter_num: int,
    chapter_title: str,
    q_range: str,
    t: float,
    duration: float = 1.5,
    bg_img: Optional[np.ndarray] = None,
    validate: bool = True,
) -> np.ndarray:
    """1.5s sleek dark chapter divider bumper with animated amber bar and range pill."""
    canvas = _ken_burns_bg(bg_img, t, duration, is_bgr=False)
    draw = ImageDraw.Draw(canvas, "RGBA")

    p = ease_out_cubic(min(1.0, t / max(0.45, duration * 0.35)))
    badge_box: BBox = (760, 290, 1160, 356)
    title_box: BBox = (180, 392, 1740, 540)
    range_box: BBox = (680, 580, 1240, 650)

    if validate:
        assert_no_bbox_overlap(
            {
                "top_header_reserve": TOP_HEADER_BOX,
                "chapter_badge": badge_box,
                "chapter_title": title_box,
                "question_range": range_box,
                "subtitle_safe_zone": SUBTITLE_SAFE_ZONE,
            }
        )

    _draw_rounded_card(draw, (140, 220, 1780, 720), fill=C_GLASS_CARD, outline=C_BORDER_SUBTLE, radius=26, top_accent=C_AMBER)

    draw.rounded_rectangle(badge_box, radius=32, fill=C_AMBER_DIM, outline=C_AMBER, width=2)
    f_ch = get_font(FONT_MONO_BOLD, 30)
    ch_str = f"CHAPTER {chapter_num:02d} OF 05"
    tb = draw.textbbox((0, 0), ch_str, font=f_ch)
    draw.text((960 - (tb[2] - tb[0]) // 2 - tb[0], 323 - (tb[3] - tb[1]) // 2 - tb[1]), ch_str, font=f_ch, fill=C_AMBER_LIGHT)

    f_title = get_font(FONT_INTER_BLACK, 72)
    t_str = chapter_title.upper()
    while draw.textlength(t_str, font=f_title) > 1480:
        f_title = get_font(FONT_INTER_BLACK, f_title.size - 4)
    ttb = draw.textbbox((0, 0), t_str, font=f_title)
    draw.text((960 - (ttb[2] - ttb[0]) // 2 - ttb[0], 466 - (ttb[3] - ttb[1]) // 2 - ttb[1]), t_str, font=f_title, fill=C_TEXT_WHITE)

    hw = int(round(360 * p))
    draw.rectangle([960 - hw, 554, 960 + hw, 560], fill=C_AMBER)

    draw.rounded_rectangle(range_box, radius=14, fill=C_GLASS_INNER, outline=C_BORDER_STRONG, width=2)
    f_rng = get_font(FONT_INTER_SEMIBOLD, 36)
    r_str = str(q_range).upper()
    rtb = draw.textbbox((0, 0), r_str, font=f_rng)
    draw.text((960 - (rtb[2] - rtb[0]) // 2 - rtb[0], 615 - (rtb[3] - rtb[1]) // 2 - rtb[1]), r_str, font=f_rng, fill=C_TEXT_WHITE)

    return cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)


def render_act2_documentary_frame(
    q_idx: int,
    q_data: Dict,
    t: float,
    duration: float,
    bg_img: Optional[np.ndarray],
    still_img: Optional[np.ndarray],
    layout_variant: int = 0,
    force_phase: Optional[str] = None,
    validate: bool = True,
) -> np.ndarray:
    """Act 2 Documentary Breakdown Frame (1920x1080 BGR) with collision-free stamp & body zones."""
    norm = _normalize_q_data(q_idx, q_data)
    canvas = _ken_burns_bg(bg_img, t, duration, is_bgr=False)
    draw = ImageDraw.Draw(canvas, "RGBA")

    _draw_top_header_bar(draw, q_idx=q_idx, chapter_num=norm["chapter_num"], chapter_title=norm["chapter_title"])

    prog = max(0.0, min(1.0, t / max(duration, 0.001)))
    if force_phase in ("avoid", "framework", "cue"):
        phase = force_phase
        phase_p = 1.0
    elif prog < 0.48:
        phase = "avoid"
        phase_p = ease_out_cubic(min(1.0, prog / 0.14))
    elif prog < 0.88:
        phase = "framework"
        phase_p = ease_out_cubic(min(1.0, (prog - 0.48) / 0.12))
    else:
        phase = "cue"
        phase_p = ease_out_cubic(min(1.0, (prog - 0.88) / 0.08))

    use_wide = (layout_variant % 2 == 1)
    main_card_box = ACT2_WIDE_CARD_BOX if use_wide else ACT2_MAIN_CARD_BOX
    title_box = ACT2_WIDE_TITLE_BOX if use_wide else ACT2_HEADER_TITLE_BOX
    body_box = ACT2_WIDE_BODY_BOX if use_wide else ACT2_BODY_BOX
    stamp_box = ACT2_STAMP_SLOT_BOX

    check_boxes: Dict[str, BBox] = {
        "top_header_bar": TOP_HEADER_BOX,
        "header_title": title_box,
        "stamp_badge_slot": stamp_box,
        "body_text_zone": body_box,
        "subtitle_safe_zone": SUBTITLE_SAFE_ZONE,
    }
    if not use_wide:
        check_boxes["left_still_card"] = ACT2_STILL_CARD_BOX
    if validate:
        assert_no_bbox_overlap(check_boxes)

    if not use_wide:
        _place_framed_still(canvas, draw, still_img, ACT2_STILL_CARD_BOX, norm)

    accent = C_CRIMSON if phase == "avoid" else (C_EMERALD if phase == "framework" else C_AMBER)
    _draw_rounded_card(draw, main_card_box, fill=C_GLASS_CARD, outline=C_BORDER_SUBTLE, radius=22, top_accent=accent)

    f_hdr = get_font(FONT_INTER_BLACK, 38)
    if phase == "avoid":
        hdr_text, hdr_color, stamp_label, stamp_col = "THE COMMON TRAP", C_TEXT_WHITE, "AVOID", C_CRIMSON
    elif phase == "framework":
        hdr_text, hdr_color, stamp_label, stamp_col = "WINNING 3-STEP FRAMEWORK", C_TEXT_WHITE, "STRONG ANSWER", C_EMERALD
    else:
        hdr_text, hdr_color, stamp_label, stamp_col = "WATCH THE LIVE EXAMPLE", C_AMBER_LIGHT, "STRONG ANSWER", C_EMERALD

    htb = draw.textbbox((0, 0), hdr_text, font=f_hdr)
    hty = (title_box[1] + title_box[3]) // 2 - (htb[3] - htb[1]) // 2 - htb[1]
    draw.text((title_box[0], hty), hdr_text, font=f_hdr, fill=hdr_color)

    stamp_scale = ease_out_back(min(1.0, phase_p)) if phase_p < 1.0 else 1.0
    _draw_stamp_badge(draw, stamp_box, stamp_label, stamp_col, scale=min(1.0, stamp_scale))

    draw.rectangle([title_box[0], 208, body_box[2], 210], fill=C_BORDER_SUBTLE)

    bx1, by1, bx2, by2 = body_box
    bw = bx2 - bx1

    if phase == "avoid":
        callout_box = (bx1, by1 + 16, bx2, by1 + 300)
        draw.rounded_rectangle(callout_box, radius=16, fill=(45, 18, 28, 225), outline=C_CRIMSON, width=2)
        draw.rectangle([bx1, by1 + 16, bx1 + 10, by1 + 300], fill=C_CRIMSON)

        f_kicker = get_font(FONT_MONO_BOLD, 24)
        f_body = get_font(FONT_INTER_SEMIBOLD, 42)
        draw.text((bx1 + 36, by1 + 36), "WHAT MOST CANDIDATES DO WRONG", font=f_kicker, fill=(252, 165, 165, 255))

        lines = _wrap_text(draw, norm["trap_text"], f_body, bw - 72, max_lines=4)
        cy = by1 + 84
        for line in lines:
            draw.text((bx1 + 36, cy), line, font=f_body, fill=C_TEXT_WHITE)
            cy += 54

        why_box = (bx1, by1 + 328, bx2, by2 - 12)
        draw.rounded_rectangle(why_box, radius=16, fill=C_GLASS_INNER, outline=C_BORDER_SUBTLE, width=2)
        draw.text((bx1 + 36, by1 + 354), "WHY HIRING MANAGERS REJECT THIS", font=f_kicker, fill=C_AMBER)

        f_sub = get_font(FONT_INTER_MEDIUM, 38)
        sub_lines = _wrap_text(draw, norm["trap_sub"], f_sub, bw - 72, max_lines=4)
        sy = by1 + 402
        for line in sub_lines:
            draw.text((bx1 + 36, sy), line, font=f_sub, fill=C_TEXT_WHITE)
            sy += 50

    elif phase == "framework":
        row_h, row_gap, start_y = 172, 22, by1 + 20
        f_num = get_font(FONT_MONO_BOLD, 34)
        f_step_hdr = get_font(FONT_INTER_BOLD, 34)
        f_step_body = get_font(FONT_INTER_MEDIUM, 38)

        for idx, (s_head, s_desc) in enumerate(norm["steps"][:3]):
            ry1 = start_y + idx * (row_h + row_gap)
            ry2 = ry1 + row_h
            draw.rounded_rectangle([bx1, ry1, bx2, ry2], radius=16, fill=C_GLASS_INNER, outline=C_BORDER_SUBTLE, width=2)

            num_box = (bx1 + 22, ry1 + 28, bx1 + 114, ry2 - 28)
            draw.rounded_rectangle(num_box, radius=14, fill=C_AMBER_DIM, outline=C_AMBER, width=2)
            num_str = f"{idx + 1:02d}"
            ntb = draw.textbbox((0, 0), num_str, font=f_num)
            draw.text(
                ((num_box[0] + num_box[2]) // 2 - (ntb[2] - ntb[0]) // 2 - ntb[0],
                 (num_box[1] + num_box[3]) // 2 - (ntb[3] - ntb[1]) // 2 - ntb[1]),
                num_str,
                font=f_num,
                fill=C_AMBER_LIGHT,
            )

            tx = bx1 + 144
            draw.text((tx, ry1 + 26), s_head.upper(), font=f_step_hdr, fill=C_AMBER)
            d_lines = _wrap_text(draw, s_desc, f_step_body, (bx2 - tx) - 28, max_lines=2)
            dy = ry1 + 76
            for dl in d_lines:
                draw.text((tx, dy), dl, font=f_step_body, fill=C_TEXT_WHITE)
                dy += 46

    else:
        cue_box = (bx1, by1 + 120, bx2, by1 + 420)
        draw.rounded_rectangle(cue_box, radius=20, fill=C_GLASS_INNER, outline=C_AMBER, width=3)
        f_cue = get_font(FONT_INTER_BLACK, 52)
        f_sub = get_font(FONT_INTER_MEDIUM, 38)
        draw.text((bx1 + 48, by1 + 174), "NOW: WATCH IT IN ACTION  →", font=f_cue, fill=C_AMBER_LIGHT)
        q_lines = _wrap_text(draw, f"Listen for all 3 framework pillars in the candidate's live answer to {norm['question']}", f_sub, bw - 96, max_lines=3)
        cy = by1 + 262
        for line in q_lines:
            draw.text((bx1 + 48, cy), line, font=f_sub, fill=C_TEXT_WHITE)
            cy += 50

    return cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)


def render_act4_feedback_overlay(
    frame_bgr: np.ndarray,
    q_idx: int,
    q_data: Dict,
    t: float,
    duration: float,
    validate: bool = True,
) -> np.ndarray:
    """Act 4 Interviewer Feedback Overlay: uncropped left speaker + right evaluation card."""
    norm = _normalize_q_data(q_idx, q_data)
    base_rgb = _ensure_1080p_rgb(frame_bgr, is_bgr=True)
    canvas = Image.fromarray(base_rgb, mode="RGB").convert("RGBA")

    if validate:
        assert_no_bbox_overlap(
            {
                "top_header_bar": TOP_HEADER_BOX,
                "speaker_face_safe_zone": ACT4_SPEAKER_SAFE_BOX,
                "panel_header_title": ACT4_HEADER_TITLE_BOX,
                "panel_stamp_slot": ACT4_STAMP_SLOT_BOX,
                "panel_body_takeaways": ACT4_BODY_BOX,
                "panel_footer": ACT4_FOOTER_BOX,
                "subtitle_safe_zone": SUBTITLE_SAFE_ZONE,
            }
        )
        assert_no_bbox_overlap(
            {
                "top_header_bar": TOP_HEADER_BOX,
                "speaker_face_safe_zone": ACT4_SPEAKER_SAFE_BOX,
                "evaluation_panel": ACT4_PANEL_BOX,
                "subtitle_safe_zone": SUBTITLE_SAFE_ZONE,
            }
        )

    scrim_arr = np.zeros((H, W, 4), dtype=np.uint8)
    ramp = np.linspace(0.0, 0.58, W - 1060).reshape(1, W - 1060)
    scrim_arr[:, 1060:, 0], scrim_arr[:, 1060:, 1], scrim_arr[:, 1060:, 2] = 10, 15, 28
    scrim_arr[:, 1060:, 3] = (ramp * 255).astype(np.uint8)
    canvas = Image.alpha_composite(canvas, Image.fromarray(scrim_arr, mode="RGBA"))

    draw = ImageDraw.Draw(canvas, "RGBA")
    _draw_top_header_bar(draw, q_idx=q_idx, chapter_num=norm["chapter_num"], chapter_title=norm["chapter_title"])

    p_in = ease_out_cubic(min(1.0, t / max(0.45, min(0.7, duration * 0.2))))
    dx = int(round((1.0 - p_in) * 60))

    def _shift(b: BBox) -> BBox:
        return (min(W - 1, b[0] + dx), b[1], min(W, b[2] + dx), b[3])

    panel_box = _shift(ACT4_PANEL_BOX)
    hdr_box = _shift(ACT4_HEADER_TITLE_BOX)
    stamp_box = _shift(ACT4_STAMP_SLOT_BOX)
    body_box = _shift(ACT4_BODY_BOX)
    footer_box = _shift(ACT4_FOOTER_BOX)

    _draw_rounded_card(draw, panel_box, fill=C_GLASS_CARD, outline=C_BORDER_SUBTLE, radius=22, top_accent=C_EMERALD)

    f_hdr = get_font(FONT_INTER_BLACK, 30)
    htb = draw.textbbox((0, 0), "FEEDBACK", font=f_hdr)
    hty = (hdr_box[1] + hdr_box[3]) // 2 - (htb[3] - htb[1]) // 2 - htb[1]
    draw.text((hdr_box[0], hty), "FEEDBACK", font=f_hdr, fill=C_AMBER_LIGHT)

    _draw_stamp_badge(draw, stamp_box, "STRONG ANSWER", C_EMERALD, scale=min(1.0, p_in))
    draw.rectangle([hdr_box[0], 216, body_box[2], 218], fill=C_BORDER_SUBTLE)

    bx1, by1, bx2, by2 = body_box
    item_h, item_gap = 160, 18
    f_tag = get_font(FONT_MONO_BOLD, 22)
    f_text = get_font(FONT_INTER_MEDIUM, 36)

    for idx, (label, detail) in enumerate(norm["takeaways"][:3]):
        iy1 = by1 + 6 + idx * (item_h + item_gap)
        iy2 = iy1 + item_h
        draw.rounded_rectangle([bx1, iy1, bx2, iy2], radius=14, fill=C_GLASS_INNER, outline=C_BORDER_SUBTLE, width=1)

        cx, cy = bx1 + 32, iy1 + 34
        draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=C_EMERALD)
        draw.line([(cx - 6, cy), (cx - 1, cy + 5), (cx + 7, cy - 5)], fill=C_TEXT_PURE, width=3)
        draw.text((bx1 + 58, iy1 + 20), label.upper()[:24], font=f_tag, fill=C_AMBER_LIGHT)

        t_lines = _wrap_text(draw, detail, f_text, (bx2 - bx1) - 44, max_lines=2)
        ty = iy1 + 58
        for tl in t_lines:
            draw.text((bx1 + 24, ty), tl, font=f_text, fill=C_TEXT_WHITE)
            ty += 44

    draw.rounded_rectangle(footer_box, radius=10, fill=(14, 58, 38, 240), outline=C_EMERALD, width=1)
    f_foot = get_font(FONT_MONO_BOLD, 22)
    ft_str = f"Q{q_idx:02d} VERDICT // HIRE-READY STRUCTURE"
    ftb = draw.textbbox((0, 0), ft_str, font=f_foot)
    draw.text(
        ((footer_box[0] + footer_box[2]) // 2 - (ftb[2] - ftb[0]) // 2 - ftb[0],
         (footer_box[1] + footer_box[3]) // 2 - (ftb[3] - ftb[1]) // 2 - ftb[1]),
        ft_str,
        font=f_foot,
        fill=C_TEXT_WHITE,
    )

    return cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)


def render_outro_card(
    t: float,
    duration: float = 18.0,
    bg_img: Optional[np.ndarray] = None,
    validate: bool = True,
) -> np.ndarray:
    """15-20s cinematic closing summary card + YouTube end-screen safe boxes."""
    canvas = _ken_burns_bg(bg_img, t, duration, is_bgr=False)
    draw = ImageDraw.Draw(canvas, "RGBA")

    _draw_top_header_bar(
        draw, q_idx=15, chapter_num=5,
        chapter_title="SERIES COMPLETE  •  INTERVIEW PLAYBOOK",
        total_q=15, right_pill_text="15 / 15 COMPLETE",
    )

    if validate:
        assert_no_bbox_overlap(
            {
                "top_header_bar": TOP_HEADER_BOX,
                "outro_hero_summary": OUTRO_HERO_BOX,
                "yt_endscreen_left": OUTRO_YT_VIDEO_LEFT,
                "yt_endscreen_right": OUTRO_YT_VIDEO_RIGHT,
                "yt_subscribe_circle": OUTRO_YT_SUBSCRIBE,
                "subtitle_safe_zone": SUBTITLE_SAFE_ZONE,
            }
        )

    _draw_rounded_card(draw, OUTRO_HERO_BOX, fill=C_GLASS_CARD, outline=C_BORDER_SUBTLE, radius=22, top_accent=C_AMBER)

    f_kicker = get_font(FONT_MONO_BOLD, 24)
    f_hero = get_font(FONT_INTER_BLACK, 52)
    f_rule_h = get_font(FONT_INTER_BOLD, 28)
    f_rule_b = get_font(FONT_INTER_MEDIUM, 36)

    draw.text((160, 142), "KEY TAKEAWAYS  //  EVERY GREAT INTERVIEW ANSWER", font=f_kicker, fill=C_AMBER)
    draw.text((160, 180), "15 REAL INTERVIEW QUESTIONS MASTERED", font=f_hero, fill=C_TEXT_WHITE)

    rules = [
        ("01  PROOF OVER BUZZWORDS", "Back every claim with one real bug or project."),
        ("02  STRUCTURE FIRST", "Context, concrete action, and measurable result."),
        ("03  OWNERSHIP MINDSET", "Show composure, clarity, and growth."),
    ]
    rule_w, rule_gap = 516, 24
    for idx, (rh, rb) in enumerate(rules):
        rx1 = 160 + idx * (rule_w + rule_gap)
        rx2, ry1, ry2 = rx1 + rule_w, 264, 416
        draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=14, fill=C_GLASS_INNER, outline=C_BORDER_SUBTLE, width=1)
        draw.text((rx1 + 22, ry1 + 18), rh, font=f_rule_h, fill=C_AMBER_LIGHT)
        rlines = _wrap_text(draw, rb, f_rule_b, rule_w - 44, max_lines=2)
        cy = ry1 + 58
        for rl in rlines:
            draw.text((rx1 + 22, cy), rl, font=f_rule_b, fill=C_TEXT_WHITE)
            cy += 42

    f_yt_tag = get_font(FONT_MONO_BOLD, 22)
    f_yt_title = get_font(FONT_INTER_SEMIBOLD, 36)

    for box, tag, label in [
        (OUTRO_YT_VIDEO_LEFT, "UP NEXT  //  16:9 END-SCREEN", "Recommended Video"),
        (OUTRO_YT_VIDEO_RIGHT, "PLAYLIST  //  16:9 END-SCREEN", "Full Interview Series"),
    ]:
        _draw_rounded_card(draw, box, fill=(15, 23, 42, 215), outline=C_AMBER, radius=18, outline_width=2)
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        draw.polygon([(cx - 18, cy - 36), (cx - 18, cy + 8), (cx + 22, cy - 14)], fill=C_AMBER_LIGHT)
        ttb = draw.textbbox((0, 0), tag, font=f_yt_tag)
        draw.text((cx - (ttb[2] - ttb[0]) // 2 - ttb[0], box[1] + 28), tag, font=f_yt_tag, fill=C_AMBER)
        ltb = draw.textbbox((0, 0), label, font=f_yt_title)
        draw.text((cx - (ltb[2] - ltb[0]) // 2 - ltb[0], box[3] - 74), label, font=f_yt_title, fill=C_TEXT_WHITE)

    sx1, sy1, sx2, sy2 = OUTRO_YT_SUBSCRIBE
    draw.ellipse([sx1, sy1, sx2, sy2], fill=(15, 23, 42, 225), outline=C_AMBER, width=3)
    scx, scy = (sx1 + sx2) // 2, (sy1 + sy2) // 2
    f_sub_cta = get_font(FONT_INTER_BLACK, 32)
    f_sub_small = get_font(FONT_MONO_BOLD, 20)
    tb1 = draw.textbbox((0, 0), "SUBSCRIBE", font=f_sub_cta)
    tb2 = draw.textbbox((0, 0), "NEW BREAKDOWNS", font=f_sub_small)
    draw.text((scx - (tb1[2] - tb1[0]) // 2 - tb1[0], scy - 28), "SUBSCRIBE", font=f_sub_cta, fill=C_TEXT_WHITE)
    draw.text((scx - (tb2[2] - tb2[0]) // 2 - tb2[0], scy + 18), "NEW BREAKDOWNS", font=f_sub_small, fill=C_AMBER_LIGHT)

    return cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 6. SELF-TEST & 1080p PREVIEW GENERATOR
# ---------------------------------------------------------------------------
def _save_png_compact(path: str, bgr: np.ndarray, quantize_fallback: bool = False) -> None:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb, mode="RGB")
    st = os.statvfs(os.path.dirname(os.path.abspath(path)))
    avail = st.f_bavail * st.f_frsize
    if quantize_fallback or avail < 4 * 1024 * 1024:
        colors = 24 if avail < 512 * 1024 else 128
        im = im.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    im.save(path, format="PNG", optimize=True, compress_level=9)


def run_self_test(
    preview_dir: str = "studio_work/previews",
    quantize_fallback: bool = False,
) -> Dict[str, object]:
    """Render all 4 required 1080p preview PNGs and assert 0 bbox collisions."""
    os.makedirs(preview_dir, exist_ok=True)

    bg_path = "assets/taj_zip/assets/watermarked_img_1734170284541193470.jpg"
    still_cand_path = "assets/interview_doc/assets/still_candidate.jpg"
    still_inter_path = "assets/interview_doc/assets/still_interviewer.jpg"

    bg_rgb = cv2.cvtColor(cv2.imread(bg_path), cv2.COLOR_BGR2RGB)
    still_cand_bgr = cv2.imread(still_cand_path)
    still_inter_bgr = cv2.imread(still_inter_path)

    sample_q2 = {
        "q": 2,
        "title": "GREATEST STRENGTHS",
        "tag": "CASE FILE 02 // PROVING VALUE",
        "ex_sub": '"WHAT ARE YOUR GREATEST STRENGTHS?"',
        "trap": [
            ("DON'T: List generic adjectives", True),
            ("like hardworking or passionate", False),
            ("without real technical proof.", False),
        ],
        "trap_detail": "Hiring managers hear buzzwords all day. Without a specific engineering story, generic adjectives carry zero credibility.",
        "pillars": [
            ("01 TRAITS", "Name 2 job-relevant strengths: problem-solving & attention to detail."),
            ("02 PROOF", "Anchor with a real bug: traced & fixed a production DB memory leak."),
            ("03 IMPACT", "Tie directly to outcome: stabilized the live API before final demo."),
        ],
        "score": [
            ("SPECIFIC TRAITS", "Problem-solving & detail focus"),
            ("REAL PROOF", "Fixed backend DB memory leak"),
            ("CLEAR OUTCOME", "Delivered stable API on time"),
        ],
    }

    outputs: Dict[str, str] = {}

    for key, fname, frame in [
        ("gfx_act2_avoid", "gfx_act2_avoid.png", render_act2_documentary_frame(2, sample_q2, 2.0, 10.0, bg_rgb, still_cand_bgr, 0, "avoid", True)),
        ("gfx_act2_framework", "gfx_act2_framework.png", render_act2_documentary_frame(2, sample_q2, 6.5, 10.0, bg_rgb, still_cand_bgr, 0, "framework", True)),
        ("gfx_act4_feedback", "gfx_act4_feedback.png", render_act4_feedback_overlay(still_inter_bgr, 2, sample_q2, 2.5, 8.0, True)),
        ("gfx_outro", "gfx_outro.png", render_outro_card(4.0, 18.0, bg_rgb, True)),
    ]:
        out_p = os.path.join(preview_dir, fname)
        _save_png_compact(out_p, frame, quantize_fallback=quantize_fallback)
        outputs[key] = out_p

    # Also validate intro & chapter bumper collision-free execution
    _ = render_intro_title_card(still_cand_bgr, t=1.5, duration=4.0, validate=True)
    _ = render_chapter_bumper(1, "CORE IDENTITY & VALUE", "QUESTIONS 01 – 03", t=0.75, duration=1.5, bg_img=bg_rgb, validate=True)

    # Negative unit test: prove assert_no_bbox_overlap catches a 1-pixel overlap
    caught_1px = False
    try:
        assert_no_bbox_overlap({"a": (100, 100, 201, 200), "b": (200, 100, 300, 200)})
    except LayoutCollisionError:
        caught_1px = True
    assert caught_1px, "assert_no_bbox_overlap failed to catch 1px overlap!"

    contrasts = {
        "white_on_obsidian_glass": round(wcag_contrast_ratio(C_TEXT_WHITE[:3], C_GLASS_CARD[:3]), 2),
        "white_on_inner_slate": round(wcag_contrast_ratio(C_TEXT_WHITE[:3], C_GLASS_INNER[:3]), 2),
        "amber_on_obsidian_glass": round(wcag_contrast_ratio(C_AMBER[:3], C_GLASS_CARD[:3]), 2),
        "amber_light_on_obsidian_glass": round(wcag_contrast_ratio(C_AMBER_LIGHT[:3], C_GLASS_CARD[:3]), 2),
        "pure_white_on_crimson_badge": round(wcag_contrast_ratio(C_TEXT_PURE[:3], C_CRIMSON[:3]), 2),
        "pure_white_on_emerald_badge": round(wcag_contrast_ratio(C_TEXT_PURE[:3], C_EMERALD[:3]), 2),
    }

    return {
        "outputs": outputs,
        "contrasts": contrasts,
        "caught_1px_overlap_test": caught_1px,
        "resolution": (W, H),
    }


if __name__ == "__main__":
    res = run_self_test()
    print("SELF-TEST PASSED (0 COLLISIONS):")
    for k, v in res["outputs"].items():
        print(f"  {k}: {v}")
    print("WCAG 2.1 CONTRAST RATIOS:")
    for k, v in res["contrasts"].items():
        print(f"  {k}: {v}:1")
    print(f"1-px overlap negative test caught: {res['caught_1px_overlap_test']}")
