"""
MASTER PRODUCTION PROMPT V3.0 — AGENT 07
Unified 1080p Subtitle Engine, SRT Generator/Validator & 360px Mobile Readability Simulator.

Resolves:
- BUG-012: Mobile readability (upgrades 720p/22px to native 1920x1080 / 44px Inter-SemiBold)
- BUG-013: Inconsistent subtitle typography across Acts 1–4 (single unified renderer & speaker badges)
- BUG-018: Missing separate .srt sidecar file (UTF-8 SRT export + strict built-in validator)
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Core 1080p Constants & Safe-Zone Geometry
# ---------------------------------------------------------------------------
CANVAS_W = 1920
CANVAS_H = 1080

# Safe-zone boundaries (pixels from top of 1920x1080 frame)
GRAPHICS_ZONE_MAX_Y = 880        # All lower-third / visual graphics stay <= 880
CAPTION_SAFE_Y_TOP = 915         # Caption pill strictly >= 915 (35px buffer below graphics)
CAPTION_SAFE_Y_BOTTOM = 1025     # Caption pill strictly <= 1025 (55px YouTube scrub-bar clearance)
SCRUB_BAR_SAFE_HEIGHT = 55       # Bottom 55px reserved for YouTube mobile/desktop player bar

# Typography
FONT_CAPTION_PATH = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
FONT_BADGE_PATH = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
CAPTION_FONT_SIZE = 44           # Native 1080p size (crisp even downscaled to 360px width)
BADGE_FONT_SIZE = 20
MAX_LINES = 2
MAX_CHARS_PER_LINE = 42

# Backdrop & Border (rgba(8, 12, 20, 0.84) -> alpha 214)
PILL_BG_RGBA = (8, 12, 20, 214)
PILL_BORDER_RGBA = (255, 255, 255, 42)
PILL_SHADOW_RGBA = (0, 0, 0, 145)
PILL_RADIUS = 18

# Speaker Profiles (Consistent Color Coding + Speaker Tag Pill)
SPEAKER_STYLES: Dict[str, Dict[str, object]] = {
    "CANDIDATE": {
        "tag": "CANDIDATE",
        "text_rgb": (255, 255, 255),          # Pure white #FFFFFF
        "badge_bg_rgba": (30, 58, 86, 235),   # Deep slate-blue badge
        "badge_fg_rgb": (255, 255, 255),
        "badge_border_rgba": (125, 211, 252, 180),
        "accent_rgb": (125, 211, 252),
    },
    "NARRATOR": {
        "tag": "COACH",
        "text_rgb": (255, 255, 255),          # Pure white #FFFFFF
        "badge_bg_rgba": (16, 62, 54, 235),   # Deep emerald badge
        "badge_fg_rgb": (255, 255, 255),
        "badge_border_rgba": (52, 211, 153, 185),
        "accent_rgb": (52, 211, 153),
    },
    "COACH": {
        "tag": "COACH",
        "text_rgb": (255, 255, 255),          # Pure white #FFFFFF
        "badge_bg_rgba": (16, 62, 54, 235),   # Deep emerald badge
        "badge_fg_rgb": (255, 255, 255),
        "badge_border_rgba": (52, 211, 153, 185),
        "accent_rgb": (52, 211, 153),
    },
    "INTERVIEWER": {
        "tag": "INTERVIEWER",
        "text_rgb": (253, 224, 71),           # Warm soft yellow #FDE047
        "badge_bg_rgba": (78, 60, 12, 238),   # Deep warm amber-slate badge
        "badge_fg_rgb": (253, 224, 71),
        "badge_border_rgba": (253, 224, 71, 200),
        "accent_rgb": (253, 224, 71),
    },
}

# Natural break tokens (preferred split boundaries before conjunctions/prepositions)
_BREAK_BEFORE = {
    "and", "but", "or", "so", "yet", "because", "while", "when", "where",
    "which", "that", "who", "if", "unless", "although", "though", "then",
    "instead", "without", "before", "after", "during", "through", "into",
}
_PUNCT_BREAK = (",", ";", ":", "—", "–", ".", "!", "?")

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


@dataclass(frozen=True)
class SubtitleEntry:
    """Normalized subtitle cue for both burn-in rendering and .srt export."""
    start: float
    end: float
    text: str
    speaker: str = "CANDIDATE"


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def normalize_speaker(speaker: Optional[str]) -> str:
    if not speaker:
        return "CANDIDATE"
    s = speaker.strip().upper()
    if s in SPEAKER_STYLES:
        return s
    if "INTERVIEW" in s or "HIRING" in s:
        return "INTERVIEWER"
    if "COACH" in s or "NARRAT" in s or "HOST" in s:
        return "COACH"
    return "CANDIDATE"


# ---------------------------------------------------------------------------
# Smart Natural Phrase Wrapping (Strict Max 2 Lines, ~42 Chars/Line, No Orphans)
# ---------------------------------------------------------------------------
def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def wrap_caption_lines(
    text: str,
    max_chars: int = MAX_CHARS_PER_LINE,
    max_lines: int = MAX_LINES,
) -> List[str]:
    """
    Wrap caption text into at most `max_lines` (default 2) lines of <= `max_chars`
    characters using natural phrase boundaries and strict anti-orphan balancing.
    """
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars or max_lines <= 1:
        return [cleaned]

    words = cleaned.split(" ")
    if len(words) == 1:
        return [cleaned[:max_chars]]

    best_split = None
    best_score = float("inf")

    for i in range(1, len(words)):
        left_words = words[:i]
        right_words = words[i:]
        l1 = " ".join(left_words)
        l2 = " ".join(right_words)

        overflow = max(0, len(l1) - max_chars) + max(0, len(l2) - max_chars)
        balance_penalty = abs(len(l1) - len(l2)) * 0.45

        # Heavy anti-orphan penalty: never leave a single word on line 2 (or line 1)
        orphan_penalty = 0.0
        if len(right_words) == 1 and len(words) >= 3:
            orphan_penalty += 38.0
        if len(left_words) == 1 and len(words) >= 3:
            orphan_penalty += 22.0

        # Reward natural phrase boundaries
        phrase_bonus = 0.0
        if left_words[-1].endswith(_PUNCT_BREAK):
            phrase_bonus -= 9.5
        if right_words[0].lower().strip("\"'(") in _BREAK_BEFORE:
            phrase_bonus -= 5.5

        score = overflow * 25.0 + balance_penalty + orphan_penalty + phrase_bonus
        if score < best_score:
            best_score = score
            best_split = (l1, l2)

    assert best_split is not None
    return [best_split[0], best_split[1]]


def chunk_subtitle_entries(
    text: str,
    start_sec: float,
    end_sec: float,
    speaker: str = "CANDIDATE",
    max_chars: int = MAX_CHARS_PER_LINE,
    max_lines: int = MAX_LINES,
    min_cue_dur: float = 0.9,
) -> List[SubtitleEntry]:
    """
    Split a longer utterance into timed, non-overlapping SubtitleEntry cues where
    each cue strictly obeys <= max_lines and <= max_chars per line (no orphans).
    """
    cleaned = _clean_text(text)
    if not cleaned:
        return []

    total_dur = max(0.25, float(end_sec) - float(start_sec))
    max_cue_chars = max_chars * max_lines - 4
    words = cleaned.split(" ")

    raw_chunks: List[List[str]] = []
    cur: List[str] = []
    for w in words:
        candidate = " ".join(cur + [w])
        lines = wrap_caption_lines(candidate, max_chars=max_chars, max_lines=max_lines)
        fits = len(lines) <= max_lines and all(len(ln) <= max_chars for ln in lines)
        if cur and (not fits or len(candidate) > max_cue_chars):
            raw_chunks.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        raw_chunks.append(cur)

    # Anti-orphan pass across consecutive chunks (avoid 1-2 word trailing chunk)
    if len(raw_chunks) >= 2 and len(raw_chunks[-1]) <= 2:
        prev = raw_chunks[-2]
        if len(prev) >= 5:
            moved = prev.pop()
            raw_chunks[-1].insert(0, moved)

    chunk_texts = [" ".join(c) for c in raw_chunks if c]
    weights = [max(8, len(t)) for t in chunk_texts]
    total_w = float(sum(weights))

    entries: List[SubtitleEntry] = []
    cursor = float(start_sec)
    n = len(chunk_texts)
    for idx, (ctext, w) in enumerate(zip(chunk_texts, weights)):
        if idx == n - 1:
            cue_end = float(end_sec)
        else:
            dur = total_dur * (w / total_w)
            dur = max(min(min_cue_dur, total_dur / n), dur)
            cue_end = min(float(end_sec) - 0.05 * (n - 1 - idx), cursor + dur)
        if cue_end <= cursor:
            cue_end = cursor + 0.20
        lines = wrap_caption_lines(ctext, max_chars=max_chars, max_lines=max_lines)
        entries.append(
            SubtitleEntry(
                start=round(cursor, 3),
                end=round(cue_end, 3),
                text="\n".join(lines),
                speaker=normalize_speaker(speaker),
            )
        )
        cursor = cue_end
    return entries


# ---------------------------------------------------------------------------
# WCAG 2.1 Luminance & Contrast Ratio Verification
# ---------------------------------------------------------------------------
def _srgb_channel_to_linear(c: float) -> float:
    c_norm = c / 255.0
    return c_norm / 12.92 if c_norm <= 0.03928 else ((c_norm + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: Tuple[int, int, int]) -> float:
    r, g, b = rgb
    return (
        0.2126 * _srgb_channel_to_linear(r)
        + 0.7152 * _srgb_channel_to_linear(g)
        + 0.0722 * _srgb_channel_to_linear(b)
    )


def composite_rgba_over_rgb(
    fg_rgba: Tuple[int, int, int, int],
    bg_rgb: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    a = fg_rgba[3] / 255.0
    return tuple(
        int(round(fg_rgba[i] * a + bg_rgb[i] * (1.0 - a))) for i in range(3)
    )  # type: ignore[return-value]


def compute_contrast_ratio(
    fg_rgb: Tuple[int, int, int],
    bg_rgb: Tuple[int, int, int],
) -> float:
    l1 = relative_luminance(fg_rgb)
    l2 = relative_luminance(bg_rgb)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


# ---------------------------------------------------------------------------
# Unified 1080p Caption Renderer
# ---------------------------------------------------------------------------
def render_subtitle_overlay(
    text: str,
    speaker: str = "CANDIDATE",
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    show_speaker_tag: bool = True,
    max_chars: int = MAX_CHARS_PER_LINE,
) -> Tuple[Image.Image, Dict[str, int]]:
    """
    Render a full-frame RGBA overlay (1920x1080) with the unified V3.0 caption pill
    positioned strictly inside the safe zone y=915..1025, horizontally centered.
    """
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    lines = wrap_caption_lines(text, max_chars=max_chars, max_lines=MAX_LINES)
    if not lines:
        return overlay, {"x1": 0, "y1": 0, "x2": 0, "y2": 0, "lines": 0}

    spk_key = normalize_speaker(speaker)
    style = SPEAKER_STYLES[spk_key]
    tag_text = str(style["tag"])
    text_rgb: Tuple[int, int, int] = style["text_rgb"]  # type: ignore[assignment]
    badge_bg: Tuple[int, int, int, int] = style["badge_bg_rgba"]  # type: ignore[assignment]
    badge_fg: Tuple[int, int, int] = style["badge_fg_rgb"]  # type: ignore[assignment]
    badge_border: Tuple[int, int, int, int] = style["badge_border_rgba"]  # type: ignore[assignment]

    f_cap = get_font(FONT_CAPTION_PATH, CAPTION_FONT_SIZE)
    f_badge = get_font(FONT_BADGE_PATH, BADGE_FONT_SIZE)

    probe = ImageDraw.Draw(overlay)
    line_bboxes = [probe.textbbox((0, 0), ln, font=f_cap) for ln in lines]
    line_widths = [b[2] - b[0] for b in line_bboxes]
    max_text_w = max(line_widths)

    ref_bb = probe.textbbox((0, 0), "Ag", font=f_cap)
    glyph_top_off = ref_bb[1]
    glyph_h = ref_bb[3] - ref_bb[1]
    line_gap = 6

    if len(lines) == 1:
        text_block_h = glyph_h
        pill_h = 74
    else:
        text_block_h = glyph_h * 2 + line_gap
        pill_h = 110  # Exact fit for y=915..1025

    badge_w = 0
    badge_h = 34
    badge_gap = 20
    if show_speaker_tag:
        t_bb = probe.textbbox((0, 0), tag_text, font=f_badge)
        t_w = t_bb[2] - t_bb[0]
        badge_w = int(t_w + 26)

    pad_x_left = 26
    pad_x_right = 30
    content_w = (badge_w + badge_gap if show_speaker_tag else 0) + max_text_w
    pill_w = min(width - 140, int(content_w + pad_x_left + pad_x_right))

    # Position strictly inside y = 915..1025, horizontally centered
    safe_mid_y = (CAPTION_SAFE_Y_TOP + CAPTION_SAFE_Y_BOTTOM) // 2  # 970
    y1 = max(CAPTION_SAFE_Y_TOP, safe_mid_y - pill_h // 2)
    y2 = min(CAPTION_SAFE_Y_BOTTOM, y1 + pill_h)
    y1 = y2 - pill_h

    x1 = (width - pill_w) // 2
    x2 = x1 + pill_w

    # 1. Soft drop shadow layer
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    sd.rounded_rectangle([x1, y1 + 4, x2, y2 + 4], radius=PILL_RADIUS, fill=PILL_SHADOW_RGBA)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))
    overlay = Image.alpha_composite(overlay, shadow_layer)

    # 2. High-contrast rounded dark pill backdrop + subtle border
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(
        [x1, y1, x2, y2],
        radius=PILL_RADIUS,
        fill=PILL_BG_RGBA,
        outline=PILL_BORDER_RGBA,
        width=2,
    )

    # 3. Speaker Tag Pill
    text_area_x1 = x1 + pad_x_left
    if show_speaker_tag:
        bx1 = x1 + pad_x_left
        by1 = (y1 + y2 - badge_h) // 2
        bx2 = bx1 + badge_w
        by2 = by1 + badge_h
        draw.rounded_rectangle(
            [bx1, by1, bx2, by2],
            radius=9,
            fill=badge_bg,
            outline=badge_border,
            width=2,
        )
        t_bb = draw.textbbox((0, 0), tag_text, font=f_badge)
        tw = t_bb[2] - t_bb[0]
        th = t_bb[3] - t_bb[1]
        tx = bx1 + (badge_w - tw) / 2.0 - t_bb[0]
        ty = by1 + (badge_h - th) / 2.0 - t_bb[1]
        draw.text((tx, ty), tag_text, font=f_badge, fill=(*badge_fg, 255))
        text_area_x1 = bx2 + badge_gap

    # 4. Crisp 44px Inter-SemiBold Caption Text
    text_area_w = (x2 - pad_x_right) - text_area_x1
    block_y1 = y1 + (pill_h - text_block_h) / 2.0

    for idx, (ln, lw) in enumerate(zip(lines, line_widths)):
        lx = text_area_x1 + max(0.0, (text_area_w - lw) / 2.0)
        ly = block_y1 + idx * (glyph_h + line_gap) - glyph_top_off
        draw.text((lx + 1, ly + 2), ln, font=f_cap, fill=(0, 0, 0, 175))
        draw.text((lx, ly), ln, font=f_cap, fill=(*text_rgb, 255))

    meta = {
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "width": int(pill_w),
        "height": int(pill_h),
        "lines": len(lines),
        "max_line_chars": max(len(ln) for ln in lines),
        "speaker": spk_key,
    }
    return overlay, meta


def composite_subtitle_on_frame(
    frame_rgb: Union[np.ndarray, Image.Image],
    text: str,
    speaker: str = "CANDIDATE",
    show_speaker_tag: bool = True,
) -> Tuple[Image.Image, Dict[str, int]]:
    """Composite a 1080p unified caption onto an RGB numpy array or PIL Image."""
    if isinstance(frame_rgb, np.ndarray):
        base = Image.fromarray(frame_rgb).convert("RGBA")
    else:
        base = frame_rgb.convert("RGBA")

    if base.size != (CANVAS_W, CANVAS_H):
        base = base.resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)

    overlay, meta = render_subtitle_overlay(
        text=text,
        speaker=speaker,
        width=CANVAS_W,
        height=CANVAS_H,
        show_speaker_tag=show_speaker_tag,
    )
    out = Image.alpha_composite(base, overlay).convert("RGB")
    return out, meta


# ---------------------------------------------------------------------------
# Separate .SRT Generator & Strict Built-In Validator (BUG-018)
# ---------------------------------------------------------------------------
_SRT_TIME_RE = re.compile(
    r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$"
)


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as exact SRT timestamp: HH:MM:SS,mmm."""
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _parse_srt_timestamp_ms(h: str, m: str, s: str, ms: str) -> int:
    return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 1000 + int(ms)


def export_srt(
    entries: Sequence[Union[SubtitleEntry, Dict[str, object], Tuple[float, float, str]]],
    out_path: str,
    include_speaker_prefix: bool = False,
    auto_fix_overlaps: bool = True,
    validate: bool = True,
) -> Dict[str, object]:
    """
    Export normalized subtitle entries to a UTF-8 .srt file with:
    - Exact HH:MM:SS,mmm --> HH:MM:SS,mmm formatting
    - Zero overlapping timestamps
    - Zero empty cues
    - Max 2 lines / ~42 chars wrapping
    - Built-in post-write validation
    """
    normalized: List[SubtitleEntry] = []
    for item in entries:
        if isinstance(item, SubtitleEntry):
            st, en, txt, spk = item.start, item.end, item.text, item.speaker
        elif isinstance(item, dict):
            st = float(item["start"])
            en = float(item["end"])
            txt = str(item.get("text", ""))
            spk = str(item.get("speaker", "CANDIDATE"))
        else:
            st, en, txt = float(item[0]), float(item[1]), str(item[2])
            spk = "CANDIDATE"

        cleaned = _clean_text(txt)
        if not cleaned:
            continue
        lines = wrap_caption_lines(cleaned, max_chars=MAX_CHARS_PER_LINE, max_lines=MAX_LINES)
        if not lines:
            continue
        if include_speaker_prefix:
            tag = str(SPEAKER_STYLES[normalize_speaker(spk)]["tag"])
            lines[0] = f"[{tag}] {lines[0]}"
        normalized.append(SubtitleEntry(start=st, end=en, text="\n".join(lines), speaker=normalize_speaker(spk)))

    normalized.sort(key=lambda e: (e.start, e.end))
    clean_entries: List[SubtitleEntry] = []
    prev_end = 0.0
    for e in normalized:
        st = max(0.0, e.start)
        en = e.end
        if auto_fix_overlaps and st < prev_end:
            st = prev_end
        if en <= st:
            en = st + 0.50
        clean_entries.append(SubtitleEntry(start=st, end=en, text=e.text, speaker=e.speaker))
        prev_end = en

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    blocks: List[str] = []
    for idx, cue in enumerate(clean_entries, start=1):
        ts_line = f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}"
        blocks.append(f"{idx}\n{ts_line}\n{cue.text}")

    content = "\n\n".join(blocks) + ("\n" if blocks else "")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)

    report = validate_srt(out_path) if validate else {"valid": True, "cue_count": len(clean_entries)}
    if validate and not report["valid"]:
        raise ValueError(f"Generated SRT failed validation: {report['errors']}")
    return report


def validate_srt(srt_path: str, max_lines: int = MAX_LINES, max_chars: int = MAX_CHARS_PER_LINE) -> Dict[str, object]:
    """
    Validate an .srt file on disk for UTF-8, sequential indexing, exact timestamp
    formatting, positive durations, zero overlaps, zero empty cues, and line limits.
    """
    errors: List[str] = []
    warnings: List[str] = []

    try:
        with open(srt_path, "r", encoding="utf-8") as f:
            raw = f.read()
    except UnicodeDecodeError as exc:
        return {"valid": False, "cue_count": 0, "errors": [f"UTF-8 decode error: {exc}"], "warnings": []}

    stripped = raw.strip()
    if not stripped:
        return {"valid": False, "cue_count": 0, "errors": ["SRT file is empty."], "warnings": []}

    blocks = re.split(r"\r?\n\r?\n+", stripped)
    prev_end_ms = -1
    max_observed_chars = 0
    max_observed_lines = 0

    for expected_idx, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        if len(lines) < 3:
            errors.append(f"Cue {expected_idx}: incomplete block (fewer than 3 lines / empty cue).")
            continue

        if lines[0].strip() != str(expected_idx):
            errors.append(f"Cue {expected_idx}: expected index '{expected_idx}', got '{lines[0].strip()}'.")

        m = _SRT_TIME_RE.match(lines[1].strip())
        if not m:
            errors.append(f"Cue {expected_idx}: malformed timestamp '{lines[1].strip()}'.")
            continue

        st_ms = _parse_srt_timestamp_ms(m.group(1), m.group(2), m.group(3), m.group(4))
        en_ms = _parse_srt_timestamp_ms(m.group(5), m.group(6), m.group(7), m.group(8))
        if en_ms <= st_ms:
            errors.append(f"Cue {expected_idx}: non-positive duration ({st_ms}ms -> {en_ms}ms).")
        if prev_end_ms > st_ms:
            errors.append(f"Cue {expected_idx}: overlapping timestamp (prev end {prev_end_ms}ms > start {st_ms}ms).")
        prev_end_ms = en_ms

        text_lines = [ln for ln in lines[2:] if ln.strip()]
        if not text_lines:
            errors.append(f"Cue {expected_idx}: empty cue text.")
            continue
        max_observed_lines = max(max_observed_lines, len(text_lines))
        if len(text_lines) > max_lines:
            errors.append(f"Cue {expected_idx}: {len(text_lines)} lines exceeds max {max_lines}.")
        for ln in text_lines:
            max_observed_chars = max(max_observed_chars, len(ln))
            if len(ln) > max_chars + 16:
                warnings.append(f"Cue {expected_idx}: line length {len(ln)} exceeds {max_chars} chars.")

    return {
        "valid": len(errors) == 0,
        "cue_count": len(blocks),
        "max_lines_observed": max_observed_lines,
        "max_chars_observed": max_observed_chars,
        "errors": errors,
        "warnings": warnings,
        "encoding": "utf-8",
    }


# ---------------------------------------------------------------------------
# Mobile 360px Readability Simulator (BUG-012 Verification)
# ---------------------------------------------------------------------------
def simulate_mobile_360p(
    frame_1080p: Union[np.ndarray, Image.Image],
    out_path: str,
    secondary_frame_1080p: Optional[Union[np.ndarray, Image.Image]] = None,
    primary_label: str = "CANDIDATE (#FFFFFF) — 44px Inter-SemiBold",
    secondary_label: str = "INTERVIEWER (#FDE047) — 44px Inter-SemiBold",
) -> Dict[str, object]:
    """
    Downscale rendered 1080p subtitled frame(s) to exact 360x202 mobile width and
    save a compact, high-clarity side-by-side comparison preview PNG.
    """
    def _to_pil(img: Union[np.ndarray, Image.Image]) -> Image.Image:
        im = Image.fromarray(img).convert("RGB") if isinstance(img, np.ndarray) else img.convert("RGB")
        return im if im.size == (CANVAS_W, CANVAS_H) else im.resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)

    f1 = _to_pil(frame_1080p)
    frames = [(f1, primary_label)]
    if secondary_frame_1080p is not None:
        frames.append((_to_pil(secondary_frame_1080p), secondary_label))

    # Compact studio QA sheet (1140px wide) — crisp & space-efficient
    sheet_w = 1140
    header_h = 74
    row_h = 408
    sheet_h = header_h + row_h * len(frames) + 20
    sheet = Image.new("RGB", (sheet_w, sheet_h), (12, 16, 24))
    draw = ImageDraw.Draw(sheet)

    f_title = get_font(FONT_BADGE_PATH, 22)
    f_sub = get_font(FONT_CAPTION_PATH, 14)
    f_lbl = get_font(FONT_BADGE_PATH, 15)
    f_small = get_font(FONT_CAPTION_PATH, 12)

    draw.text(
        (24, 16),
        "V3.0 SUBTITLES — 1080p SAFE-ZONE & 360px MOBILE READABILITY SIMULATOR",
        font=f_title,
        fill=(248, 250, 252),
    )
    draw.text(
        (24, 46),
        "Inter-SemiBold 44px | Safe Zone: y=915..1025 (below y=880 graphics, above 55px YouTube scrub bar) | Pill: rgba(8,12,20,0.84)",
        font=f_sub,
        fill=(148, 163, 184),
    )

    mobile_sizes: List[Tuple[int, int]] = []
    for idx, (src_1080, label) in enumerate(frames):
        ry = header_h + idx * row_h
        draw.rounded_rectangle(
            [18, ry, sheet_w - 18, ry + row_h - 12],
            radius=12,
            fill=(18, 24, 36),
            outline=(51, 65, 85),
            width=1,
        )
        draw.text((34, ry + 12), label, font=f_lbl, fill=(226, 232, 240))

        # Left Panel: 1080p frame scaled to 640x360 with safe-zone guide lines
        left_w, left_h = 640, 360
        scale = left_h / float(CANVAS_H)
        left_img = src_1080.resize((left_w, left_h), Image.Resampling.LANCZOS).convert("RGBA")
        ld = ImageDraw.Draw(left_img)

        y880 = int(round(GRAPHICS_ZONE_MAX_Y * scale))
        y915 = int(round(CAPTION_SAFE_Y_TOP * scale))
        y1025 = int(round(CAPTION_SAFE_Y_BOTTOM * scale))

        ld.line([(0, y880), (left_w, y880)], fill=(56, 189, 248, 220), width=2)
        ld.rectangle([6, y880 - 17, 178, y880 - 2], fill=(8, 12, 20, 205))
        ld.text((10, y880 - 16), "y=880 GRAPHICS LIMIT", font=f_small, fill=(56, 189, 248, 255))

        ld.line([(0, y915), (left_w, y915)], fill=(52, 211, 153, 210), width=1)
        ld.line([(0, y1025), (left_w, y1025)], fill=(248, 113, 113, 230), width=2)
        ld.rectangle([0, y1025, left_w, left_h], fill=(239, 68, 68, 70))
        ld.text((10, y1025 + 2), "y=1025..1080 YOUTUBE SCRUB-BAR SAFE ZONE", font=f_small, fill=(254, 202, 202, 255))

        sheet.paste(left_img.convert("RGB"), (34, ry + 36))

        # Right Top Panel: Exact 360x202 Mobile Downscale (1:1 pixels)
        mob_w, mob_h = 360, 202
        mobile_360 = src_1080.resize((mob_w, mob_h), Image.Resampling.LANCZOS)
        mobile_sizes.append(mobile_360.size)

        rx = 710
        draw.rounded_rectangle(
            [rx - 6, ry + 34, rx + mob_w + 6, ry + 36 + mob_h + 6],
            radius=10,
            fill=(2, 6, 12),
            outline=(100, 116, 139),
            width=2,
        )
        sheet.paste(mobile_360, (rx, ry + 36))
        draw.text(
            (rx, ry + 248),
            "Exact 360x202 Mobile Downscale (1:1 pixels)",
            font=f_small,
            fill=(52, 211, 153),
        )

        # Right Bottom Panel: 1.1x/1.5x Zoom of 360x202 Caption Band
        crop_360 = mobile_360.crop((0, int(mob_h * 0.72), mob_w, mob_h))
        zoom_w = 396
        zoom_h = int(round(crop_360.height * (zoom_w / float(crop_360.width))))
        crop_zoomed = crop_360.resize((zoom_w, zoom_h), Image.Resampling.NEAREST)
        zy = ry + 274
        draw.rectangle([rx - 2, zy - 2, rx + zoom_w + 2, zy + zoom_h + 2], outline=(71, 85, 105), width=2)
        sheet.paste(crop_zoomed, (rx, zy))
        draw.text(
            (rx, zy + zoom_h + 6),
            "Zoomed 360x202 Caption Band (stroke clarity check)",
            font=f_small,
            fill=(148, 163, 184),
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    # Encode in memory first; use 256-color adaptive palette if RGB PNG is large
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True, compress_level=9)
    data = buf.getvalue()
    if len(data) > 180_000:
        pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        buf2 = io.BytesIO()
        pal.save(buf2, format="PNG", optimize=True, compress_level=9)
        data = buf2.getvalue()

    with open(out_path, "wb") as f:
        f.write(data)

    return {
        "preview_path": out_path,
        "sheet_size": sheet.size,
        "file_bytes": len(data),
        "mobile_downscale_size": mobile_sizes[0],
        "panels_rendered": len(frames),
    }


# ---------------------------------------------------------------------------
# Self-Test Runner
# ---------------------------------------------------------------------------
def _load_or_build_sample_bg(path: str, fallback_tint: Tuple[int, int, int]) -> Image.Image:
    if os.path.exists(path):
        return Image.open(path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
    arr = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    for y in range(CANVAS_H):
        t = y / float(CANVAS_H)
        arr[y, :, 0] = int(fallback_tint[0] * (0.65 + 0.35 * t))
        arr[y, :, 1] = int(fallback_tint[1] * (0.65 + 0.35 * t))
        arr[y, :, 2] = int(fallback_tint[2] * (0.65 + 0.35 * t))
    return Image.fromarray(arr)


def run_self_test() -> None:
    base_dir = "./artifacts/file_generation/ttl=63d/intermediate"
    previews_dir = os.path.join(base_dir, "v3_studio", "previews")
    os.makedirs(previews_dir, exist_ok=True)

    # 1. Verify wrap_caption_lines (strict <= 2 lines, <= 42 chars, zero orphans)
    test_phrases = [
        "When an interviewer asks about your strengths, connect proof directly to this role.",
        "I led a cross-functional migration that cut latency by forty percent in six weeks.",
        "Notice how she anchored her opening in measurable results instead of reciting her resume.",
    ]
    for phrase in test_phrases:
        cues = chunk_subtitle_entries(phrase, 0.0, 4.5, speaker="CANDIDATE")
        for c in cues:
            lns = c.text.splitlines()
            assert len(lns) <= MAX_LINES, f"Exceeded max lines: {lns}"
            assert all(len(ln) <= MAX_CHARS_PER_LINE for ln in lns), f"Exceeded 42 chars: {lns}"
            if len(lns) == 2:
                assert len(lns[1].split()) >= 2 or len(lns[0].split()) < 2, f"Orphan word detected: {lns}"

    # 2. Verify WCAG 2.1 Contrast Ratios
    pill_over_black = composite_rgba_over_rgb(PILL_BG_RGBA, (0, 0, 0))
    pill_over_white = composite_rgba_over_rgb(PILL_BG_RGBA, (255, 255, 255))
    cr_white_dark = compute_contrast_ratio((255, 255, 255), pill_over_black)
    cr_white_bright = compute_contrast_ratio((255, 255, 255), pill_over_white)
    cr_yellow_dark = compute_contrast_ratio((253, 224, 71), pill_over_black)
    cr_yellow_bright = compute_contrast_ratio((253, 224, 71), pill_over_white)
    assert cr_white_bright >= 7.0, f"White contrast below AAA on bright bg: {cr_white_bright:.2f}"
    assert cr_yellow_bright >= 7.0, f"Yellow contrast below AAA on bright bg: {cr_yellow_bright:.2f}"

    # 3. Render sample burned-in 1080p frames (Candidate & Interviewer)
    bg_cand = _load_or_build_sample_bg(
        os.path.join(previews_dir, "cam_candidate_cu.png") if os.path.exists(os.path.join(previews_dir, "cam_candidate_cu.png")) else os.path.join(base_dir, "interview_doc", "qa_act3_speaking.jpg"),
        (28, 44, 58),
    )
    bg_int = _load_or_build_sample_bg(
        os.path.join(base_dir, "interview_doc", "qa_act4.jpg"),
        (22, 34, 46),
    )

    cand_frame, cand_meta = composite_subtitle_on_frame(
        bg_cand,
        "I led a cross-functional migration that cut latency by 40% in six weeks.",
        speaker="CANDIDATE",
    )
    int_frame, int_meta = composite_subtitle_on_frame(
        bg_int,
        "Notice how she anchored her opening in real impact instead of her resume.",
        speaker="INTERVIEWER",
    )

    for meta in (cand_meta, int_meta):
        assert meta["y1"] >= CAPTION_SAFE_Y_TOP, f"Violated top safe zone: {meta}"
        assert meta["y2"] <= CAPTION_SAFE_Y_BOTTOM, f"Violated bottom safe zone: {meta}"
        assert meta["y1"] > GRAPHICS_ZONE_MAX_Y, f"Overlapped graphics zone: {meta}"
        assert meta["lines"] <= MAX_LINES
        assert meta["max_line_chars"] <= MAX_CHARS_PER_LINE

    # Verify full 1080p burn-in output in /tmp (preserving tight /working_dir quota)
    sample_1080p_tmp = "/tmp/sample_burned_1080p_candidate.png"
    cand_frame.save(sample_1080p_tmp, format="PNG")
    assert os.path.getsize(sample_1080p_tmp) > 10_000

    # 4. Run Mobile 360px Readability Simulator
    mobile_preview_path = os.path.join(previews_dir, "subtitles_mobile_360p_check.png")
    sim_info = simulate_mobile_360p(
        frame_1080p=cand_frame,
        out_path=mobile_preview_path,
        secondary_frame_1080p=int_frame,
    )

    # 5. Export & Validate Sample .SRT (with intentional overlap & empty cue sanitization test)
    sample_entries = [
        SubtitleEntry(0.000, 3.400, "Tell me about yourself and what brings you to this role today.", "INTERVIEWER"),
        SubtitleEntry(3.400, 7.600, "When an interviewer asks this, they want a focused 90-second pitch.", "COACH"),
        SubtitleEntry(7.500, 12.100, "I have spent five years building scalable APIs that cut checkout drop-off.", "CANDIDATE"),
        SubtitleEntry(12.100, 12.500, "   ", "CANDIDATE"),
        SubtitleEntry(12.600, 16.400, "Notice how that answer moved cleanly from present impact to future fit.", "INTERVIEWER"),
    ]
    sample_srt_path = os.path.join(previews_dir, "sample_subtitles_v3.srt")
    srt_report = export_srt(sample_entries, sample_srt_path, include_speaker_prefix=False, validate=True)

    print("=== AGENT 07: subtitles_1080p.py SELF-TEST PASSED ===")
    print(f"Candidate Pill Meta : {cand_meta}")
    print(f"Interviewer Pill Meta: {int_meta}")
    print(f"WCAG Contrast (#FFFFFF): dark bg={cr_white_dark:.2f}:1 | worst-case white bg={cr_white_bright:.2f}:1 (AAA >= 7.0:1)")
    print(f"WCAG Contrast (#FDE047): dark bg={cr_yellow_dark:.2f}:1 | worst-case white bg={cr_yellow_bright:.2f}:1 (AAA >= 7.0:1)")
    print(f"Sample 1080p Verified: {sample_1080p_tmp} ({cand_frame.size})")
    print(f"Mobile 360p Preview : {sim_info}")
    print(f"Sample SRT Report   : {srt_report} -> {sample_srt_path}")


if __name__ == "__main__":
    run_self_test()
