"""
AGENT 02 — Cinematography & Visual Direction Module (V3.0 Studio Pipeline)

Native 1920x1080 (Rec.709) multi-shot framing, Lanczos4 upscaling with subtle
unsharp mask, deterministic float32 Ken Burns drift for static documentary
backgrounds, organic 15-question shot planner, and LUT-accelerated cinematic
color grading.

Design constraints:
- Preserves original interview room background & Netflix documentary aesthetic.
- Zero per-frame integer crop jitter (all live-action shots use locked static
  crops; all documentary board motion uses float32 sub-pixel cv2.warpAffine).
- Zero alpha-blended ghosting.
- Low memory footprint (2 CPU cores, 7.8 GB RAM friendly): 1D uint8 LUTs and
  cached single-channel vignette masks (~8 MB at 1080p).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Output Format Constants
# ---------------------------------------------------------------------------
TARGET_W: int = 1920
TARGET_H: int = 1080
TARGET_SIZE: Tuple[int, int] = (TARGET_W, TARGET_H)

# ---------------------------------------------------------------------------
# Multi-Shot Camera Framing Constants (fixes BUG-005, BUG-008, BUG-017)
# ---------------------------------------------------------------------------
SHOT_WIDE_ESTABLISHING: str = "SHOT_WIDE_ESTABLISHING"
SHOT_CANDIDATE_MEDIUM: str = "SHOT_CANDIDATE_MEDIUM"
SHOT_CANDIDATE_CLOSEUP: str = "SHOT_CANDIDATE_CLOSEUP"
SHOT_INTERVIEWER_MEDIUM: str = "SHOT_INTERVIEWER_MEDIUM"
SHOT_INTERVIEWER_CLOSEUP: str = "SHOT_INTERVIEWER_CLOSEUP"
SHOT_REACTION_CUTAWAY: str = "SHOT_REACTION_CUTAWAY"
SHOT_SPLIT_CONVERSATION: str = "SHOT_SPLIT_CONVERSATION"

ALL_SHOT_TYPES = (
    SHOT_WIDE_ESTABLISHING,
    SHOT_CANDIDATE_MEDIUM,
    SHOT_CANDIDATE_CLOSEUP,
    SHOT_INTERVIEWER_MEDIUM,
    SHOT_INTERVIEWER_CLOSEUP,
    SHOT_REACTION_CUTAWAY,
    SHOT_SPLIT_CONVERSATION,
)

# ---------------------------------------------------------------------------
# Static Crop Framing Specifications (normalized anchor in [0, 1] of spare margin)
# Source footage geometry (1280x720 locked two-shot):
#   - Candidate (screen left): x ≈ 0.15..0.52, face center ≈ 0.36, eyes ≈ 0.24
#   - Interviewer (screen right): x ≈ 0.74..1.00, face center ≈ 0.87, eyes ≈ 0.27
# 180-degree rule: Candidate ALWAYS screen-left looking right; Interviewer
# ALWAYS screen-right looking left.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShotCropSpec:
    zoom: float
    x_anchor: float  # 0.0 = flush left, 0.5 = center, 1.0 = flush right
    y_anchor: float  # 0.0 = flush top,  0.5 = center, 1.0 = flush bottom
    description: str


SHOT_CROP_SPECS: Dict[str, ShotCropSpec] = {
    SHOT_WIDE_ESTABLISHING: ShotCropSpec(
        zoom=1.00,
        x_anchor=0.50,
        y_anchor=0.50,
        description="Full 16:9 establishing two-shot or hallway intro",
    ),
    SHOT_CANDIDATE_MEDIUM: ShotCropSpec(
        zoom=1.10,
        x_anchor=0.26,
        y_anchor=0.16,
        description="Balanced medium shot on candidate with headroom, Rule of Thirds",
    ),
    SHOT_CANDIDATE_CLOSEUP: ShotCropSpec(
        zoom=1.16,
        x_anchor=0.18,
        y_anchor=0.12,
        description="Clean 1.16x static close-up on candidate upper torso/face",
    ),
    SHOT_INTERVIEWER_MEDIUM: ShotCropSpec(
        zoom=1.09,
        x_anchor=0.82,
        y_anchor=0.18,
        description="Balanced medium shot weighted toward interviewer on screen-right",
    ),
    SHOT_INTERVIEWER_CLOSEUP: ShotCropSpec(
        zoom=1.14,
        x_anchor=0.92,
        y_anchor=0.14,
        description="Clean 1.14x static close-up on interviewer for pointed questions/feedback",
    ),
    SHOT_REACTION_CUTAWAY: ShotCropSpec(
        zoom=1.18,
        x_anchor=0.16,
        y_anchor=0.10,
        description="Clean listening/nodding reaction cutaway (P1 candidate or Q3 interviewer)",
    ),
}

# Alternative reaction anchor when cutaway focuses on interviewer (Q3)
_REACTION_INTERVIEWER_SPEC = ShotCropSpec(
    zoom=1.16,
    x_anchor=0.94,
    y_anchor=0.12,
    description="Clean listening/nodding reaction cutaway on interviewer (Q3)",
)

# ---------------------------------------------------------------------------
# Internal Caches (tiny RAM footprint)
# ---------------------------------------------------------------------------
_LUT_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_VIGNETTE_CACHE: Dict[Tuple[int, int, float], np.ndarray] = {}


def _ensure_bgr_uint8(frame: np.ndarray) -> np.ndarray:
    """Validate and coerce input image to contiguous HxWx3 uint8 BGR."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR frame, got shape {None if frame is None else frame.shape}")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


# ---------------------------------------------------------------------------
# 1. Clean 720p -> 1080p Upscaling + Subtle Unsharp Mask
# ---------------------------------------------------------------------------
def upscale_1080p(
    frame_bgr: np.ndarray,
    target_size: Tuple[int, int] = TARGET_SIZE,
    unsharp_amount: float = 0.24,
    unsharp_sigma: float = 1.0,
) -> np.ndarray:
    """
    Upscale (or resize) a BGR frame cleanly to 1920x1080 using cv2.INTER_LANCZOS4
    followed by a subtle, halo-free unsharp mask when upscaling from lower res.
    """
    frame_bgr = _ensure_bgr_uint8(frame_bgr)
    tw, th = target_size
    sh, sw = frame_bgr.shape[:2]

    if (sw, sh) == (tw, th):
        out = frame_bgr.copy()
    else:
        interp = cv2.INTER_LANCZOS4 if (tw >= sw or th >= sh) else cv2.INTER_AREA
        out = cv2.resize(frame_bgr, (tw, th), interpolation=interp)

    # Apply subtle unsharp mask only when upscaling and amount > 0
    if unsharp_amount > 0.0 and (tw > sw or th > sh):
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=unsharp_sigma, sigmaY=unsharp_sigma)
        out = cv2.addWeighted(out, 1.0 + unsharp_amount, blurred, -unsharp_amount, 0)

    return out


# ---------------------------------------------------------------------------
# 2. Cinematic Rec.709 Color Grading (LUT + Split-Tone + Gentle Vignette)
# ---------------------------------------------------------------------------
def _build_grade_luts(style: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute 256-entry per-channel uint8 LUTs (B, G, R) implementing:
    - Subtle cinematic S-curve contrast (toe lift + gentle shoulder roll-off)
    - Warm highlights / cool shadows split-toning calibrated for Rec.709
    """
    if style in _LUT_CACHE:
        return _LUT_CACHE[style]

    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)

    if style == "interview":
        # Natural Netflix documentary look: gentle S-curve, subtle warm skin/highlights,
        # clean cool-neutral shadows, preserves warm beige interview room.
        contrast = 0.065
        lift = 0.008
        s_curve = x + contrast * np.sin(2.0 * np.pi * (x - 0.5)) * (x * (1.0 - x) * 2.2)
        s_curve = lift + s_curve * (1.0 - lift * 0.5)
        # Split-tone masks: shadows peak around x=0.22, highlights around x=0.78
        sh = np.exp(-((x - 0.20) / 0.24) ** 2)
        hi = np.exp(-((x - 0.78) / 0.25) ** 2)
        b_ch = s_curve + 0.016 * sh - 0.014 * hi
        g_ch = s_curve + 0.003 * sh + 0.002 * hi
        r_ch = s_curve - 0.010 * sh + 0.016 * hi

    elif style == "documentary":
        # Slightly deeper teal-slate shadows, crisp midtone separation for boards/exhibits.
        contrast = 0.085
        lift = 0.004
        s_curve = x + contrast * np.sin(2.0 * np.pi * (x - 0.5)) * (x * (1.0 - x) * 2.4)
        s_curve = lift + s_curve * (1.0 - lift * 0.5)
        sh = np.exp(-((x - 0.22) / 0.25) ** 2)
        hi = np.exp(-((x - 0.80) / 0.24) ** 2)
        b_ch = s_curve + 0.022 * sh - 0.012 * hi
        g_ch = s_curve + 0.008 * sh + 0.001 * hi
        r_ch = s_curve - 0.014 * sh + 0.014 * hi

    elif style == "feedback":
        # Authoritative warm-amber highlight lift with grounded cool shadows for Act 4.
        contrast = 0.075
        lift = 0.006
        s_curve = x + contrast * np.sin(2.0 * np.pi * (x - 0.5)) * (x * (1.0 - x) * 2.3)
        s_curve = lift + s_curve * (1.0 - lift * 0.5)
        sh = np.exp(-((x - 0.20) / 0.24) ** 2)
        hi = np.exp(-((x - 0.76) / 0.26) ** 2)
        b_ch = s_curve + 0.014 * sh - 0.018 * hi
        g_ch = s_curve + 0.002 * sh + 0.004 * hi
        r_ch = s_curve - 0.008 * sh + 0.020 * hi

    else:
        raise ValueError(f"Unknown grade style '{style}'. Expected 'interview', 'documentary', or 'feedback'.")

    lut_b = np.clip(np.round(b_ch * 255.0), 0, 255).astype(np.uint8)
    lut_g = np.clip(np.round(g_ch * 255.0), 0, 255).astype(np.uint8)
    lut_r = np.clip(np.round(r_ch * 255.0), 0, 255).astype(np.uint8)
    _LUT_CACHE[style] = (lut_b, lut_g, lut_r)
    return _LUT_CACHE[style]


def _get_vignette_mask(h: int, w: int, strength: float) -> np.ndarray:
    """Return cached (H, W, 1) float32 gentle elliptical radial vignette multiplier."""
    key = (h, w, round(strength, 3))
    if key in _VIGNETTE_CACHE:
        return _VIGNETTE_CACHE[key]

    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = (x * x * 0.85) + (y * y * 1.15)
    # Smooth falloff starting outside r=0.55 so faces/center stay untouched
    falloff = np.clip((r2 - 0.30) / 1.45, 0.0, 1.0)
    mask = (1.0 - strength * (falloff ** 1.6)).astype(np.float32)[..., None]
    _VIGNETTE_CACHE[key] = mask
    return mask


def apply_cinematic_grade(
    frame_bgr: np.ndarray,
    style: str = "interview",
    vignette_strength: Optional[float] = None,
) -> np.ndarray:
    """
    Apply consistent Rec.709 cinematic color grading to a BGR uint8 frame:
    - Subtle S-curve contrast
    - Warm highlights / cool shadows split-toning
    - Gentle elliptical vignette

    Args:
        frame_bgr: Input BGR uint8 image (any resolution, typically 1080p).
        style: One of "interview", "documentary", or "feedback".
        vignette_strength: Optional override in [0.0, 0.45]. Defaults by style.
    """
    frame_bgr = _ensure_bgr_uint8(frame_bgr)
    lut_b, lut_g, lut_r = _build_grade_luts(style)

    b, g, r = cv2.split(frame_bgr)
    graded = cv2.merge([
        cv2.LUT(b, lut_b),
        cv2.LUT(g, lut_g),
        cv2.LUT(r, lut_r),
    ])

    if vignette_strength is None:
        vignette_strength = {
            "interview": 0.16,
            "documentary": 0.22,
            "feedback": 0.18,
        }[style]

    if vignette_strength > 0.0:
        h, w = graded.shape[:2]
        mask = _get_vignette_mask(h, w, float(vignette_strength))
        graded = np.clip(graded.astype(np.float32) * mask, 0.0, 255.0).astype(np.uint8)

    return graded


# ---------------------------------------------------------------------------
# 3. Multi-Shot Camera Framing Library (Static Tripod Crops, Zero Jitter)
# ---------------------------------------------------------------------------
def _apply_static_crop(
    frame_bgr: np.ndarray,
    spec: ShotCropSpec,
    target_size: Tuple[int, int] = TARGET_SIZE,
    unsharp_amount: float = 0.24,
) -> np.ndarray:
    """Apply a deterministic, locked static crop and upscale cleanly to 1080p."""
    sh, sw = frame_bgr.shape[:2]
    if spec.zoom <= 1.0001:
        return upscale_1080p(frame_bgr, target_size=target_size, unsharp_amount=unsharp_amount)

    cw = int(round(sw / spec.zoom))
    ch = int(round(sh / spec.zoom))
    cw = max(16, min(sw, cw))
    ch = max(16, min(sh, ch))

    x1 = int(round((sw - cw) * np.clip(spec.x_anchor, 0.0, 1.0)))
    y1 = int(round((sh - ch) * np.clip(spec.y_anchor, 0.0, 1.0)))
    x1 = max(0, min(sw - cw, x1))
    y1 = max(0, min(sh - ch, y1))

    cropped = frame_bgr[y1:y1 + ch, x1:x1 + cw]
    return upscale_1080p(cropped, target_size=target_size, unsharp_amount=unsharp_amount)


def _compose_split_conversation(
    primary_bgr: np.ndarray,
    secondary_bgr: Optional[np.ndarray] = None,
    layout: str = "inset",
    primary_subject: str = "candidate",
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """
    Compose a clean 1080p SHOT_SPLIT_CONVERSATION frame preserving the 180-degree
    axis (candidate on left looking right; interviewer on right looking left).

    Layouts:
    - "inset": Primary speaker full-frame (medium crop) with a refined, subtle
      documentary PiP reaction window in the top-right (or top-left if interviewer
      is primary) framed by a thin dark matte + hairline border.
    - "side_by_side": Clean 50/50 split with candidate on left half, interviewer
      on right half, separated by a 6px charcoal-slate documentary divider.
    """
    tw, th = target_size
    sec = secondary_bgr if secondary_bgr is not None else primary_bgr

    if layout == "side_by_side":
        divider = 6
        panel_w = (tw - divider) // 2
        # Left panel: candidate (left-half crop of 16:9 source, centered on x≈0.35)
        def _crop_half(src: np.ndarray, x_center_norm: float) -> np.ndarray:
            sh, sw = src.shape[:2]
            aspect = panel_w / float(th)
            ch = int(round(sh * 0.90))
            cw = min(sw, int(round(ch * aspect)))
            cx = int(round(sw * x_center_norm))
            x1 = max(0, min(sw - cw, cx - cw // 2))
            y1 = max(0, int(round((sh - ch) * 0.18)))
            return upscale_1080p(src[y1:y1 + ch, x1:x1 + cw], target_size=(panel_w, th), unsharp_amount=0.22)

        left_src = primary_bgr if primary_subject == "candidate" else sec
        right_src = sec if primary_subject == "candidate" else primary_bgr
        left_panel = _crop_half(left_src, 0.34)
        right_panel = _crop_half(right_src, 0.84)

        canvas = np.full((th, tw, 3), (20, 22, 24), dtype=np.uint8)
        canvas[:, :panel_w] = left_panel
        canvas[:, panel_w + divider:panel_w + divider + panel_w] = right_panel
        # Subtle warm-slate hairline accent inside divider
        canvas[:, panel_w + 2:panel_w + 4] = (72, 82, 92)
        return canvas

    # Default: "inset" — full-frame medium shot + clean subtle reaction inset
    if primary_subject == "candidate":
        base = _apply_static_crop(primary_bgr, SHOT_CROP_SPECS[SHOT_CANDIDATE_MEDIUM], target_size=target_size)
        inset_spec = _REACTION_INTERVIEWER_SPEC
        inset_right = True
    else:
        base = _apply_static_crop(primary_bgr, SHOT_CROP_SPECS[SHOT_INTERVIEWER_MEDIUM], target_size=target_size)
        inset_spec = SHOT_CROP_SPECS[SHOT_REACTION_CUTAWAY]
        inset_right = False

    pip_w, pip_h = int(round(tw * 0.25)), int(round(th * 0.25))  # 480x270 at 1080p
    pip = _apply_static_crop(sec, inset_spec, target_size=(pip_w, pip_h), unsharp_amount=0.16)

    margin_x = int(round(tw * 0.03))
    margin_y = int(round(th * 0.055))
    x0 = (tw - pip_w - margin_x) if inset_right else margin_x
    y0 = margin_y

    # Subtle soft drop shadow (darkening only, no ghosting)
    pad = 8
    sx1, sy1 = max(0, x0 - 3), max(0, y0 - 3)
    sx2, sy2 = min(tw, x0 + pip_w + pad), min(th, y0 + pip_h + pad)
    base[sy1:sy2, sx1:sx2] = (base[sy1:sy2, sx1:sx2].astype(np.float32) * 0.55).astype(np.uint8)

    # Crisp 2px neutral-warm documentary frame border
    border = 2
    base[y0 - border:y0 + pip_h + border, x0 - border:x0 + pip_w + border] = (175, 185, 195)
    base[y0:y0 + pip_h, x0:x0 + pip_w] = pip
    return base


def frame_shot(
    frame_bgr: np.ndarray,
    shot_type: str = SHOT_WIDE_ESTABLISHING,
    *,
    secondary_bgr: Optional[np.ndarray] = None,
    reaction_subject: str = "candidate",
    split_layout: str = "inset",
    primary_subject: str = "candidate",
    grade_style: Optional[str] = "interview",
    target_size: Tuple[int, int] = TARGET_SIZE,
    unsharp_amount: float = 0.24,
) -> np.ndarray:
    """
    Frame a live-action BGR frame into the requested 1920x1080 camera shot and
    optionally apply cinematic Rec.709 grading.

    Guarantees exact output shape (1080, 1920, 3) uint8 (or custom target_size)
    with zero per-frame integer jitter and zero alpha-blended ghosting.
    """
    frame_bgr = _ensure_bgr_uint8(frame_bgr)
    if secondary_bgr is not None:
        secondary_bgr = _ensure_bgr_uint8(secondary_bgr)

    if shot_type == SHOT_SPLIT_CONVERSATION:
        out = _compose_split_conversation(
            frame_bgr,
            secondary_bgr=secondary_bgr,
            layout=split_layout,
            primary_subject=primary_subject,
            target_size=target_size,
        )
    elif shot_type == SHOT_REACTION_CUTAWAY:
        spec = (
            _REACTION_INTERVIEWER_SPEC
            if reaction_subject == "interviewer"
            else SHOT_CROP_SPECS[SHOT_REACTION_CUTAWAY]
        )
        out = _apply_static_crop(frame_bgr, spec, target_size=target_size, unsharp_amount=unsharp_amount)
    elif shot_type in SHOT_CROP_SPECS:
        out = _apply_static_crop(
            frame_bgr,
            SHOT_CROP_SPECS[shot_type],
            target_size=target_size,
            unsharp_amount=unsharp_amount,
        )
    else:
        raise ValueError(f"Unknown shot_type '{shot_type}'. Valid types: {ALL_SHOT_TYPES}")

    if grade_style is not None:
        out = apply_cinematic_grade(out, style=grade_style)

    return out


# ---------------------------------------------------------------------------
# 4. Deterministic Float32 Sub-Pixel Ken Burns Drift (Static Boards/Stills ONLY)
# ---------------------------------------------------------------------------
KEN_BURNS_PRESETS: Dict[str, Dict[str, float]] = {
    "push_in":    {"zoom_start": 1.000, "zoom_end": 1.036, "pan_x": 0.0,   "pan_y": -4.0},
    "pull_out":   {"zoom_start": 1.036, "zoom_end": 1.000, "pan_x": 0.0,   "pan_y": 4.0},
    "pan_right":  {"zoom_start": 1.022, "zoom_end": 1.032, "pan_x": 18.0,  "pan_y": 0.0},
    "pan_left":   {"zoom_start": 1.022, "zoom_end": 1.032, "pan_x": -18.0, "pan_y": 0.0},
    "diag_drift": {"zoom_start": 1.005, "zoom_end": 1.038, "pan_x": 12.0,  "pan_y": -8.0},
}


def apply_ken_burns_drift(
    still_bgr: np.ndarray,
    t: float,
    duration: float,
    *,
    preset: Optional[str] = "push_in",
    zoom_start: Optional[float] = None,
    zoom_end: Optional[float] = None,
    pan_x: Optional[float] = None,
    pan_y: Optional[float] = None,
    ease: bool = True,
    target_size: Tuple[int, int] = TARGET_SIZE,
    grade_style: Optional[str] = None,
) -> np.ndarray:
    """
    Apply deterministic, sub-pixel smooth float32 affine Ken Burns drift ONLY
    for static documentary backgrounds / evidence boards / stills.

    Uses cv2.warpAffine with INTER_LINEAR + BORDER_REFLECT in float32 precision
    so there is ZERO integer crop snapping jitter while eliminating dead-static
    intervals (fixes the 7 cited Act-2 static holds).
    """
    still_bgr = _ensure_bgr_uint8(still_bgr)
    tw, th = target_size

    cfg = KEN_BURNS_PRESETS.get(preset or "push_in", KEN_BURNS_PRESETS["push_in"])
    zs = float(cfg["zoom_start"] if zoom_start is None else zoom_start)
    ze = float(cfg["zoom_end"] if zoom_end is None else zoom_end)
    px = float(cfg["pan_x"] if pan_x is None else pan_x)
    py = float(cfg["pan_y"] if pan_y is None else pan_y)

    u = float(np.clip(t / max(duration, 1e-6), 0.0, 1.0))
    if ease:
        # Smoothstep cubic easing for gentle documentary start/stop inertia
        u = u * u * (3.0 - 2.0 * u)

    scale = zs + (ze - zs) * u
    # Translate smoothly from -0.5*pan to +0.5*pan around frame center
    dx = px * (u - 0.5)
    dy = py * (u - 0.5)

    sh, sw = still_bgr.shape[:2]
    # Combine aspect-preserving resize to target_size with sub-pixel affine scale+shift
    base_sx = tw / float(sw)
    base_sy = th / float(sh)
    sx = base_sx * scale
    sy = base_sy * scale

    src_cx, src_cy = sw * 0.5, sh * 0.5
    dst_cx, dst_cy = tw * 0.5 + dx, th * 0.5 + dy

    M = np.array(
        [
            [sx, 0.0, dst_cx - sx * src_cx],
            [0.0, sy, dst_cy - sy * src_cy],
        ],
        dtype=np.float32,
    )

    warped = cv2.warpAffine(
        still_bgr,
        M,
        (tw, th),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )

    if grade_style is not None:
        warped = apply_cinematic_grade(warped, style=grade_style)

    return warped


# ---------------------------------------------------------------------------
# 5. Organic 15-Question Shot Planner
# ---------------------------------------------------------------------------
# Curated shot rhythms for Act 3 (Candidate Answer) so consecutive questions
# never feel mechanical or repetitive. Each entry is a list of (frac_end, shot, clip_hint, motivation).
_ACT3_RHYTHMS = [
    # Rhythm A (Q1, Q6, Q11): Opening medium -> emphasis closeup -> brief reaction -> medium close
    [
        (0.32, SHOT_CANDIDATE_MEDIUM,  "A4", "Establish confident candidate posture"),
        (0.66, SHOT_CANDIDATE_CLOSEUP, "A3", "Push in for core thesis/emotional beat"),
        (0.76, SHOT_REACTION_CUTAWAY,  "Q3", "Brief interviewer listening nod cutaway"),
        (1.00, SHOT_CANDIDATE_MEDIUM,  "A4", "Return to balanced medium for resolution"),
    ],
    # Rhythm B (Q2, Q7, Q12): Wide context -> medium -> closeup finish
    [
        (0.24, SHOT_WIDE_ESTABLISHING, "A1", "Two-shot room context for question handoff"),
        (0.62, SHOT_CANDIDATE_MEDIUM,  "A4", "Settle into candidate medium for main example"),
        (1.00, SHOT_CANDIDATE_CLOSEUP, "A2", "Hold intimate 1.16x close-up on takeaway"),
    ],
    # Rhythm C (Q3, Q8, Q13): Direct medium -> split conversation beat -> closeup
    [
        (0.38, SHOT_CANDIDATE_MEDIUM,  "A4", "Direct candidate medium opening"),
        (0.58, SHOT_SPLIT_CONVERSATION,"A3+Q3", "Dual-presence inset showing interviewer engagement"),
        (0.84, SHOT_CANDIDATE_CLOSEUP, "A3", "Tighter close-up on turning point"),
        (1.00, SHOT_CANDIDATE_MEDIUM,  "A5", "Calm medium button"),
    ],
    # Rhythm D (Q4, Q9, Q14): Medium -> reaction cutaway -> closeup -> wide resolve
    [
        (0.30, SHOT_CANDIDATE_MEDIUM,  "A2", "Warm medium opening"),
        (0.42, SHOT_REACTION_CUTAWAY,  "Q3", "Interviewer attentive reaction cutaway"),
        (0.78, SHOT_CANDIDATE_CLOSEUP, "A4", "Sustained close-up on proof/metrics"),
        (1.00, SHOT_WIDE_ESTABLISHING, "A1", "Pull back to full room for breathing space"),
    ],
    # Rhythm E (Q5, Q10, Q15): Intimate closeup hook -> medium explanation -> split wrap
    [
        (0.28, SHOT_CANDIDATE_CLOSEUP, "A3", "Immediate close-up hook for high-stakes question"),
        (0.68, SHOT_CANDIDATE_MEDIUM,  "A4", "Open to medium for structured walkthrough"),
        (0.84, SHOT_CANDIDATE_CLOSEUP, "A2", "Return to close-up for punchline"),
        (1.00, SHOT_SPLIT_CONVERSATION,"A4+Q3", "Conversational wrap showing mutual rapport"),
    ],
]

_ACT2_DRIFT_CYCLE = ("push_in", "pan_right", "diag_drift", "pull_out", "pan_left")


def _normalize_act(act: Any) -> int:
    if isinstance(act, int):
        return act
    s = str(act).strip().lower()
    if s in ("intro", "0"):
        return 0
    for k in ("1", "2", "3", "4"):
        if k in s:
            return int(k)
    return 3


def get_shot_plan_for_question(
    q_idx: int,
    act: Any,
    t: float,
    duration: float,
    is_pause: bool = False,
) -> Dict[str, Any]:
    """
    Return a deterministic, organically varied camera direction dict for any
    question (q_idx in 1..15), act (0=intro, 1=question, 2=breakdown board,
    3=candidate answer, 4=interviewer feedback), and timestamp t in [0, duration].

    Returns dict keys:
      - shot_type: One of SHOT_* constants
      - clip_hint: Recommended source clip(s) (e.g. "A4", "Q2", "P1", "board")
      - grade_style: "interview" | "documentary" | "feedback"
      - drift_preset: Ken Burns preset name for static documentary boards (None for live-action)
      - reaction_subject: "candidate" | "interviewer"
      - split_layout: "inset" | "side_by_side"
      - segment_idx: Integer index of the shot beat within the act
      - motivation: Short editorial rationale
    """
    q = max(1, int(q_idx))
    act_num = _normalize_act(act)
    u = float(np.clip(t / max(duration, 1e-6), 0.0, 1.0))

    # Act 0: Cold Open / Hallway Establishing
    if act_num == 0:
        return {
            "shot_type": SHOT_WIDE_ESTABLISHING,
            "clip_hint": "intro",
            "grade_style": "interview",
            "drift_preset": None,
            "reaction_subject": "candidate",
            "split_layout": "inset",
            "segment_idx": 0,
            "motivation": "Establish interview room space and candidate arrival",
        }

    # Act 1: Interviewer Asking Question
    if act_num == 1:
        # Alternate between medium->closeup and wide->medium across questions
        if q % 3 == 1:
            if u < 0.55:
                shot, seg, mot = SHOT_INTERVIEWER_MEDIUM, 0, "Balanced interviewer framing for question setup"
            else:
                shot, seg, mot = SHOT_INTERVIEWER_CLOSEUP, 1, "Tighten to 1.14x on pointed question landing"
        elif q % 3 == 2:
            if u < 0.35:
                shot, seg, mot = SHOT_WIDE_ESTABLISHING, 0, "Full room reset between questions"
            else:
                shot, seg, mot = SHOT_INTERVIEWER_MEDIUM, 1, "Settle onto interviewer medium"
        else:
            if u < 0.45:
                shot, seg, mot = SHOT_INTERVIEWER_CLOSEUP, 0, "Direct 1.14x interviewer close-up for probing tone"
            elif u < 0.80:
                shot, seg, mot = SHOT_INTERVIEWER_MEDIUM, 1, "Ease back to interviewer medium"
            else:
                shot, seg, mot = SHOT_REACTION_CUTAWAY, 2, "Brief candidate listening reaction before breakdown"
        return {
            "shot_type": shot,
            "clip_hint": "P1" if shot == SHOT_REACTION_CUTAWAY else "Q2",
            "grade_style": "interview",
            "drift_preset": None,
            "reaction_subject": "candidate" if shot == SHOT_REACTION_CUTAWAY else "interviewer",
            "split_layout": "inset",
            "segment_idx": seg,
            "motivation": mot,
        }

    # Act 2: Documentary Breakdown / Evidence Board (Sub-pixel float32 drift!)
    if act_num == 2:
        drift = _ACT2_DRIFT_CYCLE[(q - 1) % len(_ACT2_DRIFT_CYCLE)]
        return {
            "shot_type": SHOT_WIDE_ESTABLISHING,
            "clip_hint": "board",
            "grade_style": "documentary",
            "drift_preset": drift,
            "reaction_subject": "candidate",
            "split_layout": "inset",
            "segment_idx": 0 if u < 0.48 else 1,
            "motivation": f"Smooth float32 Ken Burns ({drift}) prevents dead-static board hold",
        }

    # Act 3: Candidate Model Answer
    if act_num == 3:
        if is_pause:
            # Genuine thinking pause (>=0.54s): clean cutaway to mouth-closed P1
            return {
                "shot_type": SHOT_REACTION_CUTAWAY,
                "clip_hint": "P1",
                "grade_style": "interview",
                "drift_preset": None,
                "reaction_subject": "candidate",
                "split_layout": "inset",
                "segment_idx": 99,
                "motivation": "Mouth-closed candidate thinking pause cutaway (zero chatter)",
            }

        rhythm = _ACT3_RHYTHMS[(q - 1) % len(_ACT3_RHYTHMS)]
        for seg_idx, (frac_end, shot, clip_hint, mot) in enumerate(rhythm):
            if u <= frac_end or seg_idx == len(rhythm) - 1:
                return {
                    "shot_type": shot,
                    "clip_hint": clip_hint,
                    "grade_style": "interview",
                    "drift_preset": None,
                    "reaction_subject": "interviewer" if "Q3" in clip_hint else "candidate",
                    "split_layout": "side_by_side" if (q % 5 == 0 and shot == SHOT_SPLIT_CONVERSATION) else "inset",
                    "segment_idx": seg_idx,
                    "motivation": mot,
                }

    # Act 4: Interviewer Debrief / Feedback
    if u < 0.38:
        shot = SHOT_INTERVIEWER_MEDIUM
        clip_hint = "Q2"
        seg, mot = 0, "Authoritative interviewer medium for debrief opening"
    elif u < 0.78:
        shot = SHOT_INTERVIEWER_CLOSEUP if (q % 2 == 1) else SHOT_SPLIT_CONVERSATION
        clip_hint = "Q2" if (q % 2 == 1) else "Q2+P1"
        seg = 1
        mot = (
            "1.14x interviewer close-up for pointed coaching takeaway"
            if (q % 2 == 1)
            else "Split conversation layout pairing feedback with candidate reception"
        )
    else:
        shot = SHOT_INTERVIEWER_MEDIUM
        clip_hint = "Q3"
        seg, mot = 2, "Warm closing interviewer framing before fade"

    return {
        "shot_type": shot,
        "clip_hint": clip_hint,
        "grade_style": "feedback",
        "drift_preset": _ACT2_DRIFT_CYCLE[(q + 1) % len(_ACT2_DRIFT_CYCLE)],
        "reaction_subject": "candidate",
        "split_layout": "inset",
        "segment_idx": seg,
        "motivation": mot,
    }
