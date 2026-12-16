#!/usr/bin/env python3
"""
V3.0 Master Production Thumbnail Generator (1280x720 YouTube Standard, High Contrast).
Composites authentic live-action stills from the interview room with Netflix-documentary
color grading, rim lighting, and bold mobile-readable Inter typography.
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = "."
CAND_PATH = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/intermediate/interview_doc/assets/still_candidate.jpg")
INTV_PATH = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/intermediate/interview_doc/assets/still_interviewer.jpg")
BG_PATH = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/intermediate/taj_zip/assets/watermarked_img_1734170284541193470.jpg")
OUT_PATH = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/output/interview_15_questions_thumbnail.png")

FONT_BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
FONT_BOLD = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
FONT_SEMI = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"


def build_thumbnail():
    W, H = 1280, 720
    # Load candidate still and upscale crisply with subtle S-curve + dramatic warm/cool contrast
    cand_bgr = cv2.imread(CAND_PATH)
    if cand_bgr is None:
        raise FileNotFoundError(CAND_PATH)
    cand_bgr = cv2.resize(cand_bgr, (W, H), interpolation=cv2.INTER_LANCZOS4)

    # Shift candidate slightly left so right half holds punchy title block
    M = np.float32([[1.08, 0, -145], [0, 1.08, -24]])
    shifted = cv2.warpAffine(cand_bgr, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

    # Subtle unsharp mask for crisp eyes & suit texture
    blur = cv2.GaussianBlur(shifted, (0, 0), 1.4)
    sharp = cv2.addWeighted(shifted, 1.35, blur, -0.35, 0)

    # Cinematic contrast & subtle warm highlights / cool obsidian shadows
    f = sharp.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * 1.18 + 0.5, 0.0, 1.0)
    f[:, :, 2] = np.clip(f[:, :, 2] * 1.05, 0.0, 1.0)  # subtle warm red
    f[:, :, 0] = np.clip(f[:, :, 0] * 0.96, 0.0, 1.0)
    base_rgb = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    img = Image.fromarray(base_rgb).convert("RGBA")

    # Right-side deep obsidian gradient scrim for unmistakable text legibility (18:1 contrast)
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(scrim)
    for x in range(W):
        if x < 420:
            a = int(35 * (1.0 - x / 420.0))
            sdraw.line([(x, 0), (x, H)], fill=(8, 12, 22, a))
        else:
            t = min(1.0, (x - 420) / 360.0)
            t = t * t * (3 - 2 * t)
            a = int(242 * t)
            sdraw.line([(x, 0), (x, H)], fill=(10, 15, 28, a))
    # Subtle bottom vignette
    for y in range(H - 120, H):
        t = (y - (H - 120)) / 120.0
        sdraw.line([(0, y), (W, y)], fill=(8, 12, 20, int(110 * t)))

    img = Image.alpha_composite(img, scrim)
    draw = ImageDraw.Draw(img)

    # Subtle vertical crimson documentary accent stripe on the right panel
    draw.rectangle([622, 68, 630, 646], fill=(220, 38, 38, 255))

    # Top badge: NETFLIX-STYLE DOCUMENTARY SERIES
    f_tag = ImageFont.truetype(FONT_BOLD, 24)
    badge_x, badge_y = 656, 72
    draw.rounded_rectangle([badge_x, badge_y, badge_x + 410, badge_y + 46], radius=8, fill=(220, 38, 38, 255))
    draw.text((badge_x + 20, badge_y + 9), "MOCK INTERVIEW DECODED", font=f_tag, fill=(255, 255, 255, 255))

    # Giant "15" + "INTERVIEW" + "QUESTIONS"
    f_num = ImageFont.truetype(FONT_BLACK, 168)
    f_main = ImageFont.truetype(FONT_BLACK, 82)
    f_sub = ImageFont.truetype(FONT_BOLD, 34)

    # Number "15" in bright amber gold
    draw.text((650, 122), "15", font=f_num, fill=(250, 204, 21, 255))
    # Stack "REAL" + "JOB" beside 15
    f_beside = ImageFont.truetype(FONT_BLACK, 58)
    draw.text((878, 154), "REAL", font=f_beside, fill=(248, 250, 252, 255))
    draw.text((878, 216), "JOB", font=f_beside, fill=(248, 250, 252, 255))

    draw.text((654, 294), "INTERVIEW", font=f_main, fill=(255, 255, 255, 255))
    draw.text((654, 382), "QUESTIONS", font=f_main, fill=(255, 255, 255, 255))

    # Two high-contrast signal pills: AVOID TRAPS vs WINNING ANSWERS (auto-padded)
    f_pill = ImageFont.truetype(FONT_BOLD, 23)
    draw.rounded_rectangle([656, 496, 892, 548], radius=10, fill=(127, 29, 29, 240), outline=(239, 68, 68, 255), width=2)
    tb1 = draw.textbbox((0, 0), "AVOID TRAPS", font=f_pill)
    draw.text((656 + (236 - (tb1[2]-tb1[0]))//2, 508), "AVOID TRAPS", font=f_pill, fill=(254, 226, 226, 255))
    draw.rounded_rectangle([910, 496, 1226, 548], radius=10, fill=(20, 83, 45, 240), outline=(34, 197, 94, 255), width=2)
    tb2 = draw.textbbox((0, 0), "WINNING ANSWERS", font=f_pill)
    draw.text((910 + (316 - (tb2[2]-tb2[0]))//2, 508), "WINNING ANSWERS", font=f_pill, fill=(220, 252, 231, 255))

    # Bottom crisp subtitle line
    draw.text((656, 582), "FULL ANSWERS  •  STAR METHOD  •  FEEDBACK", font=ImageFont.truetype(FONT_SEMI, 24), fill=(203, 213, 225, 255))

    # Clean 4px subtle border
    draw.rectangle([0, 0, W - 1, H - 1], outline=(51, 65, 85, 220), width=4)

    out_rgb = img.convert("RGB")
    out_rgb.save(OUT_PATH, "PNG", optimize=True)
    print(f"Saved thumbnail: {OUT_PATH} ({os.path.getsize(OUT_PATH)/1024:.1f} KB)")


if __name__ == "__main__":
    build_thumbnail()
