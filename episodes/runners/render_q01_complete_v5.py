#!/usr/bin/env python3
"""
COMPLETE Q01 VIDEO — "Tell Me About Yourself" (V6 Studio Master — Lip-Sync & CTC Word-Sync Fixed)
Structure (strictly per user approval):
  1. Act 0: 11s Door-Entry Intro (exact same intro + 20ms CTC word-synced captions)
  2. Act 1: Interviewer asks Q1 ("Tell me about yourself")
  3. Act 2: Approved 37.01s 1:1 Word-Synced Animation Explainer (zero drift!)
  4. Act 3: Candidate Answers Q1 (strictly candidate-only clips A4/A3/A5 + P1 pauses; Q3 BANNED + 20ms CTC single-word highlight captions)
  -- NO Act 4 (Interviewer praise/feedback completely removed!) --
"""

import os
import sys
import time
import json
import math
import subprocess
from collections import OrderedDict
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = "."
STUDIO_DIR = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/intermediate/v3_studio")
MODULES_DIR = os.path.join(STUDIO_DIR, "modules")
EXT_CLIPS = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/intermediate/ext_clips")
OUT_DIR = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/output")

ORIG_MP4 = os.path.join(OUT_DIR, "interview_final_human_feel.mp4")
APPROVED_ACT2_MP4 = os.path.join(OUT_DIR, "q01_tell_me_about_yourself_animation_synced_1080p.mp4")

INTRO_WAV = os.path.join(ROOT, "user_uploaded_files/ttl=63d/tool_generated/v3_intro_puck.wav")
Q1_ACT2_WAV = os.path.join(ROOT, "user_uploaded_files/ttl=63d/tool_generated/doc_q1_narrator_puck.wav")
Q1_ACT3_WAV = os.path.join(ROOT, "user_uploaded_files/ttl=63d/tool_generated/doc_q1_candidate_thinking_puck.wav")
Q01_ALIGN_JSON = os.path.join(ROOT, "configs/forced_alignments_q01.json")

OUT_MP4 = os.path.join(OUT_DIR, "interview_q01_tell_me_about_yourself_complete_1080p.mp4")
OUT_SRT = os.path.join(OUT_DIR, "interview_q01_tell_me_about_yourself_complete_en.srt")

sys.path.insert(0, MODULES_DIR)
import audio_mastering as m_aud
import cinematography as m_cin
import character_director as m_char
import dialogue_sync as m_dial
import subtitles_1080p as m_sub

# Also reuse V5's exact verified Act 2 phrase timestamps for the unified SRT!
sys.path.insert(0, STUDIO_DIR)
import render_q1_explainer_synced_v5 as v5_anim

W, H = 1920, 1080
FPS = 24
SR = 48000

FONT_BLACK = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
FONT_BOLD = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

BG_TOP = (7, 11, 24)
CYAN = (56, 189, 248)
GOLD = (250, 204, 21)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
WHITE = (248, 250, 252)
SLATE = (148, 163, 184)

_FC = {}
def get_font(path, size):
    k = (path, size)
    if k not in _FC:
        _FC[k] = ImageFont.truetype(path, size)
    return _FC[k]


def load_clip(path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def composite_rgba_on_rgb(base_rgb: np.ndarray, overlay_rgba: Image.Image) -> np.ndarray:
    ov = np.asarray(overlay_rgba, dtype=np.uint8)
    a = ov[:, :, 3:4].astype(np.float32) / 255.0
    out = ov[:, :, :3].astype(np.float32) * a + base_rgb.astype(np.float32) * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def build_word_chunks(cues: List[Tuple[float, float, str, str]]):
    """Fallback proportional word chunker (used only for 4-word Act 1 prompt)."""
    chunks = []
    for s0, s1, text, spk in cues:
        words = text.strip().split()
        if not words:
            continue
        dur = max(0.25, s1 - s0)
        weights = [max(1.0, len(w) * 0.75 + (2.0 if w[-1] in ",.?!;" else 0.0)) for w in words]
        tot = sum(weights)
        wt = []
        cur = s0
        for w, wt_val in zip(words, weights):
            wd = dur * (wt_val / tot)
            wt.append((w, cur, cur + wd))
            cur += wd
        chunks.append({"start": s0, "end": s1 + 0.14, "speaker": spk, "words": wt})
    return chunks


def build_chunks_from_forced_words(
    forced_words: List[List],
    base_t: float,
    speaker: str,
    max_words_per_chunk: int = 11,
):
    """Build 20ms CTC word-synced caption chunks and SRT entries (matches V6 standard)."""
    word_timings = [(w, base_t + float(s_rel), base_t + float(e_rel)) for w, s_rel, e_rel in forced_words]

    raw_chunks = []
    cur = []
    for idx, item in enumerate(word_timings):
        cur.append(item)
        ends_sent = item[0][-1] in ".?!"
        next_gap = (word_timings[idx + 1][1] - item[2]) if idx + 1 < len(word_timings) else 9.9
        if len(cur) >= max_words_per_chunk or (ends_sent and len(cur) >= 4) or (next_gap >= 0.42 and len(cur) >= 5):
            raw_chunks.append(cur)
            cur = []
    if cur:
        raw_chunks.append(cur)

    chunks = []
    srt_entries = []
    for ci, grp in enumerate(raw_chunks):
        c_start = grp[0][1]
        c_end = grp[-1][2] + 0.18
        if ci + 1 < len(raw_chunks):
            next_s = raw_chunks[ci + 1][0][1]
            c_end = min(c_end, max(grp[-1][2] + 0.02, next_s - 0.03))
        chunks.append({"start": c_start, "end": c_end, "speaker": speaker, "words": grp})
        srt_entries.append(m_sub.SubtitleEntry(c_start, grp[-1][2], " ".join(x[0] for x in grp), speaker))
    return chunks, srt_entries


def draw_live_kinetic_caption(rgb: np.ndarray, chunk: dict, now_t: float) -> np.ndarray:
    """High-contrast single-active-word kinetic caption matching V6 studio standard."""
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    f_cap = get_font(FONT_BOLD, 38)
    f_spk = get_font(FONT_MONO, 18)

    # Measure & wrap lines
    sp_bb = draw.textbbox((0, 0), " ", font=f_cap)
    space_w = max(13, sp_bb[2] - sp_bb[0])
    max_lw = 1480

    lines = []
    cur_line = []
    cur_w = 0
    for w, ws, we in chunk["words"]:
        bb = draw.textbbox((0, 0), w, font=f_cap)
        ww = bb[2] - bb[0]
        add_w = ww if not cur_line else space_w + ww
        if cur_line and cur_w + add_w > max_lw:
            lines.append((cur_line, cur_w))
            cur_line = [(w, ws, we, ww)]
            cur_w = ww
        else:
            cur_line.append((w, ws, we, ww))
            cur_w += add_w
    if cur_line:
        lines.append((cur_line, cur_w))

    # Only draw if at least one word has started
    if not any(now_t >= ws - 0.02 for line_items, _ in lines for _, ws, _, _ in line_items):
        return rgb

    n_lines = len(lines)
    dock_h = 82 if n_lines == 1 else 136
    dock_w = min(1580, max(lw for _, lw in lines) + 104)
    dx0 = (W - dock_w) / 2
    dy0 = H - dock_h - 44

    # Speaker tag pill on top-left of caption dock
    spk = chunk["speaker"]
    spk_col = CYAN if spk == "INTERVIEWER" else (EMERALD if spk == "CANDIDATE" else GOLD)
    draw.rounded_rectangle([dx0, dy0, dx0 + dock_w, dy0 + dock_h], radius=22, fill=(10, 16, 32, 224), outline=(56, 82, 128, 220), width=2)
    s_bb = draw.textbbox((0, 0), spk, font=f_spk)
    sw = (s_bb[2] - s_bb[0]) + 28
    draw.rounded_rectangle([dx0 + 20, dy0 - 24, dx0 + 20 + sw, dy0 + 6], radius=12, fill=(14, 24, 46, 245), outline=spk_col + (255,), width=2)
    draw.text((dx0 + 34, dy0 - 18), spk, font=f_spk, fill=spk_col + (255,))

    # Identify the SINGLE currently spoken word (never overlapping two words)
    flat_words = [item for line_items, _ in lines for item in line_items]
    active_global_idx = -1
    for gi, (w, ws, we, ww) in enumerate(flat_words):
        next_ws = flat_words[gi + 1][1] if gi + 1 < len(flat_words) else (we + 0.25)
        if ws - 0.015 <= now_t < next_ws - 0.015 and now_t <= we + 0.20:
            active_global_idx = gi
            break

    start_y = dy0 + (dock_h - n_lines * 52) / 2 + 4
    gi_cursor = 0
    for li, (line_items, lw) in enumerate(lines):
        x = (W - lw) / 2
        y = start_y + li * 52
        for w, ws, we, ww in line_items:
            if now_t >= ws - 0.015:
                if gi_cursor == active_global_idx:
                    draw.rounded_rectangle([x - 10, y - 4, x + ww + 10, y + 44], radius=10, fill=GOLD + (255,))
                    draw.text((x, y), w, font=f_cap, fill=BG_TOP + (255,))
                else:
                    draw.text((x, y), w, font=f_cap, fill=WHITE + (245,))
            x += ww + space_w
            gi_cursor += 1

    return composite_rgba_on_rgb(rgb, ov)


def draw_act3_live_hud(rgb: np.ndarray, lt: float, dur: float) -> np.ndarray:
    """Clean top HUD during Candidate's Answer showing which of the 3 parts he is delivering live."""
    ov = Image.new("RGBA", (W, 110), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    f_tag = get_font(FONT_MONO, 20)
    f_pill = get_font(FONT_BOLD, 18)

    # Top-left badge
    draw.rounded_rectangle([48, 26, 405, 70], radius=22, fill=(10, 18, 36, 220), outline=EMERALD + (235,), width=2)
    draw.ellipse([66, 42, 78, 54], fill=EMERALD + (255,))
    draw.text((90, 36), "EXAMPLE ANSWER  |  LIVE", font=f_tag, fill=WHITE + (245,))

    # Top-right 3-part live tracker matching the exact animation pillars!
    pct = lt / max(0.1, dur)
    active_idx = 0 if pct < 0.34 else (1 if pct < 0.72 else 2)
    steps = [
        ("01 FOUNDATION", CYAN),
        ("02 REAL PROOF", EMERALD),
        ("03 THE FUTURE", VIOLET),
    ]
    sx = W - 770
    for idx, (lbl, col) in enumerate(steps):
        pw = 228
        if idx == active_idx:
            bg, bd, tc = (col[0] // 4, col[1] // 4, col[2] // 4, 235), col + (255,), WHITE + (255,)
        elif idx < active_idx:
            bg, bd, tc = (14, 24, 44, 210), (col[0] // 2, col[1] // 2, col[2] // 2, 220), col + (235,)
        else:
            bg, bd, tc = (12, 20, 38, 195), (50, 68, 102, 200), SLATE + (210,)
        draw.rounded_rectangle([sx, 26, sx + pw, 70], radius=22, fill=bg, outline=bd, width=2)
        bb = draw.textbbox((0, 0), lbl, font=f_pill)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((sx + (pw - tw) / 2, 48 - th / 2 - 2), lbl, font=f_pill, fill=tc)
        sx += pw + 16

    out = rgb.copy()
    ov_arr = np.asarray(ov, dtype=np.uint8)
    a = ov_arr[:, :, 3:4].astype(np.float32) / 255.0
    out[:110] = np.clip(ov_arr[:, :, :3].astype(np.float32) * a + out[:110].astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
    return out


def main():
    t0 = time.time()
    print("[V6 Complete Q01] Preparing 4-part timeline (Intro -> Question -> Synced Animation -> Candidate-Only Answer; Q3 BANNED)...", flush=True)

    # 1. Load exact voice stems (Act 2 has ZERO pad so it locks 100% to APPROVED_ACT2_MP4!)
    a_intro = m_aud.process_voice_stem(INTRO_WAV, speaker="puck", pad_start_sec=0.15, pad_end_sec=0.25)
    a_act1 = m_aud.process_voice_stem(ORIG_MP4, speaker="kore", start_sec=11.15, max_duration_sec=1.65, pad_start_sec=0.15, pad_end_sec=0.30)
    a_act2 = m_aud.process_voice_stem(Q1_ACT2_WAV, speaker="puck", pad_start_sec=0.0, pad_end_sec=0.0)
    a_act3 = m_aud.process_voice_stem(Q1_ACT3_WAV, speaker="puck", pad_start_sec=0.15, pad_end_sec=0.55)

    # Probe exact frame count of APPROVED_ACT2_MP4 so Act 2 audio & video match to the single frame!
    cap_a2 = cv2.VideoCapture(APPROVED_ACT2_MP4)
    nf_act2_vid = int(cap_a2.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[V6 Complete Q01] Approved Act 2 animation frames: {nf_act2_vid} ({nf_act2_vid / FPS:.3f}s)", flush=True)

    def fit_frames(arr: np.ndarray, force_nf: int = None) -> Tuple[np.ndarray, int]:
        nf = force_nf if force_nf is not None else int(round((len(arr) / SR) * FPS))
        ts = int(round(nf * SR / FPS))
        if len(arr) < ts:
            arr = np.vstack([arr, np.zeros((ts - len(arr), 2), dtype=np.float32)])
        return arr[:ts], nf

    a_intro, nf_intro = fit_frames(a_intro)
    a_act1, nf_act1 = fit_frames(a_act1)
    a_act2, nf_act2 = fit_frames(a_act2, force_nf=nf_act2_vid)
    a_act3, nf_act3 = fit_frames(a_act3)

    segs = [
        ("intro", nf_intro, a_intro),
        ("act1", nf_act1, a_act1),
        ("act2", nf_act2, a_act2),
        ("act3", nf_act3, a_act3),
    ]
    starts = {}
    cur = 0
    for name, nf, _ in segs:
        starts[name] = (cur, cur + nf, cur / FPS, nf / FPS)
        cur += nf
    total_frames = cur
    total_dur = total_frames / FPS
    for name, (f0, f1, s0, sd) in starts.items():
        print(f"  Segment {name:6s}: {s0:6.2f}s -> {s0+sd:6.2f}s ({sd:5.2f}s, {f1-f0} frames)", flush=True)
    print(f"[V6 Complete Q01] Total duration: {total_dur:.2f}s ({total_frames} frames @ {FPS}fps)", flush=True)

    # 2. Mix unified studio audio (voice + ducked underscore + room tone + exact V5 synced SFX!)
    voice_bus = np.vstack([s[2] for s in segs])
    underscore = m_aud.synthesize_underscore(duration_sec=len(voice_bus) / SR + 0.5, mood="investigative", bpm=74.0, seed=101, base_rms_dbfs=-25.5)[:len(voice_bus)]
    swell_regions = [
        (0.0, 2.0),
        (starts["act2"][2], starts["act2"][2] + 0.8),
        (starts["act3"][2], starts["act3"][2] + 0.8),
        (total_dur - 1.2, total_dur),
    ]
    live_regions = [
        (starts["intro"][2], starts["intro"][2] + starts["intro"][3]),
        (starts["act1"][2], starts["act1"][2] + starts["act1"][3]),
        (starts["act3"][2], starts["act3"][2] + starts["act3"][3]),
    ]
    ducked = m_aud.apply_dynamic_ducking(underscore, voice_bus, duck_below_speech_db=21.0, swell_gain_db=4.0, swell_regions=swell_regions, sr=SR)
    room = m_aud.generate_room_tone(duration_sec=len(voice_bus) / SR, level_dbfs=-46.0, live_regions=live_regions)[:len(voice_bus)]
    mix = voice_bus + ducked + room

    # Place exact intro swell + V5 word-synced SFX inside Act 2 + clean transition whoosh into Act 3!
    m_aud.place_sfx(mix, m_aud.sfx_intro_outro_swell(), 0.0, gain_db=-16.5, sr=SR)
    t_a2 = starts["act2"][2]
    m_aud.place_sfx(mix, m_aud.sfx_chapter_whoosh(duration_sec=0.36, seed=15), t_a2, gain_db=-17.0, sr=SR)

    whoosh_times = [2.70, 5.65, 11.55, 18.30, 23.70, 32.05, 35.55]
    tick_times = [1.03, 4.82, 6.84, 8.85, 10.04, 14.32, 15.89, 16.31, 20.59, 21.27, 27.29, 29.79, 31.01, 32.56, 33.16, 34.19]
    for i, wt in enumerate(whoosh_times):
        m_aud.place_sfx(mix, m_aud.sfx_chapter_whoosh(duration_sec=0.34, seed=20 + i), t_a2 + wt, gain_db=-17.5, sr=SR)
    for i, tt in enumerate(tick_times):
        m_aud.place_sfx(mix, m_aud.sfx_card_tick(duration_sec=0.05, seed=50 + i), t_a2 + tt, gain_db=-15.5, sr=SR)
    m_aud.place_sfx(mix, m_aud.sfx_chapter_whoosh(duration_sec=0.36, seed=91), starts["act3"][2], gain_db=-17.5, sr=SR)

    # Clean 0.6s outro audio fade
    fade_n = min(int(0.6 * SR), len(mix))
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]

    premix_wav = "/dev/shm/v6_q1_complete_premix.wav"
    master_m4a = "/dev/shm/v6_q1_complete_master.m4a"
    m_aud.save_wav_pcm(premix_wav, mix, sr=SR)
    _, _, report = m_aud.master_audio_two_pass(
        premix_wav, master_m4a, target_i=-14.0, target_tp=-1.5, target_lra=7.0, output_format="aac", aac_bitrate="320k"
    )
    os.remove(premix_wav)
    print(f"[Audio] Unified Master Report: {report}", flush=True)

    # 3. Build unified SRT + 20ms CTC word-synced live-action kinetic captions (Intro, Act 1, Act 3)
    manifest = json.load(open(os.path.join(STUDIO_DIR, "audio/dialogue_sync_manifest.json")))
    q1m = manifest["questions"][0]["acts"]
    q01_fa = json.load(open(Q01_ALIGN_JSON))

    kinetic_chunks = []
    srt_entries: List[m_sub.SubtitleEntry] = []

    # Intro (20ms CTC forced word alignment)
    intro_chunks, intro_srts = build_chunks_from_forced_words(
        q01_fa["intro"], base_t=0.15, speaker="HOST", max_words_per_chunk=11
    )
    kinetic_chunks.extend(intro_chunks)
    srt_entries.extend(intro_srts)

    # Act 1 (Interviewer)
    t_off_a1 = starts["act1"][2] + 0.15
    a1_cues = []
    for c in q1m["act1"].get("aligned_cues", []):
        s0, s1 = t_off_a1 + c["start"], t_off_a1 + c["end"]
        a1_cues.append((s0, s1, c["text"], "INTERVIEWER"))
        srt_entries.append(m_sub.SubtitleEntry(s0, s1, c["text"], "INTERVIEWER"))
    kinetic_chunks.extend(build_word_chunks(a1_cues))

    # Act 2 (SRT only — video already has exact V5 kinetic captions!)
    for pid, ps, pe, ptxt in v5_anim.PHRASES:
        srt_entries.append(m_sub.SubtitleEntry(t_a2 + ps, t_a2 + pe, ptxt, "COACH"))

    # Act 3 (Candidate — 20ms CTC forced word alignment)
    act3_chunks, act3_srts = build_chunks_from_forced_words(
        q01_fa["act3"], base_t=starts["act3"][2] + 0.15, speaker="CANDIDATE", max_words_per_chunk=11
    )
    kinetic_chunks.extend(act3_chunks)
    srt_entries.extend(act3_srts)

    m_sub.export_srt(srt_entries, OUT_SRT, include_speaker_prefix=False, auto_fix_overlaps=True, validate=True)
    print(f"[SRT] Exported unified CTC-synced SRT -> {OUT_SRT} ({len(srt_entries)} cues)", flush=True)

    # 4. Load verified steady live-action clips (Q3 PERMANENTLY REMOVED!)
    clips = {
        "intro": load_clip(os.path.join(EXT_CLIPS, "intro.mp4")),
        "Q2": load_clip(os.path.join(EXT_CLIPS, "Q2.mp4")),
        "A4": load_clip(os.path.join(EXT_CLIPS, "A4.mp4")),
        "A3": load_clip(os.path.join(EXT_CLIPS, "A3.mp4")),
        "P1": load_clip(os.path.join(EXT_CLIPS, "P1.mp4")),
    }
    a5_path = os.path.join(EXT_CLIPS, "A5.mp4")
    if os.path.exists(a5_path):
        clips["A5"] = load_clip(a5_path)

    sig3, sr3 = m_char.load_wav_mono(Q1_ACT3_WAV)
    act3_states, _, _ = m_char.plan_answer_timeline(sig3, sr3, nf_act3, seed=1)

    cache: OrderedDict = OrderedDict()
    def get_live_rgb(cname: str, idx: int, shot: str) -> np.ndarray:
        fl = clips[cname]
        pi = m_char.ping_pong_index(idx, len(fl))
        k = (cname, pi, shot)
        v = cache.get(k)
        if v is not None:
            cache.move_to_end(k)
            return v
        bgr = m_cin.frame_shot(fl[pi], shot, reaction_subject="interviewer", grade_style="interview")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cache[k] = rgb
        if len(cache) > 30:
            cache.popitem(last=False)
        return rgb

    # 5. Stream 1920x1080 @ 24fps to H.264 High@L4.1 CRF 17 BT.709
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "pipe:0", "-i", master_m4a,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-threads", "2",
        "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
        "-crf", "17", "-maxrate", "10000k", "-bufsize", "16000k",
        "-g", "48", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest",
        OUT_MP4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    print(f"[V6 Complete Q01] Streaming {total_frames} frames...", flush=True)

    c_idx = 0
    last_a2_rgb = None
    dur_a3 = starts["act3"][3]
    for gf in range(total_frames):
        now_t = gf / FPS
        in_act2 = False

        if gf < starts["intro"][1]:
            lf = gf
            lt = lf / FPS
            rgb = get_live_rgb("intro", lf, "SHOT_WIDE_ESTABLISHING")
            if lt < 4.5:
                ov = Image.new("RGBA", (W, 120), (0, 0, 0, 0))
                d = ImageDraw.Draw(ov, "RGBA")
                d.rounded_rectangle([48, 26, 515, 74], radius=24, fill=(10, 16, 32, 220), outline=CYAN + (235,), width=2)
                d.ellipse([66, 44, 78, 56], fill=CYAN + (255,))
                d.text((90, 38), "INTERVIEW DECODED  |  QUESTION 01", font=get_font(FONT_MONO, 20), fill=WHITE + (250,))
                ov_a = np.asarray(ov, dtype=np.uint8)
                al = ov_a[:, :, 3:4].astype(np.float32) / 255.0
                rgb = rgb.copy()
                rgb[:120] = np.clip(ov_a[:, :, :3].astype(np.float32) * al + rgb[:120].astype(np.float32) * (1.0 - al), 0, 255).astype(np.uint8)

        elif gf < starts["act1"][1]:
            lf = gf - starts["act1"][0]
            rgb = get_live_rgb("Q2", lf, "SHOT_INTERVIEWER_MEDIUM")

        elif gf < starts["act2"][1]:
            in_act2 = True
            ok, fr_bgr = cap_a2.read()
            if ok:
                rgb = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)
                last_a2_rgb = rgb
            else:
                rgb = last_a2_rgb

        else:
            lf = gf - starts["act3"][0]
            lt = lf / FPS
            st_obj = act3_states[min(lf, len(act3_states) - 1)]
            st_name = st_obj.value if hasattr(st_obj, "value") else str(st_obj)
            if "THINK" in st_name or "PAUSE" in st_name or "LISTEN" in st_name:
                # Candidate pauses with mouth closed; interviewer mouth is also closed in P1
                rgb = get_live_rgb("P1", lf, "SHOT_CANDIDATE_CLOSEUP")
            else:
                # Strictly candidate-speaking clips ONLY (A4 / A3 / A5) — NEVER Q3/Q2!
                if lt < dur_a3 * 0.36:
                    ck, sh = "A4", "SHOT_CANDIDATE_MEDIUM"
                elif lt < dur_a3 * 0.68:
                    ck, sh = "A3", "SHOT_CANDIDATE_CLOSEUP"
                elif "A5" in clips and lt < dur_a3 * 0.85:
                    ck, sh = "A5", "SHOT_CANDIDATE_MEDIUM"
                else:
                    ck, sh = "A4", "SHOT_CANDIDATE_MEDIUM"
                rgb = get_live_rgb(ck, lf, sh)
            rgb = draw_act3_live_hud(rgb, lt, dur_a3)

        # Draw live-action kinetic captions ONLY outside Act 2 (Act 2 already has exact baked V5 captions!)
        if not in_act2:
            while c_idx < len(kinetic_chunks) and kinetic_chunks[c_idx]["end"] < now_t:
                c_idx += 1
            if c_idx < len(kinetic_chunks) and kinetic_chunks[c_idx]["start"] <= now_t <= kinetic_chunks[c_idx]["end"]:
                rgb = draw_live_kinetic_caption(rgb, kinetic_chunks[c_idx], now_t)

        # Clean 0.55s fade-to-black at the very end of Candidate's answer
        rem_f = total_frames - 1 - gf
        if rem_f < 14:
            fade = rem_f / 14.0
            rgb = (rgb.astype(np.float32) * fade).astype(np.uint8)

        proc.stdin.write(rgb.tobytes())
        if (gf + 1) % 400 == 0 or gf == total_frames - 1:
            print(f"  [{gf+1:4d}/{total_frames}] {(gf+1)/max(0.01, time.time()-t0):5.1f} fps", flush=True)

    cap_a2.release()
    proc.stdin.close()
    rc = proc.wait()
    os.remove(master_m4a)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}")

    sz = os.path.getsize(OUT_MP4) / (1024 * 1024)
    print(f"[DONE] Complete Q01 Master saved: {OUT_MP4} ({sz:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
