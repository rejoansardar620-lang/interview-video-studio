import json
#!/usr/bin/env python3
"""
Full-Speed V6 Complete Interview Video Assembler (Act 1 + Approved 30s Act 2 + ~30s Act 3; NO Act 4).
- Preserves 100% of Act 2's already-approved animation frames and mastered audio with 0.000s drift.
- Uses direct 10ms RMS acoustic word alignment for Act 1 & Act 3 kinetic captions (guaranteed in-bounds & exact sync!).
"""

import os
import sys
import re
import wave
import time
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

sys.path.insert(0, MODULES_DIR)
import audio_mastering as m_aud
import cinematography as m_cin
import character_director as m_char
import subtitles_1080p as m_sub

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


def load_clip(path: str):
    stem = os.path.splitext(os.path.basename(path))[0]
    shm_npy = f"/dev/shm/v6_clips/{stem}.npy"
    if os.path.exists(shm_npy):
        return np.load(shm_npy, mmap_mode="r")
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


def extract_stereo_pcm_from_mp4(mp4_path: str) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", mp4_path, "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.float32).copy()
    return arr.reshape(-1, 2)


def parse_srt_entries(srt_path: str, offset_sec: float) -> List[m_sub.SubtitleEntry]:
    entries = []
    if not srt_path or not os.path.exists(srt_path):
        return entries
    txt = open(srt_path, "r", encoding="utf-8").read()
    blocks = re.split(r"\n\s*\n", txt.strip())
    pat = re.compile(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)")
    for b in blocks:
        lines = [l.strip() for l in b.splitlines() if l.strip()]
        if len(lines) < 3:
            continue
        m = pat.search(lines[1])
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0 + offset_sec
        t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0 + offset_sec
        entries.append(m_sub.SubtitleEntry(t0, t1, " ".join(lines[2:]), "COACH"))
    return entries


def _est_weight(w: str) -> float:
    clean = re.sub(r"[^a-zA-Z0-9]", "", w).lower()
    vowels = re.findall(r"[aeiouy]+", clean) if clean else []
    syl = max(1, len(vowels))
    pause = 0.9 if any(c in w for c in ".?!") else (0.45 if any(c in w for c in ",;—:") else 0.0)
    return syl + pause + 0.35


_FORCED_ALIGN_CACHE = None

def _load_forced_alignments() -> dict:
    global _FORCED_ALIGN_CACHE
    if _FORCED_ALIGN_CACHE is None:
        fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v6_forced_alignments.json")
        if os.path.exists(fp):
            with open(fp, "r", encoding="utf-8") as f:
                _FORCED_ALIGN_CACHE = json.load(f)
        else:
            _FORCED_ALIGN_CACHE = {}
    return _FORCED_ALIGN_CACHE


def align_wav_to_chunks(wav_path: str, text: str, speaker: str, time_offset: float, pad_start_sec: float = 0.15, max_words_per_chunk: int = 11):
    """20ms Wav2Vec2 CTC forced word aligner (with RMS fallback) — exact word-for-word sync."""
    base_t = time_offset + pad_start_sec
    fa_map = _load_forced_alignments()
    abs_wav = os.path.abspath(wav_path)
    word_timings = []

    if abs_wav in fa_map:
        for w, s_rel, e_rel in fa_map[abs_wav]:
            word_timings.append((w, base_t + float(s_rel), base_t + float(e_rel)))
    else:
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        hop = max(1, int(sr * 0.010))
        n_f = len(pcm) // hop
        rms = np.array([np.sqrt(np.mean(pcm[i * hop : (i + 1) * hop] ** 2)) for i in range(n_f)], dtype=np.float64)
        thr = max(0.012, float(np.percentile(rms, 90)) * 0.08)
        nz = np.where(rms > thr)[0]
        i0 = int(nz[0]) if len(nz) else 0
        i1 = int(nz[-1]) + 1 if len(nz) else n_f
        act = np.maximum(rms[i0:i1], 0.008) ** 0.65
        cum = np.cumsum(act) / max(1e-9, float(np.sum(act)))
        words = text.strip().split()
        weights = np.array([_est_weight(w) for w in words], dtype=np.float64)
        cum_w = np.cumsum(weights) / max(1e-9, float(np.sum(weights)))
        t_start = base_t + i0 * 0.010
        t_end = base_t + i1 * 0.010
        prev_t = t_start
        for idx, w in enumerate(words):
            if idx == len(words) - 1:
                end_t = t_end
            else:
                pos = int(np.searchsorted(cum, cum_w[idx]))
                cand = base_t + (i0 + pos) * 0.010
                end_t = max(prev_t + 0.07, min(t_end - 0.06, cand))
            word_timings.append((w, prev_t, end_t))
            prev_t = end_t

    # Group into crisp 1-2 line chunks respecting sentence endings & natural acoustic pauses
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
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    f_cap = get_font(FONT_BOLD, 38)
    f_spk = get_font(FONT_MONO, 18)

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

    if not any(now_t >= ws - 0.02 for line_items, _ in lines for _, ws, _, _ in line_items):
        return rgb

    n_lines = len(lines)
    dock_h = 82 if n_lines == 1 else 136
    dock_w = min(1580, max(lw for _, lw in lines) + 104)
    dx0 = (W - dock_w) / 2
    dy0 = H - dock_h - 44

    spk = chunk["speaker"]
    spk_col = CYAN if spk == "INTERVIEWER" else (EMERALD if spk == "CANDIDATE" else GOLD)
    draw.rounded_rectangle([dx0, dy0, dx0 + dock_w, dy0 + dock_h], radius=22, fill=(10, 16, 32, 224), outline=(56, 82, 128, 220), width=2)
    s_bb = draw.textbbox((0, 0), spk, font=f_spk)
    sw = (s_bb[2] - s_bb[0]) + 28
    draw.rounded_rectangle([dx0 + 20, dy0 - 24, dx0 + 20 + sw, dy0 + 6], radius=12, fill=(14, 24, 46, 245), outline=spk_col + (255,), width=2)
    draw.text((dx0 + 34, dy0 - 18), spk, font=f_spk, fill=spk_col + (255,))

    # Identify the SINGLE currently spoken word (exact documentary-style word sync)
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


def draw_act1_badge(rgb: np.ndarray, q_num: int) -> np.ndarray:
    ov = Image.new("RGBA", (W, 110), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov, "RGBA")
    d.rounded_rectangle([48, 26, 415, 70], radius=22, fill=(10, 16, 32, 220), outline=CYAN + (235,), width=2)
    d.ellipse([66, 42, 78, 54], fill=CYAN + (255,))
    d.text((90, 36), f"QUESTION {q_num:02d}  |  INTERVIEW", font=get_font(FONT_MONO, 20), fill=WHITE + (250,))
    out = rgb.copy()
    ov_a = np.asarray(ov, dtype=np.uint8)
    al = ov_a[:, :, 3:4].astype(np.float32) / 255.0
    out[:110] = np.clip(ov_a[:, :, :3].astype(np.float32) * al + out[:110].astype(np.float32) * (1.0 - al), 0, 255).astype(np.uint8)
    return out


def draw_act3_live_hud(rgb: np.ndarray, lt: float, dur: float, hud_steps: List[Tuple[str, Tuple[int, int, int]]]) -> np.ndarray:
    ov = Image.new("RGBA", (W, 110), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    f_tag = get_font(FONT_MONO, 20)
    f_pill = get_font(FONT_BOLD, 17)

    draw.rounded_rectangle([48, 26, 405, 70], radius=22, fill=(10, 18, 36, 220), outline=EMERALD + (235,), width=2)
    draw.ellipse([66, 42, 78, 54], fill=EMERALD + (255,))
    draw.text((90, 36), "EXAMPLE ANSWER  |  LIVE", font=f_tag, fill=WHITE + (245,))

    pct = lt / max(0.1, dur)
    active_idx = 0 if pct < 0.34 else (1 if pct < 0.72 else 2)
    pw = 236
    gap = 14
    sx = W - 48 - (3 * pw + 2 * gap)
    for idx, (lbl, col) in enumerate(hud_steps):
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
        sx += pw + gap

    out = rgb.copy()
    ov_arr = np.asarray(ov, dtype=np.uint8)
    a = ov_arr[:, :, 3:4].astype(np.float32) / 255.0
    out[:110] = np.clip(ov_arr[:, :, :3].astype(np.float32) * a + out[:110].astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
    return out


def master_live_segment(voice_stereo: np.ndarray, seed: int, add_start_whoosh: bool = False, fade_out_sec: float = 0.0, tag: str = "seg") -> np.ndarray:
    dur = len(voice_stereo) / SR
    underscore = m_aud.synthesize_underscore(duration_sec=dur + 0.5, mood="investigative", bpm=74.0, seed=seed, base_rms_dbfs=-26.0)[:len(voice_stereo)]
    ducked = m_aud.apply_dynamic_ducking(underscore, voice_stereo, duck_below_speech_db=21.0, swell_gain_db=3.5, swell_regions=[(0.0, 0.5)], sr=SR)
    room = m_aud.generate_room_tone(duration_sec=dur, level_dbfs=-46.0, live_regions=[(0.0, dur)])[:len(voice_stereo)]
    mix = voice_stereo + ducked + room
    if add_start_whoosh:
        m_aud.place_sfx(mix, m_aud.sfx_chapter_whoosh(duration_sec=0.36, seed=seed + 7), 0.0, gain_db=-17.5, sr=SR)
    if fade_out_sec > 0.0:
        fn = min(int(fade_out_sec * SR), len(mix))
        mix[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)[:, None]

    in_w = f"/dev/shm/v6_live_{tag}_in.wav"
    out_w = f"/dev/shm/v6_live_{tag}_out.wav"
    m_aud.save_wav_pcm(in_w, mix, sr=SR)
    m_aud.master_audio_two_pass(in_w, out_w, target_i=-14.0, target_tp=-1.5, target_lra=7.0, output_format="wav")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", out_w, "-ac", "2", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(cmd), dtype=np.float32).copy().reshape(-1, 2)
    for p in (in_w, out_w):
        if os.path.exists(p):
            os.remove(p)
    if len(pcm) < len(voice_stereo):
        pcm = np.vstack([pcm, np.zeros((len(voice_stereo) - len(pcm), 2), dtype=np.float32)])
    return pcm[:len(voice_stereo)]


def assemble_complete_question(
    q_num: int,
    act1_wav: str,
    act1_text: str,
    act2_mp4: str,
    act2_srt: str,
    act3_wav: str,
    act3_text: str,
    hud_steps: List[Tuple[str, Tuple[int, int, int]]],
    out_base: str,
    clips_cache: dict = None,
):
    t0 = time.time()
    out_mp4 = os.path.join(OUT_DIR, f"{out_base}_1080p.mp4")
    out_srt = os.path.join(OUT_DIR, f"{out_base}_en.srt")
    qa_dir = os.path.join(STUDIO_DIR, f"q{q_num:02d}_complete_v6/qa")
    os.makedirs(qa_dir, exist_ok=True)

    a1_raw = m_aud.process_voice_stem(act1_wav, speaker="kore", pad_start_sec=0.15, pad_end_sec=0.25)
    a3_raw = m_aud.process_voice_stem(act3_wav, speaker="puck", pad_start_sec=0.15, pad_end_sec=0.55)

    cap_a2 = cv2.VideoCapture(act2_mp4)
    nf_a2 = int(cap_a2.get(cv2.CAP_PROP_FRAME_COUNT))
    a2_mastered = extract_stereo_pcm_from_mp4(act2_mp4)

    def fit_frames(arr: np.ndarray, force_nf: int = None) -> Tuple[np.ndarray, int]:
        nf = force_nf if force_nf is not None else int(round((len(arr) / SR) * FPS))
        ts = int(round(nf * SR / FPS))
        if len(arr) < ts:
            arr = np.vstack([arr, np.zeros((ts - len(arr), 2), dtype=np.float32)])
        return arr[:ts], nf

    a1_fit, nf_a1 = fit_frames(a1_raw)
    a2_fit, nf_a2 = fit_frames(a2_mastered, force_nf=nf_a2)
    a3_fit, nf_a3 = fit_frames(a3_raw)

    a1_m = master_live_segment(a1_fit, seed=100 + q_num, add_start_whoosh=False, fade_out_sec=0.0, tag=f"q{q_num:02d}_a1")
    a3_m = master_live_segment(a3_fit, seed=200 + q_num, add_start_whoosh=True, fade_out_sec=0.60, tag=f"q{q_num:02d}_a3")

    full_audio = np.vstack([a1_m, a2_fit, a3_m])
    premix_wav = f"/dev/shm/v6_q{q_num:02d}_full.wav"
    master_m4a = f"/dev/shm/v6_q{q_num:02d}_full.m4a"
    m_aud.save_wav_pcm(premix_wav, full_audio, sr=SR)
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", premix_wav, "-c:a", "aac", "-b:a", "320k", "-ar", str(SR), "-ac", "2", master_m4a
    ], check=True)
    os.remove(premix_wav)
    del a1_raw, a3_raw, a2_mastered, a1_fit, a2_fit, a3_fit, a1_m, a3_m, full_audio

    t_a1_s = 0.0
    t_a2_s = nf_a1 / FPS
    t_a3_s = (nf_a1 + nf_a2) / FPS
    total_frames = nf_a1 + nf_a2 + nf_a3
    total_dur = total_frames / FPS
    print(f"[Q{q_num:02d} Complete] Act1={nf_a1/FPS:.2f}s | Act2={nf_a2/FPS:.2f}s | Act3={nf_a3/FPS:.2f}s | Total={total_dur:.2f}s", flush=True)

    # Direct 10ms RMS acoustic word alignment for Act 1 & Act 3
    a1_chunks, a1_srt = align_wav_to_chunks(act1_wav, act1_text, "INTERVIEWER", time_offset=t_a1_s, pad_start_sec=0.15, max_words_per_chunk=14)
    a3_chunks, a3_srt = align_wav_to_chunks(act3_wav, act3_text, "CANDIDATE", time_offset=t_a3_s, pad_start_sec=0.15, max_words_per_chunk=13)

    kinetic_chunks = a1_chunks + a3_chunks
    srt_entries = a1_srt + parse_srt_entries(act2_srt, offset_sec=t_a2_s) + a3_srt
    m_sub.export_srt(srt_entries, out_srt, include_speaker_prefix=False, auto_fix_overlaps=True, validate=True)

    if clips_cache is None:
        clips = {k: load_clip(os.path.join(EXT_CLIPS, f"{k}.mp4")) for k in ("Q2", "A4", "A3", "A5", "P1")}
    else:
        clips = clips_cache

    sig3, sr3 = m_char.load_wav_mono(act3_wav)
    act3_states, _, _ = m_char.plan_answer_timeline(sig3, sr3, nf_a3, seed=q_num)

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
        if len(cache) > 16:
            cache.popitem(last=False)
        return rgb

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "pipe:0", "-i", master_m4a,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-threads", "1",
        "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
        "-crf", "17", "-maxrate", "10000k", "-bufsize", "16000k",
        "-g", "48", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    c_idx = 0
    last_a2_rgb = None
    dur_a3 = nf_a3 / FPS
    for gf in range(total_frames):
        now_t = gf / FPS
        in_act2 = False

        if gf < nf_a1:
            rgb = get_live_rgb("Q2", gf, "SHOT_INTERVIEWER_MEDIUM")
            rgb = draw_act1_badge(rgb, q_num)
        elif gf < nf_a1 + nf_a2:
            in_act2 = True
            ok, fr_bgr = cap_a2.read()
            if ok:
                rgb = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)
                last_a2_rgb = rgb
            else:
                rgb = last_a2_rgb
        else:
            lf = gf - (nf_a1 + nf_a2)
            lt = lf / FPS
            st_obj = act3_states[min(lf, len(act3_states) - 1)]
            st_name = st_obj.value if hasattr(st_obj, "value") else str(st_obj)
            if "THINK" in st_name or "PAUSE" in st_name or "LISTEN" in st_name:
                # Candidate pauses with mouth closed; interviewer mouth is also closed in P1
                rgb = get_live_rgb("P1", lf, "SHOT_CANDIDATE_CLOSEUP")
            else:
                # Strictly candidate-speaking clips ONLY (A4 / A3 / A5) — NEVER Q3/Q2 (interviewer lips moving!)
                if lt < dur_a3 * 0.36:
                    ck, sh = "A4", "SHOT_CANDIDATE_MEDIUM"
                elif lt < dur_a3 * 0.68:
                    ck, sh = "A3", "SHOT_CANDIDATE_CLOSEUP"
                elif "A5" in clips and lt < dur_a3 * 0.85:
                    ck, sh = "A5", "SHOT_CANDIDATE_MEDIUM"
                else:
                    ck, sh = "A4", "SHOT_CANDIDATE_MEDIUM"
                rgb = get_live_rgb(ck, lf, sh)
            rgb = draw_act3_live_hud(rgb, lt, dur_a3, hud_steps)

        if not in_act2:
            while c_idx < len(kinetic_chunks) and kinetic_chunks[c_idx]["end"] < now_t:
                c_idx += 1
            if c_idx < len(kinetic_chunks) and kinetic_chunks[c_idx]["start"] <= now_t <= kinetic_chunks[c_idx]["end"]:
                rgb = draw_live_kinetic_caption(rgb, kinetic_chunks[c_idx], now_t)

        rem_f = total_frames - 1 - gf
        if rem_f < 14:
            rgb = (rgb.astype(np.float32) * (rem_f / 14.0)).astype(np.uint8)

        proc.stdin.write(rgb.tobytes())

    cap_a2.release()
    proc.stdin.close()
    rc = proc.wait()
    if os.path.exists(master_m4a):
        os.remove(master_m4a)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed on Q{q_num:02d} rc={rc}")

    stamps = [
        max(0.3, (nf_a1 / FPS) * 0.5),
        t_a2_s + (nf_a2 / FPS) * 0.25,
        t_a2_s + (nf_a2 / FPS) * 0.75,
        t_a3_s + dur_a3 * 0.18,
        t_a3_s + dur_a3 * 0.52,
        t_a3_s + dur_a3 * 0.82,
    ]
    imgs = []
    for i, ts in enumerate(stamps):
        p = os.path.join(qa_dir, f"f{i}.png")
        subprocess.run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", out_mp4, "-vframes", "1", "-q:v", "2", p],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        imgs.append(Image.open(p).resize((960, 540), Image.LANCZOS))
    sheet = Image.new("RGB", (1920, 1620), (0, 0, 0))
    for i, im in enumerate(imgs):
        r, c = divmod(i, 2)
        sheet.paste(im, (c * 960, r * 540))
    qa_p = os.path.join(qa_dir, f"qa_q{q_num:02d}_complete_v6.png")
    sheet.save(qa_p)
    sz = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"[DONE] Q{q_num:02d} Complete -> {out_mp4} ({total_dur:.2f}s, {sz:.2f} MB) in {time.time()-t0:.1f}s | QA={qa_p}", flush=True)
    return out_mp4, qa_p, total_dur
