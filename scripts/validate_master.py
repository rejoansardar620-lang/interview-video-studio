#!/usr/bin/env python3
"""
AGENT 08 — Automated QA & Technical Validation Suite (V3.0)
Validates rendered master MP4s against Netflix/YouTube documentary broadcast standards.

Usage:
    python3 validate_master.py --video <mp4> [--clean <mp4>] [--srt <srt>] [--out-json <json>] [--strict]
"""

import argparse
import datetime
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_fraction(frac_str: str) -> float:
    if not frac_str or frac_str == "0/0":
        return 0.0
    if "/" in frac_str:
        num, den = frac_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f != 0 else 0.0
    return float(frac_str)


def run_ffprobe(video_path: str) -> Dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json",
        video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def check_moov_before_mdat(mp4_path: str) -> Dict[str, Any]:
    """
    Pure-Python top-level MP4 box scanner (O(1) RAM).
    Verifies whether 'moov' atom appears before 'mdat' (+faststart).
    """
    atoms: List[Tuple[str, int, int]] = []
    file_size = os.path.getsize(mp4_path)
    pos = 0
    with open(mp4_path, "rb") as f:
        while pos + 8 <= file_size:
            f.seek(pos)
            header = f.read(8)
            if len(header) < 8:
                break
            size, box_type = struct.unpack(">I4s", header)
            box_name = box_type.decode("ascii", errors="replace")
            header_len = 8
            if size == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    break
                size = struct.unpack(">Q", ext)[0]
                header_len = 16
            elif size == 0:
                size = file_size - pos
            if size < header_len:
                break
            atoms.append((box_name, pos, size))
            pos += size

    moov_offset = next((offset for name, offset, _ in atoms if name == "moov"), None)
    mdat_offset = next((offset for name, offset, _ in atoms if name == "mdat"), None)
    faststart = (
        moov_offset is not None
        and mdat_offset is not None
        and moov_offset < mdat_offset
    )
    return {
        "faststart": faststart,
        "moov_offset": moov_offset,
        "mdat_offset": mdat_offset,
        "top_level_atoms": [name for name, _, _ in atoms],
    }


def run_loudnorm_measure(video_path: str) -> Dict[str, Any]:
    """
    Full-file EBU R128 / ITU-R BS.1770-4 loudness measurement via ffmpeg loudnorm.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", video_path,
        "-vn",
        "-af", "loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    stderr = res.stderr

    # Extract the last JSON object printed by loudnorm
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.DOTALL)
    if not matches:
        return {
            "error": "Failed to parse loudnorm JSON output",
            "stderr_tail": stderr[-500:],
        }
    data = json.loads(matches[-1])
    parsed = {}
    for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        v = data.get(k)
        try:
            parsed[k] = float(v)
        except (TypeError, ValueError):
            parsed[k] = None
    parsed["normalization_type"] = data.get("normalization_type")
    return parsed


def run_signal_detectors(
    video_path: str,
    duration_sec: float,
    black_min_sec: float = 1.5,
    freeze_min_sec: float = 3.0,
    silence_min_sec: float = 2.5,
) -> Dict[str, List[Dict[str, float]]]:
    """
    Single-pass FFmpeg scan for blackdetect, freezedetect, and silencedetect.
    Keeps RAM minimal and halves CPU decode overhead on 2-core machines.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", video_path,
        "-vf", f"blackdetect=d={black_min_sec}:pix_th=0.10,freezedetect=n=-60dB:d={freeze_min_sec}",
        "-af", f"silencedetect=n=-50dB:d={silence_min_sec}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    stderr = res.stderr

    black_events: List[Dict[str, float]] = []
    for m in re.finditer(
        r"black_start:([\d\.]+)\s+black_end:([\d\.]+)\s+black_duration:([\d\.]+)",
        stderr,
    ):
        black_events.append({
            "start": round(float(m.group(1)), 3),
            "end": round(float(m.group(2)), 3),
            "duration": round(float(m.group(3)), 3),
        })

    freeze_events: List[Dict[str, float]] = []
    cur_freeze_start: Optional[float] = None
    for line in stderr.splitlines():
        ms = re.search(r"freeze_start:\s*([\d\.]+)", line)
        if ms:
            cur_freeze_start = float(ms.group(1))
        me = re.search(r"freeze_end:\s*([\d\.]+)", line)
        md = re.search(r"freeze_duration:\s*([\d\.]+)", line)
        if me:
            f_end = float(me.group(1))
            f_dur = float(md.group(1)) if md else (
                f_end - cur_freeze_start if cur_freeze_start is not None else 0.0
            )
            f_start = cur_freeze_start if cur_freeze_start is not None else max(0.0, f_end - f_dur)
            freeze_events.append({
                "start": round(f_start, 3),
                "end": round(f_end, 3),
                "duration": round(f_dur, 3),
            })
            cur_freeze_start = None
        elif md and cur_freeze_start is not None and "freeze_end" not in line:
            # Some FFmpeg builds emit freeze_duration on a separate line after freeze_end
            pass
    if cur_freeze_start is not None and duration_sec > cur_freeze_start:
        dur = duration_sec - cur_freeze_start
        if dur >= freeze_min_sec:
            freeze_events.append({
                "start": round(cur_freeze_start, 3),
                "end": round(duration_sec, 3),
                "duration": round(dur, 3),
            })

    silence_events: List[Dict[str, float]] = []
    cur_sil_start: Optional[float] = None
    for line in stderr.splitlines():
        ms = re.search(r"silence_start:\s*([\-\d\.]+)", line)
        if ms:
            cur_sil_start = max(0.0, float(ms.group(1)))
        me = re.search(r"silence_end:\s*([\d\.]+)\s*\|\s*silence_duration:\s*([\d\.]+)", line)
        if me:
            s_end = float(me.group(1))
            s_dur = float(me.group(2))
            s_start = cur_sil_start if cur_sil_start is not None else max(0.0, s_end - s_dur)
            silence_events.append({
                "start": round(s_start, 3),
                "end": round(s_end, 3),
                "duration": round(s_dur, 3),
            })
            cur_sil_start = None
    if cur_sil_start is not None and duration_sec > cur_sil_start:
        dur = duration_sec - cur_sil_start
        if dur >= silence_min_sec:
            silence_events.append({
                "start": round(cur_sil_start, 3),
                "end": round(duration_sec, 3),
                "duration": round(dur, 3),
            })

    return {
        "black": black_events,
        "freeze": freeze_events,
        "silence": silence_events,
    }


def _srt_ts_to_sec(ts: str) -> float:
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def validate_srt(srt_path: str, video_duration: float) -> Dict[str, Any]:
    """
    Validates .srt file for UTF-8 cleanliness, monotonic non-overlapping timestamps,
    max 2 lines per cue, and coverage matching video duration.
    """
    issues: List[str] = []
    try:
        raw_bytes = Path(srt_path).read_bytes()
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return {
            "status": "FAIL",
            "target": "UTF-8 clean, monotonic non-overlapping, <=2 lines/cue, full coverage",
            "actual": f"UTF-8 decode error: {exc}",
            "details": {"utf8_clean": False, "error": str(exc)},
        }

    utf8_clean = "\ufffd" not in text
    if not utf8_clean:
        issues.append("Contains UTF-8 replacement character (U+FFFD)")

    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", text.strip()) if b.strip()]
    ts_re = re.compile(r"^(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})$")

    cue_count = 0
    overlaps: List[Dict[str, Any]] = []
    non_monotonic: List[Dict[str, Any]] = []
    line_violations: List[Dict[str, Any]] = []
    malformed_blocks: List[int] = []

    prev_start = -1.0
    prev_end = -1.0
    first_start: Optional[float] = None
    last_end: float = 0.0
    covered_sec = 0.0

    for idx, blk in enumerate(blocks, start=1):
        lines = blk.splitlines()
        if len(lines) < 3:
            malformed_blocks.append(idx)
            continue
        m = ts_re.match(lines[1].strip())
        if not m:
            malformed_blocks.append(idx)
            continue
        start = _srt_ts_to_sec(m.group(1))
        end = _srt_ts_to_sec(m.group(2))
        cue_lines = [ln for ln in lines[2:] if ln.strip()]
        cue_count += 1

        if first_start is None:
            first_start = start
        last_end = max(last_end, end)
        covered_sec += max(0.0, end - start)

        if end <= start:
            non_monotonic.append({"cue": idx, "start": start, "end": end, "reason": "end <= start"})
        if prev_start >= 0 and start < prev_start:
            non_monotonic.append({"cue": idx, "start": start, "prev_start": prev_start, "reason": "start < prev_start"})
        if prev_end >= 0 and start < prev_end - 0.001:
            overlaps.append({"cue": idx, "prev_end": round(prev_end, 3), "start": round(start, 3)})
        if len(cue_lines) > 2:
            line_violations.append({"cue": idx, "line_count": len(cue_lines)})

        prev_start = start
        prev_end = end

    exceeds_duration = last_end > (video_duration + 0.5) if video_duration > 0 else False
    coverage_ratio = round(covered_sec / video_duration, 3) if video_duration > 0 else 0.0

    if cue_count == 0:
        issues.append("No valid cues parsed")
    if malformed_blocks:
        issues.append(f"{len(malformed_blocks)} malformed cue blocks")
    if non_monotonic:
        issues.append(f"{len(non_monotonic)} non-monotonic timestamps")
    if overlaps:
        issues.append(f"{len(overlaps)} overlapping cues")
    if line_violations:
        issues.append(f"{len(line_violations)} cues exceed 2 lines")
    if exceeds_duration:
        issues.append(f"Last cue ({last_end:.2f}s) exceeds video duration ({video_duration:.2f}s)")

    status = "PASS"
    if not utf8_clean or cue_count == 0 or malformed_blocks or non_monotonic or overlaps or line_violations or exceeds_duration:
        status = "FAIL"
    elif video_duration > 0 and last_end < video_duration * 0.80:
        status = "WARN"
        issues.append(f"Subtitle span ends early ({last_end:.2f}s vs {video_duration:.2f}s)")

    return {
        "status": status,
        "target": "UTF-8 clean, monotonic non-overlapping, <=2 lines/cue, span matching duration",
        "actual": f"{cue_count} cues, span {first_start or 0:.2f}s..{last_end:.2f}s ({coverage_ratio*100:.1f}% active)",
        "details": {
            "utf8_clean": utf8_clean,
            "cue_count": cue_count,
            "first_start_sec": round(first_start, 3) if first_start is not None else None,
            "last_end_sec": round(last_end, 3),
            "coverage_ratio": coverage_ratio,
            "malformed_blocks": malformed_blocks[:20],
            "non_monotonic": non_monotonic[:20],
            "overlaps": overlaps[:20],
            "line_violations": line_violations[:20],
            "issues": issues,
        },
    }


def validate_clean_parity(
    sub_vstream: Dict[str, Any],
    sub_duration: float,
    clean_path: str,
) -> Dict[str, Any]:
    clean_probe = run_ffprobe(clean_path)
    clean_v = next((s for s in clean_probe.get("streams", []) if s.get("codec_type") == "video"), None)
    if not clean_v:
        return {
            "status": "FAIL",
            "target": "Exact frame count & duration match with subtitled master",
            "actual": "No video stream found in clean master",
            "details": {},
        }

    sub_frames = int(sub_vstream.get("nb_frames", 0) or 0)
    clean_frames = int(clean_v.get("nb_frames", 0) or 0)
    clean_dur = float(clean_probe.get("format", {}).get("duration", clean_v.get("duration", 0)) or 0)
    dur_diff = abs(sub_duration - clean_dur)
    frame_diff = abs(sub_frames - clean_frames)

    res_match = (
        sub_vstream.get("width") == clean_v.get("width")
        and sub_vstream.get("height") == clean_v.get("height")
    )
    exact_match = (frame_diff == 0) and (dur_diff <= 0.05) and res_match

    return {
        "status": "PASS" if exact_match else "FAIL",
        "target": "Exact frame count match (diff=0), duration diff <=0.05s, identical resolution",
        "actual": f"sub={sub_frames}f/{sub_duration:.3f}s vs clean={clean_frames}f/{clean_dur:.3f}s (diff={frame_diff}f, {dur_diff:.3f}s)",
        "details": {
            "subtitled_frames": sub_frames,
            "clean_frames": clean_frames,
            "frame_diff": frame_diff,
            "subtitled_duration_sec": round(sub_duration, 3),
            "clean_duration_sec": round(clean_dur, 3),
            "duration_diff_sec": round(dur_diff, 4),
            "resolution_match": res_match,
        },
    }


# ---------------------------------------------------------------------------
# Main Validation Pipeline
# ---------------------------------------------------------------------------

def validate_master(
    video_path: str,
    clean_path: Optional[str] = None,
    srt_path: Optional[str] = None,
) -> Dict[str, Any]:
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    probe = run_ffprobe(video_path)
    fmt = probe.get("format", {})
    streams = probe.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if not vstream:
        raise RuntimeError(f"No video stream found in {video_path}")

    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))
    r_fps = parse_fraction(vstream.get("r_frame_rate", "0/0"))
    avg_fps = parse_fraction(vstream.get("avg_frame_rate", "0/0"))
    v_codec = vstream.get("codec_name", "")
    v_profile = vstream.get("profile", "")
    pix_fmt = vstream.get("pix_fmt", "")
    v_level = vstream.get("level")
    color_primaries = vstream.get("color_primaries", "unknown")
    color_trc = vstream.get("color_transfer", "unknown")
    color_space = vstream.get("color_space", "unknown")
    v_bitrate = int(vstream.get("bit_rate", 0) or 0)
    duration_sec = float(fmt.get("duration", vstream.get("duration", 0)) or 0)
    nb_frames = int(vstream.get("nb_frames", 0) or 0)
    file_size_bytes = int(fmt.get("size", os.path.getsize(video_path)) or 0)
    overall_bitrate = int(fmt.get("bit_rate", 0) or 0)

    a_codec = astream.get("codec_name", "") if astream else ""
    a_channels = int(astream.get("channels", 0) or 0) if astream else 0
    a_layout = astream.get("channel_layout", "") if astream else ""
    a_sr = int(astream.get("sample_rate", 0) or 0) if astream else 0
    a_bitrate = int(astream.get("bit_rate", 0) or 0) if astream else 0

    # Fallback video bitrate estimate if container omits per-stream bit_rate
    if v_bitrate == 0 and duration_sec > 0:
        v_bitrate = max(0, int((file_size_bytes * 8) / duration_sec) - a_bitrate)

    v_bitrate_kbps = round(v_bitrate / 1000.0, 2)
    v_bitrate_mbps = round(v_bitrate / 1_000_000.0, 3)
    a_bitrate_kbps = round(a_bitrate / 1000.0, 2)

    # 1. Faststart / moov atom check
    moov_info = check_moov_before_mdat(video_path)

    # 2. Full-file loudnorm measurement
    loudnorm = run_loudnorm_measure(video_path)

    # 3. Single-pass blackdetect, freezedetect, silencedetect
    signals = run_signal_detectors(
        video_path,
        duration_sec=duration_sec,
        black_min_sec=1.5,
        freeze_min_sec=3.0,
        silence_min_sec=2.5,
    )

    # -----------------------------------------------------------------------
    # Evaluate Gates
    # -----------------------------------------------------------------------
    gates: Dict[str, Dict[str, Any]] = {}

    # Gate: Resolution
    gates["video_resolution"] = {
        "status": "PASS" if (width == 1920 and height == 1080) else "FAIL",
        "target": "1920x1080",
        "actual": f"{width}x{height}",
        "details": {"width": width, "height": height},
    }

    # Gate: Frame rate
    fps_ok = abs(r_fps - 24.0) <= 0.05 and abs(avg_fps - 24.0) <= 0.10
    gates["video_fps"] = {
        "status": "PASS" if fps_ok else "FAIL",
        "target": "24.0 fps",
        "actual": f"r_fps={r_fps:.3f}, avg_fps={avg_fps:.3f}",
        "details": {
            "r_frame_rate": vstream.get("r_frame_rate"),
            "avg_frame_rate": vstream.get("avg_frame_rate"),
            "r_fps": round(r_fps, 4),
            "avg_fps": round(avg_fps, 4),
        },
    }

    # Gate: Video codec / profile / pix_fmt
    codec_ok = (v_codec == "h264") and (v_profile == "High") and (pix_fmt == "yuv420p")
    gates["video_codec_profile"] = {
        "status": "PASS" if codec_ok else "FAIL",
        "target": "h264 High, yuv420p",
        "actual": f"{v_codec} {v_profile} (level {v_level}), {pix_fmt}",
        "details": {
            "codec": v_codec,
            "profile": v_profile,
            "level": v_level,
            "pix_fmt": pix_fmt,
        },
    }

    # Gate: BT.709 color metadata
    bt709_ok = (
        color_primaries == "bt709"
        and color_trc == "bt709"
        and color_space == "bt709"
    )
    gates["video_color_bt709"] = {
        "status": "PASS" if bt709_ok else "WARN",
        "target": "bt709 / bt709 / bt709",
        "actual": f"{color_primaries} / {color_trc} / {color_space}",
        "details": {
            "color_primaries": color_primaries,
            "color_transfer": color_trc,
            "color_space": color_space,
        },
    }

    # Gate: Video bitrate (8-12 Mbps target; 5-8 or 12-16 Mbps WARN; <5 Mbps or >16 Mbps FAIL)
    if 8.0 <= v_bitrate_mbps <= 12.0:
        br_status = "PASS"
    elif (5.0 <= v_bitrate_mbps < 8.0) or (12.0 < v_bitrate_mbps <= 16.0):
        br_status = "WARN"
    else:
        br_status = "FAIL"
    gates["video_bitrate"] = {
        "status": br_status,
        "target": "8.0 - 12.0 Mbps (8000 - 12000 kbps)",
        "actual": f"{v_bitrate_mbps:.3f} Mbps ({v_bitrate_kbps:.1f} kbps)",
        "details": {
            "video_bitrate_bps": v_bitrate,
            "video_bitrate_kbps": v_bitrate_kbps,
            "video_bitrate_mbps": v_bitrate_mbps,
            "overall_bitrate_kbps": round(overall_bitrate / 1000.0, 2),
        },
    }

    # Gate: Audio stream
    audio_ok = (
        astream is not None
        and a_codec == "aac"
        and a_channels == 2
        and a_sr == 48000
        and a_bitrate >= 300_000
    )
    gates["audio_stream"] = {
        "status": "PASS" if audio_ok else "FAIL",
        "target": "aac, stereo (2ch), 48000 Hz, >=300 kbps",
        "actual": f"{a_codec}, {a_channels}ch ({a_layout}), {a_sr} Hz, {a_bitrate_kbps:.1f} kbps" if astream else "missing",
        "details": {
            "codec": a_codec,
            "channels": a_channels,
            "channel_layout": a_layout,
            "sample_rate_hz": a_sr,
            "bitrate_bps": a_bitrate,
            "bitrate_kbps": a_bitrate_kbps,
        },
    }

    # Gate: +faststart moov atom placement
    gates["moov_faststart"] = {
        "status": "PASS" if moov_info["faststart"] else "FAIL",
        "target": "moov atom before mdat (+faststart)",
        "actual": (
            f"moov@{moov_info['moov_offset']} < mdat@{moov_info['mdat_offset']}"
            if moov_info["faststart"]
            else f"moov@{moov_info['moov_offset']} >= mdat@{moov_info['mdat_offset']}"
        ),
        "details": moov_info,
    }

    # Gate: Loudness (-14.0 +/- 1.0 LUFS, True Peak <= -1.0 dBTP)
    inp_i = loudnorm.get("input_i")
    inp_tp = loudnorm.get("input_tp")
    inp_lra = loudnorm.get("input_lra")
    if inp_i is None or inp_tp is None:
        loud_status = "FAIL"
        loud_actual = loudnorm.get("error", "measurement unavailable")
    else:
        i_ok = -15.0 <= inp_i <= -13.0
        tp_ok = inp_tp <= -1.0
        loud_status = "PASS" if (i_ok and tp_ok) else "FAIL"
        loud_actual = f"I={inp_i:.2f} LUFS, TP={inp_tp:.2f} dBTP, LRA={inp_lra} LU"
    gates["audio_loudness"] = {
        "status": loud_status,
        "target": "Integrated -14.0 +/- 1.0 LUFS, True Peak <= -1.0 dBTP",
        "actual": loud_actual,
        "details": loudnorm,
    }

    # Gate: Blackdetect (> 1.5s)
    black_list = signals["black"]
    gates["blackdetect"] = {
        "status": "PASS" if len(black_list) == 0 else "FAIL",
        "target": "0 unintended black segments > 1.5s",
        "actual": f"{len(black_list)} segments detected",
        "details": {"threshold_sec": 1.5, "segments": black_list},
    }

    # Gate: Freezedetect (> 3.0s)
    freeze_list = signals["freeze"]
    gates["freezedetect"] = {
        "status": "PASS" if len(freeze_list) == 0 else "FAIL",
        "target": "0 frozen segments > 3.0s",
        "actual": f"{len(freeze_list)} segments detected (total {sum(x['duration'] for x in freeze_list):.2f}s)",
        "details": {"threshold_sec": 3.0, "segments": freeze_list},
    }

    # Gate: Silencedetect (> 2.5s)
    silence_list = signals["silence"]
    gates["silencedetect"] = {
        "status": "PASS" if len(silence_list) == 0 else "FAIL",
        "target": "0 dead silence segments > 2.5s (<-50dB)",
        "actual": f"{len(silence_list)} segments detected (total {sum(x['duration'] for x in silence_list):.2f}s)",
        "details": {"threshold_sec": 2.5, "noise_db": -50, "segments": silence_list},
    }

    # Gate: SRT validation (optional)
    if srt_path:
        if os.path.isfile(srt_path):
            gates["srt_validation"] = validate_srt(srt_path, duration_sec)
        else:
            gates["srt_validation"] = {
                "status": "FAIL",
                "target": "Valid UTF-8 SRT file",
                "actual": f"File not found: {srt_path}",
                "details": {},
            }
    else:
        gates["srt_validation"] = {
            "status": "SKIPPED",
            "target": "UTF-8 clean, monotonic non-overlapping, <=2 lines/cue",
            "actual": "No --srt provided",
            "details": {},
        }

    # Gate: Clean vs Subtitled master parity (optional)
    if clean_path:
        if os.path.isfile(clean_path):
            gates["clean_subtitled_parity"] = validate_clean_parity(vstream, duration_sec, clean_path)
        else:
            gates["clean_subtitled_parity"] = {
                "status": "FAIL",
                "target": "Exact frame count & duration match",
                "actual": f"File not found: {clean_path}",
                "details": {},
            }
    else:
        gates["clean_subtitled_parity"] = {
            "status": "SKIPPED",
            "target": "Exact frame count & duration match",
            "actual": "No --clean provided",
            "details": {},
        }

    # Overall summary
    pass_gates = [k for k, g in gates.items() if g["status"] == "PASS"]
    warn_gates = [k for k, g in gates.items() if g["status"] == "WARN"]
    fail_gates = [k for k, g in gates.items() if g["status"] == "FAIL"]
    skip_gates = [k for k, g in gates.items() if g["status"] == "SKIPPED"]

    if fail_gates:
        overall = "FAIL"
    elif warn_gates:
        overall = "WARN"
    else:
        overall = "PASS"

    report = {
        "schema_version": "FINAL_RENDER_VALIDATION_V3.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "inputs": {
            "video": os.path.abspath(video_path),
            "clean": os.path.abspath(clean_path) if clean_path else None,
            "srt": os.path.abspath(srt_path) if srt_path else None,
        },
        "overall_status": overall,
        "summary": {
            "pass_count": len(pass_gates),
            "warn_count": len(warn_gates),
            "fail_count": len(fail_gates),
            "skipped_count": len(skip_gates),
            "passed_gates": pass_gates,
            "warned_gates": warn_gates,
            "failed_gates": fail_gates,
        },
        "metrics": {
            "width": width,
            "height": height,
            "r_fps": round(r_fps, 4),
            "avg_fps": round(avg_fps, 4),
            "video_codec": v_codec,
            "video_profile": v_profile,
            "video_level": v_level,
            "pix_fmt": pix_fmt,
            "color_primaries": color_primaries,
            "color_transfer": color_trc,
            "color_space": color_space,
            "video_bitrate_kbps": v_bitrate_kbps,
            "video_bitrate_mbps": v_bitrate_mbps,
            "overall_bitrate_kbps": round(overall_bitrate / 1000.0, 2),
            "audio_codec": a_codec,
            "audio_channels": a_channels,
            "audio_sample_rate_hz": a_sr,
            "audio_bitrate_kbps": a_bitrate_kbps,
            "duration_sec": round(duration_sec, 3),
            "nb_frames": nb_frames,
            "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
            "moov_before_mdat": moov_info["faststart"],
            "integrated_lufs": inp_i,
            "true_peak_dbtp": inp_tp,
            "lra_lu": inp_lra,
            "black_segments_count": len(black_list),
            "freeze_segments_count": len(freeze_list),
            "silence_segments_count": len(silence_list),
        },
        "gates": gates,
    }
    return report


def print_summary(report: Dict[str, Any]) -> None:
    print(f"\n=== MASTER VALIDATION REPORT [{report['overall_status']}] ===")
    print(f"Video: {report['inputs']['video']}")
    m = report["metrics"]
    print(
        f"Specs: {m['width']}x{m['height']} @ {m['r_fps']}fps | {m['video_codec']} {m['video_profile']} {m['pix_fmt']} | "
        f"{m['video_bitrate_kbps']} kbps | Audio: {m['audio_codec']} {m['audio_channels']}ch {m['audio_sample_rate_hz']}Hz "
        f"{m['audio_bitrate_kbps']} kbps | {m['duration_sec']}s ({m['file_size_mb']} MB)"
    )
    print(
        f"Loudness: {m['integrated_lufs']} LUFS | TP: {m['true_peak_dbtp']} dBTP | LRA: {m['lra_lu']} LU | "
        f"Faststart: {m['moov_before_mdat']}"
    )
    print(
        f"Signals: black={m['black_segments_count']}, freeze={m['freeze_segments_count']}, silence={m['silence_segments_count']}"
    )
    print("-" * 76)
    for name, g in report["gates"].items():
        print(f"  [{g['status']:7s}] {name:24s} | {g['actual']}")
    print("-" * 76)
    s = report["summary"]
    print(f"Totals: PASS={s['pass_count']} WARN={s['warn_count']} FAIL={s['fail_count']} SKIPPED={s['skipped_count']}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="V3.0 Master Video QA & Technical Validation Suite")
    parser.add_argument("--video", required=True, help="Path to master MP4 to validate")
    parser.add_argument("--clean", default=None, help="Optional path to clean (unsubtitled) master MP4 for parity check")
    parser.add_argument("--srt", default=None, help="Optional path to .srt subtitle file to validate")
    parser.add_argument("--out-json", default=None, help="Optional path to write JSON validation report")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if overall_status is FAIL")
    args = parser.parse_args()

    report = validate_master(args.video, clean_path=args.clean, srt_path=args.srt)
    print_summary(report)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report -> {out_p}")

    if args.strict and report["overall_status"] == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
