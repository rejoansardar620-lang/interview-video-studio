"""
character_director.py — V3 Studio Character Animation & Realism Director (AGENT 03)

Fixes BUG-016 (excessive static presentation) and enforces zero frame-shake / zero ghosting:
- Routes ONLY verified steady, artifact-free source clips from ext_clips/:
    * Candidate speaking: A4 (wide, primary), A3 (medium close-up), A5 (tight emphasis)
    * Candidate thinking/listening pause: P1 (mouth-closed close-up)
    * Interviewer speaking / Act 4 feed: Q2 (steady interviewer)
    * Interviewer reaction cutaway: Q3 (steadiest listening/nodding clip)
  Strictly excludes Q1 (pan/cut jump, max_step=5.74, loop_jump=33.86),
  A1/A2 (high loop jumps >7.0), and intro.mp4 (multi-shot intro).
- Zero-copy ping-pong indexing eliminates loop boundary jumps without doubling RAM.
- Audio RMS envelope with two-pass dwell hysteresis (>= 0.45s minimum dwell) switches
  cleanly between speaking and mouth-closed thinking states with zero rapid flickering.
- Injects organic interviewer listening reaction cutaways (Q3, 1.8–2.2s) mid-answer
  on longer answers (>= 12s) so the exchange feels genuinely two-sided.
- Strict hard editorial cuts only: NEVER alpha-blends mismatched head poses (zero ghosting).
"""

from __future__ import annotations

import dataclasses
import enum
import os
import wave
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# Verified steady clip registry (measured on 1280x720 @ 24fps ext_clips/)
VERIFIED_CLIPS: Dict[str, Dict[str, object]] = {
    "A4": {
        "filename": "A4.mp4",
        "role": "candidate_speak_wide",
        "frames": 123,
        "mean_diff": 0.563,
        "max_step": 1.425,
        "loop_jump": 3.488,
        "zoom": 1.00,
        "bias_x": 0.50,
        "bias_y": 0.50,
    },
    "A3": {
        "filename": "A3.mp4",
        "role": "candidate_speak_cu",
        "frames": 79,
        "mean_diff": 0.674,
        "max_step": 1.998,
        "loop_jump": 3.779,
        "zoom": 1.07,
        "bias_x": 0.34,
        "bias_y": 0.25,
    },
    "A5": {
        "filename": "A5.mp4",
        "role": "candidate_speak_alt",
        "frames": 44,
        "mean_diff": 0.501,
        "max_step": 1.302,
        "loop_jump": 2.787,
        "zoom": 1.05,
        "bias_x": 0.36,
        "bias_y": 0.26,
    },
    "P1": {
        "filename": "P1.mp4",
        "role": "candidate_pause_cu",
        "frames": 42,
        "mean_diff": 0.643,
        "max_step": 1.817,
        "loop_jump": 4.203,
        "zoom": 1.06,
        "bias_x": 0.35,
        "bias_y": 0.25,
    },
    "Q2": {
        "filename": "Q2.mp4",
        "role": "interviewer_speak",
        "frames": 82,
        "mean_diff": 0.654,
        "max_step": 1.526,
        "loop_jump": 4.498,
        "zoom": 1.00,
        "bias_x": 0.50,
        "bias_y": 0.50,
    },
    "Q3": {
        "filename": "Q3.mp4",
        "role": "interviewer_reaction",
        "frames": 64,
        "mean_diff": 0.453,
        "max_step": 1.185,
        "loop_jump": 4.034,
        "zoom": 1.08,
        "bias_x": 0.72,
        "bias_y": 0.26,
    },
}

EXCLUDED_CLIPS: Dict[str, str] = {
    "Q1": "Internal camera pan/cut jump (max_step=5.738 @f32, loop_jump=33.857)",
    "A1": "High head-pose drift across loop boundary (loop_jump=7.035)",
    "A2": "High head-pose drift across loop boundary (loop_jump=7.352, max_step=2.008)",
    "intro": "Multi-shot walk-in sequence (max_step=15.387, loop_jump=45.924)",
}


class ShotState(str, enum.Enum):
    SPEAK_WIDE = "SPEAK_WIDE"       # A4 — primary wide two-shot talking
    SPEAK_CU = "SPEAK_CU"           # A3 — 1.07x candidate-biased tripod close-up
    SPEAK_ALT = "SPEAK_ALT"         # A5 — 1.05x alternate emphasis talking
    THINK_PAUSE = "THINK_PAUSE"     # P1 — 1.06x mouth-closed thinking/listening close-up
    REACTION_Q3 = "REACTION_Q3"     # Q3 — 1.08x right-biased interviewer listening cutaway
    INTERVIEWER_Q2 = "INTERVIEWER_Q2"  # Q2 — steady interviewer feed (Act 1 / Act 4)


STATE_TO_CLIP: Dict[ShotState, str] = {
    ShotState.SPEAK_WIDE: "A4",
    ShotState.SPEAK_CU: "A3",
    ShotState.SPEAK_ALT: "A5",
    ShotState.THINK_PAUSE: "P1",
    ShotState.REACTION_Q3: "Q3",
    ShotState.INTERVIEWER_Q2: "Q2",
}


@dataclasses.dataclass(frozen=True)
class DirectorConfig:
    fps: int = 24
    width: int = 1280
    height: int = 720
    # Speech activity detection (RMS envelope)
    rms_threshold: float = 0.016
    adaptive_floor_mult: float = 2.2       # raise threshold if ambient floor is elevated
    min_pause_s: float = 0.50              # >= 0.45s minimum dwell for mouth-closed pause
    min_speak_s: float = 0.45              # >= 0.45s minimum dwell for speaking
    # Organic interviewer reaction cutaway (Q3)
    enable_reactions: bool = True
    reaction_min_answer_s: float = 12.0    # only inject cutaways on answers >= 12s
    reaction_duration_s: float = 2.0       # target 1.8–2.2s reaction shot
    reaction_min_lead_in_s: float = 4.0    # never cut away in opening 4s
    reaction_min_tail_s: float = 3.5       # never cut away in final 3.5s
    reaction_min_spacing_s: float = 10.0   # minimum gap between reaction cutaways
    reaction_max_count: int = 2            # max 2 reaction cutaways per answer
    # Multi-angle speaking variety (A4 -> A3 -> A5) on long continuous speaking
    enable_angle_variety: bool = True
    angle_switch_after_s: float = 7.0      # switch speaking angle on pause or long run


@dataclasses.dataclass(frozen=True)
class TimelineSegment:
    state: ShotState
    clip_id: str
    start_frame: int
    end_frame: int  # exclusive
    fps: int

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def start_s(self) -> float:
        return self.start_frame / self.fps

    @property
    def end_s(self) -> float:
        return self.end_frame / self.fps

    @property
    def duration_s(self) -> float:
        return self.num_frames / self.fps


def ping_pong_index(step: int, length: int) -> int:
    """Zero-copy ping-pong index mapper. Guarantees 0 <= idx < length and seam jump <= 1 frame."""
    if length <= 1:
        return 0
    period = 2 * length - 2
    m = step % period
    return m if m < length else period - m


def load_wav_mono(wav_path: str) -> Tuple[np.ndarray, int]:
    """Load a PCM WAV file as float32 mono in [-1.0, 1.0]. Low-memory, stdlib only."""
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes in {wav_path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def compute_frame_rms(sig_mono: np.ndarray, sr: int, n_frames: int, fps: int = 24) -> np.ndarray:
    """Compute per-video-frame RMS envelope for arbitrary sample rate."""
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    win = max(1, int(round(sr / float(fps))))
    rms = np.zeros(n_frames, dtype=np.float32)
    n_samples = len(sig_mono)
    for i in range(n_frames):
        s0 = i * win
        s1 = min(n_samples, (i + 1) * win)
        if s1 > s0:
            seg = sig_mono[s0:s1]
            rms[i] = float(np.sqrt(np.mean(seg * seg)))
    return rms


def detect_speech_mask(
    sig_mono: np.ndarray,
    sr: int,
    n_frames: int,
    cfg: DirectorConfig = DirectorConfig(),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Detect per-frame speech activity (True = speaking, False = thinking pause).
    Enforces two-pass minimum dwell hysteresis (>= 0.45s) to prevent rapid flickering.
    Returns (speech_mask, rms_envelope, effective_threshold).
    """
    rms = compute_frame_rms(sig_mono, sr, n_frames, cfg.fps)
    if n_frames == 0:
        return np.zeros(0, dtype=bool), rms, cfg.rms_threshold

    # Adaptive floor safeguard: if room tone elevates the 10th-percentile floor,
    # raise threshold slightly, capped so quiet speech isn't lost.
    p10 = float(np.percentile(rms, 10))
    eff_thresh = max(cfg.rms_threshold, min(0.035, p10 * cfg.adaptive_floor_mult))

    active = rms > eff_thresh
    min_pause_f = max(1, int(round(cfg.min_pause_s * cfg.fps)))
    min_speak_f = max(1, int(round(cfg.min_speak_s * cfg.fps)))

    # Pass 1: Bridge short interior silent gaps (< min_pause_f) into SPEAK
    i = 0
    while i < n_frames:
        if not active[i]:
            j = i
            while j < n_frames and not active[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) < min_pause_f:
                active[i:j] = True
            i = j
        else:
            i += 1

    # Pass 2: Suppress short isolated speech blips (< min_speak_f) into PAUSE
    i = 0
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            if (j - i) < min_speak_f and (i > 0 or j < n_frames):
                # Only suppress if the whole clip isn't shorter than min_speak_f
                if n_frames >= min_speak_f:
                    active[i:j] = False
            i = j
        else:
            i += 1

    # Pass 3: Re-bridge any newly created short interior pause (< min_pause_f)
    i = 0
    while i < n_frames:
        if not active[i]:
            j = i
            while j < n_frames and not active[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) < min_pause_f:
                active[i:j] = True
            i = j
        else:
            i += 1

    return active, rms, eff_thresh


def plan_answer_timeline(
    sig_mono: np.ndarray,
    sr: int,
    n_frames: int,
    cfg: DirectorConfig = DirectorConfig(),
    seed: int = 0,
) -> Tuple[List[ShotState], List[TimelineSegment], Dict[str, object]]:
    """
    Build a deterministic, frame-accurate shot plan for a candidate answer (Act 3).
    Guarantees:
    - Mouth-closed P1 during genuine thinking pauses (>= min_pause_s).
    - Steady multi-angle speaking across A4 (wide), A3 (medium CU), A5 (alt) with
      clean cuts on natural pause boundaries or long continuous runs.
    - 1–2 organic interviewer listening cutaways (Q3, 1.8–2.2s) mid-answer on longer answers.
    - Zero alpha-blending, zero out-of-bounds indices, zero rapid flicker.
    """
    if n_frames <= 0:
        return [], [], {"n_frames": 0, "duration_s": 0.0, "segments": 0}

    speech_mask, rms, eff_thresh = detect_speech_mask(sig_mono, sr, n_frames, cfg)
    states: List[ShotState] = [ShotState.SPEAK_WIDE] * n_frames

    # Step 1: Assign speaking vs thinking pause, rotating speaking angles across
    # verified steady pools (A4 -> A3 -> A4 -> A5) on natural pause boundaries.
    speak_cycle = [ShotState.SPEAK_WIDE, ShotState.SPEAK_CU, ShotState.SPEAK_WIDE, ShotState.SPEAK_ALT]
    angle_idx = seed % len(speak_cycle) if cfg.enable_angle_variety else 0
    current_speak_state = speak_cycle[angle_idx] if cfg.enable_angle_variety else ShotState.SPEAK_WIDE

    in_pause = not bool(speech_mask[0])
    speak_run_frames = 0
    max_speak_run = max(1, int(round(cfg.angle_switch_after_s * cfg.fps)))

    for i in range(n_frames):
        if not speech_mask[i]:
            states[i] = ShotState.THINK_PAUSE
            if not in_pause:
                in_pause = True
                speak_run_frames = 0
        else:
            if in_pause:
                in_pause = False
                if cfg.enable_angle_variety and i > 0:
                    angle_idx = (angle_idx + 1) % len(speak_cycle)
                    current_speak_state = speak_cycle[angle_idx]
                speak_run_frames = 0
            elif cfg.enable_angle_variety and speak_run_frames >= max_speak_run:
                # Long unbroken speaking stretch: clean editorial cut to next angle
                angle_idx = (angle_idx + 1) % len(speak_cycle)
                current_speak_state = speak_cycle[angle_idx]
                speak_run_frames = 0
            states[i] = current_speak_state
            speak_run_frames += 1

    # Step 2: Inject subtle organic interviewer reaction cutaways (Q3, 1.8–2.2s)
    # strictly inside continuous speaking runs, away from intro/outro and pauses.
    total_s = n_frames / float(cfg.fps)
    reactions_placed: List[Tuple[int, int]] = []
    if cfg.enable_reactions and total_s >= cfg.reaction_min_answer_s:
        # Clamp reaction duration to [1.8s, 2.2s]
        react_s = float(np.clip(cfg.reaction_duration_s, 1.8, 2.2))
        react_f = int(round(react_s * cfg.fps))
        lead_f = int(round(cfg.reaction_min_lead_in_s * cfg.fps))
        tail_f = int(round(cfg.reaction_min_tail_s * cfg.fps))
        spacing_f = int(round(cfg.reaction_min_spacing_s * cfg.fps))
        min_speak_margin_f = max(1, int(round(cfg.min_speak_s * cfg.fps)))

        # Choose target anchor positions (1 cutaway for 12–24s, 2 for >=24s)
        n_targets = 2 if (total_s >= 24.0 and cfg.reaction_max_count >= 2) else 1
        anchors = [int(n_frames * 0.42)] if n_targets == 1 else [int(n_frames * 0.34), int(n_frames * 0.68)]

        for anchor in anchors:
            if len(reactions_placed) >= cfg.reaction_max_count:
                break
            # Search outward from anchor for a clean all-speaking window that leaves
            # >= min_speak_margin_f of speaking before and after the cutaway.
            best_start: Optional[int] = None
            max_search = int(round(4.5 * cfg.fps))
            lo_bound = max(lead_f, min_speak_margin_f)
            hi_bound = n_frames - tail_f - react_f - min_speak_margin_f
            if hi_bound < lo_bound:
                continue

            for delta in range(0, max_search + 1):
                for cand in (anchor + delta, anchor - delta):
                    if cand < lo_bound or cand > hi_bound:
                        continue
                    # Ensure spacing from any earlier reaction
                    if any(abs(cand - prev_s) < spacing_f for prev_s, _ in reactions_placed):
                        continue
                    # Must be 100% continuous speaking with speaking buffer on both sides
                    win_lo = cand - min_speak_margin_f
                    win_hi = cand + react_f + min_speak_margin_f
                    if np.all(speech_mask[win_lo:win_hi]):
                        best_start = cand
                        break
                if best_start is not None:
                    break

            if best_start is not None:
                for f_idx in range(best_start, best_start + react_f):
                    states[f_idx] = ShotState.REACTION_Q3
                reactions_placed.append((best_start, best_start + react_f))

    # Step 3: Compress per-frame states into TimelineSegments
    segments: List[TimelineSegment] = []
    seg_start = 0
    for i in range(1, n_frames + 1):
        if i == n_frames or states[i] != states[seg_start]:
            st = states[seg_start]
            segments.append(
                TimelineSegment(
                    state=st,
                    clip_id=STATE_TO_CLIP[st],
                    start_frame=seg_start,
                    end_frame=i,
                    fps=cfg.fps,
                )
            )
            seg_start = i

    # Summary metadata
    state_frames: Dict[str, int] = {}
    for seg in segments:
        state_frames[seg.state.value] = state_frames.get(seg.state.value, 0) + seg.num_frames
    meta = {
        "n_frames": n_frames,
        "duration_s": round(total_s, 3),
        "fps": cfg.fps,
        "effective_rms_threshold": round(eff_thresh, 5),
        "num_segments": len(segments),
        "num_cuts": max(0, len(segments) - 1),
        "reactions_placed": len(reactions_placed),
        "state_seconds": {k: round(v / float(cfg.fps), 2) for k, v in sorted(state_frames.items())},
        "min_segment_s": round(min(s.duration_s for s in segments), 3) if segments else 0.0,
    }
    return states, segments, meta


def _apply_tripod_crop(frame_rgb: np.ndarray, width: int, height: int, zoom: float, bias_x: float, bias_y: float) -> np.ndarray:
    """Static Lanczos4 tripod crop — zero integer zoom jitter, zero frame shake."""
    if zoom <= 1.0001 and frame_rgb.shape[1] == width and frame_rgb.shape[0] == height:
        return frame_rgb
    h0, w0 = frame_rgb.shape[:2]
    cw = max(2, int(round(w0 / zoom)))
    ch = max(2, int(round(h0 / zoom)))
    x1 = int(np.clip(round((w0 - cw) * bias_x), 0, w0 - cw))
    y1 = int(np.clip(round((h0 - ch) * bias_y), 0, h0 - ch))
    crop = frame_rgb[y1:y1 + ch, x1:x1 + cw]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LANCZOS4)


class CharacterDirector:
    """
    Memory-efficient character video director for V3 Studio.
    - Lazily loads ONLY verified steady clips on first access.
    - Uses zero-copy ping-pong indexing (halves RAM vs duplicated ping-pong arrays).
    - Strict hard cuts between states (zero alpha-blending, zero ghosting).
    """

    def __init__(
        self,
        ext_clips_dir: str,
        config: Optional[DirectorConfig] = None,
    ) -> None:
        self.ext_clips_dir = ext_clips_dir
        self.config = config or DirectorConfig()
        self._pools: Dict[str, List[np.ndarray]] = {}
        self._cursors: Dict[str, int] = {}

    def _load_clip(self, clip_id: str) -> List[np.ndarray]:
        if clip_id in self._pools:
            return self._pools[clip_id]
        if clip_id not in VERIFIED_CLIPS:
            reason = EXCLUDED_CLIPS.get(clip_id, "Unverified clip")
            raise ValueError(f"Clip '{clip_id}' is blocked by CharacterDirector: {reason}")
        spec = VERIFIED_CLIPS[clip_id]
        path = os.path.join(self.ext_clips_dir, str(spec["filename"]))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Verified clip missing: {path}")

        cap = cv2.VideoCapture(path)
        frames: List[np.ndarray] = []
        zoom = float(spec["zoom"])
        bx = float(spec["bias_x"])
        by = float(spec["bias_y"])
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = _apply_tripod_crop(rgb, self.config.width, self.config.height, zoom, bx, by)
            frames.append(rgb)
        cap.release()
        if not frames:
            raise RuntimeError(f"Decoded 0 frames from {path}")
        self._pools[clip_id] = frames
        return frames

    def reset_cursors(self, seed: int = 0) -> None:
        """Reset per-clip playback cursors with deterministic phase offsets."""
        self._cursors = {
            "A4": (seed * 17) % 244,
            "A3": (seed * 11) % 156,
            "A5": (seed * 7) % 86,
            "P1": 0,
            "Q2": (seed * 13) % 162,
            "Q3": (seed * 5) % 126,
        }

    def release(self) -> None:
        """Free cached frame pools to keep memory low between episodes."""
        self._pools.clear()

    def plan_from_wav(
        self,
        wav_path: str,
        pad_pre_s: float = 0.0,
        pad_post_s: float = 0.0,
        seed: int = 0,
    ) -> Tuple[List[ShotState], List[TimelineSegment], Dict[str, object]]:
        """Plan Act 3 timeline directly from a WAV file (with optional pre/post silence padding)."""
        sig, sr = load_wav_mono(wav_path)
        if pad_pre_s > 0.0:
            sig = np.concatenate([np.zeros(int(round(pad_pre_s * sr)), dtype=np.float32), sig])
        if pad_post_s > 0.0:
            sig = np.concatenate([sig, np.zeros(int(round(pad_post_s * sr)), dtype=np.float32)])
        n_frames = max(1, int(round(len(sig) / float(sr) * self.config.fps)))
        return plan_answer_timeline(sig, sr, n_frames, self.config, seed=seed)

    def plan_from_signal(
        self,
        sig_mono: np.ndarray,
        sr: int,
        n_frames: int,
        seed: int = 0,
    ) -> Tuple[List[ShotState], List[TimelineSegment], Dict[str, object]]:
        """Plan Act 3 timeline from an already-loaded mono float32 signal."""
        return plan_answer_timeline(sig_mono, sr, n_frames, self.config, seed=seed)

    def get_frame(self, state: ShotState, copy: bool = True) -> np.ndarray:
        """
        Return the next RGB frame for the requested ShotState using zero-copy ping-pong.
        Never blends across clips or head poses (zero ghosting).
        """
        clip_id = STATE_TO_CLIP[state]
        pool = self._load_clip(clip_id)
        step = self._cursors.get(clip_id, 0)
        idx = ping_pong_index(step, len(pool))
        self._cursors[clip_id] = step + 1
        fr = pool[idx]
        return fr.copy() if copy else fr

    def get_interviewer_feed_frame(
        self,
        frame_idx: int,
        seed: int = 0,
        crop_box: Tuple[int, int, int, int] = (20, 680, 420, 1270),
        out_size: Tuple[int, int] = (560, 430),
    ) -> np.ndarray:
        """
        Return a steady Act 4 interviewer monitor feed frame from Q2 (strictly avoiding Q1).
        crop_box = (y1, y2, x1, x2), out_size = (w, h).
        """
        pool = self._load_clip("Q2")
        idx = ping_pong_index(frame_idx + (seed * 13), len(pool))
        src = pool[idx]
        y1, y2, x1, x2 = crop_box
        return cv2.resize(src[y1:y2, x1:x2], out_size, interpolation=cv2.INTER_LANCZOS4)


def _run_self_test(ext_clips_dir: str, wav_path: str) -> None:
    print("=== CharacterDirector Self-Test ===")
    director = CharacterDirector(ext_clips_dir)
    director.reset_cursors(seed=1)

    states, segments, meta = director.plan_from_wav(wav_path, pad_pre_s=0.45, pad_post_s=0.55, seed=1)
    print("Metadata:", meta)
    print(f"Timeline segments ({len(segments)}):")
    for idx, seg in enumerate(segments):
        print(
            f"  [{idx:02d}] {seg.start_s:5.2f}s -> {seg.end_s:5.2f}s "
            f"({seg.duration_s:4.2f}s, {seg.num_frames:3d}f) | {seg.state.value:14s} ({seg.clip_id})"
        )

    # Assertions:
    # 1. All 3 major state categories present (speaking, thinking pause, reaction cutaway)
    seen_states = {s.state for s in segments}
    assert any(s in seen_states for s in (ShotState.SPEAK_WIDE, ShotState.SPEAK_CU, ShotState.SPEAK_ALT)), "Missing speaking state"
    assert ShotState.THINK_PAUSE in seen_states, "Missing THINK_PAUSE state"
    assert ShotState.REACTION_Q3 in seen_states, "Missing REACTION_Q3 cutaway"

    # 2. No excluded clip ever referenced
    for seg in segments:
        assert seg.clip_id in VERIFIED_CLIPS, f"Unverified clip {seg.clip_id}"
        assert seg.clip_id not in EXCLUDED_CLIPS, f"Excluded clip {seg.clip_id}"

    # 3. Minimum dwell check (no micro-flicker segments < 0.45s except possible final tail)
    for seg in segments[:-1]:
        assert seg.duration_s >= 0.45 - 1e-6, f"Flicker detected: {seg}"

    # 4. Reaction cutaway duration strictly in [1.8s, 2.2s]
    for seg in segments:
        if seg.state == ShotState.REACTION_Q3:
            assert 1.8 - 1e-6 <= seg.duration_s <= 2.2 + 1e-6, f"Reaction duration out of bounds: {seg.duration_s}"

    # 5. Frame retrieval across EVERY single frame of the timeline + seam stability check
    prev_fr = None
    prev_state = None
    intra_state_max_diff = 0.0
    cut_count = 0
    for i, st in enumerate(states):
        fr = director.get_frame(st, copy=False)
        assert fr.shape == (720, 1280, 3) and fr.dtype == np.uint8, f"Bad frame at {i}: {fr.shape} {fr.dtype}"
        if prev_fr is not None:
            if st == prev_state:
                d = float(np.mean(np.abs(fr.astype(np.float32) - prev_fr.astype(np.float32))))
                if d > intra_state_max_diff:
                    intra_state_max_diff = d
            else:
                cut_count += 1
        prev_fr = fr
        prev_state = st

    # 6. Verify Q2 interviewer feed + verify Q1 is rejected
    feed = director.get_interviewer_feed_frame(0, seed=1)
    assert feed.shape == (430, 560, 3) and feed.dtype == np.uint8
    try:
        director._load_clip("Q1")
        raise AssertionError("Q1 should have been rejected!")
    except ValueError:
        pass

    assert intra_state_max_diff < 2.5, f"Intra-state frame jump too high: {intra_state_max_diff:.3f}"
    print(f"Frame retrieval OK: {len(states)} frames, {cut_count} clean editorial cuts, max intra-state diff = {intra_state_max_diff:.3f} (< 2.5)")
    director.release()
    print("ALL SELF-TESTS PASSED!")


if __name__ == "__main__":
    import sys

    default_ext = os.environ.get("STUDIO_EXT_CLIPS_DIR", os.path.abspath("assets/ext_clips"))
    default_wav = "assets/tts_wavs/doc_q1_candidate_thinking_puck.wav"
    ext_dir = sys.argv[1] if len(sys.argv) > 1 else default_ext
    wav_file = sys.argv[2] if len(sys.argv) > 2 else default_wav
    _run_self_test(ext_dir, wav_file)
