"""Centralized portable path and video specification configuration."""

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("STUDIO_ROOT", Path(__file__).resolve().parents[2]))
ASSETS_DIR = Path(os.environ.get("STUDIO_ASSETS_DIR", REPO_ROOT / "assets"))
EXT_CLIPS_DIR = Path(os.environ.get("STUDIO_EXT_CLIPS_DIR", ASSETS_DIR / "ext_clips"))
TTS_WAVS_DIR = Path(os.environ.get("STUDIO_TTS_DIR", ASSETS_DIR / "tts_wavs"))
OUTPUT_DIR = Path(os.environ.get("STUDIO_OUTPUT_DIR", REPO_ROOT / "output"))
CONFIGS_DIR = Path(os.environ.get("STUDIO_CONFIGS_DIR", REPO_ROOT / "configs"))
SHM_CACHE_DIR = Path(os.environ.get("STUDIO_SHM_CACHE_DIR", "/dev/shm/v6_clips"))

# Broadcast 1080p Master Specification
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 24
AUDIO_SAMPLE_RATE = 48000
AUDIO_CHANNELS = 2
TARGET_LUFS = -14.0
MAX_TRUE_PEAK_DBTP = -1.2

# Verified Live-Action Clip Roles
# IMPORTANT: Q2 and Q3 contain interviewer lip movement and MUST NEVER be used in Act 3.
ACT1_INTERVIEWER_CLIPS = ("Q2",)
ACT3_CANDIDATE_SPEAKING_CLIPS = ("A4", "A3", "A5")
ACT3_CANDIDATE_PAUSE_CLIPS = ("P1",)
