#!/usr/bin/env python3
"""
prepare_shm_cache.py — Zero-copy shared RAM clip cache builder.

Decodes the verified live-action source clips (Q2, A4, A3, A5, P1) once into
raw NumPy `.npy` arrays inside `/dev/shm/v6_clips/`. Multiple parallel render
workers or subagents then open these arrays with `np.load(..., mmap_mode='r')`,
sharing a single ~975 MB physical RAM footprint instead of duplicating RAM per
process (preventing OOM on 8 GB VMs while preserving 100% full-speed rendering).

Usage:
    python3 scripts/prepare_shm_cache.py --clips-dir assets/ext_clips
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


DEFAULT_CLIPS = ("Q2", "A4", "A3", "A5", "P1")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build shared zero-copy /dev/shm clip cache")
    parser.add_argument("--clips-dir", default="assets/ext_clips", help="Directory containing source MP4 clips")
    parser.add_argument("--shm-dir", default="/dev/shm/v6_clips", help="Target shared memory directory")
    args = parser.parse_args()

    os.makedirs(args.shm_dir, exist_ok=True)
    total_mb = 0.0

    for clip_id in DEFAULT_CLIPS:
        src_mp4 = os.path.join(args.clips_dir, f"{clip_id}.mp4")
        if not os.path.exists(src_mp4):
            print(f"[SKIP] Missing {src_mp4}")
            continue
        cap = cv2.VideoCapture(src_mp4)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        arr = np.stack(frames, axis=0)
        out_npy = os.path.join(args.shm_dir, f"{clip_id}.npy")
        np.save(out_npy, arr)
        mb = os.path.getsize(out_npy) / (1024 * 1024)
        total_mb += mb
        print(f"Cached {clip_id}: shape={arr.shape} ({mb:.1f} MB) -> {out_npy}")

    print(f"Total shared RAM cache: {total_mb:.1f} MB in {args.shm_dir}")


if __name__ == "__main__":
    main()
