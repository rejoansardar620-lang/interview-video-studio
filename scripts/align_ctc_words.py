#!/usr/bin/env python3
"""
align_ctc_words.py — 20ms-precision Wav2Vec2 CTC Forced Word Aligner.

Generates exact word-level start/end timestamps for TTS WAV files against their
verbatim transcripts using `facebook/wav2vec2-base-960h` and
`torchaudio.functional.forced_align`.

Usage:
    python3 scripts/align_ctc_words.py \
        --manifest configs/align_input.json \
        --output configs/forced_alignments.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import wave
from typing import Dict, List

import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor


def load_aligner(model_id: str = "facebook/wav2vec2-base-960h"):
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).eval()
    return processor, model


def force_align_wav(
    wav_path: str,
    text: str,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2ForCTC,
) -> List[List]:
    vocab = processor.tokenizer.get_vocab()
    blank_id = processor.tokenizer.pad_token_id
    pipe_id = vocab["|"]

    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1:
            pcm = pcm.reshape(-1, nch).mean(axis=1)

    waveform = torch.from_numpy(pcm).unsqueeze(0)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

    orig_words = text.strip().split()
    token_ids: List[int] = []
    word_char_ranges = []

    for wi, w in enumerate(orig_words):
        clean_parts = [re.sub(r"[^A-Z']", "", p.upper()) for p in re.split(r"[-—–/]", w)]
        clean_parts = [p for p in clean_parts if p] or ["A"]
        start_idx = len(token_ids)
        for pi, part in enumerate(clean_parts):
            for ch in part:
                if ch in vocab:
                    token_ids.append(vocab[ch])
            if pi < len(clean_parts) - 1:
                token_ids.append(pipe_id)
        end_idx = len(token_ids)
        if end_idx == start_idx:
            token_ids.append(vocab["A"])
            end_idx = len(token_ids)
        word_char_ranges.append((start_idx, end_idx))
        if wi < len(orig_words) - 1:
            token_ids.append(pipe_id)

    inputs = processor(waveform.squeeze(0).numpy(), sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        log_probs = torch.log_softmax(logits, dim=-1)

    targets = torch.tensor([token_ids], dtype=torch.int32)
    aligned_tokens, scores = torchaudio.functional.forced_align(log_probs, targets, blank=blank_id)
    token_spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0])
    ratio = waveform.size(1) / logits.size(1) / 16000.0

    results = []
    for wi, (s_i, e_i) in enumerate(word_char_ranges):
        s_sec = round(float(token_spans[s_i].start * ratio), 4)
        e_sec = round(float(token_spans[e_i - 1].end * ratio), 4)
        results.append([orig_words[wi], s_sec, max(s_sec + 0.04, e_sec)])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="20ms Wav2Vec2 CTC forced word aligner")
    parser.add_argument("--manifest", required=True, help="JSON mapping {wav_path: transcript_text}")
    parser.add_argument("--output", required=True, help="Output JSON path for word timestamps")
    parser.add_argument("--model", default="facebook/wav2vec2-base-960h", help="HuggingFace Wav2Vec2 CTC model ID")
    parser.add_argument("--key-by-basename", action="store_true", help="Store alignment keys by WAV filename only")
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        items: Dict[str, str] = json.load(f)

    t0 = time.time()
    processor, model = load_aligner(args.model)
    print(f"Loaded {args.model} in {time.time() - t0:.2f}s")

    alignments = {}
    for wav_path, text in sorted(items.items()):
        t1 = time.time()
        words = force_align_wav(wav_path, text, processor, model)
        key = os.path.basename(wav_path) if args.key_by_basename else os.path.abspath(wav_path)
        alignments[key] = words
        print(f"  Aligned {os.path.basename(wav_path)} ({len(words)} words) in {time.time() - t1:.2f}s")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(alignments, f, indent=1)
    print(f"Saved {len(alignments)} alignments -> {args.output}")


if __name__ == "__main__":
    main()
