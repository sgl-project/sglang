#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reference-free audio diagnostics for YuE2 A/B listening triage.

This is not a MOS model.  It flags objective failure modes that correlate with
the audible problems seen in the INT8 probes: clipping, abnormal loudness,
noise-like spectra, missing onsets, silence, and duration mismatch.

Use it together with the token-level AR metrics in TEST_int8.md and blind
listening; never use SI-SDR between two independently sampled songs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def metrics(path: str, sr_target: int = 48000) -> dict:
    x, sr = sf.read(path, always_2d=True)
    x = x.astype(np.float64)
    mono = x.mean(axis=1)
    if sr != sr_target:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=sr_target)
        sr = sr_target
    duration = len(mono) / sr
    rms = float(np.sqrt(np.mean(mono * mono)))
    peak = float(np.max(np.abs(mono)))
    crest = peak / (rms + 1e-12)
    clip = float(np.mean(np.abs(mono) >= 0.999))
    silence = float(np.mean(np.abs(mono) < 1e-4))

    n_fft = 2048
    hop = 512
    stft = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    centroid = float(np.mean((freqs[:, None] * stft).sum(0) / (stft.sum(0) + 1e-12)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=stft)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=stft, sr=sr)))

    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    onset_density = float(len(librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop)) / max(duration, 1e-9))

    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    p = chroma_mean / (chroma_mean.sum() + 1e-12)
    chroma_entropy = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))

    return {
        "path": str(path),
        "duration_s": round(duration, 3),
        "sr": sr,
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "crest_factor": round(crest, 3),
        "clip_fraction": round(clip, 8),
        "silence_fraction": round(silence, 6),
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_bandwidth_hz": round(bandwidth, 1),
        "spectral_flatness": round(flatness, 5),
        "onset_density_per_s": round(onset_density, 3),
        "chroma_entropy": round(chroma_entropy, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wavs", nargs="+")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    rows = [metrics(path) for path in args.wavs]
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
