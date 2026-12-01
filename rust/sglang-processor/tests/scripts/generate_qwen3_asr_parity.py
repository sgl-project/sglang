"""Regenerate the Qwen3-ASR CPU feature reference.

Use Transformers 5.19.0 with PyTorch 2.14.1+cpu (Linux x86-64) or
PyTorch 2.15.0 (macOS arm64). The test compares numerically since CPU
FFT implementations may produce different float bytes.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import WhisperFeatureExtractor

SAMPLES = 16_001
FRAMES_IN_FIXTURE = 104
CHECKPOINT = "Qwen/Qwen3-ASR-0.6B"
REVISION = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
PROCESSOR_CONFIG_SHA256 = (
    "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "fixtures/audio_parity",
    )
    parser.add_argument(
        "--local-processor",
        type=Path,
        help="Directory containing the pinned processor's preprocessor_config.json",
    )
    args = parser.parse_args()
    if args.local_processor is not None:
        config = args.local_processor / "preprocessor_config.json"
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
        if digest != PROCESSOR_CONFIG_SHA256:
            parser.error(f"{config} does not match {CHECKPOINT} at {REVISION}")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    # PCM16 samples match wav() in qwen3_asr.rs.
    signal = ((np.arange(SAMPLES) % 251) * 16 - 2000).astype(np.float32) / 32768
    extractor = WhisperFeatureExtractor.from_pretrained(
        args.local_processor or CHECKPOINT,
        revision=REVISION,
    )
    result = extractor(
        [signal],
        sampling_rate=16_000,
        padding="max_length",
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
        device="cpu",
    )
    features = result.input_features.numpy().astype("<f4")
    mask = result.attention_mask.numpy().astype("<i8")
    assert features.shape == (1, 128, 3000)
    assert mask.shape == (1, 3000) and mask.sum() == 101
    padding = features[:, :, FRAMES_IN_FIXTURE:]
    padding_value = float(padding[0, 0, 0])
    assert np.all(padding == padding_value)
    stem = "qwen3-asr-0.6b"
    values = features[:, :, :FRAMES_IN_FIXTURE].tobytes()
    (output / f"{stem}.features.f32le").write_bytes(values)
    record = {
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "generator": "tests/scripts/generate_qwen3_asr_parity.py",
        "platform": f"{platform.system()} {platform.machine()}",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "samples": SAMPLES,
        "stored_frames": FRAMES_IN_FIXTURE,
        "padding_value": padding_value,
        "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
        "max_abs_error": 1e-4,
        "rms_error": 2e-6,
        "known_gap": {
            "stage": "Qwen3-ASR-0.6B float32 log-mel features",
            "reason": (
                "CPU FFT rounding differs even between Python x86-64 and arm64 "
                "(max 3.02e-5)."
            ),
            "observed_max_abs": 3.10e-5,
            "observed_max_rms": 3.77e-7,
            "calibration_clips": 8,
            "calibration_platform": "Linux x86_64",
            "calibration_torch": "2.14.1+cu130",
            "calibration_transformers": "5.19.0",
            "calibration_sglang_commit": "2764e6aa1b6e2f2e41163b131aa7ea1fcbec2402",
            "discussion": "https://github.com/sgl-project/sglang/pull/51205#discussion_r4750436723",
        },
    }
    (output / f"{stem}.audio.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
