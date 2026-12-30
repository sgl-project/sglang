# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Base text-to-video with audio on four Blackwell GPUs.

Set MAGI2_MODEL_PATH to the assembled NVFP4 or BF16 directory from the
MAGI-2 cookbook. The server reads the mounted weights in place.
"""

import io
import json
import os
from pathlib import Path

import av
from openai import OpenAI

from sglang.multimodal_gen.test.server.test_server_utils import (
    ServerManager,
    get_generate_fn,
)
from sglang.multimodal_gen.test.server.testcase_configs import DiffusionSamplingParams
from sglang.multimodal_gen.test.test_utils import find_free_port


def _check_checkpoint(root: Path):
    # A partial snapshot can have a valid index but still be missing large shards.
    required = [
        root / "base/audio_latent_stats.safetensors",
        root / "text_encoder/config.json",
        root / "turbo_vae/config.json",
        root / "turbo_vae/model.safetensors",
        root / "vae/Wan2.2_VAE.pth",
        root / "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    ]
    for component in ("base", "text_encoder"):
        index = root / component / "model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values())
        assert shards, f"Empty MAGI-2 weight index: {index}"
        required.extend(index.parent / name for name in shards)
    for path in required:
        assert path.is_file() and path.stat().st_size, f"Missing or empty: {path}"


def test_magi2_base_video_with_audio():
    root = Path(os.environ["MAGI2_MODEL_PATH"]).resolve(strict=True)
    _check_checkpoint(root)
    server = ServerManager(
        model=str(root),
        port=find_free_port(),
        extra_args=(
            "--host 127.0.0.1 --num-gpus 4 --ulysses-degree 4 --attention-backend fa "
            "--use-fsdp-inference false --warmup-mode off "
            "--component-residency all=component-offload "
            "text_encoder=layerwise-offload dit=resident"
        ),
        env_vars={
            "HF_HUB_OFFLINE": "1",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "SGLANG_MAGI2_BASE_TIER": "nvfp4_cost",
        },
    )
    params = DiffusionSamplingParams(
        prompt="A ferry crosses a quiet harbor. Waves lap against the hull.",
        output_size="1280x720",
        seconds=2,
        expect_audio_output=True,
        extras={
            "quality": "high",
            "enable_cache_dit": False,
            "guidance_scale": 1,
            "num_inference_steps": 16,
            "seed": 42,
        },
    )
    generate = get_generate_fn(str(root), "video", params)
    ctx = server.start()
    try:
        with OpenAI(
            api_key="sglang-anything",
            base_url=f"http://127.0.0.1:{ctx.port}/v1",
            max_retries=0,
        ) as client:
            _, content = generate("magi2_base_t2va", client)
        with av.open(io.BytesIO(content)) as clip:
            assert clip.streams.video[0].average_rate == 25
            audio = clip.streams.audio[0].codec_context
            assert (audio.sample_rate, audio.channels) == (44100, 2)
            assert sum(1 for _ in clip.decode(video=0)) == 50
    finally:
        ctx.cleanup()
