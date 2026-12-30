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
import pytest

from sglang.multimodal_gen.test.server.test_server_common import (  # noqa: F401
    DiffusionServerBase,
    diffusion_server,
)
from sglang.multimodal_gen.test.server.testcase_configs import (
    BASELINE_CONFIG,
    DiffusionSamplingParams,
    DiffusionServerArgs,
    DiffusionTestCase,
)


def _check_checkpoint(root: Path) -> str:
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
        weights = json.loads(index.read_text())["weight_map"]
        if component == "base":
            packed = any(key.endswith(".comfy_quant") for key in weights)
        shards = set(weights.values())
        assert shards, f"Empty MAGI-2 weight index: {index}"
        required.extend(index.parent / name for name in shards)
    for path in required:
        assert path.is_file() and path.stat().st_size, f"Missing or empty: {path}"
    return "nvfp4" if packed else "bf16"


@pytest.fixture
def case(monkeypatch):
    root = Path(os.environ["MAGI2_MODEL_PATH"]).resolve(strict=True)
    source = _check_checkpoint(root)
    case_id = f"magi2_base_t2va_{source}_cost"
    # Collect measurements while the B200 pool is being calibrated. Once the
    # scenario is registered, missing reference files must fail the normal run.
    if case_id not in BASELINE_CONFIG.scenarios:
        print(
            f"::warning::{case_id} has no performance baseline yet. Collecting measurements only."
        )
        monkeypatch.setenv("SGLANG_GEN_BASELINE", "1")
    return DiffusionTestCase(
        case_id,
        DiffusionServerArgs(
            model_path=str(root),
            modality="video",
            num_gpus=4,
            ulysses_degree=4,
            extras=[
                "--host 127.0.0.1 --attention-backend fa",
                "--use-fsdp-inference false --warmup-mode off",
                "--component-residency all=component-offload text_encoder=layerwise-offload dit=resident",
            ],
            env_vars={
                "HF_HUB_OFFLINE": "1",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                "SGLANG_MAGI2_BASE_TIER": "nvfp4_cost",
                "SGLANG_DIFFUSION_SYNC_STAGE_PROFILING": "1",
            },
        ),
        DiffusionSamplingParams(
            prompt="A ferry crosses a quiet harbor. Waves lap against the hull.",
            output_size="1280x720",
            seconds=2,
            num_frames=50,
            expect_audio_output=True,
            extras={
                "quality": "high",
                "enable_cache_dit": False,
                "guidance_scale": 1,
                "num_inference_steps": 16,
                "seed": 42,
            },
        ),
        perf_repeat_requests=2,
        run_consistency_check=os.environ.get("SGLANG_GEN_BASELINE") != "1",
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    )


class TestMagi2Base(DiffusionServerBase):
    def run_and_collect(self, ctx, case_id, generate_fn, collect_perf=True):
        record, content = super().run_and_collect(
            ctx, case_id, generate_fn, collect_perf
        )
        if collect_perf:
            assert record is not None and len(record.steps) == 16
        with av.open(io.BytesIO(content)) as clip:
            assert clip.streams.video[0].average_rate == 25
            audio = clip.streams.audio[0].codec_context
            assert (audio.sample_rate, audio.channels) == (44100, 2)
            assert sum(1 for _ in clip.decode(video=0)) == 50
        self._last_clip = content
        return record, content

    def _test_diffusion_generation_impl(self, case, ctx):
        super()._test_diffusion_generation_impl(case, ctx)
        # Capture the warm request only after both requests pass the media checks.
        if os.environ.get("SGLANG_GEN_BASELINE") == "1" and os.environ.get(
            "SGLANG_GT_OUTPUT_DIR"
        ):
            self._save_gt_output(case, self._last_clip)
