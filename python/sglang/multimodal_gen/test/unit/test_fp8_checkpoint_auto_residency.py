import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file as safetensors_save_file

from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    ComponentWeightSize,
    checkpoint_component_sizes,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args.auto_tune import (
    ServerArgsAutoTuner,
    _estimate_component_resident_bytes,
)

_AUTO_TUNE = "sglang.multimodal_gen.runtime.server_args.auto_tune"


def _write_fp8_pipeline(root: Path) -> None:
    (root / "transformer").mkdir(parents=True)
    (root / "text_encoder").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)
    safetensors_save_file(
        {
            "proj.weight": torch.zeros(4, 8, dtype=torch.float8_e4m3fn),
            "proj.weight_scale": torch.ones(1, dtype=torch.float32),
            "norm.weight": torch.ones(8, dtype=torch.bfloat16),
        },
        root / "transformer" / "diffusion_pytorch_model.safetensors",
    )
    safetensors_save_file(
        {
            "emb.weight": torch.zeros(3, 4, dtype=torch.bfloat16),
            "gate.weight": torch.zeros(2, 4, dtype=torch.float8_e5m2),
        },
        root / "text_encoder" / "model.safetensors",
    )
    safetensors_save_file(
        {"conv.weight": torch.zeros(2, 2, dtype=torch.float32)},
        root / "vae" / "diffusion_pytorch_model.safetensors",
    )
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "transformer": ["diffusers", "T"],
                "text_encoder": ["transformers", "E"],
                "vae": ["diffusers", "V"],
            }
        )
    )


def test_checkpoint_component_sizes_supports_fp8_and_preserves_tuple_contract() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _write_fp8_pipeline(root)
        sizes = checkpoint_component_sizes(tmpdir, subfolder=None, revision=None)

    assert sizes is not None
    # transformer: 32 fp8 (32B) + 1 f32 (4B) + 8 bf16 (16B) = 41 params, 52B
    assert sizes["transformer"] == (41, 52)
    assert isinstance(sizes["transformer"], ComponentWeightSize)
    assert sizes["transformer"].fp8_params == 32
    # text_encoder: 12 bf16 (24B) + 8 fp8 (8B) = 20 params, 32B
    assert sizes["text_encoder"] == (20, 32)
    assert isinstance(sizes["text_encoder"], ComponentWeightSize)
    assert sizes["text_encoder"].fp8_params == 8
    # pure float vae stays a plain 2-tuple
    assert sizes["vae"] == (4, 16)
    assert type(sizes["vae"]) is tuple


def test_checkpoint_component_sizes_rejects_packed_int_quantized() -> None:
    for dtype in (torch.uint8, torch.int8):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fp8_pipeline(root)
            safetensors_save_file(
                {"q": torch.zeros(4, dtype=dtype)},
                root / "transformer" / "diffusion_pytorch_model.safetensors",
            )
            assert (
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None)
                is None
            )


def test_estimate_component_resident_bytes_native_vs_fallback() -> None:
    fp8_size = ComponentWeightSize(num_params=100, stored_bytes=120, fp8_params=80)
    # 80 * 1B + 20 * 2B = 120B on FP8-capable GPU
    assert (
        _estimate_component_resident_bytes(fp8_size, torch.bfloat16, native_fp8=True)
        == 120
    )
    # 100 * 2B = 200B conservative fallback when FP8 is not native
    assert (
        _estimate_component_resident_bytes(fp8_size, torch.bfloat16, native_fp8=False)
        == 200
    )
    # Plain 2-tuple compatibility (e.g. existing mocks / float components)
    assert (
        _estimate_component_resident_bytes((100, 400), torch.bfloat16, native_fp8=True)
        == 200
    )
    assert _estimate_component_resident_bytes(fp8_size, None, native_fp8=True) == 120


def test_auto_tuner_fits_fp8_components_resident_with_memory_safety() -> None:
    gib = 1024**3
    # ~43.2 GiB total (27.5 GiB FP8+BF16 DiT + 15.5 GiB BF16 TE + 0.24 GiB VAE)
    qwen_fp8_sizes = {
        "transformer": ComponentWeightSize(
            num_params=20_430_402_408,
            stored_bytes=int(27.51 * gib),
            fp8_params=11_324_620_800,
        ),
        "text_encoder": (8_292_166_656, int(15.45 * gib)),
        "vae": (126_892_531, int(0.24 * gib)),
    }

    def run_fits(avail_gb: float, has_sm89: bool) -> bool | None:
        sa = ServerArgs(
            model_path="/fake/qwen-image-fp8",
            pipeline_config=QwenImagePipelineConfig(),
            performance_mode="auto",
        )
        tuner = ServerArgsAutoTuner(sa)
        with (
            patch(
                f"{_AUTO_TUNE}.checkpoint_component_sizes",
                return_value=qwen_fp8_sizes,
            ),
            patch(f"{_AUTO_TUNE}.current_platform.is_cpu", return_value=False),
            patch(f"{_AUTO_TUNE}.current_platform.is_mps", return_value=False),
            patch(f"{_AUTO_TUNE}.current_platform.is_rocm", return_value=False),
            patch(f"{_AUTO_TUNE}.current_platform.is_cuda", return_value=True),
            patch(
                f"{_AUTO_TUNE}.current_platform.device_shares_host_memory",
                return_value=False,
            ),
            patch(
                f"{_AUTO_TUNE}.current_platform.has_device_capability",
                return_value=has_sm89,
            ),
            patch.object(
                tuner, "_get_min_available_device_memory_gb", return_value=avail_gb
            ),
        ):
            return tuner._fits_all_components_resident()

    # 2 * 43.2 = 86.4 GiB: fits on 96 GiB / 143 GiB H200, stays offloaded on 48/80 GiB
    assert run_fits(139.8, True) is True
    assert run_fits(96.0, True) is True
    assert run_fits(80.0, True) is False
    assert run_fits(48.0, True) is False
    # Pre-SM89 conservatively sizes 20.4B DiT as BF16 (~53.7 GiB total -> 2x = 107.4 GiB)
    assert run_fits(96.0, False) is False
    assert run_fits(139.8, False) is True
