"""Pin calibrated request controls and the image-space tiling contract."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub.utils import filter_repo_objects
from PIL import Image
from safetensors.torch import save_file

from sglang.cli.main import main
from sglang.multimodal_gen.configs.models.vaes.flux import FluxVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_image_sr import (
    IMAGE_SR_FLASH_MODEL_ID,
    IMAGE_SR_MODEL_ID,
    KandinskyImageSRPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.kandinsky_image_sr import (
    KandinskyImageSRSamplingParams,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator
from sglang.multimodal_gen.runtime.loader.utils import initialize_model
from sglang.multimodal_gen.runtime.models.vaes.autoencoder import AutoencoderKL
from sglang.multimodal_gen.runtime.pipelines.kandinsky_image_sr_pipeline import (
    KandinskyImageSRPipeline,
    _configure_tiled_vae,
    _validate_flash_weights,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
    kandinsky_image_sr_image,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky_image_sr_image import (
    ImageSRTileGrid,
    load_rgb_pixels,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils


def test_image_sr_generate_preserves_config_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pass the YAML options through the CLI into the model's sampling params."""
    model_path = tmp_path / IMAGE_SR_MODEL_ID
    (model_path / "transformer").mkdir(parents=True)
    (model_path / "vae").mkdir()
    (model_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": KandinskyImageSRPipeline.pipeline_name,
                "_diffusers_version": "0.38.0",
            }
        )
    )
    image_path = tmp_path / "input.png"
    Image.new("RGB", (16, 12)).save(image_path)
    config_path = tmp_path / "sampling.yaml"
    config_path.write_text("upscale_factor: 2\ncreativity: 0\n")
    requests: list[SamplingParams] = []

    def load_generator(
        *, model_path: str, server_args: ServerArgs, local_mode: bool
    ) -> SimpleNamespace:
        assert local_mode

        def generate(sampling_params_kwargs: dict[str, object]) -> list[object]:
            requests.append(
                SamplingParams.from_user_sampling_params_args(
                    model_path, server_args, **sampling_params_kwargs
                )
            )
            return []

        return SimpleNamespace(generate=generate, shutdown=lambda: None)

    monkeypatch.setattr(DiffGenerator, "from_pretrained", load_generator)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sglang",
            "generate",
            f"--model-path={model_path}",
            f"--image-path={image_path}",
            "--seed=8888",
            f"--config={config_path}",
        ],
    )
    main()

    [sampling] = requests
    assert isinstance(sampling, KandinskyImageSRSamplingParams)
    assert sampling.upscale_factor == 2
    assert sampling.creativity == 0
    assert sampling.seed == 8888
    assert sampling.source_image_path() == str(image_path)


def test_file_only_result_preserves_image_sr_output_size() -> None:
    """Keep worker-derived geometry when only the saved file path reaches the SDK."""
    request = Req(
        sampling_params=KandinskyImageSRSamplingParams(
            image_path="input.png", upscale_factor=2
        )
    )
    response = OutputBatch(output_file_paths=["output.png"], output_size=(190, 1026, 1))

    result = DiffGenerator._result_common(request, response, generation_time=0)

    assert result["size"] == (190, 1026, 1)


@pytest.mark.parametrize("override", [None, "flash.gguf"])
def test_public_bundle_uses_cached_weights_without_demo_assets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, override: str | None
) -> None:
    """Resolve a pinned offline bundle even when its promo video is absent."""
    revision = "44f95143faaac940723baba66e82ad01e8f0cba7"
    model_index = {
        "_class_name": "KandinskyImageSRPipeline",
        "_diffusers_version": "0.41.0",
        "transformer": [
            "kandinsky_image_sr",
            "KandinskyImageSRBakedTransformer3DModel",
        ],
        "vae": ["diffusers", "AutoencoderKL"],
        "upscale_factors": [1, 2, 4],
        "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
        "tile_size": 1024,
        "overlap": 0.25,
        "scale_factor": [1.0, 1.0, 1.0],
    }
    (tmp_path / "model_index.json").write_text(json.dumps(model_index))
    model_id = IMAGE_SR_FLASH_MODEL_ID if override else IMAGE_SR_MODEL_ID
    cached_files = ["model_index.json"]
    for name in ("transformer", "vae"):
        component_path = tmp_path / name
        component_path.mkdir()
        for filename in ("config.json", "diffusion_pytorch_model.safetensors"):
            if override and name == "transformer" and filename.endswith(".safetensors"):
                continue
            (component_path / filename).touch()
            cached_files.append(f"{name}/{filename}")

    def snapshot_download(
        *,
        repo_id: str,
        allow_patterns: list[str] | None,
        local_files_only: bool = False,
        **kwargs: object,
    ) -> str:
        assert repo_id == model_id
        assert kwargs["revision"] == revision
        assert local_files_only
        assert (
            list(
                filter_repo_objects(
                    [*cached_files, "assets/promo.mp4", "transformer/extra.safetensors"]
                    if override
                    else [*cached_files, "assets/promo.mp4"],
                    allow_patterns=allow_patterns,
                )
            )
            == cached_files
        )
        return str(tmp_path)

    monkeypatch.setattr(hf_diffusers_utils, "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        hf_diffusers_utils,
        "maybe_resolve_overlay_model_path",
        lambda *_args, **_kwargs: None,
    )
    pipeline = KandinskyImageSRPipeline.__new__(KandinskyImageSRPipeline)
    pipeline.model_path = model_id
    pipeline.server_args = SimpleNamespace(
        component_precisions={},
        disable_autocast=False,
        enable_cfg_parallel=False,
        model_subfolder=None,
        transformer_weights_path=override,
        pipeline_config=KandinskyImageSRPipelineConfig(),
        revision=revision,
    )
    assert pipeline._load_config() == model_index
    assert pipeline.model_path == str(tmp_path)


def test_raw_timestep_rejects_conflicting_or_unbaked_values() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        KandinskyImageSRSamplingParams(creativity=4, one_step_t=0.244)
    with pytest.raises(ValueError, match="baked"):
        KandinskyImageSRSamplingParams(one_step_t=0.245)


def test_rgba_orientation_and_replicate_padding(tmp_path: Path) -> None:
    """Preserve RGB even at transparent pixels and crop using oriented size."""
    path = tmp_path / "rotated.png"
    image = Image.new("RGBA", (2, 3), (15, 45, 90, 0))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)

    pixels = load_rgb_pixels(str(path))
    assert pixels.shape == (1, 3, 2, 3)
    rgb = torch.tensor([15, 45, 90], dtype=torch.float32) / 255
    torch.testing.assert_close(pixels[0, :, 0, 0], rgb, rtol=0, atol=0)

    grid = ImageSRTileGrid(pixels, tile_size=8, upscale_factor=2, overlap=0.25)
    result = grid.blend(
        ((cell, grid.prepare(cell)) for cell in grid.cells()), torch.device("cpu")
    )
    assert result.shape == (1, 3, 4, 6)
    torch.testing.assert_close(result, rgb.view(1, 3, 1, 1).expand_as(result))


@pytest.mark.parametrize("fails", [False, True])
def test_replica_ranks_share_pixels_or_load_error(
    monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """A peer neither re-fetches mutable input nor proceeds after owner failure."""
    requests = []
    expected = torch.arange(18, dtype=torch.float32).reshape(1, 3, 2, 3)
    group = SimpleNamespace(world_size=2, rank_in_group=0)

    def load(source: str) -> torch.Tensor:
        requests.append(source)
        if fails:
            raise OSError("broken image source")
        return expected

    def broadcast(
        payload: dict[str, str | torch.Tensor] | None,
    ) -> dict[str, str | torch.Tensor]:
        if group.rank_in_group == 0:
            group.payload = payload
        else:
            assert payload is None
        return group.payload

    group.broadcast_tensor_dict = broadcast
    monkeypatch.setattr(
        kandinsky_image_sr_image, "model_parallel_is_initialized", lambda: True
    )
    monkeypatch.setattr(kandinsky_image_sr_image, "get_replica_group", lambda: group)
    monkeypatch.setattr(kandinsky_image_sr_image, "load_rgb_pixels", load)
    source = "https://example.test/input.png"
    for group.rank_in_group in (0, 1):
        if fails:
            with pytest.raises(ValueError, match="broken image source"):
                kandinsky_image_sr_image.load_replica_rgb_pixels(source)
        else:
            pixels = kandinsky_image_sr_image.load_replica_rgb_pixels(source)
            torch.testing.assert_close(pixels, expected, rtol=0, atol=0)
    assert requests == [source]


def test_hann_blend_uses_row_major_edge_anchored_tiles() -> None:
    """Restore exact geometry with the release's boundary-aware overlap weights."""
    pixels = torch.zeros((1, 3, 7, 12))
    grid = ImageSRTileGrid(pixels, tile_size=8, upscale_factor=2, overlap=0.25)
    cells = list(grid.cells())
    assert [(cell.top, cell.left) for cell in cells] == [
        (top, left) for top in (0, 3) for left in (0, 3, 6, 8)
    ]

    predictions = (
        (cell, torch.full((1, 3, 8, 8), index / len(cells)))
        for index, cell in enumerate(cells)
    )
    result = grid.blend(predictions, torch.device("cpu"))
    assert result.shape == (1, 3, 14, 24)
    assert result[0, 0, 0, 0].item() == 0
    assert result[0, 0, -1, -1].item() == 0.875
    assert result[0, 0, 7, 6].item() == pytest.approx(0.25)
    assert result[0, 0, 7, 7].item() == pytest.approx(0.3125)


@torch.inference_mode()
def test_vae_tiling_splits_nominal_tile_before_native_decode() -> None:
    """The opt-in reduces the decoder working tile even at the baked size."""
    config = FluxVAEConfig(use_parallel_decode=False)
    config.update_model_arch(
        {
            "act_fn": "silu",
            "block_out_channels": (4, 8),
            "down_block_types": ("DownEncoderBlock2D",) * 2,
            "latent_channels": 4,
            "layers_per_block": 1,
            "mid_block_add_attention": False,
            "norm_num_groups": 2,
            "sample_size": 16,
            "up_block_types": ("UpDecoderBlock2D",) * 2,
            "use_post_quant_conv": False,
            "use_quant_conv": False,
        }
    )
    config.post_init()
    vae = initialize_model(AutoencoderKL, {"config": config}, torch.float32)
    for parameter in vae.parameters():
        parameter.zero_()
    _configure_tiled_vae(vae, output_tile_size=16)
    shapes = []
    vae.decoder.register_forward_pre_hook(
        lambda _module, inputs: shapes.append(inputs[0].shape[-2:])
    )
    pixels = vae.decode(torch.zeros((1, 4, 8, 8)))
    assert pixels.shape == (1, 3, 16, 16)
    assert len(shapes) > 1
    assert max(max(shape) for shape in shapes) == 4

    config.use_parallel_decode = True
    config.parallel_decode_mode = "spatial_shard"
    with pytest.raises(ValueError, match="cannot combine"):
        _configure_tiled_vae(vae, output_tile_size=16)


def test_flash_vae_overlap_preserves_rectangular_latent_and_image() -> None:
    pixels = torch.linspace(0, 1, 80 * 144).reshape(1, 1, 80, 144)

    def encode(tile: torch.Tensor) -> torch.Tensor:
        return tile[..., ::8, ::8].expand(-1, 16, -1, -1)

    def decode(tile: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(
            tile[:, :3], scale_factor=8, mode="nearest"
        )

    latent = kandinsky_image_sr_image.flash_vae_pass(
        encode, pixels, 64, 0.25, encode=True
    )
    torch.testing.assert_close(latent, encode(pixels))
    output = kandinsky_image_sr_image.flash_vae_pass(
        decode, latent, 64, 0.25, encode=False
    )
    torch.testing.assert_close(output, decode(encode(pixels)))
    restored = kandinsky_image_sr_image.flash_color_correction(
        output * 0.5, output * 0.5 + 0.25
    )
    torch.testing.assert_close(restored, output * 0.5 + 0.25)


def test_flash_rejects_mismatched_quantized_layout(tmp_path: Path) -> None:
    path = tmp_path / "flash.safetensors"
    config = {"flash_layout": [[12, 1280]] * 47}
    save_file(
        {"bridge_bias": torch.zeros(1)},
        str(path),
        metadata={"kandinsky-imagesr.transformer_config": json.dumps(config)},
    )
    quant = SimpleNamespace(
        get_name=lambda: "convrot_int8", layer_markers={"projection": {}}
    )
    _validate_flash_weights(
        quant, [str(path)], {**config, "_diffusers_version": "0.41.0"}
    )
    with pytest.raises(ValueError, match="do not match"):
        _validate_flash_weights(quant, [str(path)], {"flash_layout": [[10, 1280]] * 47})
