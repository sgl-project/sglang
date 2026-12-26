# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import dataclass
from pathlib import Path

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType

VIDU_S3_HF_ID = "GensPI/Vidu-S3"

# BF16 T5Gemma-9B encoder footprint: 1.71 GiB shared embedding + 15.5 GiB projections.
_T5GEMMA_EMBEDDING_GB = 1.71
_T5GEMMA_PROJECTIONS_GB = 15.5
_T5GEMMA_TOTAL_GB = _T5GEMMA_EMBEDDING_GB + _T5GEMMA_PROJECTIONS_GB


def fold_text_encoder(server_args) -> bool:
    """Shard T5Gemma across a multi-GPU replica unless the user chose otherwise.

    On the CPU the encoder takes seconds per prompt, which dominates a request;
    folded across the replica it takes tens of milliseconds.
    """
    return server_args.num_gpus > 1 and server_args.encoder_parallel in (
        "auto",
        "fold",
    )


def keep_unfolded_text_encoder_on_gpu(server_args, device) -> bool:
    """Keep unfolded T5Gemma-9B resident on GPU when VRAM fits alongside the DiTs.

    When not folded across multiple GPUs, running T5Gemma-9B on the CPU takes
    multiple seconds per fresh prompt. On single high-VRAM GPUs where the full
    17.21 GiB encoder fits next to the resident pipeline budget, placing it on
    the GPU cuts prompt encoding to tens of milliseconds while keeping 32-48 GiB
    cards safely on the CPU path.
    """
    import torch

    device = torch.device(device)
    if (
        device.type != "cuda"
        or fold_text_encoder(server_args)
        or server_args.performance_mode == "memory"
        or server_args.encoder_parallel == "none"
        or server_args.text_encoder_cpu_offload is True
        or server_args.explicit_residency_mode("text_encoder") is not None
        or server_args.should_configure_layerwise_offload_for_lazy_component(
            "text_encoder"
        )
    ):
        return False
    deployment = server_args.pipeline_config.get_model_deployment_config()
    one_dit_gb = deployment.keep_resident_min_available_gb
    if one_dit_gb is None:
        return False
    extra_dits = tuple(server_args.pipeline_config.extra_dit_components(server_args))
    if server_args.dit_cpu_offload:
        pipeline_gb = float(one_dit_gb)
    else:
        dit_weight_gb = deployment.dit_weight_gb or 0.0
        pipeline_gb = float(one_dit_gb) + len(extra_dits) * (
            dit_weight_gb / (server_args.tp_size or 1)
        )
    # Editing with BCG captures rolling-window graphs across all window depths
    # (~38 GiB extra reserved on 720p clips), so require extra headroom there.
    bcg_extra_gb = (
        38.0
        if server_args.enable_breakable_cuda_graph
        and server_args.pipeline_config.task_type == ModelTaskType.V2V
        else 0.0
    )
    required_gb = pipeline_gb + _T5GEMMA_TOTAL_GB + bcg_extra_gb
    free_bytes, _ = torch.cuda.mem_get_info(device)
    available_gb = (free_bytes + torch.cuda.memory_reserved(device)) / (1024**3)
    return available_gb >= required_gb


def is_vidu_s3_model(model_path: str) -> bool:
    if model_path.rstrip("/").casefold() == VIDU_S3_HF_ID.casefold():
        return True
    index = Path(model_path) / "model_index.json"
    if not index.is_file():
        return False
    try:
        release = json.loads(index.read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(release, dict)
        and release.get("_library") == "vidu-s3"
        and release.get("_class_name") == "ViduS3Pipeline"
    )


@dataclass
class ViduS3PipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.V2V
    skip_input_image_preprocess: bool = True
    should_use_guidance: bool = False
    vae_precision: str = "bf16"
    native_only_components: tuple[str, ...] = (
        "transformer",
        "transformer_2",
        "text_encoder",
        "vae",
        "audio_encoder",
        "audio_vae",
    )

    # Avatar only: renoise the portrait sink KV once the window fills (0 = off),
    # and commit the sink chunks at t=0 after denoising.
    i0_renoise_t: float = 0.0
    sink_clean: bool = True

    # The Mini Editing backbone captures each window step on its second sighting.
    bcg_captures_on_repeat = True

    @staticmethod
    def add_pipeline_cli_args(parser):
        from argparse import BooleanOptionalAction

        group = parser.add_argument_group("Vidu S3")
        group.add_argument(
            "--reference-images",
            nargs="+",
            default=None,
            help="Ordered reference images (Editing: up to two; Avatar: up to three).",
        )
        group.add_argument(
            "--reference-timeline",
            default=None,
            help="Avatar reference image changes as a JSON array or a JSON file.",
        )
        group.add_argument(
            "--i0-renoise-t",
            type=float,
            default=None,
            help="Avatar: noise level of the replacement portrait KV (0 disables it).",
        )
        group.add_argument(
            "--sink-clean",
            action=BooleanOptionalAction,
            default=None,
            help="Avatar: commit the sink KV at t=0 after denoising (default on).",
        )

    def validate_server_args(self, server_args):
        variant = server_args.model_variant
        if variant not in ("avatar-mini", "avatar-pro", "editing-mini", "editing-pro"):
            raise ValueError(
                "Select --model-variant avatar-mini, avatar-pro, editing-mini or editing-pro"
            )
        if server_args.warmup_resolutions is not None:
            raise ValueError(
                "Vidu S3 warms up on a synthetic 720p clip; omit --warmup-resolutions."
            )
        self.task_type = (
            ModelTaskType.S2V if variant.startswith("avatar-") else ModelTaskType.V2V
        )
        if (
            server_args.nnodes != 1
            or server_args.dp_size != 1
            or server_args.pp_size != 1
            or server_args.enable_cfg_parallel
        ):
            raise ValueError("Vidu S3 requires a single local replica")
        if server_args.ring_degree not in (None, 1):
            raise ValueError(
                "Vidu S3 uses sequence-to-head exchange; set --ring-degree 1"
            )
        if server_args.encoder_parallel == "dp":
            raise ValueError(
                "Vidu S3 processes one clip per request; use --encoder-parallel fold for sharded text encoding"
            )
        if variant.endswith("-pro") and (
            server_args.num_gpus not in (1, 2, 4)
            or server_args.tp_size not in (None, 1, server_args.num_gpus)
        ):
            raise ValueError(
                "Vidu S3 Pro runs its four exported weight slices on 1, 2 or 4 GPUs"
            )
        if variant.endswith("-mini") and server_args.num_gpus not in (1, 2, 4):
            raise ValueError("Vidu S3 Mini supports one, two, or four GPUs")

    def get_model_deployment_config(self):
        from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
            ModelDeploymentConfig,
        )

        return ModelDeploymentConfig(
            # The larger (Avatar) refiner has 15.6 GiB of shipped INT8 weights.
            dit_weight_gb=16,
            # One active DiT and the VAE peaked at 26.5 GiB on a single 5090.
            keep_resident_min_available_gb=28,
            auto_auxiliary_layerwise_offload=False,
            auto_enable_cfg_parallel=False,
            supports_cfg_parallel=False,
        )

    def extra_dit_components(self, server_args):
        return ("transformer_2",)

    def resident_component_gb(self, server_args):
        if not fold_text_encoder(server_args):
            # the loader keeps an unfolded T5Gemma on the CPU
            return {"text_encoder": 0.0}
        # bf16 T5Gemma-9B encoder: folding splits its 15.5 GiB of projections,
        # and every GPU keeps the 1.71 GiB embedding whole
        return {
            "text_encoder": _T5GEMMA_EMBEDDING_GB
            + _T5GEMMA_PROJECTIONS_GB / server_args.num_gpus
        }

    def supports_disaggregation(self):
        return False

    def adjust_num_frames(self, num_frames, *, log_adjustment=True):
        return num_frames


def register():
    from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=ViduS3SamplingParams,
        pipeline_config_cls=ViduS3PipelineConfig,
        hf_model_paths=[VIDU_S3_HF_ID],
    )
