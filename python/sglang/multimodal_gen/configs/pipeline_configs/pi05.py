# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType


class _DefaultTokenizerName(str):
    pass


_DEFAULT_TOKENIZER_NAME = _DefaultTokenizerName("google/paligemma-3b-pt-224")


@dataclass
class Pi05PipelineConfig(PipelineConfig):
    """Configuration for OpenPI / LeRobot Pi0.5 action policies."""

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = True
    generator_device: str | None = None

    # OpenPI pi0.5 public checkpoint layout.
    pi05: bool = True
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    max_token_len: int = 200
    action_horizon: int = 50
    # Explicit server-side override for checkpoints whose config.json records a
    # chunk_size that differs from the reference policy recipe.
    action_horizon_override: int | None = None
    action_dim: int = 32
    state_dim: int = 32
    output_action_dim: int = 32
    n_action_steps: int = 50
    default_num_inference_steps: int = 10
    time_embedding_min_period: float = 4e-3
    time_embedding_max_period: float = 4.0
    tokenizer_name: str = _DEFAULT_TOKENIZER_NAME

    image_keys: tuple[str, ...] = (
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    )
    empty_cameras: int = 0
    image_size: tuple[int, int] = (224, 224)

    # Experimental eager completion-boundary execution; scheduler opt-in.
    enable_segmented_actions: bool = False

    enable_global_prefix_cache: bool = False
    enable_prefix_cuda_graph: bool = True
    # Opt-in prompt buckets shared by prefix and action CUDA graphs. Padding
    # changes reduction shapes, so exact prompt lengths remain the default.
    prompt_token_buckets: list[int] = field(default_factory=list)
    prefix_cuda_graph_max_entries: int = 1
    enable_action_cuda_graph: bool = True
    # One graph per exact prompt length, which the discretized robot state moves;
    # 16 held every length seen in closed-loop tests (8-12), ~120 MiB each.
    action_cuda_graph_max_entries: int = 16
    prefix_cache_max_entries: int = 1
    prefix_cache_layout_version: str = "pi05-prefix-v1"
    offload_prefix_image_encoder: bool = False
    offload_prefix_image_encoder_after_embed: bool = False
    offload_prefix_token_embedding: bool = False
    offload_prefix_language_layers: bool = False
    offload_prefix_language_layers_after_prefix: bool = False
    offload_prefix_language_layer_count_after_prefix: int = 0
    offload_prefix_language_layers_empty_cache: bool = True
    offload_action_expert_after_denoise: bool = False
    empty_cache_after_prefix: bool = False

    # Prefix VLM and action expert are separate logical groups. The concrete
    # process-group construction lands with the native model parallel kernels.
    prefix_parallel_strategy: str = "tp"
    action_parallel_strategy: str = "sp"
    parallel_layout_version: str = "pi05-split-prefix-action-v1"

    skip_unused_lm_head: bool = True
    # Online W8A8 INT8 projections (sm80+), applied after BF16 weights load; lossy.
    # Components: "paligemma", "action_expert", "vision", "projector". Empty keeps BF16.
    int8_components: list[str] = field(default_factory=list)
    # Online W8A8 FP8 (E4M3) projections (sm89+), same components and contract; lossy.
    fp8_components: list[str] = field(default_factory=list)
    materialize_dtype: str = "bf16"
    loader_component_map: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "vision_tower": ("paligemma_with_expert.paligemma.model.vision_tower.",),
            "paligemma": ("paligemma_with_expert.paligemma.model.language_model.",),
            "multi_modal_projector": (
                "paligemma_with_expert.paligemma.model.multi_modal_projector.",
            ),
            "action_expert": ("paligemma_with_expert.gemma_expert.",),
            "action_heads": (
                "action_in_proj.",
                "action_out_proj.",
                "time_mlp_in.",
                "time_mlp_out.",
            ),
        }
    )

    def __post_init__(self) -> None:
        self._validate_action_horizon_override()
        if self.action_horizon_override is not None:
            self.action_horizon = self.action_horizon_override
        self._validate_cuda_graph_config()
        self._validate_int8_config()

    def _validate_action_horizon_override(self) -> None:
        if self.action_horizon_override is None:
            return
        if (
            isinstance(self.action_horizon_override, bool)
            or not isinstance(self.action_horizon_override, int)
            or self.action_horizon_override <= 0
        ):
            raise ValueError("action_horizon_override must be a positive integer")

    @staticmethod
    def add_pipeline_cli_args(parser: argparse.ArgumentParser) -> None:
        if any(action.dest == "action_horizon_override" for action in parser._actions):
            return
        parser.add_argument(
            "--action-horizon",
            type=int,
            default=None,
            dest="action_horizon_override",
            help=(
                "Override the action horizon adopted from the checkpoint's "
                "chunk_size. Use 10 for the OpenPI pi05_libero recipe."
            ),
        )

    def _validate_int8_config(self) -> None:
        from sglang.multimodal_gen.runtime.vla.pi05_int8 import (
            validate_int8_components,
            validate_w8a8_components,
        )

        self.int8_components = validate_int8_components(list(self.int8_components))
        self.fp8_components = validate_w8a8_components(
            list(self.fp8_components), "fp8_components"
        )
        if self.int8_components and self.fp8_components:
            raise ValueError("int8_components and fp8_components are exclusive")

    def _validate_cuda_graph_config(self) -> None:
        try:
            buckets = list(self.prompt_token_buckets)
        except TypeError as exc:
            raise ValueError("prompt_token_buckets must contain integers") from exc
        if not all(
            isinstance(bucket, int) and not isinstance(bucket, bool)
            for bucket in buckets
        ):
            raise ValueError("prompt_token_buckets must contain integers")
        if any(bucket <= 0 for bucket in buckets):
            raise ValueError("prompt_token_buckets must contain positive lengths")
        if sorted(set(buckets)) != buckets:
            raise ValueError(
                "prompt_token_buckets must be strictly increasing and unique"
            )
        if buckets and buckets[-1] > self.max_token_len:
            raise ValueError(
                "prompt_token_buckets cannot exceed max_token_len "
                f"({self.max_token_len}), got {buckets[-1]}"
            )
        if self.prefix_cuda_graph_max_entries < 0:
            raise ValueError("prefix_cuda_graph_max_entries must be non-negative")
        if self.action_cuda_graph_max_entries < 0:
            raise ValueError("action_cuda_graph_max_entries must be non-negative")
        self.prompt_token_buckets = buckets

    def validate_server_args(self, server_args: Any) -> None:
        super().validate_server_args(server_args)
        # The HTTP process never loads the model, so it must read the camera
        # layout here; otherwise flat OpenPI camera keys and metadata use defaults.
        from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
            maybe_download_model,
        )

        root = maybe_download_model(
            server_args.model_path,
            force_diffusers_model=False,
            allow_patterns=["config.json"],
            revision=server_args.revision,
        )
        config_path = Path(root) / "config.json"
        if config_path.is_file():
            self.load_checkpoint_config(
                json.loads(config_path.read_text(encoding="utf-8"))
            )

    def load_checkpoint_config(self, payload: dict[str, Any]) -> None:
        """Adopt the camera layout, shapes and recipe of a LeRobot policy config."""
        self.paligemma_variant = payload.get(
            "paligemma_variant", self.paligemma_variant
        )
        self.action_expert_variant = payload.get(
            "action_expert_variant", self.action_expert_variant
        )
        self._validate_action_horizon_override()
        if self.action_horizon_override is None:
            self.action_horizon = int(payload.get("chunk_size", self.action_horizon))
        else:
            self.action_horizon = self.action_horizon_override
        self.n_action_steps = int(payload.get("n_action_steps", self.n_action_steps))
        self.action_dim = int(payload.get("max_action_dim", self.action_dim))
        self.state_dim = int(payload.get("max_state_dim", self.state_dim))
        self.default_num_inference_steps = int(
            payload.get("num_inference_steps", self.default_num_inference_steps)
        )
        self.max_token_len = int(
            payload.get("tokenizer_max_length", self.max_token_len)
        )
        self.time_embedding_min_period = float(
            payload.get("min_period", self.time_embedding_min_period)
        )
        self.time_embedding_max_period = float(
            payload.get("max_period", self.time_embedding_max_period)
        )
        if "image_resolution" in payload:
            resolution = tuple(payload["image_resolution"])
            self.image_size = (int(resolution[0]), int(resolution[1]))
        image_keys = []
        for key, feature in (payload.get("input_features") or {}).items():
            if feature.get("type") == "VISUAL":
                image_keys.append(key.rsplit(".", 1)[-1])
            elif feature.get("type") == "STATE":
                shape = feature.get("shape") or []
                if shape:
                    self.state_dim = int(shape[0])
        self.empty_cameras = int(payload.get("empty_cameras", 0) or 0)
        image_keys.extend(f"empty_camera_{i}" for i in range(self.empty_cameras))
        if image_keys:
            self.image_keys = tuple(image_keys)
        action_feature = (payload.get("output_features") or {}).get("action") or {}
        action_shape = action_feature.get("shape") or []
        if action_shape:
            self.output_action_dim = int(action_shape[0])

    def check_pipeline_config(self) -> None:
        super().check_pipeline_config()
        self._validate_cuda_graph_config()
        if self.enable_segmented_actions and self.offload_action_expert_after_denoise:
            raise ValueError(
                "Segmented actions do not support per-request action offload"
            )

    def prefix_cuda_graph_available(self) -> bool:
        return bool(
            not self.enable_segmented_actions
            and self.enable_prefix_cuda_graph
            and self.prefix_cuda_graph_max_entries > 0
            and not any(
                (
                    self.offload_prefix_image_encoder,
                    self.offload_prefix_image_encoder_after_embed,
                    self.offload_prefix_token_embedding,
                    self.offload_prefix_language_layers,
                    self.offload_prefix_language_layers_after_prefix,
                    self.offload_prefix_language_layer_count_after_prefix > 0,
                    self.empty_cache_after_prefix,
                )
            )
        )

    def action_cuda_graph_available(self) -> bool:
        return bool(
            not self.enable_segmented_actions
            and self.enable_action_cuda_graph
            and self.action_cuda_graph_max_entries > 0
            and not self.offload_action_expert_after_denoise
        )

    def supports_dynamic_batching(self):
        return True

    def supports_native_grouped_requests(self):
        return True

    def supports_openpi_endpoint(self) -> bool:
        return True

    def estimate_request_cost(self, batch) -> float:
        return float(
            self.action_horizon * self.action_dim * self.default_num_inference_steps
        )


def register():
    from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=Pi05SamplingParams,
        pipeline_config_cls=Pi05PipelineConfig,
        hf_model_paths=[
            "lerobot/pi05_base",
            "lerobot/pi05_libero_base",
        ],
        model_detectors=[
            lambda hf_id: "pi05" in hf_id.lower(),
            lambda hf_id: "pi0.5" in hf_id.lower(),
        ],
    )
