# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors import safe_open
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import (
    Pi05PipelineConfig,
    _DefaultTokenizerName,
)
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    sequence_model_parallel_all_gather,
    tensor_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_parallel_world_size,
    get_sequence_parallel_world_size,
    get_sp_parallel_rank,
    get_tp_world_size,
    get_ulysses_parallel_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    set_default_torch_dtype,
    skip_init_modules,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_model
from sglang.multimodal_gen.runtime.models.vlas.pi05_core import (
    Pi05CoreModel,
    Pi05DenoiseCondition,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import set_mixed_precision_policy
from sglang.multimodal_gen.runtime.vla.cuda_graph import (
    VLADenoiseGraphRunner,
    VLADenoiseGraphSignature,
    VLAPrefixGraphRunner,
    VLAPrefixGraphSignature,
    VLATensorGraphRunner,
)
from sglang.multimodal_gen.runtime.vla.observation import (
    VLAObservationBatch,
    tensor_fingerprint,
)
from sglang.multimodal_gen.runtime.vla.parallel import (
    broadcast_tensor_from_rank,
    get_vla_split_group,
)
from sglang.multimodal_gen.runtime.vla.pi05.prompt_bucketing import (
    bucket_prompt_tokens,
    effective_token_length,
    select_prompt_token_bucket,
)
from sglang.multimodal_gen.runtime.vla.pi05.ragged import (
    VLARaggedDenoiseRunner,
    ragged_attention_available,
)
from sglang.multimodal_gen.runtime.vla.pi05.rtc import (
    Pi05RTCGuidance,
    rtc_guidance_weight,
    rtc_guided_velocity,
)
from sglang.multimodal_gen.runtime.vla.prefix_cache import (
    PrefixContext,
    VLADensePrefixCache,
    VLAPrefixCacheManager,
)

logger = init_logger(__name__)


@dataclass
class Pi05CheckpointManifest:
    model_path: str
    safetensor_files: list[str] = field(default_factory=list)
    skipped_lm_head_keys: list[str] = field(default_factory=list)


class Pi05ActionExpert(nn.Module):
    def __init__(self, config: Pi05PipelineConfig, core_model: Pi05CoreModel):
        super().__init__()
        self.config = config
        self.core_model = core_model

    def forward(
        self,
        prefix_context: PrefixContext,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        *,
        action_position_offset: int = 0,
        denoise_layout: tuple[torch.Tensor | None, torch.Tensor] | None = None,
        condition: Pi05DenoiseCondition | None = None,
    ) -> torch.Tensor:
        return self.core_model.denoise_step(
            prefix_context.prefix_pad_masks,
            prefix_context.past_key_values,
            x_t,
            timestep,
            bool(prefix_context.layout.get("full_attention", False)),
            action_position_offset=action_position_offset,
            denoise_layout=denoise_layout,
            condition=condition,
        )


class Pi05PolicyModel(nn.Module):
    _ROLE_COMPONENTS = {
        "all": None,
        "prefix": {"vision_tower", "paligemma", "multi_modal_projector"},
        "action": {"action_expert", "action_heads"},
        "idle": set(),
    }
    _FUSED_WEIGHT_MAPPINGS = (
        (".self_attn.qkv_proj.", ".self_attn.q_proj.", "q"),
        (".self_attn.qkv_proj.", ".self_attn.k_proj.", "k"),
        (".self_attn.qkv_proj.", ".self_attn.v_proj.", "v"),
        (".mlp.gate_up_proj.", ".mlp.gate_proj.", 0),
        (".mlp.gate_up_proj.", ".mlp.up_proj.", 1),
    )

    def __init__(
        self,
        config: Pi05PipelineConfig,
        *,
        model_path: str,
        device: torch.device,
        dtype: torch.dtype,
        manifest: Pi05CheckpointManifest,
        quantization_config: dict | None = None,
    ):
        super().__init__()
        self.config = config
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.manifest = manifest
        self.runtime_role = self._resolve_runtime_role()
        mp_policy = MixedPrecisionPolicy(
            dtype,
            dtype,
            dtype,
            cast_forward_inputs=False,
        )
        set_mixed_precision_policy(
            param_dtype=dtype,
            reduce_dtype=dtype,
            output_dtype=dtype,
            mp_policy=mp_policy,
        )
        prefix_tensor_parallel = self._should_use_prefix_tensor_parallel()
        with set_default_torch_dtype(dtype), skip_init_modules():
            self.core_model = Pi05CoreModel(
                config,
                runtime_role=self.runtime_role,
                prefix_tensor_parallel=prefix_tensor_parallel,
            )
        self._fp8_projection_names = []
        if quantization_config is not None:
            from sglang.multimodal_gen.runtime.vla.pi05.quantization import (
                replace_projections,
                validate_quantization_config,
            )

            components = validate_quantization_config(quantization_config)
            if not self._supports_resident_quantization(
                config=config,
                device=device,
                dtype=dtype,
                prefix_tensor_parallel=prefix_tensor_parallel,
                min_capability=(8, 9),
            ):
                raise ValueError(
                    "Pi0.5 ModelOpt FP8 requires single-GPU resident BF16 inference"
                )
            self._fp8_projection_names = replace_projections(
                self.core_model, components, quantized=True
            )
        self.core_model.eval()
        self._init_graph_runners()
        if device.type == "cuda":
            if self._use_componentwise_empty_init():
                self._componentwise_empty_init()
            else:
                self._to_empty_preserve_buffers(self.core_model, device=device)
                self._set_prefix_output_device()
                self._move_offloaded_prefix_modules_to_empty_cpu()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._load_weights()
            torch.cuda.empty_cache()
        else:
            self._load_weights()
            self.core_model.to(device)
            self._set_prefix_output_device()
        if self._fp8_projection_names:
            from sglang.multimodal_gen.runtime.vla.pi05.quantization import (
                finalize_fp8_weights,
            )

            finalize_fp8_weights(self.core_model, self._fp8_projection_names)
        self._w8a8_projection_names = self._quantize_w8a8_projections(
            config=config,
            device=device,
            dtype=dtype,
            prefix_tensor_parallel=prefix_tensor_parallel,
        )
        if self.runtime_role != "all":
            logger.info("Pi05 split runtime role on rank: %s", self.runtime_role)
        self.action_expert = Pi05ActionExpert(config, self.core_model)

    def _init_graph_runners(self) -> None:
        config = self.config
        evict_graphs_on_miss = self._prompt_token_bucketing_enabled()
        self.prefix_graph_runner = VLAPrefixGraphRunner(
            enabled=self._prefix_cuda_graph_enabled(),
            max_entries=config.prefix_cuda_graph_max_entries,
            evict_on_miss=evict_graphs_on_miss,
        )
        self.graph_runner = VLADenoiseGraphRunner(
            enabled=config.action_cuda_graph_available(),
            max_entries=config.action_cuda_graph_max_entries,
            # Measured on RTX 5090: a recapture adds ~13 ms to one request, an
            # eager denoise adds ~33 ms to every request whose prefix length missed.
            evict_on_miss=True,
        )
        self.loop_graph_runner = VLATensorGraphRunner(
            "action_loop",
            enabled=(
                config.enable_action_loop_cuda_graph
                and config.action_cuda_graph_available()
            ),
            max_entries=config.action_cuda_graph_max_entries,
            evict_on_miss=evict_graphs_on_miss,
        )
        self._action_loop_schedule_key = None
        self._action_loop_schedule = None
        self._ragged_runner: VLARaggedDenoiseRunner | None = None

    def clear_inference_caches(self) -> None:
        """Invalidate captured addresses and timestep conditioning before refit."""
        self.prefix_graph_runner.clear()
        self.graph_runner.clear()
        self.loop_graph_runner.clear()
        self._action_loop_schedule_key = None
        self._action_loop_schedule = None
        self._ragged_runner = None

    def _apply(self, fn, recurse=True):
        self.clear_inference_caches()
        return super()._apply(fn, recurse=recurse)

    def train(self, mode=True):
        if mode:
            self.clear_inference_caches()
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self.clear_inference_caches()
        return super().load_state_dict(*args, **kwargs)

    def _supports_resident_quantization(
        self,
        *,
        config: Pi05PipelineConfig,
        device: torch.device,
        dtype: torch.dtype,
        prefix_tensor_parallel: bool,
        min_capability: tuple[int, int],
    ) -> bool:
        return not (
            self.runtime_role != "all"
            or prefix_tensor_parallel
            or (
                model_parallel_is_initialized()
                and get_sequence_parallel_world_size() > 1
            )
            or any(
                value
                for key, value in vars(config).items()
                if key.startswith("offload_") and not key.endswith("empty_cache")
            )
            or device.type != "cuda"
            or current_platform.is_rocm()
            or torch.cuda.get_device_capability(device) < min_capability
            or dtype != torch.bfloat16
        )

    def _quantize_w8a8_projections(
        self,
        *,
        config: Pi05PipelineConfig,
        device: torch.device,
        dtype: torch.dtype,
        prefix_tensor_parallel: bool,
    ) -> list[str]:
        if config.fp8_components:
            label, components, min_capability = "FP8", config.fp8_components, (8, 9)
        elif config.int8_components:
            label, components, min_capability = "INT8", config.int8_components, (8, 0)
        else:
            return []
        if self._fp8_projection_names:
            raise ValueError(
                f"Pi0.5 online {label} cannot be combined with a ModelOpt FP8 checkpoint"
            )
        if not self._supports_resident_quantization(
            config=config,
            device=device,
            dtype=dtype,
            prefix_tensor_parallel=prefix_tensor_parallel,
            min_capability=min_capability,
        ):
            raise ValueError(
                f"Pi0.5 online {label} requires single-GPU resident BF16 inference "
                f"on sm{min_capability[0]}{min_capability[1]}+"
            )
        from sglang.multimodal_gen.runtime.vla.pi05.int8 import (
            quantize_projections_fp8,
            quantize_projections_int8,
        )

        quantize = (
            quantize_projections_fp8 if label == "FP8" else quantize_projections_int8
        )
        names = quantize(self.core_model, components)
        torch.cuda.empty_cache()
        logger.info(
            "Pi05 %s W8A8: quantized %d projections in %s",
            label,
            len(names),
            components,
        )
        return names

    def _should_use_prefix_tensor_parallel(self) -> bool:
        if self.runtime_role not in ("all", "prefix"):
            return False
        if self.config.prefix_parallel_strategy != "tp":
            return False
        if get_vla_split_group() is not None:
            return False
        if not model_parallel_is_initialized():
            return False
        return get_tp_world_size() > 1

    def _prefix_cuda_graph_enabled(self) -> bool:
        if (
            not self.config.prefix_cuda_graph_available()
            or self.device.type != "cuda"
            or self.runtime_role not in ("all", "prefix")
            or self._prefix_tensor_parallel_enabled()
        ):
            return False
        return True

    def _prompt_token_bucketing_enabled(self) -> bool:
        graph_path_available = (
            self._prefix_cuda_graph_enabled()
            or self.config.action_cuda_graph_available()
        )
        if (
            not self.config.prompt_token_buckets
            or not graph_path_available
            or self.device.type != "cuda"
            or self.runtime_role not in ("all", "prefix")
            or self._prefix_tensor_parallel_enabled()
        ):
            return False
        # Action SP currently requires a full-attention prefix, while prompt
        # buckets introduce padding masks.
        return get_vla_split_group() is None

    @staticmethod
    def _to_empty_preserve_buffers(module: nn.Module, *, device: torch.device) -> None:
        buffers = {
            name: buffer.detach().clone().to(device=device)
            for name, buffer in module.named_buffers(recurse=True)
        }
        module.to_empty(device=device)
        for name, buffer in buffers.items():
            if "." in name:
                parent_name, buffer_name = name.rsplit(".", 1)
                parent = module.get_submodule(parent_name)
            else:
                parent = module
                buffer_name = name
            parent._buffers[buffer_name] = buffer

    def _use_componentwise_empty_init(self) -> bool:
        prefix_offload = (
            self.config.offload_prefix_image_encoder
            or self.config.offload_prefix_image_encoder_after_embed
            or self.config.offload_prefix_token_embedding
            or self.config.offload_prefix_language_layers
            or self.config.offload_prefix_language_layers_after_prefix
            or self.config.offload_prefix_language_layer_count_after_prefix > 0
        )
        return (
            self.runtime_role in ("all", "prefix") and prefix_offload
        ) or self._offload_action_expert_between_requests()

    def _prefix_language_phase_offload_layer_count(self, layer_count: int) -> int:
        if self.config.offload_prefix_language_layers_after_prefix:
            return layer_count
        return min(
            max(self.config.offload_prefix_language_layer_count_after_prefix, 0),
            layer_count,
        )

    def _componentwise_empty_init(self) -> None:
        logger.info(
            "Pi05 componentwise empty init enabled for runtime role %s",
            self.runtime_role,
        )
        self._to_empty_preserve_buffers(self.core_model, device=torch.device("cpu"))
        paligemma = self.core_model.paligemma_with_expert.paligemma
        if paligemma is not None:
            language_model = paligemma.model.language_model
            self._to_empty_preserve_buffers(
                language_model.rotary_emb,
                device=self.device,
            )
            self._to_empty_preserve_buffers(language_model.norm, device=self.device)

            if (
                self.config.offload_prefix_image_encoder
                or self.config.offload_prefix_image_encoder_after_embed
            ):
                self._to_empty_preserve_buffers(
                    paligemma.model.vision_tower,
                    device=torch.device("cpu"),
                )
                self._to_empty_preserve_buffers(
                    paligemma.model.multi_modal_projector,
                    device=torch.device("cpu"),
                )
            else:
                self._to_empty_preserve_buffers(
                    paligemma.model.vision_tower,
                    device=self.device,
                )
                self._to_empty_preserve_buffers(
                    paligemma.model.multi_modal_projector,
                    device=self.device,
                )

            if self.config.offload_prefix_token_embedding:
                self._to_empty_preserve_buffers(
                    language_model.embed_tokens,
                    device=torch.device("cpu"),
                )
            else:
                self._to_empty_preserve_buffers(
                    language_model.embed_tokens,
                    device=self.device,
                )

            phase_layer_count = self._prefix_language_phase_offload_layer_count(
                len(language_model.layers)
            )
            if self.config.offload_prefix_language_layers:
                self._to_empty_preserve_buffers(
                    language_model.layers,
                    device=torch.device("cpu"),
                )
                language_model.configure_layerwise_cpu_offload(
                    compute_device=self.device,
                    empty_cache=self.config.offload_prefix_language_layers_empty_cache,
                )
            elif phase_layer_count:
                for i, layer in enumerate(language_model.layers):
                    self._to_empty_preserve_buffers(
                        layer,
                        device=(
                            torch.device("cpu")
                            if i < phase_layer_count
                            else self.device
                        ),
                    )
            else:
                self._to_empty_preserve_buffers(
                    language_model.layers,
                    device=self.device,
                )

            self._set_prefix_output_device()
        action_device = (
            torch.device("cpu")
            if self._offload_action_expert_between_requests()
            else self.device
        )
        self._move_action_modules_to_empty_device(action_device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _move_action_modules_to_empty_device(self, device: torch.device) -> None:
        gemma_expert = self.core_model.paligemma_with_expert.gemma_expert
        if gemma_expert is not None:
            self._to_empty_preserve_buffers(gemma_expert, device=device)
        for module in (
            self.core_model.action_in_proj,
            self.core_model.action_out_proj,
            self.core_model.time_mlp_in,
            self.core_model.time_mlp_out,
        ):
            if module is not None:
                self._to_empty_preserve_buffers(module, device=device)

    def _offload_action_expert_between_requests(self) -> bool:
        return (
            self.runtime_role == "all"
            and self.device.type == "cuda"
            and self.config.offload_action_expert_after_denoise
        )

    def _move_action_modules_to_device(self, device: torch.device) -> None:
        gemma_expert = self.core_model.paligemma_with_expert.gemma_expert
        if gemma_expert is not None:
            gemma_expert.to(device)
        for module in (
            self.core_model.action_in_proj,
            self.core_model.action_out_proj,
            self.core_model.time_mlp_in,
            self.core_model.time_mlp_out,
        ):
            if module is not None:
                module.to(device)

    def _set_prefix_output_device(self) -> None:
        paligemma_with_expert = self.core_model.paligemma_with_expert
        if paligemma_with_expert.paligemma is not None:
            paligemma_with_expert.set_prefix_output_device(self.device)

    def _move_offloaded_prefix_modules_to_empty_cpu(self) -> None:
        paligemma = self.core_model.paligemma_with_expert.paligemma
        if paligemma is None:
            return
        cpu = torch.device("cpu")
        if (
            self.config.offload_prefix_image_encoder
            or self.config.offload_prefix_image_encoder_after_embed
        ):
            self._to_empty_preserve_buffers(
                paligemma.model.vision_tower,
                device=cpu,
            )
            self._to_empty_preserve_buffers(
                paligemma.model.multi_modal_projector,
                device=cpu,
            )
        if self.config.offload_prefix_token_embedding:
            self._to_empty_preserve_buffers(
                paligemma.model.language_model.embed_tokens,
                device=cpu,
            )
        language_model = paligemma.model.language_model
        phase_layer_count = self._prefix_language_phase_offload_layer_count(
            len(language_model.layers)
        )
        if self.config.offload_prefix_language_layers:
            self._to_empty_preserve_buffers(language_model.layers, device=cpu)
            language_model.configure_layerwise_cpu_offload(
                compute_device=self.device,
                empty_cache=self.config.offload_prefix_language_layers_empty_cache,
            )
        elif phase_layer_count:
            for layer in language_model.layers[:phase_layer_count]:
                self._to_empty_preserve_buffers(layer, device=cpu)

    @staticmethod
    def _resolve_runtime_role() -> str:
        split = get_vla_split_group()
        if split is None:
            return "all"
        if split.is_prefix_rank and split.is_action_rank:
            return "all"
        if split.is_prefix_rank:
            return "prefix"
        if split.is_action_rank:
            return "action"
        return "idle"

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        config: Pi05PipelineConfig,
        *,
        dtype: torch.dtype | None = None,
    ) -> Pi05PolicyModel:
        dtype = dtype or cls._dtype_from_config(config.materialize_dtype)
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Pi05 supports bf16 or fp32 weights, got {dtype}")
        local_path = maybe_download_model(
            model_path,
            force_diffusers_model=False,
            allow_patterns=["*.json", "*.model", "*.safetensors", "*.txt"],
        )
        cls._apply_checkpoint_tokenizer(local_path, config)
        config_path = Path(local_path) / "config.json"
        quantization_config = None
        if config_path.exists():
            with config_path.open(encoding="utf-8") as f:
                checkpoint_config = json.load(f)
            config.load_checkpoint_config(checkpoint_config)
            quantization_config = checkpoint_config.get("quantization_config")
        device = torch.device(current_platform.device_type)
        manifest = cls._inspect_checkpoint(local_path, config)
        logger.info(
            "Loaded Pi05 checkpoint manifest from %s (%d safetensors, %d skipped lm_head tensors)",
            local_path,
            len(manifest.safetensor_files),
            len(manifest.skipped_lm_head_keys),
        )
        return cls(
            config,
            model_path=local_path,
            device=device,
            dtype=dtype,
            manifest=manifest,
            quantization_config=quantization_config,
        )

    @staticmethod
    def _dtype_from_config(dtype_name: str) -> torch.dtype:
        name = (dtype_name or "bf16").lower()
        if name in ("bf16", "bfloat16"):
            return torch.bfloat16
        if name in ("fp16", "float16", "half"):
            return torch.float16
        if name in ("fp32", "float32"):
            return torch.float32
        raise ValueError(f"Unsupported Pi05 dtype: {dtype_name}")

    _TOKENIZER_ARTIFACT_FILES = (
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "spiece.model",
        "vocab.json",
        "sentencepiece.bpe.model",
    )

    @staticmethod
    def _apply_checkpoint_tokenizer(
        model_path: str,
        config: Pi05PipelineConfig,
    ) -> None:
        if isinstance(config.tokenizer_name, _DefaultTokenizerName):
            processor_path = Path(model_path) / "policy_preprocessor.json"
            try:
                if processor_path.is_file():
                    with processor_path.open(encoding="utf-8") as f:
                        payload = json.load(f)
                    steps = payload.get("steps") if isinstance(payload, dict) else None
                    if isinstance(steps, list):
                        model_root: Path | None = None
                        for step in steps:
                            if not isinstance(step, dict):
                                continue
                            artifacts = step.get("artifacts")
                            if not isinstance(artifacts, dict):
                                continue
                            name = artifacts.get("tokenizer_name")
                            if not isinstance(name, str) or not name or "\x00" in name:
                                continue
                            rel = Path(name)
                            if rel.is_absolute():
                                continue
                            if model_root is None:
                                model_root = Path(model_path).resolve()
                            candidate = (model_root / rel).resolve()
                            if (
                                candidate.is_relative_to(model_root)
                                and candidate.is_dir()
                                and any(
                                    (candidate / fname).is_file()
                                    for fname in Pi05PolicyModel._TOKENIZER_ARTIFACT_FILES
                                )
                            ):
                                config.tokenizer_name = str(candidate)
                                break
            except Exception as e:
                logger.warning(
                    "Ignoring LeRobot processor config %s: %s", processor_path, e
                )

    @staticmethod
    def _inspect_checkpoint(
        model_path: str,
        config: Pi05PipelineConfig,
    ) -> Pi05CheckpointManifest:
        path = Path(model_path)
        weight_files = set(path.glob("*.safetensors"))
        default = Pi05PipelineConfig()
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            processor_path = path / name
            try:
                if processor_path.is_file():
                    with processor_path.open(encoding="utf-8") as f:
                        processor = json.load(f)
                    state_files = weight_files & {
                        path / step["state_file"]
                        for step in processor.get("steps", [])
                        if step.get("state_file")
                    }
                    for state_file in state_files:
                        with safe_open(state_file, framework="pt", device="cpu") as f:
                            keys = f.keys()
                        if any(
                            Pi05PolicyModel._component_for_source_key(key, default)
                            is not None
                            for key in keys
                        ):
                            raise ValueError(f"{state_file.name} holds model weights")
                    weight_files -= state_files
            except Exception as e:
                logger.warning(
                    "Ignoring LeRobot processor config %s: %s", processor_path, e
                )
        # LeRobot stores normalization state beside the neural network weights.
        # Its pre/postprocessor files can contain the same tensor names.
        safetensor_files = sorted(str(p) for p in weight_files)
        skipped_lm_head_keys: list[str] = []

        for filename in safetensor_files:
            with safe_open(filename, framework="pt", device="cpu") as f:
                for key in f.keys():
                    if (
                        config.skip_unused_lm_head
                        and key == "paligemma_with_expert.gemma_expert.lm_head.weight"
                    ):
                        skipped_lm_head_keys.append(key)

        return Pi05CheckpointManifest(
            model_path=model_path,
            safetensor_files=safetensor_files,
            skipped_lm_head_keys=skipped_lm_head_keys,
        )

    @staticmethod
    def _candidate_weight_keys(key: str) -> list[str]:
        if key.startswith("model."):
            key = key[len("model.") :]
        if key.startswith("PaligemmaWithExpert."):
            key = key.replace("PaligemmaWithExpert.", "paligemma_with_expert.", 1)
        if key.startswith("action_time_mlp_in."):
            key = key.replace("action_time_mlp_in.", "time_mlp_in.", 1)
        elif key.startswith("action_time_mlp_out."):
            key = key.replace("action_time_mlp_out.", "time_mlp_out.", 1)
        if key.startswith("state_proj."):
            return []
        if key == "paligemma_with_expert.gemma_expert.lm_head.weight":
            return []

        candidates = [key]
        replacements = {
            ".vision_tower.vision_model.": ".vision_tower.",
            ".self_attn.out_proj.": ".self_attn.proj.",
            ".paligemma.language_model.": ".paligemma.model.language_model.",
            ".paligemma.vision_tower.": ".paligemma.model.vision_tower.",
            ".paligemma.multi_modal_projector.": (
                ".paligemma.model.multi_modal_projector."
            ),
        }
        for old, new in replacements.items():
            for candidate in list(candidates):
                if old in candidate:
                    candidates.append(candidate.replace(old, new))

        if key in {
            "paligemma_with_expert.paligemma.lm_head.weight",
            "paligemma_with_expert.paligemma.model.lm_head.weight",
        }:
            candidates.append(
                "paligemma_with_expert.paligemma.model.language_model."
                "embed_tokens.weight"
            )
        return list(dict.fromkeys(candidates))

    @staticmethod
    def _component_for_source_key(key: str, config: Pi05PipelineConfig) -> str | None:
        if key in {
            "paligemma_with_expert.paligemma.lm_head.weight",
            "paligemma_with_expert.paligemma.model.lm_head.weight",
        }:
            return "paligemma"
        candidates = Pi05PolicyModel._candidate_weight_keys(key)
        if not candidates:
            return None
        for component, prefixes in config.loader_component_map.items():
            if any(
                candidate.startswith(prefix)
                for candidate in candidates
                for prefix in prefixes
            ):
                return component
        return None

    def _should_load_source_key(self, key: str) -> bool:
        components = self._ROLE_COMPONENTS[self.runtime_role]
        if components is None:
            return True
        component = self._component_for_source_key(key, self.config)
        return component in components

    def _should_read_source_key(self, key: str) -> bool:
        return self._should_load_source_key(key) and bool(
            self._candidate_weight_keys(key)
        )

    @classmethod
    def _candidate_target_weights(cls, source_key: str) -> list[tuple[str, Any | None]]:
        candidates = []
        for candidate in cls._candidate_weight_keys(source_key):
            candidates.append((candidate, None))
            for target_name, weight_name, shard_id in cls._FUSED_WEIGHT_MAPPINGS:
                if weight_name in candidate:
                    candidates.append(
                        (candidate.replace(weight_name, target_name), shard_id)
                    )
        return list(dict.fromkeys(candidates))

    def _resolve_target_weight(
        self,
        source_key: str,
        target_state: dict[str, torch.Tensor],
        target_params: dict[str, nn.Parameter],
    ) -> tuple[str, Any | None] | None:
        candidates = self._candidate_target_weights(source_key)
        if not candidates:
            return None
        for candidate, shard_id in candidates:
            if candidate in target_params or candidate in target_state:
                return candidate, shard_id
        return None

    @staticmethod
    def _target_tensor_for_key(
        target_key: str,
        target_state: dict[str, torch.Tensor],
        target_params: dict[str, nn.Parameter],
    ) -> torch.Tensor:
        target = target_params.get(target_key)
        if target is not None:
            return target
        return target_state[target_key]

    @staticmethod
    def _load_tensor_to_target(
        target: torch.Tensor,
        tensor: torch.Tensor,
        shard_id: Any | None,
    ) -> bool:
        if tensor.dtype != target.dtype:
            tensor = tensor.to(dtype=target.dtype)
        weight_loader = getattr(target, "weight_loader", None)
        if weight_loader is not None:
            if shard_id is None:
                weight_loader(target, tensor)
            else:
                weight_loader(target, tensor, shard_id)
            return True
        if tuple(target.shape) != tuple(tensor.shape):
            return False
        target.copy_(tensor, non_blocking=target.device.type == "cuda")
        return True

    def _should_stream_weights_to_gpu(
        self,
        target_state: dict[str, torch.Tensor],
        target_params: dict[str, nn.Parameter],
    ) -> bool:
        if self.device.type != "cuda":
            return False

        has_weight = False
        for filename in self.manifest.safetensor_files:
            with safe_open(filename, framework="pt", device="cpu") as f:
                for source_key in f.keys():
                    if not self._should_read_source_key(source_key):
                        continue
                    target_weight = self._resolve_target_weight(
                        source_key,
                        target_state,
                        target_params,
                    )
                    if target_weight is None:
                        continue
                    target_key, _ = target_weight
                    has_weight = True
                    target = self._target_tensor_for_key(
                        target_key,
                        target_state,
                        target_params,
                    )
                    if target.device.type != "cuda":
                        return False
        return has_weight

    def _cpu_weights_iterator(self) -> Iterator[tuple[str, torch.Tensor]]:
        for filename in self.manifest.safetensor_files:
            with safe_open(filename, framework="pt", device="cpu") as f:
                for source_key in f.keys():
                    if self._should_read_source_key(source_key):
                        yield source_key, f.get_tensor(source_key)

    def _load_weights(self) -> None:
        self.clear_inference_caches()
        target_state = self.core_model.state_dict()
        target_params = dict(self.core_model.named_parameters())
        loaded_keys: set[str] = set()
        unexpected = 0
        mismatched = 0
        stream_to_gpu = self._should_stream_weights_to_gpu(
            target_state,
            target_params,
        )
        checkpoint_load_device = self.device if stream_to_gpu else torch.device("cpu")
        weight_load_plan = WeightLoadPlan(checkpoint_load_device=checkpoint_load_device)
        if stream_to_gpu:
            logger.info(
                "Pi05 weight load streams safetensors directly to %s",
                weight_load_plan.checkpoint_load_device,
            )

        with torch.no_grad():
            if stream_to_gpu:
                weights = safetensors_weights_iterator(
                    self.manifest.safetensor_files,
                    weight_load_plan=weight_load_plan,
                    key_filter=self._should_read_source_key,
                    clone_streamed_tensors=False,
                )
            else:
                weights = self._cpu_weights_iterator()

            for source_key, tensor in weights:
                target_weight = self._resolve_target_weight(
                    source_key,
                    target_state,
                    target_params,
                )
                if target_weight is None:
                    unexpected += 1
                    continue
                target_key, shard_id = target_weight
                if target_key.endswith(".weight") and target_key[:-7] in getattr(
                    self, "_fp8_projection_names", []
                ):
                    if shard_id is not None or tensor.dtype != torch.float8_e4m3fn:
                        raise ValueError(
                            "Pi0.5 FP8 requires fused E4M3 checkpoint weights"
                        )
                target = self._target_tensor_for_key(
                    target_key,
                    target_state,
                    target_params,
                )
                if not self._load_tensor_to_target(target, tensor, shard_id):
                    mismatched += 1
                    continue
                loaded_keys.add(target_key)

        missing = [key for key in target_state if key not in loaded_keys]
        if missing or mismatched:
            raise RuntimeError(
                f"Pi05 weight load failed: {len(missing)} missing weights, "
                f"{mismatched} mismatched weights. Running a robot policy with "
                "uninitialized or partially loaded weights is unsafe."
            )
        if unexpected:
            logger.warning(
                "Pi05 weight load: %d loaded, %d unexpected",
                len(loaded_keys),
                unexpected,
            )
        else:
            logger.info("Pi05 weights loaded successfully")

    def build_prefix_cache_key(
        self,
        observation: VLAObservationBatch,
        *,
        bucket_prompt: bool = False,
    ) -> str:
        camera_order = tuple(observation.metadata.get("camera_order", ()))
        image_hashes = {
            name: tensor_fingerprint(observation.images[name]) for name in camera_order
        }
        masks = {
            name: bool(mask.item()) for name, mask in observation.image_masks.items()
        }
        token_len = effective_token_length(observation.token_masks)
        tokens = (
            observation.tokens[:, :token_len] if token_len > 0 else observation.tokens
        )
        token_masks = (
            observation.token_masks[:, :token_len]
            if token_len > 0
            else observation.token_masks
        )
        model_revision = os.path.basename(os.path.normpath(self.model_path))
        bucketing_enabled = bucket_prompt and self._prompt_token_bucketing_enabled()
        prompt_bucket = (
            select_prompt_token_bucket(token_len, self.config.prompt_token_buckets)
            if bucketing_enabled
            else None
        )
        if prompt_bucket is not None:
            prompt_layout = f"bucket-{prompt_bucket}"
        elif bucketing_enabled:
            prompt_layout = "bucket-miss-exact"
        else:
            prompt_layout = "exact"
        return VLAPrefixCacheManager.make_key(
            model_revision=model_revision,
            tokenizer_id=f"{self.config.paligemma_variant}:{self.config.max_token_len}",
            camera_order=camera_order,
            image_hashes=image_hashes,
            token_digest=tensor_fingerprint(tokens),
            token_mask_digest=tensor_fingerprint(token_masks),
            masks=masks,
            positions_version=(
                f"{self.config.prefix_cache_layout_version}:{prompt_layout}"
            ),
            dtype=str(self.dtype).replace("torch.", ""),
            parallel_layout_version=self.config.parallel_layout_version,
            cache_namespace="pi05",
        )

    def _prefix_language_model(self) -> nn.Module | None:
        paligemma = self.core_model.paligemma_with_expert.paligemma
        if paligemma is None:
            return None
        return paligemma.model.language_model

    def _prefix_tensor_parallel_enabled(self) -> bool:
        language_model = self._prefix_language_model()
        return language_model is not None and language_model.tensor_parallel

    def _prefix_kv_requires_tp_gather(self) -> bool:
        language_model = self._prefix_language_model()
        if language_model is None or not language_model.tensor_parallel:
            return False
        if not language_model.layers:
            return False
        attn = language_model.layers[0].self_attn
        return attn.total_num_key_value_heads > attn.num_key_value_heads

    def _materialize_prefix_kv_for_action(
        self,
        past_key_values: VLADensePrefixCache,
    ) -> VLADensePrefixCache:
        if not self._prefix_kv_requires_tp_gather():
            return past_key_values
        return VLADensePrefixCache(
            tuple(
                (
                    tensor_model_parallel_all_gather(keys.contiguous(), dim=1),
                    tensor_model_parallel_all_gather(values.contiguous(), dim=1),
                    sliding_window,
                )
                for keys, values, sliding_window in past_key_values
            )
        )

    def encode_prefix(
        self,
        observation: VLAObservationBatch,
        *,
        use_cuda_graph: bool = True,
        bucket_prompt: bool | None = None,
    ) -> PrefixContext:
        camera_order = tuple(observation.metadata.get("camera_order", ()))
        images = [
            observation.images[name].to(self.device, dtype=torch.float32)
            for name in camera_order
        ]
        image_masks = [
            observation.image_masks[name].to(self.device) for name in camera_order
        ]
        if bucket_prompt is None:
            bucket_prompt = use_cuda_graph
        use_prompt_bucket = bucket_prompt and self._prompt_token_bucketing_enabled()
        if use_prompt_bucket:
            tokens_cpu, token_masks_cpu, token_len, prompt_bucket = (
                bucket_prompt_tokens(
                    observation.tokens,
                    observation.token_masks,
                    self.config.prompt_token_buckets,
                )
            )
        else:
            token_len = effective_token_length(observation.token_masks)
            prompt_bucket = None
            if 0 < token_len < observation.tokens.shape[1]:
                tokens_cpu = observation.tokens[:, :token_len]
                token_masks_cpu = observation.token_masks[:, :token_len]
            else:
                tokens_cpu = observation.tokens
                token_masks_cpu = observation.token_masks
        prompt_bucket_miss = use_prompt_bucket and prompt_bucket is None
        preserve_token_shape = token_len > 0 or prompt_bucket is not None
        tokens = tokens_cpu.to(self.device)
        token_masks = token_masks_cpu.to(self.device)
        # Use one masked control flow for every logical length in a bucket.
        prefix_full_attention_hint = (
            False
            if prompt_bucket is not None
            else (
                all(
                    bool(observation.image_masks[name].all().item())
                    for name in camera_order
                )
                and bool(token_masks_cpu.all().item())
            )
        )

        image_count = len(images)
        graph_inputs = tuple([*images, *image_masks, tokens, token_masks])

        def encode(current_inputs: tuple[torch.Tensor, ...]) -> PrefixContext:
            current_images = list(current_inputs[:image_count])
            current_image_masks = list(current_inputs[image_count : 2 * image_count])
            current_tokens = current_inputs[-2]
            current_token_masks = current_inputs[-1]
            past_key_values, prefix_pad_masks, full_attention, camera_token_counts = (
                self.core_model.encode_prefix(
                    current_images,
                    current_image_masks,
                    current_tokens,
                    current_token_masks,
                    prefix_full_attention_hint=prefix_full_attention_hint,
                    tokens_trimmed=preserve_token_shape,
                    return_camera_token_counts=True,
                )
            )
            past_key_values = self._materialize_prefix_kv_for_action(past_key_values)
            return PrefixContext(
                past_key_values=past_key_values,
                prefix_pad_masks=prefix_pad_masks,
                prefix_len=prefix_pad_masks.shape[1],
                layout={
                    "full_attention": full_attention,
                    "prompt_token_bucket": prompt_bucket,
                    "cuda_graph_eligible": not prompt_bucket_miss,
                    "camera_token_counts": camera_token_counts,
                },
            )

        if (
            not use_cuda_graph
            or not self.prefix_graph_runner.enabled
            or observation.batch_size != 1
            or prompt_bucket_miss
        ):
            return encode(graph_inputs)

        signature = VLAPrefixGraphSignature(
            batch_size=observation.batch_size,
            input_shapes=tuple(tuple(tensor.shape) for tensor in graph_inputs),
            input_dtypes=tuple(
                str(tensor.dtype).replace("torch.", "") for tensor in graph_inputs
            ),
            static_layout=(
                image_count,
                prefix_full_attention_hint,
                preserve_token_shape,
                prompt_bucket,
            ),
            parallel_layout=self.config.parallel_layout_version,
        )
        return self.prefix_graph_runner.capture_or_run(
            signature,
            encode,
            graph_inputs,
        )

    def sample_noise(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return torch.randn(
            batch_size,
            self.config.action_horizon,
            self.config.action_dim,
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )

    def denoise_step(
        self,
        prefix_context: PrefixContext,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        *,
        use_cuda_graph: bool = True,
        action_position_offset: int = 0,
        action_sp_enabled: bool = False,
        denoise_layout: tuple[torch.Tensor | None, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if not use_cuda_graph or not prefix_context.layout.get(
            "cuda_graph_eligible", True
        ):
            return self.action_expert(
                prefix_context,
                x_t,
                timestep,
                action_position_offset=action_position_offset,
                denoise_layout=denoise_layout,
            )
        parallel_layout = self.config.parallel_layout_version
        if action_sp_enabled:
            parallel_layout = (
                f"{parallel_layout}:action_sp"
                f":rank{get_sp_parallel_rank()}:offset{action_position_offset}"
            )
        signature = VLADenoiseGraphSignature(
            batch_size=x_t.shape[0],
            prefix_len=prefix_context.prefix_len,
            prefix_full_attention=bool(
                prefix_context.layout.get("full_attention", False)
            ),
            action_horizon=x_t.shape[1],
            action_dim=x_t.shape[2],
            dtype=str(x_t.dtype).replace("torch.", ""),
            parallel_layout=parallel_layout,
        )

        def step_fn(
            current_prefix_context: PrefixContext,
            current_x_t: torch.Tensor,
            current_timestep: torch.Tensor,
        ) -> torch.Tensor:
            return self.action_expert(
                current_prefix_context,
                current_x_t,
                current_timestep,
                action_position_offset=action_position_offset,
                denoise_layout=denoise_layout,
            )

        return self.graph_runner.capture_or_run(
            signature,
            step_fn,
            prefix_context,
            x_t,
            timestep,
        )

    def _can_use_action_sequence_parallel(
        self,
        prefix_context: PrefixContext | None,
        action_horizon: int,
    ) -> bool:
        split = get_vla_split_group()
        if split is None or not split.uses_action_sp:
            return False
        if self.runtime_role not in ("all", "action"):
            return False
        if self._offload_action_expert_between_requests():
            return False
        if prefix_context is None or not bool(
            prefix_context.layout.get("full_attention", False)
        ):
            return False
        if not model_parallel_is_initialized():
            return False
        try:
            sp_world_size = get_sequence_parallel_world_size()
            ulysses_world_size = get_ulysses_parallel_world_size()
            ring_world_size = get_ring_parallel_world_size()
        except AssertionError:
            return False
        if sp_world_size <= 1 or ulysses_world_size <= 1 or ring_world_size != 1:
            return False
        action_expert = self.core_model.paligemma_with_expert.gemma_expert
        if action_expert is None:
            return False
        num_heads = action_expert.model.config.num_attention_heads
        return action_horizon % sp_world_size == 0 and num_heads % sp_world_size == 0

    def should_run_action_denoise(
        self,
        prefix_context: PrefixContext | None,
    ) -> bool:
        split = get_vla_split_group()
        if split is None:
            return True
        if self._can_use_action_sequence_parallel(
            prefix_context,
            self.config.action_horizon,
        ):
            return split.is_action_rank
        return split.rank == split.action_root

    def action_parallel_info(
        self,
        prefix_context: PrefixContext | None,
    ) -> dict[str, Any]:
        split = get_vla_split_group()
        if split is None:
            return {
                "split_group": False,
                "runtime_role": self.runtime_role,
                "action_sequence_parallel": False,
            }
        return {
            "split_group": True,
            "runtime_role": self.runtime_role,
            "world_size": split.group.world_size,
            "prefix_root": split.prefix_root,
            "action_root": split.action_root,
            "action_ranks": list(split.action_ranks),
            "action_sequence_parallel": self._can_use_action_sequence_parallel(
                prefix_context,
                self.config.action_horizon,
            ),
        }

    def _broadcast_initial_action_state(
        self,
        x_t: torch.Tensor | None,
    ) -> torch.Tensor:
        split = get_vla_split_group()
        if split is None:
            if x_t is None:
                raise RuntimeError("Pi05 action state is missing on single-rank run")
            return x_t
        x_t = broadcast_tensor_from_rank(
            x_t,
            split,
            src=split.action_root,
            device=self.device,
        )
        if x_t is None:
            raise RuntimeError("Pi05 action state broadcast returned None")
        return x_t

    def _shard_action_sequence(self, x_t: torch.Tensor) -> tuple[torch.Tensor, int]:
        sp_world_size = get_sequence_parallel_world_size()
        sp_rank = get_sp_parallel_rank()
        local_len = x_t.shape[1] // sp_world_size
        start = sp_rank * local_len
        end = start + local_len
        return x_t[:, start:end].contiguous(), start

    def _sample_actions_loop_graph(
        self, prefix_context: PrefixContext, noise: torch.Tensor, num_steps: int
    ) -> torch.Tensor:
        # Copy mutable prefix K/V and masks once per loop to avoid stale observations.
        layers = tuple(prefix_context.past_key_values)
        sliding_windows = tuple(layer[2] for layer in layers)
        full_attention = bool(prefix_context.layout.get("full_attention", False))
        prefix_len = prefix_context.prefix_len
        schedule = None
        if self.config.enable_action_time_cache:
            schedule_key = (num_steps, noise.shape[0], noise.device, noise.dtype)
            if schedule_key != self._action_loop_schedule_key:
                # Clear graphs before replacing the schedule they captured.
                self.loop_graph_runner.clear()
                timesteps = torch.linspace(
                    1.0,
                    1.0 / num_steps,
                    num_steps,
                    dtype=torch.float32,
                    device=noise.device,
                )
                self._action_loop_schedule = tuple(
                    self.core_model.prepare_denoise_condition(
                        value.expand(noise.shape[0])
                    )
                    for value in timesteps
                )
                self._action_loop_schedule_key = schedule_key
            schedule = self._action_loop_schedule
        inputs = (noise, prefix_context.prefix_pad_masks) + tuple(
            tensor for keys, values, _ in layers for tensor in (keys, values)
        )

        def integrate(initial_noise, prefix_masks, *kv):
            context = PrefixContext(
                past_key_values=VLADensePrefixCache(
                    (kv[2 * i], kv[2 * i + 1], window)
                    for i, window in enumerate(sliding_windows)
                ),
                prefix_pad_masks=prefix_masks,
                prefix_len=prefix_len,
                layout={"full_attention": full_attention},
            )
            x_t = initial_noise.clone()
            denoise_layout = self.core_model.prepare_denoise_layout(
                prefix_masks, x_t, full_attention
            )
            # Match the step runner's FP32 linspace and in-place alpha update.
            timesteps = torch.linspace(
                1.0,
                1.0 / num_steps,
                num_steps,
                dtype=torch.float32,
                device=x_t.device,
            )
            for index, value in enumerate(timesteps):
                velocity = self.action_expert(
                    context,
                    x_t,
                    value.expand(x_t.shape[0]),
                    denoise_layout=denoise_layout,
                    condition=None if schedule is None else schedule[index],
                )
                x_t.add_(velocity, alpha=-1.0 / num_steps)
            return (x_t,)

        (output,) = self.loop_graph_runner.run(
            integrate,
            inputs,
            key=(
                num_steps,
                prefix_len,
                full_attention,
                sliding_windows,
                schedule is not None,
            ),
        )
        # A caller may retain this action chunk across subsequent graph replays.
        return output.clone()

    def _compact_action_prefix(
        self,
        observation: VLAObservationBatch,
        context: PrefixContext,
    ) -> PrefixContext:
        camera_tokens = context.layout.get("camera_token_counts", ())
        cache = context.past_key_values
        if (
            len(camera_tokens) < 3
            or not isinstance(cache, VLADensePrefixCache)
            or not cache
            or not cache[0][0].is_cuda
            or not current_platform.is_cuda()
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return context

        camera_order = observation.metadata["camera_order"]
        third_camera_mask = observation.image_masks[camera_order[2]]
        if not third_camera_mask.is_cpu or third_camera_mask.any().item():
            return context

        # Retain partial tiles so the surviving tokens keep their positions in
        # the key tiles used by the fused attention kernels.
        tile_size = 128
        camera_start = sum(camera_tokens[:2])
        camera_end = camera_start + camera_tokens[2]
        start = (camera_start + tile_size - 1) // tile_size * tile_size
        end = camera_end // tile_size * tile_size
        length = context.prefix_len
        if start >= end:
            return context

        def retain_tokens(tensor: torch.Tensor, dim: int) -> torch.Tensor:
            return torch.cat(
                (tensor.narrow(dim, 0, start), tensor.narrow(dim, end, length - end)),
                dim=dim,
            )

        removed = end - start
        remaining_camera_tokens = (
            *camera_tokens[:2],
            camera_tokens[2] - removed,
            *camera_tokens[3:],
        )
        prompt_len = length - sum(camera_tokens)
        prompt_mask = observation.token_masks[:, :prompt_len]
        masks = [
            observation.image_masks[camera]
            for camera, count in zip(camera_order, remaining_camera_tokens, strict=True)
            if count
        ]
        masks.append(prompt_mask)

        # Only false entries are removed, so action positions still start
        # after the same number of visible prefix tokens.
        return replace(
            context,
            past_key_values=VLADensePrefixCache(
                (retain_tokens(key, -2), retain_tokens(value, -2), window)
                for key, value, window in cache
            ),
            prefix_pad_masks=retain_tokens(context.prefix_pad_masks, -1),
            prefix_len=length - removed,
            layout={
                **context.layout,
                "camera_token_counts": remaining_camera_tokens,
                # A prompt bucket can extend beyond the host mask.
                "full_attention": prompt_mask.shape[1] == prompt_len
                and all(mask.is_cpu and mask.all().item() for mask in masks),
            },
        )

    def sample_actions(
        self,
        observation: VLAObservationBatch,
        prefix_context: PrefixContext,
        *,
        noise: torch.Tensor | None,
        num_steps: int,
        use_cuda_graph: bool = True,
        generator: torch.Generator | None = None,
        rtc_guidance: Pi05RTCGuidance | None = None,
    ) -> torch.Tensor:
        if rtc_guidance is not None:
            # Guidance needs each step's velocity on the host process. Reject
            # the paths that would otherwise drop it silently.
            if observation.batch_size != 1:
                raise ValueError("pi0.5 RTC guidance supports one observation")
            if get_vla_split_group() is not None:
                raise ValueError("pi0.5 RTC guidance does not support split VLA stages")
            # The action graph covers only denoise_step. Guidance and the Euler
            # update run after replay on the same stream, and read the graph's
            # static output before the next replay overwrites it.
        offload_action = self._offload_action_expert_between_requests()
        if offload_action:
            self._move_action_modules_to_device(self.device)
            use_cuda_graph = False

        split = get_vla_split_group()
        action_sp_enabled = self._can_use_action_sequence_parallel(
            prefix_context,
            self.config.action_horizon,
        )
        if rtc_guidance is not None and action_sp_enabled:
            raise ValueError(
                "pi0.5 RTC guidance does not support action sequence parallelism"
            )
        if split is None or split.rank == split.action_root:
            x_t = noise
            if x_t is None:
                x_t = self.sample_noise(observation.batch_size, generator=generator)
            else:
                x_t = x_t.to(device=self.device, dtype=torch.float32).clone()
        else:
            x_t = None
        if action_sp_enabled:
            x_t = self._broadcast_initial_action_state(x_t)
        elif x_t is None:
            raise RuntimeError("Pi05 action fallback must run on the action root")
        action_position_offset = 0
        if action_sp_enabled:
            x_t, action_position_offset = self._shard_action_sequence(x_t)

        if split is None and observation is not None:
            prefix_context = self._compact_action_prefix(observation, prefix_context)

        full_attention = bool(prefix_context.layout.get("full_attention", False))
        graph_enabled = (
            use_cuda_graph
            and self.graph_runner.enabled
            and prefix_context.layout.get("cuda_graph_eligible", True)
        )
        if (
            graph_enabled
            # RTC corrects each velocity before the Euler update. The full-loop
            # graph only implements unguided integration.
            and rtc_guidance is None
            and self.loop_graph_runner.enabled
            and split is None
            and not action_sp_enabled
            and not (
                model_parallel_is_initialized()
                and (get_tp_world_size() > 1 or get_sequence_parallel_world_size() > 1)
            )
        ):
            return self._sample_actions_loop_graph(prefix_context, x_t, num_steps)
        denoise_layout = None
        if not graph_enabled:
            denoise_layout = self.core_model.prepare_denoise_layout(
                prefix_context.prefix_pad_masks,
                x_t,
                full_attention,
                action_position_offset=action_position_offset,
            )

        dt = -1.0 / num_steps
        timesteps = torch.linspace(
            1.0,
            1.0 / num_steps,
            num_steps,
            dtype=torch.float32,
            device=self.device,
        )
        if rtc_guidance is not None:
            rtc_target, rtc_weights = rtc_guidance.prepare(x_t)
            # Same float32 schedule on the host, so guidance adds no device sync.
            rtc_times = torch.linspace(
                1.0, 1.0 / num_steps, num_steps, dtype=torch.float32
            ).tolist()
        for step, timestep_value in enumerate(timesteps):
            timestep = timestep_value.expand(observation.batch_size)
            velocity = self.denoise_step(
                prefix_context,
                x_t,
                timestep,
                use_cuda_graph=use_cuda_graph,
                action_position_offset=action_position_offset,
                action_sp_enabled=action_sp_enabled,
                denoise_layout=denoise_layout,
            )
            if rtc_guidance is not None:
                velocity = rtc_guided_velocity(
                    x_t,
                    velocity,
                    rtc_times[step],
                    rtc_target,
                    rtc_weights,
                    rtc_guidance_weight(
                        rtc_times[step], rtc_guidance.max_guidance_weight
                    ),
                )
            x_t.add_(velocity, alpha=dt)
        if action_sp_enabled:
            x_t = sequence_model_parallel_all_gather(x_t.contiguous(), dim=1)
        if offload_action:
            self._move_action_modules_to_device(torch.device("cpu"))
            torch.cuda.empty_cache()
        return x_t

    def ragged_actions_supported(self, prefix_context: PrefixContext) -> bool:
        """Whether a batch can denoise over ragged prefixes without padding."""
        key = next(iter(prefix_context.past_key_values))[0]
        return (
            self.runtime_role == "all"
            and get_vla_split_group() is None
            and not self._offload_action_expert_between_requests()
            and key.dtype in (torch.bfloat16, torch.float16)
            and ragged_attention_available(key.device)
        )

    def _ragged_denoise_runner(self, batch_size: int) -> VLARaggedDenoiseRunner:
        runner = self._ragged_runner
        if runner is None or runner.max_batch_size < batch_size:
            vision = (
                self.core_model.paligemma_with_expert.paligemma.config.vision_config
            )
            tokens_per_camera = (vision.image_size // vision.patch_size) ** 2
            longest = (
                len(self.config.image_keys) * tokens_per_camera
                + self.config.max_token_len
                + self.config.action_horizon
            )
            expert = self.core_model.paligemma_with_expert.gemma_expert.model.config
            runner = VLARaggedDenoiseRunner(
                num_layers=expert.num_hidden_layers,
                kv_heads=expert.num_key_value_heads,
                head_dim=expert.head_dim,
                stride=-(-longest // 64) * 64,
                action_len=self.config.action_horizon,
                # The default grouped batch cap; a larger group reallocates once.
                max_batch_size=max(batch_size, 8),
                dtype=self.dtype,
                device=self.device,
                use_cuda_graph=self.graph_runner.enabled,
            )
            self._ragged_runner = runner
        return runner

    @torch.inference_mode()
    def ragged_denoise(
        self,
        prefix_context: PrefixContext,
        x_t: torch.Tensor,
        timesteps: list[torch.Tensor],
        dts: list[float],
        *,
        use_cuda_graph: bool = True,
    ) -> torch.Tensor:
        """Run one Euler step per entry of ``timesteps`` (each ``[batch]``) on ``x_t`` in place."""
        batch_size = x_t.shape[0]
        runner = self._ragged_denoise_runner(batch_size)
        cache = runner.cache(batch_size)
        cache.load(prefix_context)
        position_ids = cache.action_position_ids()

        def step(current_cache, current_positions, current_x, current_t):
            return self.core_model.denoise_step(
                None,
                current_cache,
                current_x,
                current_t,
                denoise_layout=(None, current_positions),
            )

        uniform_dt = dts[0] if all(dt == dts[0] for dt in dts) else None
        for timestep in timesteps:
            if use_cuda_graph:
                velocity = runner.step(step, cache, position_ids, x_t, timestep)
            else:
                velocity = step(cache, position_ids, x_t, timestep)
            if uniform_dt is not None:
                x_t.add_(velocity, alpha=uniform_dt)
            else:
                for row, dt in enumerate(dts):
                    x_t[row : row + 1].add_(velocity[row : row + 1], alpha=dt)
        return x_t

    def sample_actions_ragged(
        self,
        prefix_context: PrefixContext,
        *,
        noise: torch.Tensor | None,
        num_steps: int,
        use_cuda_graph: bool = True,
    ) -> torch.Tensor:
        """Denoise a grouped batch whose rows keep their own prefix lengths."""
        batch_size = prefix_context.prefix_pad_masks.shape[0]
        x_t = (
            self.sample_noise(batch_size)
            if noise is None
            else noise.to(device=self.device, dtype=torch.float32).clone()
        )
        timesteps = torch.linspace(
            1.0, 1.0 / num_steps, num_steps, dtype=torch.float32, device=self.device
        )
        return self.ragged_denoise(
            prefix_context,
            x_t,
            [t.expand(batch_size) for t in timesteps],
            [-1.0 / num_steps] * batch_size,
            use_cuda_graph=use_cuda_graph,
        )

    def warmup_actions(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.config.action_horizon,
            self.config.action_dim,
            device=self.device,
            dtype=torch.float32,
        )


__all__ = [
    "Pi05ActionExpert",
    "Pi05CheckpointManifest",
    "Pi05PolicyModel",
]
