# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Inspired by SGLang: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/server_args.py
"""The arguments of sglang-diffusion Inference."""

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import tempfile
from dataclasses import field
from enum import Enum
from typing import TYPE_CHECKING, Any, List, Optional

import addict
import msgspec
import yaml

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.attention_roles import (
    AttentionRole,
    split_component_role_key,
)
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import (
    LTX2PipelineConfig,
    is_ltx23_native_variant,
)
from sglang.multimodal_gen.configs.quantization.nunchaku import NunchakuSVDQuantArgs
from sglang.multimodal_gen.configs.quantization.qvg_kv import QVGKVQuantArgs
from sglang.multimodal_gen.configs.sample.lora import parse_lora_paths
from sglang.multimodal_gen.configs.utils import expand_path_fields
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.layers.quantization.configs.nunchaku_config import (
    NunchakuConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import BYTES_PER_GB
from sglang.multimodal_gen.runtime.loader.weights.source import (
    is_explicit_weight_file_reference,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    LAYERWISE_OFFLOAD_ALL_COMPONENTS,
    LAYERWISE_OFFLOAD_DIT_GROUP,
    LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_VAE_GROUP,
    RESIDENCY_LIFETIME_ALIASES,
    RESIDENCY_LIFETIME_PERMANENT,
    RESIDENCY_LIFETIME_STAGE,
    RESIDENCY_LIFETIMES,
    RESIDENCY_POLICIES,
    RESIDENCY_POLICY_LEADING,
    cpu_offload_component_matches,
    is_dit_component_name,
    is_image_encoder_component_name,
    is_legacy_dit_offload_component_name,
    is_text_encoder_component_name,
    is_vae_component_name,
    layerwise_component_matches_any_selection,
    normalize_cpu_offload_components,
    normalize_layerwise_offload_components,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    COMPONENT_RESIDENCY_MODES,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
    normalize_component_residency,
    resolve_component_residency_mode,
    resolve_diffusers_pipeline_offload,
)
from sglang.multimodal_gen.runtime.managers.scheduler_components.request_watchdog import (
    parse_request_time_limits,
)
from sglang.multimodal_gen.runtime.observability.logging import (
    _sanitize_for_logging,
    configure_logger,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.server_args.auto_tune import (
    PERFORMANCE_MODES,
    ServerArgsAutoTuner,
    proposed_encoder_folding,
)
from sglang.multimodal_gen.runtime.server_args.disagg import DisaggServerArgsMixin
from sglang.multimodal_gen.runtime.utils.argparse import (
    FlexibleArgumentParser,
    StoreBoolean,
)
from sglang.multimodal_gen.runtime.utils.common import (
    is_port_available,
    normalize_gpu_ids,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision_types import PRECISION_TO_TYPE
from sglang.srt.environ import envs as srt_envs
from sglang.srt.environ import validate_env_values
from sglang.srt.multimodal.media_io import configure_media_url_security
from sglang.srt.utils.network import is_valid_ipv6_address

logger = init_logger(__name__)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
        HostPinBudget,
    )

LTX2_TWO_STAGE_DEVICE_MODES = ("original", "resident")
LTX2_TWO_STAGE_DEVICE_MODE_CHOICES = LTX2_TWO_STAGE_DEVICE_MODES
LTX2_TWO_STAGE_PIPELINE_NAMES = ("LTX2TwoStagePipeline", "LTX2TwoStageHQPipeline")
# H200-class GPUs (>=130 GiB total) can usually keep both LTX2 DiTs resident.
LTX2_RESIDENT_AUTO_ENABLE_MEM_GB = 130
LORA_MERGE_MODES = ("auto", "merge", "dynamic")
MAX_SCHEDULER_RPC_TIMEOUT_S = 2_147_483
# Mirrors AttentionBackend.supports_ring_rotation; the name-level check
# runs before backend classes are importable on every platform.
RING_CAPABLE_ATTENTION_BACKENDS = ("fa", "sage_attn", "aiter")
_DIT_KV_HEAD_ATTRS = (
    "num_key_value_heads",
    "num_kv_heads",
    "num_query_groups",
    "n_kv_heads",
    "kvheads",
)


def _normalize_ltx2_two_stage_device_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    return mode.lower()


def is_ltx2_two_stage_pipeline_name(pipeline_class_name: str | None) -> bool:
    return pipeline_class_name in LTX2_TWO_STAGE_PIPELINE_NAMES


def _infer_direct_constructor_explicit_arg_names(server_args) -> set[str]:
    explicit_arg_names: set[str] = set()
    for attr in dataclasses.fields(server_args):
        if not attr.init or attr.name == "_explicit_arg_names":
            continue

        value = getattr(server_args, attr.name)
        if attr.default is not dataclasses.MISSING:
            default = attr.default
        elif attr.default_factory is not dataclasses.MISSING:
            default = attr.default_factory()
        else:
            explicit_arg_names.add(attr.name)
            continue

        if value != default:
            explicit_arg_names.add(attr.name)

    return explicit_arg_names


def _normalize_component_precisions(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("component_precisions must be a mapping")

    normalized: dict[str, str] = {}
    for component, precision in value.items():
        component_name = str(component).strip().replace("-", "_")
        precision_name = str(precision).strip().lower()
        if not component_name or precision_name not in PRECISION_TO_TYPE:
            raise ValueError(
                "Component precision entries require a component and one of "
                f"{sorted(PRECISION_TO_TYPE)}"
            )
        normalized[component_name] = precision_name
    return normalized


class Backend(str, Enum):
    """
    Enumeration for different model backends.
    - AUTO: Automatically select backend (prefer sglang native, fallback to diffusers)
    - SGLANG: Use sglang's native optimized implementation
    - DIFFUSERS: Use vanilla diffusers pipeline (supports all diffusers models)
    """

    AUTO = "auto"
    SGLANG = "sglang"
    DIFFUSERS = "diffusers"

    @classmethod
    def from_string(cls, value: str) -> "Backend":
        """Convert string to Backend enum."""
        try:
            return cls(value.lower())
        except ValueError:
            raise ValueError(
                f"Invalid backend: {value}. Must be one of: {', '.join([m.value for m in cls])}"
            ) from None

    @classmethod
    def choices(cls) -> list[str]:
        """Get all available choices as strings for argparse."""
        return [backend.value for backend in cls]


WARMUP_MODES = ("off", "request", "server")

# Default prompt sequence-length buckets for breakable CUDA graph (BCG) padding.
# Prompt-conditioning is padded up to the smallest bucket that fits so prompts
# of different lengths share one captured graph.
DEFAULT_BCG_TEXT_BUCKETS = (64, 128, 256, 512, 1024)

# Setups validated with breakable CUDA graphs: pipeline config -> lowercase repo
# names of its checkpoints. None validates every checkpoint of the config: its
# weights are local paths, so selecting the pipeline is the opt-in.
BCG_VALIDATED_CHECKPOINTS: dict[str, tuple[str, ...] | None] = {
    "AnimaPipelineConfig": ("anima-base-v1.0-diffusers",),
    "Flux2KleinPipelineConfig": ("flux.2-klein-4b", "flux.2-klein-9b"),
    "Flux3ImagePipelineConfig": None,
    "FluxPipelineConfig": ("flux.1-dev",),
    "GlmImagePipelineConfig": ("glm-image",),
    "Ideogram4DistilledPipelineConfig": ("ideogram-v4-fast", "ideogram-v4-instant"),
    "Ideogram4PipelineConfig": ("ideogram-4", "ideogram-4-fp8", "ideogram-4-nf4"),
    "JoyEchoPipelineConfig": ("joyai-echo",),
    "LTX2PipelineConfig": ("ltx-2",),
    "LTX23PipelineConfig": ("ltx-2.3",),
    "LTX25PipelineConfig": ("ltx-2.5-diffusers",),
    "LongCatImageEditPipelineConfig": ("longcat-image-edit-turbo",),
    "LongCatImagePipelineConfig": ("longcat-image",),
    "MingImageLayerPipelineConfig": ("ming-image-0.1-design-layer",),
    "MingImagePipelineConfig": ("ming-image-0.1-design",),
    "MiniMaxH3ImagePipelineConfig": ("minimax-h3-image",),
    "MiniMaxH3PipelineConfig": ("minimax-h3",),
    "NomasPipelineConfig": ("hy-nomas",),
    "QwenImage21PipelineConfig": ("qwen-image-2.1",),
    "QwenImagePipelineConfig": ("qwen-image", "qwen-image-2512"),
    "SanaPipelineConfig": ("sana1.5_1.6b_1024px_diffusers",),
    "SanaVideo2PipelineConfig": ("sana-video_2.0_5b_720p",),
    "SanaVideoPipelineConfig": ("sana-video_2b_480p_diffusers",),
    "ZImagePipelineConfig": ("z-image", "z-image-turbo"),
}
# A checkpoint is matched by name alone, under whichever config resolves it.
_BCG_VALIDATED_CHECKPOINT_NAMES = frozenset(
    name for names in BCG_VALIDATED_CHECKPOINTS.values() for name in names or ()
)


def _bcg_checkpoint_names(model_ref: str | None) -> set[str]:
    if not model_ref:
        return set()

    normalized = str(model_ref).strip().rstrip("/").lower()
    names = {os.path.basename(normalized)}

    if "models--" in normalized:
        hf_cache_repo = normalized.split("models--", 1)[1].split("/", 1)[0]
        names.add(hf_cache_repo.rsplit("--", 1)[-1])

    return names


class _ResolvedParallelism(msgspec.Struct, frozen=True):
    tp_size: int
    dp_size: int
    cfg_parallel_degree: int
    enable_cfg_parallel: bool
    sp_degree: int
    auto_cfg_enabled: bool = False
    auto_cfg_disabled: bool = False


@dataclasses.dataclass
class ServerArgs(DisaggServerArgsMixin):
    # Model and path configuration (for convenience)
    model_path: str
    model_subfolder: str | None = None
    model_variant: str | None = None

    # explicit model ID override (e.g. "Qwen-Image")
    model_id: str | None = None

    # served model name exposed via /v1/models and generation responses
    served_model_name: str | None = None

    action_session_gpu_budget_mib: int | None = None

    # Model backend (sglang native or diffusers)
    backend: Backend = Backend.AUTO

    # Attention
    attention_backend: str = None
    # Time the viable attention backends on the model's own tensors during
    # warmup and keep the fastest per layer. Off by default: it has only been
    # measured on sm90 and sm12x.
    enable_attention_backend_autotune: bool = False
    attention_backend_config: addict.Dict | None = None
    component_attention_backends: dict[str, str] | str | None = field(
        default_factory=dict
    )
    _requested_component_attention_backends: dict[str, str] | None = field(
        default=None, repr=False, compare=False
    )
    # Role-qualified overrides (``<component>.<role>``) live in their own map so
    # ``component_attention_backends`` stays a plain component -> backend dict for
    # every consumer that looks a component up by name.
    component_attention_backend_roles: dict[str, dict[str, str]] = field(
        default_factory=dict
    )
    _requested_component_attention_backend_roles: dict[str, dict[str, str]] | None = (
        field(default=None, repr=False, compare=False)
    )
    cache_dit_config: str | dict[str, Any] | None = (
        None  # cache-dit config for diffusers
    )

    # Distributed executor backend
    nccl_port: Optional[int] = None
    enable_nccl_nvls: bool = False

    # HuggingFace specific parameters
    trust_remote_code: bool = False
    revision: str | None = None

    # Parallelism
    num_gpus: int = 1
    performance_mode: str = "auto"
    base_gpu_id: int = 0
    gpu_ids: list[int] | None = None
    enable_topology_aware_placement: bool = field(default=False, kw_only=True)
    # i-th entry: NUMA node of the worker on local GPU i; None auto-detects
    numa_node: list[int] | None = None
    # cross-node: num_gpus is the total world size across all nodes; each
    # node runs num_gpus // nnodes local GPU workers (mirrors srt's
    # tp_size_per_node convention)
    nnodes: int = 1
    node_rank: int = 0
    dist_init_addr: str | None = None
    tp_size: Optional[int] = None
    enable_async_tp: bool = field(default=False, kw_only=True)
    # DiT blocks split across stages; each stage keeps its own tp/sp/cfg layout
    pp_size: int = 1
    sp_degree: Optional[int] = None
    # sequence parallelism
    ulysses_degree: Optional[int] = None
    ring_degree: Optional[int] = None
    # rows split inside attention, exchanged with one K/V all-gather instead
    # of Ulysses a2a or ring rotation; auto-assigned at sp_degree=2 when no SP
    # degree is set explicitly
    kv_gather_degree: Optional[int] = None
    # whether the SP split was auto-assigned (lets layers fall back per call)
    sp_split_auto: bool = False
    # data parallelism
    # number of data parallelism groups
    dp_size: int = 1
    # cfg parallel (None = auto-decide based on num_gpus)
    enable_cfg_parallel: Optional[bool] = None
    # number of GPUs in each CFG parallel group (None = auto, 1 = disabled, N > 1 = enabled)
    cfg_parallel_degree: Optional[int] = None

    # encoder layout across a multi-rank replica: auto | fold | dp | replicate
    # (see --encoder-parallel); fold shards the weights at load time, so it is
    # mutually exclusive with dp/replicate for the lifetime of the model
    encoder_parallel: str = "auto"

    hsdp_replicate_dim: int = 1
    hsdp_shard_dim: Optional[int] = None
    dist_timeout: int | None = 3600  # 1 hour
    scheduler_rpc_timeout: int | None = None

    pipeline_config: PipelineConfig = field(default_factory=PipelineConfig, repr=False)

    # Pipeline override
    pipeline_class_name: str | None = (
        None  # Override pipeline class from model_index.json
    )

    # LoRA parameters
    # (Wenxuan) prefer to keep it here instead of in pipeline config to not make it complicated.
    lora_path: str | None = None
    lora_nickname: str = "default"  # for swapping adapters in the pipeline
    lora_scale: float = 1.0  # LoRA scale for merging (e.g., 0.125 for Hyper-SD)
    lora_alpha: int | None = None  # Override training alpha when metadata omits it
    lora_merge_mode: str = "auto"
    lora_weight_name: str | None = None
    # Adapters requests may select by name (NAME=PATH); loaded on first use.
    lora_paths: list[str] | None = None
    # Let requests load LoRA paths nobody registered (trusted clients only).
    allow_request_lora_paths: bool = False
    # LoRA adapters held in device memory at once; the least recently used
    # request adapter is evicted to load another.
    max_device_loras: int = 8

    # Component path overrides (key = model_index.json component name, value = path)
    component_paths: dict[str, str] = field(default_factory=dict)
    # Exact weight-file overrides retain the base component configuration.
    component_weights_paths: dict[str, str] = field(default_factory=dict)
    # Opt in one component to a loader-specific direct-GPU weight path.  The
    # existing --direct-gpu-weight-loading remains the primary-DiT control.
    component_direct_gpu_weight_loading: dict[str, bool] = field(default_factory=dict)
    # Explicit quantization override for one component. Self-describing
    # checkpoints remain auto-detected and do not need this override.
    component_quantizations: dict[str, str] = field(default_factory=dict)
    # Exact load and execution precision overrides for components whose native
    # loader advertises this capability.
    component_precisions: dict[str, str] = field(default_factory=dict)
    # Component-local layer name patterns to skip during online quantization.
    component_quantization_ignored_layers: dict[str, list[str]] = field(
        default_factory=dict
    )
    # Optional LTX-2.5 decoder is large enough to load only when requested.
    load_diffusion_decoder: bool = False

    # Pre-quantized transformer weights: safetensors file/directory or GGUF file.
    transformer_weights_path: str | None = None
    # path to precomputed MiniMax H3 AdaLN outputs for inference-only serving.
    minimax_h3_adaln_cache_path: str | None = None
    # None lets the model choose; False explicitly keeps resident projections.
    minimax_h3_adaln_online: bool | None = None
    # True only when pipeline config auto-enabled minimax_h3_adaln_online from
    # None, allowing incompatible checkpoints to fall back cleanly to resident
    # AdaLN while explicit --minimax-h3-adaln-online true stays fail-closed.
    minimax_h3_adaln_online_auto: bool = field(default=False, init=False, repr=False)
    # None chooses 2 for image releases, otherwise MINIMAX_H3_ADALN_MAX_PLAN_WIDTH.
    minimax_h3_adaln_plan_width: int | None = None
    # Pinned-host cache for built AdaLN plans (decimal GB, 0 disables). Plans
    # evicted from the GPU slab swap back in from here instead of re-reading
    # the 24.2 GiB checkpoint. Expert knobs (GPU slot count, fp32 rebuild)
    # live in envs.py as SGLANG_DIFFUSION_MINIMAX_H3_ADALN_*.
    minimax_h3_adaln_host_cache_gb: float | None = None
    # Explicit quantization method override (e.g. "mxfp8", "fp8", "modelslim").
    # When set, the transformer loader uses it instead of auto-detection.
    quantization: str | None = None
    # Layer name patterns to skip during online quantization
    quantization_ignored_layers: list[str] | None = None
    # Ordered "<layer-pattern>=<format>" rules routing named layers to a format
    # other than --quantization. See runtime/layers/quantization/mixed_precision.
    quantization_overrides: list[str] | None = None

    # can restrict layers to adapt, e.g. ["q_proj"]
    # Will adapt only q, k, v, o by default.
    lora_target_modules: list[str] | None = None

    # CPU offload parameters
    # Exact component keys or component groups mapped to a residency mode.
    component_residency: dict[str, str] | list[str] | str | None = None
    # Exact component keys from model_index.json, or a legacy component group.
    cpu_offload_components: list[str] | None = None
    dit_cpu_offload: bool | None = None
    # trade checkpoint-loading peak memory for faster ordinary DiT startup
    direct_gpu_weight_loading: bool = False
    # if true, select the DiT layerwise group
    dit_layerwise_offload: bool | None = None
    layerwise_offload_components: list[str] | None = None
    dit_offload_prefetch_size: float = 0.0
    # If set, keep this many DiT layers resident on GPU
    dit_layerwise_resident_layers: float = 0.0
    # Which layers those are: the leading ones, or spread evenly over the stack.
    dit_layerwise_residency_policy: str = RESIDENCY_POLICY_LEADING
    # How long they stay: while the DiT runs for a request, or for the life of
    # the server.
    dit_layerwise_residency_lifetime: str = RESIDENCY_LIFETIME_STAGE
    # Per-component overrides of the four knobs above; an entry wins for that
    # component.
    layerwise_prefetch_size: dict[str, float] | str | None = field(default_factory=dict)
    layerwise_resident_layers: dict[str, float] | str | None = field(
        default_factory=dict
    )
    layerwise_residency_policy: dict[str, str] | str | None = field(
        default_factory=dict
    )
    layerwise_residency_lifetime: dict[str, str] | str | None = field(
        default_factory=dict
    )
    offload_during_compile: bool = True
    text_encoder_cpu_offload: bool | None = None
    image_encoder_cpu_offload: bool | None = None
    vae_cpu_offload: bool | None = False
    use_fsdp_inference: bool | None = None
    pin_cpu_memory: bool = True
    ltx2_two_stage_device_mode: str | None = None
    _explicit_arg_names: set[str] = field(default_factory=set, repr=False)
    # component name -> feature that requires it resident; the first owner wins
    _required_resident_components: dict[str, str] = field(
        default_factory=dict, init=False, repr=False
    )
    # runtime placement chosen by auto residency, kept apart from the
    # configured placement so it can be undone without touching CLI choices
    _auto_residency_modes: dict[str, str] = field(
        default_factory=dict, init=False, repr=False
    )
    # startup placement chosen by ServerArgsAutoTuner when a component should
    # use a specific strategy (such as snapshot-offload) without shadowing
    # explicit user flags or mutating auto_residency_modes.
    _default_residency_modes: dict[str, str] = field(
        default_factory=dict, init=False, repr=False
    )
    _fsdp_disabled_components: set[str] = field(
        default_factory=set, init=False, repr=False
    )
    _component_layerwise_capabilities: dict[str, bool] = field(
        default_factory=dict, init=False, repr=False
    )

    # ComfyUI integration
    comfyui_mode: bool = False

    # Compilation
    enable_torch_compile: bool = False
    regional_compile: bool = False

    # PyTorch's two approximate numerics defaults, set explicitly per worker
    # (see runtime/utils/numerics_policy.py). They are process-global, so they
    # cannot follow a request's quality level; the defaults keep PyTorch's own
    # values so the exact tier's speed is unchanged.
    allow_cudnn_tf32: bool = True
    allow_bf16_reduced_precision_reduction: bool = True
    enable_vae_conv3d_winograd: bool | None = None
    # Breakable CUDA graph (BCG): capture the DiT forward as CUDA-graph
    # segments split at attention modules (SP all-to-all / dynamic attention
    # stay eager). Mutually exclusive with --enable-torch-compile and
    # Cache-DiT; BCG takes priority when more than one is requested.
    #
    # BCG graphs are resolution-specific: every warmup resolution is captured at
    # warmup so serving never triggers a fresh capture. None resolves in
    # _adjust_breakable_cuda_graph_support (on for opted-in pipelines).
    enable_breakable_cuda_graph: bool | None = None
    # Text/prompt sequence-length padding budget for BCG. Prompt-conditioning
    # inputs are padded up to the smallest bucket that fits, so prompts of
    # different lengths reuse one captured graph. Warmup captures one graph per
    # bucket; a prompt longer than the largest bucket falls back to eager.
    # ``None`` resolves to DEFAULT_BCG_TEXT_BUCKETS.
    bcg_text_buckets: list[int] = None

    # NVTX profiling
    enable_layerwise_nvtx_marker: bool = False

    # Warmup is controlled by the canonical `warmup_mode` knob: one of WARMUP_MODES.
    #   - "off":     no warmup.
    #   - "server":  server-based warmup — a synthetic request right after the
    #                server is ready, before real traffic
    #   - "request": request-based warmup — warm on the first real request(s).
    #                This is a BENCHMARK aid.
    # None is resolved by _adjust_warmup from the selected runtime features.
    warmup_mode: str | None = None

    warmup_resolutions: list[str] = None
    warmup_num_frames: int | None = None
    warmup_steps: int = 1
    # JSON overrides for the representative request shape used by synthetic
    # warmup and automatic residency planning. Execution remains bounded by
    # warmup_steps and the server warmup frame/area caps.
    warmup_sampling_params: dict[str, Any] | str | None = None
    bcg_extra_warmup_sampling_params: list[dict[str, Any]] | None = None

    disable_autocast: bool | None = None

    # Quantization / Nunchaku SVDQuant configuration
    nunchaku_config: NunchakuSVDQuantArgs | NunchakuConfig | None = field(
        default_factory=NunchakuSVDQuantArgs, repr=False
    )

    # KV-cache quantization (Quant-VideoGen PRQ). Off by default; mirrors the
    # SRT --kv-cache-dtype pattern (typed config, not a pile of env vars).
    kv_cache_quant_config: QVGKVQuantArgs = field(
        default_factory=QVGKVQuantArgs, repr=False
    )

    # Master port for distributed inference
    master_port: int = 30005

    # http server endpoint config
    host: str | None = "127.0.0.1"
    port: int | None = 30000
    http_graceful_shutdown_timeout: int | None = None
    # Request watchdog (runtime/managers/scheduler_components/request_watchdog.py): SECONDS or TASK=SECONDS
    # entries; a request executing longer turns /health unhealthy. Unset: off.
    request_time_limit: list[str] | None = None
    enable_metrics: bool = False
    # HTTP auth, as the LLM server's --api-key / --admin-api-key; kept out of logs.
    api_key: str | None = field(default=None, repr=False)
    admin_api_key: str | None = field(default=None, repr=False)

    # TODO: webui and their endpoint, check if webui_port is available.
    webui: bool = False
    webui_port: int | None = 12312

    scheduler_port: int = 5555
    # settled ingress ports, one per DP replica; None until ports are settled
    scheduler_ports: list[int] | None = None
    batching_mode: str = "dynamic"
    batching_max_size: int = 1
    batching_delay_ms: float = 0.0
    batching_config: str | None = None
    enable_batching_metrics: bool = False
    async_output_save: bool = False
    sleep_on_idle: bool = False

    # Strict port mode: fail if requested port is unavailable instead of auto-selecting
    strict_ports: bool = False

    output_path: str | None = "outputs/"
    input_save_path: str | None = "inputs/uploads"
    media_gateway_key_file: str | None = None

    # Client-supplied media URL policy, as in the LLM server; the default size
    # limit is larger because requests carry videos.
    allowed_local_media_paths: list[str] | None = None
    allow_local_media_files: bool = True
    allowed_media_domains: list[str] = field(default_factory=list)
    allow_private_media_hosts: bool = False
    media_url_max_file_size_mb: int = 512
    media_url_timeout: float | None = None

    # Prompt text file for batch processing
    prompt_file_path: str | None = None

    # model paths for correct deallocation
    model_paths: dict[str, str] = field(default_factory=dict)
    model_loaded: dict[str, bool] = field(
        default_factory=lambda: {
            "transformer": True,
            "vae": True,
            "video_vae": True,
            "audio_vae": True,
            "video_dit": True,
            "audio_dit": True,
            "dual_tower_bridge": True,
        }
    )

    # MoE parameters used by Wan2.2
    boundary_ratio: float | None = None

    # Disaggregation (pool mode only — launched via launch_pool_disagg_server())
    disagg_role: RoleType = RoleType.MONOLITHIC
    stage_deployment: str | None = None
    stage_role: str | None = None
    stage_endpoint: str | None = None
    stage_node: str | None = None
    disagg_timeout: int = 3600
    disagg_max_slots_per_instance: int = 8
    disagg_dispatch_policy: str = "round_robin"
    disagg_mode: bool = False
    disagg_transfer_pool_size: int = 256 * 1024 * 1024
    disagg_p2p_hostname: str = "127.0.0.1"
    disagg_ib_device: str | None = None
    disagg_server_addr: str | None = None
    encoder_urls: str | None = None
    prompt_encoder_urls: str | None = None
    image_encoder_urls: str | None = None
    denoiser_urls: str | None = None
    decoder_urls: str | None = None
    encoder_tp: int | None = None
    denoiser_tp: int | None = None
    denoiser_sp: int | None = None
    denoiser_ulysses: int | None = None
    denoiser_ring: int | None = None
    decoder_sp: int | None = None
    pool_work_endpoint: str | None = None
    pool_result_endpoint: str | None = None

    # Logging
    log_level: str = "info"
    log_requests: bool = False
    log_requests_level: int = 0
    log_requests_format: str = "text"
    log_requests_target: Optional[List[str]] = None
    uvicorn_access_log_exclude_prefixes: list[str] = field(default_factory=list)
    enable_cache_report: bool = False
    disable_conditioning_cache: bool = False
    conditioning_cache_max_size_mb: float = 512.0

    # Tracing
    enable_trace: bool = False
    otlp_traces_endpoint: str = "localhost:4317"
    otlp_service_name: str | None = None

    # SGLang backend for encoder stage
    srt_encoder_url: str | None = None
    srt_encoder_connect_timeout: float = 3.05
    srt_encoder_timeout: int = 100

    # SGLang server for PE model inference
    pe_server_url: str | None = None
    prompt_enhancer_config: str | None = None

    @property
    def broker_port(self) -> int:
        return self.port + 1

    @property
    def cancel_endpoint(self) -> str | None:
        # the HTTP server publishes cancelled request ids here to every replica driver
        if self.port is None or self.disagg_role != RoleType.MONOLITHIC:
            return None
        return f"ipc://{tempfile.gettempdir()}/sglang-diffusion-cancel-{self.port}"

    @property
    def progress_endpoint(self) -> str | None:
        # replica drivers send video progress here; ipc only reaches this node
        if self.port is None or self.disagg_role != RoleType.MONOLITHIC:
            return None
        return f"ipc://{tempfile.gettempdir()}/sglang-diffusion-progress-{self.port}"

    def _adjust_path(self):
        expand_path_fields(self)
        self._adjust_save_paths()

    def _adjust_parameters(self):
        """set defaults and normalize values."""
        if self.admin_api_key is None:
            # --admin-api-key wins; without it the server takes SGLANG_ADMIN_API_KEY.
            # Resolve before auto-tuning so sizing and validation see the same key.
            self.admin_api_key = srt_envs.SGLANG_ADMIN_API_KEY.get() or None
        self._normalize_component_residency()
        self._adjust_cpu_offload_components()
        auto_tuner = ServerArgsAutoTuner(self)
        auto_tuner.adjust_based_on_performance_mode()
        if auto_tuner.could_override_server_args():
            self._adjust_offload()
            auto_tuner.maybe_adjust_auto_default_layerwise_offload()
        self._adjust_ltx2_two_stage_device_mode()
        if auto_tuner.could_override_server_args():
            auto_tuner.maybe_adjust_auto_fsdp_with_offload_enabled()
            auto_tuner.maybe_adjust_auto_component_residency_after_offload()
            auto_tuner.maybe_replace_cpu_offloaded_components_with_layerwise()
            auto_tuner.maybe_plan_extra_dit_residency()
        self._adjust_path()
        if self.served_model_name is None:
            self.served_model_name = self.model_id or self.model_path
        self._adjust_quant_config()
        self._adjust_breakable_cuda_graph_support()
        self._adjust_warmup()
        self._adjust_network_ports()
        # adjust parallelism before attention backend
        self._adjust_parallelism()
        self._adjust_attention_backend()
        self._adjust_platform_specific()
        self._adjust_layerwise_offload_components()
        self._adjust_autocast()
        auto_tuner.finalize_auto_flags()
        self.adjust_pipeline_config()

    def _validate_parameters(self):
        """check consistency and raise errors for invalid configs"""
        if self.action_session_gpu_budget_mib is not None and (
            type(self.action_session_gpu_budget_mib) is not int
            or self.action_session_gpu_budget_mib < 1
        ):
            raise ValueError("action_session_gpu_budget_mib must be positive")
        validate_env_values()
        self._validate_scheduler_rpc_timeout()
        timeout = self.http_graceful_shutdown_timeout
        if timeout is not None and (
            not isinstance(timeout, int) or isinstance(timeout, bool) or timeout < 0
        ):
            raise ValueError(
                "http_graceful_shutdown_timeout must be None or a non-negative "
                "integer in seconds"
            )
        # Publishes the media URL policy to this process, so invalid media
        # flags fail at parse time, as in the LLM server.
        configure_media_url_policy(self)
        self._validate_pipeline()
        self._validate_offload()
        self._validate_direct_gpu_weight_loading()
        if self.lora_alpha is not None and self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be a positive integer")
        self._validate_request_lora()
        self._validate_parallelism()
        self._validate_cfg_parallel()
        self._validate_batching()
        self._validate_breakable_cuda_graph()
        parse_request_time_limits(self.request_time_limit)
        self.pipeline_config.validate_server_args(self)
        self._validate_minimax_h3_adaln()
        self._validate_light_decoder()

    def _validate_light_decoder(self) -> None:
        from sglang.multimodal_gen.runtime.models.vaes.light_decoder import (
            validate_light_decoder_config,
        )

        if (
            self.pipeline_config.light_decoder_path
            and self.backend == Backend.DIFFUSERS
        ):
            raise ValueError("Light decoders require the native SGLang backend")
        validate_light_decoder_config(self.pipeline_config)

    def _validate_minimax_h3_adaln(self) -> None:
        # Warn, not raise: config-file and from_kwargs construction mark every
        # provided key as explicit, so a shared base config pinning the
        # default (or 0) must not fail non-online launches.
        if self.minimax_h3_adaln_online:
            return
        if self.is_arg_explicitly_set("minimax_h3_adaln_host_cache_gb"):
            logger.warning(
                "--minimax-h3-adaln-host-cache-gb only takes effect with "
                "--minimax-h3-adaln-online; ignoring it"
            )

    def _validate_scheduler_rpc_timeout(self) -> None:
        timeout = self.scheduler_rpc_timeout
        if timeout is None:
            return
        if (
            not isinstance(timeout, int)
            or isinstance(timeout, bool)
            or not 0 < timeout <= MAX_SCHEDULER_RPC_TIMEOUT_S
        ):
            raise ValueError(
                "scheduler_rpc_timeout must be None or an integer between "
                f"1 and {MAX_SCHEDULER_RPC_TIMEOUT_S} seconds"
            )

    def resolved_bcg_text_buckets(self) -> tuple[int, ...]:
        """Sorted, de-duplicated, positive BCG text buckets.

        Falls back to :data:`DEFAULT_BCG_TEXT_BUCKETS` when ``--bcg-text-buckets``
        is unset, so both prompt padding and warmup capture share one source of
        truth.
        """
        raw = self.bcg_text_buckets
        if not raw:
            return DEFAULT_BCG_TEXT_BUCKETS
        buckets = sorted({int(b) for b in raw if int(b) > 0})
        return tuple(buckets) or DEFAULT_BCG_TEXT_BUCKETS

    def _validate_request_lora(self):
        if self.max_device_loras < 1:
            raise ValueError("--max-device-loras must be at least 1")
        if self.lora_paths and self.enable_torch_compile:
            raise ValueError(
                "--lora-paths cannot be combined with --enable-torch-compile: "
                "request LoRA adapters recompile the DiT and change the output "
                "of requests without LoRA. Serve them eager or with "
                "--enable-breakable-cuda-graph."
            )
        registry = parse_lora_paths(self.lora_paths)
        if len(registry) > self.max_device_loras:
            logger.info(
                "%d adapters registered with --lora-paths and --max-device-loras "
                "is %d; the least recently used ones are reloaded on demand.",
                len(registry),
                self.max_device_loras,
            )

    def _validate_breakable_cuda_graph(self):
        if not self.enable_breakable_cuda_graph:
            return
        dit_residency = self.residency_mode("transformer")
        if dit_residency != RESIDENT:
            # BCG captures the DiT forward; every offload flavor rebinds or
            # frees its weight storage between forwards, and a captured graph
            # replays the addresses recorded at capture. Other components
            # never enter the captured graph and stay free to offload.
            if self.explicit_residency_mode(
                "transformer"
            ) is not None or self.is_explicit_layerwise_offload_component(
                "transformer"
            ):
                raise ValueError(
                    "--enable-breakable-cuda-graph requires a resident DiT: "
                    f"the selected {dit_residency!r} placement rebinds weight "
                    "storage between forwards, while a captured graph replays "
                    "the addresses recorded at capture. Remove the DiT "
                    "offload selection or drop --enable-breakable-cuda-graph."
                )
            logger.warning(
                "[Diffusion BCG] the %s DiT placement was selected "
                "automatically for this configuration; disabling "
                "--enable-breakable-cuda-graph because a captured graph would "
                "replay weight addresses the offload rebinds. The DiT runs "
                "eager.",
                dit_residency,
            )
            self.enable_breakable_cuda_graph = False
            return
        if self._is_video_gen_task() and self.warmup_num_frames is None:
            default_frames = self._bcg_default_warmup_num_frames()
            logger.info(
                "[Diffusion BCG] --warmup-num-frames unset; capturing the "
                "model default warmup frame count (%s). Requests with a "
                "different frame count run eager. Pass --warmup-num-frames N "
                "matching your served frame count.",
                default_frames,
            )
        if self.bcg_text_buckets is not None and not any(
            int(b) > 0 for b in self.bcg_text_buckets
        ):
            raise ValueError(
                "--bcg-text-buckets must contain at least one positive integer."
            )

    def _is_video_gen_task(self) -> bool:
        pipeline_config = getattr(self, "pipeline_config", None)
        task_type = getattr(pipeline_config, "task_type", None)
        is_video_gen = getattr(task_type, "is_video_gen", None)
        return bool(is_video_gen()) if callable(is_video_gen) else False

    def _bcg_default_warmup_num_frames(self):
        """Best-effort preview of the warmup frame count BCG will capture."""
        try:
            from sglang.multimodal_gen.runtime.warmup.request_builder import (
                _resolve_warmup_num_frames,
                get_model_sampling_defaults,
            )

            sampling_defaults = get_model_sampling_defaults(self)
            return _resolve_warmup_num_frames(
                self,
                sampling_defaults,
                server_based_warmup=True,
            )
        except Exception:  # pragma: no cover - defensive
            return None

    def _adjust_breakable_cuda_graph_support(self):
        if self.enable_breakable_cuda_graph is None:
            self.enable_breakable_cuda_graph = self._breakable_cuda_graph_default()
        if not self.enable_breakable_cuda_graph:
            return

        # The table records validated checkpoints, not what can capture. An
        # explicit request elsewhere stays on with a warning: warmup reports a
        # denoising stage that captures nothing, and a captured segment that
        # branches on Python-side state replays its capture-time branch.
        pipeline_config_name = type(self.pipeline_config).__name__
        if not (
            pipeline_config_name in BCG_VALIDATED_CHECKPOINTS
            and (
                BCG_VALIDATED_CHECKPOINTS[pipeline_config_name] is None
                or self._is_breakable_cuda_graph_supported_model()
            )
        ):
            logger.warning(
                "[Diffusion BCG] not validated for %s (%s); enabling it as "
                "requested. Warmup warns if nothing gets captured; compare outputs "
                "against eager before relying on it. Validated checkpoints: %s.",
                pipeline_config_name,
                self.model_path,
                ", ".join(sorted(_BCG_VALIDATED_CHECKPOINT_NAMES)),
            )
        # ComfyUI requests carry the sampler's tensors, which a synthetic warmup
        # cannot build; the ComfyUI step stage captures on its first real step.
        # Pipelines that capture on repeated shapes at serve time need no
        # warmup resolution.
        if (
            not self.warmup_resolutions
            and not self.comfyui_mode
            and not getattr(self.pipeline_config, "bcg_captures_on_repeat", False)
        ):
            self._default_bcg_warmup_resolution()

    def _breakable_cuda_graph_default(self) -> bool:
        """Whether unset BCG turns on: an opted-in pipeline on a validated checkpoint,
        captured by the startup warmup over DiT weights that never move."""
        deployment_config = self.pipeline_config.get_model_deployment_config()
        if (
            self.pipeline_class_name
            not in deployment_config.bcg_default_pipeline_class_names
        ):
            return False
        enabled = (
            self.performance_mode in ("auto", "speed")
            and current_platform.is_cuda()
            and not current_platform.device_shares_host_memory()
            # offline runs have no startup warmup; capturing would add a generation
            and self.warmup_mode == "server"
            and self.disagg_role == RoleType.MONOLITHIC
            and not self.comfyui_mode
            and self._is_breakable_cuda_graph_supported_model()
            and not self.enable_torch_compile
            and not envs.SGLANG_CACHE_DIT_ENABLED
            and self.batching_max_size == 1
            and self.lora_path is None
            # measured with both stage DiTs resident on >=130 GiB cards; capture
            # holds ~7 GB more on Hopper, past an 80 GB card's speed-mode headroom
            and current_platform.get_device_total_memory() / BYTES_PER_GB
            >= LTX2_RESIDENT_AUTO_ENABLE_MEM_GB
            and (
                self.ltx2_two_stage_device_mode == "resident"
                or not self._is_ltx23_two_stage_pipeline()
            )
            # graphs replay fixed weight addresses
            and not self.dit_layerwise_offload
            and not self.use_fsdp_inference
            and all(
                self.residency_mode(name) == RESIDENT
                for name in ("transformer", "transformer_2")
            )
        )
        if enabled:
            logger.info(
                "[Diffusion BCG] enabled by default for %s; pass "
                "--enable-breakable-cuda-graph false to run eager.",
                self.pipeline_class_name,
            )
        return enabled

    def _is_breakable_cuda_graph_supported_model(self) -> bool:
        names = _bcg_checkpoint_names(self.model_id)
        names.update(_bcg_checkpoint_names(self.model_path))
        return not names.isdisjoint(_BCG_VALIDATED_CHECKPOINT_NAMES)

    def _default_bcg_warmup_resolution(self) -> None:
        """Seed --warmup-resolutions with the model default for BCG.

        BCG graphs are resolution-specific and captured at warmup. When the
        user does not pre-declare resolutions we capture the model's default
        warmup resolution so --enable-breakable-cuda-graph works standalone;
        requests at any other resolution fall back to eager.
        """
        from sglang.multimodal_gen.runtime.warmup.request_builder import (
            _resolve_default_warmup_resolution,
            get_model_sampling_defaults,
        )

        try:
            sampling_defaults = get_model_sampling_defaults(self)
            width, height = _resolve_default_warmup_resolution(
                self, sampling_defaults, server_based_warmup=True
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "[Diffusion BCG] could not derive a default warmup resolution "
                "(%s); no graph will be captured and serving runs eager.",
                exc,
            )
            return
        self.warmup_resolutions = [f"{width}x{height}"]
        logger.info(
            "[Diffusion BCG] --warmup-resolutions unset; capturing the model "
            "default %dx%d. Requests at other resolutions run eager.",
            width,
            height,
        )

    def _adjust_save_paths(self):
        """Normalize empty-string save paths to None (disabled)."""
        if self.output_path is not None and self.output_path.strip() == "":
            self.output_path = None
        if self.input_save_path is not None and self.input_save_path.strip() == "":
            self.input_save_path = None

    def _adjust_quant_config(self):
        """
        resolve, validate and adjust quantization config

        handles only nunchaku for now
        """

        ncfg = self.nunchaku_config
        if ncfg is None or isinstance(ncfg, NunchakuConfig):
            return

        resolution = ncfg.resolve_runtime_config()
        if resolution.transformer_weights_path:
            self.transformer_weights_path = resolution.transformer_weights_path
        self.nunchaku_config = resolution.nunchaku_config

    def adjust_pipeline_config(self):
        tp_size = self.tp_size or 1
        dp_size = self.dp_size or 1
        sp_degree = self.sp_degree or 1
        replica_size = (self.num_gpus or tp_size) // dp_size

        mode, _ = proposed_encoder_folding(
            self, tp_size=tp_size, dp_size=dp_size, sp_degree=sp_degree
        )
        if mode is None:
            return

        # propose the fold group from the parallelism alone; the loader keeps it
        # only for encoders worth folding at their real post-load size
        # (finalize_encoder_folding)
        encoder_configs = [
            *self.pipeline_config.text_encoder_configs,
            self.pipeline_config.image_encoder_config,
        ]
        for encoder_config in encoder_configs:
            encoder_config.parallel_folding_mode = mode

        logger.info(
            "Proposed encoder parallel folding (mode=%s) for %s "
            "(tp=%s sp=%s cfg=%s replica=%s); the loader keeps it for encoders "
            "wide enough to benefit.",
            mode,
            self.__class__.__name__,
            tp_size,
            sp_degree,
            self.cfg_parallel_degree or 1,
            replica_size,
        )

    def _adjust_offload(self):
        if current_platform.is_cpu():
            # CPU platform does not need offload
            return

        if self.pipeline_config.task_type.is_action_gen():
            if self.dit_cpu_offload is None:
                self.dit_cpu_offload = False
            if self.text_encoder_cpu_offload is None:
                self.text_encoder_cpu_offload = False
            if self.image_encoder_cpu_offload is None:
                self.image_encoder_cpu_offload = False
            if self.vae_cpu_offload is None:
                self.vae_cpu_offload = False
            return

        if (self.direct_gpu_weight_loading and self.dit_cpu_offload is None) or (
            self.use_fsdp_inference
            and self.num_gpus > 1
            # FSDP shards across same-(dp, pp, tp) ranks; keep component offload
            # only when no redundant intra-replica ranks remain to shard over.
            and self.num_gpus // max(1, self.dp_size)
            > (self.tp_size or 1) * max(1, self.pp_size)
            and self.dit_cpu_offload is None
            # a GGUF or pre-quantized override may not support FSDP
            and self.transformer_weights_path is None
        ):
            # Direct GPU loading and FSDP keep an unset DiT resident while
            # remaining free to offload auxiliary components.
            self.dit_cpu_offload = False

        # TODO: to be handled by each platform
        if current_platform.get_device_total_memory() / BYTES_PER_GB < 30:
            logger.info(
                "Enabling large component offloading for GPU with low device memory"
            )
            if self.dit_cpu_offload is None:
                self.dit_cpu_offload = True
            if self.text_encoder_cpu_offload is None:
                self.text_encoder_cpu_offload = True
            if self.image_encoder_cpu_offload is None:
                self.image_encoder_cpu_offload = True
        elif self.pipeline_config.task_type.is_image_gen():
            if self.dit_cpu_offload is None:
                self.dit_cpu_offload = True
            if self.text_encoder_cpu_offload is None:
                self.text_encoder_cpu_offload = True
            if self.image_encoder_cpu_offload is None:
                self.image_encoder_cpu_offload = False
        else:
            if self.dit_cpu_offload is None:
                self.dit_cpu_offload = True
            if self.text_encoder_cpu_offload is None:
                self.text_encoder_cpu_offload = True
            if self.image_encoder_cpu_offload is None:
                self.image_encoder_cpu_offload = True

    def _adjust_cpu_offload_components(self) -> None:
        """Normalize the legacy component offload selector, when provided."""
        if self.cpu_offload_components is None:
            return
        normalized = normalize_cpu_offload_components(self.cpu_offload_components)
        self.cpu_offload_components = normalized if normalized is not None else []

    def _normalize_component_residency(self) -> None:
        self.component_residency = normalize_component_residency(
            self.component_residency
        )
        if SNAPSHOT_OFFLOAD in (self.component_residency or {}).values():
            if (
                not current_platform.is_cuda()
                or current_platform.device_shares_host_memory()
            ):
                raise ValueError(
                    "snapshot-offload requires CUDA with separate host and device memory; "
                    "use component-offload or layerwise-offload on this platform"
                )
            if self.enable_breakable_cuda_graph and any(
                self.canonical_residency_mode(name) == SNAPSHOT_OFFLOAD
                for name in ("transformer", "transformer_2")
            ):
                raise ValueError(
                    "snapshot-offload for DiT is incompatible with "
                    "--enable-breakable-cuda-graph because weight addresses change"
                )

    def _adjust_ltx2_two_stage_device_mode(self):
        if not self._is_ltx2_distilled_lora_two_stage_pipeline():
            return

        mode = self.ltx2_two_stage_device_mode
        env_mode = None
        if mode is None:
            env_mode = envs.SGLANG_LTX2_TWO_STAGE_DEVICE_MODE
            mode = (
                _normalize_ltx2_two_stage_device_mode(env_mode)
                if env_mode
                else self._resolve_default_ltx2_two_stage_device_mode()
            )
        else:
            mode = _normalize_ltx2_two_stage_device_mode(mode)

        if mode not in LTX2_TWO_STAGE_DEVICE_MODES:
            raise ValueError(
                f"Invalid ltx2_two_stage_device_mode={mode!r}. "
                f"Expected one of {LTX2_TWO_STAGE_DEVICE_MODE_CHOICES}."
            )

        explicit_nonresident_dits = {
            component_name: residency_mode
            for component_name in ("transformer", "transformer_2")
            if (residency_mode := self.explicit_residency_mode(component_name))
            in (COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD, LAYERWISE_OFFLOAD)
        }
        if mode == "resident" and explicit_nonresident_dits:
            configured = ", ".join(
                f"{name}={residency_mode}"
                for name, residency_mode in explicit_nonresident_dits.items()
            )
            if self.is_arg_explicitly_set("ltx2_two_stage_device_mode") or env_mode:
                raise ValueError(
                    "ltx2_two_stage_device_mode=resident conflicts with explicit "
                    f"component residency: {configured}"
                )
            mode = "original"
            logger.info(
                "Using ltx2_two_stage_device_mode=original because DiT offload "
                "was explicitly configured: %s",
                configured,
            )

        self.ltx2_two_stage_device_mode = mode

    def _resolve_default_ltx2_two_stage_device_mode(self) -> str:
        if not current_platform.is_cuda():
            logger.info(
                "Automatically set ltx2_two_stage_device_mode=original on non-CUDA platform"
            )
            return "original"

        device_name = str(current_platform.get_device_name(0)).upper()
        device_total_memory_gb = (
            current_platform.get_device_total_memory() / BYTES_PER_GB
        )
        if device_total_memory_gb >= LTX2_RESIDENT_AUTO_ENABLE_MEM_GB:
            logger.info(
                "Automatically set ltx2_two_stage_device_mode=resident for high-memory CUDA GPU (%s, %.2f GiB total)",
                device_name,
                device_total_memory_gb,
            )
            return "resident"

        logger.info(
            "Automatically set ltx2_two_stage_device_mode=original for CUDA GPU (%s, %.2f GiB total)",
            device_name,
            device_total_memory_gb,
        )
        return "original"

    def _is_ltx2_distilled_lora_two_stage_pipeline(self) -> bool:
        # LTX-2 and LTX-2.3 refine with a distilled LoRA; LTX-2.5 ships a distilled DiT
        return (
            is_ltx2_two_stage_pipeline_name(self.pipeline_class_name)
            and not self.pipeline_config.default_sigmas
        )

    def _is_ltx23_two_stage_pipeline(self) -> bool:
        return is_ltx2_two_stage_pipeline_name(self.pipeline_class_name) and (
            self._is_ltx23_model_path(self.model_path)
            or is_ltx23_native_variant(self.pipeline_config.vae_config.arch_config)
        )

    def _uses_ltx23_high_memory_resident_two_stage_mode(self) -> bool:
        if (
            self.ltx2_two_stage_device_mode != "resident"
            or not self._is_ltx23_two_stage_pipeline()
            or not current_platform.is_cuda()
        ):
            return False
        return (
            current_platform.get_device_total_memory() / BYTES_PER_GB
            >= LTX2_RESIDENT_AUTO_ENABLE_MEM_GB
        )

    def _adjust_attention_backend(self):
        if self.attention_backend in ["fa3", "fa4"]:
            self.attention_backend = "fa"
        self.component_attention_backends, self.component_attention_backend_roles = (
            self._split_component_attention_backends(
                self.component_attention_backends,
                self.component_attention_backend_roles,
            )
        )
        # Snapshot what the user asked for before the pipeline-specific
        # adjustments below add any automatic entries of our own.
        if self._requested_component_attention_backends is None:
            self._requested_component_attention_backends = dict(
                self.component_attention_backends
            )
            self._requested_component_attention_backend_roles = {
                component: dict(entries)
                for component, entries in self.component_attention_backend_roles.items()
            }
        else:
            (
                self._requested_component_attention_backends,
                self._requested_component_attention_backend_roles,
            ) = self._split_component_attention_backends(
                self._requested_component_attention_backends,
                self._requested_component_attention_backend_roles,
            )

        # attention_backend_config
        if self.attention_backend_config is None:
            self.attention_backend_config = addict.Dict()
        elif isinstance(self.attention_backend_config, str):
            self.attention_backend_config = addict.Dict(
                self._parse_attention_backend_config(self.attention_backend_config)
            )

        if self.backend != Backend.DIFFUSERS and isinstance(
            self.pipeline_config, LTX2PipelineConfig
        ):
            text_backend = self.component_attention_backends.get("text_encoder")
            if text_backend != "torch_sdpa":
                if text_backend is None:
                    logger.info(
                        "Automatically set torch_sdpa backend for component text_encoder to preserve LTX2 official attention semantics"
                    )
                else:
                    logger.warning(
                        "Overriding %s backend with torch_sdpa for component text_encoder to preserve LTX2 official attention semantics",
                        text_backend,
                    )
                self.component_attention_backends["text_encoder"] = "torch_sdpa"
            # A role-qualified override would otherwise outrank the backend we
            # just forced, so drop it for the same reason.
            text_encoder_roles = self.component_attention_backend_roles.pop(
                "text_encoder", None
            )
            if text_encoder_roles:
                logger.warning(
                    "Ignoring per-role attention backend overrides (%s) for component "
                    "text_encoder to preserve LTX2 official attention semantics",
                    ", ".join(
                        f"{role}={backend}"
                        for role, backend in sorted(text_encoder_roles.items())
                    ),
                )
        from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
            Magi2BasePipelineConfig,
        )
        from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
            MiniMaxH3PipelineConfig,
        )

        sparse_transformer_models = (
            (MiniMaxH3PipelineConfig, ("laser_attn", "ascend_sparse_attn")),
            (Magi2BasePipelineConfig, ("ascend_sparse_attn",)),
        )
        for pipeline_cls, sparse_backends in sparse_transformer_models:
            if (
                self.backend != Backend.DIFFUSERS
                and isinstance(self.pipeline_config, pipeline_cls)
                and self.attention_backend in sparse_backends
                and "text_encoder" not in self.component_attention_backends
                and "text_encoder" not in self.component_attention_backend_roles
            ):
                # Sparse attention targets the transformer. Keep the text
                # encoder on SDPA to preserve its causal mask semantics.
                logger.info(
                    "Automatically set torch_sdpa backend for the %s text "
                    "encoder; %s applies to the transformer",
                    pipeline_cls.__name__,
                    self.attention_backend,
                )
                self.component_attention_backends["text_encoder"] = "torch_sdpa"
                break

        if self.ring_degree > 1:
            if (
                self.attention_backend is not None
                and self.attention_backend not in RING_CAPABLE_ATTENTION_BACKENDS
            ):
                raise ValueError(
                    "Ring Attention requires one of the ring-capable backends "
                    f"({', '.join(RING_CAPABLE_ATTENTION_BACKENDS)}), got "
                    f"{self.attention_backend!r}"
                )
            if self.attention_backend is None:
                self.attention_backend = RING_CAPABLE_ATTENTION_BACKENDS[0]
                logger.info(
                    "Ring Attention requires a ring-capable backend; "
                    "attention_backend has been automatically set to %s",
                    self.attention_backend,
                )

        if self.attention_backend is None and self.backend != Backend.DIFFUSERS:
            if (
                current_platform.is_cuda()
                and self.pipeline_class_name is None
                and self.num_gpus == 1
                and self.tp_size == 1
                and self.sp_degree == 1
                and self.ulysses_degree == 1
                and self.ring_degree == 1
                and self._is_ltx23_model_path(self.model_path)
            ):
                self.attention_backend = "fa"
                logger.info(
                    "Automatically set attention_backend=fa for LTX-2.3 one-stage on 1 GPU to preserve precision"
                )
                return
            self._set_default_attention_backend()

    @staticmethod
    def _normalize_attention_backend_name(backend: str) -> str:
        if not isinstance(backend, str):
            raise ValueError("Attention backend name must be a string")
        normalized = backend.strip().lower()
        if normalized in ("fa3", "fa4"):
            normalized = "fa"
        elif normalized == "cudnn_sdpa":
            normalized = "torch_cudnn_sdpa"
        try:
            return AttentionBackendEnum[normalized.upper()].name.lower()
        except KeyError:
            raise ValueError(
                f"Invalid attention backend '{backend}'. "
                f"Available options are: {[e.name.lower() for e in AttentionBackendEnum]}"
            ) from None

    @staticmethod
    def _parse_component_value_map(
        value: dict[str, Any] | str | None, *, option: str
    ) -> dict[str, str]:
        """Parse a ``component=value`` map, the same shape as component backends."""
        if value is None or value == "":
            return {}
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
        if not isinstance(value, str):
            raise ValueError(
                f"{option} must be a dict or a comma-separated component=value string"
            )
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except json.JSONDecodeError:
            pass
        result: dict[str, str] = {}
        for pair in value.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise ValueError(f"{option} must use component=value entries")
            component, entry = pair.split("=", 1)
            result[component.strip()] = entry.strip()
        return result

    def layerwise_tuning_for(
        self, component_name: str | None, *, dit_group: bool
    ) -> tuple[float, float, str, str]:
        """Prefetch size, resident layers, residency policy and lifetime for one component."""
        prefetch_map = self._parse_component_value_map(
            self.layerwise_prefetch_size, option="--layerwise-prefetch-size"
        )
        resident_map = self._parse_component_value_map(
            self.layerwise_resident_layers, option="--layerwise-resident-layers"
        )
        policy_map = self._parse_component_value_map(
            self.layerwise_residency_policy, option="--layerwise-residency-policy"
        )
        lifetime_map = self._parse_component_value_map(
            self.layerwise_residency_lifetime, option="--layerwise-residency-lifetime"
        )

        def _pick(mapping: dict[str, str], group_default, aux_default):
            if component_name is not None and component_name in mapping:
                return mapping[component_name]
            return group_default if dit_group else aux_default

        prefetch = float(_pick(prefetch_map, self.dit_offload_prefetch_size, 0.0))
        resident = float(_pick(resident_map, self.dit_layerwise_resident_layers, 0.0))
        policy = str(
            _pick(
                policy_map,
                self.dit_layerwise_residency_policy,
                RESIDENCY_POLICY_LEADING,
            )
        )
        if policy not in RESIDENCY_POLICIES:
            raise ValueError(
                f"unknown residency policy {policy!r} for component "
                f"{component_name!r}, expected one of {RESIDENCY_POLICIES}"
            )
        lifetime = str(
            _pick(
                lifetime_map,
                self.dit_layerwise_residency_lifetime,
                RESIDENCY_LIFETIME_STAGE,
            )
        )
        if lifetime in RESIDENCY_LIFETIME_ALIASES:
            logger.warning_once(
                "Residency lifetime %r is now called %r; the old name still works.",
                lifetime,
                RESIDENCY_LIFETIME_ALIASES[lifetime],
            )
            lifetime = RESIDENCY_LIFETIME_ALIASES[lifetime]
        if lifetime not in RESIDENCY_LIFETIMES:
            raise ValueError(
                f"unknown residency lifetime {lifetime!r} for component "
                f"{component_name!r}, expected one of {RESIDENCY_LIFETIMES}"
            )
        return prefetch, resident, policy, lifetime

    def is_layerwise_residency_policy_explicit(
        self, component_name: str, *, dit_group: bool
    ) -> bool:
        """Whether auto placement must keep this component's residency policy."""
        policy_map = self._parse_component_value_map(
            self.layerwise_residency_policy, option="--layerwise-residency-policy"
        )
        return component_name in policy_map or (
            dit_group and self.is_arg_explicitly_set("dit_layerwise_residency_policy")
        )

    @staticmethod
    def _parse_component_attention_backend_map(
        value: dict[str, str] | str | None,
    ) -> dict[str, str]:
        if value is None or value == "":
            return {}
        if isinstance(value, dict):
            return dict(value)
        if not isinstance(value, str):
            raise ValueError(
                "component_attention_backends must be a dict or a comma-separated component=backend string"
            )

        try:
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError
            return parsed
        except (json.JSONDecodeError, ValueError):
            pass

        result: dict[str, str] = {}
        for pair in value.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise ValueError(
                    "component_attention_backends must use component=backend entries"
                )
            component, backend = pair.split("=", 1)
            result[component.strip()] = backend.strip()
        return result

    @classmethod
    def _split_component_attention_backends(
        cls,
        value: dict[str, str] | str | None,
        roles: dict[str, dict[str, str]] | None = None,
    ) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
        """Normalize raw entries into component-wide and role-qualified maps.

        A key may be a bare ``component`` or a role-qualified ``component.role``.
        The optional trailing ``.<role>`` selects the backend for one attention
        role (self vs cross) and is validated against ``AttentionRole``; those
        entries are routed into the returned role map instead of the flat one so
        a component lookup by name never sees them. ``roles`` seeds the role map
        for callers that already hold a normalized one.
        """
        raw = cls._parse_component_attention_backend_map(value)
        normalized: dict[str, str] = {}
        normalized_roles: dict[str, dict[str, str]] = {
            component: dict(entries) for component, entries in (roles or {}).items()
        }
        for component, backend in raw.items():
            if not isinstance(component, str):
                raise ValueError("Component attention backend key must be a string")
            component_part, role = split_component_role_key(component.strip())
            component_name = component_part.strip().replace("-", "_")
            if not component_name:
                raise ValueError("Component attention backend key must not be empty")
            backend_name = cls._normalize_attention_backend_name(backend)
            if role is None:
                normalized[component_name] = backend_name
            else:
                normalized_roles.setdefault(component_name, {})[role.value] = (
                    backend_name
                )
        return normalized, normalized_roles

    @staticmethod
    def _component_fallback_keys(component_name: str) -> list[str]:
        key = component_name.replace("-", "_")
        fallback_keys = [key]
        if key.endswith("_2"):
            # Secondary two-stage components inherit the base component backend
            # unless explicitly overridden.
            fallback_keys.append(key[:-2])
        return fallback_keys

    def resolve_component_attention_backend(
        self, *component_names: str | None
    ) -> tuple[AttentionBackendEnum | None, str | None]:
        for component_name in component_names:
            if component_name is None:
                continue
            for backend_key in self._component_fallback_keys(component_name):
                backend = self.component_attention_backends.get(backend_key)
                if backend is not None:
                    return AttentionBackendEnum[backend.upper()], backend_key
        return None, None

    def requested_component_attention_backend(self, component_name: str) -> str | None:
        assert self._requested_component_attention_backends is not None
        return self._requested_component_attention_backends.get(component_name)

    def has_requested_component_attention_backends(self) -> bool:
        return bool(self._requested_component_attention_backends) or bool(
            self._requested_component_attention_backend_roles
        )

    def set_automatic_component_attention_backend(
        self, component_name: str, backend: str
    ) -> None:
        """Select a component's backend on the user's behalf."""
        self.component_attention_backends[component_name] = backend

    def resolve_component_backend_by_role(
        self, *component_names: str | None
    ) -> dict[AttentionRole, AttentionBackendEnum]:
        """Resolve the per-role backend overrides for a component.

        For each role, tries ``<component>.<role>`` across the candidate names
        (with the same ``_2`` two-stage fallback as the component-wide lookup).
        Returns only the roles that have an explicit override configured.
        """
        backend_by_role: dict[AttentionRole, AttentionBackendEnum] = {}
        for role in AttentionRole:
            for component_name in component_names:
                if component_name is None:
                    continue
                matched = False
                for base_key in self._component_fallback_keys(component_name):
                    backend = self.component_attention_backend_roles.get(
                        base_key, {}
                    ).get(role.value)
                    if backend is not None:
                        backend_by_role[role] = AttentionBackendEnum[backend.upper()]
                        matched = True
                        break
                if matched:
                    break
        return backend_by_role

    def _adjust_warmup(self):
        if self.warmup_mode is not None and self.warmup_mode not in WARMUP_MODES:
            raise ValueError(
                f"Invalid --warmup-mode {self.warmup_mode!r}; "
                f"expected one of {WARMUP_MODES}."
            )
        if self.warmup_num_frames is not None and self.warmup_num_frames <= 0:
            raise ValueError("--warmup-num-frames must be a positive integer.")

        if self.enable_torch_compile and self.warmup_mode is None:
            self.warmup_mode = "server"
            logger.info(
                "Automatically enabled server warmup for torch.compile so first "
                "real requests do not pay compile latency. Set --warmup-mode off "
                "to disable this behavior."
            )

        # Explicit warmup shapes need a request path unless an existing server
        # default already supplies the synthetic startup request.
        if (
            self.warmup_resolutions is not None or self.warmup_num_frames is not None
        ) and self.warmup_mode in (None, "off"):
            self.warmup_mode = "request"

        # BCG captures every graph during a synthetic warmup forward at startup
        # so serving never records a fresh graph.
        if (
            self.enable_breakable_cuda_graph
            and self.disagg_role == RoleType.MONOLITHIC
            and not self.comfyui_mode
        ):
            self.warmup_mode = "server"

        # Disaggregated roles do not host the HTTP startup request. Preserve
        # warmup intent, but schedule it on the first request instead.
        if self.disagg_role != RoleType.MONOLITHIC and self.warmup_mode == "server":
            self.warmup_mode = "request"

        if self.warmup_mode is None:
            self.warmup_mode = "off"

        if self.bcg_extra_warmup_sampling_params:
            if not (
                self.enable_breakable_cuda_graph
                and self.warmup_mode == "server"
                and self.warmup_resolutions
            ):
                raise ValueError(
                    "--bcg-extra-warmup-sampling-params requires server BCG warmup "
                    "with --warmup-resolutions"
                )
            if not all(
                isinstance(case, dict) for case in self.bcg_extra_warmup_sampling_params
            ):
                raise ValueError(
                    "--bcg-extra-warmup-sampling-params expects JSON objects"
                )

    @staticmethod
    def _require_port(port: int, name: str) -> None:
        """Raise if *port* is occupied (used under ``--strict-ports``)."""
        if not is_port_available(port):
            raise RuntimeError(
                f"{name} port {port} is unavailable and --strict-ports is enabled. "
                f"Either use a different port or disable --strict-ports."
            )

    def _adjust_network_ports(self):
        # standalone roles only need an HTTP port when exposing metrics
        needs_http = self.enable_metrics or self.disagg_role in (
            RoleType.MONOLITHIC,
            RoleType.SERVER,
        )

        if self.strict_ports:
            requested_ports = []
            if needs_http:
                requested_ports.append((self.port, "HTTP"))
            for replica in range(self.dp_size or 1):
                requested_ports.append(
                    (self.scheduler_port + replica, f"Scheduler[{replica}]")
                )
            if self.master_port is not None:
                requested_ports.append((self.master_port, "Master"))
            seen_ports: dict[int, str] = {}
            for port, name in requested_ports:
                if port in seen_ports:
                    raise RuntimeError(
                        f"{name} port {port} duplicates {seen_ports[port]} port and "
                        "--strict-ports is enabled."
                    )
                seen_ports[port] = name
                self._require_port(port, name)
        else:
            settled_ports: set[int] = set()
            if needs_http:
                self.port = self.settle_port(self.port)
                settled_ports.add(self.port)
            initial_scheduler_port = self.scheduler_port + (
                random.randint(0, 100) if self.scheduler_port == 5555 else 0
            )
            self.scheduler_port = self.settle_port(
                initial_scheduler_port, avoid=settled_ports
            )
            settled_ports.add(self.scheduler_port)
            self.scheduler_ports = [self.scheduler_port]
            for _ in range((self.dp_size or 1) - 1):
                port = self.settle_port(
                    self.scheduler_ports[-1] + 1, avoid=settled_ports
                )
                settled_ports.add(port)
                self.scheduler_ports.append(port)
            if self.master_port is not None:
                self.master_port = self.settle_port(
                    self.master_port, 37, avoid=settled_ports
                )

    def _resolve_cfg_and_sp_degrees(self) -> "_ResolvedParallelism":
        """Read-only resolution of effective TP/DP/PP/CFG/SP degrees, shared
        between startup auto-tuning and ``_adjust_parallelism``."""
        sp_unspecified = self.sp_degree is None
        ulysses_unspecified = self.ulysses_degree is None
        ring_unspecified = self.ring_degree is None
        cfg_unspecified = self.enable_cfg_parallel is None

        tp_size = self.tp_size or 1
        dp_size = self.dp_size or 1
        pp_size = max(1, self.pp_size or 1)
        num_gpus = (
            tp_size if (current_platform.is_cpu() and tp_size > 1) else self.num_gpus
        )

        enable_cfg = self.enable_cfg_parallel
        cfg_degree = self.cfg_parallel_degree
        auto_cfg_enabled = False
        auto_cfg_disabled = False

        # --cfg-parallel-size takes precedence over --enable-cfg-parallel bool.
        if cfg_degree is not None:
            if cfg_degree == 1:
                enable_cfg = False
            elif cfg_degree > 1:
                enable_cfg = True
            cfg_unspecified = False

        # Auto-enable CFG parallel when user hasn't set any parallelism flags
        # and there are enough GPUs. Only auto-enable for models whose default
        # SamplingParams use classifier-free guidance (negative_prompt is not None),
        # because non-CFG models (e.g. FLUX) crash when CFG parallel splits ranks.
        if cfg_unspecified:
            deployment_config = self.pipeline_config.get_model_deployment_config()
            auto_cfg_parallel_degree = deployment_config.get_auto_cfg_parallel_degree(
                num_gpus
            )
            if auto_cfg_parallel_degree < 1:
                enable_cfg = False
            else:
                cfg_group_size = dp_size * tp_size * pp_size * auto_cfg_parallel_degree
                if (
                    (self.performance_mode or "auto").lower() != "manual"
                    and deployment_config.auto_enable_cfg_parallel
                    and num_gpus >= 2
                    and num_gpus % cfg_group_size == 0
                    and sp_unspecified
                    and ulysses_unspecified
                    and ring_unspecified
                    # K/V gather must span the whole SP group left after CFG.
                    and self.kv_gather_degree in (None, num_gpus // cfg_group_size)
                    and self._model_default_uses_cfg()
                ):
                    cfg_degree = auto_cfg_parallel_degree
                    enable_cfg = auto_cfg_parallel_degree > 1
                    auto_cfg_enabled = enable_cfg
                    auto_cfg_disabled = not enable_cfg
                else:
                    enable_cfg = False

        if cfg_degree is None:
            cfg_degree = 2 if enable_cfg else 1

        # adjust sp_degree: allocate all remaining GPUs after TP, PP and DP
        if self.sp_degree is not None:
            sp_degree = self.sp_degree
        elif current_platform.is_cpu():
            # CPU supports Ulysses / KV-Gather SP (including 2D composition).
            sp_degree = (self.ulysses_degree or 1) * (self.kv_gather_degree or 1)
        else:
            num_gpus_per_group = dp_size * tp_size * pp_size
            if enable_cfg:
                num_gpus_per_group *= cfg_degree
            if num_gpus % num_gpus_per_group == 0:
                sp_degree = num_gpus // num_gpus_per_group
            else:
                # Will be validated later
                sp_degree = 1

        return _ResolvedParallelism(
            tp_size=tp_size,
            dp_size=dp_size,
            cfg_parallel_degree=cfg_degree,
            enable_cfg_parallel=bool(enable_cfg),
            sp_degree=max(1, sp_degree),
            auto_cfg_enabled=auto_cfg_enabled,
            auto_cfg_disabled=auto_cfg_disabled,
        )

    def _adjust_parallelism(self):
        if self.tp_size is None:
            self.tp_size = 1

        if current_platform.is_cpu() and self.tp_size > 1:
            # CPU platform reuse num_gpus to represent num cpu numa nodes as devices
            self.num_gpus = self.tp_size

        resolved = self._resolve_cfg_and_sp_degrees()
        self.enable_cfg_parallel = resolved.enable_cfg_parallel
        self.cfg_parallel_degree = resolved.cfg_parallel_degree
        if resolved.auto_cfg_enabled:
            logger.info(
                "Automatically enabled CFG parallel at degree %d for %d GPUs "
                "because this model uses classifier-free guidance by default. "
                "A request that turns CFG off still runs, but it has one branch, "
                "so the other CFG rank(s) recompute it redundantly. Override with "
                "--cfg-parallel-size 1, --tp-size, or --sp-degree / --ulysses-degree.",
                self.cfg_parallel_degree,
                self.num_gpus,
            )
        elif resolved.auto_cfg_disabled:
            logger.info(
                "Automatically disabled CFG parallel for %d GPUs based on model deployment config.",
                self.num_gpus,
            )

        if self.sp_degree is None:
            self.sp_degree = resolved.sp_degree
        if (
            self.ulysses_degree is None
            and self.ring_degree is None
            and self.kv_gather_degree is None
            and self.sp_degree != 1
        ):
            if self.sp_degree == 2:
                # measured-win zone for the K/V-gather exchange; alias
                # ulysses_degree=2 so layers/DiTs that cannot take K/V gather
                # fall back seamlessly to Ulysses over the 2-rank SP group
                self.kv_gather_degree = 2
                self.ulysses_degree = 2
                self.sp_split_auto = True
                logger.info(
                    "Automatically set kv_gather_degree=sp_degree=2; set "
                    "--ulysses-degree explicitly to keep the Ulysses exchange"
                )
            elif (auto_u := self._auto_sp_ulysses_degree())[1] is not None:
                u, reason = auto_u
                if u > 1:
                    self.ulysses_degree = u
                    self.kv_gather_degree = self.sp_degree // u
                    self.sp_split_auto = True
                    logger.info(
                        "Automatically set 2D SP ulysses_degree=%d, "
                        "kv_gather_degree=%d (sp_degree=%d): %s",
                        self.ulysses_degree,
                        self.kv_gather_degree,
                        self.sp_degree,
                        reason,
                    )
                else:
                    self.kv_gather_degree = self.sp_degree
                    self.sp_split_auto = True
                    logger.info(
                        "Automatically set kv_gather_degree=sp_degree=%d: %s",
                        self.sp_degree,
                        reason,
                    )
            else:
                self.ulysses_degree = self.sp_degree
                logger.info(
                    "Automatically set ulysses_degree=sp_degree=%d for the "
                    "sequence-parallel process-group layout",
                    self.ulysses_degree,
                )

        if self.kv_gather_degree is None:
            self.kv_gather_degree = 1

        if self.ring_degree is None:
            self.ring_degree = 1
            logger.debug(f"Ring degree not set, using default value {self.ring_degree}")

        if self.kv_gather_degree > 1 and self.ring_degree > 1:
            raise ValueError(
                "kv_gather_degree does not compose with ring_degree; "
                "both occupy the outer sequence-sharding slot"
            )

        if self.ulysses_degree is None:
            self.ulysses_degree = 1
            logger.debug(
                f"Ulysses degree not set, using default value {self.ulysses_degree}"
            )

        if current_platform.is_cpu():
            # On CPU, the number of GPUs is determined by the TP and SP degrees.
            self.num_gpus = self.tp_size * self.sp_degree

        fsdp_domain_size = self.sp_degree * self.cfg_parallel_degree
        if self.hsdp_shard_dim is None:
            if (
                self.use_fsdp_inference
                and self.dp_size > 1
                and self.hsdp_replicate_dim > 1
            ):
                raise ValueError(
                    "With --dp-size > 1, --hsdp-replicate-dim is scoped within "
                    "each DP replica's non-TP domain (sp_degree * "
                    f"cfg_parallel_degree = {fsdp_domain_size}) rather than "
                    f"across global DP replicas (got dp_size={self.dp_size}, "
                    f"hsdp_replicate_dim={self.hsdp_replicate_dim}). Omit "
                    "--hsdp-replicate-dim to default to hsdp_replicate_dim=1, "
                    f"hsdp_shard_dim={fsdp_domain_size}, or pass "
                    "--hsdp-shard-dim explicitly to confirm intra-replica HSDP."
                )
            fsdp_bound = (
                fsdp_domain_size
                if self.tp_size > 1 or self.dp_size > 1 or self.pp_size > 1
                else self.num_gpus
            )
            if (
                self.hsdp_replicate_dim > 1
                and fsdp_bound % self.hsdp_replicate_dim == 0
            ):
                self.hsdp_shard_dim = fsdp_bound // self.hsdp_replicate_dim
            else:
                self.hsdp_shard_dim = fsdp_bound

        if (
            self.use_fsdp_inference
            and self.tp_size > 1
            and fsdp_domain_size == 1
            and not self.is_arg_explicitly_set("use_fsdp_inference")
        ):
            logger.warning(
                "Disabling automatic use_fsdp_inference because no intra-replica "
                "non-TP ranks remain to shard over (tp_size=%d, dp_size=%d, "
                "sp_degree=%d, cfg_parallel_degree=%d).",
                self.tp_size,
                self.dp_size,
                self.sp_degree,
                self.cfg_parallel_degree,
            )
            self.use_fsdp_inference = False

    def _dit_arch_config(self):
        dit_config = getattr(self.pipeline_config, "dit_config", None)
        return getattr(dit_config, "arch_config", None)

    def _dit_num_attention_heads(self) -> int:
        """Head count from the DiT arch config, or 0 when the config does not set it."""
        arch_config = self._dit_arch_config()
        return getattr(arch_config, "num_attention_heads", 0) or 0

    def _dit_num_kv_heads(self) -> int:
        arch_config = self._dit_arch_config()
        if arch_config is None:
            return 0
        for attr in _DIT_KV_HEAD_ATTRS:
            value = getattr(arch_config, attr, None)
            if value:
                return int(value)
        return 0

    def _auto_sp_ulysses_degree(self) -> tuple[int, str | None]:
        """Choose Ulysses degree for auto-SP (>2 ranks) given TP-local Q/KV heads.

        Returns ``(sp_degree, None)`` when full Ulysses is valid (including GQA
        models whose TP-local KV heads are replicated via
        ``_expand_kv_heads_for_ulysses``), ``(gcd(local_q_heads, sp_degree), reason)``
        for 2D ``Ulysses x K/V-Gather`` when ``local_q_heads`` does not divide
        ``sp_degree``, or ``(1, reason)`` for 1D K/V-gather fallback.
        """
        tp_size = self.tp_size
        sp_degree = self.sp_degree
        if tp_size < 1 or sp_degree <= 1:
            return sp_degree, None

        q_heads = self._dit_num_attention_heads()
        local_q_heads = 0
        if q_heads > 0:
            if q_heads % tp_size != 0:
                return (
                    1,
                    f"the DiT's {q_heads} query heads do not divide across "
                    f"tp_size={tp_size}",
                )
            local_q_heads = q_heads // tp_size

        kv_heads = self._dit_num_kv_heads()
        if kv_heads > 0:
            # Mirror QKVParallelLinear: replicate KV heads when tp_size >= kv_heads
            # (1 local KV head per TP rank), otherwise shard them across TP.
            if tp_size >= kv_heads:
                if tp_size % kv_heads != 0:
                    return (
                        1,
                        f"tp_size={tp_size} is not divisible by the DiT's "
                        f"{kv_heads} KV heads",
                    )
                local_kv_heads = 1
            else:
                if kv_heads % tp_size != 0:
                    return (
                        1,
                        f"the DiT's {kv_heads} KV heads do not divide across "
                        f"tp_size={tp_size}",
                    )
                local_kv_heads = kv_heads // tp_size
            if local_q_heads > 0 and local_q_heads % local_kv_heads != 0:
                return (
                    1,
                    f"the DiT's {local_q_heads} TP-local query heads are not "
                    f"divisible by {local_kv_heads} TP-local KV heads",
                )

        if local_q_heads > 0 and local_q_heads % sp_degree != 0:
            u = math.gcd(local_q_heads, sp_degree)
            return (
                u,
                f"the DiT's {local_q_heads} TP-local query heads "
                f"({q_heads} / tp_size={tp_size}) share gcd={u} with "
                f"sp_degree={sp_degree}",
            )

        return sp_degree, None

    def _model_default_uses_cfg(self) -> bool:
        """
        Check whether the model uses classifier-free guidance by default.

        CFG is active when *both* ``negative_prompt is not None`` and ``guidance_scale > 1``.
        A ``guidance_scale`` of None (resolved per request, e.g. FLUX.3) does not count.
        """
        from sglang.multimodal_gen.registry import get_model_info

        model_info = get_model_info(
            self.model_path, self.backend, self.model_id, revision=self.revision
        )
        if model_info is None:
            return False
        default_params = model_info.sampling_param_cls()
        guidance_scale = getattr(default_params, "guidance_scale", None)

        return (
            getattr(default_params, "negative_prompt", None) is not None
            and guidance_scale is not None
            and guidance_scale > 1.0
        )

    @staticmethod
    def _is_ltx23_model_path(model_path: str | None) -> bool:
        if not model_path:
            return False
        normalized = model_path.lower()
        return any(
            token in normalized
            for token in (
                "lightricks/ltx-2.3",
                "models--lightricks--ltx-2.3",
                "lightricks__ltx-2.3",
            )
        )

    def _adjust_platform_specific(self):
        if current_platform.is_mps():
            if self.num_gpus != 1:
                raise ValueError("MPS currently supports only --num-gpus 1")
            if self.component_residency is not None and any(
                mode not in (RESIDENT, LAYERWISE_OFFLOAD)
                for mode in self.component_residency.values()
            ):
                raise ValueError(
                    "MPS supports only resident or layerwise-offload component "
                    "residency"
                )
            self.use_fsdp_inference = False

    def is_arg_explicitly_set(self, arg_name: str) -> bool:
        return arg_name in self._explicit_arg_names

    def canonical_residency_mode(self, component_name: str) -> str | None:
        """Resolve the canonical selector for one component, if present."""
        return resolve_component_residency_mode(
            component_name, self.component_residency
        )

    def explicit_residency_mode(self, component_name: str) -> str | None:
        """Resolve explicit controls in canonical-to-compatibility priority."""
        mode = self.canonical_residency_mode(component_name)
        if mode is not None:
            return mode

        if self.is_explicit_layerwise_offload_component(component_name):
            return LAYERWISE_OFFLOAD

        if self.is_arg_explicitly_set("cpu_offload_components"):
            if not self.cpu_offload_components:
                return RESIDENT
            if cpu_offload_component_matches(
                component_name, self.cpu_offload_components
            ):
                return COMPONENT_OFFLOAD

        legacy_flag = self._legacy_component_offload_flag(component_name)
        if legacy_flag is not None and self.is_arg_explicitly_set(legacy_flag):
            legacy_values = {
                "dit_cpu_offload": self.dit_cpu_offload,
                "text_encoder_cpu_offload": self.text_encoder_cpu_offload,
                "image_encoder_cpu_offload": self.image_encoder_cpu_offload,
                "vae_cpu_offload": self.vae_cpu_offload,
            }
            return COMPONENT_OFFLOAD if legacy_values[legacy_flag] else RESIDENT

        # ``--dit-layerwise-offload false`` historically has no matching CPU
        # flag, but explicitly requests that the DiT not be layerwise-offloaded.
        if is_legacy_dit_offload_component_name(component_name) and (
            self.is_arg_explicitly_set("dit_layerwise_offload")
        ):
            return RESIDENT
        return None

    @staticmethod
    def _legacy_component_offload_flag(component_name: str) -> str | None:
        if is_legacy_dit_offload_component_name(component_name):
            return "dit_cpu_offload"
        if is_text_encoder_component_name(component_name):
            return "text_encoder_cpu_offload"
        if is_image_encoder_component_name(component_name):
            return "image_encoder_cpu_offload"
        if is_vae_component_name(component_name):
            return "vae_cpu_offload"
        return None

    def residency_mode(self, component_name: str) -> str:
        """Return the effective residency mode for a loaded component."""
        if current_platform.is_cpu():
            return RESIDENT
        if component_name in self._required_resident_components:
            return RESIDENT
        auto_mode = self.auto_residency_mode(component_name)
        if auto_mode is not None:
            return auto_mode
        return self.configured_residency_mode(component_name)

    def configured_residency_mode(self, component_name: str) -> str:
        """Placement from user options and startup defaults, ignoring runtime overrides."""
        if current_platform.is_cpu():
            return RESIDENT

        explicit_mode = self.explicit_residency_mode(component_name)
        if explicit_mode is not None:
            return explicit_mode

        default_mode = self.__dict__.get("_default_residency_modes", {}).get(
            component_name
        )
        if default_mode is not None:
            return default_mode

        component_names = normalize_layerwise_offload_components(
            self.layerwise_offload_components
        )
        if self._component_layerwise_capabilities.get(component_name, True):
            if component_names and (
                LAYERWISE_OFFLOAD_ALL_COMPONENTS in component_names
                or layerwise_component_matches_any_selection(
                    component_name, component_names
                )
                or (
                    LAYERWISE_OFFLOAD_DIT_GROUP in component_names
                    and is_dit_component_name(component_name)
                )
            ):
                return LAYERWISE_OFFLOAD

        if self.cpu_offload_components is not None:
            if cpu_offload_component_matches(
                component_name, self.cpu_offload_components
            ):
                return COMPONENT_OFFLOAD
        if is_legacy_dit_offload_component_name(component_name):
            return COMPONENT_OFFLOAD if self.dit_cpu_offload else RESIDENT
        if is_text_encoder_component_name(component_name):
            return COMPONENT_OFFLOAD if self.text_encoder_cpu_offload else RESIDENT
        if is_image_encoder_component_name(component_name):
            return COMPONENT_OFFLOAD if self.image_encoder_cpu_offload else RESIDENT
        if is_vae_component_name(component_name):
            return COMPONENT_OFFLOAD if self.vae_cpu_offload else RESIDENT
        return RESIDENT

    def component_residency_requirement(self, component_name: str) -> str | None:
        """The feature that requires this component resident, if any."""
        return self._required_resident_components.get(component_name)

    def auto_residency_mode(self, component_name: str) -> str | None:
        return self.__dict__.get("_auto_residency_modes", {}).get(component_name)

    def set_auto_residency_mode(self, component_name: str, mode: str) -> None:
        if mode not in COMPONENT_RESIDENCY_MODES:
            raise ValueError(f"invalid auto residency mode {mode!r}")
        owner = self._required_resident_components.get(component_name)
        if owner is not None and mode != RESIDENT:
            raise ValueError(
                f"cannot set {component_name!r} to {mode!r}; "
                f"{owner} requires it resident"
            )
        self.__dict__.setdefault("_auto_residency_modes", {})[component_name] = mode

    def clear_auto_residency_mode(self, component_name: str) -> None:
        self.__dict__.get("_auto_residency_modes", {}).pop(component_name, None)

    def set_default_residency_mode(self, component_name: str, mode: str) -> None:
        if mode not in COMPONENT_RESIDENCY_MODES:
            raise ValueError(f"invalid default residency mode {mode!r}")
        self.__dict__.setdefault("_default_residency_modes", {})[component_name] = mode

    def host_pin_budget(self) -> "HostPinBudget":
        """This worker's HostPin ledger, shared by every pinned-host spender.

        Kept out of the dataclass fields so serialization and logging of
        ServerArgs stay unchanged.
        """
        from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
            HostPinBudget,
        )

        budget = self.__dict__.get("_host_pin_budget")
        if budget is None:
            budget = HostPinBudget(node_local_ranks=self.node_local_gpu_worker_count)
            self.__dict__["_host_pin_budget"] = budget
        return budget

    def should_cpu_offload_component(self, component_name: str) -> bool:
        return self.residency_mode(component_name) in (
            COMPONENT_OFFLOAD,
            SNAPSHOT_OFFLOAD,
        )

    def should_start_component_on_cpu(self, component_name: str) -> bool:
        return self.residency_mode(component_name) in (
            COMPONENT_OFFLOAD,
            SNAPSHOT_OFFLOAD,
            LAYERWISE_OFFLOAD,
        )

    def require_component_resident(
        self, component_name: str, *, feature_name: str
    ) -> None:
        configured_mode = self.explicit_residency_mode(component_name)
        if configured_mode is not None and configured_mode != RESIDENT:
            raise ValueError(
                f"{feature_name} requires {component_name!r} to be resident; "
                f"got {configured_mode!r} from an explicit residency option"
            )
        self._required_resident_components.setdefault(component_name, feature_name)

    def should_use_fsdp_for_component(self, component_name: str) -> bool:
        return bool(
            self.use_fsdp_inference
            and component_name not in self._fsdp_disabled_components
            and self.residency_mode(component_name) == RESIDENT
        )

    def disable_fsdp_for_component(self, component_name: str) -> None:
        self._fsdp_disabled_components.add(component_name)

    def record_component_layerwise_capability(
        self, component_name: str, *, supported: bool
    ) -> None:
        self._component_layerwise_capabilities[component_name] = supported

    @property
    def node_local_gpu_worker_count(self) -> int:
        """GPU worker processes sharing this node's host memory.

        Per-process host budgets divide by it, because each worker reads the
        same host-wide free-memory number.
        """
        return max(1, self.num_gpus // max(1, self.nnodes))

    def has_layerwise_offload_components(self) -> bool:
        return bool(
            self.dit_layerwise_offload
            or self.layerwise_offload_components
            or (
                self.component_residency
                and LAYERWISE_OFFLOAD in self.component_residency.values()
            )
        )

    def should_configure_layerwise_offload_for_lazy_component(
        self, component_name: str
    ) -> bool:
        """Return whether a lazy-loaded component needs layerwise setup."""
        return self.residency_mode(component_name) == LAYERWISE_OFFLOAD

    def is_explicit_layerwise_offload_component(self, component_name: str) -> bool:
        if self.canonical_residency_mode(component_name) == LAYERWISE_OFFLOAD:
            return True

        if self.is_arg_explicitly_set("layerwise_offload_components"):
            selected_components = normalize_layerwise_offload_components(
                self.layerwise_offload_components
            )
            if selected_components and (
                LAYERWISE_OFFLOAD_ALL_COMPONENTS in selected_components
                or layerwise_component_matches_any_selection(
                    component_name, selected_components
                )
                or (
                    LAYERWISE_OFFLOAD_DIT_GROUP in selected_components
                    and is_dit_component_name(component_name)
                )
            ):
                return True

        return bool(
            self.is_arg_explicitly_set("dit_layerwise_offload")
            and self.dit_layerwise_offload
            and is_dit_component_name(component_name)
        )

    @property
    def is_dit_layerwise_offload_selected(self) -> bool:
        """Return whether the primary DiT resolves to layerwise offload."""
        return self.residency_mode("transformer") == LAYERWISE_OFFLOAD

    def _adjust_layerwise_offload_components(self):
        selected_component_names = normalize_layerwise_offload_components(
            self.layerwise_offload_components
        )
        if self.dit_layerwise_offload:
            if selected_component_names is None:
                selected_component_names = [LAYERWISE_OFFLOAD_DIT_GROUP]
            elif LAYERWISE_OFFLOAD_DIT_GROUP not in selected_component_names:
                selected_component_names = [
                    LAYERWISE_OFFLOAD_DIT_GROUP,
                    *selected_component_names,
                ]

        self.layerwise_offload_components = selected_component_names
        self._clear_non_dit_component_offload_for_layerwise_groups(
            selected_component_names or ()
        )

        has_explicit_dit_offload = bool(
            self.canonical_residency_mode("transformer")
            in (COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD, LAYERWISE_OFFLOAD)
            or self.is_explicit_layerwise_offload_component("transformer")
            or (
                self.is_arg_explicitly_set("cpu_offload_components")
                and cpu_offload_component_matches(
                    "transformer", self.cpu_offload_components
                )
            )
            or (self.is_arg_explicitly_set("dit_cpu_offload") and self.dit_cpu_offload)
        )
        if (
            self.is_arg_explicitly_set("dit_layerwise_offload")
            and not self.dit_layerwise_offload
            and not has_explicit_dit_offload
        ):
            self.dit_cpu_offload = False

    def _clear_non_dit_component_offload_for_layerwise_groups(
        self, selected_component_names: tuple[str, ...] | list[str]
    ) -> None:
        selected = set(selected_component_names)
        select_all = LAYERWISE_OFFLOAD_ALL_COMPONENTS in selected
        disabled_explicit_flags: list[str] = []

        if (select_all or LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP in selected) and (
            self.text_encoder_cpu_offload is not False
        ):
            self.text_encoder_cpu_offload = False
            if self.is_arg_explicitly_set("text_encoder_cpu_offload"):
                disabled_explicit_flags.append("text_encoder_cpu_offload")
        if (select_all or LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP in selected) and (
            self.image_encoder_cpu_offload is not False
        ):
            self.image_encoder_cpu_offload = False
            if self.is_arg_explicitly_set("image_encoder_cpu_offload"):
                disabled_explicit_flags.append("image_encoder_cpu_offload")
        if (select_all or LAYERWISE_OFFLOAD_VAE_GROUP in selected) and (
            self.vae_cpu_offload is not False
        ):
            self.vae_cpu_offload = False
            if self.is_arg_explicitly_set("vae_cpu_offload"):
                disabled_explicit_flags.append("vae_cpu_offload")

        if disabled_explicit_flags:
            logger.info(
                "Ignoring component-offload flags because layerwise offload "
                "controls the same component groups: %s",
                ", ".join(disabled_explicit_flags),
            )

    def _adjust_autocast(self):
        if self.disable_autocast is None:
            self.disable_autocast = not self.pipeline_config.enable_autocast

    def _parse_attention_backend_config(self, config_str: str) -> dict[str, Any]:
        """parse attention backend config from string."""
        if not config_str:
            return {}

        # 1. treat as file path
        if os.path.exists(config_str):
            if config_str.endswith((".yaml", ".yml")):
                with open(config_str, "r") as f:
                    return yaml.safe_load(f)
            elif config_str.endswith(".json"):
                with open(config_str, "r") as f:
                    return json.load(f)

        # 2. treat as JSON string
        try:
            return json.loads(config_str)
        except json.JSONDecodeError:
            pass

        # 3. treat as k=v pairs (simple implementation). e.g., "sparsity=0.5,enable_x=true"
        try:
            config = {}
            pairs = config_str.split(",")
            for pair in pairs:
                k, v = pair.split("=", 1)
                k = k.strip()
                v = v.strip()
                if v.lower() == "true":
                    v = True
                elif v.lower() == "false":
                    v = False
                elif v.replace(".", "", 1).isdigit():
                    v = float(v) if "." in v else int(v)
                config[k] = v
            return config
        except Exception:
            raise ValueError(f"Could not parse attention backend config: {config_str}")

    def __post_init__(self):
        if not 0 <= self.conditioning_cache_max_size_mb < float("inf"):
            raise ValueError(
                "conditioning_cache_max_size_mb must be finite and nonnegative"
            )
        if not self._explicit_arg_names:
            self._explicit_arg_names = _infer_direct_constructor_explicit_arg_names(
                self
            )

        current_platform.apply_server_args_defaults(self)
        # configure logger before use
        configure_logger(server_args=self)

        component_paths: dict[str, str] = {}
        component_weights_paths = dict(self.component_weights_paths)
        migrated_component_weight_path = False
        for component, path in self.component_paths.items():
            if not is_explicit_weight_file_reference(path):
                component_paths[component] = path
                continue
            existing = component_weights_paths.get(component)
            if existing is not None and existing != path:
                raise ValueError(
                    f"Conflicting weight overrides for component {component!r}: "
                    f"{existing!r} and {path!r}"
                )
            component_weights_paths[component] = path
            migrated_component_weight_path = True
        if migrated_component_weight_path and self.is_arg_explicitly_set(
            "component_paths"
        ):
            self._explicit_arg_names.add("component_weights_paths")
        self.component_paths = component_paths
        self.component_weights_paths = component_weights_paths
        self.component_precisions = _normalize_component_precisions(
            self.component_precisions
        )
        normalized_direct_gpu_loading: dict[str, bool] = {}
        for component, enabled in self.component_direct_gpu_weight_loading.items():
            component_name = str(component).strip().replace("-", "_")
            if not component_name or not isinstance(enabled, bool):
                raise ValueError(
                    "Component direct GPU loading entries require a component and "
                    "a boolean value"
                )
            normalized_direct_gpu_loading[component_name] = enabled
        self.component_direct_gpu_weight_loading = normalized_direct_gpu_loading
        normalized_quantizations: dict[str, str] = {}
        for component, quantization in self.component_quantizations.items():
            component = str(component).strip().replace("-", "_")
            quantization = str(quantization).strip().lower()
            if not component or not quantization:
                raise ValueError(
                    "Component quantization entries require a component and method"
                )
            previous = normalized_quantizations.get(component)
            if previous is not None and previous != quantization:
                raise ValueError(
                    f"Conflicting quantization overrides for {component!r}: "
                    f"{previous!r} and {quantization!r}"
                )
            normalized_quantizations[component] = quantization
        self.component_quantizations = normalized_quantizations
        normalized_ignored_layers: dict[str, list[str]] = {}
        for component, layers in self.component_quantization_ignored_layers.items():
            component = str(component).strip().replace("-", "_")
            if isinstance(layers, str):
                layers = [layers]
            if (
                not component
                or not isinstance(layers, (list, tuple))
                or not all(isinstance(layer, str) and layer.strip() for layer in layers)
            ):
                raise ValueError(
                    "Component quantization ignored layers require a component "
                    "and non-empty layer patterns"
                )
            normalized_ignored_layers[component] = [layer.strip() for layer in layers]
        missing_quantization = set(normalized_ignored_layers) - set(
            self.component_quantizations
        )
        if missing_quantization:
            raise ValueError(
                "Component quantization ignored layers require a matching "
                "quantization override for: "
                f"{', '.join(sorted(missing_quantization))}"
            )
        self.component_quantization_ignored_layers = normalized_ignored_layers
        self._normalize_quantization_overrides()

        # Convert string disagg_role to enum (from CLI/config)
        if isinstance(self.disagg_role, str):
            self.disagg_role = RoleType.from_string(self.disagg_role)
        if (
            any(
                value is not None
                for value in (self.stage_role, self.stage_node, self.stage_endpoint)
            )
            and self.stage_deployment is None
        ):
            raise ValueError("Stage worker selectors require --stage-deployment")
        self._validate_disagg_capability()
        self.gpu_ids = normalize_gpu_ids(self.gpu_ids)

        # 1. adjust parameters
        self._adjust_parameters()

        # 2. Validate parameters
        self._validate_parameters()

        # log clean server_args
        try:
            safe_args = _sanitize_for_logging(self, key_hint="server_args")
            logger.info("server_args: %s", json.dumps(safe_args, ensure_ascii=False))
        except Exception:
            # Fallback to default repr if sanitization fails
            logger.info(f"server_args: {self}")

    @staticmethod
    def add_cli_args(parser: FlexibleArgumentParser) -> FlexibleArgumentParser:
        parser.add_argument(
            "--action-session-gpu-budget-mib",
            type=int,
            default=None,
            help="Per-worker budget in MiB for retained action session tensors.",
        )
        # Model and path configuration
        parser.add_argument(
            "--model-path",
            type=str,
            help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
        )
        parser.add_argument(
            "--model-subfolder",
            type=str,
            default=ServerArgs.model_subfolder,
            help=(
                "Advanced override for a Diffusers pipeline subfolder inside the "
                "model repository. Prefer --model-variant when a model exposes "
                "semantic variant-to-weights routing."
            ),
        )
        parser.add_argument(
            "--model-variant",
            type=str,
            default=ServerArgs.model_variant,
            help=(
                "Semantic checkpoint variant to serve. Models with partitioned "
                "checkpoints use this value to select the compatible weights "
                "without exposing repository subfolder layout. MiniMax H3: "
                "fl2va, ref2va, or fl2va+ref2va (both transformers in one "
                "server, each request on its task's; the automatic memory "
                "policy keeps both resident when they fit)."
            ),
        )
        parser.add_argument(
            "--minimax-h3-adaln-online",
            action=StoreBoolean,
            default=ServerArgs.minimax_h3_adaln_online,
            help=(
                "Rebuild MiniMax H3 AdaLN outputs from the checkpoint per "
                "request instead of keeping the 24.2 GiB of adaln_proj weights "
                "resident. Works with any step count or schedule and needs no "
                "prebuilt artifact. Requires unquantized weights."
            ),
        )
        parser.add_argument(
            "--minimax-h3-adaln-plan-width",
            type=int,
            default=ServerArgs.minimax_h3_adaln_plan_width,
            help=(
                "Widest timestep plan --minimax-h3-adaln-online sizes its slab "
                "for. The default 4 covers every task; a deployment serving "
                "only t2va (2) or fl2va (3) can shrink the slab proportionally. "
                "A request exceeding it is rejected rather than truncated."
            ),
        )
        parser.add_argument(
            "--minimax-h3-adaln-host-cache-gb",
            type=float,
            default=ServerArgs.minimax_h3_adaln_host_cache_gb,
            help=(
                "Pinned host memory (decimal GB, per rank) caching AdaLN plans "
                "built by --minimax-h3-adaln-online, so a plan set evicted "
                "from the GPU slab swaps back in over PCIe instead of "
                "re-reading the 24.2 GiB checkpoint (measured 5.8-6.7 s). One "
                "50-step schedule needs ~0.9 (t2va) / 1.33 (fl2va) / 1.77 "
                "(ref2va) GB. Auto uses 8 GB, or 0 for image releases whose "
                "fixed timestep plans all fit on the GPU. Groups are evicted "
                "LRU and over-cap groups just recompute. 0 disables the tier."
            ),
        )
        parser.add_argument(
            "--minimax-h3-adaln-cache-path",
            type=str,
            default=ServerArgs.minimax_h3_adaln_cache_path,
            help=(
                "Path to a precomputed MiniMax H3 AdaLN cache. This only "
                "supports the matching unquantized H3 checkpoint and rejects "
                "requests whose timestep embeddings are not present in the cache."
            ),
        )
        parser.add_argument(
            "--model-id",
            type=str,
            default=ServerArgs.model_id,
            help=(
                "Override the model ID used for config resolution. "
                "Useful when --model-path is a local directory whose name does not match "
                "any registered HF repo name. Use a full repo ID (e.g. 'Qwen/Qwen-Image') "
                "or a short name that identifies one config (e.g. 'Qwen-Image')."
            ),
        )
        parser.add_argument(
            "--served-model-name",
            type=str,
            default=ServerArgs.served_model_name,
            help=(
                "Override the model name exposed by /v1/models and used in generation "
                "responses. Defaults to --model-id if set, otherwise --model-path."
            ),
        )
        parser.add_argument(
            "--pipeline",
            "--pipeline-class-name",
            dest="pipeline_class_name",
            type=str,
            default=ServerArgs.pipeline_class_name,
            help=(
                "Advanced override for pipeline class selection from the model registry "
                "or model_index.json. Must match a registered pipeline_name."
            ),
        )
        parser.add_argument(
            "--load-diffusion-decoder",
            action=StoreBoolean,
            default=ServerArgs.load_diffusion_decoder,
            help=(
                "Load the optional LTX-2.5 diffusion decoder so requests may set "
                "use_diffusion_decoder. Offline generate enables this automatically "
                "when --use-diffusion-decoder is passed."
            ),
        )
        # attention
        parser.add_argument(
            "--attention-backend",
            type=str,
            default=None,
            help=(
                "The global attention backend. Native DiT components treat it as "
                "strict; auxiliary native components use a compatible fallback when "
                "needed. Use --component-attention-backends for a component-scoped "
                "choice. For diffusers pipelines, use names such as flash, "
                "_flash_3_hub, sage, or xformers."
            ),
        )
        parser.add_argument(
            "--attention-backend-config",
            type=str,
            default=None,
            help="Configuration for the attention backend. Can be a JSON string, a path to a JSON/YAML file, or key=value pairs.",
        )
        parser.add_argument(
            "--enable-attention-backend-autotune",
            action=StoreBoolean,
            default=ServerArgs.enable_attention_backend_autotune,
            help=(
                "For native pipelines, time the compatible attention backends on "
                "each layer's first large enough input and keep one only when it "
                "is numerically compatible and faster. Validated on SM90 and SM12x."
            ),
        )
        parser.add_argument(
            "--component-attention-backends",
            type=str,
            default=None,
            help=(
                "Per-component attention backend overrides for native pipelines. "
                "Use component names from model_index.json, e.g. "
                "'text_encoder=torch_sdpa,transformer=fa'."
            ),
        )
        parser.add_argument(
            "--cache-dit-config",
            type=str,
            default=ServerArgs.cache_dit_config,
            help="Path to a Cache-DiT YAML/JSON config. Enables cache-dit for diffusers backend.",
        )

        # HuggingFace specific parameters
        parser.add_argument(
            "--trust-remote-code",
            action=StoreBoolean,
            default=ServerArgs.trust_remote_code,
            help="Trust remote code when loading HuggingFace models",
        )
        parser.add_argument(
            "--revision",
            type=str,
            default=ServerArgs.revision,
            help="The specific model version to use (can be a branch name, tag name, or commit id)",
        )

        parser.add_argument(
            "--performance-mode",
            "--mode",
            type=str,
            choices=PERFORMANCE_MODES,
            default=ServerArgs.performance_mode,
            help=(
                "Preset for performance and memory defaults. "
                "'manual' keeps performance-related server args under explicit user control, no adjustment is made; "
                "'auto' keeps safe defaults and applies high-confidence FSDP/CFG improvements; "
                "'speed' favors GPU-resident execution for lower latency and higher throughput, and may OOM; "
                "'memory' favors lower GPU memory usage; "
                "Explicit offload/FSDP/parallelism flags take precedence."
            ),
        )
        # Parallelism
        parser.add_argument(
            "--enable-nccl-nvls",
            action=StoreBoolean,
            default=ServerArgs.enable_nccl_nvls,
            help="Enable NCCL NVLS when available.",
        )
        parser.add_argument(
            "--num-gpus",
            type=int,
            default=ServerArgs.num_gpus,
            help="The number of GPUs to use.",
        )
        parser.add_argument(
            "--base-gpu-id",
            type=int,
            default=ServerArgs.base_gpu_id,
            help="The starting GPU ID for this instance. Used with --disagg-role "
            "to place role instances on specific GPUs without CUDA_VISIBLE_DEVICES.",
        )
        parser.add_argument(
            "--nnodes",
            type=int,
            default=ServerArgs.nnodes,
            help="The number of nodes for cross-node parallelism. --num-gpus is "
            "the total GPU count across all nodes; each node runs "
            "num_gpus // nnodes local workers.",
        )
        parser.add_argument(
            "--node-rank",
            type=int,
            default=ServerArgs.node_rank,
            help="The rank of this node among --nnodes nodes, in [0, nnodes).",
        )
        parser.add_argument(
            "--dist-init-addr",
            type=str,
            default=ServerArgs.dist_init_addr,
            help="The host:port distributed rendezvous address, reachable from "
            "every node. Required when --nnodes > 1.",
        )
        parser.add_argument(
            "--gpu-ids",
            nargs="+",
            default=None,
            help=(
                "Physical GPU IDs for this instance, e.g. --gpu-ids 0 1 6 7 "
                "or --gpu-ids 0,1,6,7. Overrides --base-gpu-id for standalone "
                "disagg roles."
            ),
        )
        parser.add_argument(
            "--numa-node",
            type=int,
            nargs="+",
            default=ServerArgs.numa_node,
            help=(
                "NUMA node for each GPU worker; the i-th value is for the worker "
                "on local GPU i. If unset, each worker binds to its GPU's NUMA "
                "node on multi-socket NUMA hosts (disable with SGLANG_AUTO_NUMA_BIND=0)."
            ),
        )
        parser.add_argument(
            "--enable-topology-aware-placement",
            action=StoreBoolean,
            default=ServerArgs.enable_topology_aware_placement,
            help=(
                "Map ranks to visible GPUs by NVLink/PCIe locality, prioritizing "
                "TP, SP, PP, then CFG. Requires a single NVIDIA node without "
                "disaggregation or explicit GPU assignments. Topology discovery "
                "requires NVML. Only the search for non-uniform link priorities "
                "is limited to 8 GPUs."
            ),
        )
        parser.add_argument(
            "--tp-size",
            type=int,
            default=None,
            help="The tensor parallelism size. Defaults to 1 if not specified.",
        )
        parser.add_argument(
            "--enable-async-tp",
            action=StoreBoolean,
            default=ServerArgs.enable_async_tp,
            help=(
                "Overlap Cosmos3 BF16 or ModelOpt FP8 projections with PCIe "
                "transfers. Use --tp-size 2 or 4 and --enable-torch-compile false. "
                "At lossless quality, TP4 uses standard TP and TP2 chunks BF16 "
                "GEMMs (including W8A16 steps) only with "
                "--allow-bf16-reduced-precision-reduction false. "
                "Use --enable-topology-aware-placement to keep TP pairs "
                "within a NUMA node when possible."
            ),
        )
        parser.add_argument(
            "--pp-size",
            type=int,
            default=ServerArgs.pp_size,
            help=(
                "Pipeline parallel stages for the DiT. Each stage builds and loads "
                "a contiguous share of the DiT blocks; text encoders and VAEs stay "
                "replicated. Only DiTs that declare pipeline support accept > 1."
            ),
        )
        parser.add_argument(
            "--sp-degree",
            type=int,
            default=None,
            help="The sequence parallelism size. If not specified, will use all remaining GPUs after accounting for TP and DP.",
        )
        parser.add_argument(
            "--ulysses-degree",
            type=int,
            default=ServerArgs.ulysses_degree,
            help="Ulysses sequence parallel degree. Used in attention layer.",
        )
        parser.add_argument(
            "--ring-degree",
            type=int,
            default=ServerArgs.ring_degree,
            help="Ring sequence parallel degree. Used in attention layer.",
        )
        parser.add_argument(
            "--encoder-parallel",
            type=str,
            choices=["auto", "fold", "dp", "replicate"],
            default=ServerArgs.encoder_parallel,
            help=(
                "Text/image encoder parallelism across a multi-rank replica. "
                "`auto` folds encoders wide enough to benefit (best "
                "single-request latency) and data-parallels eligible native "
                "text encoders at batch>1; `fold` always tensor-parallels the "
                "encoder weights across the replica; `dp` never folds and "
                "splits the batch across encoder copies inside each replica, "
                "composing with encoder TP (best batched throughput); "
                "`replicate` disables both. The default is `auto`."
            ),
        )
        parser.add_argument(
            "--kv-gather-degree",
            type=int,
            default=ServerArgs.kv_gather_degree,
            help=(
                "Sequence-parallel degree that splits rows inside attention "
                "and exchanges with one K/V all-gather (queries stay local) "
                "instead of ring rotation. Non-causal attention only; composes "
                "with --ulysses-degree as 2D SP (sp_degree = ulysses_degree * "
                "kv_gather_degree), and is mutually exclusive with "
                "--ring-degree. When no SP degree is set explicitly, "
                "sp_degree=2 defaults to kv_gather_degree=2 (its measured-win "
                "zone); higher degrees default to Ulysses when TP-local query "
                "heads divide by sp_degree, or auto-factor into 2D "
                "ulysses=gcd(local_q_heads, sp_degree) x kv_gather otherwise."
            ),
        )
        parser.add_argument(
            "--enable-cfg-parallel",
            action=StoreBoolean,
            default=None,
            help="Enable cfg parallel at degree 2. Auto-enabled when num_gpus >= 2 and no SP flags are set. Use false to disable it explicitly.",
        )
        parser.add_argument(
            "--cfg-parallel-size",
            dest="cfg_parallel_degree",
            type=int,
            default=None,
            help=(
                "Number of GPUs per CFG parallel group (1 = disabled, N > 1 = enabled at degree N). "
                "Supersedes --enable-cfg-parallel. Allows 4-branch CFG parallel (e.g., --cfg-parallel-size 4) "
                "for models with cond + neg + perturbed + modality branches."
            ),
        )
        parser.add_argument(
            "--data-parallel-size",
            "--dp-size",
            "--dp",
            dest="dp_size",
            type=int,
            default=ServerArgs.dp_size,
            help="The data parallelism size.",
        )

        parser.add_argument(
            "--hsdp-replicate-dim",
            type=int,
            default=ServerArgs.hsdp_replicate_dim,
            help=(
                "HSDP replicate dimension (scoped within each DP replica's "
                "non-TP domain when --dp-size, --tp-size, or --pp-size > 1)."
            ),
        )
        parser.add_argument(
            "--hsdp-shard-dim",
            type=int,
            default=None,
            help=(
                "HSDP shard dimension. Defaults to the non-TP intra-replica "
                "domain (or num_gpus when dp=tp=pp=1) divided by "
                "--hsdp-replicate-dim."
            ),
        )
        parser.add_argument(
            "--dist-timeout",
            type=int,
            default=ServerArgs.dist_timeout,
            help="Timeout for torch.distributed operations in seconds. "
            "Increase this value if you encounter 'Connection closed by peer' errors after the service is idle. ",
        )
        parser.add_argument(
            "--scheduler-rpc-timeout",
            type=int,
            default=ServerArgs.scheduler_rpc_timeout,
            help=(
                "Optional end-to-end timeout in seconds for a scheduler RPC, including "
                "time spent in the scheduler queue. By default no transport-level "
                "deadline is imposed; callers may still cancel their request."
            ),
        )

        ServerArgs.add_disagg_cli_args(parser)

        # Prompt text file for batch processing
        parser.add_argument(
            "--prompt-file-path",
            type=str,
            default=ServerArgs.prompt_file_path,
            help="Path to a text file containing prompts (one per line) for batch processing",
        )

        parser.add_argument(
            "--enable-torch-compile",
            action=StoreBoolean,
            default=ServerArgs.enable_torch_compile,
            help="Use torch.compile to speed up diffusion hot paths. "
            + "When no warmup mode is configured, this enables server warmup "
            + "so first real requests do not pay compile latency. "
            + "However, will likely cause precision drifts. See (https://github.com/pytorch/pytorch/issues/145213)",
        )
        parser.add_argument(
            "--regional-compile",
            action=StoreBoolean,
            default=ServerArgs.regional_compile,
            help=(
                "Compile repeated DiT submodules selected by the model's "
                "_compile_conditions instead of compiling the whole transformer. "
                "Requires --enable-torch-compile."
            ),
        )
        parser.add_argument(
            "--offload-during-compile",
            action=StoreBoolean,
            default=ServerArgs.offload_during_compile,
            help="Offload components during the torch.compile warmup (the DiT layerwise) so max-autotune fits on tighter-memory GPUs, then restore the configured residency for serving. Skipped when the DiT is already layerwise-offloaded, or under cache-dit / FSDP.",
        )
        parser.add_argument(
            "--enable-vae-conv3d-winograd",
            action=StoreBoolean,
            default=ServerArgs.enable_vae_conv3d_winograd,
            help="Allow Winograd Conv3D for high-quality-tier requests on eligible "
            "Wan2.2 and Cosmos3 BF16 decoders. Auto on single-GPU FastWan 5B "
            "on Hopper with at least 128 GiB outside memory mode; set false to disable.",
        )
        parser.add_argument(
            "--allow-cudnn-tf32",
            action=StoreBoolean,
            default=ServerArgs.allow_cudnn_tf32,
            help="Let cuDNN run fp32 convolutions on TF32 tensor cores, which "
            "truncates their inputs to 10 mantissa bits (PyTorch's own "
            "default). Affects the fp32 VAE decoders; pass false together "
            "with --allow-bf16-reduced-precision-reduction false for "
            "reference-precision fp32 and bf16 math.",
        )
        parser.add_argument(
            "--allow-bf16-reduced-precision-reduction",
            action=StoreBoolean,
            default=ServerArgs.allow_bf16_reduced_precision_reduction,
            help="Let a bf16 GEMM accumulate its split-K partials below fp32 "
            "(PyTorch's own default). See --allow-cudnn-tf32.",
        )
        parser.add_argument(
            "--enable-breakable-cuda-graph",
            action=StoreBoolean,
            default=ServerArgs.enable_breakable_cuda_graph,
            help="Capture the DiT forward as breakable CUDA graph segments "
            "(split at attention; SP all-to-all / dynamic attention stay "
            "eager) to cut per-kernel launch overhead. Mutually exclusive "
            "with --enable-torch-compile and Cache-DiT (BCG takes priority). "
            "Graphs are captured at warmup for --warmup-resolutions (default: "
            "the model default shape). Unset, it is on for LTX-2/LTX-2.3 "
            "LTX2TwoStagePipeline serving with resident DiTs on >=130 GiB GPUs.",
        )
        parser.add_argument(
            "--bcg-text-buckets",
            type=int,
            nargs="+",
            default=ServerArgs.bcg_text_buckets,
            help="Prompt sequence-length padding budget for breakable CUDA "
            "graph. Prompt-conditioning is padded up to the smallest bucket "
            "that fits so different prompt lengths reuse one captured graph; "
            "warmup captures one graph per bucket. Defaults to "
            f"{' '.join(map(str, DEFAULT_BCG_TEXT_BUCKETS))}. "
            "Replaces the legacy SGLANG_BCG_TEXT_BUCKETS env var.",
        )

        parser.add_argument(
            "--enable-layerwise-nvtx-marker",
            action=StoreBoolean,
            default=ServerArgs.enable_layerwise_nvtx_marker,
            help="Enable layerwise NVTX markers for profiling with Nsight Systems. "
            "Adds NVTX ranges around each pipeline stage, the denoising loop, "
            "every denoising step, the predict_noise / scheduler_step "
            "sub-operations, and every transformer submodule forward (recursive). "
            "Warmup steps are excluded to keep captured traces clean.",
        )

        # warmup
        parser.add_argument(
            "--warmup-mode",
            type=str,
            choices=list(WARMUP_MODES),
            default=ServerArgs.warmup_mode,
            help=(
                "Warmup mode. One of: `off` (no warmup); `request` "
                "(request-based: warm on real incoming requests); `server` "
                "(server-based: a synthetic warmup request right after the server "
                "is ready, before traffic). `sglang serve` defaults to `server`; "
                "other entrypoints default "
                "to request-based when warmup is enabled. When enabled, look for "
                "the line ending with `(with warmup excluded)` for actual "
                "processing time."
            ),
        )
        parser.add_argument(
            "--warmup-resolutions",
            type=str,
            nargs="+",
            default=ServerArgs.warmup_resolutions,
            help="Specify explicit warmup resolutions. e.g., `--warmup-resolutions 256x256 720x720`",
        )
        parser.add_argument(
            "--warmup-num-frames",
            type=int,
            default=ServerArgs.warmup_num_frames,
            help=(
                "Override the synthetic video warmup frame count. Use this with "
                "breakable CUDA graphs when serving a non-default frame count so "
                "the captured latent shape matches the request."
            ),
        )
        parser.add_argument(
            "--warmup-steps",
            type=int,
            default=ServerArgs.warmup_steps,
            help="The number of warmup steps to perform for each resolution.",
        )
        parser.add_argument(
            "--warmup-sampling-params",
            type=str,
            default=ServerArgs.warmup_sampling_params,
            help=(
                "JSON object overriding model sampling defaults for synthetic "
                "warmup and auto residency planning, for example "
                '\'{"width":832,"height":480,"num_frames":9,'
                '"num_inference_steps":4}\'. Warmup still applies its '
                "bounded execution caps."
            ),
        )
        parser.add_argument(
            "--bcg-extra-warmup-sampling-params",
            action="extend",
            type=json.loads,
            nargs="+",
            default=ServerArgs.bcg_extra_warmup_sampling_params,
            metavar="JSON",
            help=(
                "Additional independent sampling-parameter objects to warm at each "
                "explicit --warmup-resolutions size after the primary BCG warmup. "
                "Each starts from the model defaults, for example "
                """'{"quality":"lossless","num_outputs_per_prompt":2}' '{"quality":"high"}'."""
            ),
        )
        # component residency and legacy offload controls
        parser.add_argument(
            "--component-residency",
            type=str,
            nargs="+",
            default=ServerArgs.component_residency,
            metavar="COMPONENT=MODE",
            help=(
                "Select resident, component-offload, snapshot-offload, or layerwise-offload for "
                "pipeline components. Exact model_index.json component keys override "
                "the dit, text_encoder, image_encoder, vae, and all groups. "
                "Components without an assignment keep their automatic placement."
            ),
        )
        parser.add_argument(
            "--dit-cpu-offload",
            action=StoreBoolean,
            help="Keep DiT weights on the CPU and move them onto the GPU whole around each "
            "use. This takes the DiT out of FSDP, which shards only resident components.",
        )
        parser.add_argument(
            "--direct-gpu-weight-loading",
            action=StoreBoolean,
            default=ServerArgs.direct_gpu_weight_loading,
            help="Load the full unquantized DiT checkpoint state dict directly "
            "onto GPU before assigning model parameters. Compatible tensors become "
            "the parameters, and the others are freed one by one as they are "
            "converted. The effect on startup time depends on the model. Disabled "
            "by default.",
        )
        parser.add_argument(
            "--cpu-offload-components",
            type=str,
            nargs="+",
            default=ServerArgs.cpu_offload_components,
            help=(
                "Select component keys from model_index.json for coarse CPU offload. "
                "Use dit, text_encoder, image_encoder, or vae as group aliases; "
                "all selects every loaded module and none disables component offload. "
                "This compatibility option can be combined with per-component CPU "
                "offload flags; selected components take component-offload while "
                "unmatched components retain their existing settings."
            ),
        )
        parser.add_argument(
            "--dit-layerwise-offload",
            action=StoreBoolean,
            default=ServerArgs.dit_layerwise_offload,
            help="Enable layerwise CPU offload with async H2D prefetch overlap for DiTs. "
            "It selects only the DiT layerwise group. Compatible with cache-dit: "
            "skipped blocks are not streamed. Cannot be used together with "
            "use_fsdp_inference. If legacy DiT offload flags are also provided, "
            "layerwise offload is the effective DiT mode.",
        )
        parser.add_argument(
            "--layerwise-offload-components",
            "--layerwise-offload-modules",
            type=str,
            nargs="+",
            default=ServerArgs.layerwise_offload_components,
            help="Select pipeline components for layerwise offload. "
            "Use dit to select the DiT layerwise group, default for the default group "
            "(currently text_encoder, image_encoder, and vae), "
            "or all to select every layerwise-offloadable component. "
            "This option does not imply --dit-layerwise-offload. Example: "
            "--layerwise-offload-components text_encoder image_encoder vae.",
        )
        parser.add_argument(
            "--dit-offload-prefetch-size",
            type=float,
            default=ServerArgs.dit_offload_prefetch_size,
            help="The size of prefetch for dit-layerwise-offload. If the value is between 0.0 and 1.0, it is treated as a ratio of the total number of layers. If the value is >= 1, it is treated as the absolute number of layers. 0.0 means prefetch 1 layer (lowest memory). Values above 0.5 might have peak memory close to no offload but worse performance.",
        )
        parser.add_argument(
            "--dit-layerwise-resident-layers",
            type=float,
            default=ServerArgs.dit_layerwise_resident_layers,
            help="With --dit-layerwise-offload, keep this many DiT layers on the GPU "
            "across the denoise steps of a request and stream the rest with "
            "--dit-offload-prefetch-size; which layers stay is "
            "--dit-layerwise-residency-policy. 0.0 = off (pure "
            "streaming). Between 0.0 and 1.0 = ratio of layers; >= 1 = absolute "
            "count. Unlike raising the prefetch size, resident layers are transferred "
            "once per request rather than once per step, so this trades VRAM for "
            "lower denoise latency when memory is available. How long they stay on "
            "the GPU is --dit-layerwise-residency-lifetime: released when the "
            "denoise stage finishes by default, or kept for the life of the server.",
        )
        parser.add_argument(
            "--layerwise-prefetch-size",
            type=str,
            default=None,
            help="Per-component override of --dit-offload-prefetch-size, as "
            "component=value entries, e.g. --layerwise-prefetch-size "
            "text_encoder=2,vae=2. Same units as the DiT flag. Components with "
            "no entry keep their group default. Prefetch overlaps a layer's "
            "transfer with the previous layer's compute, which happens within a "
            "single pass, so it is worth tuning on any streamed component.",
        )
        parser.add_argument(
            "--layerwise-resident-layers",
            type=str,
            default=None,
            help="Per-component override of --dit-layerwise-resident-layers, as "
            "component=value entries, e.g. --layerwise-resident-layers "
            "video_vae=36. The layers are held on the GPU while that component "
            "does its work for a request and released when it finishes, so this "
            "pays for a component that runs its layers many times per request -- "
            "a DiT across the denoise steps, a video VAE across the latent chunks. "
            "A component that runs its layers once per request, such as a text "
            "encoder, transfers the whole set again every request, so setting "
            "this for one has no effect unless --layerwise-residency-lifetime "
            "keeps the layers for the life of the server.",
        )
        parser.add_argument(
            "--layerwise-residency-policy",
            type=str,
            default=None,
            help="Per-component override of --dit-layerwise-residency-policy, as "
            "component=value entries, e.g. --layerwise-residency-policy "
            "text_encoder=strided.",
        )
        parser.add_argument(
            "--layerwise-residency-lifetime",
            type=str,
            default=None,
            help="Per-component override of --dit-layerwise-residency-lifetime, as "
            "component=value entries, e.g. --layerwise-residency-lifetime "
            "transformer=permanent,video_vae=stage. 'stage' releases a "
            "component's resident layers when its stage finishes for a request; "
            "'permanent' places them on the GPU at load time and never releases "
            "them.",
        )
        parser.add_argument(
            "--dit-layerwise-residency-policy",
            type=str,
            choices=RESIDENCY_POLICIES,
            default=ServerArgs.dit_layerwise_residency_policy,
            help="Which layers --dit-layerwise-resident-layers keeps resident. "
            "'leading' (default) keeps the first N, which crams the whole "
            "weight stream into the tail of each step. 'strided' spreads the "
            "resident layers evenly over the stack so the same bytes move over "
            "the whole step instead: same VRAM, same bytes, only a different "
            "schedule. Worth trying when weight streaming overlaps "
            "memory-bound compute -- the transfers stop competing with it for "
            "L2 and DRAM bandwidth, which is where the gain comes from.",
        )
        parser.add_argument(
            "--dit-layerwise-residency-lifetime",
            type=str,
            choices=(*RESIDENCY_LIFETIMES, *RESIDENCY_LIFETIME_ALIASES),
            metavar="{" + ",".join(RESIDENCY_LIFETIMES) + "}",
            default=ServerArgs.dit_layerwise_residency_lifetime,
            help="How long the DiT layers kept by --dit-layerwise-resident-layers "
            "stay on the GPU. 'stage' (default): placed when the DiT starts its "
            "denoise steps for a request and released when they finish, so they "
            "are transferred once per request and keep a copy in host memory. "
            "'permanent': placed at load time, no host copy, never released -- "
            "one transfer for the life of the server. Choose 'permanent' when the "
            "resident layers of every component fit on the GPU together; with "
            "'stage' only the running component holds its set, so the peak is "
            "the largest set rather than their sum.",
        )

        # offload flags
        parser.add_argument(
            "--text-encoder-cpu-offload",
            action=StoreBoolean,
            help="Use CPU offload for text encoder. Enable if run out of memory.",
        )
        parser.add_argument(
            "--image-encoder-cpu-offload",
            action=StoreBoolean,
            help="Use CPU offload for image encoder. Enable if run out of memory.",
        )
        parser.add_argument(
            "--vae-cpu-offload",
            action=StoreBoolean,
            help="Use CPU offload for VAE. Enable if run out of memory.",
        )

        parser.add_argument(
            "--use-fsdp-inference",
            action=StoreBoolean,
            help="Use FSDP inference to shard DiT weights across GPUs. For single-GPU memory pressure, prefer CPU or layerwise offload.",
        )
        parser.add_argument(
            "--pin-cpu-memory",
            action=StoreBoolean,
            help="Pin CPU-offloaded weights for faster host-to-device transfers, "
            "subject to the host memory budget. Pinned memory cannot be reclaimed; "
            "use --pin-cpu-memory false to reduce host/cgroup memory pressure "
            'or work around CUDA pinning errors such as "invalid argument".',
        )
        parser.add_argument(
            "--ltx2-two-stage-device-mode",
            type=str,
            choices=LTX2_TWO_STAGE_DEVICE_MODE_CHOICES,
            default=ServerArgs.ltx2_two_stage_device_mode,
            help=(
                "LTX-2 / LTX-2.3 two-stage device residency mode: "
                "'original' keeps official two-stage semantics without premerged stage2, "
                "'resident' keeps both transformers resident on GPU and runs stage 2 "
                "on the one with the distilled LoRA merged in. "
                "Default is auto: resident on CUDA GPUs with at least 130 GiB, otherwise original."
            ),
        )
        parser.add_argument(
            "--disable-autocast",
            action=StoreBoolean,
            help="Disable autocast for denoising loop and vae decoding in pipeline sampling",
        )

        # KV-cache quantization (Quant-VideoGen PRQ)
        parser.add_argument(
            "--kv-cache-quant",
            type=str,
            default=None,
            choices=["off", "int4", "int2"],
            help="Enable Quant-VideoGen PRQ KV-cache quantization (off|int4|int2). "
            "Defaults reproduce the tuned per-chunk config (stages=1, "
            "centroids=128, block=64, symmetric, iters=2, recent=1, "
            "per-chunk sink).",
        )
        parser.add_argument(
            "--kv-cache-quant-centroids",
            type=int,
            default=None,
            help="PRQ k-means centroids per stage (default 128).",
        )
        parser.add_argument(
            "--kv-cache-quant-block-size",
            type=int,
            default=None,
            help="PRQ residual scale block size (default 64).",
        )
        parser.add_argument(
            "--kv-cache-quant-stages",
            type=int,
            default=None,
            help="PRQ k-means stages (default 1).",
        )
        parser.add_argument(
            "--kv-cache-quant-iters",
            type=int,
            default=None,
            help="PRQ k-means iterations (default 2).",
        )
        parser.add_argument(
            "--kv-cache-quant-asymmetric",
            action="store_true",
            default=None,
            help="Use KIVI-style asymmetric residual quantization.",
        )
        parser.add_argument(
            "--kv-cache-quant-keep-recent",
            type=int,
            default=None,
            help="Completed chunks kept bf16 before quantizing (default 1).",
        )
        parser.add_argument(
            "--kv-cache-quant-sink",
            type=int,
            default=None,
            choices=[0, 1],
            help="Quantize the attention sink too (1, default) or keep it bf16 (0).",
        )
        parser.add_argument(
            "--kv-cache-quant-sink-keep",
            type=int,
            default=None,
            help="Leading sink chunks kept bf16 forever (default 0).",
        )

        # quantization
        parser.add_argument(
            "--quantization",
            type=str,
            default=ServerArgs.quantization,
            help=(
                "Quantization method for the transformer. If omitted, the method is "
                "auto-detected from the checkpoint config or safetensors metadata when "
                "possible. Use this flag to override auto-detection. "
                "Online (post-load) quantization from a BF16/FP16 checkpoint "
                "is supported for 'fp8', 'mxfp4', 'mxfp6', 'a6w4', 'convrot_int8' "
                "(ConvRot INT8 "
                "W8A8; runs on SGLang's JIT-compiled fused ops on CC 9.0, 10.0, "
                "12.0 and 12.1, else on comfy_kitchen; see "
                "SGLANG_DIFFUSION_CONVROT_INT8_BACKEND) and 'nvfp4' (NVFP4 W4A4, "
                "CC 10.0+; layers outside the transformer blocks, AdaLN "
                "modulation and the first and last block stay in BF16). "
                "Other methods "
                "('modelopt', 'modelopt_fp8', 'modelopt_fp4', 'mxfp8', "
                "'mxfp4_npu', 'modelslim') require a pre-quantized checkpoint. "
                "Note: 'mxfp4', 'mxfp6' and 'a6w4' (MXFP6 activations by MXFP4 "
                "weights) target ROCm + MI350+ (gfx95x); "
                "'mxfp4_npu' / 'mxfp8' target Ascend NPU (Ascend 950 series for mxfp4_npu)."
            ),
        )
        parser.add_argument(
            "--quantization-ignored-layers",
            type=str,
            nargs="+",
            default=ServerArgs.quantization_ignored_layers,
            help=(
                "Layer name patterns to keep unquantized during online quantization "
                "(fp8/mxfp4/mxfp6/a6w4/convrot_int8/nvfp4). Each pattern is matched "
                "against the layer prefix. "
                "Example: --quantization-ignored-layers img_mod txt_mod to_out"
            ),
        )
        parser.add_argument(
            "--quantization-overrides",
            type=str,
            nargs="+",
            default=ServerArgs.quantization_overrides,
            help=(
                "Run named layers in a different online format than "
                "--quantization selects, as '<layer-pattern>=<format>' entries. "
                "A pattern without a glob character matches on dotted path "
                "boundaries, like --quantization-ignored-layers; one holding "
                "'*', '?' or '[' is matched as a glob against the whole layer "
                "prefix. Entries are tried in order and the first match wins, "
                "so a specific rule placed before a broader one overrides it. "
                "Both sides must be online formats "
                "(fp8/mxfp4/convrot_int8), since a pre-quantized checkpoint "
                "fixes each tensor's format on disk. "
                "Example: --quantization-overrides blocks.0=fp8 '*.ffn.fc_out=fp8'"
            ),
        )

        # Nunchaku SVDQuant quantization parameters
        NunchakuSVDQuantArgs.add_cli_args(parser)

        # Master port for distributed inference
        parser.add_argument(
            "--master-port",
            type=int,
            default=ServerArgs.master_port,
            help="Master port for distributed inference. If not set, a random free port will be used.",
        )
        parser.add_argument(
            "--scheduler-port",
            type=int,
            default=ServerArgs.scheduler_port,
            help="Port for the scheduler server.",
        )
        parser.add_argument(
            "--batching-mode",
            type=str,
            default=ServerArgs.batching_mode,
            choices=["dynamic", "opt-in"],
            help="Batch compatible requests by default (dynamic) or only when explicitly requested (opt-in).",
        )
        parser.add_argument(
            "--batching-max-size",
            type=int,
            default=ServerArgs.batching_max_size,
            help="Maximum number of compatible generation requests to merge into one batch.",
        )
        parser.add_argument(
            "--batching-delay-ms",
            type=float,
            default=ServerArgs.batching_delay_ms,
            help="Maximum time (in ms) to wait for forming a larger batch before dispatch.",
        )
        parser.add_argument(
            "--batching-config",
            type=str,
            default=ServerArgs.batching_config,
            help=(
                "Optional JSON file with {'schema_version': 1, 'rules': [...]} "
                "batching admission rules that can cap model/resolution shapes "
                "below --batching-max-size."
            ),
        )
        parser.add_argument(
            "--enable-batching-metrics",
            action="store_true",
            default=ServerArgs.enable_batching_metrics,
            help="Log periodic batch efficiency metrics such as realized batch size and queue wait time.",
        )
        parser.add_argument(
            "--sleep-on-idle",
            action="store_true",
            default=ServerArgs.sleep_on_idle,
            help="Reduce idle CPU usage by waiting for requests instead of busy polling. "
            "Disabled by default to minimize wake-up latency. Applies only to "
            "single-rank monolithic replicas; TP/SP/CFG multi-rank replicas keep polling.",
        )
        parser.add_argument(
            "--async-output-save",
            action="store_true",
            default=ServerArgs.async_output_save,
            help="Finalize outputs (frame materialization, image/video encoding, disk "
            "write, reply) on a background thread so the scheduler can start the next "
            "request's GPU work immediately. Applies to save-to-file requests on the "
            "output rank; requests carrying perf instrumentation keep the synchronous "
            "path. Memory metrics reported for a request may include the next "
            "request's allocations, and the per-request allocator cache release is "
            "skipped.",
        )
        parser.add_argument(
            "--host",
            type=str,
            default=ServerArgs.host,
            help="Host for the HTTP API server.",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=ServerArgs.port,
            help="Port for the HTTP API server.",
        )
        parser.add_argument(
            "--http-graceful-shutdown-timeout",
            type=int,
            default=ServerArgs.http_graceful_shutdown_timeout,
            help="Seconds to wait for HTTP connections and tasks to finish on shutdown "
            "before cancelling them. Unset waits indefinitely; 0 cancels immediately. "
            "Does not bound GPU worker teardown or preserve asynchronous video jobs.",
        )
        parser.add_argument(
            "--request-time-limit",
            type=str,
            nargs="+",
            default=ServerArgs.request_time_limit,
            help="Execution time limit per request: SECONDS for every request, or "
            "TASK=SECONDS for one task of a model that names its request tasks "
            "(MiniMax-H3: t2va, fl2va, ref2va); 0 or off removes a limit. A "
            "request executing longer (queueing excluded) is logged with every "
            "worker's Python stacks and turns /health unhealthy; restart the "
            "server then. Unset: off. Not available with disaggregated roles.",
        )
        parser.add_argument(
            "--enable-metrics",
            action=StoreBoolean,
            default=ServerArgs.enable_metrics,
            help="Expose Prometheus metrics at /metrics.",
        )
        parser.add_argument(
            "--api-key",
            type=str,
            default=ServerArgs.api_key,
            help="Set API key of the server. It is also used in the OpenAI API compatible server.",
        )
        parser.add_argument(
            "--admin-api-key",
            type=str,
            default=ServerArgs.admin_api_key,
            help="Set admin API key for management endpoints. Sensitive ones (e.g. weight "
            "updates, LoRA loading, memory release, profiling) are refused unless it is "
            "set. When set, admin endpoints require this key and do NOT accept --api-key. "
            "Defaults to SGLANG_ADMIN_API_KEY.",
        )
        parser.add_argument(
            "--strict-ports",
            action=StoreBoolean,
            default=ServerArgs.strict_ports,
            help="If enabled, fail when requested ports are unavailable instead of auto-selecting.",
        )
        parser.add_argument(
            "--webui",
            action=StoreBoolean,
            default=ServerArgs.webui,
            help="Whether to use webui for better display",
        )

        parser.add_argument(
            "--webui-port",
            type=int,
            default=ServerArgs.webui_port,
            help="Whether to use webui for better display",
        )
        parser.add_argument(
            "--output-path",
            type=str,
            default=ServerArgs.output_path,
            help='Directory path to save generated images/videos. Set to "" to disable persistent saving.',
        )
        parser.add_argument(
            "--input-save-path",
            type=str,
            default=ServerArgs.input_save_path,
            help='Directory path to save uploaded input images/videos. Set to "" to disable persistent saving.',
        )
        parser.add_argument(
            "--allowed-local-media-paths",
            nargs="*",
            help="Allow client media files only under these directories or at these exact paths. An empty list denies all client files.",
        )
        parser.add_argument(
            "--allow-local-media-files",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Allow local media named by clients, subject to the local path allowlist.",
        )
        parser.add_argument(
            "--allowed-media-domains",
            type=str,
            nargs="*",
            default=[],
            help="Restrict client-supplied HTTP(S) image, video, and audio URLs to "
            "these exact hostnames. Redirect destinations are checked against the "
            "same allowlist, and an allowlisted host may resolve to a private "
            "address. When unset, any host that resolves only to public addresses "
            "is allowed (see --allow-private-media-hosts).",
        )
        parser.add_argument(
            "--allow-private-media-hosts",
            action=StoreBoolean,
            default=ServerArgs.allow_private_media_hosts,
            help="Allow client-supplied HTTP(S) media URLs to resolve to private, "
            "loopback, or link-local IP addresses (including cloud metadata "
            "endpoints such as 169.254.169.254). Disabled by default; enable only "
            "when the server intentionally fetches media from a private network. "
            "An explicitly allowlisted domain is exempt regardless.",
        )
        parser.add_argument(
            "--media-url-max-file-size-mb",
            type=int,
            default=ServerArgs.media_url_max_file_size_mb,
            help="Maximum size in MiB for one client-supplied remote media download. "
            "The limit is enforced while streaming; set to 0 to disable it.",
        )
        parser.add_argument(
            "--media-url-timeout",
            type=float,
            default=ServerArgs.media_url_timeout,
            help="Time budget in seconds of one client-supplied media URL "
            "download, redirects and body included, for every media type; a "
            "server that sends the body slowly is cut off when the budget runs "
            "out. When unset, REQUEST_TIMEOUT applies, else each loader's "
            "default.",
        )

        # LoRA
        parser.add_argument(
            "--lora-path",
            type=str,
            default=ServerArgs.lora_path,
            help="The path to the LoRA adapter weights (can be local file path or HF hub id) to launch with",
        )
        parser.add_argument(
            "--lora-nickname",
            type=str,
            default=ServerArgs.lora_nickname,
            help="The nickname for the LoRA adapter to launch with",
        )
        parser.add_argument(
            "--lora-scale",
            type=float,
            default=ServerArgs.lora_scale,
            help="LoRA scale for merging (e.g., 0.125 for Hyper-SD). Same as lora_scale in Diffusers",
        )
        parser.add_argument(
            "--lora-alpha",
            type=int,
            default=ServerArgs.lora_alpha,
            help=(
                "Override the LoRA training alpha when neither the checkpoint nor "
                "adapter_config.json records it"
            ),
        )
        parser.add_argument(
            "--lora-merge-mode",
            type=str,
            choices=LORA_MERGE_MODES,
            default=ServerArgs.lora_merge_mode,
            help=(
                "How LoRA is applied: auto merges into regular weights, but uses "
                "dynamic LoRA for FSDP-sharded weights (to avoid a full gather) and "
                "for adapters a merge would mostly round away (more than 50%% of "
                "the update, e.g. distilled LoRAs); merge always merges into base "
                "weights; dynamic always applies LoRA at forward time."
            ),
        )
        parser.add_argument(
            "--lora-weight-name",
            type=str,
            default=ServerArgs.lora_weight_name,
            help="Specific safetensors filename to load from a multi-file LoRA repo",
        )
        parser.add_argument(
            "--lora-paths",
            type=str,
            nargs="*",
            default=ServerArgs.lora_paths,
            help=(
                "LoRA adapters requests can select in their lora field, as "
                "NAME=PATH (local file or HF hub id) or PATH. Each loads on first "
                "use."
            ),
        )
        parser.add_argument(
            "--allow-request-lora-paths",
            action=StoreBoolean,
            default=ServerArgs.allow_request_lora_paths,
            help=(
                "Let a request's lora field load any local path or HF hub id, "
                "not only the adapters registered with --lora-paths or loaded by "
                "the server. Loading an adapter otherwise takes the admin key, so "
                "enable this only for trusted clients."
            ),
        )
        parser.add_argument(
            "--max-device-loras",
            type=int,
            default=ServerArgs.max_device_loras,
            help=(
                "Maximum LoRA adapters kept in device memory. Loading another "
                "evicts the least recently used request adapter; the server's own "
                "adapters (--lora-path, /v1/set_lora) and the active one stay."
            ),
        )
        # Add pipeline configuration arguments
        PipelineConfig.add_cli_args(parser)

        # Logging
        parser.add_argument(
            "--log-level",
            type=str,
            default=ServerArgs.log_level,
            help="The logging level of all loggers.",
        )

        # Tracing
        parser.add_argument(
            "--enable-trace",
            action="store_true",
            default=False,
            help="Enable OpenTelemetry tracing.",
        )
        parser.add_argument(
            "--otlp-traces-endpoint",
            type=str,
            default=ServerArgs.otlp_traces_endpoint,
            help="OTLP collector endpoint when --enable-trace is set. Format: <host>:<port>",
        )
        parser.add_argument(
            "--otlp-service-name",
            type=str,
            default=ServerArgs.otlp_service_name,
            help="Service name for OTLP traces (displayed as 'service.name' in trace backends). "
            "If unset, falls back to the OTEL_SERVICE_NAME env var, then to 'sglang-diffusion'.",
        )
        parser.add_argument(
            "--media-gateway-key-file",
            help="Require a trusted gateway for OpenAI image, video and mesh jobs. "
            "Read its 64-digit hex key from this file; scope jobs by its verified X-SGLang-Tenant.",
        )
        parser.add_argument(
            "--log-requests",
            action="store_true",
            help="Log user-facing fields of all requests (default: False). "
            "Verbosity is controlled by --log-requests-level.",
        )
        parser.add_argument(
            "--log-requests-level",
            type=int,
            default=ServerArgs.log_requests_level,
            choices=[0, 1, 2, 3],
            help="Verbosity level for request logging. "
            "0: Log request metadata only (request_id). "
            "1: Log metadata + sampling config (seed, steps, guidance, resolution, frames, fps, ...). "
            "2: Also log prompt/negative prompt (first and last 1,024 characters of long text). "
            "3: Log metadata + sampling config + full prompt/negative prompt.",
        )
        parser.add_argument(
            "--log-requests-format",
            type=str,
            default=ServerArgs.log_requests_format,
            choices=["text", "json"],
            help="Format for request logging: 'text' (human-readable) or 'json' (structured)",
        )
        parser.add_argument(
            "--log-requests-target",
            type=str,
            nargs="+",
            default=ServerArgs.log_requests_target,
            help="Target(s) for request logging: 'stdout' and/or directory path(s) for file output. "
            "Can specify multiple targets, e.g., '--log-requests-target stdout /my/path'. ",
        )
        parser.add_argument(
            "--uvicorn-access-log-exclude-prefixes",
            type=str,
            nargs="*",
            default=[],
            help="Exclude uvicorn access logs whose request path starts with any of these prefixes. "
            "Defaults to empty (disabled). "
            "Example: --uvicorn-access-log-exclude-prefixes /metrics /health",
        )
        parser.add_argument(
            "--enable-cache-report",
            action="store_true",
            default=ServerArgs.enable_cache_report,
            help="Return number of cached tokens in usage.prompt_tokens_details for each OpenAI-compatible request.",
        )
        parser.add_argument(
            "--disable-conditioning-cache",
            action="store_true",
            default=ServerArgs.disable_conditioning_cache,
            help="Disable cross-request text/image and VAE posterior caching; reuse within a grouped stage remains enabled.",
        )
        parser.add_argument(
            "--conditioning-cache-max-size-mb",
            type=float,
            default=ServerArgs.conditioning_cache_max_size_mb,
            help="Per-worker conditioning cache capacity across CPU and device entries in MiB (default: 512; 0 disables cross-request caching).",
        )
        parser.add_argument(
            "--backend",
            type=str,
            choices=Backend.choices(),
            default=ServerArgs.backend.value,
            help="The model backend to use. 'auto' prefers sglang native and falls back to diffusers. "
            "'sglang' uses native optimized implementation. 'diffusers' uses vanilla diffusers pipeline.",
        )

        # SGLang backend for encoder stage
        parser.add_argument(
            "--srt-encoder-url",
            type=str,
            default=ServerArgs.srt_encoder_url,
            help="Url of SGLang server for encoder stage",
        )
        parser.add_argument(
            "--srt-encoder-connection-timeout",
            dest="srt_encoder_connect_timeout",
            type=float,
            default=ServerArgs.srt_encoder_connect_timeout,
            help="Timeout (in seconds) for establishing the initial TCP connection to the SGLang encoder server. "
            "Default value is 3.05.",
        )
        parser.add_argument(
            "--srt-encoder-timeout",
            type=int,
            default=ServerArgs.srt_encoder_timeout,
            help="Timeout (in seconds) for HTTP requests to the SGLang encoder server. "
            "Increase value if connection between diffusion server and AR model server is slow.",
        )

        # SGLang server for PE model inference
        parser.add_argument(
            "--pe-server-url",
            type=str,
            default=ServerArgs.pe_server_url,
            help="URL of SGLang server for PE model",
        )
        parser.add_argument(
            "--prompt-enhancer-config",
            type=str,
            default=ServerArgs.prompt_enhancer_config,
            help="JSON config file for an external SRT prompt enhancer, used by HTTP requests with enhance_prompt=true.",
        )

        # use argparse's destinations so new aliases need no second registry
        parser.set_defaults(
            _sglang_cli_destinations={
                option[2:].replace("-", "_"): action.dest
                for action in parser._actions
                for option in action.option_strings
                if option.startswith("--")
            }
        )
        return parser

    def url(self):
        host = self.host
        if not host or host == "0.0.0.0":
            host = "127.0.0.1"
        elif host == "::":
            host = "::1"
        if is_valid_ipv6_address(host):
            return f"http://[{host}]:{self.port}"
        else:
            return f"http://{host}:{self.port}"

    @property
    def scheduler_endpoint(self):
        """
        Internal endpoint for scheduler.
        Wildcard, localhost, and IPv6 hosts use IPv4 loopback for internal ZMQ.
        """
        return self.scheduler_endpoint_for(0)

    def scheduler_endpoint_for(self, replica: int) -> str:
        """Ingress endpoint of one DP replica's driver rank.

        The scheduler RPC socket carries privileged control messages. Keep it
        on loopback for wildcard and IPv6 public hosts. Explicit concrete IPv4
        hosts and hostnames support intentional multi-host deployments.
        """
        scheduler_host = self.host
        if (
            scheduler_host is None
            or scheduler_host in ("localhost", "0.0.0.0")
            or is_valid_ipv6_address(scheduler_host)
        ):
            scheduler_host = "127.0.0.1"
        if self.scheduler_ports is not None:
            port = self.scheduler_ports[replica]
        else:
            port = self.scheduler_port + replica
        return f"tcp://{scheduler_host}:{port}"

    @property
    def scheduler_endpoints(self) -> list[str]:
        return [self.scheduler_endpoint_for(r) for r in range(self.dp_size or 1)]

    def settle_port(
        self,
        port: int,
        port_inc: int = 42,
        max_attempts: int = 100,
        avoid: set[int] | None = None,
    ) -> int:
        """
        Find an available port with retry logic.
        """
        attempts = 0
        original_port = port
        avoid = avoid or set()

        while attempts < max_attempts:
            if port not in avoid and is_port_available(port):
                if attempts > 0:
                    logger.info(
                        f"Port {original_port} was unavailable, using port {port} instead"
                    )
                return port

            attempts += 1
            if port < 60000:
                port += port_inc
            else:
                # Wrap around with randomization to avoid collision
                port = 5000 + random.randint(0, 1000)

        raise RuntimeError(
            f"Failed to find available port after {max_attempts} attempts "
            f"(started from port {original_port})"
        )

    @staticmethod
    def _extract_dynamic_component_map(
        unknown_args: list[str],
        *,
        option_prefixes: tuple[str, ...],
        alias_suffix: str | None,
        expand_values: bool = True,
    ) -> tuple[dict[str, str], list[str]]:
        component_values: dict[str, str] = {}
        remaining: list[str] = []
        i = 0
        while i < len(unknown_args):
            arg = unknown_args[i]
            key_part = arg.split("=", 1)[0] if "=" in arg else arg
            component = None
            for option_prefix in option_prefixes:
                if key_part.startswith(option_prefix):
                    component = key_part[len(option_prefix) :].replace("-", "_")
                    break
            if (
                component is None
                and alias_suffix is not None
                and key_part.startswith("--")
                and key_part.endswith(alias_suffix)
                # The retired sampling flag must not become a component path.
                and key_part != "--moba-config-path"
            ):
                component = key_part[2 : -len(alias_suffix)].replace("-", "_")

            if component is not None:
                if "=" in arg:
                    component_values[component] = arg.split("=", 1)[1]
                elif i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith(
                    "-"
                ):
                    i += 1
                    component_values[component] = unknown_args[i]
                else:
                    remaining.append(arg)
                    i += 1
                    continue
            else:
                remaining.append(arg)
            i += 1

        if expand_values:
            component_values = {
                component: os.path.expanduser(value)
                for component, value in component_values.items()
            }
        return component_values, remaining

    @classmethod
    def _extract_component_paths(
        cls,
        unknown_args: list[str],
    ) -> tuple[dict[str, str], list[str]]:
        """Extract dynamic component configuration paths and aliases."""
        return cls._extract_dynamic_component_map(
            unknown_args,
            option_prefixes=("--component-paths.", "--component_paths."),
            alias_suffix="-path",
        )

    @classmethod
    def _extract_component_weights_paths(
        cls,
        unknown_args: list[str],
    ) -> tuple[dict[str, str], list[str]]:
        """Extract dynamic component weight-file paths and aliases."""
        return cls._extract_dynamic_component_map(
            unknown_args,
            option_prefixes=(
                "--component-weights-paths.",
                "--component_weights_paths.",
            ),
            alias_suffix="-weights-path",
        )

    @staticmethod
    def _extract_component_direct_gpu_weight_loading(
        unknown_args: list[str],
    ) -> tuple[dict[str, bool], list[str]]:
        """Extract exact component direct-GPU loading toggles.

        Dynamic boolean flags mirror ``StoreBoolean``: an omitted value means
        true, while an explicit ``true`` or ``false`` works with either an
        equals form or a following argument.
        """
        values: dict[str, bool] = {}
        remaining: list[str] = []
        prefixes = (
            "--component-direct-gpu-weight-loading.",
            "--component_direct_gpu_weight_loading.",
        )
        i = 0
        while i < len(unknown_args):
            arg = unknown_args[i]
            key_part = arg.split("=", 1)[0] if "=" in arg else arg
            prefix = next(
                (candidate for candidate in prefixes if key_part.startswith(candidate)),
                None,
            )
            if prefix is None:
                remaining.append(arg)
                i += 1
                continue

            component = key_part[len(prefix) :].replace("-", "_")
            value = "true"
            if "=" in arg:
                value = arg.split("=", 1)[1]
            elif i + 1 < len(unknown_args):
                next_value = unknown_args[i + 1].lower()
                if next_value in ("true", "false"):
                    i += 1
                    value = next_value

            if not component or value.lower() not in ("true", "false"):
                remaining.append(arg)
            else:
                values[component] = value.lower() == "true"
            i += 1
        return values, remaining

    @classmethod
    def _extract_component_quantizations(
        cls,
        unknown_args: list[str],
    ) -> tuple[dict[str, str], list[str]]:
        """Extract explicit per-component quantization methods."""
        return cls._extract_dynamic_component_map(
            unknown_args,
            option_prefixes=(
                "--component-quantizations.",
                "--component_quantizations.",
            ),
            alias_suffix="-quantization",
        )

    @classmethod
    def _extract_component_precisions(
        cls,
        unknown_args: list[str],
    ) -> tuple[dict[str, str], list[str]]:
        """Extract exact component precision overrides."""
        return cls._extract_dynamic_component_map(
            unknown_args,
            option_prefixes=("--component-precisions.", "--component_precisions."),
            alias_suffix=None,
            expand_values=False,
        )

    def _normalize_quantization_overrides(self) -> None:
        from sglang.multimodal_gen.runtime.layers.quantization import (
            MIXED_PRECISION_FORMATS,
        )
        from sglang.multimodal_gen.runtime.layers.quantization.mixed_precision import (
            parse_precision_rules,
        )

        if not self.quantization_overrides:
            self.quantization_overrides = None
            return
        entries = [entry.strip() for entry in self.quantization_overrides]
        if not all(entries):
            raise ValueError("--quantization-overrides entries cannot be empty")
        if self.quantization is None:
            raise ValueError(
                "--quantization-overrides routes layers away from the format "
                "--quantization selects, so --quantization must name an online "
                "format: " + ", ".join(sorted(MIXED_PRECISION_FORMATS))
            )
        if self.quantization not in MIXED_PRECISION_FORMATS:
            raise ValueError(
                f"--quantization {self.quantization} does not support per-layer "
                "overrides; supported formats are "
                + ", ".join(sorted(MIXED_PRECISION_FORMATS))
            )
        # Reject malformed rules here, before any component starts to load.
        parse_precision_rules(entries, supported_formats=MIXED_PRECISION_FORMATS)
        self.quantization_overrides = entries

    @staticmethod
    def _extract_component_quantization_ignored_layers(
        unknown_args: list[str],
    ) -> tuple[dict[str, list[str]], list[str]]:
        ignored_layers: dict[str, list[str]] = {}
        remaining: list[str] = []
        i = 0
        prefixes = (
            "--component-quantization-ignored-layers.",
            "--component_quantization_ignored_layers.",
        )
        while i < len(unknown_args):
            arg = unknown_args[i]
            key_part = arg.split("=", 1)[0] if "=" in arg else arg
            prefix = next(
                (candidate for candidate in prefixes if key_part.startswith(candidate)),
                None,
            )
            if prefix is None:
                remaining.append(arg)
                i += 1
                continue

            component = key_part[len(prefix) :].replace("-", "_")
            if "=" in arg:
                values = [arg.split("=", 1)[1]]
            else:
                values = []
                while i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith(
                    "-"
                ):
                    i += 1
                    values.append(unknown_args[i])
            if component and values:
                ignored_layers[component] = values
            else:
                remaining.append(arg)
            i += 1
        return ignored_layers, remaining

    @staticmethod
    def _extract_component_attention_backends(
        unknown_args: list[str],
    ) -> tuple[dict[str, str], list[str]]:
        component_attention_backends: dict[str, str] = {}
        remaining: list[str] = []
        i = 0
        while i < len(unknown_args):
            arg = unknown_args[i]
            key_part = arg.split("=", 1)[0] if "=" in arg else arg
            component = None
            if key_part.startswith("--component-attention-backends."):
                component = key_part[len("--component-attention-backends.") :].replace(
                    "-", "_"
                )
            elif key_part.startswith("--component_attention_backends."):
                component = key_part[len("--component_attention_backends.") :].replace(
                    "-", "_"
                )

            if component is not None:
                if "=" in arg:
                    component_attention_backends[component] = arg.split("=", 1)[1]
                elif i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith(
                    "-"
                ):
                    i += 1
                    component_attention_backends[component] = unknown_args[i]
                else:
                    remaining.append(arg)
                    i += 1
                    continue
            else:
                remaining.append(arg)
            i += 1
        return component_attention_backends, remaining

    @classmethod
    def from_cli_args(
        cls,
        args: argparse.Namespace,
        unknown_args: list[str] | None = None,
        default_args: dict[str, Any] | None = None,
        *,
        argv: list[str] | None = None,
        forced_args: dict[str, Any] | None = None,
    ) -> "ServerArgs":
        if unknown_args is None:
            unknown_args = []

        dynamic_quantizations, remaining = cls._extract_component_quantizations(
            unknown_args
        )
        dynamic_precisions, remaining = cls._extract_component_precisions(remaining)
        dynamic_direct_gpu_loading, remaining = (
            cls._extract_component_direct_gpu_weight_loading(remaining)
        )
        dynamic_ignored_layers, remaining = (
            cls._extract_component_quantization_ignored_layers(remaining)
        )
        # Extract the more specific weights suffix before the generic path alias.
        dynamic_weights_paths, remaining = cls._extract_component_weights_paths(
            remaining
        )
        dynamic_paths, remaining = cls._extract_component_paths(remaining)
        dynamic_attention_backends, remaining = (
            cls._extract_component_attention_backends(remaining)
        )
        if remaining:
            raise SystemExit(f"error: unrecognized arguments: {' '.join(remaining)}")

        provided_args = cls.get_provided_args(args, unknown_args, argv=argv)
        explicit_arg_names = set(provided_args)

        # Handle config file
        config_file = provided_args.get("config")
        if config_file:
            config_args = cls.load_config_file(config_file)
            explicit_arg_names.update(config_args)
            provided_args = {**config_args, **provided_args}

        if default_args:
            for key, value in default_args.items():
                provided_args.setdefault(key, value)
        if forced_args:
            # unlike default_args, these win over the CLI and the config file
            provided_args.update(forced_args)

        if dynamic_paths:
            existing = dict(provided_args.get("component_paths") or {})
            existing.update(dynamic_paths)
            provided_args["component_paths"] = existing
            explicit_arg_names.add("component_paths")
        if dynamic_weights_paths:
            existing = dict(provided_args.get("component_weights_paths") or {})
            existing.update(dynamic_weights_paths)
            provided_args["component_weights_paths"] = existing
            explicit_arg_names.add("component_weights_paths")
        if dynamic_quantizations:
            existing = dict(provided_args.get("component_quantizations") or {})
            existing.update(dynamic_quantizations)
            provided_args["component_quantizations"] = existing
            explicit_arg_names.add("component_quantizations")
        if dynamic_precisions:
            existing = dict(provided_args.get("component_precisions") or {})
            existing.update(dynamic_precisions)
            provided_args["component_precisions"] = existing
            explicit_arg_names.add("component_precisions")
        if dynamic_direct_gpu_loading:
            existing = dict(
                provided_args.get("component_direct_gpu_weight_loading") or {}
            )
            existing.update(dynamic_direct_gpu_loading)
            provided_args["component_direct_gpu_weight_loading"] = existing
            explicit_arg_names.add("component_direct_gpu_weight_loading")
        if dynamic_ignored_layers:
            existing = dict(
                provided_args.get("component_quantization_ignored_layers") or {}
            )
            existing.update(dynamic_ignored_layers)
            provided_args["component_quantization_ignored_layers"] = existing
            explicit_arg_names.add("component_quantization_ignored_layers")
        if dynamic_attention_backends:
            existing = cls._parse_component_attention_backend_map(
                provided_args.get("component_attention_backends")
            )
            existing.update(dynamic_attention_backends)
            provided_args["component_attention_backends"] = existing
            explicit_arg_names.add("component_attention_backends")

        provided_args["_explicit_arg_names"] = explicit_arg_names
        return cls.from_dict(provided_args)

    @classmethod
    def from_dict(cls, kwargs: dict[str, Any]) -> "ServerArgs":
        """Create a ServerArgs object from a dictionary."""
        cls._reject_retired_args(kwargs)
        attrs = [attr.name for attr in dataclasses.fields(cls) if attr.init]
        server_args_kwargs: dict[str, Any] = {}
        explicit_arg_names = kwargs.get("_explicit_arg_names")
        if explicit_arg_names is None:
            explicit_arg_names = set(kwargs)

        component_paths = dict(kwargs.get("component_paths") or {})
        if component_paths:
            server_args_kwargs["component_paths"] = component_paths
        server_args_kwargs["_explicit_arg_names"] = set(explicit_arg_names)

        for attr in attrs:
            if attr == "_explicit_arg_names":
                continue
            elif attr == "pipeline_config":
                pipeline_config = PipelineConfig.from_kwargs(kwargs)
                logger.debug(f"Using PipelineConfig: {type(pipeline_config)}")
                server_args_kwargs["pipeline_config"] = pipeline_config
            elif attr == "nunchaku_config":
                nunchaku_config = NunchakuSVDQuantArgs.from_dict(kwargs)
                server_args_kwargs["nunchaku_config"] = nunchaku_config
            elif attr == "kv_cache_quant_config":
                kv_quant_config = kwargs.get("kv_cache_quant_config")
                if kv_quant_config is None:
                    kv_quant_config = QVGKVQuantArgs.from_dict(kwargs)
                elif isinstance(kv_quant_config, dict):
                    kv_quant_config = QVGKVQuantArgs(**kv_quant_config).validate()
                elif isinstance(kv_quant_config, QVGKVQuantArgs):
                    kv_quant_config.validate()
                else:
                    raise TypeError(
                        "kv_cache_quant_config must be QVGKVQuantArgs or a dict"
                    )
                server_args_kwargs["kv_cache_quant_config"] = kv_quant_config
            elif attr in kwargs:
                server_args_kwargs[attr] = kwargs[attr]

        return cls(**server_args_kwargs)

    @staticmethod
    def _reject_retired_args(kwargs: dict[str, Any]) -> None:
        retired_args = {
            "decoder_tp": "decoder_sp for decoder/VAE parallel decode",
            "warmup": "warmup_mode=request or warmup_mode=off",
            "server_warmup": "warmup_mode=server or warmup_mode=off",
        }
        removed = [name for name in retired_args if name in kwargs]
        if removed:
            replacements = "; ".join(
                f"{name} -> {retired_args[name]}" for name in removed
            )
            raise ValueError(f"Removed server argument(s): {replacements}")

    @staticmethod
    def load_config_file(config_file: str) -> dict[str, Any]:
        """Load a config file."""
        if config_file.endswith(".json"):
            with open(config_file, "r") as f:
                return json.load(f)
        elif config_file.endswith((".yaml", ".yml")):
            with open(config_file, "r") as f:
                return yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_file}")

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> "ServerArgs":
        cls._reject_retired_args(kwargs)
        explicit_arg_names = kwargs.get("_explicit_arg_names")
        if explicit_arg_names is None:
            explicit_arg_names = set(kwargs)
        else:
            explicit_arg_names = set(explicit_arg_names)

        # Convert backend string to enum if necessary
        if "backend" in kwargs and isinstance(kwargs["backend"], str):
            kwargs["backend"] = Backend.from_string(kwargs["backend"])

        # Convert disagg_role string to enum if necessary
        if "disagg_role" in kwargs and isinstance(kwargs["disagg_role"], str):
            kwargs["disagg_role"] = RoleType.from_string(kwargs["disagg_role"])

        kwargs["pipeline_config"] = PipelineConfig.from_kwargs(kwargs)
        kwargs["_explicit_arg_names"] = explicit_arg_names
        return cls(**kwargs)

    @staticmethod
    def get_provided_args(
        args: argparse.Namespace,
        unknown_args: list[str],
        *,
        argv: list[str] | None = None,
    ) -> dict[str, Any]:
        """Get the arguments provided by the user."""
        provided_args = {}
        # We need to check against the raw command-line arguments to see what was
        # explicitly provided by the user, vs. what's a default value from argparse.
        raw_argv = (sys.argv[1:] if argv is None else argv) + unknown_args

        # Create a set of argument names that were present on the command line.
        # This handles both styles: '--arg=value' and '--arg value'.
        provided_arg_names = set(vars(args).get("_sglang_explicit_arg_names", ()))
        destinations = vars(args).get("_sglang_cli_destinations", {})
        for arg in raw_argv:
            if arg.startswith("--"):
                # For '--arg=value', this gets 'arg'; for '--arg', this also gets 'arg'.
                arg_name = arg.split("=", 1)[0].replace("-", "_").lstrip("_")
                if arg_name not in destinations and arg_name not in vars(args):
                    # argparse also accepts an unambiguous prefix of a flag; a
                    # flag spelled in full (also one registered later) wins.
                    abbreviated = {
                        dest
                        for name, dest in destinations.items()
                        if name.startswith(arg_name)
                    }
                    if len(abbreviated) == 1:
                        arg_name = abbreviated.pop()
                provided_arg_names.add(destinations.get(arg_name, arg_name))

        # Populate provided_args if the argument from the namespace was on the command line.
        for k, v in vars(args).items():
            if k.startswith("_sglang_"):
                continue
            if k in provided_arg_names:
                provided_args[k] = v

        return provided_args

    def _validate_pipeline(self):
        if self.pipeline_config is None:
            raise ValueError("pipeline_config is not set in ServerArgs")

        self.pipeline_config.check_pipeline_config()
        self._validate_disagg_capability()

    def _validate_disagg_capability(self) -> None:
        if self.pipeline_config is None:
            return
        if (
            self.disagg_role != RoleType.MONOLITHIC
            and not self.pipeline_config.supports_disaggregation()
        ):
            raise ValueError(
                f"{type(self.pipeline_config).__name__} only supports monolithic "
                f"deployment; disaggregation role {self.disagg_role.value!r} "
                "is not supported"
            )

    def _validate_offload(self):
        if (
            self.component_residency is not None
            and self.pipeline_config.task_type.is_action_gen()
        ):
            raise ValueError(
                "--component-residency is not supported by action-generation "
                "pipelines; use their existing model-specific offload controls"
            )
        if self.backend == Backend.DIFFUSERS and self.component_residency is not None:
            resolve_diffusers_pipeline_offload(self.component_residency)

        # validate dit_offload_prefetch_size
        if self.dit_offload_prefetch_size > 1 and (
            isinstance(self.dit_offload_prefetch_size, float)
            and not self.dit_offload_prefetch_size.is_integer()
        ):
            self.dit_offload_prefetch_size = int(
                math.floor(self.dit_offload_prefetch_size)
            )
            logger.info(
                f"Invalid --dit-offload-prefetch-size value passed, truncated to: {self.dit_offload_prefetch_size}"
            )

        if 0.5 <= self.dit_offload_prefetch_size < 1.0:
            logger.info(
                "We do not recommend --dit-offload-prefetch-size to be between 0.5 and 1.0"
            )

        # validate dit_layerwise_resident_layers (same ratio/absolute convention)
        if self.dit_layerwise_resident_layers < 0.0:
            raise ValueError("dit_layerwise_resident_layers must be non-negative")
        if self.dit_layerwise_resident_layers >= 1 and (
            isinstance(self.dit_layerwise_resident_layers, float)
            and not self.dit_layerwise_resident_layers.is_integer()
        ):
            self.dit_layerwise_resident_layers = int(
                math.floor(self.dit_layerwise_resident_layers)
            )
            logger.info(
                "Invalid --dit-layerwise-resident-layers value passed, truncated to: "
                f"{self.dit_layerwise_resident_layers}"
            )
        if (
            self.dit_layerwise_resident_layers > 0
            and not self.is_dit_layerwise_offload_selected
        ):
            logger.warning(
                "--dit-layerwise-resident-layers has no effect because the DiT is not "
                "layerwise-offloaded. It only applies together with "
                "--dit-layerwise-offload (or 'dit' in --layerwise-offload-components)."
            )

        if self.dit_layerwise_residency_policy not in RESIDENCY_POLICIES:
            # argparse's choices= only covers the CLI; ServerArgs is also
            # constructed directly by the Python API, and without this the bad
            # value would surface as a ValueError inside the GPU worker at
            # model-load time.
            raise ValueError(
                f"Invalid --dit-layerwise-residency-policy "
                f"{self.dit_layerwise_residency_policy!r}; expected one of "
                f"{RESIDENCY_POLICIES}."
            )

        if self.dit_layerwise_residency_policy != RESIDENCY_POLICY_LEADING:
            if not self.is_dit_layerwise_offload_selected:
                logger.warning(
                    "--dit-layerwise-residency-policy has no effect because the DiT is "
                    "not layerwise-offloaded. It only applies together with "
                    "--dit-layerwise-offload (or 'dit' in "
                    "--layerwise-offload-components)."
                )
            elif self.dit_layerwise_resident_layers <= 0:
                # With nothing resident every layer streams, so there is no
                # layout to choose and the policies are the same run.
                logger.warning(
                    "--dit-layerwise-residency-policy has no effect because "
                    "--dit-layerwise-resident-layers is 0: every layer is streamed, "
                    "so there is no resident set to place."
                )

        if self.dit_layerwise_residency_lifetime in RESIDENCY_LIFETIME_ALIASES:
            renamed = RESIDENCY_LIFETIME_ALIASES[self.dit_layerwise_residency_lifetime]
            logger.warning(
                "--dit-layerwise-residency-lifetime %r is now called %r; the old "
                "name still works.",
                self.dit_layerwise_residency_lifetime,
                renamed,
            )
            self.dit_layerwise_residency_lifetime = renamed
        if self.dit_layerwise_residency_lifetime not in RESIDENCY_LIFETIMES:
            raise ValueError(
                f"Invalid --dit-layerwise-residency-lifetime "
                f"{self.dit_layerwise_residency_lifetime!r}; expected one of "
                f"{RESIDENCY_LIFETIMES}."
            )
        if self.dit_layerwise_residency_lifetime == RESIDENCY_LIFETIME_PERMANENT:
            if not self.is_dit_layerwise_offload_selected:
                logger.warning(
                    "--dit-layerwise-residency-lifetime has no effect because the "
                    "DiT is not layerwise-offloaded. It only applies together with "
                    "--dit-layerwise-offload (or 'dit' in "
                    "--layerwise-offload-components)."
                )
            elif self.dit_layerwise_resident_layers <= 0:
                logger.warning(
                    "--dit-layerwise-residency-lifetime has no effect because "
                    "--dit-layerwise-resident-layers is 0: there is no resident "
                    "set to keep."
                )

        # validate layerwise offload conflicts
        if envs.SGLANG_CACHE_DIT_ENABLED and self.use_fsdp_inference:
            if self.is_arg_explicitly_set("use_fsdp_inference"):
                raise ValueError(
                    "FSDP inference cannot be enabled together with cache-dit. "
                    "cache-dit wraps known DiT block structures, while FSDP wraps "
                    "and shards modules before cache-dit can inspect them. "
                    "Please disable --use-fsdp-inference or disable "
                    "SGLANG_CACHE_DIT_ENABLED."
                )
            logger.warning(
                "cache-dit is enabled, automatically disabling use_fsdp_inference."
            )
            self.use_fsdp_inference = False

        if self.has_layerwise_offload_components():
            if self.dit_offload_prefetch_size < 0.0:
                raise ValueError("dit_offload_prefetch_size must be non-negative")

            if (
                self.performance_mode == "memory"
                or self.is_arg_explicitly_set("layerwise_offload_components")
                or self.dit_layerwise_offload
                or (
                    self.component_residency
                    and LAYERWISE_OFFLOAD in self.component_residency.values()
                )
            ):
                selected_components = list(self.layerwise_offload_components or ())
                if self.component_residency:
                    selected_components.extend(
                        selector
                        for selector, mode in self.component_residency.items()
                        if mode == LAYERWISE_OFFLOAD
                    )
                selected_components = list(dict.fromkeys(selected_components))
                logger.info_once(
                    "Using layerwise offload components: "
                    f"{', '.join(selected_components or ())}. "
                    "This reduces peak GPU memory and can increase latency; use "
                    "--performance-mode speed for GPU-resident defaults when memory allows."
                )

    def _validate_direct_gpu_weight_loading(self) -> None:
        if self.direct_gpu_weight_loading:
            if not (current_platform.is_cuda() or current_platform.is_rocm()):
                raise ValueError("--direct-gpu-weight-loading requires CUDA or ROCm")
            if (
                self.should_cpu_offload_component("transformer")
                or self.residency_mode("transformer") == LAYERWISE_OFFLOAD
            ):
                raise ValueError(
                    "--direct-gpu-weight-loading requires a GPU-resident DiT; "
                    "disable DiT CPU and layerwise offload"
                )
            if self.use_fsdp_inference:
                raise ValueError(
                    "--direct-gpu-weight-loading does not support FSDP inference"
                )
            if self.tp_size != 1:
                raise ValueError("--direct-gpu-weight-loading requires --tp-size 1")

        for component_name, enabled in self.component_direct_gpu_weight_loading.items():
            if not enabled:
                continue
            if not (current_platform.is_cuda() or current_platform.is_rocm()):
                raise ValueError(
                    "--component-direct-gpu-weight-loading requires CUDA or ROCm"
                )
            if self.should_start_component_on_cpu(component_name):
                raise ValueError(
                    "--component-direct-gpu-weight-loading requires "
                    f"{component_name!r} to be resident"
                )

    def should_direct_gpu_weight_load_component(self, component_name: str) -> bool:
        """Return whether an exact component opted into direct GPU loading."""
        return self.component_direct_gpu_weight_loading.get(component_name, False)

    def _validate_parallelism(self):
        if self.enable_async_tp and self.tp_size not in (2, 4):
            raise ValueError("--enable-async-tp requires --tp-size 2 or 4")
        if self.enable_async_tp and self.is_dit_layerwise_offload_selected:
            raise ValueError(
                "--enable-async-tp is incompatible with DiT layerwise offload. "
                "Disable Async TP or keep the DiT resident."
            )

        if self.enable_topology_aware_placement and (
            not current_platform.is_cuda()
            or self.nnodes != 1
            or self.num_gpus < 1
            or self.disagg_role != RoleType.MONOLITHIC
            or self.disagg_mode
            or self.stage_deployment is not None
            or self.gpu_ids is not None
            or self.base_gpu_id
        ):
            raise ValueError(
                "--enable-topology-aware-placement requires a single node with "
                "at least one NVIDIA GPU, without disaggregation or explicit GPU assignments"
            )

        if self.kv_gather_degree < 1:
            raise ValueError("kv_gather_degree must be >= 1")
        if self.ulysses_degree < 1:
            raise ValueError("ulysses_degree must be >= 1")
        if self.ring_degree < 1:
            raise ValueError("ring_degree must be >= 1")
        if self.kv_gather_degree > 1 and self.ring_degree > 1:
            raise ValueError(
                "kv_gather_degree does not compose with ring_degree; "
                "both occupy the outer sequence-sharding slot"
            )

        if self.nnodes < 1:
            raise ValueError("--nnodes must be a natural number")
        if not (0 <= self.node_rank < self.nnodes):
            raise ValueError(
                f"--node-rank ({self.node_rank}) must be in [0, nnodes={self.nnodes})"
            )
        if self.nnodes > 1 and self.dist_init_addr is None:
            raise ValueError("--dist-init-addr is required when --nnodes > 1")
        if self.num_gpus % self.nnodes != 0:
            raise ValueError(
                f"num_gpus ({self.num_gpus}) must be divisible by nnodes ({self.nnodes})"
            )
        local_num_gpus = self.num_gpus // self.nnodes
        if self.numa_node is not None and len(self.numa_node) < local_num_gpus:
            raise ValueError(
                f"--numa-node needs one node per local GPU worker ({local_num_gpus}), "
                f"got {self.numa_node}"
            )

        if self.sp_degree > self.num_gpus or self.num_gpus % self.sp_degree != 0:
            raise ValueError(
                f"num_gpus ({self.num_gpus}) must be >= and divisible by sp_degree ({self.sp_degree})"
            )

        if self.dp_size < 1:
            raise ValueError("--dp-size must be a natural number")

        if self.num_gpus % self.dp_size != 0:
            raise ValueError(
                f"num_gpus ({self.num_gpus}) must be divisible by dp_size ({self.dp_size})"
            )

        fsdp_domain_size = self.sp_degree * self.cfg_parallel_degree
        scoped_fsdp = self.tp_size > 1 or self.dp_size > 1 or self.pp_size > 1
        if (
            scoped_fsdp
            and self.use_fsdp_inference
            and self.tp_size > 1
            and fsdp_domain_size == 1
        ):
            raise ValueError(
                "--use-fsdp-inference cannot shard across --tp-size "
                "boundaries and requires sp_degree * cfg_parallel_degree > 1 "
                f"(got tp_size={self.tp_size}, dp_size={self.dp_size}, "
                f"sp_degree={self.sp_degree}, "
                f"cfg_parallel_degree={self.cfg_parallel_degree})"
            )

        fsdp_bound = fsdp_domain_size if scoped_fsdp else self.num_gpus
        bound_label = (
            f"FSDP domain size (sp_degree * cfg_parallel_degree = {fsdp_bound})"
            if scoped_fsdp
            else f"num_gpus ({fsdp_bound})"
        )
        for dim_name, dim_value in (
            ("hsdp_replicate_dim", self.hsdp_replicate_dim),
            ("hsdp_shard_dim", self.hsdp_shard_dim),
        ):
            if dim_value < 1 or dim_value > fsdp_bound or fsdp_bound % dim_value != 0:
                raise ValueError(
                    f"{bound_label} must be >= and divisible by {dim_name} ({dim_value})"
                )
        if (
            self.use_fsdp_inference
            and self.hsdp_replicate_dim * self.hsdp_shard_dim != fsdp_bound
        ):
            raise ValueError(
                f"hsdp_replicate_dim ({self.hsdp_replicate_dim}) * "
                f"hsdp_shard_dim ({self.hsdp_shard_dim}) must equal "
                f"{bound_label} when --use-fsdp-inference is enabled"
            )

        if self.dp_size > 1 and self.disagg_role != RoleType.MONOLITHIC:
            raise ValueError(
                "--dp-size > 1 is only supported for monolithic serving; "
                "disaggregated roles scale by adding role instances instead"
            )

        if self.pp_size < 1:
            raise ValueError("--pp-size must be a natural number")
        if self.pp_size > 1:
            unsupported = [
                flag
                for flag, enabled in (
                    ("--dit-layerwise-offload", self.dit_layerwise_offload),
                    ("--use-fsdp-inference", self.use_fsdp_inference),
                    ("--enable-breakable-cuda-graph", self.enable_breakable_cuda_graph),
                    ("--cache-dit-config", self.cache_dit_config),
                )
                if enabled
            ]
            if unsupported:
                raise ValueError(
                    f"--pp-size > 1 does not yet support {', '.join(unsupported)}"
                )

        num_gpus_per_group = self.dp_size * self.tp_size * self.pp_size
        if self.enable_cfg_parallel:
            num_gpus_per_group *= self.cfg_parallel_degree

        if self.enable_topology_aware_placement:
            dit_parallel_size = num_gpus_per_group * self.sp_degree
            if self.num_gpus < dit_parallel_size:
                raise ValueError(
                    "--enable-topology-aware-placement requires at least "
                    f"{dit_parallel_size} GPUs for TP x SP x PP x CFG x DP, "
                    f"got {self.num_gpus}"
                )

        if self.num_gpus % num_gpus_per_group != 0:
            raise ValueError(
                f"num_gpus ({self.num_gpus}) must be divisible by (dp_size * tp_size"
                f"{' * pp_size' if self.pp_size > 1 else ''}"
                f"{f' * {self.cfg_parallel_degree}' if self.enable_cfg_parallel else ''}"
                f") = {num_gpus_per_group}"
            )
        if current_platform.is_cpu() and self.ring_degree != 1:
            raise ValueError("CPU currently supports Ulysses and K/V-gather SP only")
        is_1d_auto_kv_alias = (
            self.sp_split_auto
            and self.kv_gather_degree == self.sp_degree
            and self.ulysses_degree == self.sp_degree
            and self.ring_degree == 1
        )
        effective_sp_product = (
            self.ulysses_degree * self.ring_degree * self.kv_gather_degree
        )
        if not is_1d_auto_kv_alias and self.sp_degree != effective_sp_product:
            raise ValueError(
                f"sp_degree ({self.sp_degree}) must equal "
                f"ulysses_degree * ring_degree * kv_gather_degree "
                f"({self.ulysses_degree} * {self.ring_degree} * "
                f"{self.kv_gather_degree} = {effective_sp_product})"
            )

    def _validate_cfg_parallel(self):
        if not self.enable_cfg_parallel:
            return
        deployment_config = self.pipeline_config.get_model_deployment_config()
        if not deployment_config.supports_cfg_parallel:
            raise ValueError(
                f"{type(self.pipeline_config).__name__} does not support CFG parallelism"
            )
        if self.num_gpus == 1:
            raise ValueError(
                "CFG Parallelism is enabled via `--enable-cfg-parallel`, but num_gpus == 1"
            )

    def _validate_batching(self):
        if self.batching_mode not in ("dynamic", "opt-in"):
            raise ValueError("batching_mode must be one of: dynamic, opt-in")
        if self.batching_max_size < 1:
            raise ValueError("batching_max_size must be >= 1")
        if self.batching_delay_ms < 0:
            raise ValueError("batching_delay_ms must be >= 0")

    def _set_default_attention_backend(self) -> None:
        """Configure ROCm defaults when users do not specify an attention backend."""
        if current_platform.is_rocm() and not current_platform.is_gfx1151():
            default_backend = AttentionBackendEnum.AITER.name.lower()
            self.attention_backend = default_backend
            logger.info(
                "Attention backend not specified. Using '%s' by default on ROCm "
                "to match SGLang SRT defaults.",
                default_backend,
            )


@dataclasses.dataclass
class PortArgs:
    # Master port for distributed inference
    master_port: int | None = None

    @staticmethod
    def from_server_args(server_args: ServerArgs) -> "PortArgs":
        return PortArgs(master_port=server_args.master_port)


_global_server_args = None


def prepare_server_args(argv: list[str]) -> ServerArgs:
    """
    Prepare the inference arguments from the command line arguments.
    """
    parser = FlexibleArgumentParser()
    ServerArgs.add_cli_args(parser)
    raw_args, unknown_args = parser.parse_known_args(argv)
    server_args = ServerArgs.from_cli_args(raw_args, unknown_args, argv=argv)
    return server_args


def set_global_server_args(server_args: ServerArgs):
    """
    Set the global sgl_diffusion config for each process
    """
    global _global_server_args
    _global_server_args = server_args


def configure_media_url_policy(server_args: ServerArgs) -> None:
    """Apply the client media URL policy to this process's media loaders."""
    if not isinstance(server_args.allow_local_media_files, bool):
        raise ValueError("allow_local_media_files must be a boolean")
    paths = server_args.allowed_local_media_paths
    if paths is not None and (
        not isinstance(paths, list) or not all(isinstance(path, str) for path in paths)
    ):
        raise ValueError("allowed_local_media_paths must be a list of paths")
    configure_media_url_security(
        server_args.allowed_media_domains,
        server_args.media_url_max_file_size_mb,
        server_args.media_url_timeout,
        allow_local_files=server_args.allow_local_media_files,
        allowed_local_media_paths=server_args.allowed_local_media_paths,
        allow_private_media_hosts=server_args.allow_private_media_hosts,
    )


def get_global_server_args() -> ServerArgs:
    if _global_server_args is None:
        raise ValueError("Global sgl_diffusion args is not set.")
    return _global_server_args
