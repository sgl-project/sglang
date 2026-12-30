# SPDX-License-Identifier: Apache-2.0
"""Build a LoadSpec from the model config and the runtime context, and decide
whether that load may use or publish a snapshot (the snapshot policy)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import is_multimodal_model
from sglang.srt.distributed.utils import get_pp_layer_partition
from sglang.srt.environ import envs
from sglang.srt.layers import dp_attention
from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import use_cutedsl_moe_swap_ab
from sglang.srt.layers.moe.utils import MoeA2ABackend, resolve_moe_runner_backend
from sglang.srt.layers.quantization import get_quantization_config
from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
from sglang.srt.layers.quantization.fp8_utils import get_fp8_gemm_runner_backend
from sglang.srt.layers.quantization.unquant import (
    aiter_unquantized_moe_preshuffle_enabled,
    get_bf16_gemm_backend,
)
from sglang.srt.model_loader.loader import (
    BaseModelLoader,
    DefaultModelLoader,
    PreshardedModelLoader,
    RunaiModelStreamerLoader,
)
from sglang.srt.model_loader.utils import get_model_architecture
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_model,
    get_parallel,
    get_spec,
    should_skip_vision_tower,
)

from .protocol import (
    compute_env_stamp,
    hash_quant_config,
    resolve_cache_quantization,
    weight_cache_incompatibility,
)
from .schema import SNAPSHOT_REVISION, LoadSpec
from .walk import dense_handlers, moe_handlers

if TYPE_CHECKING:
    import torch
    from transformers import PretrainedConfig

    from sglang.srt.configs.model_config import ModelConfig


def _hf_config_hash(hf_config: PretrainedConfig) -> str:
    # Composite HF models can have their own locator on each nested config.
    def omit_local_paths(fields):
        fields.pop("_name_or_path", None)
        fields.pop("name_or_path", None)
        return fields

    fields = json.loads(
        hf_config.to_json_string(use_diff=False), object_hook=omit_local_paths
    )
    # ModelConfig adds the serving context limit to the top-level HF config.
    fields.pop("context_len", None)
    encoded = json.dumps(fields, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def path_checkpoint_id() -> str:
    """Encode the requested model path and revision as a JSON pair.

    ModelConfig can serve a LoRA adapter checkpoint as the base model it pins
    (POINTER_ADAPTER_BASES), so read the request, not ModelConfig.
    """
    model = get_model()
    path = model.model_path
    if os.path.isdir(path):
        path = os.path.realpath(path)  # one directory, however it is named
    return json.dumps([path, model.revision], separators=(",", ":"))


def weight_files_of(path: str, revision, load_format: str) -> str:
    """A digest of the weight files ``load_format`` reads from the local
    checkpoint directory ``path`` (their names and sizes), as the loader's own
    selection picks them; empty for a path that is not a local directory.

    It records which files a load reads, not what they hold: checkpoint_id
    identifies the checkpoint, so a re-downloaded or rsynced copy matches, and
    two formats that read the same files (auto and safetensors) match. A
    format that selects no checkpoint file (a store such as presharded or
    sharded_state, a remote source, dummy) gives the digest of its name alone:
    two such loads match when their formats do. A format that finds none of
    its files here raises the loader's error, as the load would."""
    if not os.path.isdir(path):
        return ""

    load_config = LoadConfig(load_format=load_format)
    # The process loading the checkpoint verifies its contents when requested.
    try:
        if load_config.load_format == LoadFormat.RUNAI_STREAMER:
            _, files = RunaiModelStreamerLoader(load_config)._prepare_weights(
                path, revision, verify_checksum=False
            )
        else:
            _, files, _ = DefaultModelLoader(load_config)._prepare_weights(
                path, revision, fall_back_to_pt=True, verify_checksum=False
            )
    except ValueError:  # this format does not read the checkpoint's files
        return hashlib.sha256(load_format.encode()).hexdigest()
    digest = hashlib.sha256()
    for name in sorted(os.path.relpath(f, path) for f in files):
        size = os.stat(os.path.join(path, name)).st_size
        digest.update(f"\n{name}:{size}".encode())
    return digest.hexdigest()


def _weight_files(model_config: ModelConfig) -> str:
    """weight_files_of the checkpoint the loader reads (model_config's) with
    this process's --load-format. An engine loading over the weight cache
    stands for the disk load it replaces."""
    return weight_files_of(
        model_config.model_path, model_config.revision, get_model().load_format
    )


def _quant_files_hash(model_config: ModelConfig, quant_method: str) -> str:
    """Hash the quantization config files next to a local checkpoint.

    A ModelOpt checkpoint keeps its per-layer recipe in hf_quant_config.json, which
    hf_config.quantization_config does not hold. The names are the ones the loader
    looks for (ModelConfig and get_quant_config): that file, and files ending in one
    of the method's own config filenames. A file the loader then does not read still
    counts, which can refuse a pair and never matches one. A checkpoint that is not
    a local directory has none here.
    """
    folder = model_config.model_path
    if not os.path.isdir(folder):
        return ""
    suffixes = ()
    if quant_method:
        try:
            suffixes = tuple(
                get_quantization_config(quant_method).get_config_filenames()
            )
        except ValueError:  # not a registered method: the loader refuses it
            pass
    digests = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not name.endswith(".json") or not os.path.isfile(path):
            continue
        if name == "hf_quant_config.json" or (suffixes and name.endswith(suffixes)):
            with open(path, "rb") as f:
                digests[name] = hashlib.sha256(f.read()).hexdigest()
    if not digests:
        return ""
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def _resolve_model_cls(model_config: ModelConfig):
    """The class get_model_architecture builds the model from.

    It can import a model's remote code; the loader does the same when it builds
    the model.
    """
    if not model_config.hf_config.architectures:
        return None
    model_cls, _ = get_model_architecture(model_config)
    return model_cls


def _skips_vision_tower(model_config: ModelConfig, model_cls) -> bool:
    if model_cls is None or not getattr(model_cls, "vision_weight_prefixes", ()):
        return False
    architectures = model_config.hf_config.architectures
    if not (
        model_config.is_multimodal
        or (architectures and is_multimodal_model(architectures))
    ):
        return False
    return should_skip_vision_tower(model_config.hf_config)


def _expert_placement() -> str:
    """A digest of this rank's initial physical expert placement, empty without
    one. The daemon and the engine compute it before loading (the EPLB
    algorithm, redundant experts and --init-expert-location all shape it)."""
    import torch

    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    metadata = get_global_expert_location_metadata()
    if metadata is None:
        return ""
    placement = metadata.physical_to_logical_map.to(device="cpu", dtype=torch.int64)
    digest = hashlib.sha256(repr(tuple(placement.shape)).encode())
    digest.update(placement.contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_export_placement(spec: LoadSpec) -> None:
    """Only publish rows that still match the expert placement agreed before loading."""
    if _expert_placement() != spec.expert_placement:
        raise RuntimeError("Expert placement changed during weight loading")


def build_load_spec(
    model_config: ModelConfig,
    *,
    checkpoint_id: str,
    device: torch.device,
    draft_model_idx: Optional[int] = None,
) -> LoadSpec:
    """Describe the weights this rank is about to load.

    Call it after the parallel groups and the GEMM backends are initialized, and
    before the model is built: construction and loading rewrite the HF and
    quantization configs. On ROCm, the spec includes the unquantized expert
    weight layout so caches can compare it before transferring weights.
    """
    quant_method, quant_config = resolve_cache_quantization(model_config)
    architectures = model_config.hf_config.architectures
    parallel = get_parallel()
    execution = get_exec()
    pp_partition = get_pp_layer_partition(parallel.pp_size)
    # From the published config: a dense model's process never sets the MoE flags.
    moe_runner = resolve_moe_runner_backend(execution.moe.moe_runner_backend)
    a2a_backend = MoeA2ABackend(execution.moe.moe_a2a_backend)
    swap_ab = None
    if moe_runner.is_flashinfer_cutedsl() and (
        a2a_backend.is_none() or a2a_backend.is_flashinfer()
    ):
        swap_ab = use_cutedsl_moe_swap_ab(device)

    rocm_moe_weight_layout = None
    if not quant_method and current_platform.is_rocm():
        # This is the process's packing choice. The weight loader checks each
        # layer's eligibility before applying the shuffle.
        rocm_moe_weight_layout = (
            "aiter_16x16"
            if aiter_unquantized_moe_preshuffle_enabled(moe_runner)
            else "row_major"
        )

    model_cls = _resolve_model_cls(model_config)
    model_class = (
        "" if model_cls is None else f"{model_cls.__module__}.{model_cls.__qualname__}"
    )

    return LoadSpec(
        # Model config.
        checkpoint_id=checkpoint_id,
        model_arch=architectures[0] if architectures else "",
        model_class=model_class,
        hf_config_hash=_hf_config_hash(model_config.hf_config),
        dtype=str(model_config.dtype),
        role="draft" if model_config.is_draft_model else "target",
        draft_model_idx=draft_model_idx,
        skip_vision_tower=_skips_vision_tower(model_config, model_cls),
        # Quantization config.
        quant_method=quant_method,
        quant_config_hash=hash_quant_config(quant_config),
        quant_files_hash=_quant_files_hash(model_config, quant_method),
        weight_files=_weight_files(model_config),
        # Parallel config: the layout.
        tp_size=parallel.tp_size,
        pp_size=parallel.pp_size,
        dp_size=parallel.dp_size,
        ep_size=parallel.moe_ep_size,
        # MoE-DP can alias a wider attention-CP communicator; compare its configured width.
        moe_dp_size=parallel.moe_dp_size,
        attn_dp_size=parallel.attn_dp_size,
        attn_cp_size=parallel.attn_cp_size,
        attn_dcp_size=parallel.attn_dcp_size,
        moe_cp_size=dp_attention.get_moe_cp_size(),
        moe_dense_tp_size=parallel.moe_dense_tp_size,
        enable_dp_lm_head=parallel.enable_dp_lm_head,
        pp_layer_partition=(
            None if pp_partition is None else ",".join(map(str, pp_partition))
        ),
        # Parallel config: this rank's shard.
        tp_rank=parallel.tp_rank,
        pp_rank=parallel.pp_rank,
        moe_dp_rank=parallel.moe_dp_rank,
        moe_ep_rank=parallel.moe_ep_rank,
        # Expert placement config.
        ep_num_redundant_experts=execution.moe.ep_num_redundant_experts,
        enable_eplb=execution.moe.enable_eplb,
        init_expert_location=PreshardedModelLoader._normalize_init_expert_location(
            execution.moe.init_expert_location
        ),
        expert_placement=_expert_placement(),
        # Kernel config.
        moe_a2a_backend=execution.moe.moe_a2a_backend,
        moe_runner_backend=moe_runner.value,
        fp4_gemm_runner_backend=get_fp4_gemm_runner_backend().value,
        fp8_gemm_runner_backend=get_fp8_gemm_runner_backend().value,
        bf16_gemm_backend=get_bf16_gemm_backend().value,
        flashinfer_cutedsl_swap_ab=swap_ab,
        enable_fp32_lm_head=execution.features.enable_fp32_lm_head,
        # Environment.
        **compute_env_stamp(),
        snapshot_revision=SNAPSHOT_REVISION,
        # ROCm-specific preparation.
        rocm_moe_weight_layout=rocm_moe_weight_layout,
    )


class SnapshotProfile(msgspec.Struct, frozen=True, kw_only=True):
    """Pair a verified VMM layout with the helpers its validator can traverse."""

    check_vmm_layout: Callable[[LoadSpec], str | None]
    extra_handlers: Callable[[], dict[type, Callable]]
    vmm_dtypes: tuple[str, ...] = ("torch.bfloat16", "torch.float16")
    quant_methods: tuple[str, ...] = ("",)


def _check_dense_tp(spec: LoadSpec) -> str | None:
    if spec.ep_size != 1:
        return "Dense snapshots require TP only"
    return None


def _check_static_moe(spec: LoadSpec) -> str | None:
    if (
        spec.moe_a2a_backend != "none"
        or spec.moe_dp_size != 1
        or spec.attn_dp_size != 1
    ):
        return "MoE snapshots require the standard TP/EP dispatcher"
    if spec.moe_runner_backend in ("auto", "triton"):
        return None
    if spec.moe_runner_backend != "flashinfer_trtllm":
        return "Unsupported MoE snapshot runner"
    # The fused router consumes one logit per physical expert and cannot
    # remap logical IDs to a different placement.
    if (
        spec.dtype != "torch.bfloat16"
        or spec.ep_num_redundant_experts
        or spec.init_expert_location not in (None, "trivial")
    ):
        return "FlashInfer TRT-LLM MoE snapshots require BF16 and trivial placement"
    return None


DENSE_TP = SnapshotProfile(
    check_vmm_layout=_check_dense_tp, extra_handlers=dense_handlers
)
STATIC_MOE = SnapshotProfile(
    check_vmm_layout=_check_static_moe, extra_handlers=moe_handlers
)

# Opt in exact implementations only after checkpoint and snapshot parity tests.
SNAPSHOT_MODELS = {
    "sglang.srt.models.qwen3.Qwen3ForCausalLM": DENSE_TP,
    "sglang.srt.models.qwen3_moe.Qwen3MoeForCausalLM": STATIC_MOE,
}

# Formats an owner may publish from: DefaultModelLoader reading the checkpoint
# files that LoadSpec.checkpoint_id and weight_files name, unchanged. Every other
# format loads weights that are not those files (DUMMY, REMOTE, REMOTE_INSTANCE,
# RDMA), transforms them while loading (BITSANDBYTES, GGUF, FLASH_RL), reads
# other files (SHARDED_STATE, PRESHARDED) or keeps them off the device (LAYERED).
# NPCACHE reads a numpy copy under download_dir whose freshness checkpoint_id
# does not cover.
_SNAPSHOT_CHECKPOINT_FORMATS = frozenset(
    {
        LoadFormat.AUTO,
        LoadFormat.PT,
        LoadFormat.SAFETENSORS,
        LoadFormat.FASTSAFETENSORS,
        LoadFormat.INSTANTTENSOR,
        LoadFormat.MISTRAL,
    }
)


def _raw_only_settings() -> tuple[tuple[str, bool, str], ...]:
    """Snapshot-only raw-only launch settings read from runtime context and env."""
    execution = get_exec()
    moe = execution.moe
    lora = get_lora()
    return (
        (
            "enable_lora",
            bool(lora.enable_lora or lora.lora_paths),
            "LoRA is not covered by snapshot loading",
        ),
        (
            "ple_offload_embedding",
            bool(execution.offload.ple_offload_embedding),
            "PLE offload keeps the PLE table in host memory",
        ),
        (
            "enable_layernorm_sp",
            bool(get_parallel().enable_layernorm_sp),
            "layernorm sequence parallelism is not covered",
        ),
        (
            "enable_paged_experts",
            bool(moe.enable_paged_experts),
            "paged experts keep expert weights outside the model",
        ),
        (
            "kt_cpu_experts",
            moe.kt_weight_path is not None,
            "KTransformers keeps experts in host memory",
        ),
        (
            "nvfp4_phase_layout",
            envs.SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT.get(),
            "the SM120 NVFP4 phase layout is not covered",
        ),
        (
            "fuse_swiglu_interleaved",
            envs.SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED.get(),
            # Whether W13 rows get interleaved also depends on LoRA and the
            # environment, which LoadSpec does not record.
            "the MoE W13 interleave changes the layout under one LoadSpec",
        ),
    )


def snapshot_support(spec: LoadSpec) -> Optional[str]:
    """None if this load may use a snapshot, else why every rank loads raw.

    Reads launch settings from the runtime context and shares the speculative /
    elastic-EP / EPLB checks with ``arg_groups/model_path_hook.py`` through
    ``weight_cache_incompatibility``.
    """
    moe = get_exec().moe
    reason = weight_cache_incompatibility(
        speculative_algorithm=get_spec().speculative_algorithm,
        elastic_ep_backend=moe.elastic_ep_backend,
        enable_eplb=spec.enable_eplb or bool(moe.enable_eplb),
    )
    if reason is not None:
        return reason
    if spec.role == "draft":
        return "a draft loads raw: LoadSpec records the target's MoE backends"
    profile = SNAPSHOT_MODELS.get(spec.model_class)
    if profile is None:
        return f"no snapshot support record for model class {spec.model_class!r}"
    if spec.quant_method not in profile.quant_methods:
        return f"no snapshot parity record for quantization {spec.quant_method!r}"
    for _, active, raw_reason in _raw_only_settings():
        if active:
            return raw_reason
    return None


def vmm_snapshot_support(spec: LoadSpec) -> Optional[str]:
    """Restrict local VMM publications and readers to the verified layout."""
    if not current_platform.is_cuda():
        return "Local VMM snapshots require CUDA"
    if not (
        spec.pp_size == spec.dp_size == spec.attn_cp_size == spec.attn_dcp_size == 1
    ):
        return "Local VMM snapshots require TP or static EP"
    if reason := snapshot_support(spec):
        return reason
    profile = SNAPSHOT_MODELS[spec.model_class]
    if spec.dtype not in profile.vmm_dtypes:
        return f"No VMM snapshot support for {spec.model_class} with {spec.dtype}"
    return profile.check_vmm_layout(spec)


def supports_vmm_snapshot(spec: LoadSpec, load_format: str) -> bool:
    """Keep unaudited raw loaders and model layouts on named-tensor IPC."""
    return (
        LoadFormat(load_format) in _SNAPSHOT_CHECKPOINT_FORMATS
        and vmm_snapshot_support(spec) is None
    )


def require_checkpoint_loader(
    loader: BaseModelLoader, model_config: Optional[ModelConfig] = None
) -> None:
    """Allow only audited checkpoint loaders to supply a snapshot reference."""
    load_format = loader.load_config.load_format
    if (
        type(loader) is not DefaultModelLoader
        or load_format not in _SNAPSHOT_CHECKPOINT_FORMATS
    ):
        raise ValueError(
            f"Cannot publish a snapshot from {type(loader).__name__} "
            f"(load format {load_format!s}). A direct checkpoint load is required."
        )
    if model_config is not None and getattr(model_config, "modelopt_quant", None):
        raise ValueError(
            "Cannot publish a snapshot from a ModelOpt quantization load "
            f"(modelopt_quant={model_config.modelopt_quant!r}). "
            "A direct checkpoint load is required."
        )
