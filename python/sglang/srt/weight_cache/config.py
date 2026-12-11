# SPDX-License-Identifier: Apache-2.0
"""Build a LoadSpec from the model config and the runtime context, and decide
whether that load may use or publish a snapshot (the snapshot policy)."""

from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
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
from sglang.srt.runtime_context import get_exec, get_lora, get_model, get_parallel

from .protocol import compute_env_stamp, hash_quant_config, resolve_cache_quantization
from .schema import LoadSpec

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


def _model_class(model_config: ModelConfig) -> str:
    """The class get_model_architecture builds the model from.

    It can import a model's remote code; the loader does the same when it builds
    the model.
    """
    if not model_config.hf_config.architectures:
        return ""
    model_cls, _ = get_model_architecture(model_config)
    return f"{model_cls.__module__}.{model_cls.__qualname__}"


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

    return LoadSpec(
        # Model config.
        checkpoint_id=checkpoint_id,
        model_arch=architectures[0] if architectures else "",
        model_class=_model_class(model_config),
        hf_config_hash=_hf_config_hash(model_config.hf_config),
        dtype=str(model_config.dtype),
        role="draft" if model_config.is_draft_model else "target",
        draft_model_idx=draft_model_idx,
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
        enable_lora=bool(get_lora().enable_lora),
        has_lora_paths=bool(get_lora().lora_paths),
        lora_backend=str(get_lora().lora_backend) if get_lora().enable_lora else "",
        # Environment.
        **compute_env_stamp(),
        # ROCm-specific preparation.
        rocm_moe_weight_layout=rocm_moe_weight_layout,
    )


# Quantization methods a snapshot may carry. Add one only with its raw-load
# parity record (roadmap E2).
_SNAPSHOT_QUANT_METHODS = frozenset({""})  # unquantized


class SnapshotSettings(msgspec.Struct, frozen=True, kw_only=True):
    """Launch settings, beyond LoadSpec, that decide whether a load may use a
    snapshot. The engine and the owner read them with snapshot_settings()."""

    ple_offload_embedding: bool = False
    elastic_ep: bool = False
    enable_layernorm_sp: bool = False
    enable_paged_experts: bool = False
    kt_cpu_experts: bool = False
    nvfp4_phase_layout: bool = False
    fuse_swiglu_interleaved: bool = False


def snapshot_settings() -> SnapshotSettings:
    """The SnapshotSettings of the current launch, from the runtime context."""
    moe = get_exec().moe
    return SnapshotSettings(
        ple_offload_embedding=bool(get_exec().offload.ple_offload_embedding),
        elastic_ep=moe.elastic_ep_backend is not None,
        enable_layernorm_sp=bool(get_parallel().enable_layernorm_sp),
        enable_paged_experts=bool(moe.enable_paged_experts),
        kt_cpu_experts=moe.kt_weight_path is not None,
        nvfp4_phase_layout=envs.SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT.get(),
        fuse_swiglu_interleaved=envs.SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED.get(),
    )


# Settings under which no snapshot is used yet, with the reason.
_RAW_ONLY_SETTINGS = (
    ("ple_offload_embedding", "PLE offload keeps the PLE table in host memory"),
    ("elastic_ep", "elastic EP moves experts between ranks"),
    ("enable_layernorm_sp", "layernorm sequence parallelism is not covered"),
    ("enable_paged_experts", "paged experts keep expert weights outside the model"),
    ("kt_cpu_experts", "KTransformers keeps experts in host memory"),
    ("nvfp4_phase_layout", "the SM120 NVFP4 phase layout is not covered"),
    (
        "fuse_swiglu_interleaved",
        # Whether W13 rows get interleaved also depends on LoRA and the
        # environment, which LoadSpec does not record.
        "the MoE W13 interleave changes the layout under one LoadSpec",
    ),
)

# Model classes (LoadSpec.model_class) a snapshot may carry, each added with its
# support record: a model may write its weights during inference, or hold state
# that a snapshot does not carry.
_SNAPSHOT_MODEL_CLASSES: frozenset[str] = frozenset()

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

# The policy of snapshot_support and require_checkpoint_loader, published in
# every manifest: an owner and a reader under different policies refuse each
# other. Bump the revision whenever a rule changes its meaning, and list every rule.
_SNAPSHOT_POLICY = (
    "sglang-snapshot-policy",
    1,
    (
        "quant-methods:" + ",".join(sorted(_SNAPSHOT_QUANT_METHODS)),
        "model-classes:" + ",".join(sorted(_SNAPSHOT_MODEL_CLASSES)),
        "checkpoint-formats:"
        + ",".join(sorted(f.value for f in _SNAPSHOT_CHECKPOINT_FORMATS)),
        "no-draft",
        "no-eplb",
        *(f"no-{name}" for name, _ in _RAW_ONLY_SETTINGS),
    ),
)
SNAPSHOT_POLICY_DIGEST = hashlib.sha256(
    msgspec.msgpack.encode(_SNAPSHOT_POLICY)
).digest()


def snapshot_support(spec: LoadSpec, *, settings: SnapshotSettings) -> Optional[str]:
    """None if this load may use a snapshot, else why every rank loads raw."""
    if spec.model_class not in _SNAPSHOT_MODEL_CLASSES:
        return f"no snapshot support record for model class {spec.model_class!r}"
    if spec.role == "draft":
        return "a draft loads raw: LoadSpec records the target's MoE backends"
    if spec.quant_method not in _SNAPSHOT_QUANT_METHODS:
        return f"no snapshot parity record for quantization {spec.quant_method!r}"
    if spec.enable_eplb:
        return "EPLB rewrites expert weights in place"
    for name, reason in _RAW_ONLY_SETTINGS:
        if getattr(settings, name):
            return reason
    return None


def require_checkpoint_loader(loader: BaseModelLoader) -> None:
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
