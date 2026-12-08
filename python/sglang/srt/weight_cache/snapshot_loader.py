# SPDX-License-Identifier: Apache-2.0
"""Snapshot loading: the order every snapshot source follows (sgl-project/sglang#50943).

Owners and readers first call pre_load_check to identify the load, check that it
may use a snapshot, look up a snapshot, preflight any hit and vote. A reader with
a hit fetches, installs and validates it. Every prepared load votes on its
result. An owner that loaded from a checkpoint can then export and publish it
under the prepared identity.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import logging
import os
import time
import uuid
import weakref
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, Union

import msgspec
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadFormat, LoadGroup
from sglang.srt.environ import envs
from sglang.srt.model_loader.loader import (
    BaseModelLoader,
    _get_quantization_config,
    _initialize_model,
    get_model_loader,
    require_checkpoint_loader,
)
from sglang.srt.model_loader.utils import on_model_constructed, set_default_torch_dtype
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.weight_cache import load_diff, validator
from sglang.srt.weight_cache.config import build_load_spec
from sglang.srt.weight_cache.coordinator import Ballot, vote
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import WeightTransport

if TYPE_CHECKING:
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

# An installed tensor or view can outlive the model, including on an install or
# validation failure. Keep the backing tensors and their mapping owners alive
# until the process exits.
_LOADED_SNAPSHOT_MAPPINGS: list[tuple[WeightTransport, tuple[torch.Tensor, ...]]] = []


class _PreflightDeviceGuard(TorchFunctionMode):
    """Reject explicit accelerator placement that overrides the meta default."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        device = kwargs.get("device")
        if func is torch.Tensor.to and len(args) > 1:
            target = args[1]
            if isinstance(target, (str, int, torch.device)):
                device = target
            elif isinstance(target, torch.Tensor):
                device = target.device
        if (
            getattr(func, "__name__", None) in ("cuda", "xpu", "npu")
            or isinstance(device, int)
            or (device is not None and torch.device(device).type not in ("cpu", "meta"))
        ):
            raise RuntimeError(
                "Snapshot preflight attempted to allocate accelerator memory"
            )
        return func(*args, **kwargs)


# Quantization methods a snapshot may carry. Add one only with its raw-load
# parity record (roadmap E2).
# "" is unquantized. Load-diff replays post-load shape changes (including
# per-tensor FP8 transposes) and metadata attributes generically, and LoadSpec
# hashes ModelOpt sidecar files (hf_quant_config.json).
_SNAPSHOT_QUANT_METHODS = frozenset(
    {
        "",
        "fp8",
        "modelopt",
        "modelopt_fp8",
        "modelopt_fp4",
        "modelopt_mixed",
        "mxfp4",
        "compressed-tensors",
        "compressed_tensors",
    }
)


def is_serialized_modelopt_checkpoint(model_config: Any) -> bool:
    """Whether ``model_config`` refers to an already-serialized ModelOpt
    checkpoint (not online BF16/FP8 -> NVFP4 conversion).

    Checks ``_is_already_quantized()`` and also looks for a cached
    ``hf_quant_config.json`` at the model's pinned revision so offline pinned
    Hub checkpoints work without a ``refs/main`` entry. Returns False when an
    FP8 checkpoint is explicitly converted online via ``modelopt_fp4``.
    """
    import os

    from .config import resolve_hf_cached_snapshot
    from .protocol import resolve_cache_quantization

    quant_method, quant_config = resolve_cache_quantization(model_config)
    # Online FP8 -> NVFP4 conversion: checkpoint's own config is fp8 while
    # model_config requests modelopt_fp4.
    if quant_method == "modelopt_fp4" and isinstance(quant_config, dict):
        if str(quant_config.get("quant_method", "")).lower() == "fp8":
            return False
    # Explicit --speculative-draft-model-quantization modelopt_fp4 on an
    # MTP/NextN draft model converts excluded/block-FP8 draft experts online
    # (weight_utils._resolve_explicit_draft_quant_config). Standalone drafts
    # load their own serialized checkpoint and stay serialized.
    if (
        getattr(model_config, "is_draft_model", False)
        and getattr(model_config, "is_draft_quantization_explicit", False)
        and quant_method in ("modelopt_fp4", "modelopt_mixed")
    ):
        from sglang.srt.runtime_context import get_spec

        try:
            spec_bag = get_spec()
            draft_q = spec_bag.speculative_draft_model_quantization
            spec_algo = str(getattr(spec_bag, "speculative_algorithm", "") or "").upper()
        except ValueError:
            draft_q = None
            spec_algo = ""
        if spec_algo != "STANDALONE" and (
            getattr(model_config, "quantization", None) == "modelopt_fp4"
            or draft_q == "modelopt_fp4"
        ):
            return False
    is_quantized = getattr(model_config, "_is_already_quantized", None)
    if callable(is_quantized) and is_quantized():
        return True
    # Offline pinned Hub sidecar-only export: check hf_quant_config.json at the
    # resolved revision directly.
    path = getattr(model_config, "model_path", None)
    if isinstance(path, str):
        if os.path.isdir(path):
            return os.path.isfile(os.path.join(path, "hf_quant_config.json"))
        snap_dir, _ = resolve_hf_cached_snapshot(
            path, revision=getattr(model_config, "revision", None)
        )
        if snap_dir and os.path.isfile(os.path.join(snap_dir, "hf_quant_config.json")):
            return True
    return False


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
    online_modelopt_quant: bool = False
    force_fp8_marlin: bool = False
    nondefault_mxfp4_precision: bool = False
    nondefault_nvfp4_activation: bool = False
    npu_mxfp4: bool = False
    spec_unsupported: bool = False


def snapshot_settings(model_config: Optional[ModelConfig] = None) -> SnapshotSettings:
    """The SnapshotSettings of the current launch, from the runtime context and
    the model's quantization config."""
    from sglang.srt.runtime_context import get_model

    from .draft import unsupported_reason_from_context
    from .protocol import resolve_cache_quantization

    moe = get_exec().moe
    try:
        model_bag = get_model()
        online_modelopt_quant = bool(
            getattr(model_bag, "quantize_and_serve", False)
            or getattr(model_bag, "modelopt_quant", None)
            or getattr(model_bag, "modelopt_checkpoint_restore_path", None)
            or getattr(model_bag, "modelopt_checkpoint_save_path", None)
            or getattr(model_bag, "modelopt_export_path", None)
        )
    except ValueError:
        online_modelopt_quant = False

    quant_method = ""
    if model_config is not None:
        quant_method, _ = resolve_cache_quantization(model_config)
        if quant_method in (
            "modelopt",
            "modelopt_fp8",
            "modelopt_fp4",
            "modelopt_mixed",
        ) and not is_serialized_modelopt_checkpoint(model_config):
            online_modelopt_quant = True

    mxfp4_precision = getattr(moe, "flashinfer_mxfp4_moe_precision", "default")
    nondefault_nvfp4_activation = bool(
        envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
        or envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get()
        or envs.SGLANG_FP4_IGNORED_LAYERS.get()
    )
    return SnapshotSettings(
        ple_offload_embedding=bool(get_exec().offload.ple_offload_embedding),
        elastic_ep=moe.elastic_ep_backend is not None,
        enable_layernorm_sp=bool(get_parallel().enable_layernorm_sp),
        enable_paged_experts=bool(moe.enable_paged_experts),
        kt_cpu_experts=moe.kt_weight_path is not None,
        nvfp4_phase_layout=envs.SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT.get(),
        fuse_swiglu_interleaved=envs.SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED.get(),
        online_modelopt_quant=online_modelopt_quant,
        force_fp8_marlin=bool(envs.SGLANG_FORCE_FP8_MARLIN.get()),
        nondefault_mxfp4_precision=bool(
            mxfp4_precision and str(mxfp4_precision) != "default"
        ),
        nondefault_nvfp4_activation=nondefault_nvfp4_activation,
        npu_mxfp4=bool(
            current_platform.is_npu()
            and quant_method in ("mxfp4", "compressed-tensors", "compressed_tensors")
        ),
        spec_unsupported=unsupported_reason_from_context() is not None,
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
    (
        "online_modelopt_quant",
        "online ModelOpt quantization/restore/save/export workflows are not "
        "represented in LoadSpec",
    ),
    (
        "force_fp8_marlin",
        "SGLANG_FORCE_FP8_MARLIN changes per-tensor FP8 packing outside LoadSpec",
    ),
    (
        "nondefault_mxfp4_precision",
        "--flashinfer-mxfp4-moe-precision changes MXFP4 packing outside LoadSpec",
    ),
    (
        "nondefault_nvfp4_activation",
        "NVFP4 W4A16 / per-token activation env flags change weight/scale "
        "preparation outside LoadSpec",
    ),
    (
        "npu_mxfp4",
        "NPU MXFP4 FRACTAL_NZ device layout is not reconstructed by copied snapshots",
    ),
    (
        "spec_unsupported",
        "this speculative decoding setup is not served by weight snapshots",
    ),
)

# Model classes (LoadSpec.model_class) a snapshot may carry, each added with its
# support record: a model may write its weights during inference, or hold state
# that a snapshot does not carry. Record for these: loads through the cache
# daemon as a snapshot source matched loads from the checkpoint on B200 (greedy
# tokens, torch_ipc and vmm_fd, two engine starts each), Nov 2026.
_SNAPSHOT_MODEL_CLASSES: frozenset[str] = frozenset(
    {
        "sglang.srt.models.deepseek_nextn.DeepseekV3ForCausalLMNextN",
        "sglang.srt.models.deepseek_v2.DeepseekV2ForCausalLM",
        "sglang.srt.models.deepseek_v2.DeepseekV3ForCausalLM",
        "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM",
        "sglang.srt.models.deepseek_v4_nextn.DeepseekV4ForCausalLMNextN",
        "sglang.srt.models.gemma.GemmaForCausalLM",
        "sglang.srt.models.gemma4_mm.Gemma4ForConditionalGeneration",
        "sglang.srt.models.gemma4_unified.Gemma4UnifiedForConditionalGeneration",
        "sglang.srt.models.glm4_moe.GlmMoeDsaForCausalLM",
        "sglang.srt.models.glm4_moe.GlmMoeDsaForCausalLMNextN",
        "sglang.srt.models.glm4_moe_nextn.Glm4MoeForCausalLMNextN",
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration",
        "sglang.srt.models.glm5_next_nextn.Glm5NextForConditionalGenerationNextN",
        "sglang.srt.models.gpt_oss.GptOssForCausalLM",
        "sglang.srt.models.kimi_linear.KimiLinearForCausalLM",
        "sglang.srt.models.llama.LlamaForCausalLM",
        "sglang.srt.models.llama_eagle.LlamaForCausalLMEagle",
        "sglang.srt.models.llama_eagle3.LlamaForCausalLMEagle3",
        "sglang.srt.models.mimo.MiMoForCausalLM",
        "sglang.srt.models.minimax_m2.MiniMaxM2ForCausalLM",
        "sglang.srt.models.mistral.MistralForCausalLM",
        "sglang.srt.models.mistral_eagle.MistralForCausalLMEagle",
        "sglang.srt.models.mixtral.MixtralForCausalLM",
        "sglang.srt.models.nemotron_h.NemotronHForCausalLM",
        "sglang.srt.models.qwen2.Qwen2ForCausalLM",
        "sglang.srt.models.qwen2_eagle.Qwen2ForCausalLMEagle",
        "sglang.srt.models.qwen3.Qwen3ForCausalLM",
        "sglang.srt.models.qwen3_5.Qwen3_5ForConditionalGeneration",
        "sglang.srt.models.qwen3_5.Qwen3_5MoeForConditionalGeneration",
        "sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP",
        "sglang.srt.models.qwen3_moe.Qwen3MoeForCausalLM",
        "sglang.srt.models.qwen3_moe_mtp.Qwen3MoeForCausalLMMTP",
        "sglang.srt.models.qwen3_vl_moe.Qwen3VLMoeForConditionalGeneration",
    }
)

# The policy of snapshot_support, published in every manifest: an owner and a
# reader under different policies refuse each other. Bump the revision whenever
# a rule changes its meaning, and list every rule.
_SNAPSHOT_POLICY = (
    "sglang-snapshot-policy",
    4,
    (
        "quant-methods:" + ",".join(sorted(_SNAPSHOT_QUANT_METHODS)),
        "model-classes:" + ",".join(sorted(_SNAPSHOT_MODEL_CLASSES)),
        "no-eplb",
        *(f"no-{name}" for name, _ in _RAW_ONLY_SETTINGS),
    ),
)
SNAPSHOT_POLICY_DIGEST = hashlib.sha256(
    msgspec.msgpack.encode(_SNAPSHOT_POLICY)
).digest()


# Quantization-specific raw-only guards only apply when loading a model whose
# LoadSpec.quant_method uses those knobs; unrelated env vars must not block
# unquantized/other-quant models.
_SETTING_QUANT_METHODS: dict[str, frozenset[str]] = {
    "force_fp8_marlin": frozenset(
        {
            "fp8",
            "modelopt",
            "modelopt_fp8",
            "modelopt_mixed",
            "compressed-tensors",
            "compressed_tensors",
        }
    ),
    "nondefault_mxfp4_precision": frozenset(
        {"mxfp4", "fp8", "compressed-tensors", "compressed_tensors"}
    ),
    "nondefault_nvfp4_activation": frozenset(
        {
            "modelopt",
            "modelopt_fp4",
            "modelopt_mixed",
            "fp8",
            "compressed-tensors",
            "compressed_tensors",
        }
    ),
}


def snapshot_support(spec: LoadSpec, *, settings: SnapshotSettings) -> Optional[str]:
    """None if this load may use a snapshot, else why every rank loads raw."""
    if spec.model_class not in _SNAPSHOT_MODEL_CLASSES:
        return f"no snapshot support record for model class {spec.model_class!r}"
    if spec.quant_method not in _SNAPSHOT_QUANT_METHODS:
        return f"no snapshot parity record for quantization {spec.quant_method!r}"
    if spec.enable_eplb:
        return "EPLB rewrites expert weights in place"
    for name, reason in _RAW_ONLY_SETTINGS:
        if getattr(settings, name):
            scoped = _SETTING_QUANT_METHODS.get(name)
            if scoped is None or spec.quant_method in scoped:
                return reason
    return None


class Found(NamedTuple):
    """The source has this rank's snapshot."""

    manifest: SnapshotManifest
    transport: WeightTransport


@dataclasses.dataclass(frozen=True)
class Pending:
    """The owner is still publishing; ask again after ``retry_after`` seconds."""

    retry_after: float


class WeightsOrigin(enum.Enum):
    """Where one rank's weights came from."""

    RAW = "raw"  # loaded from the checkpoint
    SNAPSHOT = "snapshot"  # every storage copied from a snapshot
    ZERO_COPY = "zero_copy"  # some storage maps memory that another process holds


def shares_weights(loader: Optional[BaseModelLoader]) -> bool:
    """Whether the weights that ``loader`` loaded or published are shared.

    Shared weights are read-only: nothing may write them in place (weight updates,
    EPLB rebalancing, releasing or restoring weight memory).
    """
    return isinstance(loader, SnapshotLoader) and loader.has_shared_weights


def write_rejection(
    loader: Optional[BaseModelLoader], op: str, *, update: bool
) -> Optional[str]:
    """Why ``op`` may not write the weights ``loader`` loaded, or None (#50943 D2).

    Shared weights refuse every in-place writer, an EPLB rebalance included. A
    model loaded from a snapshot also refuses an online weight update
    (``update``): its LoadSpec names the snapshot's weights, not the updated ones.
    """
    if isinstance(loader, SnapshotLoader) and loader.published_version is not None:
        # Whatever the sharing flag says: a version readers may still fetch from
        # this memory was not withdrawn on every rank.
        return (
            f"[weight_cache] {op} is not supported: this engine publishes snapshot "
            f"{loader.published_version} from its own memory, and the version "
            "could not be withdrawn on every rank."
        )
    if shares_weights(loader):
        return (
            f"[weight_cache] {op} is not supported: this model's weights are shared "
            "with other processes (zero-copy), so writing them in place would "
            "rewrite them for every process that maps them."
        )
    origin = (
        getattr(loader, "origin", None) if isinstance(loader, SnapshotLoader) else None
    )
    if update and origin in (WeightsOrigin.SNAPSHOT, WeightsOrigin.ZERO_COPY):
        return (
            f"[weight_cache] {op} is not supported on a model loaded from a weight "
            f"snapshot ({origin.value}): its weights must stay the snapshot's."
        )
    return None


def release_rejection(
    loader: Optional[BaseModelLoader], op: str, *, cpu_backup: bool
) -> Optional[str]:
    """Why the weights ``loader`` loaded may not be released from memory, or
    None. Weights installed from a snapshot refuse an online update, so a
    release without a host backup could not be undone."""
    origin = (
        getattr(loader, "origin", None) if isinstance(loader, SnapshotLoader) else None
    )
    if origin is WeightsOrigin.SNAPSHOT and not cpu_backup:
        return (
            f"[weight_cache] {op} of model weights is not supported without "
            "--enable-weights-cpu-backup: the weights were installed from a "
            "snapshot, which no weight update can load again."
        )
    return None


def withdraw_before_write(
    loader: Optional[BaseModelLoader],
    *,
    gather: Callable[[bool], list[bool]],
    timeout: float = 60.0,
) -> None:
    """An owner withdraws its version before it writes (#50943 D2).

    Call it on every rank before write_rejection. ``gather`` returns every
    rank's value, as a control request gathers it; it runs only on an owner that
    still publishes from its memory, which is so on every rank of a load or on
    none. If a reader still maps some rank's memory, the load stays read-only.
    """
    if not isinstance(loader, SnapshotLoader) or loader.published_version is None:
        return
    try:
        drained = loader.withdraw_published(timeout=timeout)
    except Exception:  # every rank reaches the gather
        logger.exception("Could not withdraw snapshot %s", loader.published_version)
        drained = False
    loader.settle_withdrawal(gather(drained))


def resolve_load_group(load_group: LoadGroup) -> Optional[GroupCoordinator]:
    """The ranks that vote on one load, from ``LoadConfig.load_group``.

    Pass the result to pre_load_check, and the same object to publish_snapshot.
    The default is every rank of a distributed run: each TP and PP rank, across
    nodes (EP and DP groups are subsets of those ranks and add none). A single
    process has no group (None), and an explicit None, as for collective
    loading, means each rank loads alone. A model that loads on one PP stage
    only, such as a draft, passes get_pp_stage_load_group(), taken before the
    draft's contexts change the parallel topology.
    """
    if load_group is _DEFAULT_LOAD_GROUP:
        return (
            get_parallel().world_group if torch.distributed.is_initialized() else None
        )
    return load_group


# Revision of the ballots below. It is in the agree value of the pre-load and of
# the first publish vote, so ranks of different revisions stop at that vote; a
# payload of another revision, or one that does not decode, fails every rank.
_BALLOT_REVISION = 1


def _ballot_values(ballots: list[Ballot], *types: type) -> list[list[Any]]:
    """Decode each ballot's payload as [_BALLOT_REVISION, *values of ``types``]."""
    decoded = []
    for ballot in ballots:
        value = msgspec.msgpack.decode(ballot.payload)
        if (
            not isinstance(value, list)
            or len(value) != 1 + len(types)
            or type(value[0]) is not int
            or value[0] != _BALLOT_REVISION
            or not all(type(v) is t for v, t in zip(value[1:], types))
        ):
            raise RuntimeError(f"A rank voted an unknown ballot payload: {value!r}")
        decoded.append(value[1:])
    return decoded


def _shares_marker(group: Optional[GroupCoordinator]) -> bool:
    """Whether the shards of a load share one commit marker: only a load that votes
    in a group of several ranks. A load without a group, or with a group of one,
    keeps a marker per shard, so that ranks publishing alone do not overwrite
    each other's, and a one-rank load finds its marker whichever way it votes."""
    return group is not None and group.world_size > 1


def _group_tag(spec: LoadSpec, *, shared: bool) -> str:
    """The key of a publication's commit marker (see _shares_marker)."""
    return spec.digest(include_rank=False) if shared else spec.digest()


def _vote_or_close(
    *, loader: BaseModelLoader, group: Optional[GroupCoordinator], ballot: Ballot
) -> list[Ballot]:
    try:
        return vote(group=group, ballot=ballot)
    except BaseException:
        try:
            loader.close()
        except Exception:
            logger.exception("Failed to close a rejected snapshot load")
        raise


def pre_load_check(
    *,
    loader: BaseModelLoader,
    model_config: ModelConfig,
    checkpoint_id: str,
    device_config: DeviceConfig,
    group: Optional[GroupCoordinator],
    settings: Optional[SnapshotSettings] = None,
) -> Optional[SnapshotManifest]:
    """Look up and vote, then preflight a hit and vote, before fetching or
    loading raw.

    After it returns, every rank loads the same snapshot version, with the same
    expert map, or every rank loads raw. An owner publishes under the identity built here. ``group`` is
    every rank that loads this model, and only those (resolve_load_group), the
    same on every one of them: a vote cannot repair a group the ranks disagree
    on. None is a load that each rank decides alone. A load that snapshot_support
    refuses skips the lookup and loads raw, after the source's
    _check_raw_fallback. ``settings`` defaults to snapshot_settings(), read here
    so that an error reading them reaches the vote.
    """
    manifest, error, expert_map = None, None, b""
    agree = b""
    try:
        spec = build_load_spec(
            model_config,
            checkpoint_id=checkpoint_id,
            device=device_config.device,
            draft_model_idx=loader.load_config.draft_model_idx,
        )
        if settings is None:
            settings = snapshot_settings(model_config)
        raw_only = snapshot_support(spec, settings=settings)
        if raw_only is None and isinstance(loader, SnapshotLoader):
            raw_only = loader._source_refusal(spec=spec)
        if raw_only is None:
            if isinstance(loader, SnapshotLoader):
                manifest = loader.lookup(
                    spec=spec,
                    device_config=device_config,
                    shared_marker=_shares_marker(group),
                )
            else:
                manifest = loader.lookup(spec=spec, device_config=device_config)
        else:
            loader.close()  # drop any earlier lookup: every rank loads raw
            if isinstance(loader, SnapshotLoader):
                loader._check_raw_fallback(spec=spec, device_config=device_config)
        if manifest is not None:
            from .cross_parallel import is_tier0_pure_replica_dp_eligible

            tier0_ok = (
                is_tier0_pure_replica_dp_eligible(spec)
                and manifest.source.get("tier0_content_digest")
                == spec.content_digest(include_rank=True)
            )
            if manifest.spec_digest != spec.digest() and not tier0_ok:
                raise ValueError(
                    f"Snapshot was published for LoadSpec {manifest.spec_digest}, "
                    f"expected {spec.digest()}"
                )
            if manifest.policy_digest != SNAPSHOT_POLICY_DIGEST:
                raise ValueError("Snapshot was published under another snapshot policy")
            expert_map = load_diff.owner_expert_map_digest(manifest)
        version = manifest.version if manifest is not None else None
        # Ranks that differ in ballot revision, policy or decision (a refused
        # rank next to an eligible miss would publish where its peer does not)
        # all stop.
        decision = "eligible" if raw_only is None else "raw_only"
        # What an owner in an engine does after a miss follows these: ranks that
        # differ would take different votes after the load.
        if isinstance(loader, SnapshotLoader):
            # The format by its value: a config may hold the name or the enum.
            fallback = loader.load_config.fallback_load_format
            role = (
                bool(loader._owner),
                str(getattr(fallback, "value", fallback)),
                # How a reader moves the bytes: ranks that differ would take
                # different steps (an nccl fork's admission vote).
                str(getattr(loader, "transfer_kind", "")),
            )
        else:
            role = (False, "", "")
        tier1_sources = (
            getattr(loader, "_tier1_sources", None)
            if manifest is None and isinstance(loader, SnapshotLoader)
            else None
        )
        # Vote on (enabled, sorted unique snapshot versions) rather than
        # per-node shard tags so multi-node PP reshards agree when each node
        # holds its own shard tags of the exact same published snapshot version.
        tier1_sig = (
            (True, tuple(sorted({s.version for s in tier1_sources})))
            if tier1_sources
            else (False, ())
        )
        agree = msgspec.msgpack.encode(
            (
                spec.digest(include_rank=False),
                version,
                _BALLOT_REVISION,
                SNAPSHOT_POLICY_DIGEST,
                decision,
                expert_map,
                role,
                tier1_sig,
            )
        )
    except Exception as e:  # every rank must learn it before any rank moves on
        error = repr(e)
    # Every rank agrees on the lookup before any rank builds the reader's
    # skeleton: a model's constructor may run collectives, which a rank that
    # missed would never join.
    _vote_or_close(loader=loader, group=group, ballot=Ballot(error=error, agree=agree))
    if manifest is not None and isinstance(loader, SnapshotLoader):
        try:
            loader._preflight(model_config=model_config, manifest=manifest)
        except Exception as e:
            error = repr(e)
        _vote_or_close(loader=loader, group=group, ballot=Ballot(error=error))
    if error is None and isinstance(loader, SnapshotLoader):
        loader._prepared_spec = spec
        loader._publish_rejection = raw_only  # a raw-only owner cannot publish
        loader._prepared_group = group
        loader._ready_for_load = True
    return manifest


class Exported(msgspec.Struct, frozen=True, kw_only=True):
    """What one owner rank prepared to publish; it holds no reference to the model."""

    storages: dict[str, torch.Tensor]
    shared: frozenset[str] = frozenset()  # storages that back an nn.Parameter
    digests: dict[str, str] = {}  # each storage's content digest ("blake3:<hex>")
    spec: Optional[LoadSpec] = None
    load_diff: bytes = b""
    attestation: bytes = b""
    error: Optional[str] = None  # voted on by publish_snapshot


class SnapshotLoader(BaseModelLoader):
    """Base of the loaders that can read a snapshot: cache daemon, store, peer.

    Sources implement lookup, private staging, and the shared commit marker.
    A snapshot is installed without post-processing. After a miss, load_model
    uses the configured fallback loader. An owner records construction when
    loading from a supported checkpoint format. One object serves one load.

    An engine with a draft model makes two loads, each with its own object, spec
    (LoadSpec.role) and snapshot: the target first (pre_load_check, load_model,
    and on an owner export_snapshot and publish_snapshot), then the draft. Each
    validates against its own raw load, before any wiring, and publishes on its
    own. After the draft's load the worker wires what the draft borrows as it
    does after a raw load, before graph capture: a STANDALONE draft borrows
    nothing, an EAGLE draft may take the target's LM head and a token map.
    Wiring is never published, and a wiring failure must stop the whole
    startup, not only the draft's ranks. EAGLE, EAGLE3, NEXTN (MTP), and
    STANDALONE drafts use snapshots under the same contract; other speculative
    algorithms stay on raw loads (weight_cache/draft.py).
    """

    def __init__(
        self,
        load_config: LoadConfig,
        *,
        owner: bool = False,
        max_pending_wait: float = 300.0,
    ):
        super().__init__(load_config)
        self._owner = owner
        self._max_pending_wait = max_pending_wait  # seconds lookup waits on Pending
        self._prepared_spec: Optional[LoadSpec] = None
        self._prepared_group: Optional[GroupCoordinator] = None
        self._ready_for_load = False
        self._manifest: Optional[SnapshotManifest] = None
        self._transport: Optional[WeightTransport] = None
        self._prepared_snapshot: Optional[tuple[nn.Module, Any]] = None
        self._constructed: Optional[
            tuple[weakref.ReferenceType[nn.Module], tuple[Any, Any]]
        ] = None
        self._publish_rejection: Optional[str] = None
        # Owner: what publish_snapshot committed (tag, group tag, manifest,
        # transport), until withdraw_published.
        self._published: Optional[
            tuple[str, str, SnapshotManifest, WeightTransport]
        ] = None
        self._withdrawn = False  # this rank's part of a withdrawal is done
        # Set by load_model; WeightsOrigin of this rank's weights.
        self.origin: Optional[WeightsOrigin] = None
        # Set by load_model (some rank of the load maps an owner's memory) and by
        # publish_snapshot (some owner rank shared a storage; conservative, as a
        # transport may copy). See shares_weights.
        self.has_shared_weights = False
        # Active snapshot state retained after a zero-copy vmm_fd load so
        # runtime RL hot-swap (Mode A Sleep/Wake & Mode B live remap) can
        # unmap/remap physical pages at the exact same virtual addresses.
        self._active_transport: Optional[WeightTransport] = None
        self._active_manifest: Optional[SnapshotManifest] = None
        self._active_storages: Optional[dict[str, torch.Tensor]] = None
        self._active_device_config: Optional[DeviceConfig] = None
        self._active_spec: Optional[LoadSpec] = None
        self._active_shared_marker: bool = True
        self._active_model_ref: Optional[weakref.ReferenceType[nn.Module]] = None
        self._active_constructed: Optional[Any] = None
        self._active_baseline_plain_values: dict[tuple, Any] = {}
        # Phase 3 Tier 1 cross-parallelism sources discovered during lookup()
        self._tier1_sources: Optional[list[Any]] = None

    @property
    def supports_vmm_hotswap(self) -> bool:
        """True if this loader holds an active read-only VmmFdTransport mapping."""
        from .transport import VmmFdTransport

        return (
            not self._owner
            and self.origin is WeightsOrigin.ZERO_COPY
            and isinstance(self._active_transport, VmmFdTransport)
            and self._active_manifest is not None
            and self._active_transport.pinned_layout is not None
        )

    @property
    def active_version(self) -> Optional[str]:
        return self._active_manifest.version if self._active_manifest is not None else None

    @abstractmethod
    def _find(
        self, *, tag: str, group_tag: str, device_config: DeviceConfig
    ) -> Optional[Union[Found, Pending]]:
        """Find this rank's manifest and transport under ``tag``.

        Return None if absent (every rank loads raw), Pending while the owner is
        still publishing, and raise if the source cannot serve this load (every
        rank stops; none loads raw). Return only the version selected by the
        shared commit marker under ``group_tag``. This is read-only and must
        finish within a bounded time. A source that asks another process
        checks that process's protocol version before it accepts any handle,
        and no source returns a snapshot of another SNAPSHOT_POLICY_DIGEST to a
        reader that cannot check it (a versioned handshake, or a namespace per
        policy).
        """

    def _source_refusal(self, *, spec: LoadSpec) -> Optional[str]:
        """Why this source serves no snapshot for ``spec``, so that every rank
        loads raw, or None. The same on every rank: it reads ``spec`` without
        its rank and the launch settings only."""
        return None

    def _check_raw_fallback(
        self, *, spec: LoadSpec, device_config: DeviceConfig
    ) -> None:
        """Before a refused load goes raw: raise if this source already holds this
        GPU's weights for the load, as an external daemon may; a second, raw copy
        may not fit. A source that cannot hold them has nothing to check."""

    @abstractmethod
    def _stage(self, *, tag: str, manifest: SnapshotManifest) -> None:
        """Owner: store this rank's manifest privately under tag and version."""

    @abstractmethod
    def _announce(self, *, tag: str, version: str) -> None:
        """Owner leader: atomically mark the staged version visible under the group tag."""

    @abstractmethod
    def _retract(self, *, tag: str, version: str) -> None:
        """Owner: atomically revoke this version under the group tag.

        Idempotent across ranks. A revoked version cannot be announced later.
        Any other committed version under the same tag stays visible.
        """

    @abstractmethod
    def _withdraw(self, *, tag: str, manifest: SnapshotManifest) -> None:
        """Owner: discard this rank's private staging. Idempotent."""

    def lookup(
        self,
        *,
        spec: LoadSpec,
        device_config: DeviceConfig,
        shared_marker: bool = True,
    ) -> Optional[SnapshotManifest]:
        """Find this rank's snapshot; ``shared_marker`` as from _shares_marker."""
        self.close()
        self._active_shared_marker = shared_marker
        tag, group_tag = spec.digest(), _group_tag(spec, shared=shared_marker)
        deadline = time.monotonic() + self._max_pending_wait
        while isinstance(
            found := self._find(
                tag=tag, group_tag=group_tag, device_config=device_config
            ),
            Pending,
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"The owner did not publish within {self._max_pending_wait:g} s"
                )
            time.sleep(min(found.retry_after, remaining))
        if found is not None:
            self._manifest, self._transport = found
        return self._manifest

    def load_model(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        if not self._ready_for_load:
            raise RuntimeError("Run a fresh pre_load_check before load_model")
        self._ready_for_load = False
        self.origin, self.has_shared_weights = None, False

        group = self._prepared_group
        error, model, origin = None, None, None
        try:
            if self._manifest is not None:
                model, origin = self._load_snapshot(device_config=device_config)
            elif self._tier1_sources:
                model, origin = self._load_tier1_composite(
                    model_config=model_config, device_config=device_config
                )
            else:
                model = self._load_raw(
                    model_config=model_config, device_config=device_config
                )
                origin = WeightsOrigin.RAW
        except Exception as e:
            error = repr(e)
        maps = msgspec.msgpack.encode(
            (_BALLOT_REVISION, origin is WeightsOrigin.ZERO_COPY)
        )
        ballots = _vote_or_close(
            loader=self, group=group, ballot=Ballot(error=error, payload=maps)
        )
        assert model is not None
        try:
            results = _ballot_values(ballots, bool)
        except Exception:
            self.close()  # nothing exports or publishes a load not agreed on
            raise
        self.origin = origin
        # Writers run on every rank, so one rank's mapping makes the load's shared.
        self.has_shared_weights = any(maps for (maps,) in results)
        return model

    def close(self) -> None:
        self._prepared_spec = None
        self._prepared_group = None
        self._prepared_snapshot = None
        self._ready_for_load = False
        self._constructed = None
        self._publish_rejection = None
        self._tier1_sources = None
        transport, self._transport = self._transport, None
        self._manifest = None
        if transport is not None:
            transport.close()

    def export_snapshot(self, *, model: nn.Module) -> Exported:
        """Owner: export and attest ``model``, which this loader loaded raw.

        Run pre_load_check before the raw load. Every rank exports before any
        forward pass and before the engine's post-load steps. With a transport
        that consumes the storages (vmm_fd), the caller then drops ``model``
        and the caches holding its tensors, and calls publish_snapshot.
        """
        constructed, self._constructed = self._constructed, None
        try:
            if self._prepared_spec is None:
                raise RuntimeError("Run pre_load_check before the owner's raw load")
            if self._publish_rejection is not None:
                raise ValueError(self._publish_rejection)
            if constructed is None or constructed[0]() is not model:
                raise RuntimeError(
                    "Only a model that this owner loaded directly from a checkpoint can publish"
                )
            diff_record, check_record = constructed[1]
            storages, payload = load_diff.export(
                model=model, constructed=diff_record, spec=self._prepared_spec
            )
            attest_kwargs: dict[str, Any] = dict(
                model=model,
                storages=storages,
                constructed=check_record,
            )
            if self._prepared_spec.role == "draft":
                attest_kwargs["include_expert_map"] = False
            attestation = validator.attest(**attest_kwargs)
            params = {p.untyped_storage().data_ptr() for p in model.parameters()}
            return Exported(
                storages=storages,
                digests=load_diff.exported_digests(load_diff=payload),
                shared=frozenset(
                    name
                    for name, t in storages.items()
                    if t.untyped_storage().data_ptr() in params
                ),
                spec=self._prepared_spec,
                load_diff=payload,
                attestation=attestation,
            )
        except Exception as e:  # voted on in publish_snapshot, so no rank waits
            return Exported(storages={}, error=repr(e))

    def publish_snapshot(
        self,
        *,
        exported: Exported,
        transport: WeightTransport,
        group: Optional[GroupCoordinator],
    ) -> SnapshotManifest:
        """Stage the shards and commit one shared version after all ranks are ready."""
        spec, self._prepared_spec = self._prepared_spec, None
        group_matches = group is self._prepared_group
        if spec is not None:
            group = self._prepared_group
        self._prepared_group = None
        leader = group is None or group.rank_in_group == 0
        agree = b""
        payload = b""
        tag = group_tag = ""
        storages_meta = {}
        error, source = exported.error, {}
        if error is None:
            try:
                if spec is None:
                    raise RuntimeError("Run pre_load_check before the owner's raw load")
                if not group_matches:
                    raise RuntimeError("Snapshot publication must use the load group")
                if exported.spec is not spec:
                    raise RuntimeError(
                        "The export belongs to a different prepared load"
                    )
                group_tag = _group_tag(spec, shared=_shares_marker(group))
                tag = spec.digest()
                agree = msgspec.msgpack.encode(
                    (group_tag, _BALLOT_REVISION, SNAPSHOT_POLICY_DIGEST)
                )
                payload = msgspec.msgpack.encode(
                    (
                        _BALLOT_REVISION,
                        # Whether readers read a storage of this rank's model.
                        bool(exported.shared) and transport.owner_shares,
                        # What mints the version; the leader's nonce isolates
                        # concurrent publications of identical weights.
                        hashlib.sha256(exported.attestation).digest(),
                        uuid.uuid4().bytes if leader else b"",
                        tag,
                    )
                )
                # A transport may consume these storages even if it fails partway.
                storages_meta = {
                    name: StorageMeta(
                        nbytes=t.nbytes,
                        device=t.device.type,
                        device_uuid=(
                            None
                            if t.device.type == "cpu"
                            else current_platform.get_device_uuid(t.device.index)
                        ),
                        sharing=(
                            "shared_ro"
                            if name in exported.shared and transport.owner_shares
                            else "private"
                        ),
                        digest=exported.digests.get(name),
                    )
                    for name, t in exported.storages.items()
                }
                source = transport.publish(
                    storages=exported.storages, metas=storages_meta
                )
            except Exception as e:
                error = repr(e)
        manifest = None
        commit_started = False
        try:
            ballots = vote(
                group=group, ballot=Ballot(error=error, agree=agree, payload=payload)
            )
            # Read-only on every owner rank before any version can be visible, and
            # for good, even if publication fails: readers may already map it.
            values = _ballot_values(ballots, bool, bytes, bytes, str)
            # The leader's nonce (rank 0) keeps two publications of the same
            # bytes apart, so the version must not be minted without it.
            if any(len(h) != 32 for _, h, _, _ in values) or len(values[0][2]) != 16:
                raise RuntimeError("A publish ballot has a malformed version input")
            shared = [s for s, _, _, _ in values]
            self._published_tags = len({t for _, _, _, t in values})
            self.has_shared_weights = any(shared)
            error = None
            try:
                assert spec is not None
                manifest = SnapshotManifest(
                    version=hashlib.sha256(
                        b"".join(peer.payload for peer in ballots)
                    ).hexdigest(),
                    spec_digest=tag,
                    storages=storages_meta,
                    load_diff=exported.load_diff,
                    policy_digest=SNAPSHOT_POLICY_DIGEST,
                    attestation=exported.attestation,
                    source=source,
                )
                self._stage(tag=tag, manifest=manifest)
            except Exception as e:
                error = repr(e)
            vote(group=group, ballot=Ballot(error=error))

            assert manifest is not None
            commit_started = True
            error = None
            try:
                if leader:
                    self._announce(tag=group_tag, version=manifest.version)
            except Exception as e:
                error = repr(e)
            vote(group=group, ballot=Ballot(error=error))
            if transport.owner_shares:
                # Readers read this rank's memory: withdraw before any write.
                # A publication that copied the bytes out outlives them.
                self._published = (tag, group_tag, manifest, transport)
                self._withdrawn = False
        except BaseException:
            self._discard_publication(
                transport=transport,
                tag=tag,
                manifest=manifest,
                committed_tag=group_tag if commit_started else None,
            )
            raise
        return manifest

    @property
    def publishes_raw_load(self) -> bool:
        """Owner in an engine, after load_model: whether this engine publishes
        the checkpoint load it just made. Equal on every rank of the load: it
        follows the launch settings and the decision the ranks voted on."""
        return (
            self._owner
            and self.origin is WeightsOrigin.RAW
            and self._publish_rejection is None
        )

    def skip_publication(self) -> None:
        """Owner in an engine: this load is not published. A source that
        announced a publication takes that back here."""

    def owner_transport(self, *, model: nn.Module) -> Optional[WeightTransport]:
        """Owner in an engine: the transport that publishes ``model`` after this
        engine's checkpoint load, or None for a source that engines do not
        publish to (the cache daemon publishes its own load). It must not
        raise: what can fail belongs in the transport's publish, which the
        ranks vote on."""
        return None

    @property
    def published_version(self) -> Optional[str]:
        """Owner: the version this loader published from its own memory and has
        not withdrawn."""
        return None if self._published is None else self._published[2].version

    def withdraw_published(self, *, timeout: float = 60.0) -> bool:
        """Owner: withdraw the published version, so that this rank's weights may
        be written (#50943 D2: an owner withdraws its version before it writes).

        Revokes the version, so that no new reader finds it, waits for the
        fetches in flight, and then removes it. Returns whether no reader reads
        this rank's memory any more. If one still maps it, the version stays
        revoked and the weights stay read-only. Every owner rank runs it at the
        same point, and the caller gathers the answers: the weights are
        writable only if every rank said yes (settle_withdrawal).
        """
        if self._published is None:
            return True
        tag, group_tag, manifest, transport = self._published
        self._retract(tag=group_tag, version=manifest.version)
        if not self._withdrawn:
            if not transport.drain(timeout=timeout):
                return False
            self._withdraw(tag=tag, manifest=manifest)
            transport.close()
            # Kept until every rank says the same (settle_withdrawal): a rank
            # that is done here still answers a retry.
            self._withdrawn = True
        return True

    def settle_withdrawal(self, drained: list[bool]) -> None:
        """Owner: every rank's withdraw_published answer. Only if every rank
        withdrew does the load stop publishing, and its weights stop being
        shared; until then every rank refuses writes and may try again. A load
        that publishes nothing from its memory (a reader that maps an owner's)
        has nothing to settle, and stays as it is."""
        if self._published is not None and all(drained):
            logger.info(
                "[weight_cache] Withdrew snapshot %s on every rank: this "
                "engine's weights are its own again",
                self._published[2].version[:12],
            )
            self._published = None
            self.has_shared_weights = False

    def _discard_publication(
        self,
        *,
        transport: WeightTransport,
        tag: str,
        manifest: Optional[SnapshotManifest],
        committed_tag: Optional[str],
    ) -> None:
        if manifest is not None:
            if committed_tag is not None:
                # All ranks hide the version before removing any of its data.
                try:
                    self._retract(tag=committed_tag, version=manifest.version)
                except Exception:
                    logger.exception(
                        "Could not revoke snapshot version %s", manifest.version
                    )
                    return
            try:
                self._withdraw(tag=tag, manifest=manifest)
            except Exception:
                logger.exception(
                    "Could not remove staged snapshot %s", manifest.version
                )
        try:
            transport.close()
        except Exception:
            logger.exception(
                "Could not close transport for rejected snapshot publication"
            )

    def _preflight(
        self, *, model_config: ModelConfig, manifest: SnapshotManifest
    ) -> None:
        # Formats first: on this rank an unknown attestation format stops before
        # the skeleton is built, and load_diff.preflight refuses its own before
        # fetch; the vote then stops every rank.
        validator.preflight(attestation=manifest.attestation)
        with _PreflightDeviceGuard():
            skeleton = self._build_skeleton(model_config)
            preflight_kwargs: dict[str, Any] = dict(
                skeleton=skeleton, manifest=manifest
            )
            if getattr(model_config, "is_draft_model", False):
                preflight_kwargs["include_expert_map"] = False
            load_diff.preflight(**preflight_kwargs)
            constructed = validator.record_construction(skeleton)
        self._prepared_snapshot = (skeleton, constructed)

    def _load_snapshot(
        self, *, device_config: DeviceConfig
    ) -> tuple[nn.Module, WeightsOrigin]:
        manifest, transport = self._manifest, self._transport
        prepared, self._prepared_snapshot = self._prepared_snapshot, None
        if manifest is None or transport is None or prepared is None:
            raise RuntimeError("A snapshot load requires a fresh pre_load_check")
        skeleton, constructed = prepared
        storages = transport.fetch(manifest=manifest, device=device_config.device)
        self._transport = None
        if transport.zero_copy:
            # Mapped memory and what maps it: pinned for the process lifetime.
            _LOADED_SNAPSHOT_MAPPINGS.append((transport, tuple(storages.values())))
        else:
            transport.close()  # this process owns its copies; views keep them
        origin = (
            WeightsOrigin.ZERO_COPY if transport.zero_copy else WeightsOrigin.SNAPSHOT
        )
        baseline_plain_values: dict[tuple, Any] = {}
        from .transport import VmmFdTransport

        if transport.zero_copy and isinstance(transport, VmmFdTransport):
            from .hotswap import capture_baseline_plain_values

            baseline_plain_values = capture_baseline_plain_values(skeleton, manifest)
        install_kwargs: dict[str, Any] = dict(
            skeleton=skeleton, manifest=manifest, storages=storages
        )
        if self._prepared_spec is not None and self._prepared_spec.role == "draft":
            install_kwargs["include_expert_map"] = False
        model = load_diff.install(**install_kwargs).eval()
        validate_kwargs: dict[str, Any] = dict(
            model=model,
            storages=storages,
            attestation=manifest.attestation,
            constructed=constructed,
        )
        if self._prepared_spec is not None and self._prepared_spec.role == "draft":
            validate_kwargs["include_expert_map"] = False
        validator.validate(**validate_kwargs)
        if transport.zero_copy:
            self._active_transport = transport
            self._active_manifest = manifest
            self._active_storages = storages
            self._active_device_config = device_config
            self._active_spec = self._prepared_spec
            self._active_model_ref = weakref.ref(model)
            self._active_constructed = constructed
            self._active_baseline_plain_values = baseline_plain_values
        return model, origin

    def _load_tier1_composite(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> tuple[nn.Module, WeightsOrigin]:
        """Online Phase 3 Tier 1 (+ Tier 3 selective safetensors) assembly.

        Reuses matched weights (100% on PP resharding, ~90-95% on MoE EP/TP
        P<->D role switch) directly from same-node weight cache daemon VMM
        allocations (local HBM or peer GPU via NVLink), fills only missed
        components via Tier 3 selective safetensors reads, and immediately
        releases source VMM leases.
        """
        from sglang.srt.model_loader.loader import DefaultModelLoader

        from .cross_parallel import (
            assemble_composite_model,
            expand_component_misses_to_ckpt_keys,
            plan_composite_assembly,
            plan_safetensors_selective_load,
            selective_safetensors_weight_iterator,
        )

        sources, self._tier1_sources = list(self._tier1_sources or ()), None
        spec = self._prepared_spec
        if not sources or spec is None:
            raise RuntimeError("Tier 1 composite load requires discovered sources")

        t0 = time.monotonic()
        target_device = torch.device(device_config.device)
        quant_config = _get_quantization_config(model_config, self.load_config)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                target_model = _initialize_model(
                    model_config, self.load_config, quant_config
                )

        expert_rows = None
        try:
            from sglang.srt.eplb.expert_location import (
                get_global_expert_location_metadata,
            )

            el_meta = get_global_expert_location_metadata()
            if el_meta is not None and getattr(
                el_meta, "physical_to_logical_map", None
            ) is not None:
                expert_rows = el_meta.physical_to_logical_map.tolist()
        except Exception:
            expert_rows = None

        plan = plan_composite_assembly(
            target_spec=spec,
            target_model=target_model,
            available_manifests=[s.composite_manifest for s in sources],
            target_expert_rows=expert_rows,
        )

        raw_config = dataclasses.replace(
            self.load_config,
            load_format=self.load_config.fallback_load_format,
            fallback_load_format=LoadFormat.AUTO,
        )
        raw_loader = DefaultModelLoader(raw_config)

        if plan.hit_bytes == 0:
            logger.info(
                "[weight_cache] Tier 1 found 0 reusable bytes across %d daemon(s); "
                "falling back to raw disk load",
                len(sources),
            )
            with set_default_torch_dtype(model_config.dtype):
                DefaultModelLoader.load_weights_and_postprocess(
                    target_model,
                    raw_loader._get_all_weights(model_config, target_model),
                    target_device,
                )
            # Keep WeightsOrigin.SNAPSHOT uniform across all ranks in the load
            # group (this rank still owns private copies, never shared_ro).
            return target_model.eval(), WeightsOrigin.SNAPSHOT

        sources_by_id = {s.socket_path: s for s in sources}
        needed_ids = sorted({h.source_id for h in plan.hits})
        opened_transports: list[WeightTransport] = []
        source_storages: dict[str, dict[str, torch.Tensor]] = {}
        hit_param_paths: set[str] = set()
        for hit in plan.hits:
            for tdesc in hit.record.tensors:
                hit_param_paths.add(tdesc.global_path)
        full_disk_fallback_used = False
        unwinding = False
        try:
            try:
                for sid in needed_ids:
                    src = sources_by_id[sid]
                    tr = self.open_tier1_transport(src)
                    opened_transports.append(tr)
                    source_storages[sid] = tr.fetch_raw_ro(
                        manifest=src.snapshot_manifest
                    )
            except Exception as exc:
                if self.load_config.weight_cache_mode == "client":
                    logger.warning(
                        "[weight_cache] Tier 1 peer fetch failed (%s); "
                        "falling back to raw disk load",
                        exc,
                    )
                    with set_default_torch_dtype(model_config.dtype):
                        DefaultModelLoader.load_weights_and_postprocess(
                            target_model,
                            raw_loader._get_all_weights(model_config, target_model),
                            target_device,
                        )
                    if target_device.type == "cuda":
                        torch.cuda.synchronize(target_device)
                    return target_model.eval(), WeightsOrigin.SNAPSHOT
                raise

            def _read_storage(source_id: str, storage_name: str) -> torch.Tensor:
                return source_storages[source_id][storage_name]

            def _fill_tier3_misses(misses) -> None:
                nonlocal full_disk_fallback_used
                req_keys, _ = expand_component_misses_to_ckpt_keys(
                    misses,
                    packed_modules_mapping=getattr(
                        target_model, "packed_modules_mapping", None
                    ),
                )
                ckpt_dir = getattr(model_config, "model_path", None)
                sel_plan = None
                if ckpt_dir and os.path.isdir(ckpt_dir):
                    try:
                        sel_plan = plan_safetensors_selective_load(
                            checkpoint_dir=ckpt_dir,
                            requested_keys=req_keys,
                            component_misses=misses,
                            strict=True,
                        )
                    except (FileNotFoundError, ValueError):
                        sel_plan = None
                with set_default_torch_dtype(model_config.dtype):
                    if sel_plan is not None and sel_plan.selected_keys:
                        DefaultModelLoader.load_weights_only(
                            target_model,
                            selective_safetensors_weight_iterator(sel_plan),
                            target_device,
                        )
                    else:
                        full_disk_fallback_used = True
                        DefaultModelLoader.load_weights_only(
                            target_model,
                            raw_loader._get_all_weights(model_config, target_model),
                            target_device,
                        )

            stats = assemble_composite_model(
                target_model=target_model,
                plan=plan,
                read_storage_fn=_read_storage,
                tier3_misses_fn=_fill_tier3_misses,
                run_post_load=False,
            )
            # Mark already-postprocessed Tier 1 hit modules so idempotent
            # postprocessing initializes non-mutating runtime metadata (e.g.
            # FlashInfer CUTLASS _cutlass_swiglu_params) WITHOUT double-permuting
            # weights already shuffled by the daemon (AITER MoE / DeepSeek-V4 C4 APE).
            if not full_disk_fallback_used:
                missed_paths = set(plan.missed_param_paths)
                for mod_name, mod in target_model.named_modules():
                    prefix = f"{mod_name}." if mod_name else ""
                    mod_params = [
                        f"{prefix}{pn}"
                        for pn, _ in mod.named_parameters(recurse=False)
                    ]
                    if mod_params and all(
                        p in hit_param_paths and p not in missed_paths
                        for p in mod_params
                    ):
                        if hasattr(mod, "_skip_aiter_moe_shuffle"):
                            mod._skip_aiter_moe_shuffle = True
                        if hasattr(mod, "ape_converted"):
                            mod.ape_converted = True
            with set_default_torch_dtype(model_config.dtype):
                DefaultModelLoader.postprocess_weights(target_model, target_device)
            if callable(getattr(target_model, "post_load_weights", None)):
                target_model.post_load_weights()
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
        except BaseException:
            unwinding = True
            raise
        finally:
            if unwinding and target_device.type == "cuda":
                try:
                    torch.cuda.synchronize(target_device)
                except Exception:
                    pass
            source_storages.clear()
            for tr in opened_transports:
                try:
                    tr.close()
                except Exception:
                    logger.exception("Failed to close Tier 1 source transport")

        elapsed_s = time.monotonic() - t0
        total_comps = stats["hit_components"] + stats["miss_components"]
        logger.info(
            "[weight_cache] Tier 1 cross-parallel assembly complete: "
            "reuse=%.1f%% (%d/%d components, %.2f/%.2f GiB from %d daemon(s)), "
            "tier3_miss=%.2f GiB in %.2fs",
            stats["reuse_ratio"] * 100.0,
            stats["hit_components"],
            total_comps,
            stats["hit_bytes"] / (1 << 30),
            plan.total_bytes / (1 << 30),
            len(needed_ids),
            stats["miss_bytes"] / (1 << 30),
            elapsed_s,
        )
        return target_model.eval(), WeightsOrigin.SNAPSHOT

    def _build_skeleton(self, model_config: ModelConfig) -> nn.Module:
        quant_config = _get_quantization_config(model_config, self.load_config)
        with set_default_torch_dtype(model_config.dtype), torch.device("meta"):
            return _initialize_model(model_config, self.load_config, quant_config)

    def _load_raw(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        self._constructed = None
        raw_config = dataclasses.replace(
            self.load_config,
            load_format=self.load_config.fallback_load_format,
            fallback_load_format=LoadFormat.AUTO,
        )
        loader = get_model_loader(raw_config, model_config)
        if isinstance(loader, SnapshotLoader):
            raise ValueError(f"{raw_config.load_format} is not a raw load format")
        if self._owner and self._publish_rejection is None:
            try:
                require_checkpoint_loader(loader, model_config=model_config)
            except ValueError as e:
                self._publish_rejection = str(e)
        if not self._owner or self._publish_rejection is not None:
            return loader.load_model(
                model_config=model_config, device_config=device_config
            ).eval()
        # Pin a Hub model's raw download to the exact 40-char commit SHA voted
        # into LoadSpec.checkpoint_id so a moving branch cannot fetch a newer
        # commit after the lookup vote and publish it under the old SHA.
        pinned_sha = None
        orig_revision = getattr(model_config, "revision", None)
        if self._prepared_spec is not None and "@" in self._prepared_spec.checkpoint_id:
            _, candidate = self._prepared_spec.checkpoint_id.rsplit("@", 1)
            if (
                len(candidate) == 40
                and all(c in "0123456789abcdef" for c in candidate)
                and orig_revision != candidate
                and hasattr(model_config, "revision")
            ):
                pinned_sha = candidate
        records = {}

        def record(model: nn.Module) -> None:
            # A failure here is the publication's, not the load's: export finds
            # no record of the model and the ranks agree not to publish.
            try:
                records[id(model)] = (
                    weakref.ref(model),
                    self._record_construction(model),
                )
            except Exception:
                logger.warning(
                    "Could not record the model as built; this load will not "
                    "be published",
                    exc_info=True,
                )

        if pinned_sha is not None:
            model_config.revision = pinned_sha
        try:
            with on_model_constructed(record):
                model = loader.load_model(
                    model_config=model_config, device_config=device_config
                ).eval()
        finally:
            if pinned_sha is not None:
                model_config.revision = orig_revision
        self._constructed = records.get(id(model))
        return model

    @staticmethod
    def _record_construction(model: nn.Module) -> tuple[Any, Any]:
        return (
            load_diff.record_construction(model),
            validator.record_construction(model),
        )
