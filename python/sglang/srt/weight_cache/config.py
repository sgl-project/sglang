# SPDX-License-Identifier: Apache-2.0
"""Build a LoadSpec from the model config and the runtime context."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import TYPE_CHECKING, Literal, Optional, Tuple

from sglang.srt.distributed.utils import get_pp_layer_partition
from sglang.srt.layers import dp_attention
from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import use_cutedsl_moe_swap_ab
from sglang.srt.layers.moe.utils import MoeA2ABackend, resolve_moe_runner_backend
from sglang.srt.layers.quantization import get_quantization_config
from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
from sglang.srt.layers.quantization.fp8_utils import get_fp8_gemm_runner_backend
from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend
from sglang.srt.model_loader.loader import PreshardedModelLoader
from sglang.srt.model_loader.utils import get_model_architecture
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_lora,
    get_model,
    get_parallel,
    get_spec,
)

from .protocol import compute_env_stamp, hash_quant_config, resolve_cache_quantization
from .schema import LoadSpec

if TYPE_CHECKING:
    import torch
    from transformers import PretrainedConfig

    from sglang.srt.configs.model_config import ModelConfig


def _hf_config_hash(
    hf_config: PretrainedConfig, *, is_draft_model: bool = False
) -> str:
    # Composite HF models can have their own locator on each nested config.
    def omit_local_paths(fields):
        fields.pop("_name_or_path", None)
        fields.pop("name_or_path", None)
        return fields

    fields = json.loads(
        hf_config.to_json_string(use_diff=False), object_hook=omit_local_paths
    )
    if is_draft_model:
        # reserve_rope_cache_for_long_sequences expands shared RoPE caches in
        # _ROPE_DICT after the target loads by steps * draft_tokens; include
        # them in a draft's identity so a restart with different spec decode
        # step counts never reuses a draft snapshot with a different RoPE shape.
        try:
            spec_cfg = get_spec()
        except ValueError:
            spec_cfg = None
        if spec_cfg is not None:
            steps = getattr(spec_cfg, "speculative_num_steps", None)
            draft_tokens = getattr(spec_cfg, "speculative_num_draft_tokens", None)
            if steps is not None or draft_tokens is not None:
                fields["_sglang_draft_rope_spec"] = [steps, draft_tokens]
    encoded = json.dumps(fields, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}\Z")


def resolve_hf_cached_snapshot(
    model_path: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve a Hub repo ID to its locally cached snapshot directory and
    40-character commit SHA, without making any network requests.

    ModelConfig already resolves config.json into the local Hugging Face cache
    before pre_load_check runs, so looking up config.json via
    ``try_to_load_from_cache`` yields ``.../snapshots/<40-hex>/config.json``.
    Returns ``(None, None)`` for local directories, uncached repos, or non-HF
    paths.
    """
    if not model_path or os.path.isdir(model_path):
        return None, None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None, None
    # ModelConfig reads config.json through the default HF cache even when
    # --download-dir is set; probe the default cache first so the resolved
    # commit matches the config actually parsed, falling back to cache_dir.
    candidates = (None, cache_dir) if cache_dir is not None else (None,)
    cached = None
    for candidate_dir in candidates:
        try:
            hit = try_to_load_from_cache(
                repo_id=model_path,
                filename="config.json",
                revision=revision,
                cache_dir=candidate_dir,
            )
        except Exception:
            continue
        if isinstance(hit, str) and os.path.exists(hit):
            cached = hit
            break
    if cached is None:
        return None, None
    # Do not call realpath on ``cached``: HF snapshots symlink to ../../blobs/.
    snap_dir = os.path.dirname(os.path.abspath(cached))
    commit = os.path.basename(snap_dir)
    if (
        os.path.basename(os.path.dirname(snap_dir)) == "snapshots"
        and _COMMIT_SHA_RE.match(commit)
        and os.path.isdir(snap_dir)
    ):
        return snap_dir, commit
    return None, None


def path_checkpoint_id(*, role: Literal["target", "draft"] = "target") -> str:
    """The snapshot checkpoint ID: the requested model path and revision.

    ModelConfig may swap in a base model (Kev adapters), so read the request. A
    draft reads its own path and revision, each falling back to the target's, as
    ModelConfig.from_server_args does for the draft worker. For a Hugging Face
    Hub repo whose revision is omitted or names a branch/tag, resolves the
    40-character commit SHA from the local HF cache so snapshot stores get an
    immutable identity without requiring an explicit ``--revision <sha>``.
    """
    model_cfg = get_model()
    path, revision = model_cfg.model_path, model_cfg.revision
    if role == "draft":
        path = get_spec().speculative_draft_model_path or path
        revision = get_spec().speculative_draft_model_revision or revision
    if os.path.isdir(path):
        path = os.path.realpath(path)  # one directory, however it is named
    elif not (isinstance(revision, str) and _COMMIT_SHA_RE.match(revision)):
        _, commit = resolve_hf_cached_snapshot(
            path,
            revision=revision,
            cache_dir=getattr(model_cfg, "download_dir", None),
        )
        if commit is not None:
            revision = commit
    return f"{path}@{revision}" if revision else path


def weight_files_of(path: str, revision, load_format: str) -> str:
    """A digest of the weight files ``load_format`` reads from the local
    checkpoint directory ``path`` (names, sizes, modification times), as the
    loader's own selection picks them; empty for a path that is not a local
    directory."""
    if not os.path.isdir(path):
        return ""
    from sglang.srt.configs.load_config import LoadConfig, LoadFormat
    from sglang.srt.model_loader.loader import DefaultModelLoader

    loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat(load_format)))
    try:
        _, files, _ = loader._prepare_weights(path, revision, fall_back_to_pt=True)
    except RuntimeError:  # no weight file of this format here: the load fails
        files = []
    digest = hashlib.sha256(load_format.encode())
    for name in sorted(os.path.relpath(f, path) for f in files):
        stat = os.stat(os.path.join(path, name))
        digest.update(f"\n{name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _weight_files(model_config: ModelConfig) -> str:
    """weight_files_of the checkpoint the loader reads (model_config's) with
    this process's --load-format. An engine loading over the weight cache
    stands for the disk load it replaces."""
    load_format = get_model().load_format
    load_format = str(getattr(load_format, "value", load_format)).lower()
    if load_format in ("ipc_cache", "remote_instance"):
        # A fork stands for the checkpoint load of its seed, which it cannot
        # ask before it knows what to ask for: the default format. A seed
        # started with another format has no snapshot for this fork.
        load_format = "auto"
    elif load_format == "snapshot_store":
        # A snapshot source stands for the checkpoint load it replaces: the
        # format that load reads (StoreSnapshotLoader's fallback_load_format).
        extra = get_model().model_loader_extra_config
        if isinstance(extra, str):
            extra = json.loads(extra) if extra.strip() else {}
        load_format = str((extra or {}).get("fallback_load_format", "auto")).lower()
    revision = getattr(model_config, "revision", None)
    files_digest = weight_files_of(model_config.model_path, revision, load_format)
    if files_digest:
        return files_digest
    # Hub repos have no local weight-file listing yet; still include the
    # effective load format so e.g. 'auto' and 'pt' do not collide under one SHA.
    return f"hub:{load_format}" if model_config.model_path else ""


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
        try:
            cache_dir = getattr(get_model(), "download_dir", None)
        except ValueError:
            cache_dir = None
        folder, _ = resolve_hf_cached_snapshot(
            folder,
            revision=getattr(model_config, "revision", None),
            cache_dir=cache_dir,
        )
        if not folder or not os.path.isdir(folder):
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
    if not getattr(model_config.hf_config, "architectures", None):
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
    quantization configs.
    """
    quant_method, quant_config = resolve_cache_quantization(model_config)
    architectures = model_config.hf_config.architectures
    parallel = get_parallel()
    execution = get_exec()
    pp_partition = get_pp_layer_partition(parallel.pp_size)
    # A draft built inside speculative_moe_backend_context /
    # speculative_moe_a2a_backend_context runs with those overrides, while a
    # target (or standalone draft) uses the published execution config.
    flags_moe = get_flags().moe
    if model_config.is_draft_model and flags_moe.speculative_context:
        moe_runner = (
            flags_moe.runner_backend
            if flags_moe.runner_backend is not None
            else resolve_moe_runner_backend(execution.moe.moe_runner_backend)
        )
        a2a_backend = (
            flags_moe.a2a_backend
            if flags_moe.a2a_backend is not None
            else MoeA2ABackend(execution.moe.moe_a2a_backend)
        )
    else:
        moe_runner = resolve_moe_runner_backend(execution.moe.moe_runner_backend)
        a2a_backend = MoeA2ABackend(execution.moe.moe_a2a_backend)
    swap_ab = None
    if moe_runner.is_flashinfer_cutedsl() and (
        a2a_backend.is_none() or a2a_backend.is_flashinfer()
    ):
        swap_ab = use_cutedsl_moe_swap_ab(device)

    if model_config.is_draft_model:
        enable_lora = False
    else:
        try:
            lora_bag = get_lora()
            enable_lora = (
                bool(lora_bag.enable_lora)
                if lora_bag.enable_lora is not None
                else bool(getattr(lora_bag, "lora_paths", None))
            )
        except ValueError:
            enable_lora = False

    return LoadSpec(
        # Model config.
        checkpoint_id=checkpoint_id,
        model_arch=architectures[0] if architectures else "",
        model_class=_model_class(model_config),
        hf_config_hash=_hf_config_hash(
            model_config.hf_config, is_draft_model=bool(model_config.is_draft_model)
        ),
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
        # Expert placement config: only the target carries the expert map.
        ep_num_redundant_experts=execution.moe.ep_num_redundant_experts,
        enable_eplb=execution.moe.enable_eplb,
        init_expert_location=PreshardedModelLoader._normalize_init_expert_location(
            execution.moe.init_expert_location
        ),
        expert_placement="" if model_config.is_draft_model else _expert_placement(),
        # Kernel config.
        moe_a2a_backend=a2a_backend.value,
        moe_runner_backend=moe_runner.value,
        fp4_gemm_runner_backend=get_fp4_gemm_runner_backend().value,
        fp8_gemm_runner_backend=get_fp8_gemm_runner_backend().value,
        bf16_gemm_backend=get_bf16_gemm_backend().value,
        flashinfer_cutedsl_swap_ab=swap_ab,
        enable_fp32_lm_head=execution.features.enable_fp32_lm_head,
        enable_lora=enable_lora,
        # Environment.
        **compute_env_stamp(),
    )
