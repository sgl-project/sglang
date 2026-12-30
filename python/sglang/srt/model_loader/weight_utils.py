# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/weight_utils.py

"""Utilities for downloading and initializing model weights."""

import collections
import concurrent.futures
import contextlib
import fnmatch
import glob
import hashlib
import itertools
import json
import logging
import math
import os
import queue
import re
import struct
import tempfile
import threading
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

import filelock
import huggingface_hub.constants
import numpy as np
import safetensors.torch
import torch
from huggingface_hub import (
    HfFileSystem,
    hf_hub_download,
    snapshot_download,
    try_to_load_from_cache,
)
from huggingface_hub.errors import HfHubHTTPError
from pydantic import BaseModel, ConfigDict, ValidationInfo, model_validator
from tqdm.auto import tqdm

from sglang.srt.beam_search.trie_config import TRIE_OUTPUT_HEAD_FILENAME
from sglang.srt.configs.load_config import (
    _DEFAULT_LOAD_GROUP,
    LoadConfig,
    LoadFormat,
    LoadGroup,
)
from sglang.srt.configs.model_config import (
    REQUANTIZATION_METHODS,
    ModelConfig,
    is_qwen3_5_mtp_draft,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import QuantizationConfig, get_quantization_config
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp8Config,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.model_loader.checkpoint_quantization import (
    resolve_checkpoint_quant_spec,
)
from sglang.srt.model_loader.ci_weight_validation import (
    _raise_if_read_only_cache,
    ci_download_with_validation_and_retry,
    ci_validate_and_cleanup_local_snapshot,
)
from sglang.srt.model_loader.utils import _is_moe_model
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils import (
    BAR_FORMAT,
    find_local_repo_dir,
    is_cpu,
    is_cuda_alike,
    is_hip,
    is_xpu,
    log_info_on_rank0,
    print_warning_once,
)

try:
    from fastsafetensors import SafeTensorsFileLoader, SingleGroup
except ImportError:
    SafeTensorsFileLoader = SingleGroup = None

logger = logging.getLogger(__name__)

RUNAI_STREAMER_TENSOR_ATTR = "_sglang_runai_streamer_tensor"


# Matches routed-expert weight keys in both HF-style layouts
# (``...mlp.experts.<N>.{gate,up,down}_proj.weight``) and DeepSeek V4
# layouts (``...ffn.experts.<N>.w{1,2,3}.weight``). ``shared_experts`` is
# excluded because the index segment requires a digit after ``.experts.``.
_ROUTED_EXPERT_KEY_RE = re.compile(
    r"\.experts\.\d+\.(?:w[123]|down_proj|up_proj|gate_proj)\.weight$"
)


def probe_routed_expert_weight_dtype(model_path: str) -> Optional[str]:
    """Return the safetensors dtype string (e.g. ``F8_E4M3``, ``U8``) of one
    routed-expert weight tensor, or ``None`` if the checkpoint is remote or has
    no matching key. Reads only the safetensors header of the relevant shard.
    """
    if not os.path.isdir(model_path):
        return None

    index_file = os.path.join(model_path, "model.safetensors.index.json")
    target_key = None
    target_shard_path = None

    if os.path.exists(index_file):
        with open(index_file) as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {}) or {}
        for k, shard in weight_map.items():
            if _ROUTED_EXPERT_KEY_RE.search(k):
                target_key = k
                target_shard_path = os.path.join(model_path, shard)
                break
        if target_key is None:
            return None
    else:
        shards = sorted(Path(model_path).glob("*.safetensors"))
        if not shards:
            return None
        target_shard_path = str(shards[0])

    with open(target_shard_path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))

    if target_key is not None:
        meta = header.get(target_key)
        return meta.get("dtype") if meta else None

    for k, meta in header.items():
        if k == "__metadata__" or not isinstance(meta, dict):
            continue
        if _ROUTED_EXPERT_KEY_RE.search(k):
            return meta.get("dtype")
    return None


# Block size for sequential checkpoint prefetch reads (page cache warming).
_PREFETCH_BLOCK_SIZE = None
_PREFETCH_STOP_TIMEOUT_SECONDS = 60.0
CAPTURE_SAFE_WEIGHT_SENTINEL = 1e-3


def _get_prefetch_block_size() -> int:
    global _PREFETCH_BLOCK_SIZE
    if _PREFETCH_BLOCK_SIZE is None:
        from sglang.srt.environ import envs

        _PREFETCH_BLOCK_SIZE = envs.SGLANG_PREFETCH_BLOCK_SIZE_MB.get() * 1024 * 1024
    return _PREFETCH_BLOCK_SIZE


# use system-level temp directory for file locks, so that multiple users
# can share the same lock without error.
# lock files in the temp directory will be automatically deleted when the
# system reboots, so users will not complain about annoying lock files
temp_dir = tempfile.gettempdir()


def get_lock(
    model_name_or_path: str, cache_dir: Optional[str] = None, suffix: str = ""
):
    if cache_dir is not None:
        _raise_if_read_only_cache(
            "an explicit download directory would place a lock in the model cache"
        )
    lock_dir = cache_dir or temp_dir
    os.makedirs(os.path.dirname(lock_dir), exist_ok=True)
    model_name = model_name_or_path.replace("/", "-")
    hash_name = hashlib.sha256(model_name.encode()).hexdigest()
    # add hash to avoid conflict with old users' lock files
    lock_file_name = hash_name + model_name + suffix + ".lock"
    # mode 0o666 is required for the filelock to be shared across users
    lock = filelock.FileLock(os.path.join(lock_dir, lock_file_name), mode=0o666)
    return lock


def replace_prefix(key: str, prefix_mapping: dict[str, str]) -> str:
    for prefix, new_prefix in prefix_mapping.items():
        if key.startswith(prefix):
            key = key.replace(prefix, new_prefix, 1)
    return key


def replace_substrings(key: str, substring_mapping: dict[str, str]) -> str:
    for substr, new_substr in substring_mapping.items():
        if substr in key:
            key = key.replace(substr, new_substr)
    return key


class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def _resolve_explicit_draft_quant_config(
    model_config: ModelConfig,
    quant_config: QuantizationConfig,
) -> QuantizationConfig:
    if not (
        model_config.is_draft_model and model_config.is_draft_quantization_explicit
    ):
        return quant_config

    if model_config.quantization == "modelopt_fp4" and (
        isinstance(quant_config, ModelOptFp4Config)
        and quant_config.is_checkpoint_nvfp4_serialized
        and quant_config.is_layer_excluded("mtp.layers.0.mlp.experts")
    ):
        return ModelOptFp4Config.for_online_weight_quantization(
            quant_config.packed_modules_mapping
        )

    # MIXED_PRECISION exports can ship block-FP8 MTP experts; they resolve to
    # modelopt_mixed, so read the requested draft quantization from the spec args.
    if (
        isinstance(quant_config, ModelOptMixedPrecisionConfig)
        and get_spec().speculative_draft_model_quantization == "modelopt_fp4"
    ):
        quant_config.convert_block_fp8_experts_to_nvfp4()

    return quant_config


def _quark_draft_online_quant_config(
    model_config: ModelConfig, hf_quant_config: dict
) -> Optional[QuantizationConfig]:
    """Explicit ``--speculative-draft-model-quantization quark_mxfp4`` on a Quark
    checkpoint whose MTP/NextN draft experts were exported in bf16 (listed under
    ``exclude``): quantize the draft's routed experts online to MXFP4 instead of
    running them through the bf16 MoE path. Only the draft model is affected; the
    target model keeps its serialized Quark scheme."""
    if not (
        model_config.is_draft_model
        and model_config.is_draft_quantization_explicit
        and model_config.quantization == "quark_mxfp4"
        and hf_quant_config.get("quant_method") == "quark"
        # ROCm + Qwen3.5 MTP draft only (validated combination); anything else is
        # left exactly as before.
        and is_hip()
        and is_qwen3_5_mtp_draft(model_config.hf_config)
    ):
        return None
    excluded = hf_quant_config.get("exclude") or []
    if not any(str(name).startswith("mtp.layers.0.mlp.experts") for name in excluded):
        return None
    from sglang.srt.layers.quantization.quark.quark import QuarkConfig

    logger.info(
        "Draft MTP experts are unquantized in the Quark checkpoint; "
        "quantizing them online to MXFP4 (quark_mxfp4) for the draft model."
    )
    return QuarkConfig(online_scheme="quark_mxfp4", hf_config=model_config.hf_config)


def _read_safetensors_header_keys(path: str) -> Set[str]:
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            return set()
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len <= 0 or header_len > 100 * 1024 * 1024:
            return set()
        header = json.loads(f.read(header_len))
    return {k for k in header if k != "__metadata__"}


def inspect_safetensors_tensor_names(
    model_path: str,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    local_folder: Optional[str] = None,
) -> Optional[Set[str]]:
    """Return tensor names listed in a safetensors checkpoint without loading weights."""
    if not model_path or model_path == "dummy":
        return None

    try:
        candidate_dirs = []
        if os.path.isdir(model_path):
            candidate_dirs.append(model_path)
        if (
            local_folder
            and os.path.isdir(local_folder)
            and local_folder not in candidate_dirs
        ):
            candidate_dirs.append(local_folder)

        for folder in candidate_dirs:
            index_path = os.path.join(folder, "model.safetensors.index.json")
            if not os.path.isfile(index_path):
                index_files = sorted(
                    glob.glob(os.path.join(folder, "*.safetensors.index.json"))
                )
                index_path = index_files[0] if index_files else ""
            if index_path and os.path.isfile(index_path):
                with open(index_path) as f:
                    weight_map = json.load(f).get("weight_map") or {}
                if weight_map:
                    return set(weight_map.keys())

        if os.path.isdir(model_path):
            shards = sorted(Path(model_path).glob("*.safetensors"))
            if shards:
                tensor_names: Set[str] = set()
                for shard in shards:
                    tensor_names.update(_read_safetensors_header_keys(str(shard)))
                return tensor_names or None
            return None

        cached_index = try_to_load_from_cache(
            repo_id=model_path,
            filename="model.safetensors.index.json",
            revision=revision,
            cache_dir=cache_dir,
        )
        if isinstance(cached_index, str) and os.path.isfile(cached_index):
            with open(cached_index) as f:
                weight_map = json.load(f).get("weight_map") or {}
            if weight_map:
                return set(weight_map.keys())

        cached_single = try_to_load_from_cache(
            repo_id=model_path,
            filename="model.safetensors",
            revision=revision,
            cache_dir=cache_dir,
        )
        if isinstance(cached_single, str) and os.path.isfile(cached_single):
            tensor_names = _read_safetensors_header_keys(cached_single)
            if tensor_names:
                return tensor_names

        if local_files_only:
            return None

        try:
            with get_lock(model_path, cache_dir):
                index_file = hf_hub_download(
                    repo_id=model_path,
                    filename="model.safetensors.index.json",
                    revision=revision,
                    cache_dir=cache_dir,
                )
            with open(index_file) as f:
                weight_map = json.load(f).get("weight_map") or {}
            if weight_map:
                return set(weight_map.keys())
        except Exception:
            pass

        fs = HfFileSystem()
        remote_path = f"{model_path}/model.safetensors"
        open_kwargs = {"revision": revision} if revision is not None else {}
        if fs.exists(remote_path, **open_kwargs):
            with fs.open(remote_path, "rb", **open_kwargs) as f:
                header_len_bytes = f.read(8)
                if len(header_len_bytes) == 8:
                    (header_len,) = struct.unpack("<Q", header_len_bytes)
                    if 0 < header_len <= 100 * 1024 * 1024:
                        header = json.loads(f.read(header_len))
                        tensor_names = {k for k in header if k != "__metadata__"}
                        return tensor_names or None
    except Exception as e:
        logger.debug(
            "Failed to inspect safetensors tensor names for %s: %s",
            model_path,
            e,
        )
    return None


def _maybe_attach_checkpoint_tensor_names(
    quant_config: Optional[QuantizationConfig],
    model_config: ModelConfig,
    load_config: LoadConfig,
    local_folder: Optional[str] = None,
) -> None:
    if (
        quant_config is None
        or not hasattr(quant_config, "set_checkpoint_tensor_names")
        or not getattr(quant_config, "uses_checkpoint_tensor_manifest", True)
    ):
        return
    local_files_only = (
        huggingface_hub.constants.HF_HUB_OFFLINE
        or load_config.load_format == LoadFormat.DUMMY
    )
    tensor_names = inspect_safetensors_tensor_names(
        model_config.model_path,
        revision=model_config.revision,
        cache_dir=load_config.download_dir,
        local_files_only=local_files_only,
        local_folder=local_folder,
    )
    if tensor_names is not None:
        quant_config.set_checkpoint_tensor_names(tensor_names)


def _modelopt_quant_section(config: dict) -> dict:
    """Return ModelOpt quant settings from nested or flat ``hf_quant_config.json``.

    Nested LLM format::

        {"quantization": {"quant_algo": "FP8", "exclude_modules": [...]}}

    Flat format (``config.json`` ``quantization_config`` / Cosmos3-style exports)::

        {"quant_algo": "FP8", "ignore": [...], "quant_method": "modelopt", ...}
    """
    quantization = config.get("quantization")
    if isinstance(quantization, dict):
        return quantization
    return config


def get_quant_config(
    model_config: ModelConfig,
    load_config: LoadConfig,
    packed_modules_mapping: Dict[str, List[str]],
    remap_prefix: Dict[str, str] | None = None,
) -> QuantizationConfig:
    quant_config = _get_quant_config(
        model_config, load_config, packed_modules_mapping, remap_prefix
    )
    if getattr(quant_config, "is_nvfp4_online", False):
        quant_config.set_quantize_dense_linears(
            not _is_moe_model(model_config, model_config.hf_config.architectures)
        )
    return quant_config


def _get_quant_config(
    model_config: ModelConfig,
    load_config: LoadConfig,
    packed_modules_mapping: Dict[str, List[str]],
    remap_prefix: Dict[str, str] | None = None,
) -> QuantizationConfig:
    quant_cls = get_quantization_config(model_config.quantization)

    # GGUF doesn't have config file
    if model_config.quantization == "gguf":
        return quant_cls.from_config({})

    checkpoint_quant_spec = resolve_checkpoint_quant_spec(model_config.hf_config)
    hf_quant_config = (
        checkpoint_quant_spec.config if checkpoint_quant_spec is not None else None
    )
    if hf_quant_config is not None:
        # ModelOpt can put the layer map or KV-cache settings in the sidecar.
        modelopt_mixed_config_incomplete = (
            model_config.quantization == "modelopt_mixed"
            and (
                "quantized_layers" not in hf_quant_config
                or (
                    "kv_cache_quant_algo" not in hf_quant_config
                    and "kv_cache_scheme" not in hf_quant_config
                )
            )
        )
        # Backend-only ModelSlim metadata has its per-layer descriptions in
        # quant_model_description.json rather than config.json.
        modelslim_config_incomplete = model_config.quantization == "modelslim" and not (
            hf_quant_config.keys() - {"quant_method"}
        )
        if not (modelopt_mixed_config_incomplete or modelslim_config_incomplete):
            hf_quant_config["packed_modules_mapping"] = packed_modules_mapping
            hf_quant_config["hf_config"] = model_config.hf_config

            # This is only used by quantization methods that support requantization (e.g. from nvfp4/fp8 to mxfp4).
            if model_config.quantization in REQUANTIZATION_METHODS:
                hf_quant_config["requantization_method"] = model_config.quantization
            draft_online = _quark_draft_online_quant_config(
                model_config, hf_quant_config
            )
            if draft_online is not None:
                return draft_online
            quant_config = _resolve_explicit_draft_quant_config(
                model_config, quant_cls.from_config(hf_quant_config)
            )
            _maybe_attach_checkpoint_tensor_names(
                quant_config, model_config, load_config
            )
            return quant_config

    # In case of bitsandbytes/QLoRA, get quant config from the adapter model.
    if model_config.quantization == "bitsandbytes":
        if (
            not load_config.model_loader_extra_config
            or "qlora_adapter_name_or_path" not in load_config.model_loader_extra_config
        ):
            return quant_cls.from_config({"adapter_name_or_path": ""})
        model_name_or_path = load_config.model_loader_extra_config[
            "qlora_adapter_name_or_path"
        ]
    else:
        model_name_or_path = model_config.model_path

    is_local = os.path.isdir(model_name_or_path)
    if not is_local:
        # Download the config files.
        with get_lock(model_name_or_path, load_config.download_dir):
            hf_folder = snapshot_download(
                model_name_or_path,
                revision=model_config.revision,
                allow_patterns="*.json",
                cache_dir=load_config.download_dir,
                local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
                tqdm_class=DisabledTqdm,
            )
    else:
        hf_folder = model_name_or_path

    possible_config_filenames = quant_cls.get_config_filenames()

    # If the quantization config is not found, use the default config.
    # TODO: standardize the handling of online quantization with custom handlenames (mxfp8, quark_mxfp4, etc.)
    if not possible_config_filenames:
        if model_config.quantization == "mxfp8":
            if not issubclass(quant_cls, Fp8Config):
                quant_cls = Fp8Config
            return quant_cls(use_mxfp8=True, is_checkpoint_fp8_serialized=False)
        if model_config.quantization == "quark_mxfp4":
            # Some ModelOpt NVFP4 checkpoints store quant metadata only in
            # hf_quant_config.json; others duplicate it in config.json. Read
            # hf_quant_config.json first when present and FP4-typed.
            modelopt_quant_path = os.path.join(hf_folder, "hf_quant_config.json")
            if os.path.isfile(modelopt_quant_path):
                with open(modelopt_quant_path) as f:
                    raw_quant_config = json.load(f)
                source_quant = raw_quant_config.get("quantization", raw_quant_config)
                if "FP4" in (source_quant.get("quant_algo") or "").upper():
                    flat_quant_config = dict(source_quant)
                    flat_quant_config["quant_method"] = (
                        raw_quant_config.get("producer", {}).get("name") or "modelopt"
                    )
                    flat_quant_config["requantization_method"] = (
                        model_config.quantization
                    )
                    flat_quant_config["packed_modules_mapping"] = packed_modules_mapping
                    flat_quant_config["hf_config"] = model_config.hf_config
                    return quant_cls.from_config(flat_quant_config)
            return quant_cls(
                online_scheme=model_config.quantization,
                hf_config=model_config.hf_config,
            )
        if model_config.quantization == "nvfp4_online":
            return quant_cls(packed_modules_mapping=packed_modules_mapping)
        return quant_cls()

    config_files = glob.glob(os.path.join(glob.escape(hf_folder), "*.json"))

    quant_config_files = [
        f for f in config_files if any(f.endswith(x) for x in possible_config_filenames)
    ]
    if len(quant_config_files) == 0:
        if (
            model_config.quantization == "modelopt_mixed"
            and hf_quant_config is not None
            and hf_quant_config.get("quantized_layers")
        ):
            # An inline-only export may leave the KV cache unquantized.
            hf_quant_config["packed_modules_mapping"] = packed_modules_mapping
            return _resolve_explicit_draft_quant_config(
                model_config, quant_cls.from_config(hf_quant_config)
            )
        if model_config.quantization == "modelopt_fp4":
            # Without serialized metadata, quantize MoE expert weights online;
            # leave dense layers in source precision.
            if not issubclass(quant_cls, ModelOptFp4Config):
                quant_cls = ModelOptFp4Config
            return quant_cls.for_online_weight_quantization(packed_modules_mapping)
        raise ValueError(f"Cannot find the config file for {model_config.quantization}")
    if len(quant_config_files) > 1:
        raise ValueError(
            f"Found multiple config files for {model_config.quantization}: "
            f"{quant_config_files}"
        )

    quant_config_file = quant_config_files[0]
    with open(quant_config_file) as f:
        config = json.load(f)
        quant_section = _modelopt_quant_section(config)
        if remap_prefix is not None:
            # Nested configs use ``exclude_modules``; flat ModelOpt exports use ``ignore``.
            exclude_key = (
                "exclude_modules" if "exclude_modules" in quant_section else "ignore"
            )
            if exclude_key in quant_section:
                quant_section[exclude_key] = [
                    replace_prefix(key, remap_prefix)
                    for key in quant_section[exclude_key]
                ]
        config["packed_modules_mapping"] = packed_modules_mapping
        if getattr(quant_cls, "needs_hf_config_for_sidecar", False):
            config["hf_config"] = model_config.hf_config

        if model_config.quantization == "bitsandbytes":
            config["adapter_name_or_path"] = model_name_or_path
        elif model_config.quantization.startswith("modelopt") and (
            config.get("producer", {}).get("name", "").startswith("modelopt")
        ):
            quant_algo = quant_section.get("quant_algo")
            if quant_algo is None:
                # (yizhang2077) workaround for nvidia/Llama-4-Maverick-17B-128E-Eagle3
                if model_config.hf_config.architectures[0] != "LlamaForCausalLMEagle3":
                    raise ValueError(
                        f"Invalid quant_config, quantization method: {model_config.quantization},"
                        f"hf architectures: {model_config.hf_config.architectures[0]}. "
                    )
                return None
            elif quant_algo == "FP8" or model_config.quantization == "modelopt_fp8":
                if not issubclass(quant_cls, ModelOptFp8Config):
                    quant_cls = ModelOptFp8Config
                return quant_cls.from_config(config)
            elif "FP4" in quant_algo:
                if not issubclass(quant_cls, ModelOptFp4Config):
                    quant_cls = ModelOptFp4Config
                return _resolve_explicit_draft_quant_config(
                    model_config, quant_cls.from_config(config)
                )
        quant_config = _resolve_explicit_draft_quant_config(
            model_config, quant_cls.from_config(config)
        )
        _maybe_attach_checkpoint_tensor_names(
            quant_config, model_config, load_config, local_folder=hf_folder
        )
        return quant_config


def _check_index_files_exist(
    snapshot_dir: str, allow_patterns: Optional[List[str]] = None
) -> Tuple[bool, Optional[str]]:
    """
    Check if files listed in safetensors index files actually exist on disk.

    This catches cases where the snapshot directory exists but files are missing
    (e.g., due to incomplete downloads or corrupted cache). If allow_patterns is
    provided, only indexed files matching those patterns are validated.

    Args:
        snapshot_dir: Path to the model snapshot directory
        allow_patterns: Optional source patterns to scope validation.

    Returns:
        Tuple of (all_exist, error_message)
    """
    index_files = [
        f for f in os.listdir(snapshot_dir) if f.endswith(".safetensors.index.json")
    ]

    if not index_files:
        return True, None  # Not a sharded model

    for index_file in index_files:
        index_path = os.path.join(snapshot_dir, index_file)
        if not os.path.exists(index_path):
            continue
        try:
            with open(index_path) as f:
                weight_map = json.load(f).get("weight_map", {})
            if not weight_map:
                continue
            required_files = set(weight_map.values())
            if allow_patterns is not None:
                required_files = {
                    fn
                    for fn in required_files
                    if any(
                        fnmatch.fnmatch(fn.replace(os.sep, "/"), pattern)
                        for pattern in allow_patterns
                    )
                }
            missing_files = [
                fn
                for fn in required_files
                if not os.path.exists(os.path.join(snapshot_dir, fn))
            ]
            if missing_files:
                return (
                    False,
                    f"Missing {len(missing_files)} file(s) from index {index_file}: "
                    f"{missing_files[:3]}{'...' if len(missing_files) > 3 else ''}",
                )
        except Exception as e:
            logger.warning("Failed to read index file %s: %s", index_file, e)
            continue

    return True, None


def _find_local_hf_snapshot_dir_unlocked(
    model_name_or_path: str,
    cache_dir: Optional[str],
    allow_patterns: List[str],
    revision: Optional[str] = None,
) -> Optional[str]:
    """Find local HF snapshot directory without locking.

    IMPORTANT: Caller MUST hold the model lock before calling this function
    to prevent race conditions during validation and cleanup.

    If the weights are already local, skip downloading and returns the path.
    """
    if os.path.isdir(model_name_or_path):
        return None

    found_local_snapshot_dir = None

    # Check custom cache_dir (if provided)
    if cache_dir:
        try:
            repo_folder = os.path.join(
                cache_dir,
                huggingface_hub.constants.REPO_ID_SEPARATOR.join(
                    ["models", *model_name_or_path.split("/")]
                ),
            )
            rev_to_use = revision
            ref_path = os.path.join(repo_folder, "refs", revision or "main")
            if os.path.isfile(ref_path):
                with open(ref_path) as f:
                    rev_to_use = f.read().strip()
            if rev_to_use:
                rev_dir = os.path.join(repo_folder, "snapshots", rev_to_use)
                if os.path.isdir(rev_dir):
                    found_local_snapshot_dir = rev_dir
        except Exception as e:
            logger.warning(
                "Failed to find local snapshot in custom cache_dir %s: %s",
                cache_dir,
                e,
            )

    # Check default HF cache as well
    if not found_local_snapshot_dir:
        try:
            rev_dir = find_local_repo_dir(model_name_or_path, revision)
            if rev_dir and os.path.isdir(rev_dir):
                found_local_snapshot_dir = rev_dir
        except Exception as e:
            logger.warning("Failed to find local snapshot in default HF cache: %s", e)

    # if local snapshot exists, validate it contains at least one weight file
    # matching allow_patterns before skipping download.
    if found_local_snapshot_dir is None:
        return None

    # Check if snapshot dir exists (might have been cleaned by another process
    # before we acquired the lock)
    if not os.path.isdir(found_local_snapshot_dir):
        return None

    local_weight_files: List[str] = []
    try:
        for pattern in allow_patterns:
            matched_files = glob.glob(os.path.join(found_local_snapshot_dir, pattern))
            for f in matched_files:
                # Skip trie metadata and broken symlinks.
                if os.path.basename(
                    f
                ) == TRIE_OUTPUT_HEAD_FILENAME or not os.path.exists(f):
                    continue
                local_weight_files.append(f)
    except Exception as e:
        logger.warning(
            "Failed to scan local snapshot %s with patterns %s: %s",
            found_local_snapshot_dir,
            allow_patterns,
            e,
        )
        local_weight_files = []

    # Check for missing files from index (lightweight, for all users)
    # This catches incomplete downloads before they cause cryptic load errors
    if local_weight_files:
        is_complete, error_msg = _check_index_files_exist(
            found_local_snapshot_dir, allow_patterns
        )
        if not is_complete:
            log_info_on_rank0(
                logger,
                f"Local snapshot incomplete for {model_name_or_path}: {error_msg}. "
                f"Will download missing files.",
            )
            return None  # Triggers snapshot_download() which handles partial downloads

    # Only perform cache validation and cleanup in CI to avoid
    # unnecessary overhead for regular users
    if envs.SGLANG_IS_IN_CI.get() and local_weight_files:
        is_valid = ci_validate_and_cleanup_local_snapshot(
            model_name_or_path, found_local_snapshot_dir, local_weight_files
        )
        if not is_valid:
            return None

    if len(local_weight_files) > 0:
        log_info_on_rank0(
            logger,
            f"Found local HF snapshot for {model_name_or_path} at "
            f"{found_local_snapshot_dir}; skipping download.",
        )
        return found_local_snapshot_dir
    else:
        log_info_on_rank0(
            logger,
            f"Local HF snapshot at {found_local_snapshot_dir} has no files matching "
            f"{allow_patterns}; will attempt download.",
        )
        return None


def download_weights_from_hf(
    model_name_or_path: str,
    cache_dir: Optional[str],
    allow_patterns: List[str],
    revision: Optional[str] = None,
    ignore_patterns: Optional[Union[str, List[str]]] = None,
    max_retries: int = 3,
) -> str:
    """Download model weights from Hugging Face Hub.

    Args:
        model_name_or_path (str): The model name or path.
        cache_dir (Optional[str]): The cache directory to store the model
            weights. If None, will use HF defaults.
        allow_patterns (List[str]): The allowed patterns for the
            weight files. Files matched by any of the patterns will be
            downloaded.
        revision (Optional[str]): The revision of the model.
        ignore_patterns (Optional[Union[str, List[str]]]): The patterns to
            filter out the weight files. Files matched by any of the patterns
            will be ignored.
        max_retries (int): Maximum number of download retries if corruption
            is detected. Defaults to 3.

    Returns:
        str: The path to the downloaded model weights.
    """
    # For local paths, no HF operations needed
    if os.path.isdir(model_name_or_path):
        return model_name_or_path

    # Use a SINGLE lock for the entire operation (validation + cleanup + download)
    # to prevent race conditions where:
    # 1. Process A validates, finds corruption, deletes corrupted file
    # 2. Process B validates, sees missing file, deletes ENTIRE cache
    # 3. Process A tries to download but cache is gone
    # By using one lock, validation/cleanup and download are atomic.
    with get_lock(model_name_or_path, cache_dir):
        # Check for valid local cache first (validates and cleans up if needed)
        path = _find_local_hf_snapshot_dir_unlocked(
            model_name_or_path, cache_dir, allow_patterns, revision
        )
        if path is not None:
            # Valid local cache found, skip download
            return path

        _raise_if_read_only_cache(
            f"no complete validated snapshot for {model_name_or_path}"
        )

        # In CI, skip HF API calls if we're in offline mode or want to avoid rate limits
        # But we already checked for local cache above, so if we're here we need to download
        if not huggingface_hub.constants.HF_HUB_OFFLINE:
            # Before we download we look at what is available:
            fs = HfFileSystem()
            try:
                file_list = fs.ls(model_name_or_path, detail=False, revision=revision)
            except HfHubHTTPError as e:
                # Fail open (e.g. a 429 rate limit): pick the format from the local
                # snapshot; snapshot_download below re-raises errors it cannot recover.
                logger.warning(
                    "Listing %s on the Hub failed, using the local snapshot: %s",
                    model_name_or_path,
                    e,
                )
                local_dir = find_local_repo_dir(model_name_or_path, revision)
                file_list = os.listdir(local_dir) if local_dir else []

            file_list = [
                path
                for path in file_list
                if os.path.basename(path) != TRIE_OUTPUT_HEAD_FILENAME
            ]
            # depending on what is available we download different things
            for pattern in allow_patterns:
                matching = fnmatch.filter(file_list, pattern)
                if len(matching) > 0:
                    allow_patterns = [pattern]
                    break

        log_info_on_rank0(logger, f"Using model weights format {allow_patterns}")

        if not envs.SGLANG_IS_IN_CI.get():
            # Simple download without validation for non-CI environments
            hf_folder = snapshot_download(
                model_name_or_path,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                cache_dir=cache_dir,
                tqdm_class=DisabledTqdm,
                revision=revision,
                local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            )
            return hf_folder
        else:
            # Only perform validation and retry in CI to avoid overhead for regular users
            return ci_download_with_validation_and_retry(
                model_name_or_path=model_name_or_path,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                cache_dir=cache_dir,
                revision=revision,
                max_retries=max_retries,
            )


def download_safetensors_index_file_from_hf(
    model_name_or_path: str,
    index_file: str,
    cache_dir: Optional[str],
    revision: Optional[str] = None,
) -> None:
    """Download hf safetensors index file from Hugging Face Hub.

    Args:
        model_name_or_path (str): The model name or path.
        cache_dir (Optional[str]): The cache directory to store the model
            weights. If None, will use HF defaults.
        revision (Optional[str]): The revision of the model.
    """
    # Use file lock to prevent multiple processes from
    # downloading the same model weights at the same time.
    with get_lock(model_name_or_path, cache_dir):
        try:
            # Download the safetensors index file.
            hf_hub_download(
                repo_id=model_name_or_path,
                filename=index_file,
                cache_dir=cache_dir,
                revision=revision,
                local_files_only=(
                    huggingface_hub.constants.HF_HUB_OFFLINE
                    or envs.SGLANG_HF_CACHE_READ_ONLY.get()
                ),
            )
        # If file not found on remote or locally, we should not fail since
        # only some models will have index_file.
        except huggingface_hub.utils.EntryNotFoundError:
            logger.debug("No %s found in remote.", index_file)
        except huggingface_hub.utils.LocalEntryNotFoundError:
            logger.debug("No %s found in local cache.", index_file)
        # Without a token a gated repo answers 401; the index is optional, so use the cache.
        except huggingface_hub.utils.GatedRepoError:
            logger.warning(
                "Cannot access %s for gated repo %s; skipping.",
                index_file,
                model_name_or_path,
            )


def filter_safetensors_files_by_weight_name(
    hf_weights_files: List[str],
    is_unused_weight: Optional[Callable[[str], bool]],
) -> List[str]:
    """Keep shards containing at least one weight required by the model."""
    if is_unused_weight is None:
        return hf_weights_files
    kept = []
    for path in hf_weights_files:
        with safetensors.safe_open(path, framework="pt") as weights:
            names = weights.keys()
            if any(not is_unused_weight(name) for name in names):
                kept.append(path)
    # Preserve the model's existing missing-weight validation on empty selection.
    return kept or hf_weights_files


# For models like Mistral-7B-v0.3, there are both sharded
# safetensors files and a consolidated safetensors file.
# Passing both of these to the weight loader functionality breaks.
# So, we use the index_file to
# look up which safetensors files should be used.
def filter_duplicate_safetensors_files(
    hf_weights_files: List[str],
    hf_folder: str,
    index_file: str,
    allow_patterns: Optional[List[str]] = None,
) -> List[str]:
    # model.safetensors.index.json is a mapping from keys in the
    # torch state_dict to safetensors file holding that weight.
    index_file_name = os.path.join(hf_folder, index_file)
    if not os.path.isfile(index_file_name):
        # NOTE: this is a trick of handling mistral model
        # skip the unsupported consolidated.safetensors file
        if len(hf_weights_files) == 2:
            hf_weights_files.sort()
            if hf_weights_files[0].endswith(
                "consolidated.safetensors"
            ) and hf_weights_files[1].endswith("model.safetensors"):
                return [hf_weights_files[1]]
        return hf_weights_files

    # Iterate through the weight_map (weight_name: safetensors files)
    # to identify weights that we should use.
    with open(index_file_name) as f:
        weight_map = json.load(f)["weight_map"]
    weight_files_in_index = set()
    for weight_name in weight_map:
        weight_files_in_index.add(os.path.join(hf_folder, weight_map[weight_name]))
    # Fail fast if the index references shard files that are not on disk (e.g. an
    # incomplete or interrupted download). For subfolder-scoped loads, only
    # validate the indexed shards that match the requested source patterns.
    if allow_patterns is None:
        files_to_validate = weight_files_in_index
    else:
        files_to_validate = set()
        for f in weight_files_in_index:
            rel_path = os.path.relpath(f, hf_folder).replace(os.sep, "/")
            if any(fnmatch.fnmatch(rel_path, pattern) for pattern in allow_patterns):
                files_to_validate.add(f)

    if "://" in hf_folder:
        missing_files = sorted(files_to_validate.difference(hf_weights_files))
    else:
        missing_files = sorted(f for f in files_to_validate if not os.path.isfile(f))
    if missing_files:
        raise RuntimeError(
            f"{index_file} references {len(missing_files)} shard file(s) missing "
            f"from {hf_folder} (incomplete download?): "
            f"{[os.path.basename(f) for f in missing_files]}"
        )
    # Filter out any fields that are not found in the index file.
    hf_weights_files = [f for f in hf_weights_files if f in weight_files_in_index]
    return hf_weights_files


def maybe_add_mtp_safetensors(
    hf_weights_files: List[str], hf_folder: str, index_file: str, hf_config
) -> List[str]:
    """
    Auto-detect and add mtp.safetensors for GLM4Moe MTP/NextN models if:
    1. mtp.safetensors exists in the model directory
    2. mtp.safetensors is NOT in the index (checkpoint packaging bug)
    3. Model architecture is Glm4MoeForCausalLM with num_nextn_predict_layers > 0

    This works around incorrectly packaged FP4 checkpoints like
    baseten-admin/glm-4.7-fp4 where mtp.safetensors exists but
    isn't referenced in model.safetensors.index.json.
    """
    # Only apply for GLM4Moe architecture with nextn layers
    arch = getattr(hf_config, "architectures", [None])[0]
    num_nextn_layers = getattr(
        getattr(hf_config, "text_config", hf_config),
        "num_nextn_predict_layers",
        getattr(hf_config, "num_nextn_predict_layers", 0),
    )
    if not (
        arch
        in [
            "Glm4MoeForCausalLM",
            "Glm4MoeForCausalLMNextN",
            "Glm4MoeLiteForCausalLM",
            "Glm4MoeLiteForCausalLMNextN",
        ]
        and num_nextn_layers > 0
    ):
        return hf_weights_files

    # Check if mtp.safetensors exists and is not already in the file list
    mtp_path = os.path.join(hf_folder, "mtp.safetensors")
    if mtp_path in hf_weights_files:
        return hf_weights_files

    from sglang.srt.utils.runai_utils import is_runai_obj_uri, list_safetensors

    if is_runai_obj_uri(hf_folder):
        mtp_exists = mtp_path in list_safetensors(hf_folder)
    else:
        mtp_exists = os.path.isfile(mtp_path)
    if not mtp_exists:
        return hf_weights_files

    # mtp.safetensors exists but not in index - this is a bug
    logger.warning(
        f"Found mtp.safetensors but it's not referenced in {index_file}. "
        f"This is a checkpoint packaging bug. Auto-adding it for loading. "
        f"Please report this to the checkpoint provider."
    )

    # Add it to the files list
    return hf_weights_files + [mtp_path]


def filter_files_not_needed_for_inference(hf_weights_files: List[str]) -> List[str]:
    """
    Exclude files that are not needed for inference.

    See https://github.com/huggingface/transformers/blob/v4.34.0/src/transformers/trainer.py#L227-L233
    """
    blacklist = [
        "training_args.bin",
        "optimizer.bin",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
    ]
    hf_weights_files = [
        f for f in hf_weights_files if not any(f.endswith(x) for x in blacklist)
    ]
    return hf_weights_files


def np_cache_weights_iterator(
    model_name_or_path: str,
    cache_dir: Optional[str],
    hf_folder: str,
    hf_weights_files: List[str],
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model np files.

    Will dump the model weights to numpy files if they are not already dumped.
    """
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    # Convert the model weights from torch tensors to numpy arrays for
    # faster loading.
    np_folder = os.path.join(hf_folder, "np")
    os.makedirs(np_folder, exist_ok=True)
    weight_names_file = os.path.join(np_folder, "weight_names.json")
    # Use file lock to prevent multiple processes from
    # dumping the same model weights to numpy at the same time.
    with get_lock(model_name_or_path, cache_dir):
        if not os.path.exists(weight_names_file):
            weight_names: List[str] = []
            for bin_file in tqdm(
                hf_weights_files,
                desc="Loading np_cache checkpoint shards",
                disable=not enable_tqdm,
                bar_format=BAR_FORMAT,
                position=tqdm._get_free_pos(),
            ):
                state = torch.load(bin_file, map_location="cpu", weights_only=True)
                for name, param in state.items():
                    param_path = os.path.join(np_folder, name)
                    with open(param_path, "wb") as f:
                        np.save(f, param.cpu().detach().numpy())
                    weight_names.append(name)
            with open(weight_names_file, "w") as f:
                json.dump(weight_names, f)

    with open(weight_names_file) as f:
        weight_names = json.load(f)

    for name in weight_names:
        param_path = os.path.join(np_folder, name)
        with open(param_path, "rb") as f:
            param = np.load(f)
        yield name, torch.from_numpy(param)


def _prefetch_checkpoint_file(
    file_path: str,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Prefetch a checkpoint file into the OS page cache.

    Reads the file sequentially in 16 MB blocks so the kernel caches its pages
    before workers load the same file via mmap.
    """
    with open(file_path, "rb") as f:
        while cancel_event is None or not cancel_event.is_set():
            if not f.read(_get_prefetch_block_size()):
                break


class CheckpointFilePrefetchHandle:
    """Lifecycle handle for background checkpoint page-cache prefetching."""

    def __init__(
        self,
        *,
        thread: threading.Thread,
        cancel_event: threading.Event,
        succeeded_event: threading.Event,
        errors: List[Tuple[str, Exception]],
    ) -> None:
        self._thread = thread
        self._cancel_event = cancel_event
        self._succeeded_event = succeeded_event
        self._errors = errors

    def wait(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("Timed out waiting for checkpoint prefetching")

    def cancel(self) -> None:
        """Stop scheduling shards and interrupt reads at the next block."""
        self._cancel_event.set()

    def stop(self, timeout: Optional[float] = _PREFETCH_STOP_TIMEOUT_SECONDS) -> None:
        """Cancel prefetching and wait for the background worker to finish."""
        self.cancel()
        self.wait(timeout)

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    @property
    def failed(self) -> bool:
        return bool(self._errors) or (self.done and not self._succeeded_event.is_set())

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def errors(self) -> Tuple[Tuple[str, Exception], ...]:
        return tuple(self._errors)


def _prefetch_all_checkpoints(
    sorted_files: List[str],
    num_threads: int = 4,
) -> CheckpointFilePrefetchHandle:
    """Start prefetching checkpoint files into page cache in a background thread.

    When multiple ranks on the same node load the same checkpoint (e.g.
    DP-attention), each rank independently mmaps the same files, causing
    redundant NFS/Lustre reads. By distributing the prefetch across ranks
    (each rank reads 1/Nth of the shards), the total network I/O is reduced
    from N * checkpoint_size to 1 * checkpoint_size, with subsequent
    mmap accesses hitting the shared OS page cache.

    The prefetch runs in a background thread so that loading can start
    immediately and benefit from pages that have already been cached,
    rather than blocking until all files are prefetched. This pipelining
    naturally adapts to any RAM size — even if the full checkpoint does
    not fit in page cache, the prefetch thread stays ahead of the loader.
    """
    import time

    if num_threads < 1:
        raise ValueError("weight loader prefetch num_threads must be >= 1")

    # Use node-local rank so that each node independently prefetches the
    # full checkpoint into its own page cache. Global rank would split files
    # across nodes, but page cache is not shared across nodes.
    if torch.distributed.is_initialized():
        world_group = get_parallel().world_group
        # Only the CPU backend sets LOCAL_SIZE; otherwise use ranks per node.
        local_world_size = world_group.local_size or (
            get_parallel().launch_world_size // get_parallel().nnodes
        )
        # Ranks are numbered node by node, so this is the rank's index on its node.
        local_rank = world_group.rank % local_world_size
    else:
        local_rank = 0
        local_world_size = 1

    my_files = sorted_files[local_rank::local_world_size]
    total_for_rank = len(my_files)
    cancel_event = threading.Event()
    succeeded_event = threading.Event()
    errors: List[Tuple[str, Exception]] = []

    logger.debug(
        "Rank %d: prefetching %d/%d checkpoint shards into page cache "
        "(background, %d local ranks sharing the work, %d threads per rank)...",
        local_rank,
        total_for_rank,
        len(sorted_files),
        local_world_size,
        num_threads,
    )

    def _prefetch_all() -> None:
        completed = 0
        next_log_pct = 10

        def record_complete() -> None:
            nonlocal completed, next_log_pct

            completed += 1
            if total_for_rank > 0 and next_log_pct <= 100:
                pct = 100 * completed / total_for_rank
                while pct >= next_log_pct and next_log_pct <= 100:
                    logger.debug(
                        "Rank %d: prefetching checkpoint files: %d%% (%d/%d)",
                        local_rank,
                        next_log_pct,
                        completed,
                        total_for_rank,
                    )
                    next_log_pct += 10

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            file_iter = iter(my_files)
            pending: Dict[concurrent.futures.Future, str] = {}

            for path in itertools.islice(file_iter, num_threads):
                if cancel_event.is_set():
                    break
                pending[
                    executor.submit(_prefetch_checkpoint_file, path, cancel_event)
                ] = path

            while pending:
                done, _ = concurrent.futures.wait(
                    pending,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    path = pending.pop(future)
                    exc = future.exception()
                    if exc is not None:
                        errors.append((path, exc))
                        logger.warning(
                            "Failed to prefetch checkpoint file %r: %s",
                            path,
                            exc,
                        )
                    record_complete()

                    next_path = None if cancel_event.is_set() else next(file_iter, None)
                    if next_path is not None:
                        pending[
                            executor.submit(
                                _prefetch_checkpoint_file,
                                next_path,
                                cancel_event,
                            )
                        ] = next_path

    def _run_prefetch() -> None:
        start = time.perf_counter()
        _prefetch_all()
        succeeded_event.set()
        logger.debug(
            "Rank %d: prefetching checkpoint files into page cache finished in %.2fs",
            local_rank,
            time.perf_counter() - start,
        )

    thread = threading.Thread(target=_run_prefetch, daemon=True)
    handle = CheckpointFilePrefetchHandle(
        thread=thread,
        cancel_event=cancel_event,
        succeeded_event=succeeded_event,
        errors=errors,
    )
    thread.start()
    return handle


def _drop_file_cache_after_load(path: str) -> None:
    """Release of checkpoint pages after weights have been copied out. Used to avoid CPU OOM in RL."""
    posix_fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is None or dontneed is None:
        return

    fd = None
    try:
        fd = os.open(path, os.O_RDONLY)
        posix_fadvise(fd, 0, 0, dontneed)
    except OSError as e:
        logger.debug("Failed to drop file cache for %s: %s", path, e)
    finally:
        if fd is not None:
            os.close(fd)


def safetensors_weights_iterator(
    hf_weights_files: List[str],
    disable_mmap: bool = False,
    prefetch: bool = False,
    prefetch_num_threads: int = 4,
    drop_cache_after_load: bool = False,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model safetensor files."""
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )

    prefetch_handle = None
    if prefetch and not disable_mmap:
        prefetch_handle = _prefetch_all_checkpoints(
            sorted(hf_weights_files), num_threads=prefetch_num_threads
        )

    for st_file in tqdm(
        hf_weights_files,
        desc="Loading safetensors checkpoint shards",
        disable=not enable_tqdm,
        bar_format=BAR_FORMAT,
        position=tqdm._get_free_pos(),
    ):
        if disable_mmap:
            with open(st_file, "rb") as f:
                result = safetensors.torch.load(f.read())
                for name in sorted(result.keys()):
                    yield name, result[name]
        else:
            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                for name in f.keys():
                    yield name, f.get_tensor(name)
        if drop_cache_after_load:
            _drop_file_cache_after_load(st_file)
    if prefetch_handle is not None:
        prefetch_handle.stop()


def get_pp_stage_load_group() -> LoadGroup:
    """Select a group for stage-local loads, not all-rank cold startup.

    Call before draft contexts override the target's parallel topology.
    """
    parallel = get_parallel()
    return parallel.tp_group if parallel.pp_size > 1 else _DEFAULT_LOAD_GROUP


def instanttensor_weights_iterator(
    hf_weights_files: List[str],
    extra_config: Optional[dict] = None,
    load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over Safetensors weights with InstantTensor."""
    if current_platform.device_type != "cuda":
        raise ValueError(
            "InstantTensor requires a CUDA-compatible device (including CUDA and ROCm); "
            f"got {current_platform.device_type!r}."
        )

    unsupported_files = [f for f in hf_weights_files if not f.endswith(".safetensors")]
    if unsupported_files:
        raise ValueError(
            "InstantTensor only supports .safetensors checkpoints; "
            f"unsupported files: {unsupported_files}"
        )

    try:
        import instanttensor
    except ImportError as e:
        raise ImportError(
            'Please install InstantTensor via `pip install "instanttensor>=0.1.9"`.'
        ) from e

    kwargs = dict(extra_config or {})
    backend = kwargs.get("backend")
    if backend is not None:
        names = [backend] if isinstance(backend, str) else backend
        if not isinstance(names, list) or not names:
            raise ValueError(
                "InstantTensor backend must be a name or a non-empty list of names"
            )
        available = {
            **instanttensor.Backend.__members__,
            **instanttensor.BackendPolicy.__members__,
        }
        if any(not isinstance(name, str) or name not in available for name in names):
            raise ValueError(
                f"Invalid InstantTensor backend {backend!r}; expected names from {sorted(available)}"
            )
        kwargs["backend"] = [available[name] for name in names]

    distributed = torch.distributed.is_initialized()
    if load_group is _DEFAULT_LOAD_GROUP:
        load_group = get_parallel().world_group if distributed else None
    process_group = (
        load_group.device_group
        if load_group is not None and load_group.world_size > 1
        else None
    )
    # InstantTensor all-gathers over the group's NCCL communicator. Nothing else uses
    # the world device group's communicator, so the first collective would create it
    # just for loading, and its buffers (0.5-2 GB per GPU; more with NVLS) would stay
    # resident and shrink the KV cache. Load over a temporary communicator instead and
    # destroy it afterwards. new_group must be called by every rank, so only do this
    # when loading over the world group (the default).
    load_comm_group = None
    if process_group is not None and load_group is get_parallel().world_group:
        load_comm_group = torch.distributed.new_group(backend="nccl")
        process_group = load_comm_group

    try:
        yield from _instanttensor_tensors(
            instanttensor, hf_weights_files, kwargs, process_group, distributed
        )
    finally:
        if load_comm_group is not None:
            torch.cuda.current_stream().synchronize()
            torch.distributed.destroy_process_group(load_comm_group)


def _instanttensor_tensors(
    instanttensor, hf_weights_files, kwargs, process_group, distributed
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    device = current_platform.get_device(torch.cuda.current_device())
    enable_tqdm = not distributed or torch.distributed.get_rank() == 0
    # With copy=True every tensor is cloned, unsharded, out of InstantTensor's ring
    # buffer. Allocate the clones from a private pool. In the shared allocator cache,
    # long-lived allocations made while or after loading (e.g. post_load_weights'
    # w_kc/w_vc) are carved out of the freed clones, pinning segments as large as the
    # largest tensor (~1.8 GB for GLM-5's embedding) that empty_cache cannot return.
    pool = (
        torch.cuda.MemPool()
        if hasattr(torch.cuda, "use_mem_pool") and torch.cuda.is_available()
        else None
    )
    with instanttensor.safe_open(
        hf_weights_files,
        framework="pt",
        device=device,
        process_group=process_group,
        copy=True,
        **kwargs,
    ) as f:
        tensors = iter(
            tqdm(
                f.tensors(),
                total=len(f.keys()),
                desc="Loading safetensors using InstantTensor",
                disable=not enable_tqdm,
                mininterval=1,
                bar_format=BAR_FORMAT,
                position=tqdm._get_free_pos(),
            )
        )
        while True:
            # Route only InstantTensor's allocations to the pool, not the consumer's.
            with (
                torch.cuda.use_mem_pool(pool)
                if pool is not None
                else contextlib.nullcontext()
            ):
                item = next(tensors, None)
            if item is None:
                return
            yield item
            del item


def fastsafetensors_weights_iterator(
    hf_weights_files: List[str],
    enable_gds: bool = True,
    drop_cache_after_load: bool = False,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """
    Iterate over the weights in the model safetensor files
    using fastsafetensor library to accelerate loading via GPU Direct Storage (if available).
    """
    if SafeTensorsFileLoader is None:
        raise ImportError(
            "Please install fastsafetensors via `pip install fastsafetensors`"
        )

    if torch.distributed.is_initialized():
        pg = torch.distributed.group.WORLD
    else:
        pg = SingleGroup()

    try:
        rank = pg.rank()
    except Exception:
        rank = 0

    # The group rank is global; on multi-node TP it exceeds the local GPU count.
    # ModelRunner has already set this process's device (its gpu_id).
    device = torch.device("cuda", torch.cuda.current_device())

    weight_files_sub_lists = [
        hf_weights_files[i : i + pg.size()]
        for i in range(0, len(hf_weights_files), pg.size())
    ]

    _BAR_FORMAT = (
        "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    )

    for f_list in tqdm(
        weight_files_sub_lists,
        desc="Loading safetensors using Fastsafetensor loader",
        disable=False,
        bar_format=_BAR_FORMAT,
    ):
        loader = SafeTensorsFileLoader(pg, device, nogds=not enable_gds)
        rank_file_map = {i: [f] for i, f in enumerate(f_list)}
        loader.add_filenames(rank_file_map)
        try:
            fb = loader.copy_files_to_device()
            keys = list(fb.key_to_rank_lidx.keys())
            for k in keys:
                t = fb.get_tensor(k)
                yield k, t
        finally:
            loader.close()
        if drop_cache_after_load:
            for loaded_file in rank_file_map.get(rank, []):
                _drop_file_cache_after_load(loaded_file)


_SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "F8_E8M0": torch.float8_e8m0fnu,
    "F4": torch.float4_e2m1fn_x2,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "C64": torch.complex64,
}
# F4 packs two values per byte: the header shape counts values, while safetensors
# returns float4_e2m1fn_x2 with the last dimension halved.
_SAFETENSORS_VALUES_PER_ELEMENT = {"F4": 2}


def streams_checkpoint_weights(unless: Optional[Callable[[Any], bool]] = None):
    """Mark a model's ``load_weights`` as consuming the weights as a stream, copying
    each tensor before taking the next and keeping none, so
    ``--weight-loader-cooperative`` may pass it views of shared GPU shard copies.
    ``unless(model)`` is True for configurations whose load collects the weights."""

    def mark(load_weights):
        load_weights.collects_checkpoint_weights = unless or (lambda model: False)
        return load_weights

    return mark


def model_streams_checkpoint_weights(model: torch.nn.Module) -> bool:
    # Read off the class's own load_weights, so an override that collects the
    # weights does not inherit the mark of a streaming parent.
    load_weights = getattr(type(model), "load_weights", None)
    collects = getattr(load_weights, "collects_checkpoint_weights", None)
    return collects is not None and not collects(model)


_MAX_SAFETENSORS_HEADER_BYTES = 100 << 20


def _read_safetensors_header_bytes(path: str) -> Tuple[bytes, int]:
    """Read raw safetensors JSON header bytes and file size with bounds checks."""
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(
                f"{path}: invalid safetensors header length {header_len} "
                f"for file size {file_size}"
            )
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(
                f"{path}: truncated safetensors header "
                f"({len(header_bytes)} of {header_len} bytes)"
            )
    return header_bytes, file_size


def _read_safetensors_header_dict(path: str) -> Tuple[dict, int, int]:
    """Parse a safetensors header dict, returning ``(header, data_base, file_size)``."""
    header_bytes, file_size = _read_safetensors_header_bytes(path)
    header = json.loads(header_bytes)
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be a JSON object")
    return header, 8 + len(header_bytes), file_size


def cooperative_inspect_shards(
    hf_weights_files: List[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Validate safetensors headers and compute a manifest digest in a single
    pass, returning ``(unsupported_reason, manifest_digest)``."""
    hasher = hashlib.sha256()
    for path in sorted(hf_weights_files):
        try:
            header_bytes, file_size = _read_safetensors_header_bytes(path)
            header = json.loads(header_bytes)
            if not isinstance(header, dict):
                raise ValueError("safetensors header must be a JSON object")
        except (OSError, ValueError) as exc:
            return f"{path}: invalid safetensors header ({exc})", None
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict) or "dtype" not in info:
                return f"{path}: malformed tensor metadata for {name}", None
            if info["dtype"] not in _SAFETENSORS_DTYPES:
                return f"{path}: {name} has dtype {info['dtype']}", None
        name_bytes = os.path.basename(path).encode("utf-8")
        hasher.update(
            struct.pack("<QQQ", len(name_bytes), file_size, len(header_bytes))
        )
        hasher.update(name_bytes)
        hasher.update(hashlib.sha256(header_bytes).digest())
    return None, hasher.hexdigest()


def cooperative_shard_manifest_digest(hf_weights_files: List[str]) -> str:
    """Digest of sorted shard basenames, sizes, and raw safetensors headers so
    all TP ranks can verify they see an identical shard manifest before
    entering collective broadcasts."""
    reason, digest = cooperative_inspect_shards(hf_weights_files)
    if digest is None:
        raise ValueError(reason or "invalid safetensors shard manifest")
    return digest


def cooperative_load_unsupported_reason(hf_weights_files: List[str]) -> Optional[str]:
    """Why the cooperative loader cannot parse these shards, or None if it can."""
    reason, _ = cooperative_inspect_shards(hf_weights_files)
    return reason


# Minimum contiguous range per reader thread when splitting a shard across
# workers: keeps per-fd kernel sequential read-ahead effective while allowing
# multiple concurrent streams on high-latency storage (e.g. NFS/GPFS) or large shards.
_COOPERATIVE_MIN_CHUNK_BYTES = 128 << 20
_COOPERATIVE_CHUNK_ALIGN_BYTES = 1 << 20
# Double-buffered pinned bounce block per reader slot when streaming to CUDA.
# Avoids giant cold cudaHostAlloc stalls (e.g. 8 x 16 GiB = 128 GiB) and overlaps
# storage reads with PCIe H2D transfers. Capped to _COOPERATIVE_MAX_BOUNCE_SLOTS
# (max 512 MiB/rank) so high num_threads settings do not over-pin host RAM.
_COOPERATIVE_BOUNCE_BYTES = 32 << 20
_COOPERATIVE_MAX_BOUNCE_SLOTS = 8
# Safety margin above the 3 overlapping GPU shard buffers (one owned read-ahead
# shard + one current broadcast receive shard + one previously yielded shard
# held by the consumer loop) required to stream directly to GPU.
_COOPERATIVE_GPU_STREAM_HEADROOM_BYTES = 2 << 30


def _read_exact(
    f, view: memoryview, *, path: str, start: int, end: int, done_prefix: int = 0
) -> None:
    """Fill ``view`` completely from ``f`` or raise ``EOFError``."""
    want = len(view)
    got = 0
    while got < want:
        n = f.readinto(view[got:want])
        if not n:
            raise EOFError(
                f"{path}: read {done_prefix + got} of {end - start} bytes "
                f"at offset {start}"
            )
        got += n


def _read_range_into_view(path: str, view: memoryview, start: int, end: int) -> None:
    """Read ``[start, end)`` sequentially through its own file descriptor so the
    kernel keeps per-fd sequential read-ahead intact."""
    with open(path, "rb", buffering=0) as f:
        if start:
            f.seek(start)
        _read_exact(f, view[start:end], path=path, start=start, end=end)


class _PinnedBouncePool:
    """Pool of double-buffered pinned host bounce pairs + dedicated CUDA copy
    streams for overlapping storage/host reads with asynchronous PCIe H2D."""

    def __init__(self, device: torch.device, num_slots: int, block_bytes: int) -> None:
        self._device = device
        self._num_slots = max(1, num_slots)
        self._block_bytes = block_bytes
        self._slots: queue.SimpleQueue = queue.SimpleQueue()
        self._views: List[memoryview] = []
        with torch.cuda.device(device):
            for _ in range(self._num_slots):
                b0 = torch.empty(block_bytes, dtype=torch.uint8, pin_memory=True)
                b1 = torch.empty(block_bytes, dtype=torch.uint8, pin_memory=True)
                v0 = memoryview(b0.numpy())
                v1 = memoryview(b1.numpy())
                self._views.extend((v0, v1))
                self._slots.put(((b0, b1), (v0, v1), torch.cuda.Stream(device=device)))

    def _stream_blocks(
        self,
        dst: torch.Tensor,
        start: int,
        end: int,
        fill_block: Callable[[torch.Tensor, memoryview, int, int], None],
        *,
        ready_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Stream ``[start, end)`` into ``dst[start:end]`` using one double-buffered
        slot, calling ``fill_block(buf, view, pos, want)`` for each block."""
        slot = self._slots.get()
        bufs, views, stream = slot
        events: List[Optional[torch.cuda.Event]] = [None, None]
        pending_untracked_copy = False
        try:
            with torch.cuda.device(self._device):
                if ready_event is not None:
                    stream.wait_event(ready_event)
                pos = start
                idx = 0
                while pos < end:
                    if events[idx] is not None:
                        events[idx].synchronize()
                    want = min(self._block_bytes, end - pos)
                    fill_block(bufs[idx], views[idx], pos, want)
                    with torch.cuda.stream(stream):
                        pending_untracked_copy = True
                        dst[pos : pos + want].copy_(bufs[idx][:want], non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record(stream)
                        events[idx] = ev
                        pending_untracked_copy = False
                    pos += want
                    idx ^= 1
        finally:
            try:
                if pending_untracked_copy:
                    stream.synchronize()
                for ev in events:
                    if ev is not None:
                        ev.synchronize()
            finally:
                self._slots.put(slot)

    def stream_file_range(
        self,
        path: str,
        dst: torch.Tensor,
        start: int,
        end: int,
        *,
        ready_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Stream file bytes ``[start, end)`` directly into ``dst[start:end]``."""
        with open(path, "rb", buffering=0) as f:
            if start:
                f.seek(start)
            self._stream_blocks(
                dst,
                start,
                end,
                lambda _buf, view, pos, want: _read_exact(
                    f,
                    view[:want],
                    path=path,
                    start=start,
                    end=end,
                    done_prefix=pos - start,
                ),
                ready_event=ready_event,
            )

    def copy_host_tensor(
        self,
        host: torch.Tensor,
        dst: torch.Tensor,
        *,
        ready_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Copy a pageable host tensor into ``dst`` via a pinned bounce slot."""
        self._stream_blocks(
            dst,
            0,
            host.numel(),
            lambda buf, _view, pos, want: buf[:want].copy_(host[pos : pos + want]),
            ready_event=ready_event,
        )

    def close(self) -> None:
        for view in self._views:
            view.release()
        self._views.clear()
        self._slots = queue.SimpleQueue()


def _read_file_into_buffer(path: str, pin_memory: bool) -> torch.Tensor:
    size = os.path.getsize(path)
    buffer = torch.empty(size, dtype=torch.uint8, pin_memory=pin_memory)
    view = memoryview(buffer.numpy())
    try:
        _read_range_into_view(path, view, 0, size)
    finally:
        view.release()
    return buffer


def _cooperative_chunk_count(size: int, max_workers: int) -> int:
    if max_workers <= 1 or size < 2 * _COOPERATIVE_MIN_CHUNK_BYTES:
        return 1
    return min(max_workers, size // _COOPERATIVE_MIN_CHUNK_BYTES)


def _cooperative_chunk_ranges(size: int, num_chunks: int) -> List[Tuple[int, int]]:
    align = min(_COOPERATIVE_CHUNK_ALIGN_BYTES, _COOPERATIVE_MIN_CHUNK_BYTES)
    raw_chunk = (size + num_chunks - 1) // num_chunks
    chunk_size = ((raw_chunk + align - 1) // align) * align
    return [
        (start, min(start + chunk_size, size)) for start in range(0, size, chunk_size)
    ]


def _has_gpu_stream_headroom(
    device: torch.device, shard_bytes: int, max_shard_bytes: int
) -> bool:
    """True when free VRAM can hold an owned read-ahead shard, the current
    broadcast receive shard, and a previously yielded shard with safety
    headroom."""
    free_vram, _ = torch.cuda.mem_get_info(device)
    needed = shard_bytes + 2 * max_shard_bytes + _COOPERATIVE_GPU_STREAM_HEADROOM_BYTES
    return free_vram >= needed


def _submit_shard_read(
    executor: concurrent.futures.Executor,
    path: str,
    size: int,
    pin_memory: bool,
    max_workers: int,
) -> Callable[[], torch.Tensor]:
    num_chunks = _cooperative_chunk_count(size, max_workers)
    if num_chunks <= 1:
        future = executor.submit(_read_file_into_buffer, path, pin_memory)
        return future.result

    buffer = torch.empty(size, dtype=torch.uint8, pin_memory=pin_memory)
    view = memoryview(buffer.numpy())
    futures = [
        executor.submit(_read_range_into_view, path, view, start, end)
        for start, end in _cooperative_chunk_ranges(size, num_chunks)
    ]

    def result() -> torch.Tensor:
        first_exc: Optional[BaseException] = None
        try:
            for future in futures:
                try:
                    future.result()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            if first_exc is not None:
                raise first_exc
            return buffer
        finally:
            view.release()

    return result


def _submit_shard_stream_to_device(
    executor: concurrent.futures.Executor,
    path: str,
    size: int,
    device: torch.device,
    shard_pool,
    bounce_pool: _PinnedBouncePool,
    max_workers: int,
) -> Callable[[], torch.Tensor]:
    with _allocate_in(shard_pool, device):
        dst = torch.empty(size, dtype=torch.uint8, device=device)
    # Wait for the allocating stream to finish any prior work on recycled
    # MemPool storage before dedicated copy streams write into dst.
    ready_event = torch.cuda.Event()
    ready_event.record(torch.cuda.current_stream(device))
    num_chunks = _cooperative_chunk_count(
        size, min(max_workers, bounce_pool._num_slots)
    )
    futures = [
        executor.submit(
            bounce_pool.stream_file_range,
            path,
            dst,
            start,
            end,
            ready_event=ready_event,
        )
        for start, end in _cooperative_chunk_ranges(size, num_chunks)
    ]

    def result() -> torch.Tensor:
        first_exc: Optional[BaseException] = None
        for future in futures:
            try:
                future.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
        return dst

    return result


def _prepare_shard_buffer(
    *,
    path: str,
    host: Optional[torch.Tensor],
    device: torch.device,
    shard_pool,
    bounce_pool: Optional[_PinnedBouncePool],
) -> torch.Tensor:
    """Allocate a shard buffer on ``device`` (populating it from ``host`` when
    this rank owns the shard and read it into host memory)."""
    with _allocate_in(shard_pool, device):
        if host is not None and bounce_pool is not None:
            buffer = torch.empty(host.numel(), dtype=torch.uint8, device=device)
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(device))
            bounce_pool.copy_host_tensor(host, buffer, ready_event=ready_event)
            return buffer
        if host is not None:
            return host.to(device)
        return torch.empty(os.path.getsize(path), dtype=torch.uint8, device=device)


def _read_safetensors_header(path: str) -> Tuple[dict, int]:
    """The header dict and the byte offset where tensor data starts."""
    header, base, file_size = _read_safetensors_header_dict(path)
    _check_safetensors_layout(header, data_bytes=file_size - base, path=path)
    return header, base


def _check_safetensors_layout(header: dict, *, data_bytes: int, path: str) -> None:
    """Reject what safetensors rejects: invalid metadata, a size that does not
    match the shape and dtype, and tensors that overlap, leave gaps or do not
    fill the data section."""
    spans = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"{path}: {name} metadata must be a JSON object")
        dtype = info.get("dtype")
        if dtype not in _SAFETENSORS_DTYPES:
            raise ValueError(f"{path}: {name} has unsupported dtype {dtype!r}")
        shape = info.get("shape")
        if not isinstance(shape, list) or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0
            for dim in shape
        ):
            raise ValueError(f"{path}: {name} has invalid shape {shape!r}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in offsets
            )
        ):
            raise ValueError(f"{path}: {name} has invalid data_offsets {offsets!r}")
        start, end = offsets
        if start > end or end > data_bytes:
            raise ValueError(
                f"{path}: {name} data_offsets [{start}, {end}] out of range "
                f"for {data_bytes} data bytes"
            )
        per_element = _SAFETENSORS_VALUES_PER_ELEMENT.get(dtype, 1)
        if per_element > 1 and (not shape or shape[-1] % per_element != 0):
            raise ValueError(
                f"{path}: {name} shape {shape} last dim must be divisible by "
                f"{per_element} for {dtype}"
            )
        values = math.prod(shape)
        nbytes = values // per_element * _SAFETENSORS_DTYPES[dtype].itemsize
        if values % per_element or end - start != nbytes:
            raise ValueError(
                f"{path}: {name} spans {end - start} bytes, but shape "
                f"{shape} of {dtype} needs {nbytes}"
            )
        spans.append((start, end, name))
    position = 0
    for start, end, name in sorted(spans):
        if start != position:
            raise ValueError(
                f"{path}: {name} starts at data byte {start}, expected {position}"
            )
        position = end
    if position != data_bytes:
        raise ValueError(f"{path}: tensors cover {position} of {data_bytes} bytes")


def _safetensors_views(
    buffer: torch.Tensor, header: dict, base: int
) -> Dict[str, torch.Tensor]:
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = buffer[base + start : base + end]
        dtype = _SAFETENSORS_DTYPES[info["dtype"]]
        shape = list(info["shape"])
        if shape:
            shape[-1] //= _SAFETENSORS_VALUES_PER_ELEMENT.get(info["dtype"], 1)
        try:
            tensor = raw.view(dtype)
        except RuntimeError:
            # A misaligned offset cannot be reinterpreted in place.
            tensor = raw.clone().view(dtype)
        tensors[name] = tensor.reshape(shape)
    return tensors


def cooperative_safetensors_weights_iterator(
    hf_weights_files: List[str],
    *,
    max_workers: int,
    rank: int,
    world_size: int,
    device: torch.device,
    broadcast: Callable[[torch.Tensor, int], object],
    max_inflight_bytes: Optional[int] = None,
    drop_cache_after_load: bool = False,
    cpu_group: Optional[Any] = None,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Split the shards over a group of ranks that load the same checkpoint.

    Rank ``i % world_size`` reads shard ``i`` (splitting large shards into
    aligned contiguous chunks across independent file descriptors) and streams
    it to ``device`` through small reusable pinned bounce buffers;
    ``broadcast(buffer, src)`` hands it to the other ranks, so host memory sees
    each shard once per group instead of once per rank. Every rank must consume
    the iterator in full: each shard is one collective. Tensors are views of the
    device copy of their shard. At most ``max_workers + 1`` own shards are read
    ahead, and no more than ``max_inflight_bytes`` of host read-ahead unless a
    single shard is larger.
    """
    if not hf_weights_files:
        return
    is_cuda = device.type == "cuda"
    # Owners go by position, so every rank needs the same order;
    # SGLANG_SORT_WEIGHT_FILES staggers the file list per rank.
    hf_weights_files = sorted(hf_weights_files)
    owners = [i % world_size for i in range(len(hf_weights_files))]
    own_files = collections.deque(
        path for path, owner in zip(hf_weights_files, owners) if owner == rank
    )
    max_shard_bytes = 0
    # A private pool keeps other tensors out of the shard copies' segments; one that
    # landed there would keep a whole freed segment from going back to the KV pool.
    shard_pool = None
    bounce_pool = None
    pending_exc: Optional[BaseException] = None
    try:
        try:
            max_shard_bytes = max(os.path.getsize(p) for p in hf_weights_files)
            shard_pool = torch.cuda.MemPool() if is_cuda else None
            bounce_slots = min(max(1, max_workers), _COOPERATIVE_MAX_BOUNCE_SLOTS)
            bounce_pool = (
                _PinnedBouncePool(device, bounce_slots, _COOPERATIVE_BOUNCE_BYTES)
                if is_cuda and own_files
                else None
            )
        except Exception as exc:
            pending_exc = exc

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            reads: collections.deque = collections.deque()
            inflight_bytes = 0

            def read_ahead():
                nonlocal inflight_bytes
                while own_files and len(reads) <= max_workers:
                    # When streaming directly to GPU, keep at most one owned
                    # shard in flight per rank instead of spilling extra shards
                    # into pageable host memory (which adds a host->bounce copy).
                    if is_cuda and reads and reads[0][2]:
                        return
                    size = os.path.getsize(own_files[0])
                    if (
                        reads
                        and max_inflight_bytes is not None
                        and inflight_bytes + size > max_inflight_bytes
                    ):
                        return
                    path = own_files.popleft()
                    if (
                        bounce_pool is not None
                        and not reads
                        and _has_gpu_stream_headroom(device, size, max_shard_bytes)
                    ):
                        read = _submit_shard_stream_to_device(
                            executor,
                            path,
                            size,
                            device,
                            shard_pool,
                            bounce_pool,
                            max_workers,
                        )
                        reads.append((size, read, True))
                        return
                    read = _submit_shard_read(executor, path, size, False, max_workers)
                    reads.append((size, read, False))
                    inflight_bytes += size

            if pending_exc is None:
                try:
                    read_ahead()
                except Exception as exc:
                    pending_exc = exc

            for path, owner in zip(hf_weights_files, owners):
                header = None
                base = 0
                buffer = None
                host = None
                local_exc: Optional[BaseException] = pending_exc
                pending_exc = None
                if local_exc is None:
                    try:
                        header, base = _read_safetensors_header(path)
                        if owner == rank:
                            size, read, on_device = reads.popleft()
                            try:
                                if on_device:
                                    buffer = read()
                                else:
                                    host = read()
                                    inflight_bytes -= size
                            finally:
                                # The closure holds the shard buffer too; the
                                # release below can only return buffers nothing
                                # references.
                                del read
                            if drop_cache_after_load:
                                _drop_file_cache_after_load(path)
                        if buffer is None:
                            buffer = _prepare_shard_buffer(
                                path=path,
                                host=host,
                                device=device,
                                shard_pool=shard_pool,
                                bounce_pool=bounce_pool,
                            )
                        del host
                    except Exception as exc:
                        local_exc = exc

                if cpu_group is not None:
                    err_flag = torch.tensor(
                        [1 if local_exc is not None else 0], dtype=torch.int32
                    )
                    torch.distributed.all_reduce(
                        err_flag, op=torch.distributed.ReduceOp.MAX, group=cpu_group
                    )
                    if err_flag.item() != 0:
                        local_err = (
                            f"rank {rank}: {type(local_exc).__name__}: {local_exc}"
                            if local_exc is not None
                            else None
                        )
                        errors: List[Optional[str]] = [None] * world_size
                        torch.distributed.all_gather_object(
                            errors, local_err, group=cpu_group
                        )
                        if local_exc is not None:
                            raise local_exc
                        first_remote_err = next(
                            (e for e in errors if e is not None), None
                        )
                        raise RuntimeError(
                            f"Cooperative weight load aborted for {path}: "
                            f"{first_remote_err}"
                        )
                elif local_exc is not None:
                    raise local_exc

                # TODO(@yz-wqf): Pipeline reads, broadcasts, and yields at sub-shard
                # (chunk / tensor-group) granularity instead of whole-shard barriers:
                # this overlaps I/O and collectives with Python load_weights() for
                # checkpoints with tens of thousands of small tensors, and decouples
                # peak GPU staging VRAM from single-shard size when VRAM is tight.
                # TODO(@yz-wqf): Support direct object-storage streaming (S3/GCS)
                # without FUSE mounts and expand opt-in beyond explicitly decorated
                # @streams_checkpoint_weights models.
                broadcast(buffer, owner)
                # A view kept past the next yield pins the whole shard copy; loaders
                # copy tensors they keep when marked as backed by reused buffers.
                setattr(buffer.untyped_storage(), RUNAI_STREAMER_TENSOR_ATTR, True)
                views = _safetensors_views(buffer, header=header, base=base)
                del buffer
                for name in sorted(views):
                    tensor = views.pop(name)
                    setattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, True)
                    yield name, tensor
                    del tensor
                if owner == rank:
                    # Start streaming the next owned shard after this shard's GPU
                    # copy is freed, so VRAM headroom reflects the freed shard.
                    try:
                        read_ahead()
                    except Exception as exc:
                        pending_exc = exc
            if pending_exc is not None:
                raise pending_exc
    finally:
        if bounce_pool is not None:
            bounce_pool.close()
            bounce_pool = None
        if is_cuda:
            _release_cached_pinned_memory()
        # Dropping the pool lets the next empty_cache() return its segments, once the
        # model holds no more views of the shard copies.
        shard_pool = None
        # TODO(perf): weight loaders fed device tensors leave freed temporaries cached,
        # where a model built next (a NextN draft) can pin partly used segments that
        # the KV pool then cannot have; an empty_cache() here would prevent it.


def _allocate_in(pool, device: torch.device):
    if pool is None:
        return contextlib.nullcontext()
    return torch.cuda.use_mem_pool(pool, device)


def _release_cached_pinned_memory() -> None:
    """Return the caching host allocator's free pinned blocks to the system."""
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_host_cache"):
        torch.accelerator.empty_host_cache()
    elif hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


def buffered_multi_thread_safetensors_weights_iterator(
    hf_weights_files: List[str],
    max_workers: int,
    disable_mmap: bool = False,
    prefetch: bool = False,
    prefetch_num_threads: int = 4,
    drop_cache_after_load: bool = False,
    max_inflight_bytes: Optional[int] = None,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Multi-threaded safetensor loader with bounded memory via a sliding window.

    At most (max_workers + 1) shard files are in-flight at any time:
    max_workers loading concurrently + 1 prefetched and ready to yield.
    Peak CPU RAM ≈ (max_workers + 2) × shard_file_size.
    ``max_inflight_bytes`` also caps the summed size of the files submitted
    but not yet handed out; one file is always admitted, even above the cap.
    Peak RAM is a small multiple of max(cap, largest shard): the shard being
    yielded is not counted, and with ``disable_mmap`` a shard is held as
    bytes and then as tensors (measured 2-3x with ``disable_mmap``).
    """
    prefetch_handle = None
    if prefetch and not disable_mmap:
        prefetch_handle = _prefetch_all_checkpoints(
            sorted(hf_weights_files), num_threads=prefetch_num_threads
        )
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )

    def _load_file(st_file: str):
        if disable_mmap:
            with open(st_file, "rb") as f:
                result = safetensors.torch.load(f.read())
        else:
            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                result = {k: f.get_tensor(k) for k in f.keys()}
        return result

    # Sliding window: max_workers loading + 1 prefetched.
    buffer_size = max_workers + 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        file_iter = iter(hf_weights_files)
        pending: collections.deque = collections.deque()

        next_file = next(file_iter, None)
        inflight_bytes = 0

        def fill_window():
            nonlocal next_file, inflight_bytes
            while next_file is not None and len(pending) < buffer_size:
                size = os.path.getsize(next_file)
                if (
                    max_inflight_bytes is not None
                    and pending
                    and inflight_bytes + size > max_inflight_bytes
                ):
                    break
                pending.append(
                    (next_file, size, executor.submit(_load_file, next_file))
                )
                inflight_bytes += size
                next_file = next(file_iter, None)

        fill_window()

        with tqdm(
            total=len(hf_weights_files),
            desc="Multi-thread loading shards",
            disable=not enable_tqdm,
            bar_format=BAR_FORMAT,
            position=tqdm._get_free_pos(),
        ) as pbar:
            while pending:
                st_file, size, future = pending.popleft()
                state_dict = future.result()
                del future  # let GC reclaim the Future's internal result

                # Replenish the window.
                inflight_bytes -= size
                fill_window()

                for name in sorted(state_dict.keys()):
                    yield name, state_dict[name]
                del state_dict
                if drop_cache_after_load:
                    # DONTNEED reduces page-cache pressure after copying weights,
                    # but later mmap-backed tensor access may fault pages again.
                    _drop_file_cache_after_load(st_file)
                pbar.update(1)
    if prefetch_handle is not None:
        prefetch_handle.stop()


def _load_pt_file(bin_file: str) -> dict:
    """Load a PyTorch checkpoint file with weights_only=True (no pickle execution)."""
    return torch.load(bin_file, map_location="cpu", weights_only=True)


def pt_weights_iterator(
    hf_weights_files: List[str],
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model bin/pt files."""
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    for bin_file in tqdm(
        hf_weights_files,
        desc="Loading pt checkpoint shards",
        disable=not enable_tqdm,
        bar_format=BAR_FORMAT,
        position=tqdm._get_free_pos(),
    ):
        state = _load_pt_file(bin_file)
        yield from state.items()
        del state


def multi_thread_pt_weights_iterator(
    hf_weights_files: List[str],
    max_workers: int,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Multi-Thread iterate over the weights in the model bin/pt files."""
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_load_pt_file, bin_file) for bin_file in hf_weights_files
        ]

        if enable_tqdm:
            futures_iter = tqdm(
                concurrent.futures.as_completed(futures),
                total=len(hf_weights_files),
                desc="Multi-thread loading pt checkpoint shards",
                disable=not enable_tqdm,
                bar_format=BAR_FORMAT,
            )
        else:
            futures_iter = concurrent.futures.as_completed(futures)

        for future in futures_iter:
            state = future.result()
            yield from state.items()


def get_gguf_extra_tensor_names(
    gguf_file: str, gguf_to_hf_name_map: Dict[str, str]
) -> List[str]:
    import gguf

    reader = gguf.GGUFReader(gguf_file)
    expected_gguf_keys = set(gguf_to_hf_name_map.keys())
    exact_gguf_keys = set([tensor.name for tensor in reader.tensors])
    extra_keys = expected_gguf_keys - exact_gguf_keys
    return [gguf_to_hf_name_map[key] for key in extra_keys]


def gguf_quant_weights_iterator(
    gguf_file: str, gguf_to_hf_name_map: Dict[str, str]
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """
    Iterate over the quant weights in the model gguf files and convert
    them to torch tensors
    """

    import gguf

    reader = gguf.GGUFReader(gguf_file)

    # MoE expert weight name patterns
    MOE_WEIGHT_PATTERNS = {
        "ffn_gate_exps": "gate_proj",  # gate projection
        "ffn_up_exps": "up_proj",  # up projection
        "ffn_down_exps": "down_proj",  # down projection
    }

    # First pass: yield weight types
    for tensor in reader.tensors:
        weight_type = tensor.tensor_type
        tensor_name = tensor.name

        # Check if this is a MoE expert weight (packed format)
        is_moe_weight = any(
            pattern in tensor_name for pattern in MOE_WEIGHT_PATTERNS.keys()
        )

        if is_moe_weight:
            # MoE weights need special handling - extract layer_id and weight type
            # Format: blk.{layer_id}.ffn_gate_exps.weight
            import re

            match = re.match(r"blk\.(\d+)\.(ffn_\w+_exps)\.weight", tensor_name)
            if match:
                layer_id = int(match.group(1))
                weight_pattern = match.group(2)
                hf_weight_name = MOE_WEIGHT_PATTERNS.get(weight_pattern)

                if hf_weight_name and weight_type.name != "F32":
                    # Yield weight type for each expert
                    weight = tensor.data
                    num_experts = weight.shape[0]
                    for expert_id in range(num_experts):
                        hf_name = f"model.layers.{layer_id}.mlp.experts.{expert_id}.{hf_weight_name}.qweight_type"
                        yield hf_name, torch.tensor(weight_type)
        elif tensor_name in gguf_to_hf_name_map:
            # Normal weight handling
            name = gguf_to_hf_name_map[tensor_name]

            if weight_type.name != "F32":
                weight_type_name = name.replace("weight", "qweight_type")
                yield weight_type_name, torch.tensor(weight_type)

    # Second pass: yield actual weights
    for tensor in reader.tensors:
        weight = tensor.data
        weight_type = tensor.tensor_type
        tensor_name = tensor.name

        # Check if this is a MoE expert weight (packed format)
        is_moe_weight = any(
            pattern in tensor_name for pattern in MOE_WEIGHT_PATTERNS.keys()
        )

        if is_moe_weight:
            # MoE weights: split packed format into individual expert weights
            import re

            match = re.match(r"blk\.(\d+)\.(ffn_\w+_exps)\.weight", tensor_name)
            if match:
                layer_id = int(match.group(1))
                weight_pattern = match.group(2)
                hf_weight_name = MOE_WEIGHT_PATTERNS.get(weight_pattern)

                if hf_weight_name:
                    # Packed format: [num_experts, ...]
                    num_experts = weight.shape[0]
                    for expert_id in range(num_experts):
                        expert_weight = weight[expert_id]

                        if weight_type.name != "F32":
                            hf_name = f"model.layers.{layer_id}.mlp.experts.{expert_id}.{hf_weight_name}.qweight"
                        else:
                            hf_name = f"model.layers.{layer_id}.mlp.experts.{expert_id}.{hf_weight_name}.weight"

                        yield hf_name, torch.tensor(expert_weight)
        elif tensor_name in gguf_to_hf_name_map:
            # Normal weight handling
            name = gguf_to_hf_name_map[tensor_name]

            if weight_type.name != "F32":
                name = name.replace("weight", "qweight")
            param = torch.tensor(weight)
            if weight_type == gguf.GGMLQuantizationType.BF16:
                # gguf-py exposes BF16 data as raw bytes.
                param = param.view(torch.bfloat16)
            yield name, param


def supports_quantized_rl_reload(func: Callable) -> Callable:
    """Allow FlashRL to defer FP8 parameter writes until this method returns.

    Checkpoint names must use the parameter names or QKV/gate-up aliases supported
    by QuantizedRLModelLoader. FP8 writes must go through param.weight_loader;
    the method must not read their values afterward, and source tensors must
    remain unchanged until return. Non-FP8 parameters are loaded immediately.
    """
    func._supports_quantized_rl_reload = func
    return func


def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        # Sometimes scalar values aren't considered tensors with shapes
        # so if both param and loaded_weight are a scalar,
        # "broadcast" instead of copy
        param.data.fill_(loaded_weight.item())
    else:
        assert param.size() == loaded_weight.size(), (
            f"Attempted to load weight ({loaded_weight.size()}) "
            f"into parameter ({param.size()})"
        )
        param.data.copy_(loaded_weight)


if TYPE_CHECKING:
    from sglang.srt.layers.linear import LinearParallelGroup


LoaderFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def sharded_weight_loader(
    shard_axis: int,
    tp_rank_getter=None,
    *,
    parallel_group: Optional["LinearParallelGroup"] = None,
) -> LoaderFunction:
    """Create a weight loader with placement frozen in its construction scope.

    Without a group selection, retain the attention rank and legacy CPU padding
    width. An explicit rank getter is evaluated once when creating the loader.
    """
    if parallel_group is not None:
        if tp_rank_getter is not None:
            raise ValueError("parallel_group cannot be combined with tp_rank_getter")
        from sglang.srt.layers.linear import resolve_linear_parallel_group

        tp_rank, tp_size = resolve_linear_parallel_group(parallel_group)
    else:
        tp_rank = (
            tp_rank_getter()
            if tp_rank_getter is not None
            else get_parallel().attn_tp_rank
        )
        tp_size = get_parallel().tp_size

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        shard_size = param.data.shape[shard_axis]
        start_idx = tp_rank * shard_size

        if (
            is_cpu()
            and (
                loaded_weight.size(0) % tp_size != 0
                or loaded_weight.size(0) < tp_size * shard_size
            )
            and loaded_weight.dim() == 1
        ):
            param_data = param.data  # view copy on param for uneven padding
            param_data, loaded_weight = narrow_padded_param_and_loaded_weight(
                param_data,
                loaded_weight,
                0,  # param_data_start
                start_idx,
                shard_axis,
                shard_size,
            )
            return default_weight_loader(param_data, loaded_weight)
        else:
            loaded_weight = loaded_weight.narrow(shard_axis, start_idx, shard_size)
            return default_weight_loader(param, loaded_weight)

    return loader


def composed_weight_loader(
    loader: LoaderFunction, fn: Callable[[torch.Tensor], torch.Tensor]
) -> LoaderFunction:
    """Create a weight loader that post-processes the weights after loading"""

    def composed_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        loader(param, loaded_weight)
        param.data.copy_(fn(param))
        return

    return composed_loader


def runai_safetensors_weights_iterator(
    hf_weights_files: List[str],
    is_distributed: bool = False,
    device: str = "cpu",
    load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model safetensor files."""
    from runai_model_streamer import SafetensorsStreamer

    # RunAI's distributed mode spans the whole world; a stage-local draft load
    # must stream independently to avoid waiting for the other PP stages.
    if load_group is None or (
        load_group is not _DEFAULT_LOAD_GROUP
        and torch.distributed.is_initialized()
        and load_group.world_size != torch.distributed.get_world_size()
    ):
        is_distributed = False
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    device = device if is_distributed and (is_cuda_alike() or is_xpu()) else "cpu"

    with SafetensorsStreamer() as streamer:
        streamer.stream_files(
            hf_weights_files,
            device=device,
            is_distributed=is_distributed,
        )
        total_tensors = sum(
            len(tensors_meta)
            for tensors_meta in streamer.files_to_tensors_metadata.values()
        )

        tensor_iter = tqdm(
            streamer.get_tensors(),
            total=total_tensors,
            desc="Loading safetensors using Runai Model Streamer",
            bar_format=BAR_FORMAT,
            disable=not enable_tqdm,
            mininterval=2,
        )

        for name, tensor in tensor_iter:
            setattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, True)
            # Views and detach() share storage but do not inherit tensor attributes.
            setattr(tensor.untyped_storage(), RUNAI_STREAMER_TENSOR_ATTR, True)
            yield name, tensor


def set_runai_streamer_env(load_config: LoadConfig):
    if load_config.model_loader_extra_config:
        extra_config = load_config.model_loader_extra_config

        if "concurrency" in extra_config and isinstance(
            extra_config.get("concurrency"), int
        ):
            os.environ["RUNAI_STREAMER_CONCURRENCY"] = str(
                extra_config.get("concurrency")
            )

        if "memory_limit" in extra_config and isinstance(
            extra_config.get("memory_limit"), int
        ):
            os.environ["RUNAI_STREAMER_MEMORY_LIMIT"] = str(
                extra_config.get("memory_limit")
            )

    runai_streamer_s3_endpoint = os.getenv("RUNAI_STREAMER_S3_ENDPOINT")
    aws_endpoint_url = os.getenv("AWS_ENDPOINT_URL")
    if runai_streamer_s3_endpoint is None and aws_endpoint_url is not None:
        os.environ["RUNAI_STREAMER_S3_ENDPOINT"] = aws_endpoint_url


@torch.no_grad()
def initialize_capture_safe_weights(
    model: torch.nn.Module,
    value: float = CAPTURE_SAFE_WEIGHT_SENTINEL,
) -> None:
    """Fill floating-point parameters with finite values for graph warmup.

    Persistent buffers are intentionally left intact: unlike parameters, they
    are not guaranteed to be replaced by ``model.load_weights()``.
    """
    for param in model.parameters():
        if torch.is_floating_point(param):
            param.fill_(value)


def initialize_dummy_weights(
    model: torch.nn.Module,
    low: float = -1e-3,
    high: float = 1e-3,
    seed: int = 1234,
) -> None:
    """Initialize model weights with random values.

    The model weights must be randomly initialized for accurate performance
    measurements. Additionally, the model weights should not cause NaNs in the
    forward pass. We empirically found that initializing the weights with
    values between -1e-3 and 1e-3 works well for most models.

    We use per-parameter random seed, so that dummy weights are consistent,
    even if the model is partitioned across multiple devices. When the seed
    is fixed, the random values generated by this function only depends on
    the parameter's number of elements and its data type.
    """
    for name, param in model.state_dict().items():
        # UE8M0 MXFP8 block scales (uint8): 127 is 2**0. Left at zero, every
        # MXFP8 weight scales to 2**-127.
        if name.endswith("weight_scale_inv") and param.dtype == torch.uint8:
            param.fill_(127)
            continue
        if torch.is_floating_point(param):
            # Neutral FP4 global scales keep fused gate/up projections compatible.
            if name.endswith(("weight_scale_inv", "weight_scale_2")):
                param.fill_(1.0)
                continue
            # A unit SSMax factor (s = 0, b = 1); the DSA indexer rejects non-positive ones.
            if name.endswith(("ssmax_scaling_s", "ssmax_scaling_b")):
                param.fill_(1.0 if name.endswith("_b") else 0.0)
                continue
            generator = torch.Generator(device=param.data.device)
            generator.manual_seed(seed)
            # Tensor subclasses such as MXFP8 wrappers expose a low-bit raw
            # storage dtype through `.data`, but their wrapper `uniform_` also
            # updates side tensors such as block scales.
            if torch.finfo(param.dtype).bits < 16:
                # uniform_ doesn't support < 16-bit datatypes (FP8)
                dtype = param.data.dtype
                tmp_param = param.data.to(torch.float16)
                tmp_param = tmp_param.uniform_(low, high, generator=generator).to(dtype)
                param.data.copy_(tmp_param)
            else:
                param.uniform_(low, high, generator=generator)


def maybe_remap_kv_scale_name(name: str, params_dict: dict) -> Optional[str]:
    """Remap the name of FP8 k/v_scale parameters.

    This function handles the remapping of FP8 k/v_scale parameter names.
    It detects if the given name ends with a suffix and attempts to remap
    it to the expected name format in the model. If the remapped name is not
    found in the params_dict, a warning is printed and None is returned.

    Args:
        name (str): The original loaded checkpoint parameter name.
        params_dict (dict): Dictionary containing the model's named parameters.

    Returns:
        str: The remapped parameter name if successful, or the original name
             if no remapping is needed.
        None: If the remapped name is not found in params_dict.
    """
    # ModelSlim: map FA parameters to the installed MLA/GQA attention scheme.
    stem, _, parameter = name.rpartition(".")
    prefix, _, component = stem.rpartition(".")
    if parameter in ("scale", "offset") and component in ("fa_q", "fa_k", "fa_v"):
        for attention in ("attn_mqa", "attn"):
            remapped_name = f"{prefix}.{attention}.{component}_{parameter}"
            if remapped_name in params_dict:
                return remapped_name
        return None

    if name.endswith(".kv_scale"):
        print_warning_once(
            "DEPRECATED. Found kv_scale in the checkpoint. "
            "This format is deprecated in favor of separate k_scale and "
            "v_scale tensors and will be removed in a future release. "
            "Functionally, we will remap kv_scale to k_scale and duplicate "
            "k_scale to v_scale"
        )
        # NOTE: we remap the deprecated kv_scale to k_scale
        remapped_name = name.replace(".kv_scale", ".attn.k_scale")
        if remapped_name not in params_dict:
            print_warning_once(
                f"Found kv_scale in the checkpoint (e.g. {name}), "
                "but not found the expected name in the model "
                f"(e.g. {remapped_name}). kv_scale is "
                "not loaded."
            )
            return None
        return remapped_name

    possible_scale_names = [".k_scale", ".v_scale"]
    # Patterns where modelopt stores scales under k_proj/v_proj
    # but the model expects them under attn (RadixAttention)
    modelopt_attn_prefixes = [".self_attn.", ".mixer."]
    for scale_name in possible_scale_names:
        if name.endswith(scale_name):
            # Check if this is a modelopt-style scale under k_proj/v_proj
            matched_prefix = None
            for attn_prefix in modelopt_attn_prefixes:
                if f"{attn_prefix}{scale_name[1]}_proj{scale_name}" in name:
                    matched_prefix = attn_prefix
                    break

            if matched_prefix is not None:
                remapped_name = name.replace(
                    f"{matched_prefix}{scale_name[1]}_proj{scale_name}",
                    f"{matched_prefix}attn{scale_name}",
                )
            else:
                remapped_name = name.replace(scale_name, f".attn{scale_name}")
            if remapped_name not in params_dict:
                print_warning_once(
                    f"Found {scale_name} in the checkpoint (e.g. {name}), "
                    "but not found the expected name in the model "
                    f"(e.g. {remapped_name}). {scale_name} is "
                    "not loaded."
                )
                return None
            return remapped_name

    quark_scale_names = {
        ".q_proj.output_scale": ".attn.q_scale",
        ".k_proj.output_scale": ".attn.k_scale",
        ".v_proj.output_scale": ".attn.v_scale",
        "self_attn.prob_output_scale": ".attn.prob_scale",
    }
    for quark_scale_name, sglang_scale_name in quark_scale_names.items():
        if name.endswith(quark_scale_name):
            return name.replace(quark_scale_name, sglang_scale_name)

    # If there were no matches, return the untouched param name
    return name


# Adapted from https://github.com/vllm-project/vllm/blob/68ad4e3a8d8a66fb2a43be57471ee13a8bec4ec0/vllm/model_executor/layers/quantization/schema.py
class KVCacheQuantSchema(BaseModel):
    dtype: str
    # Each key is a TP rank. Each value is a dictionary mapping a TP rank's
    # layer indices to their per-tensor KV cache scaling factor.
    # TODO: Consider pulling this and its validation methods out into its
    # own schema class (tricky as its members are variable)
    scaling_factor: Dict[int, Dict[int, float]]

    @model_validator(mode="after")
    def check_is_fp8(self) -> "KVCacheQuantSchema":
        assert self.dtype == "float8_e4m3fn", (
            "Loaded scaling factors intended for KV cache dtype = "
            f"{self.dtype} rather than float8_e4m3fn!"
        )
        return self

    @model_validator(mode="after")
    def check_tp_ranks(self, info: ValidationInfo) -> "KVCacheQuantSchema":
        context = info.context
        if context:
            tp_size = context["tp_size"]
            num_hidden_layers = context["num_hidden_layers"]
            assert len(self.scaling_factor) == tp_size, (
                f"Loaded dictionary has TP size {len(self.scaling_factor)} "
                f"but LLM engine is currently running with TP size {tp_size}."
            )
            for tp_rank, layer_maps in self.scaling_factor.items():
                assert len(layer_maps) == num_hidden_layers, (
                    f"KV cache scales map for TP rank {tp_rank} is malformed. "
                    f"Expected {num_hidden_layers} layers, got "
                    f"{len(layer_maps)}."
                )
            for i in range(tp_size):
                assert i in self.scaling_factor, (
                    f"KV cache scales map for TP rank {i} not found."
                )
        return self

    @model_validator(mode="after")
    def check_current_rank(self, info: ValidationInfo) -> "KVCacheQuantSchema":
        context = info.context
        if context:
            tp_rank = context["tp_rank"]
            num_hidden_layers = context["num_hidden_layers"]
            layer_scales_map = self.scaling_factor[tp_rank]
            for i in range(num_hidden_layers):
                assert i in layer_scales_map, (
                    f"Could not find KV cache scales for layer {i} in "
                    f"TP rank {tp_rank}."
                )
        return self


class QuantParamSchema(BaseModel):
    # TODO: Generalize and extend with more fields
    # (e.g. weights/activations params) once functionality is enabled
    model_config = ConfigDict(protected_namespaces=())
    model_type: Optional[str]
    kv_cache: KVCacheQuantSchema

    @model_validator(mode="after")
    def check_model_type(self, info: ValidationInfo) -> "QuantParamSchema":
        context = info.context
        if context:
            model_type = context.get("model_type", None)
            if model_type is not None:
                assert model_type == self.model_type, (
                    f"Model type is {model_type} but loaded "
                    f"scaling factors belonging to different "
                    f"model type {self.model_type}!"
                )
        return self


def kv_cache_scales_loader(
    filename: str,
    tp_rank: int,
    tp_size: int,
    num_hidden_layers: int,
    model_type: Optional[str],
) -> Iterable[Tuple[int, float]]:
    """
    A simple utility to read in KV cache scaling factors that have been
    previously serialized to disk. Used by the model to populate the appropriate
    KV cache scaling factors. The serialization should represent a dictionary
    whose keys are the TP ranks and values are another dictionary mapping layers
    to their KV cache scaling factors.
    """
    try:
        with open(filename) as f:
            context = {
                "model_type": model_type,
                "num_hidden_layers": num_hidden_layers,
                "tp_rank": tp_rank,
                "tp_size": tp_size,
            }
            schema_dct = json.load(f)
            schema = QuantParamSchema.model_validate(schema_dct, context=context)
            layer_scales_map = schema.kv_cache.scaling_factor[tp_rank]
            return layer_scales_map.items()
    except FileNotFoundError:
        logger.error("File or directory '%s' not found.", filename)
    except json.JSONDecodeError:
        logger.error("Error decoding JSON in file '%s'.", filename)
    except Exception:
        logger.error("An error occurred while reading '%s'.", filename)
    # This section is reached if and only if any of the excepts are hit
    # Return an empty iterable (list) => no KV cache scales are loaded
    # which ultimately defaults to 1.0 scales
    logger.warning(
        "Defaulting to KV cache scaling factors = 1.0 for all "
        "layers in TP rank %d as an error occurred during loading.",
        tp_rank,
    )
    return []


def get_actual_shard_size(shard_size, weight_start, weight_end):
    if weight_end < weight_start:
        return 0

    return min(shard_size, weight_end - weight_start)


def reset_param_data_if_needed(param_data, dim, start, length):
    if length == 0:
        return

    assert length > 0, f"Length should be positive, but got {length}"

    param_data.narrow(dim, start, length).zero_()
    return


def narrow_padded_param_and_loaded_weight(
    param_data,
    loaded_weight,
    param_data_start,
    weight_start,
    dim,
    shard_size,
    narrow_weight=True,
):
    actual_shard_size = get_actual_shard_size(
        shard_size, weight_start, loaded_weight.size(dim)
    )

    if narrow_weight:
        if actual_shard_size > 0:
            loaded_weight = loaded_weight.narrow(dim, weight_start, actual_shard_size)
        else:
            # No real data to load; create a dummy tensor filled with zeros
            loaded_weight = torch.zeros_like(
                param_data.narrow(dim, param_data_start, actual_shard_size)
            )

    # [Note] Reset padded weights to zero.
    # If the actual shard size is less than the shard size, we need to reset
    # the padded param_data to zero and then copy the loaded_weight into it.
    reset_param_data_if_needed(
        param_data,
        dim,
        param_data_start + actual_shard_size,
        shard_size - actual_shard_size,
    )

    param_data = param_data.narrow(dim, param_data_start, actual_shard_size)

    return param_data, loaded_weight


def pad_loaded_weight(loaded_weight, output_dim, output_sizes):
    # This function is for padding zeros when loaded_weight is less than output_sizes.
    # Most cases, sum(output_sizes) = loaded_weight.size(output_dim),
    # while in some TP cases like TP6, output_sizes will be padded, thus loaded_weight needs padding.
    total_output_size = sum(output_sizes)
    raw_output_size = loaded_weight.size(output_dim)
    if total_output_size > raw_output_size:
        loaded_weight_pad = []
        weight_split_size = [
            int(output_size / total_output_size * raw_output_size)
            for output_size in output_sizes
        ]
        assert sum(weight_split_size) == raw_output_size, (
            f"Padding the loaded weight failed due to sizes are not divisible cleanly from {output_sizes} to {raw_output_size}"
        )

        split_weight = loaded_weight.split_with_sizes(weight_split_size, dim=output_dim)
        for i, output_size in enumerate(output_sizes):
            pad_size = output_size - weight_split_size[i]
            target_pad_shape = list(loaded_weight.size())
            target_pad_shape[output_dim] = pad_size
            pad_tensor = torch.zeros(target_pad_shape).to(loaded_weight.dtype)
            loaded_weight_pad.append(
                torch.cat([split_weight[i], pad_tensor], dim=output_dim)
            )
        return torch.cat(loaded_weight_pad, dim=output_dim)
    else:
        return loaded_weight


def resolve_expert_param_name(
    name: str, params_dict: Dict[str, torch.nn.Parameter]
) -> Optional[str]:
    """The registered parameter an expert checkpoint tensor loads into.

    Mxfp4MoEMethod fuses the experts into `w13_weight` / `w2_weight` while
    compressed-tensors names the packed tensor `weight_packed`; a scheme that
    registers the packed name, such as NPU's MXFP4 MoE, matches before the
    rename. Returns None when no parameter claims the tensor.
    """
    if name in params_dict:
        return name
    unpacked = name.replace("weight_packed", "weight")
    return unpacked if unpacked in params_dict else None
