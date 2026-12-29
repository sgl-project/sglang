# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/weight_utils.py

"""Utilities for downloading and initializing model weights."""

import collections
import concurrent.futures
import contextlib
import ctypes
import fnmatch
import glob
import hashlib
import itertools
import json
import logging
import math
import os
import re
import struct
import sys
import tempfile
import threading
from pathlib import Path
from typing import (
    TYPE_CHECKING,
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
import msgspec
import numpy as np
import psutil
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
from sglang.srt.model_loader.gpu_staging import GpuStagingReader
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


def probe_routed_expert_weight_dtype(
    model_path: str, weights_path: Optional[str] = None
) -> Optional[str]:
    """Return the safetensors dtype string (e.g. ``F8_E4M3``, ``U8``) of one
    routed-expert weight tensor, or ``None`` if no matching key is found.
    Reads only the safetensors header of the relevant shard(s).

    ``weights_path`` is the RunAI object-storage URI when ``model_path`` is its
    metadata-only cache; shard headers are then read from object storage.
    """
    from sglang.srt.utils.runai_utils import (
        is_runai_obj_uri,
        list_safetensors,
        read_safetensors_header,
    )

    if not os.path.isdir(model_path):
        return None
    remote = weights_path if weights_path and is_runai_obj_uri(weights_path) else None

    def _read_header(shard_path: str) -> dict:
        if remote:
            return read_safetensors_header(shard_path)
        with open(shard_path, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            return json.loads(f.read(header_len))

    index_file = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            weight_map = json.load(f).get("weight_map") or {}
        for k, shard in weight_map.items():
            if _ROUTED_EXPERT_KEY_RE.search(k):
                meta = _read_header(os.path.join(remote or model_path, shard)).get(k)
                return meta.get("dtype") if meta else None
        return None

    shards = sorted(
        list_safetensors(remote)
        if remote
        else (str(p) for p in Path(model_path).glob("*.safetensors"))
    )
    for shard_path in shards:
        for k, meta in _read_header(shard_path).items():
            if (
                k != "__metadata__"
                and isinstance(meta, dict)
                and _ROUTED_EXPERT_KEY_RE.search(k)
            ):
                return meta.get("dtype")
    return None


class CheckpointTensorReaders(msgspec.Struct, frozen=True):
    # (name, nbytes) -> (index, count) of this rank among the node's readers, or None.
    rank_of: Callable[[str, int], Optional[Tuple[int, int]]]
    # (name, nbytes) -> whether the node reads the tensor; None if experts are not
    # placed in order, so the node's share cannot be told from the tensor name.
    node_reads: Optional[Callable[[str, int], bool]] = None


# Block size for sequential checkpoint prefetch reads (page cache warming).
_PREFETCH_BLOCK_SIZE = None
_PREFETCH_STOP_TIMEOUT_SECONDS = 60.0
CAPTURE_SAFE_WEIGHT_SENTINEL = 1e-3
# Arbitrary; bounds the float16 buffer of a dummy FP8 fill to 128 MiB.
_DUMMY_FP8_CHUNK_NUMEL = 1 << 26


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
    # Fail fast if the index references shard files missing from the directory
    # listing or from disk (e.g. an incomplete download, or stale FUSE/cache
    # metadata where stat and readdir disagree). For subfolder-scoped loads,
    # only validate the indexed shards that match the requested source patterns.
    if allow_patterns is None:
        files_to_validate = weight_files_in_index
    else:
        files_to_validate = set()
        for f in weight_files_in_index:
            rel_path = os.path.relpath(f, hf_folder).replace(os.sep, "/")
            if any(fnmatch.fnmatch(rel_path, pattern) for pattern in allow_patterns):
                files_to_validate.add(f)

    is_uri = "://" in hf_folder
    norm = (lambda p: p) if is_uri else os.path.abspath

    listed_files = {norm(f) for f in hf_weights_files}
    sorted_files_to_validate = sorted(files_to_validate)
    unlisted_files = [
        f for f in sorted_files_to_validate if norm(f) not in listed_files
    ]
    missing_files = (
        unlisted_files
        if is_uri
        else [f for f in sorted_files_to_validate if not os.path.isfile(f)]
    )
    if missing_files:
        raise RuntimeError(
            f"{index_file} references {len(missing_files)} shard file(s) missing "
            f"from {hf_folder} (incomplete download?): "
            f"{[os.path.basename(f) for f in missing_files]}"
        )
    if unlisted_files:
        raise RuntimeError(
            f"{index_file} references {len(unlisted_files)} shard file(s) that "
            f"pass os.path.isfile() but are missing from the directory listing of "
            f"{hf_folder} (stale FUSE or distributed-cache metadata?): "
            f"{[os.path.basename(f) for f in unlisted_files]}"
        )
    # Filter out any fields that are not found in the index file.
    indexed_files = {norm(f) for f in weight_files_in_index}
    hf_weights_files = [f for f in hf_weights_files if norm(f) in indexed_files]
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


_PREFETCH_RAM_THRESHOLD_PCT = 90


def should_auto_prefetch_checkpoints(files: List[str]) -> bool:
    """Enable prefetch on shared storage when the checkpoint fits in available RAM."""
    if not files:
        return False

    from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes
    from sglang.srt.utils.weight_page_cache_prefetch import (
        _filesystem_type,
        _is_shared_filesystem,
        _mount_table,
    )

    try:
        fs_type = _filesystem_type(files[0], _mount_table())
    except OSError:
        fs_type = None
    is_shared_fs = _is_shared_filesystem(fs_type)

    try:
        total_bytes = sum(os.path.getsize(f) for f in files)
        avail_bytes = host_memory_headroom_bytes()
    except (OSError, RuntimeError):
        logger.debug("Could not size checkpoints or RAM; skipping auto-prefetch.")
        return False

    fits_in_ram = total_bytes <= (_PREFETCH_RAM_THRESHOLD_PCT / 100.0) * avail_bytes
    fs_name = fs_type.upper() if fs_type else "unknown"

    if not is_shared_fs:
        logger.debug(
            "Auto-prefetch disabled: %s is not a shared filesystem. "
            "Pass --weight-loader-prefetch-checkpoints to force it.",
            fs_name,
        )
        return False

    if not fits_in_ram:
        logger.warning(
            "Shared filesystem (%s) detected, but checkpoint (%.2f GiB) "
            "exceeds %d%% of available RAM (%.2f GiB); skipping auto-prefetch.",
            fs_name,
            total_bytes / 1024**3,
            _PREFETCH_RAM_THRESHOLD_PCT,
            avail_bytes / 1024**3,
        )
        return False

    logger.info(
        "Shared filesystem (%s) detected; enabling checkpoint prefetch (%.2f GiB / %.2f GiB available). "
        "Pass --no-weight-loader-prefetch-checkpoints to disable.",
        fs_name,
        total_bytes / 1024**3,
        avail_bytes / 1024**3,
    )
    return True


def _prefetch_checkpoint_file(
    file_path: str,
    cancel_event: Optional[threading.Event] = None,
    select: Optional[Callable[[str, int], bool]] = None,
) -> None:
    """Prefetch a checkpoint file into the OS page cache.

    Reads the file, or only the tensors ``select(name, nbytes)`` picks,
    sequentially in 16 MB blocks so the kernel caches its pages before workers
    load the same file via mmap.
    """
    with open(file_path, "rb") as f:
        ranges = [(0, os.fstat(f.fileno()).st_size)]
        if select is not None:
            offsets = _safetensors_offsets(file_path)
            ranges = sorted(r for k, r in offsets.items() if select(k, r[1] - r[0]))
        for start, end in ranges:
            f.seek(start)
            while start < end and (cancel_event is None or not cancel_event.is_set()):
                n = len(f.read(min(_get_prefetch_block_size(), end - start)))
                if not n:
                    break
                start += n


def _safetensors_offsets(path: str) -> Dict[str, Tuple[int, int]]:
    """Return each tensor's byte range in a safetensors file."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return {
        k: tuple(8 + size + o for o in v["data_offsets"]) for k, v in header.items()
    }


_SAFETENSORS_DTYPES = {
    **safetensors.torch._TYPES,
    "F8_E8M0": torch.float8_e8m0fnu,
}


def _read_tensors(
    path: str,
    readers: Optional[CheckpointTensorReaders] = None,
    num_threads: int = 4,
    max_bytes_ahead: int = 1 << 30,
):
    """Yield the tensors of a safetensors file this rank reads, in name order.

    With ``readers`` (EP), each is read with ``pread`` into its own host memory
    by ``num_threads`` threads, at most ``max_bytes_ahead`` ahead of the caller:
    copies to the GPU out of such memory run several times faster than out of a
    mapping of the file. Without, tensors stay mapped views, of which tensor
    parallelism may read only a slice."""
    if readers is None:
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                yield name, f.get_tensor(name)
        return
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    plan, todo, nbytes = [], collections.deque(), 0
    for name in sorted(header):
        info = header[name]
        begin, end = info["data_offsets"]
        begin, end = begin + 8 + size, end + 8 + size
        if readers.rank_of(name, end - begin) is None:
            continue
        dtype = _SAFETENSORS_DTYPES.get(info["dtype"])
        read = (  # Experts stacked in one tensor stay mapped; a rank copies its part.
            not re.search(r"\.experts\.(?!\d+\.)", name)
            and dtype is not None
            and math.prod(info["shape"]) * dtype.itemsize == end - begin > 0
        )
        plan.append((name, read, dtype, info["shape"]))
        if read:  # One read task per 4 MiB or more of consecutive tensors.
            if not todo or nbytes >= 1 << 22:
                todo.append([])
                nbytes = 0
            todo[-1].append((begin, end))
            nbytes += end - begin

    def pread(fd: int, ranges: List[Tuple[int, int]]) -> List[torch.Tensor]:
        tensors = []
        for begin, end in ranges:
            data = torch.empty(end - begin, dtype=torch.uint8)
            view, done = memoryview(data.numpy()), 0
            while done < end - begin:
                n = os.preadv(fd, [view[done:]], begin + done)
                if n == 0:
                    raise EOFError(f"{path} ends before byte {end}")
                done += n
            tensors.append(data)
        return tensors

    with (
        safetensors.safe_open(path, framework="pt", device="cpu") as mapped,
        open(path, "rb") as f,
        concurrent.futures.ThreadPoolExecutor(num_threads) as pool,
    ):
        pending, ready, ahead = collections.deque(), collections.deque(), 0
        for name, read, dtype, shape in plan:
            if not read:
                yield name, mapped.get_tensor(name)
                continue
            if not ready:
                while todo and (not pending or ahead < max_bytes_ahead):
                    ranges = todo.popleft()
                    pending.append(pool.submit(pread, f.fileno(), ranges))
                    ahead += sum(end - begin for begin, end in ranges)
                ready.extend(pending.popleft().result())
                ahead -= sum(data.numel() for data in ready)
            data = ready.popleft()
            yield name, data.view(dtype).view(shape)


def _node_local_peers(ranks: Iterable[int]) -> Tuple[int, int]:
    """Return this rank's index among, and the count of, ``ranks`` on its node."""
    world_group = get_parallel().world_group
    per_node = world_group.local_size or (
        get_parallel().launch_world_size // get_parallel().nnodes
    )
    node = world_group.rank // per_node
    peers = [rank for rank in ranks if rank // per_node == node]
    return peers.index(world_group.rank), len(peers)


_LUSTRE_SUPER_MAGIC = 0x0BD00BD0


def _statfs_type(path: str) -> Optional[int]:
    """Return the ``f_type`` magic of the filesystem holding ``path``."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        buf = ctypes.create_string_buffer(256)  # >= sizeof(struct statfs)
        if libc.statfs(os.fsencode(path), buf) != 0:
            return None
        return ctypes.c_long.from_buffer(buf).value & 0xFFFFFFFF  # f_type is first
    except (OSError, AttributeError):
        return None


class _PrefetchPacer:
    """Keeps background checkpoint prefetch a bounded number of bytes ahead of
    the loader.

    A Lustre client caches a file's pages under the extent locks it holds on
    the file's objects, and drops the pages when it cancels a lock, which it
    does to unused locks older than ``lru_max_age``. Page-cache hits do not
    refresh a lock's age. Prefetching the whole checkpoint up front can
    therefore lose the part the loader has not reached yet, and the loader reads
    it again. Prefetch reads several times faster than the loader consumes, so a
    fixed window ahead of the loader keeps it fed and the cached pages young.

    File ``i`` may be prefetched once the files from the loader's current file
    through file ``i`` total at most ``window_bytes``, or ``i`` is among the
    next ``min_files`` files. Files the loader has passed are skipped.
    """

    def __init__(
        self, files: List[str], sizes: List[int], window_bytes: int, min_files: int
    ) -> None:
        self.index = {path: i for i, path in enumerate(files)}
        self.cum = list(itertools.accumulate(sizes, initial=0))
        self.window_bytes = window_bytes
        self.min_files = min_files
        self.pos = 0
        self.finished = False
        self.cv = threading.Condition()

    def advance(self, path: str) -> None:
        """Record that the loader has started on ``path``."""
        with self.cv:
            self.pos = max(self.pos, self.index.get(path, 0))
            self.cv.notify_all()

    def finish(self) -> None:
        """Release every waiting prefetch thread."""
        with self.cv:
            self.finished = True
            self.cv.notify_all()

    def _allowed(self, i: int) -> bool:
        return (
            self.finished
            or i < self.pos + self.min_files
            or self.cum[i + 1] - self.cum[self.pos] <= self.window_bytes
        )

    def wait(self, path: str, cancel_event: threading.Event) -> bool:
        """Block until ``path`` may be prefetched; False if it is no longer needed."""
        i = self.index[path]
        with self.cv:
            while not self._allowed(i) and not cancel_event.is_set():
                self.cv.wait(timeout=1.0)
            return not self.finished and i >= self.pos


def _paced_prefetch_checkpoint_file(
    pacer: _PrefetchPacer, path: str, cancel_event: threading.Event, *args
) -> None:
    # Wait and read in one task, so a thread waiting for a later file never
    # delays the read of an earlier one.
    if pacer.wait(path, cancel_event) and not cancel_event.is_set():
        _prefetch_checkpoint_file(path, cancel_event, *args)


class CheckpointFilePrefetchHandle:
    """Lifecycle handle for background checkpoint page-cache prefetching."""

    def __init__(
        self,
        *,
        thread: threading.Thread,
        cancel_event: threading.Event,
        succeeded_event: threading.Event,
        errors: List[Tuple[str, Exception]],
        pacer: Optional[_PrefetchPacer] = None,
    ) -> None:
        self._thread = thread
        self._cancel_event = cancel_event
        self._succeeded_event = succeeded_event
        self._errors = errors
        self._pacer = pacer

    def advance(self, path: str) -> None:
        """Tell a paced prefetch that the loader has started on ``path``."""
        if self._pacer is not None:
            self._pacer.advance(path)

    def wait(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("Timed out waiting for checkpoint prefetching")

    def cancel(self) -> None:
        """Stop scheduling shards and interrupt reads at the next block."""
        self._cancel_event.set()
        if self._pacer is not None:
            self._pacer.finish()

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
    readers: Optional[CheckpointTensorReaders] = None,
    pace: bool = False,
    loader_files: Optional[List[str]] = None,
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

    With ``pace``, on filesystems that drop cached pages of unused files on a
    timer (Lustre), each rank prefetches a file only when its loader nears it;
    the loader reports its position through ``CheckpointFilePrefetchHandle.advance``.
    ``loader_files`` is the order this rank's loader reads the files in
    (default: ``sorted_files``); pacing follows that order.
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

    # Whole shards are read faster; prefetch only what the node reads when they
    # do not fit in RAM. Ranks see different free RAM, so they pick one mode.
    if readers is not None:
        size = sum(map(os.path.getsize, sorted_files))
        fits = torch.tensor(int(size <= 0.9 * psutil.virtual_memory().available))
        group = get_parallel().moe_ep_group.cpu_group
        torch.distributed.all_reduce(fits, torch.distributed.ReduceOp.MIN, group)
    if readers is None or fits:
        my_files = [(path, None) for path in sorted_files[local_rank::local_world_size]]
    elif (node_reads := readers.node_reads) is not None:
        # Each rank reads all that the node reads of its share of the files.
        files = sorted_files[local_rank::local_world_size]
        my_files = [(path, node_reads) for path in files]
    else:  # Prefetch only what the node reads, split by file among its readers.
        my_files = [
            (
                path,
                lambda name, n, i=i: (
                    (r := readers.rank_of(name, n)) and i % r[1] == r[0]
                ),
            )
            for i, path in enumerate(sorted_files)
        ]
    pacer = None
    window_gb = envs.SGLANG_PREFETCH_PACE_LEAD_GB.get()
    # Only Lustre is known to drop cached pages of unused files on a timer.
    if (
        pace
        and my_files
        and window_gb > 0
        and _statfs_type(sorted_files[0]) == _LUSTRE_SUPER_MAGIC
    ):
        order = sorted_files if loader_files is None else loader_files
        pacer = _PrefetchPacer(
            order,
            [os.path.getsize(path) for path in order],
            round(window_gb * (1 << 30)),
            # Always allow a file per prefetch thread on the node.
            min_files=num_threads * local_world_size,
        )
        if local_rank == 0:
            logger.info(
                "Pacing checkpoint prefetch on Lustre to %g GiB ahead of the "
                "loader (SGLANG_PREFETCH_PACE_LEAD_GB=0 disables pacing).",
                window_gb,
            )
        # Submit in the loader's order, so no thread waits on a file the loader
        # reaches after one queued behind it.
        my_files.sort(key=lambda item: pacer.index[item[0]])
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

            def submit(path, select):
                args = (path, cancel_event) + ((select,) if select else ())
                if pacer is None:
                    future = executor.submit(_prefetch_checkpoint_file, *args)
                else:
                    future = executor.submit(
                        _paced_prefetch_checkpoint_file, pacer, *args
                    )
                pending[future] = path

            for path, select in itertools.islice(file_iter, num_threads):
                if cancel_event.is_set():
                    break
                submit(path, select)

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

                    next_file = None if cancel_event.is_set() else next(file_iter, None)
                    if next_file is not None:
                        submit(*next_file)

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
        pacer=pacer,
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
    readers: Optional[CheckpointTensorReaders] = None,
    gpu_staging: bool = False,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model safetensor files.

    With ``gpu_staging`` (and mmap), tensors are read to the current GPU
    through pinned buffers and yielded as GPU tensors; see ``gpu_staging.py``.
    """
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )

    prefetch_handle = None
    if prefetch and not disable_mmap:
        prefetch_handle = _prefetch_all_checkpoints(
            sorted(hf_weights_files),
            num_threads=prefetch_num_threads,
            readers=readers,
            pace=True,
            loader_files=hf_weights_files,
        )
    stager = None
    skip = None
    if readers is not None:
        skip = lambda name, nbytes: readers.rank_of(name, nbytes) is None

    try:
        if gpu_staging and not disable_mmap:
            stager = GpuStagingReader()
        for st_file in tqdm(
            hf_weights_files,
            desc="Loading safetensors checkpoint shards",
            disable=not enable_tqdm,
            bar_format=BAR_FORMAT,
            position=tqdm._get_free_pos(),
        ):
            if prefetch_handle is not None:
                prefetch_handle.advance(st_file)
            if disable_mmap:
                with open(st_file, "rb") as f:
                    result = safetensors.torch.load(f.read())
                    for name in sorted(result.keys()):
                        yield name, result[name]
            elif stager is not None:
                yield from stager.read_file(st_file, skip)
            else:
                yield from _read_tensors(st_file, readers, prefetch_num_threads)
            if drop_cache_after_load:
                _drop_file_cache_after_load(st_file)
    except BaseException:  # Release a paced prefetch if loading stops early.
        if prefetch_handle is not None:
            prefetch_handle.cancel()
        raise
    finally:
        if stager is not None:
            stager.close()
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

    import importlib.metadata

    from packaging.version import Version

    try:
        fb_close_safe = Version(
            importlib.metadata.version("fastsafetensors")
        ) >= Version("0.5.0")
    except importlib.metadata.PackageNotFoundError:
        fb_close_safe = True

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
            try:
                keys = list(fb.key_to_rank_lidx.keys())
                for k in keys:
                    t = fb.get_tensor(k)
                    yield k, t
            finally:
                if fb_close_safe:
                    fb.close()
        finally:
            loader.close()
        if drop_cache_after_load:
            for loaded_file in rank_file_map.get(rank, []):
                _drop_file_cache_after_load(loaded_file)


def buffered_multi_thread_safetensors_weights_iterator(
    hf_weights_files: List[str],
    max_workers: int,
    disable_mmap: bool = False,
    prefetch: bool = False,
    prefetch_num_threads: int = 4,
    drop_cache_after_load: bool = False,
    readers: Optional[CheckpointTensorReaders] = None,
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
            sorted(hf_weights_files),
            num_threads=prefetch_num_threads,
            readers=readers,
            pace=True,
            loader_files=hf_weights_files,
        )
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )

    def _load_file(st_file: str):
        if disable_mmap:
            with open(st_file, "rb") as f:
                result = safetensors.torch.load(f.read())
        else:
            result = dict(_read_tensors(st_file, readers, num_threads=1))
        return result

    # Sliding window: max_workers loading + 1 prefetched.
    buffer_size = max_workers + 1

    try:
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
                    if prefetch_handle is not None:
                        prefetch_handle.advance(st_file)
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
    except BaseException:  # Release a paced prefetch if loading stops early.
        if prefetch_handle is not None:
            prefetch_handle.cancel()
        raise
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

    from sglang.srt.distributed.parallel_state import model_parallel_is_initialized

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
    # Without distributed streaming every rank reads each whole tensor and keeps
    # one slice of it. Streaming to the GPU would put the whole tensor on every
    # rank's GPU, so those ranks stream to host memory and copy only the slice.
    one_rank = model_parallel_is_initialized() and get_parallel().tp_size == 1
    device = (
        device
        if (is_distributed and (is_cuda_alike() or is_xpu()))
        or (one_rank and is_cuda_alike())
        else "cpu"
    )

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
            # Static activation scales must be positive: random ones can be
            # negative or give ~1000x reciprocals.
            if name.endswith(
                (
                    "weight_scale_inv",
                    "weight_scale_2",
                    "weight_global_scale",
                    "input_scale",
                )
            ):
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
                # uniform_ doesn't support < 16-bit datatypes (FP8);
                # a float16 copy of a whole weight may not fit in free memory.
                for chunk in param.data.view(-1).split(_DUMMY_FP8_CHUNK_NUMEL):
                    chunk.copy_(
                        torch.empty_like(chunk, dtype=torch.float16).uniform_(
                            low, high, generator=generator
                        )
                    )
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
