# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.3.post1/vllm/model_executor/model_loader/loader.py

from __future__ import annotations

# ruff: noqa: SIM117
import collections
import concurrent.futures
import copy
import dataclasses
import fnmatch
import functools
import gc
import glob
import hashlib
import json
import logging
import math
import os
import re
import shutil
import socket
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager, suppress
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Protocol,
    Tuple,
    cast,
    runtime_checkable,
)

import huggingface_hub
import numpy as np
import torch

from sglang.srt.beam_search.trie_config import TRIE_OUTPUT_HEAD_FILENAME
from sglang.srt.constants import GIB_BYTES
from sglang.srt.kernel_plugins.amd.binding import (
    monokernel_weights_iterator,
)
from sglang.srt.model_loader.post_load import stage_module_for_post_load
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
    get_remote_instance_transfer_engine_info_per_rank,
    register_memory_region,
    trigger_transferring_weights_request,
)
from sglang.srt.multimodal.vision_geometry_cache import clear_vision_geometry_caches
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_platform,
    get_server_args,
    get_spec,
    is_pure_pd_decode,
)
from sglang.srt.utils import get_available_gpu_memory

# Try to import accelerate (optional dependency)
try:
    from accelerate import infer_auto_device_map, init_empty_weights
    from accelerate.utils import get_max_memory

    HAS_ACCELERATE = True
except ImportError:
    HAS_ACCELERATE = False
    infer_auto_device_map = None
    init_empty_weights = None
    get_max_memory = None

from huggingface_hub import HfApi, hf_hub_download
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.connector import (
    ConnectorType,
    create_remote_connector,
    get_connector_type,
)
from sglang.srt.connector.utils import parse_model_name
from sglang.srt.distributed import (
    get_tp_group,
    model_parallel_is_initialized,
)
from sglang.srt.layers.layer_boundary.stage import check_stage_producers
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.modelopt_utils import QUANT_CFG_CHOICES
from sglang.srt.layers.moe.utils import (
    resolve_shared_experts_config,
    shared_experts_fusion_reads_quant_config,
)
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.row_fp8_weights import (
    expand_row_scale_weights,
    get_row_fp8_precision,
    read_safetensors_tensor_names,
    row_fp8_safetensors_weights_iterator,
    should_apply_row_fp8_w8a8_corrections,
)
from sglang.srt.layers.quantization.unquant import finalize_gfx115_weight_padding
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_loader.utils import (
    get_model_architecture,
    set_default_torch_dtype,
)
from sglang.srt.utils.device import is_cuda_alike

# Constants for memory management
DEFAULT_GPU_MEMORY_FRACTION_FOR_CALIBRATION = (
    0.8  # Reserve 20% GPU memory headroom for ModelOpt calibration
)
from sglang.srt.environ import envs
from sglang.srt.hf_transformers.common import check_gguf_file
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes
from sglang.srt.model_loader.weight_utils import (
    CheckpointFilePrefetchHandle,
    _drop_file_cache_after_load,
    _prefetch_all_checkpoints,
    buffered_multi_thread_safetensors_weights_iterator,
    cooperative_inspect_shards,
    cooperative_safetensors_weights_iterator,
    download_safetensors_index_file_from_hf,
    download_weights_from_hf,
    fastsafetensors_weights_iterator,
    filter_duplicate_safetensors_files,
    filter_files_not_needed_for_inference,
    filter_safetensors_files_by_weight_name,
    get_gguf_extra_tensor_names,
    get_quant_config,
    gguf_quant_weights_iterator,
    initialize_capture_safe_weights,
    initialize_dummy_weights,
    instanttensor_weights_iterator,
    maybe_add_mtp_safetensors,
    model_streams_checkpoint_weights,
    multi_thread_pt_weights_iterator,
    np_cache_weights_iterator,
    pt_weights_iterator,
    safetensors_weights_iterator,
    set_runai_streamer_env,
)
from sglang.srt.platforms import current_platform
from sglang.srt.utils import (
    get_bool_env_var,
    get_device_capability,
    is_npu,
    is_pin_memory_available,
    rank0_log,
)

if TYPE_CHECKING:
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

_is_npu = is_npu()
# ModelOpt: QUANT_CFG_CHOICES is imported from modelopt_utils.py
# which contains the complete mapping of quantization config choices

logger = logging.getLogger(__name__)


@contextmanager
def device_loading_context(module: torch.nn.Module, target_device: torch.device):
    if target_device.type == "cpu":
        yield module
        return

    with stage_module_for_post_load(
        module,
        target_device,
        pin_memory=target_device.type != "cpu" and is_pin_memory_available(),
    ):
        yield module


# The checkpoint files the default loader read, as (folder, files), by the weight source's
# (model id or path, revision): state derived from the loaded weights (Paged Experts' expert
# cache) keys on the files this start read, wherever they were found (a hub cache,
# --download-dir, ModelScope).
_checkpoint_files: Dict[Tuple[str, Optional[str]], Tuple[str, Tuple[str, ...]]] = {}


def loaded_checkpoint_files(
    model_or_path: str, revision: Optional[str]
) -> Optional[Tuple[str, Tuple[str, ...]]]:
    """The folder and the files the default loader read the weights of ``model_or_path`` at
    ``revision`` from in this process, or None if it did not load them."""
    return _checkpoint_files.get((model_or_path, revision))


def _get_quantization_config(
    model_config: ModelConfig,
    load_config: LoadConfig,
) -> Optional[QuantizationConfig]:
    """Get the quantization config."""
    model_class, _ = get_model_architecture(model_config)
    packed_modules_mapping = getattr(model_class, "packed_modules_mapping", {})
    remap_prefix = getattr(model_class, "remap_prefix", None)
    # TODO: we should remove this code and switch to the packed_modules_mapping declared inside the modeling files
    if model_config.quantization == "quark":
        packed_modules_mapping.update(
            {
                "gate_up_proj": ["gate_proj", "up_proj"],
                "fused_qkv_a_proj_with_mqa": ["q_a_proj", "kv_a_proj_with_mqa"],
            }
        )

    if model_config.quantization is not None:
        quant_config = get_quant_config(
            model_config, load_config, packed_modules_mapping, remap_prefix
        )
        # (yizhang2077) workaround for nvidia/Llama-4-Maverick-17B-128E-Eagle3
        if quant_config is None:
            return None
        if _is_npu and model_config.quantization == "modelslim":
            from sglang.srt.mem_cache.kv_cache_dtype import draft_reads_packed_dsa_kv

            draft_kv_cache_dtype = get_spec().speculative_draft_kv_cache_dtype
            requested_dtype = (
                draft_kv_cache_dtype
                if model_config.is_draft_model and draft_kv_cache_dtype is not None
                else get_model().kv_cache_dtype
            )
            if (
                model_config.is_draft_model
                and requested_dtype == "int8"
                and not draft_reads_packed_dsa_kv(
                    draft_model_config=model_config,
                    draft_attention_backend=(
                        get_spec().speculative_draft_attention_backend
                    ),
                )
            ):
                # The draft keeps its compute dtype (configure_kv_cache_dtype).
                requested_dtype = "auto"
            quant_config.configure_kv_cache_quantization(requested_dtype)
        from sglang.srt.layers.quantization.fp8 import Fp8Config

        if isinstance(quant_config, Fp8Config):
            quant_config.is_fp4_experts = model_config.is_fp4_experts
            from sglang.srt.configs.model_config import is_deepseek_v4

            quant_config.is_dsv4_fp4_experts = is_deepseek_v4(model_config.hf_config)
            quant_config.dequant_fp4_to_fp8 = envs.SGLANG_DSV4_FP4_DEQUANT.get()
            # Handle hybrid NVFP4 moe (nvidia/DeepSeek-V4-Pro-NVFP4)
            nvfp4_meta = model_config.nvfp4_moe_meta
            if nvfp4_meta is not None:
                from sglang.srt.layers.quantization.modelopt_quant import (
                    HybridFp8NvFp4Config,
                    ModelOptFp4Config,
                )

                # Draft experts serialized under mtp.* remain source MXFP4.
                # NextN exposes them as model.decoder.*; DSpark as stages.*.
                nvfp4_exclude_modules = list(
                    nvfp4_meta.get("exclude_modules") or []
                ) + ["model.decoder.*", "stages.*"]
                nvfp4_config = ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True,
                    group_size=int(nvfp4_meta["group_size"]),
                    exclude_modules=nvfp4_exclude_modules,
                    packed_modules_mapping=quant_config.packed_modules_mapping,
                )
                quant_config = HybridFp8NvFp4Config(
                    fp8_config=quant_config, nvfp4_config=nvfp4_config
                )
        elif quant_config.get_name() == "humming":
            quant_config.is_fp4_experts = model_config.is_fp4_experts
        if not _is_npu:
            major, minor = get_device_capability()

            if major is not None and minor is not None:
                assert 0 <= minor < 10
                capability = major * 10 + minor
                if capability < quant_config.get_min_capability():
                    raise ValueError(
                        f"The quantization method {model_config.quantization} "
                        "is not supported for the current GPU. "
                        f"Minimum capability: {quant_config.get_min_capability()}. "
                        f"Current capability: {capability}."
                    )
        supported_dtypes = quant_config.get_supported_act_dtypes()
        if model_config.dtype not in supported_dtypes:
            raise ValueError(
                f"{model_config.dtype} is not supported for quantization "
                f"method {model_config.quantization}. Supported dtypes: "
                f"{supported_dtypes}"
            )
        get_hf_to_sglang_mapper = getattr(model_class, "get_hf_to_sglang_mapper", None)
        if get_hf_to_sglang_mapper is not None:
            hf_to_sglang_mapper = get_hf_to_sglang_mapper(model_config.hf_config)
        else:
            hf_to_sglang_mapper = getattr(model_class, "hf_to_sglang_mapper", None)
        # pass mappings by reference to quant_config
        if hf_to_sglang_mapper is not None and quant_config is not None:
            quant_config.apply_weight_name_mapper(hf_to_sglang_mapper)
        return quant_config
    return None


def built_quant_config(
    model_config: ModelConfig,
    load_config: LoadConfig,
) -> Optional[QuantizationConfig]:
    """The quant config the built model keeps: the loader's, unless its class
    narrows it with ``own_quant_config(hf_config, quant_config)``, which the
    constructor must apply too."""
    quant_config = _get_quantization_config(model_config, load_config)
    model_class, _ = get_model_architecture(model_config)
    own_quant_config = getattr(model_class, "own_quant_config", None)
    if own_quant_config is None:
        return quant_config
    return own_quant_config(model_config.hf_config, quant_config)


def model_build_quant_config(
    model_config: ModelConfig, load_config: LoadConfig
) -> Optional[QuantizationConfig]:
    """The quant config a model is constructed with when ``load_config`` loads
    it, as the loader that format selects decides it."""
    # Copy both: loaders may annotate the config or rewrite the load config.
    model_config = copy.copy(model_config)
    load_config = copy.copy(load_config)
    return get_model_loader(load_config, model_config).model_quant_config(model_config)


def resolve_model_shared_experts(
    model_config: ModelConfig, load_config: LoadConfig
) -> SharedExpertsConfig:
    """The shared-expert layout of the model ``load_config`` loads, decided by
    its class from its checkpoint and the current MoE choices. The quant config
    is built only for a class whose fusion gate reads it."""
    model_class, _ = get_model_architecture(model_config)
    quant_config = (
        model_build_quant_config(model_config, load_config)
        if shared_experts_fusion_reads_quant_config(model_class)
        else None
    )
    return resolve_shared_experts_config(
        model_class, model_config.hf_config, quant_config
    )


def _initialize_model(
    model_config: ModelConfig,
    load_config: LoadConfig,
    quant_config: Optional[QuantizationConfig] = None,
) -> nn.Module:
    """Initialize a model with the given configurations.

    The caller selects the model's shared-expert layout
    (``get_model().shared_experts``): a runner through its model scope, a
    loader caller without a runner by binding ``resolve_model_shared_experts``.
    """
    model_class, _ = get_model_architecture(model_config)
    kwargs = {
        "config": model_config.hf_config,
        "quant_config": quant_config,
    }

    # Only add sparse head kwargs if envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.is_set()
    if envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.is_set():
        kwargs["sparse_head"] = envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.get()
        kwargs["model_path"] = model_config.model_path

    if load_config.draft_model_idx is not None:
        kwargs["draft_model_idx"] = load_config.draft_model_idx

    model = model_class(**kwargs)
    check_stage_producers(model)
    return model


def _skipped_vision_weight_prefixes(
    model: nn.Module,
    model_config: ModelConfig,
    state_dict: Dict[str, torch.Tensor],
) -> tuple[str, ...]:
    prefixes = getattr(type(model), "vision_weight_prefixes", None)
    if prefixes is None:
        prefixes = ("vision_tower.",) if model_config.is_lm_only else ()
    if (
        not prefixes
        or not (model_config.is_lm_only or is_pure_pd_decode())
        or any(key.startswith(prefixes) for key in state_dict)
    ):
        return ()
    return prefixes


def post_load_weights(model: nn.Module) -> None:
    # Loaders that bypass `model.load_weights()` (dummy / sharded state / remote instance /
    # remote fs) must trigger the model's post-load fixup explicitly; `model.load_weights()`
    # would normally do it internally. NextN subclasses override the method to fill in
    # `is_nextn=True`, so the loader doesn't need to know.
    if hasattr(model, "post_load_weights"):
        model.post_load_weights()
    clear_vision_geometry_caches(model)


def _modules_with_quant_method(model: nn.Module):
    from sglang.srt.lora.layers import BaseLayerWithLoRA

    for _, module in model.named_modules():
        # LoRA wrappers forward quant_method but do not own the packed params
        if isinstance(module, BaseLayerWithLoRA):
            continue
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            yield module, quant_method


class BaseModelLoader(ABC):
    """Base class for model loaders."""

    # Rank-local weight memory already resident when ModelRunner sampled its
    # pre-load baseline. Shared allocations must be reported by only one loader.
    preloaded_weights_bytes: int = 0

    def __init__(self, load_config: LoadConfig):
        self.load_config = load_config

    def model_quant_config(
        self, model_config: ModelConfig
    ) -> Optional[QuantizationConfig]:
        """The quant config this loader constructs ``model_config``'s model with."""
        return _get_quantization_config(model_config, self.load_config)

    @abstractmethod
    def download_model(self, model_config: ModelConfig) -> None:
        """Download a model so that it can be immediately loaded."""
        raise NotImplementedError

    @abstractmethod
    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        """Load a model with the given configurations."""
        raise NotImplementedError


_DEFAULT_LOADER_COMMON_EXTRA_CONFIG_KEYS = frozenset(
    {"enable_multithread_load", "num_threads"}
)
_DEFAULT_LOADER_FORMAT_SPECIFIC_EXTRA_CONFIG_KEYS = {
    "max_inflight_bytes": frozenset(
        {
            LoadFormat.AUTO,
            LoadFormat.SAFETENSORS,
            LoadFormat.MISTRAL,
            LoadFormat.FLASH_RL,
            LoadFormat.PRESHARDED,
            LoadFormat.LAYERED,
        }
    ),
    "enable_gds": frozenset({LoadFormat.FASTSAFETENSORS}),
}


def default_loader_allowed_extra_config_keys(load_format: LoadFormat) -> set[str]:
    allowed = set(_DEFAULT_LOADER_COMMON_EXTRA_CONFIG_KEYS)
    for key, formats in _DEFAULT_LOADER_FORMAT_SPECIFIC_EXTRA_CONFIG_KEYS.items():
        if load_format in formats:
            allowed.add(key)
    return allowed


def filter_extra_config_for_load_format(
    extra_config: dict | str | None, load_format: str | LoadFormat
) -> dict | str | None:
    """Drop known format-specific keys that belong only to another load format.

    Used when a secondary runner (for example, a draft runner using
    ``--speculative-draft-load-format auto``) overrides the target's
    ``--load-format`` (for example, ``fastsafetensors`` with
    ``{"enable_gds": false}``). Unknown keys stay intact so validation still
    rejects typos.
    """
    if not extra_config:
        return extra_config
    try:
        resolved = (
            load_format
            if isinstance(load_format, LoadFormat)
            else LoadFormat(load_format)
        )
    except ValueError:
        return extra_config
    if resolved == LoadFormat.INSTANTTENSOR:
        return extra_config
    was_str = isinstance(extra_config, str)
    parsed = json.loads(extra_config) if was_str else extra_config
    if not isinstance(parsed, dict):
        return extra_config
    filtered = {
        key: value
        for key, value in parsed.items()
        if key not in _DEFAULT_LOADER_FORMAT_SPECIFIC_EXTRA_CONFIG_KEYS
        or resolved in _DEFAULT_LOADER_FORMAT_SPECIFIC_EXTRA_CONFIG_KEYS[key]
    }
    if len(filtered) == len(parsed):
        return extra_config
    return json.dumps(filtered) if was_str else filtered


def _validate_default_loader_extra_config(
    *, extra_config: dict, load_format: LoadFormat
) -> None:
    if load_format == LoadFormat.INSTANTTENSOR:
        # Pass extra config directly to InstantTensor and let it report invalid
        # options, so newer versions can add parameters without a SGLang update.
        return

    allowed_keys = default_loader_allowed_extra_config_keys(load_format)
    if load_format == LoadFormat.FASTSAFETENSORS:
        if "enable_gds" in extra_config and not isinstance(
            extra_config["enable_gds"], bool
        ):
            raise ValueError(
                "enable_gds in --model-loader-extra-config must be a boolean"
            )

    max_inflight_bytes = extra_config.get("max_inflight_bytes")
    if max_inflight_bytes is not None and (
        not isinstance(max_inflight_bytes, int)
        or isinstance(max_inflight_bytes, bool)
        or max_inflight_bytes <= 0
    ):
        raise ValueError(
            "max_inflight_bytes in --model-loader-extra-config must be a "
            "positive integer"
        )
    unexpected_keys = set(extra_config.keys()) - allowed_keys
    if unexpected_keys:
        raise ValueError(
            f"Unexpected extra config keys for load format "
            f"{load_format}: "
            f"{unexpected_keys}"
        )


@runtime_checkable
class _FullWeightLoadValidatedModel(Protocol):
    def begin_full_weight_load(self) -> None: ...
    def validate_loaded_weights(self) -> None: ...


def _load_validated_weights(
    model: nn.Module,
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    validate_complete: bool = True,
) -> None:
    validate = validate_complete and isinstance(model, _FullWeightLoadValidatedModel)
    if validate:
        model.begin_full_weight_load()
    model.load_weights(weights)
    if validate:
        model.validate_loaded_weights()


class DefaultModelLoader(BaseModelLoader):
    """Model loader that can load different file types from disk."""

    # default number of thread when enable multithread weight loading
    DEFAULT_NUM_THREADS = 8

    _MTP_PATTERN = re.compile(r"model\.mtp\.layers\.(\d+)\.")

    @dataclasses.dataclass
    class Source:
        """A source for weights."""

        model_or_path: str
        """The model ID or path."""

        revision: Optional[str]
        """The optional model revision."""

        prefix: str = ""
        """A prefix to prepend to all weights."""

        fall_back_to_pt: bool = True
        """Whether .pt weights can be used."""

        allow_patterns_overrides: Optional[list[str]] = None
        """If defined, weights will load exclusively using these patterns.

        Used by checkpoints whose weights live in subfolders (e.g. the Cosmos3
        diffusers-style layout with ``transformer/`` and ``vision_encoder/``)."""

        model_config: Optional[ModelConfig] = None
        """The model configuration (for checking architecture, etc)."""

        safetensors_index_file: Optional[str] = SAFE_WEIGHTS_INDEX_NAME

        is_unused_weight: Optional[Callable[[str], bool]] = None
        """Optional model rule over original checkpoint names, before remapping.

        True must mean the weight is unused. False may conservatively retain
        extra weights; the model's load_weights still owns mapping and loading.
        """

        streams_checkpoint_weights: Optional[Callable[[], bool]] = None
        """Whether the model's load_weights streams the weights, so its startup
        load may use --weight-loader-cooperative (see streams_checkpoint_weights).
        Deferred: it may read model state that only a constructed model has."""

        model_class_name: Optional[str] = None
        """Model class name used to check the CooperativeLoad auto-enable table."""

        @classmethod
        def init_new(cls, model_config: ModelConfig, model):
            return cls(
                model_config.model_path,
                model_config.revision,
                prefix="",
                fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True),
                allow_patterns_overrides=getattr(
                    model, "allow_patterns_overrides", None
                ),
                model_config=model_config,
                safetensors_index_file=getattr(
                    model, "safetensors_index_file", SAFE_WEIGHTS_INDEX_NAME
                ),
                is_unused_weight=getattr(model, "is_unused_checkpoint_weight", None),
                streams_checkpoint_weights=functools.partial(
                    model_streams_checkpoint_weights, model
                ),
                model_class_name=type(model).__name__,
            )

    @dataclasses.dataclass(frozen=True)
    class ResolvedSource:
        """A weight source whose local checkpoint files are already resolved."""

        source: DefaultModelLoader.Source
        hf_folder: str
        weight_files: Tuple[str, ...]
        use_safetensors: bool

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        _validate_default_loader_extra_config(
            extra_config=load_config.model_loader_extra_config,
            load_format=load_config.load_format,
        )

    def _maybe_download_from_modelscope(
        self, model: str, revision: Optional[str]
    ) -> str:
        """Download model from ModelScope hub if SGLANG_USE_MODELSCOPE is True.

        Returns the path to the downloaded model, or the original model path if
        not downloaded from ModelScope."""
        if get_bool_env_var("SGLANG_USE_MODELSCOPE"):
            # download model from ModelScope hub,
            # lazy import so that modelscope is not required for normal use.
            # pylint: disable=C.
            from modelscope.hub.snapshot_download import snapshot_download

            if not os.path.exists(model):
                model_path = snapshot_download(
                    model_id=model,
                    cache_dir=self.load_config.download_dir,
                    local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
                    revision=revision,
                    ignore_file_pattern=self.load_config.ignore_patterns,
                )
            else:
                model_path = model
            return model_path
        return model

    def _prepare_weights(
        self,
        model_name_or_path: str,
        revision: Optional[str],
        fall_back_to_pt: bool,
        allow_patterns_overrides: Optional[list[str]] = None,
        safetensors_index_file: Optional[str] = SAFE_WEIGHTS_INDEX_NAME,
        *,
        verify_checksum: bool = True,
    ) -> Tuple[str, List[str], bool]:
        """Prepare weights for the model.

        If the model is not local, it will be downloaded."""
        model_name_or_path = self._maybe_download_from_modelscope(
            model_name_or_path, revision
        )

        is_local = os.path.isdir(model_name_or_path)
        load_format = self.load_config.load_format
        use_safetensors = False
        index_file = safetensors_index_file
        # Some quantized models use .pt files for storing the weights.
        if load_format == LoadFormat.AUTO:
            allow_patterns = ["*.safetensors", "*.bin"]
        elif load_format in (
            LoadFormat.SAFETENSORS,
            LoadFormat.FASTSAFETENSORS,
            LoadFormat.INSTANTTENSOR,
        ):
            use_safetensors = True
            allow_patterns = ["*.safetensors"]
        elif load_format == LoadFormat.MISTRAL:
            use_safetensors = True
            allow_patterns = ["consolidated*.safetensors"]
            if index_file is not None:
                index_file = "consolidated.safetensors.index.json"
        elif load_format == LoadFormat.PT:
            allow_patterns = ["*.pt"]
        elif load_format == LoadFormat.NPCACHE:
            allow_patterns = ["*.bin"]
        elif load_format == LoadFormat.DUMMY:
            raise ValueError(
                f"DUMMY load_format should use DummyModelLoader and not call _prepare_weights"
            )
        else:
            raise ValueError(f"Unknown load_format: {load_format}")

        if fall_back_to_pt:
            allow_patterns += ["*.pt"]

        if allow_patterns_overrides is not None:
            allow_patterns = allow_patterns_overrides

        if not is_local:
            hf_folder = download_weights_from_hf(
                model_name_or_path,
                self.load_config.download_dir,
                allow_patterns,
                revision,
                ignore_patterns=self.load_config.ignore_patterns,
            )
        else:
            hf_folder = model_name_or_path

        if (
            verify_checksum
            and get_server_args()
            and get_model().model_checksum is not None
        ):
            from sglang.srt.utils.model_file_verifier import verify

            checksums_source = get_model().model_checksum or model_name_or_path
            verify(model_path=hf_folder, checksums_source=checksums_source)

        hf_weights_files: List[str] = []
        for pattern in allow_patterns:
            hf_weights_files = [
                path
                for path in glob.glob(os.path.join(hf_folder, pattern))
                if os.path.basename(path) != TRIE_OUTPUT_HEAD_FILENAME
            ]
            if len(hf_weights_files) > 0:
                if pattern.endswith(".safetensors"):
                    use_safetensors = True
                break

        if use_safetensors and index_file is not None:
            # For models like Mistral-7B-Instruct-v0.3
            # there are both sharded safetensors files and a consolidated
            # safetensors file. Using both breaks.
            # Here, we download the `model.safetensors.index.json` and filter
            # any files not found in the index.
            if not is_local:
                download_safetensors_index_file_from_hf(
                    model_name_or_path,
                    index_file,
                    self.load_config.download_dir,
                    revision,
                )
            hf_weights_files = filter_duplicate_safetensors_files(
                hf_weights_files,
                hf_folder,
                index_file,
                allow_patterns=(
                    allow_patterns if allow_patterns_overrides is not None else None
                ),
            )
        else:
            hf_weights_files = filter_files_not_needed_for_inference(hf_weights_files)

        if len(hf_weights_files) == 0:
            raise RuntimeError(
                f"Cannot find any model weights with `{model_name_or_path}`"
            )

        # Sort and optionally stagger weight files (see SGLANG_SORT_WEIGHT_FILES).
        # k=-1: no sort; k=0: sort only; k>0: sort + stagger by (tp_rank*k).
        k = envs.SGLANG_SORT_WEIGHT_FILES.get()
        if k >= 0:
            hf_weights_files.sort()
            if k > 0:
                tp_size = get_parallel().tp_size
                if tp_size > 1:
                    tp_rank = get_parallel().tp_rank
                    group_size = tp_size * k
                    staggered: List[str] = []
                    for i in range(0, len(hf_weights_files), group_size):
                        group = hf_weights_files[i : i + group_size]
                        n = len(group)
                        staggered.extend(group[(j + tp_rank * k) % n] for j in range(n))
                    hf_weights_files = staggered

        return hf_folder, hf_weights_files, use_safetensors

    def _select_safetensors_files(self, source: Source, files: List[str]) -> List[str]:
        # Prefixing and draft layer remapping happen after file iteration.
        if source.prefix or self.load_config.draft_model_idx is not None:
            return files
        return filter_safetensors_files_by_weight_name(
            hf_weights_files=files,
            is_unused_weight=source.is_unused_weight,
        )

    def _get_weights_iterator(
        self,
        source: Source,
        *,
        resolved_source: Optional[ResolvedSource] = None,
        startup_prefetch_started: bool = False,
        startup_prefetch_active: bool = False,
        allow_cooperative: bool = False,
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format.

        ``allow_cooperative`` lets a startup load use the cooperative loader when
        the source streams its weights; every TP rank must pass the same value."""
        extra_config = self.load_config.model_loader_extra_config
        use_multithread = extra_config.get("enable_multithread_load", True)

        if resolved_source is None:
            hf_folder, hf_weights_files, use_safetensors = self._prepare_weights(
                source.model_or_path,
                source.revision,
                source.fall_back_to_pt,
                source.allow_patterns_overrides,
                source.safetensors_index_file,
            )
            if use_safetensors and source.model_config is not None:
                hf_weights_files = maybe_add_mtp_safetensors(
                    hf_weights_files,
                    hf_folder,
                    "model.safetensors.index.json",
                    source.model_config.hf_config,
                )
            if use_safetensors:
                hf_weights_files = self._select_safetensors_files(
                    source=source, files=hf_weights_files
                )
        else:
            hf_folder = resolved_source.hf_folder
            hf_weights_files = list(resolved_source.weight_files)
            use_safetensors = resolved_source.use_safetensors
        _checkpoint_files[(source.model_or_path, source.revision)] = (
            hf_folder,
            tuple(hf_weights_files),
        )

        row_fp8_precision = (
            get_row_fp8_precision(source.model_config.hf_config)
            if source.model_config is not None
            else None
        )
        apply_w8a8 = (
            should_apply_row_fp8_w8a8_corrections(
                row_fp8_precision, source.model_config.quantization
            )
            if row_fp8_precision == "fp8" and source.model_config is not None
            else False
        )

        if self.load_config.load_format == LoadFormat.NPCACHE:
            # Currently np_cache only support *.bin checkpoints
            assert use_safetensors is False
            weights_iterator = np_cache_weights_iterator(
                source.model_or_path,
                self.load_config.download_dir,
                hf_folder,
                hf_weights_files,
            )
        elif self.load_config.load_format == LoadFormat.INSTANTTENSOR:
            weights_iterator = instanttensor_weights_iterator(
                hf_weights_files,
                extra_config=extra_config,
                load_group=self.load_config.load_group,
            )
            if row_fp8_precision in ("fp8", "nvfp4") and use_safetensors:
                weights_iterator = expand_row_scale_weights(
                    weights_iterator,
                    apply_w8a8_corrections=apply_w8a8,
                    known_tensor_names=read_safetensors_tensor_names(hf_weights_files),
                )
        elif use_safetensors:
            weight_loader_disable_mmap = get_model().weight_loader_disable_mmap
            configured_prefetch = get_model().weight_loader_prefetch_checkpoints
            start_iterator_prefetch = (
                configured_prefetch and not startup_prefetch_started
            )
            concurrent_prefetch_active = (
                startup_prefetch_active or start_iterator_prefetch
            )
            prefetch_num_threads = get_model().weight_loader_prefetch_num_threads
            weight_loader_drop_cache_after_load = (
                get_model().weight_loader_drop_cache_after_load
            )

            # Decided before the per-rank prefetch fallback below: the cooperative
            # loader is collective, so the whole TP group must agree on
            # eligibility together before taking this branch.
            cooperative_eligible = (
                use_multithread
                and self.load_config.load_format != LoadFormat.FASTSAFETENSORS
                and row_fp8_precision not in ("fp8", "nvfp4")
            )
            cooperative_group = (
                _cooperative_load_group(
                    source=source,
                    hf_weights_files=hf_weights_files,
                    mode=getattr(get_model(), "weight_loader_cooperative", "auto"),
                    local_eligible=cooperative_eligible,
                    extra_config=extra_config,
                )
                if allow_cooperative
                else None
            )

            # Prefetch and multi-threaded loading both read the same shards,
            # competing for I/O on shared/network storage. When prefetch is
            # active (mmap path, not FASTSAFETENSORS) and the user didn't
            # explicitly request multi-threaded loading, fall back to the
            # single-threaded loader and let prefetch feed the page cache.
            # Setting enable_multithread_load or num_threads in
            # --model-loader-extra-config opts out (the latter is consumed
            # only by the multi-threaded iterator, so it signals intent);
            # e.g. local NVMe, where prefetch is a no-op and multi-threading
            # helps.
            if (
                concurrent_prefetch_active
                and cooperative_group is None
                and not weight_loader_disable_mmap
                and self.load_config.load_format != LoadFormat.FASTSAFETENSORS
                and use_multithread
                and not (
                    {"enable_multithread_load", "num_threads"} & extra_config.keys()
                )
            ):
                logger.debug(
                    "Checkpoint prefetching is active; falling "
                    "back to single-threaded weight loading to avoid I/O "
                    "oversubscription with the prefetch threads. Set "
                    "enable_multithread_load=true in --model-loader-extra-config "
                    "to keep multi-threaded loading."
                )
                use_multithread = False

            if self.load_config.load_format == LoadFormat.FASTSAFETENSORS:
                enable_gds = extra_config.get("enable_gds", True)
                weights_iterator = fastsafetensors_weights_iterator(
                    hf_weights_files,
                    enable_gds=enable_gds,
                    drop_cache_after_load=weight_loader_drop_cache_after_load,
                )
                if row_fp8_precision in ("fp8", "nvfp4"):
                    weights_iterator = expand_row_scale_weights(
                        weights_iterator,
                        apply_w8a8_corrections=apply_w8a8,
                        known_tensor_names=read_safetensors_tensor_names(
                            hf_weights_files
                        ),
                    )
            elif row_fp8_precision in ("fp8", "nvfp4"):
                prefetch_fn = (
                    (
                        lambda files=sorted(hf_weights_files), n=prefetch_num_threads: (
                            _prefetch_all_checkpoints(files, num_threads=n)
                        )
                    )
                    if start_iterator_prefetch and not weight_loader_disable_mmap
                    else None
                )
                weights_iterator = row_fp8_safetensors_weights_iterator(
                    hf_weights_files,
                    apply_w8a8_corrections=apply_w8a8,
                    disable_mmap=weight_loader_disable_mmap,
                    prefetch_fn=prefetch_fn,
                    drop_cache_fn=(
                        _drop_file_cache_after_load
                        if weight_loader_drop_cache_after_load
                        else None
                    ),
                )
            elif use_multithread and cooperative_group is not None:
                group = cooperative_group
                weights_iterator = cooperative_safetensors_weights_iterator(
                    hf_weights_files,
                    max_workers=extra_config.get(
                        "num_threads", self.DEFAULT_NUM_THREADS
                    ),
                    rank=group.rank_in_group,
                    world_size=group.world_size,
                    device=torch.device("cuda", torch.cuda.current_device()),
                    broadcast=lambda tensor, src: _broadcast_shard(
                        group=group, tensor=tensor, src=src
                    ),
                    max_inflight_bytes=_cooperative_inflight_bytes(extra_config),
                    drop_cache_after_load=weight_loader_drop_cache_after_load,
                    cpu_group=getattr(group, "cpu_group", None),
                )
            elif use_multithread:
                weights_iterator = buffered_multi_thread_safetensors_weights_iterator(
                    hf_weights_files,
                    max_workers=extra_config.get(
                        "num_threads", self.DEFAULT_NUM_THREADS
                    ),
                    disable_mmap=weight_loader_disable_mmap,
                    prefetch=start_iterator_prefetch,
                    prefetch_num_threads=prefetch_num_threads,
                    drop_cache_after_load=weight_loader_drop_cache_after_load,
                    max_inflight_bytes=extra_config.get("max_inflight_bytes"),
                )
            else:
                if "max_inflight_bytes" in extra_config:
                    logger.warning(
                        "max_inflight_bytes applies to the multithreaded loader "
                        "only; ignored because it is not in use."
                    )
                weights_iterator = safetensors_weights_iterator(
                    hf_weights_files,
                    disable_mmap=weight_loader_disable_mmap,
                    prefetch=start_iterator_prefetch,
                    prefetch_num_threads=prefetch_num_threads,
                    drop_cache_after_load=weight_loader_drop_cache_after_load,
                )

        else:
            if use_multithread:
                if "max_inflight_bytes" in extra_config:
                    logger.warning(
                        "max_inflight_bytes applies to safetensors checkpoints "
                        "only; ignored for .bin weights."
                    )
                weights_iterator = multi_thread_pt_weights_iterator(
                    hf_weights_files,
                    max_workers=extra_config.get(
                        "num_threads", self.DEFAULT_NUM_THREADS
                    ),
                )
            else:
                weights_iterator = pt_weights_iterator(hf_weights_files)

        if self.load_config.draft_model_idx is not None:
            return self._filter_mtp_weights(
                weights_iterator, source.prefix, self.load_config.draft_model_idx
            )

        # Apply the prefix.
        return ((source.prefix + name, tensor) for (name, tensor) in weights_iterator)

    @classmethod
    def _filter_mtp_weights(
        cls, weights_iterator, prefix: str, draft_model_idx: int
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:
        """Filter MTP weights to keep only the specified draft model layer
        and remap it to layer 0. Yields lazily so the upstream buffered
        iterator's sliding window actually bounds CPU memory — eager
        materialization caused page-reclaim hangs on large MoE checkpoints
        with multi-layer EAGLE."""
        for name, tensor in weights_iterator:
            match = cls._MTP_PATTERN.match(name)
            if match is not None:
                idx = int(match.group(1))
                if idx != draft_model_idx:
                    continue
                new_name = name.replace(match.group(), "model.mtp.layers.0.")
            else:
                new_name = name
            yield (prefix + new_name, tensor)

    def _get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
        *,
        allow_cooperative: bool = False,
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:

        primary_weights = DefaultModelLoader.Source.init_new(model_config, model)
        yield from self._get_weights_iterator(
            primary_weights, allow_cooperative=allow_cooperative
        )

        secondary_weights = cast(
            Iterable[DefaultModelLoader.Source], getattr(model, "secondary_weights", ())
        )
        for source in secondary_weights:
            yield from self._get_weights_iterator(
                source, allow_cooperative=allow_cooperative
            )

    def resolve_model_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
    ) -> Tuple[ResolvedSource, ...]:
        """Resolve all checkpoint files before background startup prefetching."""
        sources = [DefaultModelLoader.Source.init_new(model_config, model)]
        sources.extend(
            cast(
                Iterable[DefaultModelLoader.Source],
                getattr(model, "secondary_weights", ()),
            )
        )

        resolved_sources = []
        for source in sources:
            hf_folder, weight_files, use_safetensors = self._prepare_weights(
                source.model_or_path,
                source.revision,
                source.fall_back_to_pt,
                source.allow_patterns_overrides,
                source.safetensors_index_file,
            )
            if use_safetensors and source.model_config is not None:
                weight_files = maybe_add_mtp_safetensors(
                    weight_files,
                    hf_folder,
                    "model.safetensors.index.json",
                    source.model_config.hf_config,
                )
            if use_safetensors:
                weight_files = self._select_safetensors_files(
                    source=source, files=weight_files
                )
            resolved_sources.append(
                DefaultModelLoader.ResolvedSource(
                    source=source,
                    hf_folder=hf_folder,
                    weight_files=tuple(weight_files),
                    use_safetensors=use_safetensors,
                )
            )
        return tuple(resolved_sources)

    @staticmethod
    def start_checkpoint_prefetch(
        resolved_sources: Tuple[ResolvedSource, ...],
        *,
        num_threads: int,
    ) -> CheckpointFilePrefetchHandle:
        """Start CPU-only page-cache staging for already-resolved sources."""
        if not all(source.use_safetensors for source in resolved_sources):
            raise ValueError(
                "Startup weight-loading overlap requires safetensors checkpoints"
            )
        weight_files = sorted(
            {path for source in resolved_sources for path in source.weight_files}
        )
        return _prefetch_all_checkpoints(weight_files, num_threads=num_threads)

    def initialize_model_for_startup(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        """Build the final model structure and GPU parameter storage."""
        target_device = torch.device(device_config.device)
        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = _initialize_model(
                    model_config,
                    self.load_config,
                    quant_config,
                )
        return model

    def prepare_model_for_capture(
        self,
        *,
        model: nn.Module,
        model_config: ModelConfig,
    ) -> nn.Module:
        """Initialize final storage with values safe for graph warmup.

        Mirrors the post-initialization sequence of ``DummyModelLoader``, except
        that parameters are filled with a detectable sentinel instead of random
        values so ``commit_model_weights`` can prove every one of them was
        replaced.

        Note that this runs ``process_weights_after_loading`` on the sentinel
        values, and ``commit_model_weights`` runs it again on the real weights,
        so overlap invokes it once more than the serial path. That is safe for
        the currently supported matrix, where the CUDA unquantized path is a
        no-op, and it is not covered by the storage manifest, which proves
        tensor identity rather than idempotence. Any quantization method that
        mutates weights in place therefore has to be evaluated here before its
        configuration is added to the supported set.
        """
        with set_default_torch_dtype(model_config.dtype):
            initialize_capture_safe_weights(model)
            post_load_weights(model)
            for _, module in model.named_modules():
                quant_method = getattr(module, "quant_method", None)
                if quant_method is None:
                    continue
                quant_method.process_weights_after_loading(module)
        return model.eval()

    def commit_model_weights(
        self,
        *,
        model: nn.Module,
        model_config: ModelConfig,
        resolved_sources: Tuple[ResolvedSource, ...],
        target_device: torch.device,
        startup_prefetch_active: bool,
    ) -> None:
        """Load real checkpoint values into a capture-ready model."""

        def weights_iterator():
            for resolved_source in resolved_sources:
                yield from self._get_weights_iterator(
                    resolved_source.source,
                    resolved_source=resolved_source,
                    startup_prefetch_started=True,
                    startup_prefetch_active=startup_prefetch_active,
                    allow_cooperative=True,
                )

        with set_default_torch_dtype(model_config.dtype):
            self.load_weights_and_postprocess(
                model,
                weights_iterator(),
                target_device,
            )

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(
            model_config.model_path, model_config.revision, fall_back_to_pt=True
        )

    def _load_modelopt_base_model(self, model_config: ModelConfig) -> nn.Module:
        """Load and prepare the base model for ModelOpt quantization.

        This method handles the common model loading logic shared between
        DefaultModelLoader (conditional) and ModelOptModelLoader (dedicated).
        """
        if not HAS_ACCELERATE:
            raise ImportError(
                "accelerate is required for ModelOpt quantization. "
                "Please install it with: pip install accelerate"
            )

        try:
            hf_config = AutoConfig.from_pretrained(
                model_config.model_path,
                trust_remote_code=model_config.trust_remote_code,
                local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            )
        except (KeyError, ValueError):
            from sglang.srt.hf_transformers import get_config

            hf_config = get_config(
                model_config.model_path,
                trust_remote_code=model_config.trust_remote_code,
            )
        with init_empty_weights():
            torch_dtype = getattr(hf_config, "torch_dtype", torch.float16)
            model = AutoModelForCausalLM.from_config(
                hf_config,
                torch_dtype=torch_dtype,
                trust_remote_code=model_config.trust_remote_code,
            )
        max_memory = get_max_memory()
        inferred_device_map = infer_auto_device_map(model, max_memory=max_memory)

        on_cpu = "cpu" in inferred_device_map.values()
        model_kwargs = {"torch_dtype": "auto"}
        device_map = "auto"

        if on_cpu:
            for device in max_memory.keys():
                if isinstance(device, int):
                    max_memory[device] *= DEFAULT_GPU_MEMORY_FRACTION_FOR_CALIBRATION

            logger.warning(
                "Model does not fit to the GPU mem. "
                f"We apply the following memory limit for calibration: \n{max_memory}\n"
                f"If you hit GPU OOM issue, please adjust the memory fraction "
                f"(currently {DEFAULT_GPU_MEMORY_FRACTION_FOR_CALIBRATION}) or "
                "reduce the calibration `batch_size` manually."
            )
            model_kwargs["max_memory"] = max_memory

        model = AutoModelForCausalLM.from_pretrained(
            model_config.model_path,
            config=hf_config,
            device_map=device_map,
            **model_kwargs,
            trust_remote_code=model_config.trust_remote_code,
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
        )
        # Handle both legacy modelopt_quant and unified quantization flags
        if hasattr(model_config, "modelopt_quant") and model_config.modelopt_quant:
            # Legacy approach
            quant_choice_str = model_config.modelopt_quant
            rank0_log(f"ModelOpt quantization requested (legacy): {quant_choice_str}")
        else:
            # Unified approach - extract quantization type
            quant_choice_str = model_config._get_modelopt_quant_type()
            rank0_log(
                f"ModelOpt quantization requested (unified): {model_config.quantization} -> {quant_choice_str}"
            )

        if not isinstance(quant_choice_str, str):
            raise TypeError(
                f"Quantization type must be a string (e.g., 'fp8'), "
                f"got {type(quant_choice_str)}"
            )

        return model

    def construct_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        """Construct the model on ``device_config.device`` before loading weights."""
        target_device = torch.device(device_config.device)
        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype), target_device:
            return _initialize_model(
                model_config,
                self.load_config,
                quant_config,
            )

    def load_weights(
        self,
        *,
        model: nn.Module,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        """Load checkpoint weights into a constructed ``model`` and post-process."""
        target_device = torch.device(device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            self.load_weights_and_postprocess(
                model,
                self._get_all_weights(model_config, model, allow_cooperative=True),
                target_device,
            )
        return model.eval()

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:

        if hasattr(model_config, "modelopt_quant") and model_config.modelopt_quant:
            # Load base model using shared method
            model = self._load_modelopt_base_model(model_config)
            # Note: DefaultModelLoader doesn't do additional quantization processing
            # For full ModelOpt quantization, use ModelOptModelLoader
            return model.eval()

        model = self.construct_model(
            model_config=model_config, device_config=device_config
        )
        return self.load_weights(
            model=model, model_config=model_config, device_config=device_config
        )

    @staticmethod
    def load_weights_and_postprocess(model, weights, target_device):
        DefaultModelLoader.load_weights_only(model, weights, target_device)
        DefaultModelLoader.postprocess_weights(model, target_device)

    @staticmethod
    def load_weights_only(
        model, weights, target_device, *, validate_complete: bool = True
    ):
        # Used in tests to verify memory savings when using online quantization.
        if is_cuda_alike():
            peak_memory = torch.cuda.max_memory_allocated()
            logger.debug(
                "Peak GPU memory before loading weights: %s GiB",
                f"{peak_memory / GIB_BYTES:.3f}",
            )
            memory_start = get_available_gpu_memory(
                target_device.type, gpu_id=torch.cuda.current_device()
            )

        quant_config = getattr(model, "quant_config", None)
        is_nvfp4_online = getattr(quant_config, "is_nvfp4_online", False)
        is_modelopt_fp4_online = (
            quant_config is not None
            and quant_config.get_name() == "modelopt_fp4"
            and not quant_config.is_checkpoint_nvfp4_serialized
        )
        is_mxfp8 = quant_config is not None and quant_config.get_name() == "mxfp8"
        if is_mxfp8:
            weights = (
                (
                    f"{name}_inv" if name.endswith(".weight_scale") else name,
                    loaded_weight,
                )
                for name, loaded_weight in weights
            )

        weights = monokernel_weights_iterator(model=model, weights=weights)
        _load_validated_weights(model, weights, validate_complete=validate_complete)
        if (is_nvfp4_online or is_modelopt_fp4_online) and target_device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Used in tests to verify memory savings when using online quantization.
        if is_cuda_alike():
            memory_end = get_available_gpu_memory(
                target_device.type, gpu_id=torch.cuda.current_device()
            )
            logger.debug(
                "Memory increase during load_weights: %s GiB",
                f"{memory_start - memory_end:.3f}",
            )

    @staticmethod
    def postprocess_weights(model, target_device):
        if QuantizedRLModelLoader.is_reload_scenario(model):
            return
        for module, quant_method in _modules_with_quant_method(model):
            # When quant methods need to process weights after loading
            # (for repacking, quantizing, etc), they expect parameters
            # to be on the global target device. This scope is for the
            # case where cpu offloading is used, where we will move the
            # parameters onto device for processing and back off after.
            with device_loading_context(module, target_device):
                quant_method.process_weights_after_loading(module)
        finalize_gfx115_weight_padding(model)

    @staticmethod
    def restore_weights_before_loading(model, target_device):
        """Undo in-place quant packing so fresh weights can be loaded."""
        if QuantizedRLModelLoader.is_reload_scenario(model):
            return
        for module, quant_method in _modules_with_quant_method(model):
            # AMX packing and the MXFP4 backend wrappers are duck-typed and cannot restore
            if isinstance(quant_method, QuantizeMethodBase):
                with device_loading_context(module, target_device):
                    quant_method.restore_weights_before_loading(module)


class LayeredModelLoader(DefaultModelLoader):
    """Model loader that loads weights layer by layer so that one can quantize a
    layer before loading another to make the peak memory envelope smaller."""

    def __init__(self, load_config: LoadConfig):
        # Back to the default load format
        load_config.load_format = LoadFormat.AUTO
        super().__init__(load_config)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        target_device = torch.device(device_config.device)
        quant_config = self.model_quant_config(model_config)

        with set_default_torch_dtype(model_config.dtype):
            # Create model on meta device
            with torch.device("meta"):
                model = _initialize_model(
                    model_config,
                    self.load_config,
                    quant_config,
                )

            # Check model's layered load support
            if not hasattr(model, "load_weights_to_module"):
                raise ValueError(
                    "LayeredModelLoader requires the model to have a "
                    "`load_weights_to_module` method. "
                    f"{model_config.model_path} does not support it."
                )

            # Get all weights from disk
            weights = self._get_all_weights(model_config, model)

            # Helper function to recursively fill the weights of a module
            def fill_module(module, fqn: List[str], weights):
                """
                fqn: list of strings representing the fully qualified name of `module`.
                """
                # Layer by layer
                for name, submod in module.named_children():
                    fill_module(submod, fqn + [name], weights)

                # First materialize on target device
                module.to_empty(device=target_device, recurse=False)
                fqn_path = ".".join(fqn)
                # Fill weights
                model.load_weights_to_module(
                    fqn_path,
                    weights,
                )

            # Start calling on root module
            fill_module(model, [], weights)

        return model.eval()


class QuantizedRLModelLoader(DefaultModelLoader):
    """FP8 RL loader for audited Qwen2 (legacy/v2) and Qwen3 native loaders.

    Initial loads record native parameter loaders before quantization. Reloads
    invoke the native loader once, deferring FP8 writes; each local destination
    is staged and quantized into its existing FP8 weight and scale buffers.
    Unsupported native loaders are rejected before initialization loads weights.

    Usage:
      --model-path Qwen/Qwen2.5-7B --quantization fp8 --load-format flash_rl
    """

    # Parameter attributes to record for weight reloading
    RECORDED_LOADER_KEYS = [
        "weight_loader",
        "load_qkv_weight",
        "load_column_parallel_weight",
        "load_row_parallel_weight",
        "load_merged_column_weight",
        "output_dim",
        "input_dim",
        "_assert_and_load",
    ]

    # Stacked parameters (Qwen2): shards loaded separately, then combined
    STACKED_PARAMS_MAPPING = [
        ("qkv_proj", ["q_proj", "k_proj", "v_proj"]),
        ("gate_up_proj", ["gate_proj", "up_proj"]),
    ]
    _QKV_SHARD_ALIASES = {
        "q_proj": "q",
        "k_proj": "k",
        "v_proj": "v",
    }

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        logger.info("[QuantizedRL] Profile-free FP8 quantization enabled")

    def _prepare_weights(
        self,
        model_name_or_path: str,
        revision: Optional[str],
        fall_back_to_pt: bool,
        allow_patterns_overrides: Optional[list[str]] = None,
        safetensors_index_file: Optional[str] = SAFE_WEIGHTS_INDEX_NAME,
    ):
        """Standard weight preparation using base model path."""
        logger.info(f"[QuantizedRL] Loading from base model: {model_name_or_path}")
        temp_config = LoadConfig(load_format=LoadFormat.AUTO)
        temp_loader = DefaultModelLoader(temp_config)
        return temp_loader._prepare_weights(
            model_name_or_path,
            revision,
            fall_back_to_pt,
            allow_patterns_overrides,
            safetensors_index_file,
        )

    @staticmethod
    def _bind_method_to_cls(func, obj):
        """Bind function to object instance (for weight_loader methods)."""
        import types

        if hasattr(func, "__self__") or not callable(func):
            return func
        return types.MethodType(func, obj)

    def load_weights_and_postprocess(self, model, weights, target_device):
        """
        Initial load: Load BF16 → Record state → Apply FP8 quantization.
        Called ONCE during model initialization.
        """
        logger.info("[QuantizedRL] Initial load with FP8 quantization")

        original_load_weights = model.load_weights
        native = getattr(original_load_weights, "__func__", original_load_weights)
        if getattr(native, "_supports_quantized_rl_reload", None) is not native:
            raise ValueError(
                f"FlashRL does not support {type(model).__name__}.load_weights: "
                "the native loader has not declared the deferred FP8-write contract. "
                "Supported native loaders are Qwen2ForCausalLM (legacy/v2) and "
                "Qwen3ForCausalLM; use a regular load format for other models."
            )

        def load_weights_proxy(weights):
            if QuantizedRLModelLoader.is_reload_scenario(model):
                logger.info("[QuantizedRL] Using fast path reload in load_weights")
                QuantizedRLModelLoader.rebinding_and_load_weights(
                    model, original_load_weights, weights
                )
            else:
                original_load_weights(weights)

        model.load_weights = load_weights_proxy

        model.load_weights(weights)
        original_weights = dict(model.named_parameters())

        # Record pre-quantization state (shape/stride) for torch.as_strided reset

        model.original_weights_rebuild_keys = {}
        for name, p in original_weights.items():
            model.original_weights_rebuild_keys[name] = {
                "shape": p.shape,
                "stride": p.stride(),
                "dtype": p.dtype,
                "nbytes": p.untyped_storage().nbytes(),
            }

        # Record parameter attributes (weight_loader, etc.) before quantization
        recorded_loader = {
            k: dict() for k in QuantizedRLModelLoader.RECORDED_LOADER_KEYS
        }
        for name, p in original_weights.items():
            for key in QuantizedRLModelLoader.RECORDED_LOADER_KEYS:
                if hasattr(p, key):
                    attr = getattr(p, key)
                    if not callable(attr):
                        recorded_loader[key][name] = attr
                    elif hasattr(attr, "__self__") and p is attr.__self__:
                        recorded_loader[key][name] = attr.__func__  # Store unbound
                    else:
                        recorded_loader[key][name] = attr
        model.recorded_loader = recorded_loader

        # Apply FP8 quantization (creates new Parameters, loses attributes)
        for _, module in model.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                with device_loading_context(module, target_device):
                    quant_method.process_weights_after_loading(module)

        model.flash_rl_initial_load_complete = True
        logger.info("[QuantizedRL] Initial load complete")

    @staticmethod
    def is_reload_scenario(model):
        """Check if model is ready for reloading (initial load completed)."""
        return (
            hasattr(model, "original_weights_rebuild_keys")
            and hasattr(model, "recorded_loader")
            and getattr(model, "flash_rl_initial_load_complete", False) is True
        )

    @staticmethod
    def _resolve_stacked_info(name: str) -> Tuple[str, Optional[str], Optional[Any]]:
        for target, shard_names in QuantizedRLModelLoader.STACKED_PARAMS_MAPPING:
            for idx, shard in enumerate(shard_names):
                components = name.split(".")
                if shard in components:
                    components[components.index(shard)] = target
                    shard_id = (
                        QuantizedRLModelLoader._QKV_SHARD_ALIASES[shard]
                        if target == "qkv_proj"
                        else idx
                    )
                    return ".".join(components), target, shard_id
        return name, None, None

    @staticmethod
    def rebinding_and_load_weights(model, first_time_load_weights, weights):
        """Shard new BF16 weights natively, then quantize into their original buffers."""
        from sglang.kernels.ops.quantization.fp8_kernel import (
            per_token_group_quant_fp8,
        )
        from sglang.srt.layers.quantization.fp8_utils import input_to_float8

        weights_list = list(weights)
        for name, _ in weights_list:
            if name.startswith(("layers.", "embed_tokens.", "norm.")):
                raise ValueError(
                    f"FlashRL reload requires canonical checkpoint names: {name!r} "
                    "must include the 'model.' prefix."
                )
        updated_param_names, is_last_update = (
            QuantizedRLModelLoader._get_updated_params(weights_list, model)
        )
        params = dict(model.named_parameters())
        grouped = collections.defaultdict(list)
        complete_params = set()
        for source_name, weight in weights_list:
            name, _, shard_id = QuantizedRLModelLoader._resolve_stacked_info(
                source_name
            )
            grouped[name].append((source_name, weight))
            if shard_id is None:
                complete_params.add(name)

        row_masks = {}
        # Check coverage before modifying any model parameter. Per-tensor
        # quantization needs the original BF16 values for every destination row.
        for name, sources in grouped.items():
            if name not in params or params[name].dtype not in (
                torch.float8_e4m3fn,
                torch.float8_e4m3fnuz,
            ):
                continue
            rebuild = model.original_weights_rebuild_keys[name]
            layer = model.get_submodule(name.rpartition(".")[0])
            per_channel = layer.weight_scale.shape == (1, rebuild["shape"][0])
            if name in complete_params:
                row_masks[name] = (None, per_channel)
                continue
            marker = nn.Parameter(
                torch.zeros((rebuild["shape"][0], 1), device="cpu"), requires_grad=False
            )
            marker.output_dim = 0
            for source_name, weight in sources:
                _, _, shard_id = QuantizedRLModelLoader._resolve_stacked_info(
                    source_name
                )
                args = () if shard_id is None else (shard_id,)
                layer.weight_loader(
                    marker, torch.ones((weight.shape[0], 1), device="cpu"), *args
                )
            rows = marker.data[:, 0].bool()
            if not per_channel and not rows.all():
                raise ValueError(
                    f"Partial per-tensor FP8 update for {name}: supply all destination "
                    "rows in the same update call, including inside a weight-update session."
                )
            row_masks[name] = (rows, per_channel)

        # Defer only FP8 writes so one native call preserves cross-key lookups
        # and the order of non-FP8 loads, including tied embeddings.
        writes = collections.defaultdict(list)
        native_loaders = {}
        for name in row_masks:
            param = params[name]
            for key, loaders in model.recorded_loader.items():
                if name in loaders and not hasattr(param, key):
                    loader = loaders[name]
                    setattr(
                        param,
                        key,
                        QuantizedRLModelLoader._bind_method_to_cls(loader, param)
                        if callable(loader)
                        else loader,
                    )
            native_loaders[name] = param.weight_loader

            def record_write(*args, _name=name, **kwargs):
                writes[_name].append((args, kwargs))

            param.weight_loader = record_write
        try:
            first_time_load_weights(weights_list)
        finally:
            for name, loader in native_loaders.items():
                params[name].weight_loader = loader

        for name, calls in writes.items():
            param = params[name]
            data = param.data
            rebuild = model.original_weights_rebuild_keys[name]
            layer = model.get_submodule(name.rpartition(".")[0])
            rows, per_channel = row_masks[name]
            complete = rows is None or bool(rows.all())
            staging = torch.empty_strided(
                rebuild["shape"],
                rebuild["stride"],
                dtype=rebuild["dtype"],
                device=data.device,
            )
            param.data = staging
            try:
                for args, kwargs in calls:
                    native_loaders[name](*args, **kwargs)
                local_weight = torch.as_strided(
                    data, rebuild["shape"], rebuild["stride"]
                )
                if per_channel:
                    # Untouched rows never pass through dequantization.
                    if complete:
                        ranges = [(0, staging.shape[0])]
                    else:
                        padded = torch.cat((rows.new_zeros(1), rows, rows.new_zeros(1)))
                        edges = (padded[1:] != padded[:-1]).nonzero().flatten().tolist()
                        ranges = zip(edges[::2], edges[1::2])
                    for begin, end in ranges:
                        per_token_group_quant_fp8(
                            staging[begin:end],
                            staging.shape[-1],
                            output_q=local_weight[begin:end],
                            output_s=layer.weight_scale.data[:, begin:end].t(),
                        )
                else:
                    _, scale = input_to_float8(
                        staging, dtype=data.dtype, out=local_weight
                    )
                    layer.weight_scale.data.copy_(scale)
            finally:
                param.data = data
                # No BF16 destination survives to the next destination or call.
                del staging

        if is_last_update:
            gc.collect()
            current_platform.empty_cache()
        return updated_param_names, is_last_update

    @staticmethod
    def _get_updated_params(weights_list, model):
        """Resolve checkpoint names to parameters owned by this model shard."""
        params = dict(model.named_parameters())
        updated = set()
        is_last_update = False
        for name, _ in weights_list:
            if name == "lm_head.weight":
                is_last_update = True
            name, _, _ = QuantizedRLModelLoader._resolve_stacked_info(name)
            if name in params:
                updated.add(name)
        return sorted(updated), is_last_update


class DummyModelLoader(BaseModelLoader):
    """Model loader that will set model weights to random values."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        if load_config.model_loader_extra_config:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )

    def download_model(self, model_config: ModelConfig) -> None:
        pass  # Nothing to download

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:

        if envs.SGLANG_CPU_QUANTIZATION.get():
            return load_model_with_cpu_quantization(
                self, model_config=model_config, device_config=device_config
            )

        quant_config = self.model_quant_config(model_config)

        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(
                    model_config,
                    self.load_config,
                    quant_config,
                )

            # NOTE(woosuk): For accurate performance evaluation, we assign
            # random values to the weights.
            initialize_dummy_weights(model)

            post_load_weights(model)

            for _, module in model.named_modules():
                quant_method = getattr(module, "quant_method", None)
                if quant_method is not None:
                    quant_method.process_weights_after_loading(module)

        return model.eval()


@dataclasses.dataclass(frozen=True)
class _CooperativeLoadAutoRule:
    """A verified (model, parallelism, target) combination where CooperativeLoad
    is enabled automatically under ``--weight-loader-cooperative=auto``."""

    model_classes: frozenset[str]
    targets: frozenset[str]
    min_tp_size: int = 2
    min_nnodes: int = 1


# Safety margin above the largest shard size required across all TP ranks to
# avoid OOM when allocating the GPU broadcast receive buffer.
_COOPERATIVE_BROADCAST_VRAM_MARGIN_BYTES = 1 << 30

# Verified (model x parallelism x target) table where CooperativeLoad is
# enabled by default under --weight-loader-cooperative=auto.
# TODO(@yz-wqf): Add more verified model families, parallelism layouts
# (including TP=1), and hardware targets to this table as they are validated.
_COOPERATIVE_LOAD_AUTO_RULES: Tuple[_CooperativeLoadAutoRule, ...] = (
    # Multi-node TP / TPxEP / DEP: cuts per-node disk reads by 1/nnodes.
    _CooperativeLoadAutoRule(
        model_classes=frozenset(
            {
                "DeepseekV4ForCausalLM",
                "DeepseekV4ForCausalLMNextN",
                "GlmMoeDsaForCausalLM",
                "GlmMoeDsaForCausalLMNextN",
                "KimiK3ForConditionalGeneration",
                "KimiK31ForConditionalGeneration",
            }
        ),
        targets=frozenset({"cuda"}),
        min_tp_size=2,
        min_nnodes=2,
    ),
    # Single-node and multi-node TP.
    _CooperativeLoadAutoRule(
        model_classes=frozenset({"NemotronHForCausalLM"}),
        targets=frozenset({"cuda"}),
        min_tp_size=2,
        min_nnodes=1,
    ),
)


def _cooperative_load_target() -> Optional[str]:
    """Return the hardware target key for CooperativeLoad, or None if unsupported."""
    if not (torch.cuda.is_available() and current_platform.is_cuda()):
        return None
    if get_platform().is_integrated_gpu:
        return None
    return "cuda"


def _matches_cooperative_auto_rules(
    *,
    model_class_name: Optional[str],
    tp_size: int,
    nnodes: int,
    target: Optional[str],
) -> bool:
    if model_class_name is None or target is None:
        return False
    return any(
        model_class_name in rule.model_classes
        and target in rule.targets
        and tp_size >= rule.min_tp_size
        and nnodes >= rule.min_nnodes
        for rule in _COOPERATIVE_LOAD_AUTO_RULES
    )


def _local_cooperative_vram_headroom(hf_weights_files: List[str]) -> int:
    """Local free VRAM minus the 2-shard cooperative floor (previous yielded
    shard + current broadcast receive buffer) and safety margin."""
    if not hf_weights_files:
        return 0
    max_shard_bytes = max(os.path.getsize(path) for path in hf_weights_files)
    needed = 2 * max_shard_bytes + _COOPERATIVE_BROADCAST_VRAM_MARGIN_BYTES
    device = torch.device("cuda", torch.cuda.current_device())
    free_vram, _ = torch.cuda.mem_get_info(device)
    return free_vram - needed


def _is_elastic_ep_joiner() -> bool:
    """True when this worker is an elastic-EP recover/scale joiner whose
    surviving TP peers are already serving and will not enter startup load
    collectives."""
    moe = getattr(get_exec(), "moe", None)
    return getattr(moe, "ep_join_mode", None) in ("recover", "scale")


def _cooperative_load_group(
    *,
    source: DefaultModelLoader.Source,
    hf_weights_files: List[str],
    mode: str = "on",
    local_eligible: bool = True,
    extra_config: Optional[dict] = None,
):
    """The TP group that splits shard reads under --weight-loader-cooperative, or
    None when disabled, not matched in ``auto`` mode, an elastic-EP joiner,
    ineligible on any rank, the model does not stream its weights, ranks
    disagree on the shard manifest, VRAM is insufficient, or the shards cannot
    be parsed."""
    if mode not in ("auto", "on", "off"):
        raise ValueError(
            f"Invalid --weight-loader-cooperative mode {mode!r}; "
            "expected 'auto', 'on', or 'off'."
        )
    if _is_elastic_ep_joiner():
        return None
    target = _cooperative_load_target()
    if target is None or not model_parallel_is_initialized():
        return None
    group = get_tp_group()
    # TODO(@yz-wqf): Support TP=1 (single-GPU) in the future so single-rank
    # loads can also use multi-fd chunked reads and streaming pinned-bounce H2D
    # without a collective broadcast.
    if group.world_size <= 1:
        return None

    local_reason: Optional[str] = None
    manifest_digest: Optional[str] = None
    vram_headroom: Optional[int] = None
    inflight_exc: Optional[RuntimeError] = None

    if mode == "off":
        local_reason = "disabled by --weight-loader-cooperative=off"
    elif not local_eligible:
        local_reason = "incompatible loader configuration on this rank"
    elif mode == "auto" and not any(
        source.model_class_name in rule.model_classes
        and target in rule.targets
        and group.world_size >= rule.min_tp_size
        for rule in _COOPERATIVE_LOAD_AUTO_RULES
    ):
        local_reason = "model/layout not in cooperative auto rules"
    elif not (
        source.streams_checkpoint_weights is not None
        and source.streams_checkpoint_weights()
    ):
        local_reason = "the model's load_weights does not stream its weights"
    else:
        local_reason, manifest_digest = cooperative_inspect_shards(hf_weights_files)

    if local_reason is None:
        try:
            vram_headroom = _local_cooperative_vram_headroom(hf_weights_files)
        except (OSError, ValueError) as exc:
            local_reason = f"failed to inspect checkpoint shards ({exc})"

    if local_reason is None and extra_config is not None:
        try:
            _cooperative_inflight_bytes(extra_config)
        except RuntimeError as exc:
            if mode == "auto":
                local_reason = "cannot determine host memory limit for read-ahead"
            else:
                inflight_exc = exc
                local_reason = str(exc)

    local_info = (
        mode,
        local_reason,
        manifest_digest,
        vram_headroom,
        socket.gethostname(),
    )
    gathered = group.all_gather_object(local_info)
    tp_nnodes = len({hostname for _, _, _, _, hostname in gathered})

    if inflight_exc is not None:
        raise inflight_exc

    if any(m == "off" for m, _, _, _, _ in gathered):
        return None

    reason = next((r for _, r, _, _, _ in gathered if r is not None), None)
    if reason is None and any(m == "auto" for m, _, _, _, _ in gathered):
        if not _matches_cooperative_auto_rules(
            model_class_name=source.model_class_name,
            tp_size=group.world_size,
            nnodes=tp_nnodes,
            target=target,
        ):
            return None
    if reason is None and len({d for _, _, d, _, _ in gathered}) != 1:
        reason = "TP ranks disagree on checkpoint shard files or safetensors headers"
    if reason is None and min(h for _, _, _, h, _ in gathered) < 0:
        reason = "insufficient free GPU memory for full-shard cooperative buffers"
    if reason is not None:
        if mode == "on":
            logger.info(
                "--weight-loader-cooperative: using the default loader (%s).", reason
            )
        else:
            logger.debug(
                "--weight-loader-cooperative=auto: using the default loader (%s).",
                reason,
            )
        return None
    return group


def _cooperative_inflight_bytes(extra_config: dict) -> int:
    if "max_inflight_bytes" in extra_config:
        return extra_config["max_inflight_bytes"]
    try:
        headroom = host_memory_headroom_bytes()
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            "--weight-loader-cooperative cannot size its read-ahead from the "
            "container memory limit; set max_inflight_bytes (bytes per rank) in "
            "--model-loader-extra-config."
        ) from exc
    # Arbitrary: a quarter of the allocatable host memory (cgroup limit included),
    # split over the node's ranks, since they all pin their read-ahead at once;
    # each --dp-size replica is a separate world of its own.
    ranks = torch.distributed.get_world_size() * get_parallel().dp_size
    ranks_on_node = max(1, ranks // get_parallel().nnodes)
    return headroom // (4 * ranks_on_node)


def _broadcast_shard(group, tensor: torch.Tensor, src: int) -> None:
    # Prefer PyNccl, whose communicator startup already created; torch's NCCL
    # communicator would be created here, inside the weight load.
    pynccl_comm = group.get_available_pynccl_comm()
    if pynccl_comm is None:
        group.broadcast(tensor, src=src)
        return
    # Use all-reduce so NCCL's first broadcast does not allocate connections
    # before KV pool sizing.
    # TODO(@yz-wqf): Switch from zero_() + all_reduce to a direct PyNccl broadcast
    # once broadcast connection memory is reclaimed or amortized, cutting collective
    # traffic in half and avoiding per-shard zeroing on non-owner ranks.
    if group.rank_in_group != src:
        tensor.zero_()
    # Integer sums with zeros are exact; int32 measured ~5-10% faster than uint8.
    words = tensor.view(torch.int32) if tensor.numel() % 4 == 0 else tensor
    with pynccl_comm.change_state(enable=True):
        pynccl_comm.all_reduce(words)


def _checkpoint_shard_rank() -> int:
    """The shard index of this rank's weights in a sharded or remote checkpoint:
    the TP rank, offset by the pipeline stage so stages do not collide."""
    parallel = get_parallel()
    return parallel.pp_rank * parallel.tp_size + parallel.tp_rank


class ShardedStateLoader(BaseModelLoader):
    """
    Model loader that directly loads each worker's model state dict, which
    enables a fast load path for large tensor-parallel models where each worker
    only needs to read its own shard rather than the entire checkpoint. See
    `examples/runtime/engine/save_sharded_state.py` for creating a sharded checkpoint.
    """

    DEFAULT_PATTERN = "model-rank-{rank}-part-{part}.safetensors"

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        extra_config = (
            {}
            if load_config.model_loader_extra_config is None
            else load_config.model_loader_extra_config.copy()
        )
        self.pattern = extra_config.pop("pattern", self.DEFAULT_PATTERN)
        if extra_config:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: "
                f"{load_config.model_loader_extra_config.keys()}"
            )

    @staticmethod
    def _filter_subtensors(tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Filter out all tensors that share the same memory or a subset of the
        memory of another tensor.
        """
        same_storage_groups: Dict[Any, List[Tuple[str, torch.Tensor]]] = (
            collections.defaultdict(list)
        )
        for key, tensor in tensors.items():
            if tensor.numel():
                ptr = tensor.untyped_storage().data_ptr()
                same_storage_groups[tensor.device, ptr].append((key, tensor))

        def get_end_ptr(tensor: torch.Tensor) -> int:
            return tensor.view(-1)[-1].data_ptr() + tensor.element_size()

        result: Dict[str, torch.Tensor] = {}
        for group in same_storage_groups.values():
            for k, t in group:
                if not t.is_contiguous():
                    # End-pointer dedup assumes a flat view; non-contiguous
                    # tensors (e.g. produced by
                    # ``.transpose(...).contiguous().transpose(...)`` in some
                    # quant ``post_load_weights`` paths) cannot be flattened
                    # via ``view(-1)``. Include them directly; downstream
                    # writers call ``.contiguous()`` before save.
                    result[k] = t
                    continue
                a, b = t.data_ptr(), get_end_ptr(t)
                for k2, t2 in group:
                    if not t2.is_contiguous():
                        continue
                    a2, b2 = t2.data_ptr(), get_end_ptr(t2)
                    if a < a2 or b2 < b:
                        continue
                    if a2 < a or b < b2 or not t.is_contiguous():
                        break  # t2 covers strictly more memory than t.
                    if k2 < k:
                        # Same tensors, keep the one with the smaller key.
                        break
                else:
                    result[k] = t
        return result

    def _prepare_weights(self, model_name_or_path: str, revision: Optional[str]):
        if os.path.isdir(model_name_or_path):
            return model_name_or_path
        else:
            allow_patterns = ["*.safetensors"]
            return download_weights_from_hf(
                model_name_or_path,
                self.load_config.download_dir,
                allow_patterns,
                revision,
                ignore_patterns=self.load_config.ignore_patterns,
            )

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(model_config.model_path, model_config.revision)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp8MoEMethod

        local_model_path = self._prepare_weights(
            model_config.model_path, model_config.revision
        )

        quant_config = self.model_quant_config(model_config)

        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(model_config, self.load_config, quant_config)
                padded_weights = {}
                for module_name, module in model.named_modules():
                    quant_method = getattr(module, "quant_method", None)
                    if quant_method is None:
                        continue
                    modelopt_fp8_triton = (
                        isinstance(quant_method, ModelOptFp8MoEMethod)
                        and quant_method.get_moe_runner_backend(module).is_triton()
                    )
                    if modelopt_fp8_triton:
                        original_shapes = {
                            name: module.get_parameter(name).shape
                            for name in ("w13_weight", "w2_weight")
                        }
                    quant_method.process_weights_after_loading(module)
                    if modelopt_fp8_triton:
                        # Old Triton shards have no intermediate padding. Only
                        # record weights whose physical layout actually changed.
                        num_parts = 2 if module.moe_runner_config.is_gated else 1
                        for name, split_dim, parts in (
                            ("w13_weight", 1, num_parts),
                            ("w2_weight", 2, 1),
                        ):
                            if (
                                module.get_parameter(name).shape
                                != original_shapes[name]
                            ):
                                key = f"{module_name}.{name}" if module_name else name
                                padded_weights[key] = (
                                    original_shapes[name],
                                    split_dim,
                                    parts,
                                )
                model._sharded_padded_weights = padded_weights
            self._load_sharded_state_files(
                model, model_config, local_model_path, padded_weights
            )

        return model.eval()

    def _load_sharded_state_files(
        self,
        model: nn.Module,
        model_config: ModelConfig,
        local_model_path: str,
        padded_weights: Dict[str, tuple[torch.Size, int, int]],
    ) -> None:
        from safetensors.torch import safe_open

        rank = _checkpoint_shard_rank()
        pattern = os.path.join(
            local_model_path,
            self.pattern.format(rank=rank, part="*"),
        )
        filepaths = glob.glob(pattern)
        if not filepaths:
            # TODO: support un-sharded checkpoints too
            raise ValueError(
                f"Could not find checkpoint files '{pattern}', only "
                f"pre-sharded checkpoints are currently supported!"
            )
        state_dict = self._filter_subtensors(model.state_dict())
        skipped_vision_prefixes = _skipped_vision_weight_prefixes(
            model, model_config, state_dict
        )
        for path in filepaths:
            with safe_open(path, framework="pt") as f:
                for key in f.keys():  # noqa: SIM118
                    if skipped_vision_prefixes and key.startswith(
                        skipped_vision_prefixes
                    ):
                        continue
                    tensor = f.get_tensor(key)
                    if key in padded_weights and tensor.shape != state_dict[key].shape:
                        original_shape, split_dim, num_parts = padded_weights[key]
                        self._copy_padded_shard(
                            destination=state_dict[key],
                            source=tensor,
                            original_shape=original_shape,
                            split_dim=split_dim,
                            num_parts=num_parts,
                        )
                        state_dict.pop(key)
                        continue
                    # If loading with LoRA enabled, additional padding may
                    # be added to certain parameters. We only load into a
                    # narrowed view of the parameter data.
                    param_data = state_dict[key].data
                    param_shape = state_dict[key].shape
                    for dim, size in enumerate(tensor.shape):
                        if size < param_shape[dim]:
                            param_data = param_data.narrow(dim, 0, size)
                    if tensor.shape != param_shape:
                        logger.warning(
                            "loading tensor of shape %s into "
                            "parameter '%s' of shape %s",
                            tensor.shape,
                            key,
                            param_shape,
                        )
                    param_data.copy_(tensor)
                    state_dict.pop(key)
        if state_dict:
            raise ValueError(f"Missing keys {tuple(state_dict)} in loaded state!")

        post_load_weights(model)

    def reload_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        """Reload pre-sharded safetensors weights into an existing model in place."""
        local_model_path = self._prepare_weights(
            model_config.model_path, model_config.revision
        )
        # Only a model loaded from sharded state has a known, safe rollback
        # layout. Never infer the unpadded dimensions from a replacement file.
        self._load_sharded_state_files(
            model, model_config, local_model_path, model._sharded_padded_weights
        )

    @staticmethod
    def _copy_padded_shard(
        destination: torch.Tensor,
        source: torch.Tensor,
        *,
        original_shape: torch.Size,
        split_dim: int,
        num_parts: int,
    ) -> None:
        """Restore projections independently into a post-load-padded buffer."""
        if source.shape != original_shape:
            raise ValueError(
                f"Unexpected processed shard shape {tuple(source.shape)}; "
                f"expected {tuple(original_shape)} or {tuple(destination.shape)}"
            )
        destination.zero_()
        for src, dst in zip(
            source.chunk(num_parts, dim=split_dim),
            destination.chunk(num_parts, dim=split_dim),
        ):
            dst.narrow(split_dim, 0, src.shape[split_dim]).copy_(src)

    @staticmethod
    def save_model(
        model: torch.nn.Module,
        path: str,
        pattern: Optional[str] = None,
        max_size: Optional[int] = None,
    ) -> None:
        from safetensors.torch import save_file

        if pattern is None:
            pattern = ShardedStateLoader.DEFAULT_PATTERN
        rank = _checkpoint_shard_rank()
        part_idx = 0
        total_size = 0
        state_dict = ShardedStateLoader._filter_subtensors(model.state_dict())
        state_dict_part: Dict[str, torch.Tensor] = {}
        for key, tensor in state_dict.items():
            param_size = tensor.nelement() * tensor.element_size()
            if max_size is not None and total_size + param_size > max_size:
                filename = pattern.format(rank=rank, part=part_idx)
                save_file(
                    state_dict_part,
                    os.path.join(path, filename),
                )
                part_idx += 1
                total_size = 0
                state_dict_part = {}
            state_dict_part[key] = tensor
            total_size += param_size
        if len(state_dict_part) > 0:
            filename = pattern.format(rank=rank, part=part_idx)
            save_file(
                state_dict_part,
                os.path.join(path, filename),
            )


class PreshardedModelLoader(DefaultModelLoader):
    """Dump/reload post-process weights under ``<model_path>/presharded/<subdir>/``.

    Optional roots in ``model_loader_extra_config`` (subdir still appended):
    ``presharded_path`` (target), ``draft_presharded_path`` (speculative draft).
    Dump dir must be shared across ranks/nodes.
    """

    DEFAULT_SUBDIR = "presharded"
    MAX_FILE_BYTES = 20 * (1024**3)
    CHECKSUM_FILENAME = "checksum.json"
    READY_FILENAME = "READY"
    TMP_SUBDIR = "_tmp_presharding"
    PLAN_VERSION = 1
    DEFAULT_HASH_NUM_THREADS = 8
    _CONTENT_HASH_HEX_LEN = 32

    def __init__(self, load_config: LoadConfig):
        extra = (
            {}
            if load_config.model_loader_extra_config is None
            else dict(load_config.model_loader_extra_config)
        )
        self._presharded_path_override = extra.pop("presharded_path", None)
        self._draft_presharded_path_override = extra.pop("draft_presharded_path", None)
        self._max_file_bytes = int(extra.pop("max_file_bytes", self.MAX_FILE_BYTES))
        self._hash_num_threads = int(
            extra.pop("hash_num_threads", self.DEFAULT_HASH_NUM_THREADS)
        )
        self._verify_on_load = bool(extra.pop("verify_on_load", False))
        load_config.model_loader_extra_config = extra
        load_config.load_format = LoadFormat.AUTO
        super().__init__(load_config)

    def download_model(self, model_config: ModelConfig) -> None:
        presharded_dir = self._presharded_dir(model_config)
        if not self._presharded_ready(presharded_dir):
            super().download_model(model_config)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        shard_config = self._collect_shard_config(
            model_config, torch.device(device_config.device)
        )
        presharded_dir = self._presharded_dir(model_config, shard_config)
        if self._presharded_ready(presharded_dir) and self._shard_config_matches(
            presharded_dir, shard_config
        ):
            logger.info("Loading from presharded checkpoint at %s", presharded_dir)
            return self._load_from_presharded(
                model_config, device_config, presharded_dir
            )
        logger.info(
            "No presharded checkpoint at %s; doing first-time load and dump.",
            presharded_dir,
        )
        return self._first_time_load_and_dump(
            model_config, device_config, presharded_dir, shard_config
        )

    @classmethod
    def _presharded_ready(cls, presharded_dir: str) -> bool:
        return os.path.isfile(os.path.join(presharded_dir, cls.READY_FILENAME))

    def _presharded_dir(
        self,
        model_config: ModelConfig,
        shard_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        if shard_config is None:
            shard_config = self._collect_shard_config(model_config)
        subfolder = self._build_subfolder_name(shard_config)
        if model_config.is_draft_model:
            root = self._draft_presharded_path_override
        else:
            root = self._presharded_path_override
        if root is None:
            root = os.path.join(model_config.model_path, self.DEFAULT_SUBDIR)
        return os.path.join(root, subfolder)

    def _collect_shard_config(
        self, model_config: ModelConfig, target_device: Optional[torch.device] = None
    ) -> Dict[str, Any]:
        def _safe(fn) -> int:
            try:
                return fn()
            except (AssertionError, AttributeError, RuntimeError, ValueError):
                return 1

        from sglang.srt.layers.dp_attention import get_moe_cp_size
        from sglang.srt.layers.moe.utils import (
            MoeRunnerBackend,
            get_moe_a2a_backend,
            get_moe_runner_backend,
        )

        parallel = get_parallel()
        shard_config = {
            "tp": _safe(lambda: parallel.tp_size),
            "dp": _safe(get_moe_cp_size),
            "ep": _safe(lambda: parallel.moe_ep_size),
            "pp": _safe(lambda: parallel.pp_size),
            "moe_dense_tp_size": parallel.moe_dense_tp_size,
            "moe_dp_size": get_parallel().moe_dp_size,
            "enable_dp_lm_head": parallel.enable_dp_lm_head,
            "enable_fp32_lm_head": get_exec().features.enable_fp32_lm_head,
            "quantization": model_config.quantization,
            "model_dtype": str(model_config.dtype),
            "ep_num_redundant_experts": get_exec().moe.ep_num_redundant_experts,
            "enable_eplb": get_exec().moe.enable_eplb,
            "init_expert_location": self._normalize_init_expert_location(
                get_exec().moe.init_expert_location
            ),
            "structural_signature": self._compute_structural_signature(model_config),
        }
        if model_config.quantization in ("modelopt", "modelopt_fp8", "modelopt_mixed"):
            # The meta-model signature precedes post-load padding. Include the
            # layout revision even when Triton is selected via a backend fallback.
            shard_config["modelopt_fp8_moe_layout_version"] = 1
        a2a_backend = get_moe_a2a_backend()
        runner_backend = get_moe_runner_backend()
        if runner_backend.is_flashinfer_cutedsl() and (
            a2a_backend.is_none() or a2a_backend.is_flashinfer()
        ):
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                use_cutedsl_moe_swap_ab,
            )

            # Presharded files contain processed rows; equal shapes do not
            # distinguish old up64/gate64 weights from swap-AB up16/gate16.
            shard_config["flashinfer_cutedsl_swap_ab"] = use_cutedsl_moe_swap_ab(
                target_device or torch.device(current_platform.device_type)
            )
        elif runner_backend == MoeRunnerBackend.LORA_CUTEDSL:
            # Presharded files store post-processed scales; equal shapes do not
            # distinguish raw canonical scales from in-place swizzled atoms.
            # Name the swizzled families so adding MXFP4/MXFP8 later bumps the key.
            shard_config["lora_cutedsl_swizzled_blockscale"] = "nvfp4"
        return shard_config

    @staticmethod
    def _normalize_init_expert_location(value: Optional[str]) -> Optional[str]:
        if value is None or value == "trivial":
            return value
        if value.endswith((".json", ".pt")) and os.path.isfile(value):
            h = hashlib.sha1()
            with open(value, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            return f"file:{os.path.basename(value)}:sha1:{h.hexdigest()[:16]}"
        return value

    def _build_subfolder_name(self, shard_config: Dict[str, Any]) -> str:
        combined = hashlib.sha1(
            json.dumps(shard_config, sort_keys=True).encode()
        ).hexdigest()[:16]
        return f"TP-{shard_config['tp']}-sig-{combined}"

    def _shard_config_matches(
        self, presharded_dir: str, shard_config: Dict[str, Any]
    ) -> bool:
        try:
            with open(os.path.join(presharded_dir, self.CHECKSUM_FILENAME)) as f:
                stored = json.load(f).get("shard_config")
        except (OSError, ValueError):
            stored = None
        current = json.loads(json.dumps(shard_config))
        if stored == current:
            return True
        logger.warning(
            "Presharded checkpoint at %s was dumped with a different shard "
            "config than the current launch (stored=%s, current=%s). "
            "Treating as a cache miss and re-dumping.",
            presharded_dir,
            stored,
            current,
        )
        return False

    def _compute_structural_signature(self, model_config: ModelConfig) -> Optional[str]:
        local_sig = self._compute_local_structural_signature(model_config)
        return self._make_rank_invariant_structural_signature(local_sig)

    def _compute_local_structural_signature(
        self, model_config: ModelConfig
    ) -> Optional[str]:
        from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT

        def _clear_meta_rope_cache() -> None:
            meta_keys = [
                k
                for k, v in _ROPE_DICT.items()
                if any(p.device.type == "meta" for p in v.parameters())
                or any(b.device.type == "meta" for b in v.buffers())
            ]
            for k in meta_keys:
                del _ROPE_DICT[k]

        try:
            quant_config = self.model_quant_config(model_config)
            with set_default_torch_dtype(model_config.dtype):
                with torch.device("meta"):
                    meta_model = _initialize_model(
                        model_config, self.load_config, quant_config
                    )
                state_dict = meta_model.state_dict()
                sig_input = sorted(
                    (name, tuple(t.shape), str(t.dtype))
                    for name, t in state_dict.items()
                )
            del meta_model
            return self._hash_structural_signature(sig_input)
        except Exception as e:
            logger.warning(
                "Failed to build structural signature for presharded cache key "
                "(model_type=%s): %s",
                getattr(
                    getattr(model_config, "hf_config", None), "model_type", "unknown"
                ),
                e,
            )
            return None
        finally:
            _clear_meta_rope_cache()

    @classmethod
    def _make_rank_invariant_structural_signature(
        cls, local_sig: Optional[str]
    ) -> Optional[str]:
        try:
            from sglang.srt.runtime_context import get_parallel

            group = get_parallel().world_group
            if group.world_size <= 1:
                return local_sig
            all_sigs = group.all_gather_object(local_sig)
        except (AssertionError, AttributeError, RuntimeError):
            return local_sig

        if all(s is None for s in all_sigs):
            return None
        return hashlib.sha1(repr(all_sigs).encode()).hexdigest()[:16]

    @staticmethod
    def _hash_structural_signature(
        sig_input: List[Tuple[str, Tuple[int, ...], str]],
    ) -> str:
        h = hashlib.sha1(repr(sig_input).encode())
        return h.hexdigest()[:16]

    @staticmethod
    def _world_rank_and_size() -> Tuple[int, int]:
        from sglang.srt.runtime_context import get_parallel

        try:
            g = get_parallel().world_group
            return g.rank_in_group, g.world_size
        except (AssertionError, AttributeError, RuntimeError):
            return 0, 1

    @staticmethod
    def _world_barrier() -> None:
        from sglang.srt.runtime_context import get_parallel

        try:
            get_parallel().world_group.barrier()
        except (AssertionError, AttributeError, RuntimeError):
            pass

    @staticmethod
    def _new_content_hasher():
        import xxhash

        return xxhash.xxh3_128()

    @staticmethod
    def _hash_tensor(tensor: torch.Tensor) -> str:
        # CPU copy so concurrent dump workers cannot race CUDA D2H hashing.
        t = tensor.detach()
        prefix = str(tuple(t.shape)).encode() + str(t.dtype).encode()
        h = PreshardedModelLoader._new_content_hasher()
        h.update(prefix)

        if t.numel() == 0:
            return h.hexdigest()

        cpu = t.contiguous().to(device="cpu", copy=True).contiguous()
        flat_u8 = cpu.reshape(-1).view(torch.uint8)
        h.update(memoryview(flat_u8.numpy()))
        return h.hexdigest()

    def _verify_rank_checksum(
        self,
        verify_hashes: List[Tuple[str, str]],
        plan: Dict[str, Any],
        rank: int,
        presharded_dir: str,
    ) -> None:
        expected = plan.get("rank_checksums", {}).get(str(rank))
        if expected is None:
            raise ValueError(
                f"Plan at {presharded_dir} has no rank_checksums entry for "
                f"rank {rank}; cannot verify. Set "
                f"--model-loader-extra-config '{{\"verify_on_load\": false}}' "
                f"to skip verification, or re-dump the checkpoint."
            )

        total = 0
        for name, content_hash in verify_hashes:
            d = PreshardedModelLoader._fold_name_content_digest(name, content_hash)
            total = (total + int.from_bytes(d[:8], "big")) & 0xFFFFFFFFFFFFFFFF
        actual = format(total, "016x")

        if actual != expected:
            raise ValueError(
                f"Rank-{rank} checksum mismatch for presharded checkpoint at "
                f"{presharded_dir}: expected {expected}, got {actual}. The "
                f"checkpoint files may be corrupted; re-dump or skip "
                f"verification with --model-loader-extra-config "
                f"'{{\"verify_on_load\": false}}'."
            )

    @staticmethod
    def _fold_name_content_digest(name: str, content_hash: str) -> bytes:
        h = PreshardedModelLoader._new_content_hasher()
        h.update((name + ":" + content_hash).encode("utf-8"))
        return h.digest()

    @staticmethod
    def _collect_extra_tensors(model: nn.Module) -> Dict[str, torch.Tensor]:
        seen: set = set()
        param_storages: set = set()
        for name, tensor in model.state_dict().items():
            seen.add(name)
            if tensor.numel() > 0:
                param_storages.add((tensor.device, tensor.untyped_storage().data_ptr()))
        extras: Dict[str, torch.Tensor] = {}
        for module_name, module in model.named_modules():
            prefix = f"{module_name}." if module_name else ""
            for attr_name in list(vars(module).keys()):
                if attr_name.startswith("_"):
                    continue
                try:
                    val = getattr(module, attr_name)
                except AttributeError:
                    continue
                if isinstance(val, torch.Tensor) and not isinstance(
                    val, torch.nn.Parameter
                ):
                    full_name = f"{prefix}{attr_name}"
                    if full_name in seen:
                        continue
                    if val.numel() > 0:
                        key = (val.device, val.untyped_storage().data_ptr())
                        if key in param_storages:
                            continue
                    extras[full_name] = val
        return extras

    @staticmethod
    def _rebind_parameter_aliases(model: nn.Module) -> None:
        for _, module in model.named_modules():
            if isinstance(module, GemmaRMSNorm):
                module.refresh_gemma_weight()

            attn = getattr(module, "attn", None)
            conv1d = getattr(module, "conv1d", None)
            if attn is None:
                continue
            if hasattr(module, "A_log") and hasattr(attn, "A_log"):
                attn.A_log = module.A_log
            if hasattr(module, "dt_bias") and hasattr(attn, "dt_bias"):
                attn.dt_bias = module.dt_bias
            if conv1d is None:
                continue
            cweight = getattr(conv1d, "weight", None)
            if cweight is not None and isinstance(attn, RadixLinearAttention):
                attn.refresh_conv_weights(cweight)
            if hasattr(conv1d, "bias") and hasattr(attn, "bias"):
                attn.bias = conv1d.bias

    def _ensure_presharded_dir_writable(self, presharded_dir: str) -> None:
        rank, _ = self._world_rank_and_size()
        try:
            os.makedirs(presharded_dir, exist_ok=True)
            if rank == 0:
                probe = os.path.join(presharded_dir, ".presharded_write_probe")
                last_err: Optional[OSError] = None
                for _ in range(5):
                    try:
                        with open(probe, "w") as f:
                            f.write("ok")
                        os.unlink(probe)
                        last_err = None
                        break
                    except OSError as e:
                        last_err = e
                        os.makedirs(presharded_dir, exist_ok=True)
                        time.sleep(0.05)
                if last_err is not None:
                    raise last_err
        except OSError as e:
            raise RuntimeError(
                f"Presharded dump directory is not writable: {presharded_dir}. "
                "Set model_loader_extra_config "
                '\'{"presharded_path": "..."}\' (or draft_presharded_path for '
                "the draft model) to a writable shared filesystem path. "
                f"Original error: {e}"
            ) from e
        self._world_barrier()

    def _first_time_load_and_dump(
        self,
        model_config: ModelConfig,
        device_config: DeviceConfig,
        presharded_dir: str,
        shard_config: Dict[str, Any],
    ) -> nn.Module:
        self._ensure_presharded_dir_writable(presharded_dir)
        target_device = torch.device(device_config.device)
        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = _initialize_model(model_config, self.load_config, quant_config)
            self.load_weights_and_postprocess(
                model,
                self._get_all_weights(model_config, model),
                target_device,
            )

            state_dict = dict(model.state_dict())
            extras = self._collect_extra_tensors(model)
            self._dump_state_to_disk(state_dict, extras, presharded_dir, shard_config)
            del state_dict
            del extras
            gc.collect()

        return model.eval()

    def _dump_state_to_disk(
        self,
        state_dict: Dict[str, torch.Tensor],
        extras: Dict[str, torch.Tensor],
        presharded_dir: str,
        shard_config: Dict[str, Any],
    ) -> None:
        rank, world_size = self._world_rank_and_size()
        tmp_dir = os.path.join(presharded_dir, self.TMP_SUBDIR)
        if rank == 0:
            ready_path = os.path.join(presharded_dir, self.READY_FILENAME)
            if os.path.isfile(ready_path):
                os.unlink(ready_path)
            os.makedirs(tmp_dir, exist_ok=True)
        self._world_barrier()

        items: List[Tuple[str, torch.Tensor, bool]] = []
        items.extend((n, t, False) for n, t in state_dict.items())
        items.extend((n, t, True) for n, t in extras.items())

        def _entry(item: Tuple[str, torch.Tensor, bool]) -> Tuple[str, Dict[str, Any]]:
            name, tensor, is_extra = item
            return name, {
                "checksum": self._hash_tensor(tensor),
                "size": tensor.numel() * tensor.element_size(),
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "is_extra": is_extra,
            }

        manifest: Dict[str, Dict[str, Any]] = {}
        num_workers = min(max(1, len(items)), self._hash_num_threads)
        if num_workers <= 1:
            for it in items:
                name, info = _entry(it)
                manifest[name] = info
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_workers,
                thread_name_prefix="presharded-hash",
            ) as ex:
                for name, info in ex.map(_entry, items):
                    manifest[name] = info

        with open(os.path.join(tmp_dir, f"manifest_{rank:05d}.json"), "w") as f:
            json.dump(manifest, f)
        self._world_barrier()

        if rank == 0:
            plan = self._build_dump_plan(world_size, tmp_dir, self._max_file_bytes)
            plan["shard_config"] = shard_config
            with open(os.path.join(presharded_dir, self.CHECKSUM_FILENAME), "w") as f:
                json.dump(plan, f, indent=2)
        self._world_barrier()

        with open(os.path.join(presharded_dir, self.CHECKSUM_FILENAME)) as f:
            plan = json.load(f)
        all_tensors = {**state_dict, **extras}
        self._dump_files_for_rank(all_tensors, plan, rank, presharded_dir)
        self._world_barrier()

        if rank == 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            ready_path = os.path.join(presharded_dir, self.READY_FILENAME)
            with open(ready_path, "w") as f:
                json.dump(
                    {
                        "plan_version": self.PLAN_VERSION,
                        "world_size": world_size,
                        "created_at": time.time(),
                    },
                    f,
                )
        self._world_barrier()

    @staticmethod
    def _make_filename(
        file_id: int, rank_list: Tuple[int, ...], is_common: bool
    ) -> str:
        if is_common:
            return f"model-{file_id:05d}-common.safetensor"
        rank_str = ",".join(f"{r:03d}" for r in rank_list)
        return f"model-{file_id:05d}-rank-{rank_str}.safetensor"

    @classmethod
    def _build_dump_plan(
        cls, world_size: int, tmp_dir: str, max_file_bytes: int
    ) -> Dict[str, Any]:
        rank_to_manifest: Dict[int, Dict[str, Dict[str, Any]]] = {}
        for r in range(world_size):
            manifest_path = os.path.join(tmp_dir, f"manifest_{r:05d}.json")
            try:
                with open(manifest_path) as f:
                    rank_to_manifest[r] = json.load(f)
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"Rank {r} did not write {manifest_path}. The presharded "
                    "dump directory must be on a filesystem shared by all "
                    "ranks/nodes (set presharded_path / draft_presharded_path "
                    "to a shared path if model_path is node-local)."
                ) from e

        checksum_to_entries: Dict[str, List[Tuple[int, str, Dict[str, Any]]]] = (
            collections.defaultdict(list)
        )
        name_to_is_extra: Dict[Tuple[int, str], bool] = {}
        for r, manifest in rank_to_manifest.items():
            for name, info in manifest.items():
                checksum_to_entries[info["checksum"]].append((r, name, info))
                name_to_is_extra[(r, name)] = bool(info.get("is_extra", False))

        tensor_records: List[Dict[str, Any]] = []
        for checksum, entries in checksum_to_entries.items():
            sizes = {info["size"] for _, _, info in entries}
            if len(sizes) != 1:
                raise RuntimeError(
                    f"Checksum {checksum} maps to inconsistent sizes {sizes}; "
                    f"this indicates a hash collision or stale manifest."
                )
            size = next(iter(sizes))
            ranks = sorted({r for r, _, _ in entries})
            rank_to_names: Dict[str, List[str]] = collections.defaultdict(list)
            for r, n, _ in entries:
                rank_to_names[str(r)].append(n)
            tensor_records.append(
                {
                    "checksum": checksum,
                    "size": size,
                    "rank_list": ranks,
                    "rank_to_names": {k: sorted(v) for k, v in rank_to_names.items()},
                }
            )

        by_rank_list: Dict[Tuple[int, ...], List[Dict[str, Any]]] = (
            collections.defaultdict(list)
        )
        for rec in tensor_records:
            by_rank_list[tuple(rec["rank_list"])].append(rec)

        files: List[Dict[str, Any]] = []
        next_file_id = 0
        for rank_tuple, recs in by_rank_list.items():
            recs.sort(key=lambda r: -r["size"])
            is_common = len(rank_tuple) == world_size and rank_tuple == tuple(
                range(world_size)
            )
            writer_load = {wr: 0 for wr in rank_tuple}
            writer_records: Dict[int, List[Dict[str, Any]]] = {
                wr: [] for wr in rank_tuple
            }
            for rec in recs:
                wr = min(rank_tuple, key=lambda r: writer_load[r])
                writer_records[wr].append(rec)
                writer_load[wr] += rec["size"]

            for wr, wr_recs in writer_records.items():
                cur_size = 0
                cur_tensors: List[Dict[str, Any]] = []
                for rec in wr_recs:
                    if cur_tensors and cur_size + rec["size"] > max_file_bytes:
                        files.append(
                            {
                                "filename": cls._make_filename(
                                    next_file_id, rank_tuple, is_common
                                ),
                                "writer_rank": wr,
                                "rank_list": (None if is_common else list(rank_tuple)),
                                "is_common": is_common,
                                "tensors": cur_tensors,
                            }
                        )
                        next_file_id += 1
                        cur_size = 0
                        cur_tensors = []
                    cur_tensors.append(
                        {
                            "stored_key": rec["checksum"],
                            "size": rec["size"],
                            "rank_to_names": rec["rank_to_names"],
                        }
                    )
                    cur_size += rec["size"]
                if cur_tensors:
                    files.append(
                        {
                            "filename": cls._make_filename(
                                next_file_id, rank_tuple, is_common
                            ),
                            "writer_rank": wr,
                            "rank_list": (None if is_common else list(rank_tuple)),
                            "is_common": is_common,
                            "tensors": cur_tensors,
                        }
                    )
                    next_file_id += 1

        rank_to_reads: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
        for f in files:
            for t in f["tensors"]:
                for r_str, names in t["rank_to_names"].items():
                    for name in names:
                        rank_to_reads[int(r_str)].append(
                            {
                                "filename": f["filename"],
                                "stored_key": t["stored_key"],
                                "name": name,
                                "is_extra": name_to_is_extra.get(
                                    (int(r_str), name), False
                                ),
                            }
                        )

        rank_checksums: Dict[str, str] = {}
        for r in range(world_size):
            total = 0
            for rec in rank_to_reads.get(r, []):
                d = cls._fold_name_content_digest(rec["name"], rec["stored_key"])
                total = (total + int.from_bytes(d[:8], "big")) & 0xFFFFFFFFFFFFFFFF
            rank_checksums[str(r)] = format(total, "016x")

        return {
            "version": cls.PLAN_VERSION,
            "world_size": world_size,
            "files": files,
            "rank_to_reads": {str(r): v for r, v in rank_to_reads.items()},
            "rank_checksums": rank_checksums,
        }

    def _dump_files_for_rank(
        self,
        state_dict: Dict[str, torch.Tensor],
        plan: Dict[str, Any],
        rank: int,
        presharded_dir: str,
    ) -> None:
        from safetensors.torch import save_file

        for f in plan["files"]:
            if f["writer_rank"] != rank:
                continue
            tensors_to_save: Dict[str, torch.Tensor] = {}
            for t in f["tensors"]:
                names_for_this_rank = t["rank_to_names"].get(str(rank))
                if not names_for_this_rank:
                    raise RuntimeError(
                        f"writer_rank {rank} is missing tensor {t['stored_key']} "
                        f"for file {f['filename']}; plan is inconsistent."
                    )
                name_for_this_rank = names_for_this_rank[0]
                tensor = (
                    state_dict[name_for_this_rank]
                    .detach()
                    .to(device="cpu", copy=False)
                    .contiguous()
                )
                tensors_to_save[t["stored_key"]] = tensor
            save_file(tensors_to_save, os.path.join(presharded_dir, f["filename"]))

    @staticmethod
    def _read_presharded_file(
        full_path: str, stored_keys: List[str]
    ) -> Dict[str, torch.Tensor]:
        from safetensors.torch import safe_open

        with safe_open(full_path, framework="pt") as fh:
            return {key: fh.get_tensor(key) for key in stored_keys}

    def _apply_presharded_file(
        self,
        *,
        items: List[Dict[str, Any]],
        cached: Dict[str, torch.Tensor],
        model: nn.Module,
        state_dict: Dict[str, torch.Tensor],
        target_device: torch.device,
        loaded_param_keys: set,
        verify_hashes: List[Tuple[str, str]],
    ) -> None:
        if self._verify_on_load:
            keys = list(cached.keys())
            n_workers = min(max(1, len(keys)), self._hash_num_threads)

            def _hash_one(key, _cached=cached):
                return key, self._hash_tensor(_cached[key])

            if n_workers <= 1:
                key_to_hash = dict(_hash_one(k) for k in keys)
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=n_workers,
                    thread_name_prefix="presharded-verify",
                ) as ex:
                    key_to_hash = dict(ex.map(_hash_one, keys))
            for r in items:
                verify_hashes.append((r["name"], key_to_hash[r["stored_key"]]))

        for r in items:
            tensor = cached[r["stored_key"]]
            if r.get("is_extra"):
                module_path, _, attr_name = r["name"].rpartition(".")
                module = model.get_submodule(module_path) if module_path else model
                if hasattr(module, attr_name):
                    try:
                        delattr(module, attr_name)
                    except AttributeError:
                        pass
                setattr(module, attr_name, tensor.to(target_device))
                continue
            if r["name"] not in state_dict:
                continue
            param_data = state_dict[r["name"]].data
            param_shape = state_dict[r["name"]].shape
            for dim, size in enumerate(tensor.shape):
                if size < param_shape[dim]:
                    param_data = param_data.narrow(dim, 0, size)
            if tensor.shape != param_data.shape:
                raise ValueError(
                    f"Presharded tensor shape mismatch for '{r['name']}': "
                    f"dumped {tuple(tensor.shape)} vs parameter slice "
                    f"{tuple(param_data.shape)} (full param {tuple(param_shape)}). "
                    "Re-dump with matching quant/parallel config, or set "
                    "verify_on_load and check process_weights_after_loading."
                )
            param_data.copy_(tensor)
            loaded_param_keys.add(r["name"])

        cached.clear()
        del cached

    def _load_from_presharded(
        self,
        model_config: ModelConfig,
        device_config: DeviceConfig,
        presharded_dir: str,
    ) -> nn.Module:
        target_device = torch.device(device_config.device)
        quant_config = self.model_quant_config(model_config)

        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = _initialize_model(model_config, self.load_config, quant_config)

            for _, module in model.named_modules():
                quant_method = getattr(module, "quant_method", None)
                if quant_method is not None:
                    with device_loading_context(module, target_device):
                        quant_method.process_weights_after_loading(module)

            rank, _ = self._world_rank_and_size()
            with open(os.path.join(presharded_dir, self.CHECKSUM_FILENAME)) as f:
                plan = json.load(f)
            if plan.get("version") != self.PLAN_VERSION:
                raise ValueError(
                    f"Unsupported presharded plan version {plan.get('version')!r} "
                    f"at {presharded_dir}; expected {self.PLAN_VERSION}."
                )

            state_dict = dict(model.state_dict())
            reads = plan.get("rank_to_reads", {}).get(str(rank), [])

            by_file: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
            for r in reads:
                by_file[r["filename"]].append(r)

            loaded_param_keys: set = set()
            verify_hashes: List[Tuple[str, str]] = []
            for filename, items in by_file.items():
                stored_keys = list(dict.fromkeys(r["stored_key"] for r in items))
                cached = self._read_presharded_file(
                    os.path.join(presharded_dir, filename), stored_keys
                )
                self._apply_presharded_file(
                    items=items,
                    cached=cached,
                    model=model,
                    state_dict=state_dict,
                    target_device=target_device,
                    loaded_param_keys=loaded_param_keys,
                    verify_hashes=verify_hashes,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            loaded_storages: set = set()
            for k in loaded_param_keys:
                t = state_dict[k]
                if t.numel() > 0:
                    loaded_storages.add((t.device, t.untyped_storage().data_ptr()))
            missing = []
            for k, t in state_dict.items():
                if k in loaded_param_keys:
                    continue
                if t.numel() == 0:
                    continue
                storage_key = (t.device, t.untyped_storage().data_ptr())
                if storage_key not in loaded_storages:
                    missing.append(k)
            if missing:
                raise ValueError(
                    f"Missing keys {tuple(sorted(missing))} in presharded "
                    f"checkpoint at {presharded_dir}."
                )

            self._rebind_parameter_aliases(model)

            if self._verify_on_load:
                self._verify_rank_checksum(verify_hashes, plan, rank, presharded_dir)

        return model.eval()


class BitsAndBytesModelLoader(BaseModelLoader):
    """Model loader to load model weights with BitAndBytes quantization."""

    possible_config_file_names = ["adapter_config.json"]

    default_target_modules = [
        ".gate_proj.",
        ".down_proj.",
        ".up_proj.",
        ".q_proj.",
        ".k_proj.",
        ".v_proj.",
        ".o_proj.",
        ".fc1.",
        ".fc2.",
        ".dense.",
        ".query_key_value.",
        ".qkv_proj.",
        ".dense_h_to_4h.",
        ".dense_4h_to_h.",
        ".out_proj.",
    ]

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)

        # we don't need to quantize the whole model, only the target modules
        # that are specified in the adapter config file. If the adapter config
        # file is not provided, we will quantize the default modules.
        if (
            not load_config.model_loader_extra_config
            or "qlora_adapter_name_or_path" not in load_config.model_loader_extra_config
        ):
            self.target_modules = []
            return

        qlora_adapter = load_config.model_loader_extra_config[
            "qlora_adapter_name_or_path"
        ]

        config_file_path = self._get_config_file(qlora_adapter)

        with open(config_file_path, "r") as f:
            config = json.load(f)
            self.target_modules = config["target_modules"]

    def _get_config_file(self, qlora_adapter: str) -> str:
        is_local = os.path.isdir(qlora_adapter)
        config_file_path = None
        if is_local:
            for file in self.possible_config_file_names:
                config_file_path = os.path.join(qlora_adapter, file)
                if os.path.exists(config_file_path):
                    break
        else:
            hf_api = HfApi()
            repo_files = hf_api.list_repo_files(repo_id=qlora_adapter)
            for file in self.possible_config_file_names:
                if file in repo_files:
                    config_file_path = hf_hub_download(
                        repo_id=qlora_adapter, filename=file
                    )
                    break

        if not config_file_path:
            raise ValueError(f"Cannot find adapter config file in {qlora_adapter}")

        return config_file_path

    def _get_weight_files(
        self,
        model_name_or_path: str,
        allowed_patterns: List[str],
        revision: Optional[str] = None,
    ) -> Tuple[List[str], str]:
        """Retrieve weight files. Download the files if necessary.

        Return the weight files and the file pattern."""
        is_local = os.path.isdir(model_name_or_path)

        if is_local:
            for pattern in allowed_patterns:
                weight_files = glob.glob(os.path.join(model_name_or_path, pattern))
                if weight_files:
                    return weight_files, pattern
        else:
            hf_api = HfApi()
            repo_files = hf_api.list_repo_files(repo_id=model_name_or_path)
            for pattern in allowed_patterns:
                matching_files = fnmatch.filter(repo_files, pattern)
                if matching_files:
                    hf_folder = download_weights_from_hf(
                        model_name_or_path,
                        self.load_config.download_dir,
                        [pattern],
                        revision,
                        ignore_patterns=self.load_config.ignore_patterns,
                    )
                    return glob.glob(os.path.join(hf_folder, pattern)), pattern

        raise RuntimeError(f"No model weights found in: `{model_name_or_path}`")

    def _prepare_weights(
        self, model_name_or_path: str, revision: Optional[str]
    ) -> Tuple[List[str], bool]:
        """Prepare weight files for the model."""

        allowed_patterns = ["*.safetensors", "*.bin", "*.pt"]

        hf_weights_files, matched_pattern = self._get_weight_files(
            model_name_or_path, allowed_patterns, revision
        )

        if matched_pattern != "*.safetensors":
            hf_weights_files = filter_files_not_needed_for_inference(hf_weights_files)

        if len(hf_weights_files) == 0:
            raise RuntimeError(
                f"Cannot find any model weights with `{model_name_or_path}`"
            )

        return hf_weights_files, matched_pattern == "*.safetensors"

    def _hf_weight_iter(self, hf_weights_files, use_safetensors: bool):
        if use_safetensors:
            return safetensors_weights_iterator(hf_weights_files)
        else:
            return pt_weights_iterator(hf_weights_files)

    def _get_quantized_weights_iterator(
        self,
        model_name_or_path: str,
        revision: Optional[str],
        pre_quant: bool,
        load_8bit: bool,
    ) -> Tuple[Generator[Tuple[str, torch.Tensor], None, None], Dict[str, Any]]:
        """Get an iterator to the model weights with bitsandbytes quantization,
        as well as the quantization state dictionary."""

        # only load the bitsandbytes module when needed
        try:
            import bitsandbytes

            if bitsandbytes.__version__ < "0.44.0":
                raise ImportError(
                    "bitsandbytes version is wrong. Please "
                    "install bitsandbytes>=0.44.0."
                )
        except ImportError as err:
            raise ImportError(
                "Please install bitsandbytes>=0.44.0 via "
                "`pip install bitsandbytes>=0.44.0` to use "
                "bitsandbytes quantizer."
            ) from err

        hf_weights_files, use_safetensors = self._prepare_weights(
            model_name_or_path, revision
        )

        quant_state_dict: Dict[str, Any] = {}

        if pre_quant:
            if load_8bit:
                return (
                    self._quantized_8bit_generator(
                        hf_weights_files, use_safetensors, quant_state_dict
                    ),
                    quant_state_dict,
                )
            else:
                return (
                    self._quantized_4bit_generator(
                        hf_weights_files, use_safetensors, quant_state_dict
                    ),
                    quant_state_dict,
                )

        return (
            self._unquantized_generator(
                hf_weights_files, use_safetensors, quant_state_dict
            ),
            quant_state_dict,
        )

    def _is_8bit_weight_name(self, weight_name: str):
        quantized_suffix = {".scb", ".weight_format"}
        return any(weight_name.lower().endswith(suffix) for suffix in quantized_suffix)

    def _is_4bit_weight_name(self, weight_name: str):
        quantized_suffix = {
            "absmax",
            "quant_map",
            "nested_absmax",
            "nested_quant_map",
            "bitsandbytes",
        }
        suffix = weight_name.split(".")[-1]
        return any(q_suffix in suffix for q_suffix in quantized_suffix)

    def _quantized_8bit_generator(
        self, hf_weights_files, use_safetensors, quant_state_dict
    ) -> Generator:
        for weight_name, weight_tensor in self._hf_weight_iter(
            hf_weights_files, use_safetensors
        ):
            if not weight_name.lower().endswith(".scb"):
                continue

            weight_key = weight_name.lower().replace(".scb", ".weight")
            quant_state_dict[weight_key] = weight_tensor

        for weight_name, weight_tensor in self._hf_weight_iter(
            hf_weights_files, use_safetensors
        ):
            if self._is_8bit_weight_name(weight_name):
                continue

            if weight_name in quant_state_dict:
                set_weight_attrs(weight_tensor, {"load_in_8bit": True})
                yield weight_name, weight_tensor
            else:
                yield weight_name, weight_tensor

    def _quantized_4bit_generator(
        self, hf_weights_files, use_safetensors, quant_state_dict
    ) -> Generator:
        from bitsandbytes.functional import QuantState

        # First iterate over all quant state weights
        weight_iterator = self._hf_weight_iter(hf_weights_files, use_safetensors)
        temp_state_dict = {}
        for weight_name, weight_tensor in weight_iterator:
            if not self._is_4bit_weight_name(weight_name):
                continue
            # bitsandbytes library requires
            # weight.quant_state.bitsandbytes__* in CPU
            if "quant_state.bitsandbytes" in weight_name:
                temp_state_dict[weight_name] = weight_tensor.cpu().data
            else:
                temp_state_dict[weight_name] = weight_tensor

        # Closure to parse quant_state for each prequant weight
        def _parse_quant_state(param_name: str, temp_state_dict: Dict) -> QuantState:
            quant_state = {}
            for k in temp_state_dict:
                if param_name + "." in k:
                    quant_state[k] = temp_state_dict[k]

            return QuantState.from_dict(quant_state, device="cuda")

        # Second iterate over all prequant and normal weights
        # pre quantized weights would have a quant_state
        for weight_name, weight_tensor in self._hf_weight_iter(
            hf_weights_files, use_safetensors
        ):
            if self._is_4bit_weight_name(weight_name):
                continue

            if (f"{weight_name}.quant_state.bitsandbytes__nf4" in temp_state_dict) or (
                f"{weight_name}.quant_state.bitsandbytes__fp4" in temp_state_dict
            ):
                quant_state = _parse_quant_state(weight_name, temp_state_dict)
                quant_state_dict[weight_name] = quant_state
                yield weight_name, weight_tensor
            else:
                yield weight_name, weight_tensor

    def _unquantized_generator(
        self, hf_weights_files, use_safetensors, quant_state_dict
    ) -> Generator:
        from bitsandbytes.functional import quantize_4bit

        tp_size = get_parallel().tp_size
        tp_rank = get_parallel().tp_rank

        for weight_name, weight_tensor in self._hf_weight_iter(
            hf_weights_files, use_safetensors
        ):
            if any(
                target_module in weight_name for target_module in self.target_modules
            ) and weight_name.endswith(".weight"):
                weight_name = weight_name.replace(".weight", ".qweight")

                if any(
                    module in weight_name
                    for module in self.column_parallel_weights_modules
                ):
                    total_size = weight_tensor.size(-1)
                    start_index = total_size // tp_size * tp_rank
                    end_index = total_size // tp_size * (tp_rank + 1)
                    weight_sub_tensor = weight_tensor[..., start_index:end_index]

                else:
                    total_size = weight_tensor.size(0)
                    start_index = total_size // tp_size * tp_rank
                    end_index = total_size // tp_size * (tp_rank + 1)
                    weight_sub_tensor = weight_tensor[start_index:end_index, ...]

                # bitsandbytes requires data in GPU
                if weight_sub_tensor.is_cuda:
                    loaded_weight = weight_sub_tensor
                else:
                    loaded_weight = weight_sub_tensor.cuda()

                # remove the following after the issue is fixed:
                # https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1342
                if loaded_weight.is_contiguous() is False:
                    loaded_weight = loaded_weight.contiguous()

                with set_default_torch_dtype(torch.float32):
                    processed_weight, quant_state = quantize_4bit(
                        loaded_weight, compress_statistics=True, quant_type="nf4"
                    )

                quant_state_dict[weight_name] = quant_state
            else:
                processed_weight = weight_tensor

            yield weight_name, processed_weight

    def _load_weights(self, model_config: ModelConfig, model: nn.Module) -> None:
        if not hasattr(model, "load_weights"):
            raise AttributeError(
                "The required method 'load_weights' is not defined in class"
                f" {type(model).__name__}."
            )

        if not hasattr(model, "bitsandbytes_stacked_params_mapping"):
            raise AttributeError(
                f"Model {type(model).__name__} does not support BitsAndBytes "
                "quantization yet."
            )

        if len(self.target_modules) == 0:
            if hasattr(model, "default_bitsandbytes_target_modules"):
                self.target_modules = model.default_bitsandbytes_target_modules
            else:
                self.target_modules = self.default_target_modules

        if hasattr(model, "column_parallel_weights_modules"):
            self.column_parallel_weights_modules = model.column_parallel_weights_modules
        else:
            self.column_parallel_weights_modules = []

        logger.info(
            "Loading weights with BitsAndBytes quantization.  May take a while ..."
        )

        quant_config = getattr(model_config.hf_config, "quantization_config", None)

        pre_quant = False
        if quant_config is not None:
            quant_method = quant_config.get("quant_method")
            if quant_method == "bitsandbytes":
                pre_quant = True
            else:
                raise ValueError(
                    f"BitsAndBytes loader does not support {quant_method} quantization"
                )

        # The quant_states in pre_quantized models cannot work with a split
        # weight tensor. So TP does not work with pre_quantized bnb models.
        if pre_quant and get_parallel().tp_size > 1:
            raise ValueError(
                "Prequant BitsAndBytes models with TP is not supported."
                "Please try with PP."
            )

        load_8bit = False
        if pre_quant:
            load_8bit = quant_config.get("load_in_8bit", False)

        qweight_iterator, quant_state_dict = self._get_quantized_weights_iterator(
            model_config.model_path, model_config.revision, pre_quant, load_8bit
        )

        _load_validated_weights(model, qweight_iterator)

        current_platform.empty_cache()

        param_dict = dict(model.named_parameters())
        skipped_vision_prefixes = _skipped_vision_weight_prefixes(
            model, model_config, param_dict
        )
        stacked_quant_state_dict: Dict[str, Dict[int, Any]] = {}
        model_type = model_config.hf_config.model_type
        for quant_param_name in quant_state_dict:
            non_stacked_param_name = quant_param_name
            if model_type == "mllama" and "vision_model" in quant_param_name:
                # adapt to VisionAttention
                quant_param_name = quant_param_name.replace(
                    "self_attn.o_proj", "self_attn.proj"
                )
            shard_index = 0
            for shard_name, (
                weight_name,
                index,
            ) in model.bitsandbytes_stacked_params_mapping.items():
                if (
                    model_type in ["qwen2_vl", "qwen2_5_vl"]
                    and "visual" in quant_param_name
                ):
                    break
                if shard_name in quant_param_name:
                    shard_index = index
                    quant_param_name = quant_param_name.replace(shard_name, weight_name)
                    break

            if (
                model_type in ["qwen2_vl", "qwen2_5_vl"]
                and "visual" in quant_param_name
            ):
                quant_param_name = quant_param_name.replace(
                    r"attn.qkv.", r"attn.qkv_proj."
                )

            if quant_param_name not in param_dict:
                if skipped_vision_prefixes and (
                    non_stacked_param_name.startswith(skipped_vision_prefixes)
                    or non_stacked_param_name.removeprefix("model.").startswith(
                        skipped_vision_prefixes
                    )
                ):
                    continue
                raise ValueError(
                    f"Parameter {quant_param_name} not found in the model."
                )

            if quant_param_name not in stacked_quant_state_dict:
                stacked_quant_state_dict[quant_param_name] = {}

            stacked_quant_state_dict[quant_param_name][shard_index] = quant_state_dict[
                non_stacked_param_name
            ]

        # save quant_states and offsets as the attributes of the parameters
        for param_name, param in param_dict.items():
            if param_name in stacked_quant_state_dict:
                quant_states = stacked_quant_state_dict[param_name]
                set_weight_attrs(param, {"bnb_quant_state": quant_states})

                pack_ratio = getattr(param, "pack_factor", -1)
                if pack_ratio == -1:
                    raise ValueError(f"pack_factor not set for parameter {param_name}.")

                num_elements = [0] * len(quant_states)
                for seq, quant_state in quant_states.items():
                    num_elements[seq] = math.prod(quant_state.shape) // pack_ratio

                offsets = np.concatenate(([0], np.cumsum(num_elements)))
                # Make torch infer_schema happy(Compatible with vLLM)
                offsets = torch.tensor(offsets).cpu()
                set_weight_attrs(param, {"bnb_shard_offsets": offsets})

                if load_8bit:
                    set_weight_attrs(
                        param, {"matmul_state": [None] * len(quant_states)}
                    )

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(model_config.model_path, model_config.revision)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(
                    model_config,
                    self.load_config,
                    quant_config,
                )

                self._load_weights(model_config, model)

        return model.eval()


class LiLiCorrGGUFModelLoader(DefaultModelLoader):
    """Load LiLiCorr GGUF weights through the existing ModelOpt NVFP4 methods."""

    def download_model(self, model_config: ModelConfig) -> None:
        if not os.path.isfile(model_config.model_path):
            raise ValueError("LiLiCorr GGUF loading requires a local file")

    def _get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
        *,
        allow_cooperative: bool = False,
    ):
        from sglang.srt.hf_transformers.lilicorr_gguf import lilicorr_gguf_weights

        yield from lilicorr_gguf_weights(
            model_config.model_path, model_config.hf_config
        )


class GGUFModelLoader(BaseModelLoader):
    """
    Model loader that can load GGUF files. This is useful for loading models
    that are quantized with GGUF and saved in the GGUF format. This loader
    supports loading both full models and sharded models. Plain DFlash drafts
    with F32/F16/BF16 weights share the target embedding and output head and
    are loaded without quantization.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        if load_config.model_loader_extra_config:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )

    def _prepare_weights(self, model_name_or_path: str):
        if os.path.isfile(model_name_or_path):
            return model_name_or_path
        else:
            raise ValueError(f"{model_name_or_path} is not a file.")

    def _get_gguf_weights_map(self, model_config: ModelConfig):
        """
        GGUF uses this naming convention for their tensors from HF checkpoint:
        `blk.N.BB.weight` and `blk.N.BB.bias`
        where N signifies the block number of a layer, and BB signifies the
        attention/mlp layer components.
        See "Standardized tensor names" in
        https://github.com/ggerganov/ggml/blob/master/docs/gguf.md for details.
        """

        # only load the gguf module when needed
        try:
            import gguf

            # FIXME: add version check for gguf
        except ImportError as err:
            raise ImportError(
                "Please install gguf via `pip install gguf` to use gguf quantizer."
            ) from err

        from sglang.srt.model_loader.gguf_name_maps import GGUF_HF_NAME_MAP_BUILDERS

        config = model_config.hf_config
        model_type = config.model_type
        name_map_builder = GGUF_HF_NAME_MAP_BUILDERS.get(model_type)
        if name_map_builder is not None:
            return name_map_builder(config)

        # hack: ggufs have a different name than transformers
        if model_type == "cohere":
            model_type = "command-r"
        elif model_type == "gemma4_text":
            model_type = "gemma4"
        elif model_type == "qwen3_moe":
            model_type = "qwen3moe"
        arch = None
        for key, value in gguf.MODEL_ARCH_NAMES.items():
            if value == model_type:
                arch = key
                break
        if arch is None:
            raise RuntimeError(f"Unknown gguf model_type: {model_type}")
        num_layers = config.num_hidden_layers
        name_map = gguf.get_tensor_name_map(arch, num_layers)
        dummy_config = config
        if model_type == "gemma4":
            dummy_config = copy.deepcopy(config)
            # SGLang keeps K/V projections in shared-KV layers.
            dummy_config.num_kv_shared_layers = 0
        with torch.device("meta"):
            dummy_model = AutoModelForCausalLM.from_config(dummy_config)
        state_dict = dummy_model.state_dict()

        gguf_to_hf_name_map = {}
        for hf_name in state_dict:
            name, suffix = hf_name.rsplit(".", 1)
            if model_type == "gemma4" and suffix == "layer_scalar":
                name, suffix = hf_name, "weight"
            gguf_name = name_map.get_name(name)
            gguf_to_hf_name_map[f"{gguf_name}.{suffix}"] = hf_name
        return gguf_to_hf_name_map

    def _get_weights_iterator(
        self, model_name_or_path: str, gguf_to_hf_name_map: Dict[str, str]
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:
        return gguf_quant_weights_iterator(model_name_or_path, gguf_to_hf_name_map)

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(model_config.model_path)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:

        from sglang.srt.hf_transformers.dflash_gguf import (
            is_plain_dflash_gguf,
            plain_dflash_gguf_weights,
        )

        local_model_path = self._prepare_weights(model_config.model_path)
        plain_dflash = model_config.hf_config.architectures == [
            "DFlashDraftModel"
        ] and is_plain_dflash_gguf(local_model_path)
        if not plain_dflash:
            gguf_weights_map = self._get_gguf_weights_map(model_config)
            # we can only know if tie word embeddings after mapping weights
            if "lm_head.weight" in get_gguf_extra_tensor_names(
                local_model_path, gguf_weights_map
            ):
                model_config.hf_config.update({"tie_word_embeddings": True})
            quant_config = self.model_quant_config(model_config)
            weights = self._get_weights_iterator(local_model_path, gguf_weights_map)
        else:
            # Plain DFlash weights are F32/F16/BF16, so no quantization is needed.
            quant_config = None
            weights = plain_dflash_gguf_weights(local_model_path)

        target_device = torch.device(device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = _initialize_model(model_config, self.load_config, quant_config)
            _load_validated_weights(model, weights)

            for _, module in model.named_modules():
                quant_method = getattr(module, "quant_method", None)
                if quant_method is not None:
                    with device_loading_context(module, target_device):
                        quant_method.process_weights_after_loading(module)
        return model


class RemoteInstanceModelLoader(BaseModelLoader):
    """Model loader that can load Tensors from remote sglang instance."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        if load_config.model_loader_extra_config:
            if (
                load_config.remote_instance_weight_loader_backend
                == RemoteInstanceWeightLoaderBackend.MODELEXPRESS
            ):
                # ModelExpress falls back to a DefaultModelLoader whenever no
                # peer holds the weights, so it consumes this config; validate
                # the keys here so a bad one fails on every rank instead of only
                # on the ranks that end up taking the fallback.
                _validate_default_loader_extra_config(
                    extra_config=load_config.model_loader_extra_config,
                    load_format=load_config.load_format,
                )
            else:
                # nccl and transfer_engine replace the native loader outright,
                # so nothing would ever read the config.
                raise ValueError(
                    f"Model loader extra config is not supported for "
                    f"load format {load_config.load_format} with "
                    f"remote instance weight loader backend "
                    f"{load_config.remote_instance_weight_loader_backend}"
                )
        self.remote_instance_transfer_engine_weight_info = None

    def download_model(self, model_config: ModelConfig) -> None:
        raise NotImplementedError

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        logger.info("Loading weights from remote instance ...")
        load_config = self.load_config

        assert load_config.load_format == LoadFormat.REMOTE_INSTANCE, (
            f"Model loader {self.load_config.load_format} is not supported for "
            f"load format {load_config.load_format}"
        )

        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(model_config, self.load_config, quant_config)

        from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend

        if get_moe_runner_backend() == MoeRunnerBackend.LORA_CUTEDSL:
            # A receiver skips weight prep; its parameters must match the seed's.
            from sglang.srt.lora.moe.quant_info import (
                bind_swizzled_blockscales_on_receiver,
            )

            bind_swizzled_blockscales_on_receiver(model)

        if (
            load_config.remote_instance_weight_loader_backend
            == RemoteInstanceWeightLoaderBackend.NCCL
        ):
            model_weights = f"instance://{load_config.remote_instance_weight_loader_seed_instance_ip}:{load_config.remote_instance_weight_loader_send_weights_group_ports[load_config.tp_rank]}"
            with create_remote_connector(model_weights, device_config.device) as client:
                connector_type = get_connector_type(client)
                if connector_type == ConnectorType.INSTANCE:
                    self.load_model_from_remote_instance_by_nccl(
                        model, client, model_config, device_config
                    )
                else:
                    raise ValueError(
                        f"Unsupported connector type {connector_type} for "
                        f"remote tensor model loading."
                    )
        elif (
            load_config.remote_instance_weight_loader_backend
            == RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE
        ):
            if load_config.remote_instance_weight_loader_transfer_engine is None:
                raise RuntimeError(
                    "Transfer engine is not initialized for remote instance "
                    "model loader with `transfer_engine` backend. "
                )
            logger.info(
                "TransferEngine registering memory regions (this may take a few seconds)..."
            )
            # register memory region
            self.remote_instance_transfer_engine_weight_info = register_memory_region(
                model, load_config.remote_instance_weight_loader_transfer_engine
            )
            logger.info(
                "TransferEngine memory regions have been successfully registered."
            )

            # transfer weights
            success = self.load_model_from_remote_instance_by_transfer_engine(
                model,
                load_config.remote_instance_weight_loader_transfer_engine,
                f"http://{load_config.remote_instance_weight_loader_seed_instance_ip}:{load_config.remote_instance_weight_loader_seed_instance_service_port}",
                load_config.tp_rank,
            )
            if not success:
                raise RuntimeError(
                    "Failed to load weights from remote instance via transfer engine."
                )
        elif (
            load_config.remote_instance_weight_loader_backend
            == RemoteInstanceWeightLoaderBackend.MODELEXPRESS
        ):
            try:
                from modelexpress.engines.sglang.loader import MxModelLoader
            except ImportError as exc:
                raise ImportError(
                    "ModelExpress support requires the 'modelexpress' "
                    "package. Install it in the SGLang image."
                ) from exc

            model = MxModelLoader(load_config).load_model(
                model=model,
                model_config=model_config,
                device_config=device_config,
            )
        else:
            raise ValueError("Invalid remote instance weight loader backend.")

        return model.eval()

    def load_model_from_remote_instance_by_nccl(
        self, model, client, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        load_config = self.load_config
        instance_ip = socket.gethostbyname(socket.gethostname())
        start_build_group_tic = time.time()
        client.build_group(
            gpu_id=device_config.gpu_id,
            tp_rank=load_config.tp_rank,
            instance_ip=instance_ip,
        )
        current_platform.synchronize()
        end_build_group_tic = time.time()
        logger.debug(
            f"finish building group for remote instance, time used: {(end_build_group_tic - start_build_group_tic):.4f}s"
        )

        if load_config.tp_rank == 0:
            t = threading.Thread(
                target=trigger_transferring_weights_request,
                args=(
                    load_config.remote_instance_weight_loader_seed_instance_ip,
                    load_config.remote_instance_weight_loader_seed_instance_service_port,
                    load_config.remote_instance_weight_loader_send_weights_group_ports,
                    instance_ip,
                ),
            )
            t.start()

        start_get_weights_tic = time.time()
        with set_default_torch_dtype(model_config.dtype):
            post_recv = getattr(model, "post_remote_instance_nccl_recv_tensor", None)
            for name, tensor in model.named_parameters():
                torch.distributed.broadcast(
                    tensor.data,
                    src=0,
                    group=client._model_update_group,
                )
                if post_recv is not None:
                    post_recv(name, tensor.data)
            current_platform.synchronize()

            post_load_weights(model)
        end_get_weights_tic = time.time()
        logger.debug(
            f"finish getting all weights from remote instance, time used: {(end_get_weights_tic - start_get_weights_tic):.4f}s"
        )
        # destroy the process group after loading weights
        torch.distributed.distributed_c10d.destroy_process_group(
            client._model_update_group
        )
        current_platform.empty_cache()

    def load_model_from_remote_instance_by_transfer_engine(
        self, model, transfer_engine, seed_url, tp_rank
    ) -> bool:
        # get remote weights metadata from source instance
        seed_transfer_engine_session_id, seed_transfer_engine_weight_info = (
            get_remote_instance_transfer_engine_info_per_rank(seed_url, tp_rank)
        )
        if (
            seed_transfer_engine_session_id is None
            or seed_transfer_engine_weight_info is None
        ):
            logger.error("Cannot get transfer engine session or weight info.")
            return False

        # prepare local/remote RDMA keys
        seed_ptr_list = []
        client_ptr_list = []
        client_len_list = []
        for name, tensor in model.named_parameters():
            weight_info = seed_transfer_engine_weight_info.get(name, None)
            if weight_info is None:
                logger.error(f"Cannot find weight info for {name}.")
                return False

            seed_ptr, seed_numel, seed_element_size = weight_info
            if (
                seed_numel != tensor.numel()
                or seed_element_size != tensor.element_size()
            ):
                logger.error(
                    f"Weight info does not match for {name}, "
                    f"expected ({seed_numel}, {seed_element_size}), "
                    f"got ({tensor.numel()}, {tensor.element_size()})"
                )
                return False
            client_ptr = tensor.data_ptr()
            client_len = tensor.numel() * tensor.element_size()
            seed_ptr_list.append(seed_ptr)
            client_ptr_list.append(client_ptr)
            client_len_list.append(client_len)

        # load weights from source instance through TransferEngine
        ret = transfer_engine.batch_transfer_sync_read(
            seed_transfer_engine_session_id,
            client_ptr_list,
            seed_ptr_list,
            client_len_list,
        )
        if ret < 0:
            logger.error(f"batch transfer failed, error: {ret}")
            return False

        post_load_weights(model)

        return True


class RemoteModelLoader(BaseModelLoader):
    """Model loader that can load Tensors from remote database."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        # TODO @DellCurry: move to s3 connector only
        set_runai_streamer_env(load_config)

    def _get_weights_iterator_kv(
        self,
        client,
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights from remote storage."""
        assert get_connector_type(client) == ConnectorType.KV
        rank = _checkpoint_shard_rank()
        return client.weight_iterator(rank)

    def _get_weights_iterator_fs(
        self,
        client,
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights from remote storage."""
        assert get_connector_type(client) == ConnectorType.FS
        return client.weight_iterator()

    def download_model(self, model_config: ModelConfig) -> None:
        pass

    @staticmethod
    def save_model(
        model: torch.nn.Module,
        model_path: str,
        url: str,
    ) -> None:
        with create_remote_connector(url) as client:
            assert get_connector_type(client) == ConnectorType.KV
            model_name = parse_model_name(url)
            rank = _checkpoint_shard_rank()
            state_dict = ShardedStateLoader._filter_subtensors(model.state_dict())
            for key, tensor in state_dict.items():
                r_key = f"{model_name}/keys/rank_{rank}/{key}"
                client.set(r_key, tensor)

            for root, _, files in os.walk(model_path):
                for file_name in files:
                    # ignore hidden files
                    if file_name.startswith("."):
                        continue
                    if os.path.splitext(file_name)[1] in (".json", ".py"):
                        file_path = os.path.join(root, file_name)
                        with open(file_path, encoding="utf-8") as file:
                            file_content = file.read()
                            f_key = f"{model_name}/files/{file_name}"
                            client.setstr(f_key, file_content)

    def _load_model_from_remote_kv(
        self, model: nn.Module, model_config: ModelConfig, client
    ):
        for _, module in model.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)
        weights_iterator = self._get_weights_iterator_kv(client)
        state_dict = ShardedStateLoader._filter_subtensors(model.state_dict())
        skipped_vision_prefixes = _skipped_vision_weight_prefixes(
            model, model_config, state_dict
        )
        for key, tensor in weights_iterator:
            if skipped_vision_prefixes and key.startswith(skipped_vision_prefixes):
                continue
            # If loading with LoRA enabled, additional padding may
            # be added to certain parameters. We only load into a
            # narrowed view of the parameter data.
            param_data = state_dict[key].data
            param_shape = state_dict[key].shape
            for dim, size in enumerate(tensor.shape):
                if size < param_shape[dim]:
                    param_data = param_data.narrow(dim, 0, size)
            if tensor.shape != param_shape:
                logger.warning(
                    "loading tensor of shape %s into parameter '%s' of shape %s",
                    tensor.shape,
                    key,
                    param_shape,
                )
            param_data.copy_(tensor)
            state_dict.pop(key)
        if state_dict:
            raise ValueError(f"Missing keys {tuple(state_dict)} in loaded state!")

        post_load_weights(model)

    def _load_model_from_remote_fs(
        self, model, client, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:

        target_device = torch.device(device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            _load_validated_weights(model, self._get_weights_iterator_fs(client))

            for _, module in model.named_modules():
                quant_method = getattr(module, "quant_method", None)
                if quant_method is not None:
                    # When quant methods need to process weights after loading
                    # (for repacking, quantizing, etc), they expect parameters
                    # to be on the global target device. This scope is for the
                    # case where cpu offloading is used, where we will move the
                    # parameters onto device for processing and back off after.
                    with device_loading_context(module, target_device):
                        quant_method.process_weights_after_loading(module)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        logger.info("Loading weights from remote storage ...")
        start = time.perf_counter()
        load_config = self.load_config

        assert load_config.load_format == LoadFormat.REMOTE, (
            f"Model loader {self.load_config.load_format} is not supported for "
            f"load format {load_config.load_format}"
        )

        model_weights = model_config.model_path
        if hasattr(model_config, "model_weights"):
            model_weights = model_config.model_weights

        quant_config = self.model_quant_config(model_config)

        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(model_config, self.load_config, quant_config)

            with create_remote_connector(
                model_weights, device=device_config.device
            ) as client:
                connector_type = get_connector_type(client)
                if connector_type == ConnectorType.KV:
                    self._load_model_from_remote_kv(model, model_config, client)
                elif connector_type == ConnectorType.FS:
                    self._load_model_from_remote_fs(
                        model, client, model_config, device_config
                    )

        end = time.perf_counter()
        logger.info("Loaded weights from remote storage in %.2f seconds.", end - start)
        return model.eval()


def load_model_with_cpu_quantization(
    self,
    *,
    model_config: ModelConfig,
    device_config: DeviceConfig,
) -> nn.Module:
    target_device = torch.device(device_config.device)
    quant_config = self.model_quant_config(model_config)
    with set_default_torch_dtype(model_config.dtype):
        model = _initialize_model(
            model_config,
            self.load_config,
            quant_config,
        )

        if not isinstance(self, DummyModelLoader):
            _load_validated_weights(model, self._get_all_weights(model_config, model))

        for _, module in model.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                # When quant methods need to process weights after loading
                # (for repacking, quantizing, etc), they expect parameters
                # to be on the global target device. This scope is for the
                # case where cpu offloading is used, where we will move the
                # parameters onto device for processing and back off after.
                with device_loading_context(module, target_device):
                    quant_method.process_weights_after_loading(module)

        model.to(target_device)

    return model.eval()


class IncModelLoader(DefaultModelLoader):
    """
    Model loader that applies Intel AutoRound quantization
    """

    def model_quant_config(
        self, model_config: ModelConfig
    ) -> Optional[QuantizationConfig]:
        # An unquantized checkpoint is quantized by AutoRound, which builds its
        # own model rather than one of sglang's model classes, so no sglang
        # quant config applies.
        if not model_config._is_already_quantized():
            return None
        return super().model_quant_config(model_config)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:

        logger.info("IncModelLoader: Loading model...")

        # Check if model is already quantized
        if model_config._is_already_quantized():
            logger.info("Model is already quantized, loading directly...")
            # Use default loading for pre-quantized models
            return super().load_model(
                model_config=model_config, device_config=device_config
            )

        quant_model = self._autoround_quantization_workflow(model_config, device_config)

        target_device = torch.device(device_config.device)

        # Return autoround model for offline quantization mode
        if self.load_config.inc_save_path is not None:
            quant_model.to(target_device)
            return quant_model.eval()

        model_config.hf_config = quant_model.config
        quant_config = self.model_quant_config(model_config)

        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = _initialize_model(
                    model_config,
                    self.load_config,
                    quant_config,
                )

            self.load_weights_and_postprocess(
                model, iter(quant_model.state_dict().items()), target_device
            )
        return model.eval()

    def _parse_quantization(self, quantization: str):
        """Map quantization to AutoRound's scheme and format."""
        AR_QUANT_CFG_CHOICES = {
            "auto-round-int8": ("INT8", "llm_compressor"),
        }
        quant_cfg = AR_QUANT_CFG_CHOICES.get(quantization)
        if not quant_cfg:
            raise ValueError(
                f"Invalid quantization choice: '{quantization}'. "
                f"Available choices: {list(AR_QUANT_CFG_CHOICES.keys())}"
            )
        return quant_cfg

    def _autoround_quantization_workflow(
        self, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        """Auto-round quantization workflow: quantize, save checkpoint, then return model."""
        try:
            from auto_round import AutoRound
        except ImportError:
            logger.error(
                "auto-round library not found. "
                "Please install it using `pip install auto-round` to use AutoRound quantization."
            )
            raise

        scheme, format = self._parse_quantization(model_config.quantization)

        try:
            autoround = AutoRound(
                model_config.model_path,
                scheme=scheme,
                iters=self.load_config.inc_tuning_iters,
                disable_opt_rtn=self.load_config.inc_disable_opt_rtn,
                low_cpu_mem_usage=False,
            )
            if self.load_config.inc_save_path is not None:
                logger.info("Offline quantization mode: Will quantize and save")
                model, _ = autoround.quantize_and_save(
                    output_dir=self.load_config.inc_save_path, format=format
                )
                return model
            else:
                logger.info("Online quantization mode: Will quantize and skip saving")
                # Use a temporary directory and discard it so nothing is persisted in online mode.
                with tempfile.TemporaryDirectory() as tmp_save_dir:
                    model, _ = autoround.quantize_and_save(
                        output_dir=tmp_save_dir, format=format
                    )
                return model
        except Exception as e:
            raise ValueError(f"AutoRound quantization failed: {e}")


class ModelOptModelLoader(DefaultModelLoader):
    """
    Model loader that applies NVIDIA Model Optimizer quantization
    """

    def model_quant_config(
        self, model_config: ModelConfig
    ) -> Optional[QuantizationConfig]:
        # An unquantized checkpoint is calibrated and exported as a Transformers
        # model, not built from sglang's model classes, so no sglang quant
        # config applies (and its ModelOpt metadata does not exist yet).
        if not model_config._is_already_quantized():
            return None
        return super().model_quant_config(model_config)

    def _setup_modelopt_quantization(
        self,
        model,
        tokenizer,
        quant_cfg,
        quantized_ckpt_restore_path: str | None = None,
        quantized_ckpt_save_path: str | None = None,
        export_path: str | None = None,
    ) -> None:
        """
        Set up ModelOpt quantization for the given model.

        Args:
            model: The model to quantize
            tokenizer: The tokenizer associated with the model
            quant_cfg: The quantization configuration
            quantized_ckpt_restore_path: Path to restore quantized checkpoint from
            quantized_ckpt_save_path: Path to save quantized checkpoint to
            export_path: Path to export the quantized model in HuggingFace format

        Raises:
            ImportError: If ModelOpt is not available
            Exception: If quantization setup fails
        """
        try:
            import modelopt.torch.opt as mto
            import modelopt.torch.quantization as mtq
            from modelopt.torch.quantization.utils import is_quantized
        except ImportError as e:
            raise ImportError(
                "ModelOpt is not available. Please install modelopt."
            ) from e

        if is_quantized(model):
            rank0_log("Model is already quantized, skipping quantization setup.")
            return
        # Restore from checkpoint if provided
        if quantized_ckpt_restore_path:
            try:
                mto.restore(model, quantized_ckpt_restore_path)
                rank0_log(
                    f"Restored quantized model from {quantized_ckpt_restore_path}"
                )

                # Export model if path provided (even when restoring from checkpoint)
                self._maybe_export_modelopt(model, export_path)
                return
            except Exception as e:
                logger.warning(
                    f"Failed to restore from {quantized_ckpt_restore_path}: {e}"
                )
                rank0_log("Proceeding with calibration-based quantization...")

        # Set up calibration-based quantization
        try:
            # Left padding tends to work better for batched generation with decoder-only LMs
            with suppress(Exception):
                tokenizer.padding_side = "left"

            from modelopt.torch.utils.dataset_utils import (
                create_forward_loop,
                get_dataset_dataloader,
            )

            # Create calibration dataloader
            calib_dataloader = get_dataset_dataloader(
                dataset_name="cnn_dailymail",  # TODO: Consider making this configurable
                tokenizer=tokenizer,
                batch_size=36,  # TODO: Consider making this configurable
                num_samples=512,  # TODO: Consider making this configurable
                device=model.device,
                include_labels=False,
            )

            calibrate_loop = create_forward_loop(dataloader=calib_dataloader)

            # Apply quantization
            mtq.quantize(model, quant_cfg, forward_loop=calibrate_loop)

            if not model_parallel_is_initialized() or get_parallel().tp_rank == 0:
                mtq.print_quant_summary(model)

            # Save checkpoint if path provided
            if quantized_ckpt_save_path:
                try:
                    mto.save(model, quantized_ckpt_save_path)
                    rank0_log(f"Quantized model saved to {quantized_ckpt_save_path}")
                except Exception as e:
                    logger.warning(
                        f"Failed to save quantized checkpoint to {quantized_ckpt_save_path}: {e}"
                    )

            # Export model if path provided
            self._maybe_export_modelopt(model, export_path)

        except Exception as e:
            raise Exception(f"Failed to set up ModelOpt quantization: {e}") from e

    def _maybe_export_modelopt(self, model, export_path: str | None) -> None:
        """Export model to HuggingFace format if export_path is provided."""
        if export_path:
            try:
                # Get the original model path from the model config
                original_model_path = getattr(self, "_original_model_path", None)
                self._export_modelopt_checkpoint(
                    model, export_path, original_model_path
                )
                rank0_log(
                    f"Quantized model exported to HuggingFace format at {export_path}"
                )
            except Exception as e:
                rank0_log(
                    f"Warning: Failed to export quantized model to {export_path}: {e}"
                )

    def _export_modelopt_checkpoint(
        self,
        model,
        export_path: str,
        model_path: str = None,
        trust_remote_code: bool = True,
    ) -> None:
        """
        Export the quantized model to HuggingFace format using ModelOpt export API.

        Args:
            model: The quantized model to export
            export_path: Directory path to export the model to
            model_path: Path to the original model (for tokenizer export)
            trust_remote_code: Whether to trust remote code for tokenizer loading

        Raises:
            ImportError: If ModelOpt export functionality is not available
            Exception: If export fails
        """
        try:
            from modelopt.torch.export import export_hf_checkpoint
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "ModelOpt export functionality is not available. "
                "Please ensure you have the latest version of modelopt installed."
            ) from e

        # Create export directory if it doesn't exist
        os.makedirs(export_path, exist_ok=True)

        # Export the quantized model
        export_hf_checkpoint(model, export_dir=export_path)

        # Export the tokenizer if model_path is provided
        if model_path:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_path, trust_remote_code=trust_remote_code
                )
                tokenizer.save_pretrained(export_path)
                rank0_log(f"Tokenizer exported to {export_path}")
            except Exception as e:
                rank0_log(f"Warning: Failed to export tokenizer: {e}")

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:

        logger.info("ModelOptModelLoader: Loading base model...")

        # Store the original model path for tokenizer export
        self._original_model_path = model_config.model_path

        # Check if model is already quantized
        if model_config._is_already_quantized():
            logger.info("Model is already quantized, loading directly...")
            # Use default loading for pre-quantized models
            return super().load_model(
                model_config=model_config, device_config=device_config
            )

        # TODO: Quantize-and-serve mode has been disabled at the ModelConfig level
        # All quantization now uses the standard workflow (quantize + export/save)
        logger.info("Standard quantization mode: Will quantize and export/save")
        return self._standard_quantization_workflow(model_config, device_config)

    def _standard_quantization_workflow(
        self, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        """Standard quantization workflow: quantize, save checkpoint, export, then return model."""
        # Use shared method from parent class to load base model for quantization
        model = self._load_modelopt_base_model(model_config)

        # Import ModelOpt modules
        try:
            import modelopt.torch.quantization as mtq
        except ImportError:
            logger.error(
                "NVIDIA Model Optimizer (modelopt) library not found. "
                "Please install it to use ModelOpt quantization."
            )
            raise

        # Handle both old modelopt_quant and new unified quantization flags
        if hasattr(model_config, "modelopt_quant") and model_config.modelopt_quant:
            # Legacy modelopt_quant flag
            quant_choice_str = model_config.modelopt_quant
        else:
            # Unified quantization flag - extract the type (fp8/fp4)
            quant_choice_str = model_config._get_modelopt_quant_type()

        quant_cfg_name = QUANT_CFG_CHOICES.get(quant_choice_str)
        if not quant_cfg_name:
            raise ValueError(
                f"Invalid quantization choice: '{quant_choice_str}'. "
                f"Available choices: {list(QUANT_CFG_CHOICES.keys())}"
            )

        try:
            # getattr will fetch the config object, e.g., mtq.FP8_DEFAULT_CFG
            quant_cfg = getattr(mtq, quant_cfg_name)
        except AttributeError:
            raise AttributeError(
                f"ModelOpt quantization config '{quant_cfg_name}' not found. "
                "Please verify the ModelOpt library installation."
            )

        logger.info(
            f"Quantizing model with ModelOpt using config: mtq.{quant_cfg_name}"
        )

        # Get ModelOpt configuration from LoadConfig
        modelopt_config = self.load_config.modelopt_config
        quantized_ckpt_restore_path = (
            modelopt_config.checkpoint_restore_path if modelopt_config else None
        )
        quantized_ckpt_save_path = (
            modelopt_config.checkpoint_save_path if modelopt_config else None
        )
        export_path = modelopt_config.export_path if modelopt_config else None
        tokenizer = AutoTokenizer.from_pretrained(
            model_config.model_path, use_fast=True
        )

        try:
            self._setup_modelopt_quantization(
                model,
                tokenizer,
                quant_cfg,
                quantized_ckpt_restore_path=quantized_ckpt_restore_path,
                quantized_ckpt_save_path=quantized_ckpt_save_path,
                export_path=export_path,
            )
        except Exception as e:
            logger.warning(f"ModelOpt quantization failed: {e}")
            rank0_log("Proceeding without quantization...")

        return model.eval()


class RunaiModelStreamerLoader(BaseModelLoader):
    """
    Model loader that uses Runai Model Streamer to load a model.

    Supports fast model loading from SSDs, shared filesystems and object storage (S3, GCS, Azure blob) with weight streaming.

    Configuration (via load_config.model_loader_extra_config):
        - distributed (bool): Enable distributed streaming - True by default for url paths (object storage)
        - concurrency (int): Number of concurrent downloads
        - memory_limit (int): Memory limit for streaming buffer

    Note: Metadata files must be pre-downloaded via
    ObjectStorageModel.download_and_get_path() before instantiation.
    """

    Source = DefaultModelLoader.Source

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        extra_config = load_config.model_loader_extra_config
        allowed_keys = {"distributed", "concurrency", "memory_limit"}
        unexpected_keys = set(extra_config.keys()) - allowed_keys

        if unexpected_keys:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: "
                f"{unexpected_keys}"
            )

        set_runai_streamer_env(load_config)

        self._is_distributed = None
        if load_config.model_loader_extra_config:
            extra_config = load_config.model_loader_extra_config

            if "distributed" in extra_config and isinstance(
                extra_config.get("distributed"), bool
            ):
                self._is_distributed = extra_config.get("distributed")

    def _prepare_weights(
        self,
        model_name_or_path: str,
        revision: Optional[str],
        allow_patterns_overrides: Optional[list[str]] = None,
        safetensors_index_file: Optional[str] = SAFE_WEIGHTS_INDEX_NAME,
        *,
        verify_checksum: bool = True,
    ) -> Tuple[str, List[str]]:
        """Resolve weight files, preserving object-storage URIs for streaming."""
        from sglang.srt.utils.runai_utils import (
            ObjectStorageModel,
            is_runai_obj_uri,
            list_safetensors,
        )

        is_object_storage_path = is_runai_obj_uri(model_name_or_path)
        if self._is_distributed is None:
            self._is_distributed = is_object_storage_path
        is_local = os.path.isdir(model_name_or_path)
        allow_patterns = (
            allow_patterns_overrides
            if allow_patterns_overrides is not None
            else ["*.safetensors"]
        )
        for pattern in allow_patterns:
            if glob.has_magic(os.path.dirname(pattern)):
                raise ValueError(
                    "RunAI streamer loading does not support directory wildcards "
                    f"in weight pattern: {pattern!r}"
                )
        index_file = safetensors_index_file

        hf_folder = (
            model_name_or_path
            if (is_local or is_object_storage_path)
            else download_weights_from_hf(
                model_name_or_path,
                self.load_config.download_dir,
                allow_patterns,
                revision,
                ignore_patterns=self.load_config.ignore_patterns,
            )
        )

        if (
            verify_checksum
            and get_server_args()
            and get_model().model_checksum is not None
        ):
            from sglang.srt.utils.model_file_verifier import verify

            checksums_source = get_model().model_checksum or model_name_or_path
            verify(model_path=hf_folder, checksums_source=checksums_source)

        hf_weights_files = []
        for pattern in allow_patterns:
            subfolder = os.path.dirname(pattern)
            search_path = os.path.join(hf_folder, subfolder) if subfolder else hf_folder
            hf_weights_files = [
                path
                for path in list_safetensors(path=search_path)
                if os.path.basename(path) != TRIE_OUTPUT_HEAD_FILENAME
                and fnmatch.fnmatch(os.path.basename(path), os.path.basename(pattern))
            ]
            if hf_weights_files:
                break

        # For models like Mistral-7B-Instruct-v0.3
        # there are both sharded safetensors files and a consolidated
        # safetensors file. Using both breaks.
        # Here, we download the `model.safetensors.index.json` and filter
        # any files not found in the index.
        if index_file is not None:
            if not is_local and not is_object_storage_path:
                download_safetensors_index_file_from_hf(
                    model_name_or_path,
                    index_file,
                    self.load_config.download_dir,
                    revision,
                )
            if is_object_storage_path:
                index_file = os.path.abspath(
                    os.path.join(ObjectStorageModel.get_path(hf_folder), index_file)
                )
            hf_weights_files = filter_duplicate_safetensors_files(
                hf_weights_files,
                hf_folder,
                index_file,
                allow_patterns=allow_patterns_overrides,
            )

        if len(hf_weights_files) == 0:
            raise RuntimeError(
                f"Cannot find any model weights with `{model_name_or_path}`"
            )

        return hf_folder, hf_weights_files

    def _get_weights_iterator(
        self, source: Source
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        from sglang.srt.model_loader.weight_utils import (
            runai_safetensors_weights_iterator,
        )

        hf_folder, hf_weights_files = self._prepare_weights(
            source.model_or_path,
            source.revision,
            source.allow_patterns_overrides,
            source.safetensors_index_file,
        )

        if source.model_config is not None:
            hf_weights_files = maybe_add_mtp_safetensors(
                hf_weights_files,
                hf_folder,
                "model.safetensors.index.json",
                source.model_config.hf_config,
            )

        weights_iterator = runai_safetensors_weights_iterator(
            hf_weights_files,
            self._is_distributed,
            self.target_device_str,
            load_group=self.load_config.load_group,
        )

        if self.load_config.draft_model_idx is not None:
            import re

            def filter_weights(original_weights_iterator):
                pattern = r"model.mtp.layers.(\d+)."
                for name, tensor in original_weights_iterator:
                    group = re.match(pattern, name)
                    if group is not None:
                        idx = int(group.group(1))
                        if idx != self.load_config.draft_model_idx:
                            continue
                        new_name = name.replace(group.group(), "model.mtp.layers.0.")
                    else:
                        new_name = name
                    yield (new_name, tensor)

            weights_iterator = filter_weights(weights_iterator)

        def apply_prefix(original_weights_iterator):
            yield from (
                (source.prefix + name, tensor)
                for (name, tensor) in original_weights_iterator
            )

        return apply_prefix(weights_iterator)

    def _get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
        *,
        allow_cooperative: bool = False,
    ) -> Generator[Tuple[str, torch.Tensor], None, None]:

        sources = [self.Source.init_new(model_config, model)]
        sources.extend(
            cast(
                Iterable[RunaiModelStreamerLoader.Source],
                getattr(model, "secondary_weights", ()),
            )
        )
        for source in sources:
            if (
                hasattr(model_config, "model_weights")
                and source.model_or_path == model_config.model_path
            ):
                source = dataclasses.replace(
                    source, model_or_path=model_config.model_weights
                )
            yield from self._get_weights_iterator(source)

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(model_config.model_path, model_config.revision)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:

        if hasattr(model_config, "modelopt_quant") and model_config.modelopt_quant:
            # Load base model using shared method
            raise NotImplementedError(
                "Runai Model Streamer Loader does not support ModelOpt quantization yet"
            )

        assert device_config.device_type in ("cuda", "xpu", "cpu"), (
            f"Runai Model Streamer only supports CUDA, XPU and CPU, "
            f"got {device_config.device_type}"
        )

        if device_config.device_type in ("cuda", "xpu"):
            self.target_device_str = (
                device_config.device_type + ":" + str(device_config.gpu_id)
            )
        else:
            self.target_device_str = "cpu"

        target_device = torch.device(device_config.device)
        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = _initialize_model(
                    model_config,
                    self.load_config,
                    quant_config,
                )

            DefaultModelLoader.load_weights_and_postprocess(
                model, self._get_all_weights(model_config, model), target_device
            )

        return model.eval()


def get_model_loader(
    load_config: LoadConfig, model_config: Optional[ModelConfig] = None
) -> BaseModelLoader:
    """Get a model loader based on the load format."""

    if load_config.load_format == LoadFormat.DUMMY:
        return DummyModelLoader(load_config)

    if isinstance(load_config.load_format, type):
        return load_config.load_format(load_config)

    if model_config and model_config.quantization in ["auto-round-int8"]:
        logger.info("Using IncModelLoader due to AutoRound quantization config.")
        return IncModelLoader(load_config)

    if (
        model_config is not None
        and load_config.load_format in (LoadFormat.AUTO, LoadFormat.GGUF)
        and model_config.hf_config.architectures == ["LiLiCorrDraftModel"]
        and check_gguf_file(model_config.model_path)
    ):
        return LiLiCorrGGUFModelLoader(load_config)

    modelopt_config = load_config.modelopt_config
    modelopt_workflow_requested = modelopt_config is not None and any(
        (
            modelopt_config.checkpoint_restore_path,
            modelopt_config.checkpoint_save_path,
            modelopt_config.export_path,
        )
    )

    # Online modelopt_fp4 converts weights through DefaultModelLoader unless the
    # caller explicitly requests ModelOpt calibration/checkpoint/export work.
    # Non-local loaders still own their weight transport path, and so does a
    # weight-cache client (IPC_CACHE), which receives the daemon's weights.
    modelopt_fp4_online = (
        model_config
        and model_config.quantization == "modelopt_fp4"
        and not model_config._is_already_quantized()
        and not modelopt_workflow_requested
    )
    model_optloader_allowed = (
        model_config
        and not modelopt_fp4_online
        and load_config.load_format
        not in (
            LoadFormat.RUNAI_STREAMER,
            LoadFormat.REMOTE_INSTANCE,
            LoadFormat.IPC_CACHE,
        )
    )

    modelopt_quantization = model_config and (
        (hasattr(model_config, "modelopt_quant") and model_config.modelopt_quant)
        or model_config.quantization
        in ["modelopt_fp8", "modelopt_fp4", "modelopt_mixed", "modelopt"]
    )
    # A weight-cache client cannot run ModelOpt's load-time quantization
    # (calibration, checkpoint restore or export); its disk fallback skips it too.
    if (
        load_config.load_format == LoadFormat.IPC_CACHE
        and modelopt_quantization
        and not modelopt_fp4_online
        and not model_config._is_already_quantized()
    ):
        raise ValueError(
            "The weight cache serves a daemon's loaded weights and cannot "
            "quantize this checkpoint with ModelOpt at load time (calibration, "
            "checkpoint restore or export). Set --weight-cache-mode off to load "
            "and quantize it from disk."
        )

    if model_optloader_allowed and modelopt_quantization:
        # Only serialized checkpoints can bypass ModelOpt for a shard loader.
        # Raw checkpoints still need calibration/checkpoint restore/export, even
        # when the caller specifies a shard load format.
        is_processed_shard = (
            load_config.load_format in (LoadFormat.SHARDED_STATE, LoadFormat.PRESHARDED)
            and model_config._is_already_quantized()
        )
        if not is_processed_shard:
            logger.info(
                "Using ModelOptModelLoader due to ModelOpt quantization config."
            )
            return ModelOptModelLoader(load_config)

    if load_config.load_format == LoadFormat.SHARDED_STATE:
        return ShardedStateLoader(load_config)

    if load_config.load_format == LoadFormat.PRESHARDED:
        return PreshardedModelLoader(load_config)

    if load_config.load_format == LoadFormat.BITSANDBYTES:
        return BitsAndBytesModelLoader(load_config)

    if load_config.load_format == LoadFormat.GGUF:
        return GGUFModelLoader(load_config)

    if load_config.load_format == LoadFormat.EXPERT_PACK:
        from sglang.srt.model_loader.expert_pack_loader import ExpertPackModelLoader

        return ExpertPackModelLoader(load_config)

    if load_config.load_format == LoadFormat.LAYERED:
        return LayeredModelLoader(load_config)

    # Check for FLASH_RL format early
    # FP8 approach: BF16/FP16 model with native FP8 quantization
    if load_config.load_format == LoadFormat.FLASH_RL:
        logger.info(
            "Using QuantizedRLModelLoader for RL training with native FP8 quantization."
        )
        logger.info(
            "FP8 approach: Model loads with native SGLang FP8 quantization. "
            "Same model path for both training and inference."
        )

        # ModelConfig already resolved this load format's quantization.
        if model_config and not model_config.quantization:
            raise ValueError(
                "load_format=flash_rl builds the model with FP8, but its model "
                "config resolved no quantization method; build the ModelConfig "
                "with load_format='flash_rl'."
            )

        return QuantizedRLModelLoader(load_config)

    if load_config.load_format == LoadFormat.REMOTE:
        return RemoteModelLoader(load_config)

    if load_config.load_format == LoadFormat.REMOTE_INSTANCE:
        return RemoteInstanceModelLoader(load_config)

    if load_config.load_format == LoadFormat.PRIVATE:
        import importlib

        try:
            module = importlib.import_module("sglang.private.private_model_loader")
            return module.PrivateModelLoader(load_config)
        except ImportError:
            raise ValueError("Failed to import sglang.private.private_model_loader")

    if load_config.load_format == LoadFormat.RUNAI_STREAMER:
        return RunaiModelStreamerLoader(load_config)

    if load_config.load_format == LoadFormat.IPC_CACHE:
        from sglang.srt.weight_cache.ipc_loader import WeightCacheModelLoader

        return WeightCacheModelLoader(
            load_config=load_config,
            socket_path=load_config.weight_cache_socket,
            weight_cache_mode=load_config.weight_cache_mode,
            fallback_load_format=load_config.fallback_load_format,
            weight_cache_transport=load_config.weight_cache_transport,
        )

    return DefaultModelLoader(load_config)
