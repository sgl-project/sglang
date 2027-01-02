# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/utils.py

"""Utilities for selecting and loading models."""

import concurrent.futures
import contextlib
import contextvars
import itertools
import logging
import weakref
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Type, Union

import torch
import transformers
from torch import nn
from transformers.dynamic_module_utils import (
    get_class_from_dynamic_module,
    resolve_trust_remote_code,
)

from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.configs.model_config import ModelConfig, ModelImpl
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.runtime_context import get_context, get_model
from sglang.srt.utils import get_device_sm

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def set_default_torch_dtype(dtype: torch.dtype):
    """Sets the default torch dtype to the given dtype."""
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def _is_moe_model(model_config: ModelConfig, architectures: list[str]) -> bool:
    lowered_arches = [arch.lower() for arch in architectures]
    if any("moe" in arch or "mixtral" in arch for arch in lowered_arches):
        return True

    text_config = model_config.hf_text_config
    expert_attrs = (
        "num_local_experts",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "n_routed_experts",
    )
    for attr in expert_attrs:
        value = getattr(text_config, attr, None)
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                return True
            continue
        if isinstance(value, (int, float)):
            threshold = 0 if attr == "moe_intermediate_size" else 1
            if value > threshold:
                return True
            continue
        if isinstance(value, (list, tuple, set, dict)):
            if len(value) > 0:
                return True
            continue
        if isinstance(value, str) and value == "":
            continue
        if value is not None:
            return True
    return False


def _is_sequence_classification_model(architectures: list[str]) -> bool:
    return any(
        "sequenceclassification" in lowered or "rewardmodel" in lowered
        for lowered in (arch.lower() for arch in architectures)
    )


def _get_transformers_backend_arch(
    model_config: ModelConfig, architectures: list[str]
) -> str:
    is_pooling = not model_config.is_generation
    is_multimodal = model_config.is_multimodal or (
        model_config.hf_config is not model_config.hf_text_config
    )
    is_moe = _is_moe_model(model_config, architectures)
    base_arch = "ForCausalLM"
    if is_pooling:
        base_arch = (
            "ForSequenceClassification"
            if _is_sequence_classification_model(architectures)
            else "EmbeddingModel"
        )

    arch = "Transformers"
    if is_multimodal:
        arch += "MultiModal"
    if is_moe:
        arch += "MoE"
    return arch + base_arch


def _model_impl_from_architecture(architecture: str) -> ModelImpl:
    if architecture.startswith("Transformers"):
        return ModelImpl.TRANSFORMERS
    if architecture.startswith("MindSpore"):
        return ModelImpl.MINDSPORE
    return ModelImpl.SGLANG


def resolve_transformers_arch(model_config: ModelConfig, architectures: list[str]):
    backend_arch = _get_transformers_backend_arch(model_config, architectures)

    for arch in architectures:
        if arch.startswith("Transformers"):
            continue
        auto_map: dict[str, str] = (
            getattr(model_config.hf_config, "auto_map", None) or dict()
        )
        # Make sure that config class is always initialized before model class,
        # otherwise the model class won't be able to access the config class,
        # the expected auto_map should have correct order like:
        # "auto_map": {
        #     "AutoConfig": "<your-repo-name>--<config-name>",
        #     "AutoModel": "<your-repo-name>--<config-name>",
        #     "AutoModelFor<Task>": "<your-repo-name>--<config-name>",
        # },
        auto_modules = {}
        # Importing an auto_map module runs its code, and
        # get_class_from_dynamic_module never checks trust_remote_code.
        if auto_map and model_config.trust_remote_code:
            try:
                auto_modules = {
                    name: get_class_from_dynamic_module(
                        module, model_config.model_path, revision=model_config.revision
                    )
                    for name, module in sorted(auto_map.items(), key=lambda x: x[0])
                }
            except Exception as e:
                logger.warning(
                    "Failed to load dynamic modules from auto_map for '%s': %s. "
                    "Skipping remote model compatibility checks.",
                    arch,
                    e,
                )
        model_module = getattr(transformers, arch, None)
        if model_module is None:
            has_auto_model = "AutoModel" in auto_modules
            if not has_auto_model and model_config.model_impl == ModelImpl.TRANSFORMERS:
                logger.warning(
                    "Cannot resolve model class for '%s' and auto_map.AutoModel "
                    "is absent or not trusted. Skipping compatibility gate "
                    "because --model-impl=transformers is explicitly requested.",
                    arch,
                )
                continue
            if not has_auto_model and "AutoModel" not in auto_map:
                raise ValueError(
                    f"Cannot find model module. '{arch}' is not a registered "
                    "model in the Transformers library (only relevant if the "
                    "model is meant to be in Transformers) and 'AutoModel' is "
                    "not present in the model config's 'auto_map' (relevant "
                    "if the model is custom)."
                )
            if not has_auto_model:
                # Only auto_map.AutoModel can supply this class, so an
                # untrusted checkpoint gets Transformers' remote-code error.
                resolve_trust_remote_code(
                    model_config.trust_remote_code,
                    model_config.model_path,
                    has_local_code=False,
                    has_remote_code=True,
                )
                raise ValueError(
                    f"Cannot find model module. '{arch}' is not a registered "
                    "model in the Transformers library and loading the custom "
                    f"model from auto_map failed. The remote model code may be "
                    f"incompatible with the installed transformers version."
                )
            model_module = auto_modules["AutoModel"]
        if model_config.model_impl == ModelImpl.TRANSFORMERS:
            if hasattr(model_module, "is_backend_compatible") and (
                not model_module.is_backend_compatible()
            ):
                logger.warning(
                    "The Transformers implementation of %s reports it is not "
                    "backend-compatible (_supports_attention_backend=False). "
                    "Proceeding anyway because --model-impl=transformers was "
                    "explicitly requested. The model may not work correctly.",
                    arch,
                )
        if model_config.model_impl == ModelImpl.AUTO:
            if hasattr(model_module, "is_backend_compatible") and (
                not model_module.is_backend_compatible()
            ):
                raise ValueError(
                    f"{arch} has no SGlang implementation and the Transformers "
                    "implementation is not compatible with SGLang."
                )
            logger.warning(
                "%s has no SGLang implementation, falling back to Transformers "
                "implementation. Some features may not be supported and "
                "performance may not be optimal.",
                arch,
            )
    return [backend_arch]


def get_model_architecture(model_config: ModelConfig) -> Tuple[Type[nn.Module], str]:
    from sglang.srt.models.registry import ModelRegistry

    architectures = getattr(model_config.hf_config, "architectures", [])
    # EmbeddingGemma is serialized as Gemma3TextModel, which is also the name
    # of the HF backbone.  Route the bidirectional variant to SGLang's pooled
    # embedding wrapper instead of falling back to the generic HF backend.
    if getattr(model_config, "is_embedding_gemma", False):
        architectures = ["EmbeddingGemmaModel"]
    # Special handling for quantized Mixtral.
    # FIXME(woosuk): This is a temporary hack.
    mixtral_supported = [
        "fp8",
        "compressed-tensors",
        "gptq_marlin",
        "awq_marlin",
        "quark_int4fp8_moe",
    ]

    if (
        model_config.quantization is not None
        and model_config.quantization not in mixtral_supported
        and "MixtralForCausalLM" in architectures
    ):
        architectures = ["QuantMixtralForCausalLM"]

    is_native_supported = any(
        ModelRegistry.is_arch_supported(arch) for arch in architectures
    )

    if model_config.model_impl == ModelImpl.MINDSPORE:
        architectures = ["MindSporeForCausalLM"]
    elif not is_native_supported or model_config.model_impl == ModelImpl.TRANSFORMERS:
        architectures = resolve_transformers_arch(model_config, architectures)
    model_cls, resolved_arch = ModelRegistry.resolve_model_cls(architectures)
    setattr(model_config, "_resolved_model_arch", resolved_arch)
    setattr(
        model_config,
        "_resolved_model_impl",
        _model_impl_from_architecture(resolved_arch),
    )
    return model_cls, resolved_arch


def supports_cuda_vmm_feature_transport(model_config: ModelConfig) -> bool:
    model_cls, _ = get_model_architecture(model_config)
    return bool(getattr(model_cls, "supports_cuda_vmm_feature_transport", False))


def supports_pd_decode_metadata_only_mm_inputs(model_config: ModelConfig) -> bool:
    """Opt in when PD decode can pad and run with only multimodal metadata."""
    model_cls, _ = get_model_architecture(model_config)
    return vars(model_cls).get("supports_pd_decode_metadata_only_mm_inputs") is True


def get_resolved_model_impl(model_config: ModelConfig) -> ModelImpl:
    resolved_model_impl = getattr(model_config, "_resolved_model_impl", None)
    if resolved_model_impl is not None:
        return resolved_model_impl

    resolved_arch = getattr(model_config, "_resolved_model_arch", None)
    if resolved_arch is None:
        _, resolved_arch = get_model_architecture(model_config)

    resolved_model_impl = _model_impl_from_architecture(resolved_arch)
    setattr(model_config, "_resolved_model_arch", resolved_arch)
    setattr(model_config, "_resolved_model_impl", resolved_model_impl)
    return resolved_model_impl


def get_architecture_class_name(model_config: ModelConfig) -> str:
    return get_model_architecture(model_config)[1]


def should_deepgemm_weight_requant_ue8m0(
    weight_block_size, output_dtype=None, weight_shape=None, *, grouped_moe=False
):
    """Should we requant fp8 weights into UE8M0 format when loading the model.

    When output_dtype or weight_shape are provided, also checks that DeepGEMM
    can actually run this layer at runtime (bf16 output, N%64==0, K%128==0, or
    K a multiple of the block for grouped MoE). Without these checks, scales
    would be converted to UE8M0 but the GEMM would fall back to triton which
    expects float32 scales, causing wrong results.
    """
    if not (
        deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        and weight_block_size is not None
    ):
        return False
    # SM120 routes dense block-FP8 GEMMs to CUTLASS/Triton (fp32 scales);
    # only the grouped MoE GEMM consumes DeepGEMM layouts there.
    if get_device_sm() == 120 and not grouped_moe:
        return False
    if output_dtype is not None and output_dtype != torch.bfloat16:
        return False
    k_alignment = weight_block_size[1] if grouped_moe else 128
    if weight_shape is not None and (
        weight_shape[0] % 64 != 0 or weight_shape[1] % k_alignment != 0
    ):
        return False
    return True


def should_async_load(weight: torch.Tensor) -> bool:
    """Return True if we should load the given weight asynchronously.

    For host (CPU) tensors, using a threadpool can overlap H2D copies
    and improve throughput. For device tensors, threading often adds overhead
    (e.g., GIL contention) without benefit, so we do it synchronously.
    """
    device = getattr(weight, "device", None)
    if device is None:
        return False
    return device.type == "cpu"


_RUNAI_HOST_SLOT_LOAD_FORMATS = (
    LoadFormat.RUNAI_STREAMER.value,
    LoadFormat.REMOTE.value,
)
_ACTIVE_LOAD_FORMAT: contextvars.ContextVar[Optional[Union[str, LoadFormat]]] = (
    contextvars.ContextVar("_active_load_format", default=None)
)


@contextlib.contextmanager
def active_load_format_scope(load_format: Optional[Union[str, LoadFormat]]):
    """Bind the active loader's load_format in a ContextVar for this load."""
    if load_format is None:
        yield
        return
    token = _ACTIVE_LOAD_FORMAT.set(load_format)
    try:
        yield
    finally:
        _ACTIVE_LOAD_FORMAT.reset(token)


def _uses_runai_host_slots() -> bool:
    load_format = _ACTIVE_LOAD_FORMAT.get()
    if load_format is None:
        if not get_context().is_config_namespace_published("model"):
            return False
        load_format = get_model().load_format
    value = (
        load_format.value if isinstance(load_format, LoadFormat) else str(load_format)
    )
    return value.lower() in _RUNAI_HOST_SLOT_LOAD_FORMATS


def stage_retained_weight(
    tensor: torch.Tensor, *, offload_to_cpu: bool = True
) -> torch.Tensor:
    """Prepare a weight retained across stream iterations without pinning VRAM
    or RunAI host ring slots; file-backed mmap CPU tensors stay zero-copy views.
    """
    if offload_to_cpu and tensor.device.type != "cpu":
        return tensor.detach().to("cpu")
    if tensor.device.type == "cpu" and _uses_runai_host_slots():
        return tensor.detach().clone()
    return tensor


# Caps per-rank queued async weight-load work so fast readers (e.g. RunAI
# owned=True host slots) cannot outpace H2D copies or expert conversion and OOM.
DEFAULT_MAX_ASYNC_LOAD_FUTURES = 16
DEFAULT_MAX_ASYNC_LOAD_BYTES = 256 * 1024 * 1024
_ASYNC_LOAD_FUTURE_BYTES: weakref.WeakKeyDictionary[concurrent.futures.Future, int] = (
    weakref.WeakKeyDictionary()
)


def _queued_cpu_tensor_bytes(args: Iterable[Any], kwargs: Dict[str, Any]) -> int:
    total = 0
    for value in itertools.chain(args, kwargs.values()):
        if (
            isinstance(value, torch.Tensor)
            and not isinstance(value, nn.Parameter)
            and value.device.type == "cpu"
        ):
            total += value.numel() * value.element_size()
    return total


def _reap_done_futures(futures: List[concurrent.futures.Future]) -> None:
    remaining: List[concurrent.futures.Future] = []
    first_error: Optional[BaseException] = None
    for future in futures:
        if future.done():
            if first_error is None:
                try:
                    future.result()
                except BaseException as exc:
                    first_error = exc
        else:
            remaining.append(future)
    futures[:] = remaining
    if first_error is not None:
        raise first_error


def _drain_async_load_futures(
    futures: List[concurrent.futures.Future],
    *,
    incoming_bytes: int,
    max_outstanding: int,
    max_outstanding_bytes: int,
) -> None:
    _reap_done_futures(futures)
    inflight_bytes = sum(_ASYNC_LOAD_FUTURE_BYTES.get(f, 0) for f in futures)
    while futures and (
        len(futures) >= max_outstanding
        or inflight_bytes + incoming_bytes > max_outstanding_bytes
    ):
        oldest = futures.pop(0)
        oldest.result()
        _reap_done_futures(futures)
        inflight_bytes = sum(_ASYNC_LOAD_FUTURE_BYTES.get(f, 0) for f in futures)


def maybe_executor_submit(
    *,
    executor: concurrent.futures.ThreadPoolExecutor,
    futures: List[concurrent.futures.Future],
    use_async: bool,
    func: Callable[..., Any],
    func_args: Iterable[Any] = (),
    func_kwargs: Optional[Dict[str, Any]] = None,
    max_outstanding: int = DEFAULT_MAX_ASYNC_LOAD_FUTURES,
    max_outstanding_bytes: int = DEFAULT_MAX_ASYNC_LOAD_BYTES,
) -> None:
    """Submit a task to the executor if async loading is enabled.

    Bounds outstanding tasks by count and queued CPU tensor bytes (draining
    oldest futures FIFO) so readers cannot build an unbounded backlog in host RAM.
    """
    if func_kwargs is None:
        func_kwargs = {}
    if use_async:
        if max_outstanding < 1:
            raise ValueError(f"max_outstanding must be >= 1, got {max_outstanding}")
        if max_outstanding_bytes < 0:
            raise ValueError(
                f"max_outstanding_bytes must be >= 0, got {max_outstanding_bytes}"
            )
        args = tuple(func_args)
        incoming_bytes = _queued_cpu_tensor_bytes(args, func_kwargs)
        _drain_async_load_futures(
            futures,
            incoming_bytes=incoming_bytes,
            max_outstanding=max_outstanding,
            max_outstanding_bytes=max_outstanding_bytes,
        )

        # Capture current CUDA device and ContextVars (e.g. per-model
        # load_format scope) so worker threads match the parent thread
        # (pytorch/pytorch#56588).
        current_device = (
            torch.cuda.current_device() if torch.cuda.is_available() else None
        )
        ctx = contextvars.copy_context()

        def device_aware_wrapper(*call_args, **call_kwargs):
            if current_device is not None:
                torch.cuda.set_device(current_device)
            return ctx.run(func, *call_args, **call_kwargs)

        future = executor.submit(device_aware_wrapper, *args, **func_kwargs)
        _ASYNC_LOAD_FUTURE_BYTES[future] = incoming_bytes
        futures.append(future)
    else:
        func(*func_args, **func_kwargs)


def resolve_language_model(model: nn.Module) -> nn.Module:
    model_cls_name = model.__class__.__name__
    if model_cls_name == "Qwen3OmniMoeForConditionalGeneration":
        return model.thinker.model
    if hasattr(model, "model"):
        return model.model
    if hasattr(model, "language_model"):
        return model.language_model
    return model.model
