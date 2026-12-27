from __future__ import annotations

import hashlib
import logging
import os
import platform
import socket
import threading
from contextlib import AbstractContextManager, nullcontext
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from sglang.srt.arg_groups.overrides import (
    modelexpress_transport_of,
    modelexpress_url_of,
)
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import (
    _DEFAULT_LOAD_GROUP,
    LoadConfig,
    LoadFormat,
    LoadGroup,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.debug_utils.tensor_dump_forward_hook import (
    register_forward_hook_for_model,
)
from sglang.srt.distributed.parallel_state import monkey_patch_vllm_parallel_state
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_loader.loader import get_model_loader
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
    trigger_init_weights_send_group_for_remote_instance_request,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_model,
    get_observability,
    get_parallel,
    get_serving,
    get_spec,
    requested_model_path,
)
from sglang.srt.utils.device import get_available_gpu_memory, is_cuda, is_npu
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.weight_cache.coordinator import RankMessage, sync_ranks, sync_result
from sglang.srt.weight_cache.utils import load_format_identity, resolve_load_group

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

_is_npu = is_npu()


def reserve_rope_cache_for_long_sequences(model, model_config):
    """Pre-expand RoPE cache for long sequences and speculative decoding.

    Runs inside `ModelRunner`, past publish, so the three config inputs come
    from the bags: the context length and the two speculative counts are
    resolution's answers.
    """
    from sglang.srt.environ import envs

    SAFETY_FACTOR = envs.SGLANG_SPEC_EXPANSION_SAFETY_FACTOR.get()
    MARGIN = envs.SGLANG_ROPE_CACHE_SAFETY_MARGIN.get()
    ALIGN = envs.SGLANG_ROPE_CACHE_ALIGN.get()

    # 1) Estimate base context upper bound
    base_ctx = (
        get_model().context_length
        or getattr(model_config, "context_len", None)
        or getattr(model_config.hf_text_config, "max_position_embeddings", None)
        or 2048
    )

    # 2) Speculative decoding expansion
    steps = int(get_spec().speculative_num_steps or 0)
    draft = int(get_spec().speculative_num_draft_tokens or 0)
    reserve = base_ctx + steps * draft * SAFETY_FACTOR + MARGIN

    # 3) Align to reduce reallocation frequency
    reserve = (reserve + ALIGN - 1) // ALIGN * ALIGN

    # Recursively expand all RoPE layers
    def reserve_rope_cache_recursive(module):
        for child in module.children():
            if hasattr(child, "_ensure_cos_sin_cache_length") and hasattr(
                child, "cos_sin_cache"
            ):
                child._ensure_cos_sin_cache_length(reserve - 1)
            else:
                reserve_rope_cache_recursive(child)

    reserve_rope_cache_recursive(model)


def maybe_precompile_model_kernels_after_loading(model, device: str) -> None:
    precompile = getattr(model, "precompile_kernels_after_loading", None)
    if precompile is None:
        return

    if device == "cuda":
        current_platform.synchronize()
        current_platform.empty_cache()
    precompile()
    if device == "cuda":
        current_platform.synchronize()
        current_platform.empty_cache()


class WeightLoadMemory(msgspec.Struct, frozen=True, kw_only=True):
    available_gib: float
    allocated_bytes: int | None = None

    @classmethod
    def capture(cls, device: str, gpu_id: int) -> WeightLoadMemory:
        available_gib = get_available_gpu_memory(device, gpu_id)
        # On integrated CUDA GPUs under WSL2, the available-memory heuristic
        # tracks guest RAM. Its delta can miss the entire device allocation.
        # Only change the weight metric, leaving the pool budget untouched.
        if (
            device == "cuda"
            and is_cuda()
            and "wsl" in platform.release().lower()
            and torch.cuda.get_device_properties(gpu_id).is_integrated
        ):
            return cls(
                available_gib=available_gib,
                allocated_bytes=torch.cuda.memory_allocated(gpu_id),
            )
        return cls(available_gib=available_gib)

    def usage_since(self, before: WeightLoadMemory) -> float:
        if self.allocated_bytes is not None and before.allocated_bytes is not None:
            return (self.allocated_bytes - before.allocated_bytes) / (1 << 30)
        return before.available_gib - self.available_gib


class LoadedModel(msgspec.Struct, frozen=True, kw_only=True):
    loader: Any
    model: Any
    remote_instance_weight_info: Any | None
    startup_weight_load: Any | None = None


def legacy_gpu_dtype(device: str) -> torch.dtype | None:
    """float16 on a CUDA device below sm80, which lacks bfloat16; None where the
    model keeps its configured dtype."""
    if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        return torch.float16
    return None


def maybe_downgrade_dtype_for_legacy_gpu(*, model_config: ModelConfig) -> None:
    if legacy_gpu_dtype("cuda") is not None:
        logger.info(
            "Compute capability below sm80. Use float16 due to lack of bfloat16 support."
        )

        # Device-driven, so every runner in the process resolves the same way;
        # the per-runner truth is model_config.dtype, this is the record.
        get_context().override("ModelRunner._sm80_dtype_fallback", dtype="float16")
        model_config.dtype = torch.float16
        if torch.cuda.get_device_capability()[1] < 5:
            raise RuntimeError("SGLang only supports sm75 and above.")


def sync_before_load(*, model_config: ModelConfig, load_config: LoadConfig) -> None:
    """Agree on the load before any loader-specific communication can start."""
    moe = get_exec().moe
    if moe.elastic_ep_backend == "mooncake" and moe.is_ep_joiner:
        return
    group = resolve_load_group(load_config.load_group)
    if group is None or group.world_size == 1:
        return

    # A raw load can span different cache roots and GPU capabilities.
    # Snapshot readers check their environment separately in LoadSpec.
    try:
        draft = model_config.is_draft_model
        identity = (
            load_format_identity(load_config.load_format),
            load_format_identity(load_config.fallback_load_format),
            load_config.remote_instance_weight_loader_backend,
            load_config.weight_cache_mode,
            get_model().is_startup_weight_load_overlap,
            draft,
            load_config.draft_model_idx,
            requested_model_path(is_draft_model=draft),
            model_config.revision,
            str(model_config.dtype),
            model_config.quantization,
        )
        # Keep paths and remote URLs out of the gathered report.
        digest = hashlib.sha256(msgspec.msgpack.encode(identity)).hexdigest()
        message = RankMessage(agree=f"load settings {digest}".encode())
    except Exception as exc:
        message = RankMessage(error=repr(exc))
    # No weights have moved yet. A missing peer here need not wait out the
    # full post-processing timeout.
    sync_ranks(group=group, message=message, timeout=timedelta(seconds=120))


def maybe_trigger_remote_instance_nccl_send_group(
    *, tp_rank: int, load_format: str | None = None
) -> None:
    """``load_format`` is this runner's effective format: a draft loading under
    ``--speculative-draft-draft-load-format`` needs its own send group, and the
    target's format cannot answer for it."""
    if (
        (load_format or get_model().load_format) == LoadFormat.REMOTE_INSTANCE
        and get_model().remote_instance_weight_loader_backend
        == RemoteInstanceWeightLoaderBackend.NCCL
    ):
        if tp_rank == 0:
            instance_ip = NetworkAddress.resolve_host(socket.gethostname())
            t = threading.Thread(
                target=trigger_init_weights_send_group_for_remote_instance_request,
                args=(
                    get_model().remote_instance_weight_loader_seed_instance_ip,
                    get_model().remote_instance_weight_loader_seed_instance_service_port,
                    get_model().remote_instance_weight_loader_send_weights_group_ports,
                    instance_ip,
                ),
            )
            t.start()


def _kv_cache_scales_to_tensors(model, device: str) -> None:
    """The models' ``load_kv_cache_scales`` assign float scales, while attention
    backends read a device tensor plus its host copy, the way
    ``BaseKVCacheMethod`` stores checkpoint scales."""
    for module in model.modules():
        if not isinstance(module, RadixAttention):
            continue
        for name in ("k_scale", "v_scale"):
            scale = getattr(module, name)
            if isinstance(scale, float):
                setattr(module, f"{name}_float", scale)
                setattr(
                    module,
                    name,
                    torch.tensor(scale, dtype=torch.float32, device=device),
                )


def load_kv_cache_scales(*, model, kv_cache_dtype: str, device: str) -> None:
    """``kv_cache_dtype`` is the caller's resolved value. Required rather than
    defaulted: a fallback to ``server_args`` would be a hidden global read for
    any future caller that forgets to pass one."""
    quant_config = getattr(model, "quant_config", None)
    if _is_npu and quant_config is not None and quant_config.get_name() == "modelslim":
        # This helper loads a separate --quantization-param-path calibration file.
        # ModelSlim loads KV scales from the checkpoint with model weights.
        return

    if kv_cache_dtype == "fp8_e4m3":
        if get_model().quantization_param_path is not None:
            if callable(getattr(model, "load_kv_cache_scales", None)):
                model.load_kv_cache_scales(get_model().quantization_param_path)
                _kv_cache_scales_to_tensors(model, device)
                logger.info(
                    "Loaded KV cache scaling factors from %s",
                    get_model().quantization_param_path,
                )
            else:
                raise RuntimeError(
                    "Using FP8 KV cache and scaling factors provided but "
                    "model %s does not support loading scaling factors.",
                    model.__class__,
                )
        else:
            logger.warning(
                "Using FP8 KV cache but no scaling factors "
                "provided. Defaulting to scaling factors of 1.0."
            )


def resolve_sliding_window_size(model, model_config: ModelConfig) -> int | None:
    # Parse other args
    sliding_window_size = None
    if hasattr(model, "get_attention_sliding_window_size"):
        sliding_window_size = model.get_attention_sliding_window_size()
    elif model_config.is_hybrid_swa and model_config.sliding_window_size is not None:
        # sliding window field in model config may have different meaning for different kinds of models (e.g., dllm), here we only consider the sliding window in SWA model
        sliding_window_size = model_config.sliding_window_size
    elif model_config.attention_chunk_size is not None:
        sliding_window_size = model_config.attention_chunk_size
        logger.info(
            f"Setting sliding_window_size to be attention_chunk_size: {sliding_window_size}"
        )
    return sliding_window_size


def resolve_sliding_layer_window_size(
    model_cls, model_config: ModelConfig
) -> int | None:
    """`resolve_sliding_window_size` from the config alone, before the model is
    built; a class with ``get_attention_sliding_window_size`` must state
    ``sliding_layer_window_size(config)``, returning the same value."""
    if hasattr(model_cls, "get_attention_sliding_window_size"):
        rule = getattr(model_cls, "sliding_layer_window_size", None)
        if rule is None:
            raise ValueError(
                f"{model_cls.__name__} resolves its attention window only once "
                "built; state it from the config as `sliding_layer_window_size` "
                "so storage for its window layers can be placed before it loads"
            )
        return rule(model_config.hf_config)
    if model_config.is_hybrid_swa and model_config.sliding_window_size is not None:
        return model_config.sliding_window_size
    if model_config.attention_chunk_size is not None:
        return model_config.attention_chunk_size
    return None


def report_online_quantization(*, model) -> None:
    # TODO: Make sure all models have `quant_config` attribute, and all online quantization methods register which layers they actually quantize.
    quantized_layers = getattr(
        getattr(model, "quant_config", None), "quantized_layers", None
    )
    if (
        get_model().quantization is not None
        and isinstance(quantized_layers, tuple)
        and len(quantized_layers) == 2
    ):
        layer_types, quantized_layers_count = quantized_layers
        logger.info(
            f"Online {get_model().quantization} quantization: quantized {quantized_layers_count} layers of types: {layer_types}"
        )


def maybe_register_debug_tensor_dump_hook(
    *,
    model,
    spec_algorithm: SpeculativeAlgorithm,
    is_draft_worker: bool,
    tp_size: int,
    tp_rank: int,
    pp_rank: int,
) -> None:
    if get_observability().debug_tensor_dump_output_folder is not None:
        dump_folder = get_observability().debug_tensor_dump_output_folder
        if spec_algorithm.is_eagle():
            role = "draft" if is_draft_worker else "target"
            dump_folder = os.path.join(dump_folder, role)
        register_forward_hook_for_model(
            model,
            dump_folder,
            get_observability().debug_tensor_dump_layers,
            tp_size,
            tp_rank,
            pp_rank,
        )


def _model_selection_load_fields(load_format: str | None) -> dict[str, Any]:
    from sglang.srt.configs.modelopt_config import ModelOptConfig
    from sglang.srt.model_loader.loader import filter_extra_config_for_load_format

    target_load_format = get_model().load_format
    resolved_load_format = load_format or target_load_format
    extra_config = get_model().model_loader_extra_config
    if load_format is not None and resolved_load_format != target_load_format:
        extra_config = filter_extra_config_for_load_format(
            extra_config, resolved_load_format
        )
    return dict(
        load_format=resolved_load_format,
        download_dir=get_model().download_dir,
        model_loader_extra_config=extra_config,
        remote_instance_weight_loader_backend=get_model().remote_instance_weight_loader_backend,
        modelopt_config=ModelOptConfig(
            quant=get_model().modelopt_quant,
            checkpoint_restore_path=get_model().modelopt_checkpoint_restore_path,
            checkpoint_save_path=get_model().modelopt_checkpoint_save_path,
            export_path=get_model().modelopt_export_path,
            quantize_and_serve=get_model().quantize_and_serve,
        ),
    )


def build_model_selection_load_config(load_format: str | None) -> LoadConfig:
    """The load settings that decide which loader builds a model and the quant
    config it builds it with, available before any runner exists."""
    return LoadConfig(**_model_selection_load_fields(load_format))


def build_load_config(
    *,
    server_args: ServerArgs,
    tp_rank: int,
    load_format: str | None = None,
    remote_instance_weight_transporter_engine: Any,
    remote_instance_weight_transporter_session_id: str,
    draft_model_idx: int | None,
    weight_cache_mode: str,
    weight_cache_socket: str | None,
    weight_cache_transport: str = "auto",
    load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
) -> LoadConfig:
    return LoadConfig(
        **_model_selection_load_fields(load_format),
        tp_rank=tp_rank,
        remote_instance_weight_loader_seed_instance_ip=get_model().remote_instance_weight_loader_seed_instance_ip,
        remote_instance_weight_loader_seed_instance_service_port=get_model().remote_instance_weight_loader_seed_instance_service_port,
        remote_instance_weight_loader_send_weights_group_ports=get_model().remote_instance_weight_loader_send_weights_group_ports,
        remote_instance_weight_loader_transfer_engine=remote_instance_weight_transporter_engine,
        remote_instance_weight_loader_transfer_engine_session_id=remote_instance_weight_transporter_session_id,
        modelexpress_url=modelexpress_url_of(server_args),
        modelexpress_transport=modelexpress_transport_of(server_args),
        rl_quant_profile=get_model().rl_quant_profile,
        draft_model_idx=draft_model_idx,
        weight_cache_mode=weight_cache_mode,
        weight_cache_socket=weight_cache_socket,
        weight_cache_transport=weight_cache_transport,
        load_group=load_group,
    )


def maybe_enable_ipc_weight_cache(
    *,
    load_config: LoadConfig,
) -> None:
    """Switch ``load_config`` onto the IPC weight-cache path, in place.

    Overrides the load format to ``IPC_CACHE`` (remembering the original as the
    disk fallback). Idempotent: the format swap is guarded on ``!= IPC_CACHE``
    so a second call (e.g. a weight reload) can't overwrite the captured
    fallback format.
    """
    if get_model().weight_cache_mode == "off":
        return

    if load_config.load_format != LoadFormat.IPC_CACHE:
        load_config.fallback_load_format = load_config.load_format
        load_config.load_format = LoadFormat.IPC_CACHE


def prepare_model_config_for_construction(
    model_config: ModelConfig, *, is_draft_worker: bool, device: str
) -> None:
    """Write the launch settings that the model reads from its HF config.

    Called before the model is identified (LoadSpec) and constructed, by the engine
    and by a weight cache owner, so both identify and build the same model.
    """
    if is_draft_worker:
        return
    architectures = model_config.hf_config.architectures or []
    is_qwen4_exp = "Qwen4ExpForConditionalGeneration" in architectures
    ple_offload_embedding = get_exec().offload.ple_offload_embedding
    if ple_offload_embedding and not is_qwen4_exp:
        raise ValueError(
            "--ple-offload-embedding only supports Qwen4ExpForConditionalGeneration"
        )
    if is_qwen4_exp:
        model_config.hf_text_config.ple_offload_embedding = ple_offload_embedding
        model_config.hf_text_config.ple_offload_backend = (
            get_exec().offload.ple_offload_backend
        )
        if get_exec().offload.ple_offload_backend != "file":
            model_config.hf_text_config.ple_offload_dir = (
                get_exec().offload.ple_offload_dir
            )
        else:
            from sglang.srt.layers.ple_host_table import (
                check_file_backend_supported,
                default_ple_table_dir,
            )

            model_config.hf_text_config.ple_offload_dir = (
                get_exec().offload.ple_offload_dir
                or default_ple_table_dir(get_model().model_path)
            )
            if ple_offload_embedding and device == "cuda":
                check_file_backend_supported(
                    torch.cuda.current_device() if torch.cuda.is_available() else 0
                )
    # An Engram hasher builds its token map from the tokenizer, which the
    # checkpoint does not name: the model is identified with it.
    if getattr(model_config.hf_text_config, "engram_layer_ids", None):
        tokenizer_path = get_serving().tokenizer_path
        if tokenizer_path and os.path.isdir(tokenizer_path):
            tokenizer_path = os.path.realpath(tokenizer_path)
        model_config.hf_text_config.engram_tokenizer = [
            tokenizer_path,
            get_model().revision,
            get_serving().tokenizer_mode,
        ]


def load_model_with_memory_saver(
    *,
    model_config: ModelConfig,
    load_config: LoadConfig,
    device: str,
    gpu_id: int,
    memory_saver_adapter: Any,
    is_draft_worker: bool,
) -> LoadedModel:
    # Remove monkey_patch when linear.py quant remove dependencies with vllm
    monkey_patch_vllm_parallel_state()

    prepare_model_config_for_construction(
        model_config, is_draft_worker=is_draft_worker, device=device
    )

    enable_cpu_backup = get_exec().features.enable_weights_cpu_backup or (
        is_draft_worker and get_exec().features.enable_draft_weights_cpu_backup
    )

    # In zero-copy IPC mode, the weights are shared with the daemon via
    # CUDA IPC and must not be offloaded/reloaded by the memory saver.
    is_ipc_zero_copy = get_model().weight_cache_mode != "off"
    if is_ipc_zero_copy and enable_cpu_backup:
        logger.warning(
            "[ModelRunner] Disabling weights CPU backup in zero-copy IPC mode — "
            "IPC-mapped weights cannot be offloaded to CPU."
        )
        enable_cpu_backup = False

    remote_instance_weight_info = None
    startup_weight_load = None
    with memory_saver_adapter.region(
        GPU_MEMORY_TYPE_WEIGHTS,
        enable_cpu_backup=enable_cpu_backup,
    ):
        loader = get_model_loader(
            load_config=load_config,
            model_config=model_config,
        )
        device_config = DeviceConfig(device, gpu_id)
        if get_model().is_startup_weight_load_overlap:
            from sglang.srt.model_executor.model_runner_components.startup_weight_load import (
                StartupWeightLoadManager,
            )

            startup_weight_load = StartupWeightLoadManager.create_from_published_config(
                loader=loader,
                model_config=model_config,
                load_config=load_config,
                device_config=device_config,
                is_draft_worker=is_draft_worker,
            )
            model = startup_weight_load.prepare()
        else:
            model = loader.load_model(
                model_config=model_config,
                device_config=device_config,
            )
        if hasattr(loader, "remote_instance_transfer_engine_weight_info"):
            remote_instance_weight_info = (
                loader.remote_instance_transfer_engine_weight_info
            )
    if (
        not is_draft_worker
        and get_exec().offload.ple_offload_embedding
        and device == "cuda"
    ):
        current_platform.empty_cache()
    # Cache needs to be cleared after loading model weights (in the loader.load_model function).
    # To avoid conflict with memory_saver_adapter.region, empty_cache operation is now moved here.
    if _is_npu:
        torch.npu.empty_cache()
    monkey_patch_vllm_parallel_state(reverse=True)

    return LoadedModel(
        loader=loader,
        model=model,
        remote_instance_weight_info=remote_instance_weight_info,
        startup_weight_load=startup_weight_load,
    )


def sync_after_load(
    *, load_group: LoadGroup, deferred: bool = False
) -> AbstractContextManager[None]:
    """Report local startup checks together, once the real weights are in place.

    Keep loaders that run their own collectives outside this scope. On failure
    their peers may still be waiting inside the loader.
    """
    moe = get_exec().moe
    if deferred or (moe.elastic_ep_backend == "mooncake" and moe.is_ep_joiner):
        # Overlap syncs at commit. A joiner's peers are already serving.
        return nullcontext()

    # Match preflight across PP stages or within a draft's captured stage.
    # Independent checkpoint reads still use the runner's TP barrier.
    group = (
        get_parallel().tp_group
        if load_group is None
        else resolve_load_group(load_group)
    )
    return sync_result(group=group)
