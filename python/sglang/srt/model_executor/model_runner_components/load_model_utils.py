from __future__ import annotations

import datetime
import logging
import os
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import torch
import torch.distributed as dist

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
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_model,
    get_observability,
    get_parallel,
    get_serving,
    get_spec,
)
from sglang.srt.utils.device import is_npu

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

_is_npu = is_npu()


UNBALANCED_MODEL_LOADING_TIMEOUT_S = 480  # leave more time for post data processing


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


class LoadedModel(msgspec.Struct, frozen=True, kw_only=True):
    loader: Any
    model: Any
    remote_instance_weight_info: Any | None
    startup_weight_load: Any | None = None


def maybe_downgrade_dtype_for_legacy_gpu(*, model_config: ModelConfig) -> None:
    if torch.cuda.get_device_capability()[0] < 8:
        logger.info(
            "Compute capability below sm80. Use float16 due to lack of bfloat16 support."
        )

        # Device-driven, so every runner in the process resolves the same way;
        # the per-runner truth is model_config.dtype, this is the record.
        get_context().override("ModelRunner._sm80_dtype_fallback", dtype="float16")
        model_config.dtype = torch.float16
        if torch.cuda.get_device_capability()[1] < 5:
            raise RuntimeError("SGLang only supports sm75 and above.")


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
    from sglang.srt.configs.modelopt_config import ModelOptConfig

    modelopt_config = ModelOptConfig(
        quant=get_model().modelopt_quant,
        checkpoint_restore_path=get_model().modelopt_checkpoint_restore_path,
        checkpoint_save_path=get_model().modelopt_checkpoint_save_path,
        export_path=get_model().modelopt_export_path,
        quantize_and_serve=get_model().quantize_and_serve,
    )

    effective_load_format = load_format or get_model().load_format
    extra_config = get_model().model_loader_extra_config
    # A draft overriding --load-format snapshot_store with a raw format must
    # not inherit snapshot_store-only keys that raw checkpoint loaders reject.
    if (
        load_format is not None
        and str(getattr(load_format, "value", load_format)).lower() != "snapshot_store"
        and str(getattr(get_model().load_format, "value", get_model().load_format)).lower()
        == "snapshot_store"
        and extra_config
    ):
        import json

        raw_extra = (
            json.loads(extra_config)
            if isinstance(extra_config, str)
            else dict(extra_config)
        )
        for key in (
            "store",
            "publish",
            "fallback_load_format",
            "store_threads",
            "store_wait_s",
        ):
            raw_extra.pop(key, None)
        extra_config = raw_extra or None

    return LoadConfig(
        load_format=effective_load_format,
        download_dir=get_model().download_dir,
        model_loader_extra_config=extra_config,
        tp_rank=tp_rank,
        remote_instance_weight_loader_seed_instance_ip=get_model().remote_instance_weight_loader_seed_instance_ip,
        remote_instance_weight_loader_seed_instance_service_port=get_model().remote_instance_weight_loader_seed_instance_service_port,
        remote_instance_weight_loader_send_weights_group_ports=get_model().remote_instance_weight_loader_send_weights_group_ports,
        remote_instance_weight_loader_backend=get_model().remote_instance_weight_loader_backend,
        remote_instance_weight_loader_transfer_engine=remote_instance_weight_transporter_engine,
        remote_instance_weight_loader_transfer_engine_session_id=remote_instance_weight_transporter_session_id,
        modelexpress_url=modelexpress_url_of(server_args),
        modelexpress_transport=modelexpress_transport_of(server_args),
        modelopt_config=modelopt_config,
        rl_quant_profile=get_model().rl_quant_profile,
        draft_model_idx=draft_model_idx,
        weight_cache_mode=weight_cache_mode,
        weight_cache_socket=weight_cache_socket,
        weight_cache_transport=weight_cache_transport,
        load_group=load_group,
        publish_to_peers=publishes_to_peers(),
    )


def publishes_to_peers() -> bool:
    """Whether this engine, started as a seed over the transfer engine, publishes
    its checkpoint load to forks as a snapshot (#50943 B5). A seed whose launch
    settings a snapshot does not take stays the seed it was: forks copy its
    parameters."""
    # Nothing else is read for an engine that is not a seed.
    return bool(
        get_model().remote_instance_weight_loader_start_seed_via_transfer_engine
        and peer_snapshot_conflict() is None
    )


def peer_snapshot_conflict() -> Optional[str]:
    """The launch setting, if any, under which an engine neither publishes its
    load to forks as a snapshot nor reads a seed's: the ones the launcher
    refuses a snapshot store with, and the layouts whose ranks cannot agree on
    a withdrawal (pipeline stages and data-parallel replicas take a control
    request apart from each other). Such an engine seeds and forks the old way."""
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec

    model, parallel = get_model(), get_parallel()
    conflicts = {
        "--weight-cache-mode": model.weight_cache_mode != "off",
        "overlapped startup weight loading": model.is_startup_weight_load_overlap,
        "speculative decoding": get_spec().speculative_algorithm is not None,
        "elastic EP": get_exec().moe.elastic_ep_backend is not None,
        "--dwdp-size": parallel.dwdp_size > 1,
        "--pp-size": parallel.pp_size > 1,
        "--dp-size": parallel.dp_size > 1,
        "--cpu-offload-gb or --offload-group-size": (
            bool(get_exec().offload.cpu_offload_gb)
            or get_exec().offload.offload_group_size > 0
        ),
        "an encoder-only server": bool(get_disagg().encoder_only),
    }
    return next((what for what, on in conflicts.items() if on), None)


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
            from sglang.srt.models.qwen4_exp_ple_table import (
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
        from sglang.srt.weight_cache.snapshot_loader import SnapshotLoader

        if isinstance(loader, SnapshotLoader):
            _prepare_snapshot_load(loader, load_config, model_config, device_config)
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
        elif isinstance(loader, SnapshotLoader):  # it votes after its own load
            model = loader.load_model(
                model_config=model_config,
                device_config=device_config,
            )
            publish_raw_load(loader, model, load_config.load_group)
        else:
            model = _load_and_vote(
                loader,
                load_config=load_config,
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


def _prepare_snapshot_load(loader, load_config, model_config, device_config) -> None:
    """Before a snapshot source loads: every rank of the load looks up the same
    snapshot version, or none does (snapshot_loader.pre_load_check)."""
    from sglang.srt.weight_cache.config import path_checkpoint_id
    from sglang.srt.weight_cache.snapshot_loader import (
        pre_load_check,
        resolve_load_group,
    )

    if get_model().is_startup_weight_load_overlap:
        raise ValueError(
            "Overlapped startup weight loading reads a checkpoint, and a snapshot "
            "load reads none: disable it with the weight cache."
        )
    # An elastic-EP joiner loads beside ranks that are already serving and
    # enter no vote: it decides alone, as it does after its load
    # (vote_load_outcome), and its group is not asked for either.
    alone = get_exec().moe.is_ep_joiner
    is_draft = bool(getattr(model_config, "is_draft_model", False))
    checkpoint_id = (
        path_checkpoint_id(role="draft") if is_draft else path_checkpoint_id()
    )
    pre_load_check(
        loader=loader,
        model_config=model_config,
        checkpoint_id=checkpoint_id,
        device_config=device_config,
        group=None if alone else resolve_load_group(load_config.load_group),
    )


def _load_and_vote(loader, *, load_config, model_config, device_config):
    """A raw load, then the vote on its outcome (vote_load_outcome)."""
    model, error = None, None
    try:
        model = loader.load_model(
            model_config=model_config, device_config=device_config
        )
    except Exception as e:
        error = e
    vote_load_outcome(load_config.load_group, error)
    return model


def publish_raw_load(loader, model, load_group) -> None:
    """An engine that owns a snapshot source (a store's writer) publishes what it
    loaded from the checkpoint, before its post-load steps and its first forward
    pass (#50943 B2: owners initialize like engines).

    Whether an engine publishes follows what its ranks agreed on before the
    load (the owner role and the checkpoint format are in that ballot), and the
    ranks vote inside publish_snapshot: a publication fails on every rank at
    the same vote (VoteError) or on none. An engine whose publication failed
    that way serves the weights it loaded: the source is a cache, not a
    dependency. Any other failure leaves the ranks at different points, and
    stops the startup.
    """
    from sglang.srt.weight_cache.coordinator import VoteError
    from sglang.srt.weight_cache.snapshot_loader import resolve_load_group

    if not loader.publishes_raw_load:
        loader.skip_publication()
        return
    transport = loader.owner_transport(model=model)
    if transport is None:
        loader.skip_publication()
        return
    exported = loader.export_snapshot(model=model)
    try:
        manifest = loader.publish_snapshot(
            exported=exported, transport=transport, group=resolve_load_group(load_group)
        )
    except VoteError as e:
        logger.warning(
            "[weight_cache] This load was not published, and the engine serves the "
            "weights it loaded: %s",
            e,
        )
        return
    logger.info(
        "[weight_cache] Published version %s of this load (%d storages).",
        manifest.version,
        len(manifest.storages),
    )


def run_and_vote(load_group, step) -> None:
    """Runs one rank-local step and votes on its outcome (#50943 C1), such as
    an overlapped startup load's finalize."""
    error = None
    try:
        step()
    except Exception as e:
        error = e
    vote_load_outcome(load_group, error)


def _voting_group(load_group):
    """The ranks that vote on a load's outcome, or None for a rank that decides
    alone: joiners do not vote (their group is not asked for either), and a rank
    alone has nobody to tell."""
    from sglang.srt.weight_cache.coordinator import votes_alone
    from sglang.srt.weight_cache.snapshot_loader import resolve_load_group

    # An elastic-EP joiner loads while the serving ranks do not.
    if get_exec().moe.elastic_ep_backend == "mooncake" or get_exec().moe.is_ep_joiner:
        return None
    group = resolve_load_group(load_group)
    return None if votes_alone(group) else group


def vote_load_outcome(load_group, error: Optional[BaseException]) -> None:
    """Every rank of a load votes on its outcome right after it (#50943 C1), before
    any rank runs a collective that follows: a rank that failed casts its error
    instead of raising first, so every rank stops with one report naming it."""
    from sglang.srt.weight_cache.coordinator import Ballot, vote

    group = _voting_group(load_group)
    if group is not None:
        ballot = Ballot(error=None if error is None else repr(error))
        try:
            vote(group=group, ballot=ballot)
        except Exception as report:
            if error is not None:
                raise report from error
            raise
    if error is not None:
        raise error


def dist_barrier_after_load(
    *,
    elastic_ep_backend: str | None,
    tp_rank: int,
    is_ep_joiner: bool = False,
) -> None:
    if elastic_ep_backend == "mooncake":
        # Mooncake does not support `monitored_barrier`
        if not is_ep_joiner:
            dist.barrier(group=get_parallel().tp_group.cpu_group)
    else:
        # Handle the case where some ranks do not finish loading.
        try:
            dist.monitored_barrier(
                group=get_parallel().tp_group.cpu_group,
                timeout=datetime.timedelta(seconds=UNBALANCED_MODEL_LOADING_TIMEOUT_S),
                wait_all_ranks=True,
            )
        except RuntimeError:
            raise ValueError(
                f"TP rank {tp_rank} could finish the model loading, but there are other ranks that didn't finish loading. It is likely due to unexpected failures (e.g., OOM) or a slow node."
            ) from None
        if get_model().weight_cache_mode != "off":
            # A rank that hit the weight cache dispatches by its daemon's
            # expert map, one that fell back to disk by its own. The TP group
            # holds every rank this one exchanges tokens with by expert slot
            # (the MoE EP and TP groups are inside it; pipeline stages hold
            # other layers), and its ranks have just passed the barrier above.
            from sglang.srt.weight_cache.expert_map import agree_on_expert_map

            agree_on_expert_map(get_parallel().tp_group)
