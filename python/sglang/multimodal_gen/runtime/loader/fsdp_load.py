# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

# Adapted from torchtune
# Copyright 2024 The TorchTune Authors.
# Copyright 2025 The sglang-diffusion Authors.

import contextlib
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Iterable
from dataclasses import replace
from functools import partial
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.tensor as dist_tensor
from torch import nn
from torch.distributed import DeviceMesh, init_device_mesh
from torch.distributed._tensor import distribute_tensor
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    fully_shard,
    register_fsdp_forward_method,
)
from torch.nn.modules.module import _IncompatibleKeys

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.fsdp import is_module_list_entry_in
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_dp_world_size,
    get_fsdp_device_mesh,
    get_pp_group,
    get_tp_group,
    get_tp_world_size,
    get_world_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.pipeline import (
    owned_by_other_stage,
    prune_pipeline_stage,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    MergedReplicatedLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
    pack_rows_into_one_buffer,
)
from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
    attach_bitsandbytes_4bit_quant_states,
    build_bitsandbytes_4bit_quant_states,
    split_bitsandbytes_4bit_state,
)
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader.checkpoints import (
    rank_local as rank_local_checkpoint,
)
from sglang.multimodal_gen.runtime.loader.host_spill import (
    HostSpill,
    should_spill_transformed_weights,
)
from sglang.multimodal_gen.runtime.loader.quantization import (
    iter_post_load_modules,
    process_model_weights_after_loading,
    process_single_module_weights_after_loading,
)
from sglang.multimodal_gen.runtime.loader.replicated_weight_copy import (
    replicated_copy_to_device,
    uses_replicated_copy,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    finalize_loaded_model,
    get_param_names_mapping,
    hf_to_custom_state_dict,
    initialize_model,
    iter_hf_to_custom_state_dict,
)
from sglang.multimodal_gen.runtime.loader.weight_destinations import ReadInPlace
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weight_preprocessing import (
    Rehearsal,
    rehearse_preprocessing,
)
from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    ALLOCATE_AHEAD_BYTES,
    FileRange,
    checkpoint_metadata_check,
    filling_page_cache,
    plan_stream,
    read_safetensors_header,
    reason_for_default_reader,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import set_mixed_precision_policy

logger = init_logger(__name__)

_DTYPE_MISMATCH_EXAMPLE_LIMIT = 3
# A load returns unused GPU memory in steps of this size.
_UNUSED_BYTES = 1 << 30


def _is_bitsandbytes_quant_config(quant_config: Any | None) -> bool:
    if quant_config is None:
        return False
    return quant_config.get_name() == "bitsandbytes"


def _format_dtype_mismatch_summary(
    mismatch_counts: Counter[tuple[torch.dtype, torch.dtype]],
    mismatch_examples: dict[tuple[torch.dtype, torch.dtype], list[str]],
) -> str:
    parts: list[str] = []
    for (checkpoint_dtype, target_dtype), count in mismatch_counts.items():
        examples = mismatch_examples[(checkpoint_dtype, target_dtype)]
        part = f"{checkpoint_dtype}->{target_dtype} x{count}"
        if examples:
            part += f" (e.g. {', '.join(examples)})"
        parts.append(part)
    return "; ".join(parts)


def _make_param_like(
    actual_param: torch.nn.Parameter, tensor: torch.Tensor
) -> torch.nn.Parameter:
    cls = actual_param.__class__
    # nn.Parameter defaults to requires_grad=True, which is illegal for non-floating/complex dtypes (e.g., int8/FP8
    # quantized weights).
    try:
        new_param = cls.__new__(cls, tensor, requires_grad=False)
    except TypeError:
        try:
            new_param = cls.__new__(cls, tensor)
        except TypeError:
            new_param = nn.Parameter(tensor, requires_grad=False)
    new_param.__dict__.update(actual_param.__dict__)
    new_param.requires_grad = False
    return new_param


def _can_assign_tensor_without_copy(
    actual_param: torch.nn.Parameter,
    full_tensor: torch.Tensor,
    target_param: torch.Tensor,
) -> bool:
    weight_loader = actual_param.__dict__.get("weight_loader")
    if not isinstance(weight_loader, MethodType):
        return False
    # subclasses may transform weights even when shapes and dtypes match
    if weight_loader.__func__ not in (
        ReplicatedLinear.weight_loader,
        MergedReplicatedLinear.weight_loader,
        ColumnParallelLinear.weight_loader,
        MergedColumnParallelLinear.weight_loader,
        QKVParallelLinear.weight_loader,
        RowParallelLinear.weight_loader,
        VocabParallelEmbedding.weight_loader,
    ):
        return False

    owner = weight_loader.__self__
    if not isinstance(
        owner,
        (
            ReplicatedLinear,
            ColumnParallelLinear,
            RowParallelLinear,
            VocabParallelEmbedding,
        ),
    ):
        return False
    if not isinstance(
        owner.quant_method, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
    ):
        return False
    # Rows that pad the vocabulary are not in the checkpoint.
    if (
        isinstance(owner, VocabParallelEmbedding)
        and owner.org_vocab_size != owner.num_embeddings_padded
    ):
        return False
    if not isinstance(owner, ReplicatedLinear) and owner.tp_size != 1:
        return False
    if type(actual_param) is not nn.Parameter:
        return False
    if any(
        actual_param.__dict__.get(attribute, False)
        for attribute in (
            "is_metadata",
            "is_sharded_weight",
            "needs_scalar_to_array",
        )
    ):
        return False
    return (
        full_tensor.shape == target_param.shape
        and full_tensor.dtype == target_param.dtype
        and full_tensor.layout == target_param.layout
        and full_tensor.stride() == target_param.stride()
    )


def _make_class_name_shard_condition(class_names: set[str]):
    def shard_condition(n: str, m: nn.Module) -> bool:
        return type(m).__name__ in class_names

    return shard_condition


def _is_common_numbered_block(n: str, m: nn.Module) -> bool:
    return is_module_list_entry_in(
        n,
        (
            "blocks",
            "layers",
            "double_blocks",
            "single_blocks",
            "refiner_blocks",
            "noise_refiner",
            "context_refiner",
            "transformer_blocks",
            "single_transformer_blocks",
        ),
    )


def _resolve_fsdp_shard_conditions(
    model: torch.nn.Module,
    fsdp_shard_conditions: list[Callable[[str, nn.Module], bool]] | None,
) -> tuple[list[Callable[[str, nn.Module], bool]], str]:
    if fsdp_shard_conditions:
        return fsdp_shard_conditions, "explicit"

    block_class_names = set(getattr(model, "_repeated_blocks", []) or [])
    block_class_names.update(getattr(model, "_no_split_modules", []) or [])
    if block_class_names:
        return [_make_class_name_shard_condition(block_class_names)], "block-class"

    return [_is_common_numbered_block], "common-numbered-block"


def _maybe_dequantize_fp8(
    full_tensor: torch.Tensor,
    target_dtype: torch.dtype,
    target_param_name: str,
    param_sd: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Auto-dequantize an FP8 checkpoint weight when the model parameter expects a higher-precision type.

    Some modules (e.g. AdaLayerNormZero) don't accept quant_config, so their
    parameters remain in higher precision even when the checkpoint stores FP8
    weights.  In that case we multiply by the per-tensor weight_scale to
    recover the original unquantized value.
    """
    if not (
        full_tensor.dtype == torch.float8_e4m3fn and target_dtype != torch.float8_e4m3fn
    ):
        return full_tensor

    scale_key = target_param_name.rsplit(".", 1)[0] + ".weight_scale"
    scale_tensor = param_sd.get(scale_key)
    if scale_tensor is not None:
        if (
            scale_tensor.dtype == torch.uint8
            and full_tensor.ndim == scale_tensor.ndim
            and full_tensor.shape[:1] == scale_tensor.shape[:1]
            and full_tensor.shape[-1] == scale_tensor.shape[-1] * 32
        ):
            scale = torch.exp2(scale_tensor.float() - 127.0)
            blocked_shape = (*full_tensor.shape[:-1], scale_tensor.shape[-1], 32)
            full_tensor = (
                full_tensor.float().reshape(blocked_shape) * scale.unsqueeze(-1)
            ).reshape(full_tensor.shape)
        else:
            full_tensor = full_tensor.to(torch.float32) * scale_tensor.float()

        logger.debug(
            "Auto-dequantized FP8 weight %s using %s",
            target_param_name,
            scale_key,
        )
    return full_tensor


def _cast_device_tensor_as_read(
    meta_sd: dict[str, torch.Tensor],
) -> Callable[[str, torch.Tensor], torch.Tensor]:
    """Cast a checkpoint tensor that was read onto a device to its parameter's dtype.

    The checkpoint is collected in full before it is assigned. One stored wider
    than the model runs (fp32 on disk, bf16 parameters) would stay on the device
    in the file dtype until every cast copy exists: file size plus model size at
    the peak. Cast here, each source tensor is released as the next one is read.
    Host tensors keep their file mapping and are cast when they are moved.
    """

    def cast(target_param_name: str, tensor: torch.Tensor) -> torch.Tensor:
        target = meta_sd.get(target_param_name)
        if (
            target is None
            or tensor.device.type == "cpu"
            or tensor.dtype == target.dtype
            or tensor.dtype in rank_local_checkpoint.QUANTIZED_DTYPES
            or target.dtype in rank_local_checkpoint.QUANTIZED_DTYPES
            or not (tensor.dtype.is_floating_point and target.dtype.is_floating_point)
        ):
            return tensor
        return tensor.to(target.dtype)

    return cast


def _pack_device_tensors_as_read(
    meta_sd: dict[str, torch.Tensor],
) -> Callable[[str, torch.Tensor], torch.Tensor]:
    # Casts each tensor, and packs those that share a buffer in meta_sd once the last
    # of them is read. The weights read next take the memory that this frees. After
    # the load nothing takes it, and the gaps are too small for the next buffer.
    cast = _cast_device_tensor_as_read(meta_sd)
    read: dict[tuple, dict[int, torch.Tensor]] = defaultdict(dict)

    def cast_and_pack(target_param_name: str, tensor: torch.Tensor) -> torch.Tensor:
        tensor = cast(target_param_name, tensor)
        target = meta_sd.get(target_param_name)
        if (
            target is None
            or tensor.device.type == "cpu"
            or tensor.dtype != target.dtype
            or tensor.shape != target.shape
            or not target.shape
            or target.nbytes >= target.untyped_storage().nbytes()
        ):
            return tensor
        # The reader yields views, and the base of a view keeps the old memory.
        tensor = tensor.detach()
        buffer = target.untyped_storage()
        parts = read[buffer._cdata, target.dtype, target.shape[1:]]
        parts[target.storage_offset()] = tensor
        if sum(part.nbytes for part in parts.values()) == buffer.nbytes():
            # A rank that failed here would leave the others waiting for it in the
            # reader. post_load_weights packs what is still apart.
            with contextlib.suppress(torch.OutOfMemoryError):
                pack_rows_into_one_buffer([parts[offset] for offset in sorted(parts)])
        return tensor

    return cast_and_pack


def _move_to_device_preserving_meta(model: nn.Module, device: torch.device) -> None:
    # Buffers absent from the checkpoint (e.g. cosmos3's RoPE inv_freq) are
    # still on the meta device here and .to() cannot copy out of meta; leave
    # them for the model's post_load_weights() to rebuild on the real device.
    model._apply(lambda t: t if t.is_meta else t.to(device))


def build_fsdp_device_mesh(
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
) -> DeviceMesh:
    """Build an FSDP/HSDP mesh scoped to same-(dp, pp, tp) ranks when TP/DP/PP > 1."""
    if model_parallel_is_initialized() and (
        get_tp_world_size() > 1
        or get_dp_world_size() > 1
        or get_pp_group().world_size > 1
    ):
        return get_fsdp_device_mesh(
            hsdp_replicate_dim=hsdp_replicate_dim,
            hsdp_shard_dim=hsdp_shard_dim,
            device_type=current_platform.device_type,
        )
    return init_device_mesh(
        current_platform.device_type,
        # (Replicate(), Shard(dim=0))
        mesh_shape=(hsdp_replicate_dim, hsdp_shard_dim),
        mesh_dim_names=("replicate", "shard"),
    )


def register_fsdp_entrypoints(model: torch.nn.Module) -> None:
    """Let FSDP2 unshard around forward passes that bypass ``__call__``.

    FSDP2 only unshards around the wrapped module's own ``forward``. Parameters
    the shard conditions did not match stay in the catch-all root group, whose
    hook therefore never fires for a model driven through a custom method, and
    the first op mixing them with a plain tensor fails. Models declare those
    entry points in ``_fsdp_forward_methods``, which every model loaded through
    FSDP must define; ``BaseDiT`` and ``TextEncoder`` default it to ``()``.
    """
    for name in model._fsdp_forward_methods:
        register_fsdp_forward_method(model, name)


def _checkpoint_target_dtype(
    model: nn.Module,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]],
    rehearsal: Rehearsal | None,
) -> Callable[[str], torch.dtype | None]:
    dtypes = {name: tensor.dtype for name, tensor in model.state_dict().items()}

    def target_dtype(name: str) -> torch.dtype | None:
        if rehearsal is not None:
            if name not in rehearsal.passed_on:
                return None
            name = rehearsal.passed_on[name]
        return dtypes.get(param_names_mapping(name)[0])

    return target_dtype


def _loaded_keys_filter(
    model: nn.Module,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]],
    key_filter: Callable[[str], bool] | None,
) -> Callable[[str], bool]:
    model_names = model.state_dict().keys()

    def is_loaded(name: str) -> bool:
        if key_filter is not None and not key_filter(name):
            return False
        if name in model_names:
            return True
        # A name that is unknown to the mapping stays, since a preprocessor may rename
        # it and the load reports it otherwise.
        target_name = param_names_mapping(name)[0]
        return bool(target_name) and not owned_by_other_stage(model, target_name)

    return is_loaded


def _bytes_to_load(model: nn.Module) -> int:
    return sum(
        tensor.nbytes
        for tensor in (*model.parameters(), *model.buffers())
        if tensor.is_meta
    )


def _returning_unused_memory(
    weights: Iterable[tuple[str, torch.Tensor]], model_bytes: int, device: torch.device
) -> Generator[tuple[str, torch.Tensor], None, None]:
    # A merged weight does not fit into the memory of its parts, which the allocator
    # keeps. The load returns it once it holds more than the model takes.
    limit = torch.cuda.memory_reserved(device) + model_bytes
    passed_bytes = 0
    for name, tensor in weights:
        passed_bytes += tensor.nbytes
        yield name, tensor
        del tensor
        if passed_bytes < _UNUSED_BYTES:
            continue
        passed_bytes = 0
        reserved = torch.cuda.memory_reserved(device)
        unused = reserved - torch.cuda.memory_allocated(device)
        if reserved > limit and unused > _UNUSED_BYTES:
            torch.cuda.empty_cache()


def _reason_for_default_reader(
    model: nn.Module,
    files: list[str],
    key_filter: Callable[[str], bool] | None,
    target_dtype: Callable[[str], torch.dtype | None] | None,
    device: torch.device,
    group: dist.ProcessGroup | None,
    is_quantized: bool = False,
    rehearsal: Rehearsal | None = None,
) -> str | None:
    ranks = dist.get_world_size(group) if group is not None else 1
    model_bytes = _bytes_to_load(model)

    def ranges_to_read() -> list[FileRange]:
        headers = [read_safetensors_header(path) for path in sorted(files)]
        return plan_stream(headers, key_filter, target_dtype)[1]

    # The first operation of a group creates its communicator, which takes as long as
    # several GB from an NVMe disk.
    with (
        (
            filling_page_cache(sorted(files), ranges_to_read, group)
            if group is not None
            else contextlib.nullcontext()
        ),
        checkpoint_metadata_check(device, group),
    ):
        reason = reason_for_default_reader(
            files,
            key_filter=key_filter,
            target_dtype=target_dtype,
            ranks=ranks,
            model_bytes=model_bytes + (rehearsal.freed_bytes if rehearsal else 0),
            is_quantized=is_quantized,
        )
    if (
        reason is None
        and rehearsal is not None
        and rehearsal.changed
        and rehearsal.peak_bytes + ALLOCATE_AHEAD_BYTES > model_bytes
    ):
        return "its preprocessing takes more memory than the model"
    return reason


def _host_copy_bytes(
    model: nn.Module,
    files: list[str],
    key_filter: Callable[[str], bool],
    param_names_mapping: Callable[[str], tuple[str, Any, Any]],
    rehearsal: Rehearsal | None,
) -> int:
    # The default reader merges and computes weights in host memory, on every rank. All
    # the results exist once the last file has been read.
    targets = model.state_dict().keys()
    copies: dict[Any, int] = {}
    if rehearsal is None:
        weights = [
            (name, entry["data_offsets"][1] - entry["data_offsets"][0])
            for path in files
            for name, entry in read_safetensors_header(path)[1].items()
            if key_filter(name)
        ]
    else:
        weights = [
            (rehearsal.passed_on[name], tensor.nbytes)
            for name, tensor in rehearsal.tensors
            if name in rehearsal.passed_on
        ]
        for name, (storage, size) in rehearsal.computed.items():
            if param_names_mapping(name)[0] in targets:
                copies[storage] = size
    for name, size in weights:
        target, merge_index, _ = param_names_mapping(name)
        if merge_index is not None and target in targets:
            copies[target, merge_index] = size
    return sum(copies.values())


def _read_tp_shards(
    model: nn.Module,
    files: list[str],
    key_filter: Callable[[str], bool] | None,
    preprocess: Callable[..., Iterable[tuple[str, torch.Tensor]]] | None,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]],
    param_dtype: torch.dtype,
    device: torch.device,
    group: dist.ProcessGroup | None,
) -> (
    tuple[
        dict[str, rank_local_checkpoint.LocalTPShard],
        dict[str, tuple[str, Any, Any]],
    ]
    | None
):
    # The model's own preprocessing and weight loaders decide which parts of the weights
    # this rank reads. None if it, or another rank of the group, needs the default reader.
    meta_sd = model.state_dict()
    param_dict = dict(model.named_parameters())
    shards: dict[str, torch.Tensor] = {}
    source_names: dict[str, tuple[str, Any, Any]] = {}

    def load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        full_sd, new_source_names = hf_to_custom_state_dict(
            weights if preprocess is None else preprocess(weights),
            param_names_mapping,
            valid_target_names=set(meta_sd),
        )
        source_names.update(new_source_names)
        for name, full_tensor in full_sd.items():
            if name not in shards:
                shards[name] = torch.empty_like(meta_sd[name], device=device)
            param = rank_local_checkpoint.get_param_for_weight_loading(
                model, param_dict, name
            )
            weight_loader = (
                None if param is None else param.__dict__.get("weight_loader")
            )
            if weight_loader is not None:
                target = _make_param_like(param, shards[name])
                weight_loader(target, full_tensor)
                shards[name] = target.data
            elif full_tensor.shape == shards[name].shape:
                shards[name].copy_(full_tensor)
            else:
                raise ValueError(f"{name} has shape {tuple(full_tensor.shape)}")

    in_place = ReadInPlace(group or get_tp_group().device_group)
    load = in_place.read(
        load_weights, files, key_filter or (lambda name: True), param_dtype
    )
    can_read = torch.tensor(int(bool(load.parts)))
    if group is not None:
        # The ranks of the group run the default reader together.
        dist.all_reduce(
            can_read, op=dist.ReduceOp.MIN, group=get_world_group().cpu_group
        )
    if not can_read.item():
        return None
    with in_place, torch.no_grad():
        load_weights(
            load.weights(
                lambda names: safetensors_weights_iterator(files, key_filter=names)
            )
        )
    return (
        {
            name: rank_local_checkpoint.LocalTPShard(shard)
            for name, shard in shards.items()
        },
        source_names,
    )


# TODO(PY): add compile option
def maybe_load_fsdp_model(
    model_cls: type[nn.Module],
    init_params: dict[str, Any],
    weight_dir_list: list[str],
    device: torch.device,
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    component_starts_on_cpu: bool = False,
    fsdp_inference: bool = False,
    output_dtype: torch.dtype | None = None,
    pin_cpu_memory: bool = True,
    strict: bool = True,
    weight_load_plan: WeightLoadPlan | None = None,
    checkpoint_key_filter: Callable[[str], bool] | None = None,
    weights_iterator: Generator[tuple[str, torch.Tensor], None, None] | None = None,
    replicated_group: dist.ProcessGroup | None = None,
) -> torch.nn.Module:
    """Load a model with optional FSDP (Fully Sharded Data Parallel) support.

    ``model_cls`` must declare ``_fsdp_forward_methods``, the entry points FSDP2
    has to unshard around (empty when the model is driven through ``__call__``).

    Args:
        param_dtype: Data type for model parameters, also used for:
            - Model initialization context (set_default_torch_dtype)
            - FSDP mixed precision policy unless the model preserves mixed
              original parameter dtypes
            - Weight loading and casting
        reduce_dtype: Data type for gradient reduction in FSDP mixed precision.
        component_starts_on_cpu: Load a non-FSDP component onto CPU initially.
            Runtime residency strategies move it to the compute device before use.
        strict: If True, enforce strict state dict loading (all keys must match).
        weight_load_plan: Optional checkpoint/postprocess device plan for this load.
        weights_iterator: Optional pre-built ``(name, tensor)`` source, used
            instead of reading ``weight_dir_list`` as safetensors. Set by callers
            whose checkpoint is not safetensors at all, such as GGUF.
        replicated_group: Device group whose ranks all load this same model at
            the same time (see ``load_model_from_full_model_state_dict``);
            ignored under FSDP.
    """
    # NOTE(will): cast_forward_inputs=True shouldn't be needed as we are
    # manually casting the inputs to the model

    # 1. prepare for loading
    default_torch_dtype = param_dtype if param_dtype else torch.bfloat16
    # Some native models deliberately mix FP32 projections with lower-precision
    # blocks.  FSDP must all-gather those parameters in their original dtypes;
    # the thread-local compute dtype below remains the requested default.
    fsdp_param_dtype = (
        None
        if fsdp_inference and getattr(model_cls, "_fsdp_mixed_dtype_params", False)
        else default_torch_dtype
    )
    mp_policy = MixedPrecisionPolicy(
        param_dtype=fsdp_param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        cast_forward_inputs=False,
    )

    set_mixed_precision_policy(
        param_dtype=default_torch_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        mp_policy=mp_policy,
    )

    model = initialize_model(
        model_cls, init_params, default_torch_dtype, torch.device("meta")
    )
    if getattr(model, "_pp_layers", None) is not None:
        prune_pipeline_stage(model)

    # Check if we should use FSDP
    use_fsdp = fsdp_inference

    # Disable FSDP for MPS as it's not compatible
    if current_platform.is_mps():
        use_fsdp = False
        logger.info("Disabling FSDP for MPS platform as it's not compatible")

    weight_load_plan = weight_load_plan or WeightLoadPlan(checkpoint_load_device=device)
    stream_online_quant_device = (
        None if use_fsdp else weight_load_plan.stream_online_quant_device
    )
    keep_checkpoint_mapping = bool(
        current_platform.is_mps()
        and weight_load_plan.mps_layerwise_cpu_staging
        and weight_load_plan.checkpoint_load_device.type == "cpu"
    )
    if keep_checkpoint_mapping:
        # layerwise offload replaces block parameters with placeholders after
        # load, so compatible checkpoint tensors stay file-backed on CPU
        model._keep_checkpoint_mapping = True
    host_spill = None
    if (
        weight_dir_list
        and weights_iterator is None
        and weight_load_plan.checkpoint_load_device.type == "cpu"
        and should_spill_transformed_weights(weight_dir_list)
    ):
        # Compatible tensors stay on the checkpoint mapping; the fused and
        # reordered ones are materialized. Their anonymous copies are never
        # reclaimable (10.4 GiB for the H3 DiT's fused q/k/v): on a shared
        # pool, or on a discrete host too small for the whole checkpoint,
        # they are materialized into file mappings instead.
        host_spill = HostSpill.for_checkpoint(weight_dir_list)
    defer_cpu_placement = bool(
        component_starts_on_cpu
        and weight_load_plan.defer_cpu_placement
        and not use_fsdp
    )
    load_on_cpu = bool(component_starts_on_cpu and not defer_cpu_placement)
    weight_postprocess_device = weight_load_plan.weight_postprocess_device
    if use_fsdp and weight_postprocess_device is not None:
        logger.warning("Ignoring weight postprocess device override for FSDP loading.")
        weight_postprocess_device = None

    if use_fsdp:
        model._pre_fsdp_weight_loader_params = {
            n: p
            for n, p in model.named_parameters()
            if getattr(p, "weight_loader", None)
        }
        device_mesh = build_fsdp_device_mesh(hsdp_replicate_dim, hsdp_shard_dim)
        shard_model(
            model,
            cpu_offload=False,
            reshard_after_forward=True,
            mp_policy=mp_policy,
            mesh=device_mesh,
            fsdp_shard_conditions=getattr(model, "_fsdp_shard_conditions", None),
            pin_cpu_memory=pin_cpu_memory,
        )
        register_fsdp_entrypoints(model)

    param_names_mapping_fn = get_param_names_mapping(
        model.param_names_mapping, valid_target_names=set(model.state_dict())
    )

    # 2. load model from disk
    preprocess_loaded_state_dict = getattr(model, "preprocess_loaded_state_dict", None)
    is_bnb_quantized = _is_bitsandbytes_quant_config(init_params.get("quant_config"))
    target_dtype = None
    # FSDP keeps a slice of each tensor, and a quantized model gets smaller.
    reads_in_parallel = bool(
        envs.SGLANG_DIFFUSION_PARALLEL_SAFETENSORS
        and not use_fsdp
        and init_params.get("quant_config") is None
    )
    loaded_keys_filter = _loaded_keys_filter(
        model, param_names_mapping_fn, checkpoint_key_filter
    )
    preconverted_state_dict = None
    if weight_load_plan.may_read_in_parallel and get_tp_world_size() > 1:
        if (
            weights_iterator is None
            and init_params.get("quant_config") is None
            and not rank_local_checkpoint.has_quantized_weights(model, weight_dir_list)
        ):
            preconverted_state_dict = _read_tp_shards(
                model,
                weight_dir_list,
                loaded_keys_filter,
                preprocess_loaded_state_dict,
                param_names_mapping_fn,
                default_torch_dtype,
                weight_load_plan.checkpoint_load_device,
                replicated_group,
            )
        weight_load_plan = replace(weight_load_plan, may_read_in_parallel=False)
    rehearsal = None
    # The other readers of a direct load use neither the plan nor the dtypes.
    if weights_iterator is None and (
        weight_load_plan.may_read_in_parallel
        or (
            weight_load_plan.load_full_state_dict_on_device
            and envs.SGLANG_DIFFUSION_PARALLEL_SAFETENSORS
        )
    ):
        if preprocess_loaded_state_dict is not None:
            rehearsal = rehearse_preprocessing(
                preprocess_loaded_state_dict, weight_dir_list, loaded_keys_filter
            )
            if rehearsal is not None:
                loaded_keys_filter = rehearsal.is_needed
        # A preprocessor or bitsandbytes reads the values in the file dtype.
        if not is_bnb_quantized and (
            preprocess_loaded_state_dict is None or rehearsal is not None
        ):
            target_dtype = _checkpoint_target_dtype(
                model, param_names_mapping_fn, rehearsal
            )
    if weight_load_plan.may_read_in_parallel and weights_iterator is None:
        reason = _reason_for_default_reader(
            model,
            weight_dir_list,
            loaded_keys_filter,
            target_dtype,
            weight_load_plan.checkpoint_load_device,
            replicated_group,
            init_params.get("quant_config") is not None,
            rehearsal,
        )
        if (
            reason is None
            and preprocess_loaded_state_dict is not None
            and rehearsal is None
        ):
            reason = "its preprocessing needs more than the shapes of the weights"
        if reason is None:
            reads_in_parallel = True
            with checkpoint_metadata_check(
                weight_load_plan.checkpoint_load_device, replicated_group
            ):
                host_copy_bytes = _host_copy_bytes(
                    model,
                    weight_dir_list,
                    loaded_keys_filter,
                    param_names_mapping_fn,
                    rehearsal,
                )
            weight_load_plan = weight_load_plan.reading_in_parallel(host_copy_bytes)
        else:
            logger.info(
                "Reading %s through host memory: %s", model_cls.__name__, reason
            )
    bnb_quant_states = None
    if (
        not weight_load_plan.load_full_state_dict_on_device
        and use_fsdp
        and weight_dir_list
        and weights_iterator is None
        and preprocess_loaded_state_dict is None
        and checkpoint_key_filter is None
        and not is_bnb_quantized
    ):
        preconverted_state_dict = (
            rank_local_checkpoint.try_load_rank_local_fsdp_state_dict(
                model,
                weight_dir_list,
                param_names_mapping_fn,
            )
        )
    elif (
        preconverted_state_dict is None
        and not weight_load_plan.load_full_state_dict_on_device
        and not use_fsdp
        and weight_dir_list
        and weights_iterator is None
        and preprocess_loaded_state_dict is None
        and checkpoint_key_filter is None
        and not is_bnb_quantized
        and stream_online_quant_device is None
    ):
        preconverted_state_dict = (
            rank_local_checkpoint.try_load_rank_local_tp_state_dict(
                model,
                weight_dir_list,
                param_names_mapping_fn,
            )
        )

    if preconverted_state_dict is None:
        if weights_iterator is not None:
            weight_iterator = weights_iterator
        elif weight_load_plan.load_full_state_dict_on_device:
            if reads_in_parallel:
                if isinstance(model, BaseDiT) and not init_params.get("quant_config"):
                    model.pack_weights()
            read = partial(
                safetensors_weights_iterator,
                weight_dir_list,
                weight_load_plan=weight_load_plan,
                load_group=None if use_fsdp else replicated_group,
                target_dtype=target_dtype,
            )
            if reads_in_parallel and rehearsal is not None:
                weight_iterator = rehearsal.perform(
                    preprocess_loaded_state_dict,
                    lambda key_filter: read(key_filter=key_filter),
                )
                preprocess_loaded_state_dict = None
            else:
                weight_iterator = read(
                    key_filter=(
                        loaded_keys_filter
                        if reads_in_parallel
                        else checkpoint_key_filter
                    )
                )
        else:
            weight_iterator = safetensors_weights_iterator(
                weight_dir_list,
                key_filter=checkpoint_key_filter,
            )
        if preprocess_loaded_state_dict is not None:
            weight_iterator = preprocess_loaded_state_dict(weight_iterator)
        if reads_in_parallel and weight_load_plan.load_full_state_dict_on_device:
            weight_iterator = _returning_unused_memory(
                weight_iterator,
                _bytes_to_load(model),
                weight_load_plan.checkpoint_load_device,
            )
        if is_bnb_quantized:
            normal_weights, raw_quant_state = split_bitsandbytes_4bit_state(
                weight_iterator
            )
            bnb_quant_states = build_bitsandbytes_4bit_quant_states(
                [name for name, _ in normal_weights],
                raw_quant_state,
                device,
                param_names_mapping_fn,
            )
            weight_iterator = iter(normal_weights)
    else:
        weight_iterator = iter(())

    processed_module_ids: set[int] = set()
    load_model_from_full_model_state_dict(
        model,
        weight_iterator,
        weight_load_plan.checkpoint_load_device,
        param_dtype,
        strict=strict,
        cpu_offload=load_on_cpu,
        param_names_mapping=param_names_mapping_fn,
        keep_checkpoint_mapping=keep_checkpoint_mapping,
        allow_device_tensor_assignment=(
            weight_load_plan.load_full_state_dict_on_device
        ),
        preconverted_state_dict=preconverted_state_dict,
        host_spill=host_spill,
        replicated_group=None if use_fsdp else replicated_group,
        stream_online_quant_device=stream_online_quant_device,
        processed_module_ids=processed_module_ids,
    )
    if host_spill is not None:
        host_spill.log_summary(type(model).__name__)
    if bnb_quant_states:
        attach_bitsandbytes_4bit_quant_states(
            dict(model.named_parameters()), bnb_quant_states
        )

    # 3. postprocessing
    if weight_postprocess_device is not None:
        # move to device to perform postprocessing
        _move_to_device_preserving_meta(model, weight_postprocess_device)

    postprocess_device = (
        None if use_fsdp else weight_load_plan.layerwise_postprocess_device
    )
    if stream_online_quant_device is not None and postprocess_device is None:
        postprocess_device = _stage_device(
            weight_load_plan.checkpoint_load_device, stream_online_quant_device
        )
    if processed_module_ids:
        process_model_weights_after_loading(
            model, postprocess_device, skip_module_ids=processed_module_ids
        )
    else:
        process_model_weights_after_loading(model, postprocess_device)
    model.post_load_weights()

    finalize_loaded_model(model)

    # 4. deferred cpu offload
    if defer_cpu_placement:
        model.to("cpu")

    return model


def shard_model(
    model,
    *,
    cpu_offload: bool,
    reshard_after_forward: bool = True,
    mp_policy: MixedPrecisionPolicy | None = MixedPrecisionPolicy(),  # noqa
    mesh: DeviceMesh | None = None,
    fsdp_shard_conditions: list[Callable[[str, nn.Module], bool]] | None = None,
    pin_cpu_memory: bool = True,
) -> None:
    """
    Utility to shard a model with FSDP using the PyTorch Distributed fully_shard API.

    This method will over the model's named modules from the bottom-up and apply shard modules
    based on whether they meet any of the criteria from shard_conditions.

    Args:
        model (TransformerDecoder): Model to shard with FSDP.
        cpu_offload (bool): If set to True, FSDP will offload parameters, gradients, and optimizer
            states to CPU.
        reshard_after_forward (bool): Whether to reshard parameters and buffers after
            the forward pass. Setting this to True corresponds to the FULL_SHARD sharding strategy
            from FSDP1, while setting it to False corresponds to the SHARD_GRAD_OP sharding strategy.
        mesh (Optional[DeviceMesh]): Device mesh to use for FSDP sharding under multiple parallelism.
            Default to None.
        fsdp_shard_conditions (List[Callable[[str, nn.Module], bool]]): A list of functions to determine
            which modules to shard with FSDP.
        pin_cpu_memory (bool): If set to True, FSDP will pin the CPU memory of the offloaded parameters.

    """
    fsdp_shard_conditions, condition_source = _resolve_fsdp_shard_conditions(
        model, fsdp_shard_conditions
    )
    if condition_source != "explicit":
        logger.warning(
            "Using %s FSDP shard condition fallback for %s",
            condition_source,
            type(model).__name__,
        )

    fsdp_kwargs = {
        "reshard_after_forward": reshard_after_forward,
        "mesh": mesh,
        "mp_policy": mp_policy,
    }
    if cpu_offload:
        fsdp_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=pin_cpu_memory)

    # iterating in reverse to start with
    # lowest-level modules first
    num_layers_sharded = 0
    # TODO(will): don't reshard after forward for the last layer to save on the
    # all-gather that will immediately happen Shard the model with FSDP,
    for n, m in reversed(list(model.named_modules())):
        if any([shard_condition(n, m) for shard_condition in fsdp_shard_conditions]):  # type: ignore
            fully_shard(m, **fsdp_kwargs)
            num_layers_sharded += 1

    if num_layers_sharded == 0:
        raise ValueError(
            f"No layer modules were sharded in {type(model).__name__}. "
            f"FSDP shard condition source: {condition_source}."
        )

    # Finally shard the entire model to account for any stragglers
    fully_shard(model, **fsdp_kwargs)
    logger.info(
        "Applied FSDP to %d submodules in %s using %s shard conditions",
        num_layers_sharded,
        type(model).__name__,
        condition_source,
    )


def _stage_device(source: torch.device, target: torch.device) -> torch.device | None:
    return target if source.type == "cpu" and target.type != "cpu" else None


class _StreamingLoad:
    """Track checkpoint paths separately from the physical slots shared by aliases."""

    def __init__(
        self,
        model: nn.Module,
        meta_sd: dict[str, torch.Tensor],
        stage_device: torch.device | None,
        processed: set[int] | None,
    ) -> None:
        self.stage_device = stage_device
        self.processed = processed if processed is not None else set()
        self.slots: dict[str, tuple[nn.Module, str, int]] = {}
        self.winners: dict[tuple[int, str], int] = {}
        self.quantized: set[str] = set()
        self.pending: dict[int, set[str]] = defaultdict(set)
        quantized_ids = {
            id(m) for m, plain in iter_post_load_modules(model) if not plain
        }
        for path, owner in model.named_modules(remove_duplicate=False):
            for name, value in (*owner._parameters.items(), *owner._buffers.items()):
                key = f"{path}.{name}" if path else name
                if value is None or key not in meta_sd:
                    continue
                self.slots[key] = (owner, name, len(self.slots))
                if id(owner) in quantized_ids and name in owner._parameters:
                    self.quantized.add(key)
                    self.pending[id(owner)].add(key)

    def loaded(self, key: str) -> bool:
        owner, name, _ = self.slots[key]
        return (id(owner), name) in self.winners

    def assign(
        self, key: str, tensor: torch.Tensor, param: nn.Parameter | None
    ) -> None:
        owner, name, priority = self.slots[key]
        slot = (id(owner), name)
        # Match load_state_dict registration order even for reversed shards.
        if priority > self.winners.get(slot, -1):
            self.winners[slot] = priority
            if name in owner._buffers:
                owner._buffers[name] = tensor.detach()
            else:
                assert param is not None
                owner._parameters[name] = _make_param_like(param, tensor)

    def quantize_if_ready(self, key: str) -> None:
        if key in self.quantized:
            owner = self.slots[key][0]
            pending = self.pending[id(owner)]
            pending.remove(key)
            if not pending and id(owner) not in self.processed:
                process_single_module_weights_after_loading(owner, self.stage_device)
                self.processed.add(id(owner))


def load_model_from_full_model_state_dict(
    model: FSDPModule | torch.nn.Module,
    full_sd_iterator: Generator[tuple[str, torch.Tensor], None, None],
    checkpoint_load_device: torch.device,
    param_dtype: torch.dtype | None,
    strict: bool = False,
    cpu_offload: bool = False,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None = None,
    keep_checkpoint_mapping: bool = False,
    preconverted_state_dict: (
        tuple[
            dict[
                str,
                torch.Tensor
                | rank_local_checkpoint.LocalFSDPShard
                | rank_local_checkpoint.LocalTPShard,
            ],
            dict[str, tuple[str, Any, Any]],
        ]
        | None
    ) = None,
    allow_device_tensor_assignment: bool = False,
    host_spill: HostSpill | None = None,
    replicated_group: dist.ProcessGroup | None = None,
    stream_online_quant_device: torch.device | None = None,
    processed_module_ids: set[int] | None = None,
) -> _IncompatibleKeys:
    """
    Converting full state dict into a sharded state dict
    and loading it into FSDP model (if training) or normal huggingface model
    Args:
        model (Union[FSDPModule, torch.nn.Module]): Model to generate fully qualified names for cpu_state_dict
        full_sd_iterator (Generator): an iterator yielding (param_name, tensor) pairs
        checkpoint_load_device (torch.device): device used to move full state dict tensors
        param_dtype (torch.dtype): dtype used to move full state dict tensors. If none, respect original dtype from checkpoint
        strict (bool): flag to check if to load the model in strict mode
        cpu_offload (bool): flag to check if FSDP offload is enabled
        param_names_mapping (Optional[Callable[[str], str]]): a function that maps full param name to sharded param name
        keep_checkpoint_mapping (bool): retain compatible CPU checkpoint tensors instead of copying them
        allow_device_tensor_assignment (bool): adopt compatible checkpoint tensors
            already materialized on the target device. This is reserved for an
            explicit full-state direct-device load; ordinary loading keeps its
            established parameter materialization path.
        replicated_group (ProcessGroup | None): every rank of this device group
            loads the same checkpoint into the same model at the same time; large
            host tensors then reach the device through one host slice per rank
            and an all-gather (same bytes).
        stream_online_quant_device: quantize complete non-FSDP layers on this device.
        processed_module_ids: record streamed modules to skip during postprocessing.
    Returns:
        ``NamedTuple`` with ``missing_keys`` and ``unexpected_keys`` fields:
            * **missing_keys** is a list of str containing the missing keys
            * **unexpected_keys** is a list of str containing the unexpected keys

    """
    meta_sd = model.state_dict()
    param_dict = dict(model.named_parameters(remove_duplicate=False))
    is_fsdp_model = isinstance(model, FSDPModule) or any(
        isinstance(param, dist_tensor.DTensor) for param in meta_sd.values()
    )

    stream = None
    if (
        stream_online_quant_device is not None
        and not is_fsdp_model
        and preconverted_state_dict is None
    ):
        stage = _stage_device(checkpoint_load_device, stream_online_quant_device)
        stream = _StreamingLoad(model, meta_sd, stage, processed_module_ids)
        reverse_param_names_mapping = {}
        if param_names_mapping is None:
            param_names_mapping = get_param_names_mapping(
                model.param_names_mapping, valid_target_names=set(meta_sd)
            )

        def spill_fused(name, shape, dtype):
            if host_spill is not None and name not in stream.quantized:
                return host_spill.tensor(name, shape, dtype)
            return None

        entries = iter_hf_to_custom_state_dict(
            full_sd_iterator,
            param_names_mapping,
            valid_target_names=set(meta_sd),
            fused_tensor_factory=spill_fused if host_spill is not None else None,
            strict=strict,
            streaming=True,
        )
    elif preconverted_state_dict is None:
        custom_param_sd, reverse_param_names_mapping = hf_to_custom_state_dict(
            full_sd_iterator,
            param_names_mapping,
            valid_target_names=set(meta_sd.keys()),
            fused_tensor_factory=(None if host_spill is None else host_spill.tensor),
            cast=_pack_device_tensors_as_read(meta_sd),
        )  # type: ignore
        if host_spill is not None:
            for name, tensor in custom_param_sd.items():
                if isinstance(tensor, torch.Tensor):
                    host_spill.seal(name, tensor.shape, tensor.dtype)
    else:
        custom_param_sd, reverse_param_names_mapping = preconverted_state_dict

    if stream is None:
        # All ranks must process the same keys in the same order. A source leaves the
        # dict as it is read, so a parameter filled by a copy does not hold both.
        # FP8 scales stay, since dequantization looks them up by name.
        entries = (
            (
                name,
                (
                    custom_param_sd[name]
                    if name.endswith(".weight_scale")
                    else custom_param_sd.pop(name)
                ),
                None,
            )
            for name in sorted(custom_param_sd)
        )

    sharded_sd = {}
    skipped_checkpoint_keys: list[str] = []
    non_quantized_dtype_mismatch_counts: Counter[tuple[torch.dtype, torch.dtype]] = (
        Counter()
    )
    non_quantized_dtype_mismatch_examples: dict[
        tuple[torch.dtype, torch.dtype], list[str]
    ] = defaultdict(list)
    quantized_dtype_mismatch_counts: Counter[tuple[torch.dtype, torch.dtype]] = (
        Counter()
    )
    quantized_dtype_mismatch_examples: dict[
        tuple[torch.dtype, torch.dtype], list[str]
    ] = defaultdict(list)

    # Both paths use the same dtype conversion, TP slicing and weight loaders.
    for target_param_name, loaded_tensor, reverse_entry in entries:
        spill = host_spill
        if stream is not None:
            reverse_param_names_mapping[target_param_name] = reverse_entry
            if target_param_name in stream.quantized:
                spill = None
            elif spill is not None:
                spill.seal(target_param_name, loaded_tensor.shape, loaded_tensor.dtype)
        meta_sharded_param = meta_sd.get(target_param_name)

        if meta_sharded_param is None:
            if owned_by_other_stage(model, target_param_name):
                continue
            # For FSDP models, ensure all ranks process parameters consistently
            if strict or is_fsdp_model:
                raise ValueError(
                    f"Parameter {target_param_name} not found in custom model state dict. The hf to custom mapping may be incorrect."
                )
            else:
                skipped_checkpoint_keys.append(target_param_name)
                continue

        target_dtype = meta_sharded_param.dtype
        is_rank_local_fsdp_shard = isinstance(
            loaded_tensor, rank_local_checkpoint.LocalFSDPShard
        )
        is_rank_local_tp_shard = isinstance(
            loaded_tensor, rank_local_checkpoint.LocalTPShard
        )
        is_rank_local_shard = is_rank_local_fsdp_shard or is_rank_local_tp_shard
        full_tensor = loaded_tensor.tensor if is_rank_local_shard else loaded_tensor

        if stream is not None:
            if full_tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(
                    f"FP8 checkpoint tensor {target_param_name} requires scale-aware loading"
                )
        elif not is_rank_local_shard:
            full_tensor = _maybe_dequantize_fp8(
                full_tensor,
                target_dtype,
                target_param_name,
                custom_param_sd,  # type: ignore[arg-type]
            )

        if full_tensor.dtype != target_dtype:
            mismatch_key = (full_tensor.dtype, target_dtype)
            if (
                full_tensor.dtype in rank_local_checkpoint.QUANTIZED_DTYPES
                or target_dtype in rank_local_checkpoint.QUANTIZED_DTYPES
            ):
                quantized_dtype_mismatch_counts[mismatch_key] += 1
                if (
                    len(quantized_dtype_mismatch_examples[mismatch_key])
                    < _DTYPE_MISMATCH_EXAMPLE_LIMIT
                ):
                    quantized_dtype_mismatch_examples[mismatch_key].append(
                        target_param_name
                    )
            else:
                non_quantized_dtype_mismatch_counts[mismatch_key] += 1
                if (
                    len(non_quantized_dtype_mismatch_examples[mismatch_key])
                    < _DTYPE_MISMATCH_EXAMPLE_LIMIT
                ):
                    non_quantized_dtype_mismatch_examples[mismatch_key].append(
                        target_param_name
                    )

        if is_rank_local_fsdp_shard:
            if not isinstance(meta_sharded_param, dist_tensor.DTensor):
                raise TypeError(
                    f"Rank-local FSDP shard produced for non-DTensor parameter {target_param_name}"
                )
            local_tensor = full_tensor.to(
                device=checkpoint_load_device,
                dtype=target_dtype,
            )
            sharded_tensor = dist_tensor.DTensor.from_local(
                local_tensor,
                meta_sharded_param.device_mesh,
                meta_sharded_param.placements,
                run_check=False,
                shape=meta_sharded_param.shape,
                stride=meta_sharded_param.stride(),
            )
            if cpu_offload:
                sharded_tensor = sharded_tensor.to("cpu")
        elif is_rank_local_tp_shard:
            if isinstance(meta_sharded_param, dist_tensor.DTensor):
                raise TypeError(
                    f"Rank-local TP shard produced for DTensor parameter {target_param_name}"
                )
            sharded_tensor = full_tensor.to(
                device=checkpoint_load_device,
                dtype=target_dtype,
            )
            if cpu_offload:
                sharded_tensor = sharded_tensor.cpu()
        elif not isinstance(meta_sharded_param, dist_tensor.DTensor):
            if replicated_group is not None and uses_replicated_copy(full_tensor):
                full_tensor = replicated_copy_to_device(
                    full_tensor, checkpoint_load_device, replicated_group
                )
            full_tensor = full_tensor.to(
                device=checkpoint_load_device,
                dtype=target_dtype,
            )
            actual_param = rank_local_checkpoint.get_param_for_weight_loading(
                model, param_dict, target_param_name
            )
            weight_loader = (
                getattr(actual_param, "weight_loader", None)
                if actual_param is not None
                else None
            )
            use_checkpoint_tensor_directly = bool(
                keep_checkpoint_mapping
                and actual_param is not None
                and not getattr(actual_param, "checkpoint_mapping_unsafe", False)
                and tuple(meta_sharded_param.shape) == tuple(full_tensor.shape)
                and full_tensor.device.type == "cpu"
                and full_tensor.dtype == target_dtype
            )
            if use_checkpoint_tensor_directly:
                sharded_tensor = full_tensor
            elif weight_loader is not None:
                assert actual_param is not None
                if (
                    full_tensor.device.type == "cpu" or allow_device_tensor_assignment
                ) and _can_assign_tensor_without_copy(
                    actual_param, full_tensor, meta_sharded_param
                ):
                    sharded_tensor = full_tensor
                else:
                    spilled = (
                        None
                        if spill is None or checkpoint_load_device.type != "cpu"
                        else spill.tensor(
                            target_param_name, meta_sharded_param.shape, target_dtype
                        )
                    )
                    if spilled is not None:
                        sharded_tensor = spilled[0]
                    else:
                        sharded_tensor = torch.empty_like(
                            meta_sharded_param,
                            device=checkpoint_load_device,
                            dtype=target_dtype,
                        )
                    # Preserve requires_grad flag to avoid errors with non-floating dtypes
                    requires_grad = meta_sharded_param.requires_grad
                    temp_param = _make_param_like(actual_param, sharded_tensor)
                    if not (
                        sharded_tensor.is_floating_point()
                        or sharded_tensor.is_complex()
                    ):
                        requires_grad = False
                    temp_param.requires_grad = requires_grad
                    try:
                        weight_loader(temp_param, full_tensor)
                    except AssertionError as exc:
                        raise AssertionError(
                            "Failed to shard/load parameter "
                            f"{target_param_name}: full_tensor.shape={tuple(full_tensor.shape)}, "
                            f"meta_sharded_param.shape={tuple(meta_sharded_param.shape)}, "
                            f"temp_param.shape={tuple(temp_param.shape)}, "
                            f"param_cls={type(actual_param).__name__}"
                        ) from exc
                    sharded_tensor = temp_param.data
                    del temp_param
                    if spill is not None and spilled is not None:
                        spill.seal(
                            target_param_name, meta_sharded_param.shape, target_dtype
                        )
            else:
                # In cases where parts of the model aren't sharded, some parameters will be plain tensors
                sharded_tensor = full_tensor

            # Important: `cpu_offload` is intended for FSDP-managed parameter movement.
            # If a parameter is not sharded into a DTensor (i.e., no `device_mesh`), FSDP
            # will NOT manage it. Offloading it here would leave CPU parameters that
            # later participate in GPU kernels (e.g., conv/embedding), causing device/dtype
            # mismatches like "Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type)".
            #
            # Therefore:
            # - For non-FSDP models, keep the historical behavior (allow CPU offload).
            # - For FSDP models, do NOT offload non-sharded parameters here.
            if cpu_offload and not is_fsdp_model:
                sharded_tensor = sharded_tensor.cpu()
        else:
            full_tensor = full_tensor.to(
                device=checkpoint_load_device, dtype=target_dtype
            )
            actual_param = rank_local_checkpoint.get_param_for_weight_loading(
                model, param_dict, target_param_name
            )
            weight_loader = (
                getattr(actual_param, "weight_loader", None)
                if actual_param is not None
                else None
            )
            if weight_loader is not None:
                assert actual_param is not None
                tp_sharded_tensor = torch.empty(
                    tuple(actual_param.shape),
                    device=checkpoint_load_device,
                    dtype=target_dtype,
                )
                temp_param = _make_param_like(actual_param, tp_sharded_tensor)
                if not (
                    tp_sharded_tensor.is_floating_point()
                    or tp_sharded_tensor.is_complex()
                ):
                    temp_param.requires_grad = False
                try:
                    weight_loader(temp_param, full_tensor)
                except AssertionError as exc:
                    raise AssertionError(
                        "Failed to TP-shard/load FSDP parameter "
                        f"{target_param_name}: full_tensor.shape={tuple(full_tensor.shape)}, "
                        f"meta_sharded_param.shape={tuple(meta_sharded_param.shape)}, "
                        f"temp_param.shape={tuple(temp_param.shape)}, "
                        f"param_cls={type(actual_param).__name__}"
                    ) from exc
                full_tensor = temp_param.data
            sharded_tensor = distribute_tensor(
                full_tensor,
                meta_sharded_param.device_mesh,
                meta_sharded_param.placements,
            )
            if cpu_offload:
                sharded_tensor = sharded_tensor.to("cpu")

        actual_param = param_dict.get(target_param_name)
        if stream is not None:
            if sharded_tensor.shape != meta_sharded_param.shape:
                raise ValueError(
                    f"Shape mismatch for {target_param_name}: expected "
                    f"{tuple(meta_sharded_param.shape)}, got {tuple(sharded_tensor.shape)}"
                )
            # Small CPU parameters must not retain whole checkpoint mappings.
            if (
                stream.stage_device is not None
                and stream.stage_device.type == "npu"
                and not keep_checkpoint_mapping
                and host_spill is None
                and sharded_tensor is loaded_tensor
                and target_param_name not in stream.quantized
                and reverse_entry[1] is None
            ):
                sharded_tensor = sharded_tensor.clone()
            stream.assign(target_param_name, sharded_tensor, actual_param)
            del loaded_tensor, full_tensor, sharded_tensor
            stream.quantize_if_ready(target_param_name)
        elif actual_param is not None:
            sharded_sd[target_param_name] = _make_param_like(
                actual_param, sharded_tensor
            )
        else:
            sharded_sd[target_param_name] = nn.Parameter(
                sharded_tensor, requires_grad=False
            )

    model.reverse_param_names_mapping = reverse_param_names_mapping

    if non_quantized_dtype_mismatch_counts:
        logger.debug(
            "Casting checkpoint tensors to target dtype during load: %s",
            _format_dtype_mismatch_summary(
                non_quantized_dtype_mismatch_counts,
                non_quantized_dtype_mismatch_examples,
            ),
            main_process_only=True,
            local_main_process_only=True,
        )

    if quantized_dtype_mismatch_counts:
        logger.warning(
            "Dtype mismatches detected for quantized parameters during load: %s",
            _format_dtype_mismatch_summary(
                quantized_dtype_mismatch_counts,
                quantized_dtype_mismatch_examples,
            ),
            main_process_only=True,
            local_main_process_only=True,
        )

    if skipped_checkpoint_keys:
        logger.warning(
            "Checkpoint keys not loaded (no matching model parameter) %s",
            (
                skipped_checkpoint_keys[:20]
                if len(skipped_checkpoint_keys) > 20
                else skipped_checkpoint_keys
            ),
        )
        if len(skipped_checkpoint_keys) > 20:
            logger.warning(
                "... and %d more skipped keys.",
                len(skipped_checkpoint_keys) - 20,
            )

    # parameters in nn.Module that doesn't exist in safetensor files
    if stream is None:
        unused_keys = set(meta_sd.keys()) - set(sharded_sd.keys())
    else:
        unused_keys = sorted(key for key in meta_sd if not stream.loaded(key))
    if unused_keys:
        logger.warning("Found unloaded parameters in meta state dict: %s", unused_keys)

    # Legacy allowlist for parameter families synthesized after loading.
    # New formats should declare missing_param_init on the parameter instead.
    LEGACY_ALLOWED_NEW_PARAM_PATTERNS = [
        "gate_compress",
        "wcscales",
        "wtscale",
        "input_scale",
        "weight_scale",
        "bias",
        "norm_q",
        "norm_k",
        "weight_scale",
    ]
    for new_param_name in unused_keys:
        if stream is not None and stream.loaded(new_param_name):
            continue
        meta_sharded_param = meta_sd.get(new_param_name)
        meta_sharded_param_dtype = meta_sharded_param.dtype
        actual_param = param_dict.get(new_param_name)
        missing_param_init = (
            getattr(actual_param, "missing_param_init", None)
            if actual_param is not None
            else None
        )

        if missing_param_init == "error":
            raise ValueError(
                f"Required checkpoint parameter '{new_param_name}' was not loaded. "
                "This usually indicates a checkpoint/model-arch mismatch or a "
                "broken weight-name mapping."
            )

        if missing_param_init is None and not any(
            pattern in new_param_name for pattern in LEGACY_ALLOWED_NEW_PARAM_PATTERNS
        ):
            logger.error(
                "Unsupported new parameter: %s. Allowed legacy patterns: %s",
                new_param_name,
                LEGACY_ALLOWED_NEW_PARAM_PATTERNS,
            )
            raise ValueError(
                f"New parameter '{new_param_name}' is not supported. "
                "Checkpoint-specific synthesized parameters should either match "
                f"{LEGACY_ALLOWED_NEW_PARAM_PATTERNS} or declare missing_param_init."
            )

        if missing_param_init == "ones" or any(
            p in new_param_name
            for p in (
                "wcscales",
                "wtscale",
                "input_scale",
                "weight_scale",
                "norm_q",
                "norm_k",
            )
        ):
            init_like = torch.ones_like
        elif missing_param_init == "zeros" or missing_param_init is None:
            init_like = torch.zeros_like
        else:
            raise ValueError(
                f"Unsupported missing_param_init={missing_param_init!r} for {new_param_name}"
            )

        if not hasattr(meta_sharded_param, "device_mesh"):
            sharded_tensor = init_like(
                meta_sharded_param,
                device=checkpoint_load_device,
                dtype=meta_sharded_param_dtype,
            )
            if cpu_offload and not is_fsdp_model:
                sharded_tensor = sharded_tensor.cpu()
        else:
            full_tensor = init_like(
                meta_sharded_param,
                device=checkpoint_load_device,
                dtype=meta_sharded_param_dtype,
            )
            sharded_tensor = distribute_tensor(
                full_tensor,
                meta_sharded_param.device_mesh,
                meta_sharded_param.placements,
            )
            if cpu_offload:
                sharded_tensor = sharded_tensor.cpu()
        if stream is None:
            sharded_sd[new_param_name] = nn.Parameter(sharded_tensor)
        else:
            stream.assign(new_param_name, sharded_tensor, actual_param)

    if stream is not None:
        return _IncompatibleKeys([], [])

    # choose `assign=True` since we cannot call `copy_` on meta tensor
    return model.load_state_dict(sharded_sd, strict=strict, assign=True)
