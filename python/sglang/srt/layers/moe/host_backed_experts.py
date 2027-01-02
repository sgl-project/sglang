# SPDX-License-Identifier: Apache-2.0
"""Pinned expert storage with CUDA views and free-memory placement sizing."""

from __future__ import annotations

import math
from typing import Any

import msgspec
import psutil
import torch

from sglang.srt.runtime_context import get_context, get_parallel, get_schedule
from sglang.srt.utils.device import allocate_mapped_host_tensor

_MIN_FREE_GPU_FRACTION = 1 / 16
_MIN_KV_CACHE_GPU_FRACTION = 1 / 16
_DEFAULT_MEM_FRACTION_STATIC = 0.875
_MX_GROUP_SIZE = 32


class HostBackedExpertPlan(msgspec.Struct, frozen=True):
    """Placement split derived from free GPU memory before model allocation."""

    num_routed_layers: int
    gpu_expert_layers: int
    host_expert_layers: int
    per_layer_weight_bytes: int
    fixed_gpu_bytes: int
    reserved_gpu_bytes: int
    min_free_gpu_bytes: int
    total_gpu_bytes: int


def _is_int(value: Any) -> bool:
    return type(value) is int


def ergo_routed_layer_count(hf_config: Any) -> int:
    """Number of routed MoE layers in an Ergo config (0 for dense)."""
    num_experts = getattr(hf_config, "num_experts", None)
    if not _is_int(num_experts) or num_experts < 0:
        raise ValueError(f"Invalid Ergo num_experts: {num_experts!r}")
    if num_experts == 0:
        return 0
    num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
    num_dense_blocks = getattr(hf_config, "num_dense_blocks", None)
    if (
        not _is_int(num_hidden_layers)
        or num_hidden_layers < 0
        or not _is_int(num_dense_blocks)
        or num_dense_blocks < 0
    ):
        raise ValueError(
            "Invalid Ergo layer counts: "
            f"num_hidden_layers={num_hidden_layers!r}, "
            f"num_dense_blocks={num_dense_blocks!r}"
        )
    return max(0, num_hidden_layers - num_dense_blocks)


def is_ergo_host_backed_layer(
    hf_config: Any, layer_id: int, gpu_expert_layers: int
) -> bool:
    """Return True when routed layer ``layer_id`` is placed in pinned host memory."""
    num_dense_blocks = getattr(hf_config, "num_dense_blocks", 0)
    return layer_id >= num_dense_blocks and (
        layer_id - num_dense_blocks >= gpu_expert_layers
    )


def _resolve_quant_kind(quant_config: Any, quant_method: str = "") -> str:
    if getattr(quant_config, "use_mxfp8", False):
        return "mxfp8"
    if isinstance(quant_config, dict):
        method = str(quant_config.get("quant_method") or "").lower()
        if method == "mxfp8" or quant_config.get("use_mxfp8"):
            return "mxfp8"
        if method == "fp8" and quant_config.get("weight_block_size") == [1, 32]:
            return "mxfp8"
        if method in ("mxfp4", "fp8"):
            return method
    elif quant_config is not None and hasattr(quant_config, "get_name"):
        name = str(quant_config.get_name()).lower()
        if name in ("mxfp4", "mxfp8", "fp8"):
            return name
    method_lower = (quant_method or "").lower()
    if method_lower in ("mxfp4", "mxfp8", "fp8"):
        return method_lower
    return "unquant"


def _quant_block_size(quant_config: Any) -> tuple[int, int] | None:
    block = (
        quant_config.get("weight_block_size")
        if isinstance(quant_config, dict)
        else getattr(quant_config, "weight_block_size", None)
    )
    if (
        isinstance(block, (list, tuple))
        and len(block) == 2
        and all(_is_int(v) and v > 0 for v in block)
    ):
        return int(block[0]), int(block[1])
    return None


def estimate_ergo_memory_bytes(
    hf_config: Any,
    quant_config: Any = None,
    *,
    quant_method: str = "",
    compute_dtype: torch.dtype = torch.bfloat16,
    tp_size: int = 1,
    attn_tp_size: int = 1,
    moe_ep_size: int = 1,
    shared_experts_tp_size: int | None = None,
    enable_dp_lm_head: bool = False,
) -> tuple[int, int]:
    """Return ``(per_layer_weight_bytes, fixed_gpu_bytes)`` for one Ergo rank.

    ``per_layer_weight_bytes`` covers the local routed ``w13_weight`` and
    ``w2_weight`` stacks that can move to pinned host memory; ``fixed_gpu_bytes``
    covers embeddings, LM head, attention, dense/shared FFNs, routers, norms,
    residuals, and all routed-expert scales/biases that remain in GPU HBM.
    """
    required = {
        "vocab_size": getattr(hf_config, "vocab_size", None),
        "hidden_size": getattr(hf_config, "hidden_size", None),
        "num_hidden_layers": getattr(hf_config, "num_hidden_layers", None),
        "num_attention_heads": getattr(hf_config, "num_attention_heads", None),
        "num_key_value_heads": getattr(hf_config, "num_key_value_heads", None),
        "head_dim": getattr(hf_config, "head_dim", None),
        "num_experts": getattr(hf_config, "num_experts", None),
        "num_dense_blocks": getattr(hf_config, "num_dense_blocks", None),
        "moe_intermediate_size": getattr(hf_config, "moe_intermediate_size", None),
    }
    missing = [
        k
        for k, v in required.items()
        if not _is_int(v)
        or (v < 0 if k in ("num_dense_blocks", "num_experts") else v <= 0)
    ]
    if missing:
        raise ValueError(
            f"Cannot size Ergo host-backed experts: invalid config fields {missing}."
        )

    vocab = required["vocab_size"]
    h = required["hidden_size"]
    num_layers = required["num_hidden_layers"]
    nh = required["num_attention_heads"]
    nkv = required["num_key_value_heads"]
    hd = required["head_dim"]
    num_experts = required["num_experts"]
    n_dense = min(required["num_dense_blocks"], num_layers)
    num_routed = max(0, num_layers - n_dense) if num_experts > 0 else 0
    moe_inter = required["moe_intermediate_size"]

    first_dense_inter = getattr(hf_config, "first_dense_intermediate_size", None)
    if not _is_int(first_dense_inter) or first_dense_inter <= 0:
        fallback_inter = getattr(hf_config, "intermediate_size", None)
        first_dense_inter = (
            fallback_inter if _is_int(fallback_inter) and fallback_inter > 0 else 0
        )
    shared_inter = getattr(hf_config, "shared_intermediate_size", None)
    shared_inter = shared_inter if _is_int(shared_inter) and shared_inter > 0 else 0

    dtype_bytes = compute_dtype.itemsize
    tp = max(1, tp_size)
    attn_tp = max(1, attn_tp_size)
    ep = max(1, moe_ep_size)
    n_local_experts = math.ceil(num_experts / ep) if num_experts > 0 else 0

    emb_bytes = math.ceil(vocab / attn_tp) * h * 4
    lm_tp = attn_tp if enable_dp_lm_head else tp
    lm_bytes = math.ceil(vocab / lm_tp) * h * dtype_bytes

    local_q = math.ceil(nh / attn_tp)
    local_kv = max(1, math.ceil(nkv / attn_tp))
    attn_bytes = (
        num_layers
        * ((local_q + 2 * local_kv) * hd * h + local_q * hd * h)
        * dtype_bytes
    )
    dense_bytes = (
        n_dense * (2 * math.ceil(first_dense_inter / attn_tp) * h) * dtype_bytes
    )
    shared_tp = attn_tp if (shared_experts_tp_size or 1) > 1 else 1
    shared_bytes = (
        num_routed * (2 * math.ceil(shared_inter / shared_tp) * h) * dtype_bytes
    )

    # Router weights/biases, per-expert/shared output norms, layer norms, and residuals.
    misc_routed = num_routed * (
        num_experts * h * 2 + num_experts * 4 + num_experts * h * 4 + h * 4
    )
    misc_layers = num_layers * ((4 * h + 6 * h + 2 * hd) * 4) + h * 4

    quant_kind = _resolve_quant_kind(quant_config, quant_method)
    if quant_kind == "mxfp4":
        inter_pad = math.ceil(moe_inter / _MX_GROUP_SIZE) * _MX_GROUP_SIZE
        per_layer_weight_bytes = n_local_experts * (
            inter_pad * (h // 2) + h * (inter_pad // 2)
        )
        per_layer_scale_bytes = (
            n_local_experts
            * (
                inter_pad * math.ceil(h / _MX_GROUP_SIZE)
                + h * math.ceil(inter_pad / _MX_GROUP_SIZE)
            )
            + n_local_experts * (inter_pad + h) * 2
        )
    elif quant_kind == "mxfp8":
        per_layer_weight_bytes = 2 * n_local_experts * moe_inter * h
        per_layer_scale_bytes = n_local_experts * (
            moe_inter * math.ceil(h / _MX_GROUP_SIZE)
            + h * math.ceil(moe_inter / _MX_GROUP_SIZE)
        )
    elif quant_kind == "fp8":
        per_layer_weight_bytes = 2 * n_local_experts * moe_inter * h
        block = _quant_block_size(quant_config)
        if block is not None:
            bn, bk = block
            per_layer_scale_bytes = (
                n_local_experts
                * (
                    math.ceil(moe_inter / bn) * math.ceil(h / bk)
                    + math.ceil(h / bn) * math.ceil(moe_inter / bk)
                )
                * 4
            )
        else:
            per_layer_scale_bytes = n_local_experts * 2 * 4
    else:
        per_layer_weight_bytes = 2 * n_local_experts * moe_inter * h * dtype_bytes
        per_layer_scale_bytes = 0

    fixed_gpu_bytes = (
        emb_bytes
        + lm_bytes
        + attn_bytes
        + dense_bytes
        + shared_bytes
        + misc_routed
        + misc_layers
        + num_routed * per_layer_scale_bytes
    )
    return per_layer_weight_bytes, fixed_gpu_bytes


def compute_ergo_host_backed_plan(
    *,
    num_routed_layers: int,
    per_layer_weight_bytes: int,
    fixed_gpu_bytes: int,
    free_gpu_bytes: int,
    total_gpu_bytes: int,
    mem_fraction_static: float | None = None,
) -> HostBackedExpertPlan:
    """Compute how many routed expert layers fit on GPU alongside runtime/KV reserves."""
    if num_routed_layers <= 0 or per_layer_weight_bytes <= 0:
        routed = max(0, num_routed_layers)
        return HostBackedExpertPlan(
            num_routed_layers=routed,
            gpu_expert_layers=routed,
            host_expert_layers=0,
            per_layer_weight_bytes=max(0, per_layer_weight_bytes),
            fixed_gpu_bytes=max(0, fixed_gpu_bytes),
            reserved_gpu_bytes=0,
            min_free_gpu_bytes=free_gpu_bytes,
            total_gpu_bytes=total_gpu_bytes,
        )
    mfs = (
        _DEFAULT_MEM_FRACTION_STATIC
        if mem_fraction_static is None
        else min(max(float(mem_fraction_static), 0.0), 1.0)
    )
    runtime_slack = int(math.ceil(free_gpu_bytes * (1.0 - mfs)))
    kv_reserve = int(math.ceil(total_gpu_bytes * _MIN_KV_CACHE_GPU_FRACTION))
    driver_floor = int(math.ceil(total_gpu_bytes * _MIN_FREE_GPU_FRACTION))
    reserved_gpu_bytes = max(runtime_slack + kv_reserve, driver_floor)
    budget_for_experts = free_gpu_bytes - reserved_gpu_bytes - fixed_gpu_bytes
    gpu_expert_layers = max(
        0, min(num_routed_layers, budget_for_experts // per_layer_weight_bytes)
    )
    return HostBackedExpertPlan(
        num_routed_layers=num_routed_layers,
        gpu_expert_layers=gpu_expert_layers,
        host_expert_layers=num_routed_layers - gpu_expert_layers,
        per_layer_weight_bytes=per_layer_weight_bytes,
        fixed_gpu_bytes=fixed_gpu_bytes,
        reserved_gpu_bytes=reserved_gpu_bytes,
        min_free_gpu_bytes=free_gpu_bytes,
        total_gpu_bytes=total_gpu_bytes,
    )


def _read_parallel_layout() -> tuple[int, int, int, int | None, bool]:
    ctx = get_context()
    parallel = get_parallel()

    def _get(name: str, default: Any) -> Any:
        if name in parallel._overrides or name in parallel._stamp:
            return getattr(parallel, name)
        if ctx.is_config_namespace_published("parallel"):
            return getattr(parallel, name)
        return default

    tp_size = int(_get("tp_size", 1))
    attn_tp_size = int(_get("attn_tp_size", tp_size))
    moe_ep_size = int(_get("moe_ep_size", tp_size))
    raw_shared_tp = _get("shared_experts_tp_size", None)
    shared_experts_tp_size = int(raw_shared_tp) if raw_shared_tp is not None else None
    enable_dp_lm = bool(_get("enable_dp_lm_head", False))
    return tp_size, attn_tp_size, moe_ep_size, shared_experts_tp_size, enable_dp_lm


def _read_mem_fraction_static() -> float | None:
    if get_context().is_config_namespace_published("schedule"):
        mfs = get_schedule().mem_fraction_static
        if mfs is not None:
            return float(mfs)
    return None


def _sync_min_gpu_memory(free_bytes: int, total_bytes: int) -> tuple[int, int]:
    if not torch.distributed.is_initialized():
        return free_bytes, total_bytes
    tp_size, _, moe_ep_size, _, _ = _read_parallel_layout()
    if tp_size <= 1 and moe_ep_size <= 1:
        return free_bytes, total_bytes
    parallel = get_parallel()
    try:
        group_coord = (
            parallel.moe_ep_group if moe_ep_size > tp_size else parallel.tp_group
        )
        cpu_group = group_coord.cpu_group
    except RuntimeError:
        return free_bytes, total_bytes
    if cpu_group is None:
        return free_bytes, total_bytes
    # Explicit CPU int64 tensor: exact byte counts and Gloo-safe under default CUDA device.
    mem = torch.tensor([free_bytes, total_bytes], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(
        mem, op=torch.distributed.ReduceOp.MIN, group=cpu_group
    )
    return int(mem[0].item()), int(mem[1].item())


def resolve_ergo_host_backed_plan(
    hf_config: Any,
    quant_config: Any = None,
    *,
    quant_method: str = "",
    compute_dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    sync_ranks: bool = True,
    add_model_bytes_to_free: bool = False,
) -> HostBackedExpertPlan:
    """Resolve GPU/host routed-expert split from current free GPU memory.

    Skips CUDA queries when there are no routed layers or the target device is
    non-CUDA (e.g. ``meta`` structural signatures or CPU).
    """
    num_routed = ergo_routed_layer_count(hf_config)
    if num_routed == 0:
        return HostBackedExpertPlan(0, 0, 0, 0, 0, 0, 0, 0)

    if device is None:
        target_device = torch.get_default_device()
    else:
        target_device = torch.device(device)

    if target_device.type != "cuda":
        return HostBackedExpertPlan(num_routed, num_routed, 0, 0, 0, 0, 0, 0)

    dtype = torch.get_default_dtype() if compute_dtype is None else compute_dtype
    tp_size, attn_tp_size, moe_ep_size, shared_experts_tp_size, enable_dp_lm = (
        _read_parallel_layout()
    )
    per_layer_bytes, fixed_gpu_bytes = estimate_ergo_memory_bytes(
        hf_config,
        quant_config,
        quant_method=quant_method,
        compute_dtype=dtype,
        tp_size=tp_size,
        attn_tp_size=attn_tp_size,
        moe_ep_size=moe_ep_size,
        shared_experts_tp_size=shared_experts_tp_size,
        enable_dp_lm_head=enable_dp_lm,
    )

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(target_device)
    except (RuntimeError, ValueError) as exc:
        rank = (
            get_parallel().moe_ep_rank
            if "moe_ep_rank" in get_parallel()._overrides
            or "moe_ep_rank" in get_parallel()._stamp
            else None
        )
        raise RuntimeError(
            f"Host-backed Ergo experts (rank={rank}, device={target_device}): "
            f"CUDA memory query failed: {exc}"
        ) from exc

    if sync_ranks:
        free_bytes, total_bytes = _sync_min_gpu_memory(free_bytes, total_bytes)

    effective_free = free_bytes
    if add_model_bytes_to_free:
        full_model_bytes = fixed_gpu_bytes + num_routed * per_layer_bytes
        effective_free = min(total_bytes, free_bytes + full_model_bytes)

    return compute_ergo_host_backed_plan(
        num_routed_layers=num_routed,
        per_layer_weight_bytes=per_layer_bytes,
        fixed_gpu_bytes=fixed_gpu_bytes,
        free_gpu_bytes=effective_free,
        total_gpu_bytes=total_bytes,
        mem_fraction_static=_read_mem_fraction_static(),
    )


def validate_host_memory_for_experts(plan: HostBackedExpertPlan, *, rank: int) -> None:
    """Fail upfront if available host RAM cannot fit this rank's host-backed layers."""
    if plan.host_expert_layers <= 0:
        return
    required_bytes = plan.host_expert_layers * plan.per_layer_weight_bytes
    available_bytes = int(psutil.virtual_memory().available)
    if available_bytes < required_bytes:
        raise RuntimeError(
            f"Host-backed Ergo experts (rank={rank}): "
            f"{plan.host_expert_layers}/{plan.num_routed_layers} routed expert "
            f"layers require {required_bytes / 2**30:.2f} GiB of pinned host "
            f"memory, but only {available_bytes / 2**30:.2f} GiB is available."
        )


def _check_host_mapping_gpu_headroom(
    target_device: torch.device, location: str
) -> None:
    if target_device.type != "cuda":
        raise ValueError(f"{location}: requires a CUDA device, got {target_device}.")
    # Host mappings need GPU page tables; exhausting headroom can stall the driver.
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(target_device)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(f"{location}: CUDA memory query failed: {exc}") from exc
    min_free_bytes = total_bytes * _MIN_FREE_GPU_FRACTION
    if free_bytes < min_free_bytes:
        raise RuntimeError(
            f"{location}: only {free_bytes / 2**30:.1f} GiB of GPU memory is free, "
            f"under the {min_free_bytes / 2**30:.1f} GiB "
            "kept as headroom; keep fewer expert layers in GPU memory."
        )


def allocate_host_backed_weight(
    layer: torch.nn.Module,
    name: str,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device | str | None = None,
    zero: bool = False,
) -> torch.Tensor:
    """Allocate a host-backed expert stack and record its CPU alias on ``layer``."""
    ep_rank = getattr(layer, "moe_ep_rank", None)
    layer_id = getattr(layer, "layer_id", None)
    target_device = (
        torch.get_default_device() if device is None else torch.device(device)
    )
    num_bytes = math.prod(shape) * dtype.itemsize
    context = f"rank={ep_rank}, layer={layer_id}, stack={name}"
    location = (
        f"Host-backed experts ({context}, device={target_device}, "
        f"requested={num_bytes / 2**30:.2f} GiB / {num_bytes} bytes)"
    )
    _check_host_mapping_gpu_headroom(target_device, location)
    mapped = allocate_mapped_host_tensor(
        shape,
        dtype=dtype,
        device=target_device,
        zero=zero,
        context=context,
    )
    layer._host_backed_weights[name] = mapped.host
    return mapped.device


class UnshardedExpertLoader:
    """Load one complete tensor per expert into an unsharded stack or its host alias."""

    def __init__(self, destination: torch.Tensor):
        self.destination = destination
        self.loaded: set[int] = set()

    def __call__(self, param, loaded_weight, weight_name, *, shard_id, expert_id):
        if param.data_ptr() != self.destination.data_ptr():
            raise RuntimeError(f"{weight_name} lost its backing storage")
        if expert_id in self.loaded or not 0 <= expert_id < len(self.destination):
            raise ValueError(
                f"Duplicate or invalid expert {expert_id} for {weight_name}"
            )
        row = self.destination[expert_id]
        if row.shape != loaded_weight.shape or row.dtype != loaded_weight.dtype:
            raise ValueError(f"Unexpected layout for {weight_name} expert {expert_id}")
        row.copy_(loaded_weight)
        self.loaded.add(expert_id)

    def check_complete(self, name: str) -> None:
        if len(self.loaded) != len(self.destination):
            raise ValueError(
                f"Missing experts for {name}, loaded {len(self.loaded)}/{len(self.destination)}"
            )
