"""Single-launch NVLink P2P + NVLS Symmetric-Memory Expert-Parallel (SymmEP) kernels.

Provides zero-host-sync, 100% CUDA-Graph capturable low-latency MoE dispatch
(BF16 and fused BF16->FP8 block-128 quantization) and deterministic rank/slot-ordered
combine backed by SGLang's symmetric workspace (``symm_workspace.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator

_SLOT_ALIGN_BYTES = 128
_FP8_GROUP_SIZE = 128


def _ceil_align(nbytes: int, align: int = _SLOT_ALIGN_BYTES) -> int:
    return (nbytes + align - 1) // align * align


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def symm_ep_push_slot_bytes(
    max_tokens_per_rank: int,
    hidden_size: int,
    top_k: int,
    *,
    world_size: int = 4,
    allow_bf16_dispatch: bool = True,
    allow_routes_combine: bool = False,
    semaphores: int = 128,
) -> int:
    """Compute required per-sender ``push_slot_bytes`` for a SymmEP workspace lane.

    Covers dispatch (BF16 or FP8 block-128 + metadata + per-tile active flags) and
    combine (deduplicated BF16 partial or optional per-route BF16 combine).
    """
    assert max_tokens_per_rank >= 0
    assert hidden_size > 0 and hidden_size % _FP8_GROUP_SIZE == 0
    assert 1 <= top_k <= 32
    assert 2 <= world_size <= 32
    assert semaphores >= 1

    m = max(1, max_tokens_per_rank)
    num_groups = hidden_size // _FP8_GROUP_SIZE
    max_tiles = max(m, semaphores, 256)

    # Dispatch FP8 slot
    fp8_payload = _ceil_align(m * hidden_size)
    fp8_scales = _ceil_align(fp8_payload + m * num_groups * 4)
    fp8_ids = _ceil_align(fp8_scales + m * top_k * 4)
    fp8_weights = _ceil_align(fp8_ids + m * top_k * 4)
    fp8_total = _ceil_align(fp8_weights + max_tiles * 4)

    # Dispatch BF16 & Combine BF16 slot
    bf16_payload = _ceil_align(m * hidden_size * 2)
    bf16_ids = _ceil_align(bf16_payload + m * top_k * 4)
    bf16_weights = _ceil_align(bf16_ids + m * top_k * 4)
    bf16_total = _ceil_align(bf16_weights + max_tiles * 4)

    slot_bytes = max(fp8_total, bf16_total if allow_bf16_dispatch else bf16_payload)
    if allow_routes_combine:
        phase_bytes = m * top_k * hidden_size * 2
        slot_bytes = max(slot_bytes, _ceil_align(_div_ceil(phase_bytes, world_size)))
    return slot_bytes


@cache_once
def _get_symm_ep_module(world_size: int) -> Module:
    args = make_cpp_args(world_size, is_arch_support_pdl())
    cls_name = f"host::symm_ep::SymmEPKernel<{args}>"
    return load_jit(
        "symm_ep",
        *args,
        cuda_files=["moe/symm_ep/symm_ep.cuh"],
        cuda_wrappers=[
            ("dispatch_bf16", f"{cls_name}::dispatch_bf16"),
            ("dispatch_fp8_b128", f"{cls_name}::dispatch_fp8_b128"),
            ("combine_bf16", f"{cls_name}::combine_bf16"),
            ("combine_routes_bf16", f"{cls_name}::combine_routes_bf16"),
        ],
    )


def symm_ep_dispatch_bf16(
    comm: Communicator,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch NVLink P2P/NVLS BF16 MoE dispatch.

    Returns ``(recv_x, recv_topk_ids, recv_topk_weights, recv_active_mask)`` with
    shapes ``[EP * M, H]``, ``[EP * M, K]``, ``[EP * M, K]``, and ``[EP * M]``.
    """
    m, hidden_size = x.shape
    top_k = topk_ids.shape[1]
    ep_size = comm.world_size
    total_recv = ep_size * m
    device = x.device

    x_c = x.contiguous()
    ids_c = (
        topk_ids.contiguous()
        if topk_ids.dtype == torch.int32
        else topk_ids.to(torch.int32).contiguous()
    )
    weights_c = (
        topk_weights.contiguous()
        if topk_weights.dtype == torch.float32
        else topk_weights.to(torch.float32).contiguous()
    )

    recv_x = torch.empty((total_recv, hidden_size), dtype=torch.bfloat16, device=device)
    recv_topk_ids = torch.empty((total_recv, top_k), dtype=torch.int32, device=device)
    recv_topk_weights = torch.empty(
        (total_recv, top_k), dtype=torch.float32, device=device
    )
    recv_active_mask = torch.empty((total_recv,), dtype=torch.uint8, device=device)
    if m == 0:
        return recv_x, recv_topk_ids, recv_topk_weights, recv_active_mask

    _get_symm_ep_module(ep_size).dispatch_bf16(
        comm,
        x_c,
        ids_c,
        weights_c,
        recv_x,
        recv_topk_ids,
        recv_topk_weights,
        recv_active_mask,
        int(num_experts),
    )
    return recv_x, recv_topk_ids, recv_topk_weights, recv_active_mask


def symm_ep_dispatch_fp8_b128(
    comm: Communicator,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch fused BF16->FP8 block-128 quantization + NVLink P2P/NVLS MoE dispatch.

    Returns ``(recv_x_fp8, recv_x_scale, recv_topk_ids, recv_topk_weights, recv_active_mask)``.
    """
    m, hidden_size = x.shape
    top_k = topk_ids.shape[1]
    ep_size = comm.world_size
    total_recv = ep_size * m
    num_groups = hidden_size // _FP8_GROUP_SIZE
    device = x.device

    x_c = x.contiguous()
    ids_c = (
        topk_ids.contiguous()
        if topk_ids.dtype == torch.int32
        else topk_ids.to(torch.int32).contiguous()
    )
    weights_c = (
        topk_weights.contiguous()
        if topk_weights.dtype == torch.float32
        else topk_weights.to(torch.float32).contiguous()
    )

    recv_x = torch.empty(
        (total_recv, hidden_size), dtype=torch.float8_e4m3fn, device=device
    )
    recv_x_scale = torch.empty(
        (total_recv, num_groups), dtype=torch.float32, device=device
    )
    recv_topk_ids = torch.empty((total_recv, top_k), dtype=torch.int32, device=device)
    recv_topk_weights = torch.empty(
        (total_recv, top_k), dtype=torch.float32, device=device
    )
    recv_active_mask = torch.empty((total_recv,), dtype=torch.uint8, device=device)
    if m == 0:
        return (
            recv_x,
            recv_x_scale,
            recv_topk_ids,
            recv_topk_weights,
            recv_active_mask,
        )

    _get_symm_ep_module(ep_size).dispatch_fp8_b128(
        comm,
        x_c,
        ids_c,
        weights_c,
        recv_x,
        recv_x_scale,
        recv_topk_ids,
        recv_topk_weights,
        recv_active_mask,
        int(num_experts),
    )
    return recv_x, recv_x_scale, recv_topk_ids, recv_topk_weights, recv_active_mask


def symm_ep_combine_bf16(
    comm: Communicator,
    local_out: torch.Tensor,
    orig_topk_ids: torch.Tensor,
    recv_active_mask: torch.Tensor,
    num_experts: int,
    *,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Single-launch deterministic rank-ordered BF16 combine: ``[EP * M, H] -> [M, H]``."""
    m = orig_topk_ids.shape[0]
    hidden_size = local_out.shape[1]
    ep_size = comm.world_size
    out = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=local_out.device)
    if m == 0:
        return out

    local_out_c = local_out.contiguous()
    ids_c = (
        orig_topk_ids.contiguous()
        if orig_topk_ids.dtype == torch.int32
        else orig_topk_ids.to(torch.int32).contiguous()
    )
    mask_c = recv_active_mask.contiguous()

    _get_symm_ep_module(ep_size).combine_bf16(
        comm,
        local_out_c,
        ids_c,
        mask_c,
        out,
        int(num_experts),
        float(routed_scaling_factor),
    )
    return out


def symm_ep_combine_routes_bf16(
    comm: Communicator,
    local_route_out: torch.Tensor,
    orig_topk_ids: torch.Tensor,
    orig_topk_weights: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    num_experts: int,
    *,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Single-launch deterministic slot-ordered weighted BF16 combine: ``[EP * M, K, H] -> [M, H]``."""
    m = orig_topk_ids.shape[0]
    hidden_size = local_route_out.shape[2]
    ep_size = comm.world_size
    out = torch.empty(
        (m, hidden_size), dtype=torch.bfloat16, device=local_route_out.device
    )
    if m == 0:
        return out

    local_out_c = local_route_out.contiguous()
    orig_ids_c = (
        orig_topk_ids.contiguous()
        if orig_topk_ids.dtype == torch.int32
        else orig_topk_ids.to(torch.int32).contiguous()
    )
    orig_w_c = (
        orig_topk_weights.contiguous()
        if orig_topk_weights.dtype == torch.float32
        else orig_topk_weights.to(torch.float32).contiguous()
    )
    recv_ids_c = (
        recv_topk_ids.contiguous()
        if recv_topk_ids.dtype == torch.int32
        else recv_topk_ids.to(torch.int32).contiguous()
    )

    _get_symm_ep_module(ep_size).combine_routes_bf16(
        comm,
        local_out_c,
        orig_ids_c,
        orig_w_c,
        recv_ids_c,
        out,
        int(num_experts),
        float(routed_scaling_factor),
    )
    return out
