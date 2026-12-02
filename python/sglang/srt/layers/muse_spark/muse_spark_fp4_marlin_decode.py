"""Run routed FP4 decode experts with Marlin."""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
from torch import nn

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    _MARLIN_BLOCK_SIZE_M_CANDIDATES,
    finalize_identity_with_post_expert_norm,
)
from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

_MAX_ROUTES = 8 * 256
# Below 8 rows the Marlin path is as fast or faster (bench_muse_spark_fp4_marlin_sm90.py).
_MIN_ROUTES = 8 * 8


@cache_once
def _jit_scatter_module(dtype: torch.dtype):
    args = make_cpp_args(dtype)
    return load_jit(
        "moe_route_tables",
        *args,
        cuda_files=["moe/route_tables.cuh"],
        cuda_wrappers=[("prepare_route_tables", "prepare_route_tables")],
    )


def _route_tables(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    num_local_experts: int,
    block_size: int,
    workspace: torch.Tensor,
    hidden_states,
    pre_expert_norm,
):
    numel = topk_ids.numel()
    max_padded = triton.cdiv(numel + num_local_experts * (block_size - 1), 4) * 4
    device = topk_ids.device
    local_ids = torch.empty_like(topk_ids)
    sorted_token_ids = torch.empty((max_padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty(
        (triton.cdiv(max_padded, block_size),), dtype=torch.int32, device=device
    )
    counts = torch.empty(
        (2 + triton.cdiv(max_padded, block_size),), dtype=torch.int32, device=device
    )
    normalized = (
        torch.empty_like(hidden_states)
        if pre_expert_norm is not None
        else hidden_states
    )
    norm_weight = (
        pre_expert_norm._get_effective_weight()
        if pre_expert_norm is not None
        else hidden_states
    )
    _jit_scatter_module(torch.int32).prepare_route_tables(
        topk_ids,
        expert_map,
        local_ids,
        sorted_token_ids,
        expert_ids,
        counts,
        workspace,
        num_local_experts,
        block_size,
        hidden_states,
        norm_weight,
        normalized,
        hidden_states.shape[0] if pre_expert_norm is not None else 0,
        pre_expert_norm.eps if pre_expert_norm is not None else 0.0,
    )
    return local_ids, sorted_token_ids, expert_ids, counts, normalized


def _marlin_expert_outputs(
    experts,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    pre_expert_norm=None,
):
    from sglang.kernels.ops.activation.activation import silu_and_mul

    hidden_states = hidden_states.contiguous()
    if not hasattr(experts, "_routed_projection_stream"):
        experts._routed_projection_stream = torch.cuda.Stream(
            device=hidden_states.device
        )
    num_tokens, size_k = hidden_states.shape
    topk = topk_ids.shape[1]
    size_n = experts.intermediate_size_per_partition
    gemm1_n = 2 * size_n
    device = hidden_states.device

    for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * topk / experts.num_local_experts / block_size_m < 0.9:
            break
    overlap = block_size_m > 16 and getattr(experts, "_marlin_weight_overlap", True)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    workspace = torch.empty(sms * 8, dtype=torch.int32, device=device)
    (
        local_topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        hidden_states,
    ) = _route_tables(
        topk_ids.to(torch.int32).contiguous(),
        experts._expert_map,
        experts.num_local_experts,
        block_size_m,
        workspace,
        hidden_states,
        pre_expert_norm,
    )

    cache2 = torch.empty(
        (num_tokens * topk, size_n), device=device, dtype=hidden_states.dtype
    )
    cache13 = torch.empty(
        (num_tokens * topk * max(gemm1_n, size_k),),
        device=device,
        dtype=hidden_states.dtype,
    )
    cache1 = cache13[: num_tokens * topk * gemm1_n].view(-1, gemm1_n)
    cache3 = (
        torch.empty(
            (num_tokens * topk, size_k), device=device, dtype=hidden_states.dtype
        )
        if overlap
        else cache13[: num_tokens * topk * size_k].view(-1, size_k)
    )

    def project(a, out, down=False, projection_mode=None):
        return _decode_gemm(
            a,
            out,
            experts.w2_weight if down else experts.w13_weight,
            experts.w2_weight_scale if down else experts.w13_weight_scale,
            experts.w2_weight_scale_2 if down else experts.w13_weight_scale_2,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            bm=block_size_m,
            top_k=1 if down else topk,
            aux_stream=experts._routed_projection_stream,
            projection_mode=projection_mode,
        )

    if overlap:
        stream = experts._routed_projection_stream
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)

        def part(mode):
            project(hidden_states, cache1, projection_mode=mode)
            _jit_split_activation_module().run_split_activation(
                cache1,
                cache2,
                sorted_token_ids,
                num_tokens_post_padded,
                block_size_m,
                _overlap_activation_blocks(device, block_size_m),
                mode == 2,
            )
            project(cache2, cache3, down=True, projection_mode=mode)

        part(2)
        with torch.cuda.stream(stream):
            part(1)
        current.wait_stream(stream)
    else:
        project(hidden_states, cache1)
        silu_and_mul(cache1, cache2, expert_ids=local_topk_ids.view(-1), expert_step=1)
        project(cache2, cache3, down=True)
    return cache3.view(num_tokens, topk, size_k), local_topk_ids


def experts_supported(
    experts, hidden_states, topk_scores, topk_ids, post_expert_norm, **kwargs
):
    if not hidden_states.is_cuda or not experts.use_marlin:
        return False
    return not (
        post_expert_norm is None
        or experts._expert_map is None
        or not _MIN_ROUTES <= topk_ids.numel() <= _MAX_ROUTES
        or experts.num_local_experts != 32
        or hidden_states.shape[1] != 4096
        or experts.intermediate_size_per_partition != 4096
        or topk_ids.shape[1] != 8
        or not hidden_states.is_contiguous()
        or hidden_states.data_ptr() % 16 != 0
        or hidden_states.dtype != torch.bfloat16
        or torch.cuda.get_device_capability(hidden_states.device)[0] != 9
    )


def decode_experts_enabled(experts, hidden_size: int, top_k: int) -> bool:
    if not (
        envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_DECODE_KERNEL.get()
        and experts._expert_map is not None
        and experts.num_local_experts == 32
        and experts.intermediate_size_per_partition == 4096
        and experts._sm_major == 9
        and experts.expert_tp_size == 1
    ):
        return False
    if hidden_size == 4096 and top_k == 8:
        builders = [functools.partial(_jit_scatter_module, torch.int32)]
        builders += [
            functools.partial(_jit_decode_module, block_size_m)
            for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES
        ]
        parallel_compile(builders)
        device = torch.device("cuda", torch.cuda.current_device())
        geometry = [
            _decode_geometry(device, bm)
            for bm in _MARLIN_BLOCK_SIZE_M_CANDIDATES
            if bm > 16
        ]
        overlap = getattr(experts, "_marlin_weight_overlap", True) and all(
            g[2] == 128 for g in geometry
        )
        if overlap:
            _jit_split_activation_module()
            overlap = all(
                _overlap_activation_blocks(device, bm) > 0
                for bm in _MARLIN_BLOCK_SIZE_M_CANDIDATES
                if bm > 16
            )
        experts._marlin_weight_overlap = bool(overlap)
    return True


def _exchange_output(experts, hidden_states):
    """The Muse Spark exchange's buffer for a large prefill result, else None."""
    allocator = getattr(experts, "_large_ar_output", None)
    if allocator is None:
        return None
    return allocator(hidden_states.shape[0], experts.hidden_size, hidden_states.dtype)


def _finalize_expert_outputs(
    experts,
    hidden_states,
    topk_scores,
    post_expert_norm,
    expert_outputs,
    local_topk_ids,
):
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    if experts._post_expert_norm is not post_expert_norm:
        experts.set_post_expert_norm(post_expert_norm)
    if experts._post_expert_norm_weight is not None:
        return fused_post_expert_norm_weighted_sum(
            expert_outputs,
            topk_scores,
            norm_weight=experts._post_expert_norm_weight,
            eps=experts._post_expert_norm_eps,
            weight_first=experts._post_expert_norm_weight_first,
            slot_expert_ids=local_topk_ids,
            out=_exchange_output(experts, hidden_states),
        )
    return finalize_identity_with_post_expert_norm(
        expert_outputs=expert_outputs,
        topk_scores=topk_scores,
        post_expert_norm=post_expert_norm,
        out_dtype=hidden_states.dtype,
        slot_expert_ids=local_topk_ids,
    )


def decode_experts_forward(
    experts,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    post_expert_norm: Optional[nn.Module],
    pre_expert_norm: Optional[nn.Module] = None,
    packed_topk_ids: Optional[torch.Tensor] = None,
    prepared_input=None,
    *,
    ar_workspace=None,
) -> torch.Tensor:
    if not experts_supported(
        experts, hidden_states, topk_scores, topk_ids, post_expert_norm
    ):
        return experts._forward_marlin(
            hidden_states,
            topk_scores,
            topk_ids,
            post_expert_norm,
            pre_expert_norm=pre_expert_norm,
        )

    if pre_expert_norm is not None and (
        type(pre_expert_norm) is not MuseSpark1xRMSNorm
        or pre_expert_norm._get_effective_weight() is None
        or pre_expert_norm._get_effective_weight().dtype != torch.bfloat16
        or not pre_expert_norm._get_effective_weight().is_contiguous()
        or pre_expert_norm._get_effective_weight().data_ptr() % 8 != 0
        or hidden_states.data_ptr() % 8 != 0
    ):
        return experts._forward_marlin(
            hidden_states,
            topk_scores,
            topk_ids,
            post_expert_norm,
            pre_expert_norm=pre_expert_norm,
        )
    expert_outputs, local_topk_ids = _marlin_expert_outputs(
        experts, hidden_states, topk_scores, topk_ids, pre_expert_norm
    )
    return _finalize_expert_outputs(
        experts,
        hidden_states,
        topk_scores,
        post_expert_norm,
        expert_outputs,
        local_topk_ids,
    )


@cache_once
def _jit_decode_module(bm):
    return load_jit(
        "nvfp4_marlin_moe_decode",
        str(bm),
        cuda_files=["moe/nvfp4_marlin_moe_decode.cuh"],
        extra_cuda_cflags=["-DSGLANG_MARLIN_LOCAL_SMALL_ROW"],
        cuda_wrappers=[
            ("decode_marlin", f"decode_marlin<{bm}>"),
            ("decode_geometry", f"device::decode_geometry::decode_geometry<{bm}>"),
            (
                "decode_overlap_registers",
                f"device::decode_marlin::decode_overlap_registers<{bm}>",
            ),
        ],
    )


@cache_once
def _decode_geometry(device, bm):
    value = _jit_decode_module(bm).decode_geometry(device.index)
    smem = value // 100000
    blocks = value % 100000 // 10
    index = value % 10
    if index == 1:
        return (64, 128, 128, blocks, smem)
    return (128, 128, 256, blocks, smem) if bm <= 16 else (64, 256, 256, blocks, smem)


def _decode_gemm(
    a,
    c,
    b,
    scales,
    global_scale,
    workspace,
    sorted_ids,
    expert_ids,
    counts,
    *,
    bm,
    top_k,
    aux_stream,
    projection_mode=None,
):
    tk, tn, nt, blocks, smem = _decode_geometry(a.device, bm)
    rows = max(bm, 16) + (16 if bm > 16 else 0)
    tmp = torch.empty(blocks * rows * tn, dtype=torch.float32, device=a.device)
    module = _jit_decode_module(bm)
    args = (
        a,
        b,
        c,
        tmp,
        scales,
        global_scale,
        workspace,
        sorted_ids,
        expert_ids,
        counts,
        top_k,
        tk,
        tn,
        nt,
        blocks,
        smem,
    )
    if projection_mode is not None:
        mode = projection_mode | (4 if top_k == 1 and projection_mode == 2 else 0)
        module.decode_marlin(*args, mode)
        return c
    if bm <= 16:
        module.decode_marlin(*args, 0)
    else:
        stream = aux_stream
        current = torch.cuda.current_stream(a.device)
        stream.wait_stream(current)
        module.decode_marlin(*args, 2)
        with torch.cuda.stream(stream):
            module.decode_marlin(*args, 1)
        current.wait_stream(stream)
    return c


@cache_once
def _overlap_activation_blocks(device, bm):
    nt = _decode_geometry(device, bm)[2]
    registers = _jit_decode_module(bm).decode_overlap_registers(nt)
    blocks = _jit_split_activation_module().overlap_activation_blocks(
        device.index, nt, registers
    )
    return blocks


@cache_once
def _jit_split_activation_module():
    return load_jit(
        "decode_split_activation",
        *make_cpp_args(torch.bfloat16, True),
        cuda_files=["moe/route_decode_split_activation.cuh"],
        extra_cuda_cflags=get_activation_cuda_cflags(),
        cuda_wrappers=[
            ("run_split_activation", "decode_split_activation::run_split_activation"),
            (
                "overlap_activation_blocks",
                "decode_split_activation::overlap_activation_blocks",
            ),
        ],
    )
