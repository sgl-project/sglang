"""DP-attention MoE collectives and NVFP4 packed-row helpers for Muse Spark."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication.muse_spark_gemm_ag import muse_workspace
from sglang.srt.layers.dp_attention import (
    can_use_dp_reduce_scatter,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_local_dp_buffer,
    is_dp_max_padding,
    world_dp_gather_enabled,
)
from sglang.srt.utils import is_cpu

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceLease,
    )

logger = logging.getLogger(__name__)
_is_cpu = is_cpu()

# PDL helps small/medium grids (<=1024 rows) and regresses on larger grids due
# to CTA contention with dependent kernels (verified on GB300).
_PDL_MAX_ROWS = 1024

_MNNVL_LEASE: Optional[WorkspaceLease] = None
_MNNVL_FAILED_LEASE: Optional[WorkspaceLease] = None
_MNNVL_REGISTERED_GROUP: Optional[object] = None
_MNNVL_PUSH_TUNING: Optional[object] = None
_MNNVL_NUM_SM: int = 0


def get_dp_mnnvl_lease() -> Optional[WorkspaceLease]:
    """Return the TP ``muse_workspace`` lease registered with ``sp_collective``."""
    global _MNNVL_LEASE, _MNNVL_FAILED_LEASE, _MNNVL_REGISTERED_GROUP
    global _MNNVL_PUSH_TUNING, _MNNVL_NUM_SM
    if _is_cpu or not torch.cuda.is_available():
        return None
    lease = muse_workspace()
    if lease is _MNNVL_LEASE:
        return lease
    if (
        lease is None
        or lease is _MNNVL_FAILED_LEASE
        or not (2 <= lease.world_size <= 16)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    from sglang.kernels.ops.communication import sp_collective
    from sglang.srt.layers.communication import k3_ar_fusion

    try:
        if k3_ar_fusion.enabled():
            if not k3_ar_fusion.register_sp_collective_comm():
                _MNNVL_FAILED_LEASE = lease
                return None
            _MNNVL_REGISTERED_GROUP = lease.group
        elif lease.group is not _MNNVL_REGISTERED_GROUP:
            sp_collective.register_comm(
                lease.get_communicator, world_size=lease.world_size
            )
            _MNNVL_REGISTERED_GROUP = lease.group
        sp_collective._jit_module(lease.world_size)
    except Exception as exc:
        logger.warning("MuseSpark DP MNNVL setup failed: %s", exc)
        _MNNVL_FAILED_LEASE = lease
        return None

    _MNNVL_NUM_SM = torch.cuda.get_device_properties(lease.device).multi_processor_count
    _MNNVL_PUSH_TUNING = sp_collective.Tuning(num_blocks=_MNNVL_NUM_SM, block_size=256)
    _MNNVL_LEASE = lease
    return lease


def can_mnnvl_direct_ag(lease: Optional[WorkspaceLease]) -> bool:
    return bool(
        lease is not None
        and lease.has_multicast
        and lease.data.pull_buffers is not None
        and lease.data.pull_mc
        and lease.capacity.pull_bytes > 0
    )


def _mnnvl_all_gather(
    lease: WorkspaceLease, local: torch.Tensor, global_len: int
) -> Optional[torch.Tensor]:
    local_bytes = local.numel() * local.element_size()
    if (
        not can_mnnvl_direct_ag(lease)
        or local_bytes == 0
        or local_bytes % 16 != 0
        or global_len != lease.world_size * local.shape[0]
        or lease.world_size * local_bytes > int(lease.capacity.pull_bytes)
    ):
        return None
    from sglang.kernels.ops.communication import sp_collective

    max_pull = max(1, min(_MNNVL_NUM_SM, int(lease.capacity.semaphores)))
    num_blocks = min(max_pull, 64, max(1, (local_bytes // 16 + 511) // 512))
    out_bf16 = lease.data.pull_buffers[lease.rank][
        : lease.world_size * local_bytes
    ].view(torch.bfloat16)
    sp_collective.all_gather_direct(
        lease.world_size,
        local.view(torch.bfloat16),
        out_bf16,
        output_mc_ptr=int(lease.data.pull_mc),
        tuning=sp_collective.Tuning(num_blocks=num_blocks, block_size=256),
    )
    # Safe to return a view into pull_buffers: stream ordering and the next
    # collective's arrive-before-write barrier prevent premature overwrite.
    return out_bf16.view(local.dtype).view(global_len, local.shape[1])


def _mnnvl_reduce_scatter(
    lease: WorkspaceLease, global_output: torch.Tensor, local_len: int
) -> Optional[torch.Tensor]:
    local_bytes = local_len * global_output.shape[1] * global_output.element_size()
    if (
        _MNNVL_PUSH_TUNING is None
        or global_output.dtype != torch.bfloat16
        or not global_output.is_contiguous()
        or global_output.shape[0] != lease.world_size * local_len
        or not (0 < local_bytes <= int(lease.capacity.push_slot_bytes))
        or local_bytes % 16 != 0
    ):
        return None
    from sglang.kernels.ops.communication import sp_collective

    local_out = global_output.new_empty((local_len, global_output.shape[1]))
    sp_collective.reduce_scatter_res(
        lease.world_size, global_output, local_out, tuning=_MNNVL_PUSH_TUNING
    )
    return local_out


@dataclass(frozen=True)
class DpGatherSpec:
    """Resolved DP-attention gather/reduce configuration for one MoE forward."""

    forward_batch: object
    tp_group: object
    lease: Optional[WorkspaceLease]
    use_mnnvl: bool
    is_max_len: bool
    global_len: int
    expert_hidden_size: int
    top_k: int
    gather_nvfp4: bool
    packed_only: bool
    has_pts: bool
    apply_bf16_norm: bool


def build_dp_gather_spec(
    moe,
    hidden_states: torch.Tensor,
    forward_batch,
    *,
    parallel,
    global_len: int,
    local_len: int,
    capturer_active: bool,
) -> DpGatherSpec:
    is_max_len = (
        forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
    )
    lease = get_dp_mnnvl_lease()
    use_mnnvl = (
        lease is not None
        and is_max_len
        and parallel.tp_size == parallel.attn_dp_size
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and not world_dp_gather_enabled()
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[0] == local_len
        and local_len > 0
        and global_len == lease.world_size * local_len
    )
    use_marlin = moe.nvfp4_checkpoint and bool(moe.experts.use_marlin)
    packed_only = (
        not _is_cpu
        and moe.moe_tp_size == 1
        and not capturer_active
        and (not use_marlin if moe.nvfp4_checkpoint else bool(moe.experts.use_trtllm))
    )
    gather_nvfp4 = (
        moe.nvfp4_checkpoint
        and not use_marlin
        and not _is_cpu
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and moe.moe_tp_size == 1
        and parallel.attn_tp_size == 1
        and moe.expert_hidden_size % 256 == 0
    )
    has_pts = gather_nvfp4 and bool(moe.experts.quant_config.use_per_token_activation)
    apply_bf16_norm = (
        not gather_nvfp4
        and moe.pre_expert_norm is not None
        and (not moe.nvfp4_checkpoint or use_marlin)
    )
    return DpGatherSpec(
        forward_batch=forward_batch,
        tp_group=parallel.tp_group,
        lease=lease,
        use_mnnvl=use_mnnvl,
        is_max_len=is_max_len,
        global_len=global_len,
        expert_hidden_size=moe.expert_hidden_size,
        top_k=moe.top_k,
        gather_nvfp4=gather_nvfp4,
        packed_only=packed_only,
        has_pts=has_pts,
        apply_bf16_norm=apply_bf16_norm,
    )


def dp_all_gather(
    local: torch.Tensor,
    spec: DpGatherSpec,
    *,
    use_symm_mem: bool = True,
) -> torch.Tensor:
    """Gather ``local`` across DP ranks via MNNVL direct AG or dp_gather_replicate."""
    local = local.contiguous()
    if spec.use_mnnvl and spec.lease is not None:
        out = _mnnvl_all_gather(spec.lease, local, spec.global_len)
        if out is not None:
            return out

    with use_symmetric_memory(
        spec.tp_group, disabled=not (use_symm_mem and is_dp_max_padding())
    ):
        global_buf = torch.empty(
            (spec.global_len, local.shape[1]), dtype=local.dtype, device=local.device
        )
    dp_gather_replicate(global_buf, local, spec.forward_batch)
    return global_buf


def dp_reduce_scatter_expert_output(
    output: torch.Tensor,
    spec: DpGatherSpec,
    *,
    parallel,
    local_len: int,
    needs_reduce: bool,
) -> torch.Tensor:
    """Reduce expert partial sums and return this DP rank's local rows."""
    expert_hidden = output.shape[1]
    if not needs_reduce:
        local_out = get_local_dp_buffer(spec.tp_group, hidden_size=expert_hidden)
        dp_scatter(local_out, output, spec.forward_batch)
        return local_out

    if spec.use_mnnvl and spec.lease is not None:
        mnnvl_out = _mnnvl_reduce_scatter(spec.lease, output, local_len)
        if mnnvl_out is not None:
            return mnnvl_out

    if (
        spec.is_max_len
        and can_use_dp_reduce_scatter()
        and output.shape[0] == parallel.attn_dp_size * local_len
        and output.shape[0] % parallel.tp_size == 0
    ):
        local_out = get_local_dp_buffer(spec.tp_group, hidden_size=expert_hidden)
        dp_reduce_scatter_tensor(local_out, output)
        return local_out

    output = tensor_model_parallel_all_reduce(output)
    local_out = get_local_dp_buffer(spec.tp_group, hidden_size=expert_hidden)
    dp_scatter(local_out, output, spec.forward_batch)
    return local_out


def pack_routing(
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    packed_topk_ids: torch.Tensor,
    *,
    packed_only: bool,
) -> torch.Tensor:
    if packed_only:
        return packed_topk_ids.to(torch.int32).contiguous()
    return torch.cat(
        [
            topk_ids.to(torch.int32),
            topk_scores.float().view(torch.int32),
            packed_topk_ids.to(torch.int32),
        ],
        dim=1,
    ).contiguous()


def unpack_routing(
    global_routing: torch.Tensor, *, top_k: int, packed_only: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if packed_only:
        return global_routing.view(torch.float32), global_routing, global_routing
    return (
        global_routing[:, top_k : 2 * top_k].contiguous().view(torch.float32),
        global_routing[:, :top_k].contiguous(),
        global_routing[:, 2 * top_k :].contiguous(),
    )


@triton.jit
def _nvfp4_dp_rows_kernel(
    buf_ptr,
    fp4_ptr,
    sf_ptr,
    rt_ptr,
    pts_ptr,
    FP4_I32: tl.constexpr,
    SF_I32: tl.constexpr,
    RT_I32: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_FP4: tl.constexpr,
    BLOCK_SF: tl.constexpr,
    BLOCK_RT: tl.constexpr,
    HAS_PTS: tl.constexpr,
    IS_PACK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    buf = buf_ptr + row * ROW_I32

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    for start in tl.static_range(0, FP4_I32, BLOCK_FP4):
        offs = start + tl.arange(0, BLOCK_FP4)
        m = offs < FP4_I32
        if IS_PACK:
            tl.store(buf + offs, tl.load(fp4_ptr + row * FP4_I32 + offs, mask=m), mask=m)
        else:
            tl.store(fp4_ptr + row * FP4_I32 + offs, tl.load(buf + offs, mask=m), mask=m)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    for start in tl.static_range(0, SF_I32, BLOCK_SF):
        offs = start + tl.arange(0, BLOCK_SF)
        m = offs < SF_I32
        if IS_PACK:
            tl.store(
                buf + FP4_I32 + offs, tl.load(sf_ptr + row * SF_I32 + offs, mask=m), mask=m
            )
        else:
            tl.store(
                sf_ptr + row * SF_I32 + offs, tl.load(buf + FP4_I32 + offs, mask=m), mask=m
            )

    rt_base = FP4_I32 + SF_I32
    for start in tl.static_range(0, RT_I32, BLOCK_RT):
        offs = start + tl.arange(0, BLOCK_RT)
        m = offs < RT_I32
        if IS_PACK:
            tl.store(
                buf + rt_base + offs, tl.load(rt_ptr + row * RT_I32 + offs, mask=m), mask=m
            )
        else:
            tl.store(
                rt_ptr + row * RT_I32 + offs, tl.load(buf + rt_base + offs, mask=m), mask=m
            )

    tail = rt_base + RT_I32
    if HAS_PTS:
        if IS_PACK:
            tl.store(buf + tail, tl.load(pts_ptr + row))
        else:
            tl.store(pts_ptr + row, tl.load(buf + tail))
        tail = tail + 1

    if IS_PACK and tail < ROW_I32:
        pad = tl.arange(0, 4)
        tl.store(buf + tail + pad, tl.zeros((4,), dtype=tl.int32), mask=(tail + pad) < ROW_I32)


def _nvfp4_layout(
    expert_hidden_size: int, top_k: int, *, packed_only: bool, has_pts: bool
):
    fp4_i32 = expert_hidden_size // 8
    sf_i32 = expert_hidden_size // 64
    rt_i32 = top_k if packed_only else 3 * top_k
    row_i32 = ((fp4_i32 + sf_i32 + rt_i32 + int(has_pts) + 3) // 4) * 4
    return fp4_i32, sf_i32, rt_i32, row_i32


def _launch_nvfp4_dp_rows(
    num_rows: int,
    buf: torch.Tensor,
    fp4: torch.Tensor,
    sf: torch.Tensor,
    rt: torch.Tensor,
    pts: torch.Tensor,
    *,
    fp4_i32: int,
    sf_i32: int,
    rt_i32: int,
    row_i32: int,
    has_pts: bool,
    is_pack: bool,
) -> None:
    if num_rows == 0:
        return
    use_pdl = is_arch_support_pdl() and num_rows <= _PDL_MAX_ROWS
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _nvfp4_dp_rows_kernel[(num_rows,)](
        buf,
        fp4,
        sf,
        rt,
        pts,
        FP4_I32=fp4_i32,
        SF_I32=sf_i32,
        RT_I32=rt_i32,
        ROW_I32=row_i32,
        BLOCK_FP4=min(512, triton.next_power_of_2(fp4_i32)),
        BLOCK_SF=min(256, triton.next_power_of_2(sf_i32)),
        BLOCK_RT=min(256, triton.next_power_of_2(max(4, rt_i32))),
        HAS_PTS=has_pts,
        IS_PACK=is_pack,
        USE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )


def pack_nvfp4_dp_rows(
    hs_fp4: torch.Tensor,
    hs_scale: torch.Tensor,
    packed_topk_ids: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    per_token_scale: Optional[torch.Tensor],
    *,
    expert_hidden_size: int,
    top_k: int,
    packed_only: bool,
    has_pts: bool,
) -> torch.Tensor:
    """Pack NVFP4 activations, routing, and optional scale into 16B-aligned rows."""
    num_rows = hs_fp4.shape[0]
    fp4_i32, sf_i32, rt_i32, row_i32 = _nvfp4_layout(
        expert_hidden_size, top_k, packed_only=packed_only, has_pts=has_pts
    )
    out = torch.empty((num_rows, row_i32), dtype=torch.int32, device=hs_fp4.device)
    if num_rows == 0:
        return out

    rt = pack_routing(topk_scores, topk_ids, packed_topk_ids, packed_only=packed_only)
    pts = (
        per_token_scale.to(torch.float32).contiguous().view(torch.int32)
        if has_pts and per_token_scale is not None
        else rt
    )
    _launch_nvfp4_dp_rows(
        num_rows,
        out,
        hs_fp4.contiguous().view(torch.int32),
        hs_scale.contiguous().view(torch.uint8).view(torch.int32),
        rt,
        pts,
        fp4_i32=fp4_i32,
        sf_i32=sf_i32,
        rt_i32=rt_i32,
        row_i32=row_i32,
        has_pts=has_pts,
        is_pack=True,
    )
    return out


def unpack_nvfp4_dp_rows(
    global_packed: torch.Tensor,
    *,
    expert_hidden_size: int,
    top_k: int,
    packed_only: bool,
    has_pts: bool,
):
    """Unpack 16B-aligned DP rows into contiguous NVFP4 activations and routing."""
    num_rows, device = global_packed.shape[0], global_packed.device
    fp4_i32, sf_i32, rt_i32, row_i32 = _nvfp4_layout(
        expert_hidden_size, top_k, packed_only=packed_only, has_pts=has_pts
    )
    buf = global_packed.contiguous().view(torch.int32).view(num_rows, row_i32)
    fp4_out = torch.empty((num_rows, fp4_i32), dtype=torch.int32, device=device)
    sf_out = torch.empty((num_rows, sf_i32), dtype=torch.int32, device=device)
    rt_out = torch.empty((num_rows, rt_i32), dtype=torch.int32, device=device)
    pts_out = (
        torch.empty((num_rows,), dtype=torch.int32, device=device)
        if has_pts
        else rt_out
    )
    _launch_nvfp4_dp_rows(
        num_rows,
        buf,
        fp4_out,
        sf_out,
        rt_out,
        pts_out,
        fp4_i32=fp4_i32,
        sf_i32=sf_i32,
        rt_i32=rt_i32,
        row_i32=row_i32,
        has_pts=has_pts,
        is_pack=False,
    )
    global_fp4 = fp4_out.view(torch.uint8).view(num_rows, expert_hidden_size // 2)
    global_sf = (
        sf_out.view(torch.uint8)
        .view(torch.float8_e4m3fn)
        .view(num_rows, expert_hidden_size // 16)
    )
    global_pts = pts_out.view(torch.float32) if has_pts else None
    scores, ids, packed_rt = unpack_routing(
        rt_out, top_k=top_k, packed_only=packed_only
    )
    return global_fp4, global_sf, global_pts, scores, ids, packed_rt


def dp_gather_expert_inputs(
    spec: DpGatherSpec,
    expert_input: torch.Tensor,
    prepared_input,
    topk_scores: Optional[torch.Tensor],
    topk_ids: Optional[torch.Tensor],
    packed_topk_ids: Optional[torch.Tensor],
):
    """Gather local expert activations and routing across DP ranks."""
    device = expert_input.device
    if topk_scores is None:
        topk_scores = torch.empty((0, spec.top_k), dtype=torch.float32, device=device)
        topk_ids = torch.empty((0, spec.top_k), dtype=torch.int32, device=device)
        packed_topk_ids = torch.empty((0, spec.top_k), dtype=torch.int32, device=device)

    if spec.gather_nvfp4:
        if prepared_input is None:
            hs_fp4 = torch.empty(
                (0, spec.expert_hidden_size // 2), dtype=torch.uint8, device=device
            )
            hs_scale = torch.empty(
                (0, spec.expert_hidden_size // 16),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            pts = (
                torch.empty((0,), dtype=torch.float32, device=device)
                if spec.has_pts
                else None
            )
        else:
            hs_fp4, hs_scale, pts = prepared_input
        local_packed = pack_nvfp4_dp_rows(
            hs_fp4,
            hs_scale,
            packed_topk_ids,
            topk_ids,
            topk_scores,
            pts,
            expert_hidden_size=spec.expert_hidden_size,
            top_k=spec.top_k,
            packed_only=spec.packed_only,
            has_pts=spec.has_pts,
        )
        global_packed = dp_all_gather(local_packed, spec)
        g_fp4, g_sf, g_pts, g_scores, g_ids, g_packed = unpack_nvfp4_dp_rows(
            global_packed,
            expert_hidden_size=spec.expert_hidden_size,
            top_k=spec.top_k,
            packed_only=spec.packed_only,
            has_pts=spec.has_pts,
        )
        return (
            expert_input.new_empty((spec.global_len, 0)),
            (g_fp4, g_sf, g_pts),
            g_scores,
            g_ids,
            g_packed,
        )

    # Gather routing first so the much larger activation AG can return a direct
    # view into pull_buffers without cloning.
    local_rt = pack_routing(
        topk_scores, topk_ids, packed_topk_ids, packed_only=spec.packed_only
    )
    g_rt = dp_all_gather(local_rt, spec, use_symm_mem=False)
    if spec.packed_only and spec.use_mnnvl:
        g_rt = g_rt.clone()
    g_scores, g_ids, g_packed = unpack_routing(
        g_rt, top_k=spec.top_k, packed_only=spec.packed_only
    )
    g_act = dp_all_gather(expert_input, spec)
    return g_act, None, g_scores, g_ids, g_packed
