"""Fused MoE finalize + shared-expert add + equal-shard CP/TP ReduceScatter (SM100/SM103)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_FLAG_PHASES = 3
_DEFAULT_FLAG_STRIDE = 592
# 352 MiB holds 1-tile single-barrier CP ReduceScatter for T <= 32768, H = 6144, W = 8 (338.6 MiB).
_DEFAULT_WS_BYTES = 352 * 1024 * 1024
_COMPACT_WS_BYTES = 176 * 1024 * 1024
_MIN_FREE_HBM_FOR_DEFAULT_WS = 2 * 1024 * 1024 * 1024


class _CpFinalizeWorkspace(NamedTuple):
    ws_buf: torch.Tensor
    ws_hdl: Any
    peer_ws_ptrs: torch.Tensor
    fl_buf: torch.Tensor
    fl_hdl: Any
    peer_flag_ptrs: torch.Tensor
    cta_epochs: torch.Tensor
    ws_bytes: int
    flag_stride: int
    world_size: int
    rank: int
    device: torch.device
    verified_variants: frozenset[tuple[torch.dtype, int, bool]] = frozenset()
    pg: Any = None
    vote_t: Optional[torch.Tensor] = None


# Keyed by (group_key, device_index); None caches verified unavailability.
_WORKSPACES: dict[tuple[str, int], Optional[_CpFinalizeWorkspace]] = {}


def clear_cp_finalize_workspaces() -> None:
    """Release cached symmetric-memory workspaces (for tests or teardown)."""
    _WORKSPACES.clear()


@cache_once
def _jit_finalize_cp_rs_module(
    weight_dtype: torch.dtype,
    top_k: int,
    world_size: int,
    has_shared: bool,
) -> Module:
    if not is_cuda_sm(10):
        raise RuntimeError("moe_finalize_cp_reduce_scatter requires SM100/SM103")
    args = make_cpp_args(weight_dtype, top_k, world_size, has_shared)
    return load_jit(
        "moe_finalize_cp_reduce_scatter",
        *args,
        cuda_files=["moe/moe_finalize_cp_reduce_scatter.cuh"],
        cuda_wrappers=[("run", f"MoeFinalizeCpReduceScatterKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _group_process_group(group) -> Optional[dist.ProcessGroup]:
    return getattr(group, "device_group", None) or (
        group if isinstance(group, dist.ProcessGroup) else None
    )


def _group_key(group, pg: dist.ProcessGroup) -> str:
    return getattr(group, "unique_name", None) or pg.group_name


def get_or_create_cp_finalize_workspace(
    group,
    device: torch.device,
    *,
    allow_init: bool = True,
) -> Optional[_CpFinalizeWorkspace]:
    """Return a collectively-verified symmetric workspace for ``group`` on ``device``.

    Never runs collective initialization during CUDA Graph capture. When symmetric
    memory rendezvous fails on any rank, every rank caches ``None`` and falls back
    to the unfused finalize + NCCL ReduceScatter path.
    """
    if not is_cuda_sm(10, device):
        return None
    pg = _group_process_group(group)
    if pg is None:
        return None
    world_size = getattr(group, "world_size", None)
    if world_size is None:
        world_size = dist.get_world_size(pg)
    if world_size not in _SUPPORTED_WORLD_SIZES:
        return None

    key = (_group_key(group, pg), device.index if device.index is not None else 0)
    if key in _WORKSPACES:
        return _WORKSPACES[key]
    if not allow_init or torch.cuda.is_current_stream_capturing():
        return None

    rank = getattr(group, "rank_in_group", None)
    if rank is None:
        rank = dist.get_rank(pg)

    # Preallocate the collective vote channel before any workspace allocations so
    # an OOM on one rank cannot prevent voting before entering rendezvous.
    vote_t = torch.zeros(1, dtype=torch.int64, device=device)
    try:
        free_bytes = int(torch.cuda.mem_get_info(device)[0])
        local_flag_stride = min(
            _DEFAULT_FLAG_STRIDE,
            int(torch.cuda.get_device_properties(device).multi_processor_count) * 4,
        )
    except Exception:
        free_bytes = 0
        local_flag_stride = 0

    # Negotiate group-wide free HBM and resident CTA cap (identical launch geometry on all ranks).
    meta_t = torch.tensor(
        [free_bytes, local_flag_stride], dtype=torch.int64, device=device
    )
    dist.all_reduce(meta_t, op=dist.ReduceOp.MIN, group=pg)
    min_free = int(meta_t[0].item())
    flag_stride = int(meta_t[1].item())
    ws_bytes = (
        _DEFAULT_WS_BYTES
        if min_free >= _MIN_FREE_HBM_FOR_DEFAULT_WS
        else _COMPACT_WS_BYTES
    )
    if flag_stride <= 0 or min_free < ws_bytes * 2:
        _WORKSPACES[key] = None
        return None

    flag_u64 = _FLAG_PHASES * world_size * flag_stride

    # Phase 1: allocate both local symmetric buffers and local epoch counter BEFORE
    # any collective rendezvous, then vote uniformly so a single-rank alloc failure
    # never strands peers inside symm_mem.rendezvous.
    ws_buf = None
    fl_buf = None
    cta_epochs = None
    symm_mem = None
    local_ok = 0
    try:
        import torch.distributed._symmetric_memory as _symm_mem

        symm_mem = _symm_mem
        ws_buf = symm_mem.empty(ws_bytes, dtype=torch.uint8, device=device)
        fl_buf = symm_mem.empty(flag_u64, dtype=torch.int64, device=device)
        fl_buf.zero_()
        cta_epochs = torch.zeros(flag_stride, dtype=torch.int64, device=device)
        local_ok = 1
    except Exception as exc:
        logger.debug(
            "moe_finalize_cp_reduce_scatter local buffer alloc failed on rank=%s: %s",
            rank,
            exc,
        )
        ws_buf = None
        fl_buf = None
        cta_epochs = None
        local_ok = 0

    vote_t.fill_(local_ok)
    dist.all_reduce(vote_t, op=dist.ReduceOp.MIN, group=pg)
    if (
        int(vote_t.item()) != 1
        or ws_buf is None
        or fl_buf is None
        or cta_epochs is None
    ):
        _WORKSPACES[key] = None
        return None

    # Phase 2a: workspace symmetric rendezvous + uniform vote before entering flag rendezvous.
    ws_hdl = None
    ws_ok = 0
    try:
        ws_hdl = symm_mem.rendezvous(ws_buf, pg.group_name)
        ws_ok = 1
    except Exception as exc:
        logger.debug(
            "moe_finalize_cp_reduce_scatter ws rendezvous failed on rank=%s: %s",
            rank,
            exc,
        )
    vote_t.fill_(ws_ok)
    dist.all_reduce(vote_t, op=dist.ReduceOp.MIN, group=pg)
    if int(vote_t.item()) != 1 or ws_hdl is None:
        _WORKSPACES[key] = None
        return None

    # Phase 2b: flag symmetric rendezvous + uniform vote before entering peer pointer map.
    fl_hdl = None
    fl_ok = 0
    try:
        fl_hdl = symm_mem.rendezvous(fl_buf, pg.group_name)
        fl_ok = 1
    except Exception as exc:
        logger.debug(
            "moe_finalize_cp_reduce_scatter flag rendezvous failed on rank=%s: %s",
            rank,
            exc,
        )
    vote_t.fill_(fl_ok)
    dist.all_reduce(vote_t, op=dist.ReduceOp.MIN, group=pg)
    if int(vote_t.item()) != 1 or fl_hdl is None:
        _WORKSPACES[key] = None
        return None

    ws: Optional[_CpFinalizeWorkspace] = None
    map_ok = 0
    try:
        peer_ws_ptrs = torch.tensor(
            [
                ws_hdl.get_buffer(r, (ws_bytes,), torch.uint8).data_ptr()
                for r in range(world_size)
            ],
            dtype=torch.int64,
            device="cpu",
        )
        peer_flag_ptrs = torch.tensor(
            [
                fl_hdl.get_buffer(r, (flag_u64,), torch.int64).data_ptr()
                for r in range(world_size)
            ],
            dtype=torch.int64,
            device="cpu",
        )
        if bool((peer_ws_ptrs != 0).all()) and bool((peer_flag_ptrs != 0).all()):
            ws = _CpFinalizeWorkspace(
                ws_buf=ws_buf,
                ws_hdl=ws_hdl,
                peer_ws_ptrs=peer_ws_ptrs,
                fl_buf=fl_buf,
                fl_hdl=fl_hdl,
                peer_flag_ptrs=peer_flag_ptrs,
                cta_epochs=cta_epochs,
                ws_bytes=ws_bytes,
                flag_stride=flag_stride,
                world_size=world_size,
                rank=rank,
                device=device,
                pg=pg,
                vote_t=vote_t,
            )
            map_ok = 1
    except Exception as exc:
        logger.debug(
            "moe_finalize_cp_reduce_scatter peer pointer map failed on rank=%s: %s",
            rank,
            exc,
        )
        ws = None
        map_ok = 0

    vote_t.fill_(map_ok)
    dist.all_reduce(vote_t, op=dist.ReduceOp.MIN, group=pg)
    if int(vote_t.item()) != 1 or ws is None:
        _WORKSPACES[key] = None
        return None

    torch.cuda.synchronize(device)
    dist.barrier(group=pg)
    _WORKSPACES[key] = ws
    return ws


_VARIANT_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "torch.float32": torch.float32,
    "torch.bfloat16": torch.bfloat16,
}


def preinitialize_cp_finalize_workspace(
    group,
    device: torch.device,
    variants: tuple[tuple[torch.dtype, int, bool], ...] = (
        (torch.float32, 8, True),
        (torch.float32, 8, False),
    ),
) -> bool:
    """Collectively agree on common variants, allocate symmetric workspace, and verify JIT.

    Ranks exchange canonicalized variant signatures via ``all_gather_object`` BEFORE
    allocating any symmetric memory so an empty intersection or ineligible group reserves
    zero HBM. Only variants that compile cleanly on every rank are recorded in
    ``ws.verified_variants``; if none succeed uniformly, fusion is disabled group-wide.
    """
    if not is_cuda_sm(10, device):
        return False
    pg = _group_process_group(group)
    if pg is None:
        return False
    world_size = getattr(group, "world_size", None)
    if world_size is None:
        world_size = dist.get_world_size(pg)
    if world_size not in _SUPPORTED_WORLD_SIZES:
        return False
    key = (_group_key(group, pg), device.index if device.index is not None else 0)

    local_keys = sorted(
        {
            (str(weight_dtype), int(top_k), bool(has_shared))
            for weight_dtype, top_k, has_shared in variants
            if str(weight_dtype) in _VARIANT_DTYPE_BY_NAME and 1 <= int(top_k) <= 32
        }
    )
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, local_keys, group=pg)
    common_keys = sorted(
        set.intersection(*(set(item or ()) for item in gathered)) if gathered else set()
    )
    if not common_keys:
        _WORKSPACES[key] = None
        return False

    ws = get_or_create_cp_finalize_workspace(group, device, allow_init=True)
    if ws is None:
        return False

    verified: set[tuple[torch.dtype, int, bool]] = set(ws.verified_variants)
    vote_t = (
        ws.vote_t
        if ws.vote_t is not None
        else torch.zeros(1, dtype=torch.int64, device=device)
    )
    for dtype_name, top_k, has_shared in common_keys:
        weight_dtype = _VARIANT_DTYPE_BY_NAME[dtype_name]
        variant = (weight_dtype, top_k, has_shared)
        if variant in verified:
            continue
        ok = 0
        try:
            _jit_finalize_cp_rs_module(weight_dtype, top_k, ws.world_size, has_shared)
            ok = 1
        except Exception as exc:
            logger.debug(
                "moe_finalize_cp_reduce_scatter precompile failed for %s on rank=%s: %s",
                variant,
                ws.rank,
                exc,
            )
        vote_t.fill_(ok)
        dist.all_reduce(vote_t, op=dist.ReduceOp.MIN, group=pg)
        if int(vote_t.item()) == 1:
            verified.add(variant)

    if not verified:
        _WORKSPACES[key] = None
        return False

    _WORKSPACES[key] = ws._replace(
        verified_variants=frozenset(verified), pg=pg, vote_t=vote_t
    )
    return True


def _tensor_byte_range(t: torch.Tensor, rows: int, cols: int) -> tuple[int, int]:
    if rows <= 0 or cols <= 0:
        return (0, 0)
    start = int(t.data_ptr())
    span_elems = (rows - 1) * int(t.stride(0)) + cols
    return (start, start + span_elems * int(t.element_size()))


def _contig_byte_range(t: torch.Tensor, numel: int) -> tuple[int, int]:
    if numel <= 0:
        return (0, 0)
    start = int(t.data_ptr())
    return (start, start + numel * int(t.element_size()))


def _ranges_disjoint(a: tuple[int, int], b: tuple[int, int]) -> bool:
    if a[0] == a[1] or b[0] == b[1]:
        return True
    return a[1] <= b[0] or b[1] <= a[0]


def _workspace_disjoint(out_range: tuple[int, int], ws: _CpFinalizeWorkspace) -> bool:
    for buf, n in (
        (ws.ws_buf, ws.ws_bytes),
        (ws.fl_buf, _FLAG_PHASES * ws.world_size * ws.flag_stride),
        (ws.cta_epochs, ws.flag_stride),
    ):
        if buf is not None and buf.numel() > 0:
            buf_range = _contig_byte_range(buf, min(n, buf.numel()))
            if not _ranges_disjoint(out_range, buf_range):
                return False
    return True


def can_use_moe_finalize_cp_reduce_scatter(
    out: torch.Tensor,
    gemm2_out: torch.Tensor,
    permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared: Optional[torch.Tensor],
    top_k: int,
    world_size: int,
) -> bool:
    if (
        world_size not in _SUPPORTED_WORLD_SIZES
        or not 1 <= top_k <= 32
        or not out.is_cuda
        or not is_cuda_sm(10, out.device)
        or out.ndim != 2
        or gemm2_out.ndim != 2
        or out.dtype != torch.bfloat16
        or gemm2_out.dtype != torch.bfloat16
        or permuted_idx.dtype != torch.int32
        or expert_weights.dtype not in (torch.float32, torch.bfloat16)
    ):
        return False
    local_tokens, hidden = out.shape
    total_tokens = local_tokens * world_size
    if (
        local_tokens <= 0
        or hidden <= 0
        or hidden % 8 != 0
        or out.stride(1) != 1
        or out.stride(0) < hidden
        or out.stride(0) % 8 != 0
        or gemm2_out.shape[1] < hidden
        or gemm2_out.stride(1) != 1
        or gemm2_out.stride(0) < hidden
        or gemm2_out.stride(0) % 8 != 0
        or out.data_ptr() % 16 != 0
        or gemm2_out.data_ptr() % 16 != 0
        or out.device != gemm2_out.device
        or permuted_idx.device != out.device
        or expert_weights.device != out.device
        or not permuted_idx.is_contiguous()
        or not expert_weights.is_contiguous()
        or permuted_idx.numel() < total_tokens * top_k
        or expert_weights.numel() < total_tokens * top_k
    ):
        return False
    out_range = _tensor_byte_range(out, local_tokens, hidden)
    gemm2_range = _tensor_byte_range(gemm2_out, gemm2_out.shape[0], gemm2_out.shape[1])
    idx_range = _contig_byte_range(permuted_idx, total_tokens * top_k)
    weights_range = _contig_byte_range(expert_weights, total_tokens * top_k)
    if (
        not _ranges_disjoint(out_range, gemm2_range)
        or not _ranges_disjoint(out_range, idx_range)
        or not _ranges_disjoint(out_range, weights_range)
    ):
        return False
    if shared is not None:
        if (
            shared.ndim != 2
            or shared.dtype != torch.bfloat16
            or shared.device != out.device
            or shared.shape[0] < total_tokens
            or shared.shape[1] != hidden
            or shared.stride(1) != 1
            or shared.stride(0) < hidden
            or shared.stride(0) % 8 != 0
            or shared.data_ptr() % 16 != 0
        ):
            return False
        shared_range = _tensor_byte_range(shared, total_tokens, hidden)
        if not _ranges_disjoint(out_range, shared_range):
            return False
    return True


def _workspace_fits(ws: _CpFinalizeWorkspace, local_tokens: int, hidden: int) -> bool:
    num_chunks = hidden // 8
    col_blocks = (num_chunks + 127) // 128
    if col_blocks <= 0 or col_blocks > ws.flag_stride:
        return False
    max_rb = ws.flag_stride // col_blocks
    rb = min(max_rb, local_tokens, 96)
    if rb < 1:
        return False
    num_ctas = col_blocks * rb
    bytes_per_row_1phase = (ws.world_size - 1) * num_ctas * 128 * 16
    rows_1tile = (local_tokens + rb - 1) // rb
    return (
        rows_1tile * bytes_per_row_1phase <= ws.ws_bytes
        or 2 * bytes_per_row_1phase <= ws.ws_bytes
    )


def moe_finalize_cp_reduce_scatter(
    out: torch.Tensor,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    top_k: int,
    workspace: _CpFinalizeWorkspace,
    *,
    round_routed: bool = False,
) -> torch.Tensor:
    """Fused finalize + optional shared add + equal-shard ReduceScatter into ``out``."""
    total_tokens = out.shape[0] * workspace.world_size
    mod = _jit_finalize_cp_rs_module(
        expert_weights.dtype,
        top_k,
        workspace.world_size,
        shared_output is not None,
    )
    mod.run(
        out,
        gemm2_out.view(-1, gemm2_out.shape[-1]),
        expanded_idx_to_permuted_idx.view(-1)[: total_tokens * top_k],
        expert_weights.view(-1, top_k)[:total_tokens],
        shared_output,
        workspace.peer_ws_ptrs,
        workspace.peer_flag_ptrs,
        workspace.cta_epochs,
        workspace.rank,
        workspace.ws_bytes,
        workspace.flag_stride,
        round_routed,
    )
    return out


class CpFinalizeScatterTarget(NamedTuple):
    output: torch.Tensor
    workspace: _CpFinalizeWorkspace
    owned_output: bool = False

    def finalize(
        self, deferred, shared: Optional[torch.Tensor], *, round_routed: bool = False
    ) -> torch.Tensor:
        top_k = int(deferred.top_k)
        raw_rows = deferred.gemm2_out
        raw_indices = deferred.expanded_idx_to_permuted_idx
        raw_weights = deferred.expert_weights
        rows = (
            raw_rows
            if raw_rows.ndim == 2
            else (
                raw_rows.view(-1, raw_rows.shape[-1])
                if raw_rows.is_contiguous()
                else None
            )
        )
        indices = raw_indices.view(-1) if raw_indices.is_contiguous() else None
        weights = (
            raw_weights.view(-1, top_k)
            if raw_weights.is_contiguous()
            and top_k > 0
            and raw_weights.numel() % top_k == 0
            else None
        )
        total_tokens = self.output.shape[0] * self.workspace.world_size
        variant = (
            (weights.dtype, top_k, shared is not None) if weights is not None else None
        )
        local_ok = (
            rows is not None
            and indices is not None
            and weights is not None
            and variant in self.workspace.verified_variants
            and _workspace_fits(
                self.workspace, self.output.shape[0], self.output.shape[1]
            )
            and can_use_moe_finalize_cp_reduce_scatter(
                self.output,
                rows,
                indices,
                weights,
                shared,
                top_k,
                self.workspace.world_size,
            )
            and _workspace_disjoint(
                _tensor_byte_range(
                    self.output, self.output.shape[0], self.output.shape[1]
                ),
                self.workspace,
            )
        )
        if self.owned_output:
            # Targets created by prepare_cp_finalize_target own a fresh contiguous
            # output buffer (guaranteed disjoint from producer inputs and workspace);
            # both contiguous and 16B-aligned padded GEMM2/shared strides are accepted
            # directly under graph capture and eager execution.
            can_launch = local_ok
        elif (
            self.workspace.pg is None
            or not self.output.is_cuda
            or torch.cuda.is_current_stream_capturing()
        ):
            can_launch = False
        else:
            # Direct caller with an externally supplied output buffer: vote across the
            # group in eager mode so a single-rank alias/layout rejection never splits
            # ranks across fused vs fallback collectives.
            vote_t = (
                self.workspace.vote_t
                if self.workspace.vote_t is not None
                else torch.zeros(1, dtype=torch.int64, device=self.output.device)
            )
            vote_t.fill_(1 if local_ok else 0)
            dist.all_reduce(vote_t, op=dist.ReduceOp.MIN, group=self.workspace.pg)
            can_launch = int(vote_t.item()) == 1

        if not can_launch:
            # Fail closed: return the ordinary full-token partial so FfnExit runs
            # its original attn_cp_reduce_scatter_output collective.
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                finalize_flashinfer_trtllm_deferred_output,
            )

            if round_routed and shared is not None:
                routed = finalize_flashinfer_trtllm_deferred_output(deferred, None)
                return routed[:, : shared.shape[1]].add_(shared)
            return finalize_flashinfer_trtllm_deferred_output(deferred, shared)

        from sglang.srt.utils.log_utils import print_info_once

        print_info_once("Running fused MoE finalize and CP reduce-scatter.")
        return moe_finalize_cp_reduce_scatter(
            self.output,
            rows,
            indices[: total_tokens * top_k],
            weights[:total_tokens],
            shared,
            top_k,
            self.workspace,
            round_routed=round_routed,
        )


def prepare_cp_finalize_target(
    group,
    source: torch.Tensor,
) -> Optional[CpFinalizeScatterTarget]:
    """Prepare a fused finalize + CP ReduceScatter target for an equal-shard CP exit."""
    if (
        not isinstance(source, torch.Tensor)
        or not source.is_cuda
        or source.ndim != 2
        or source.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
    ):
        return None
    world_size = getattr(group, "world_size", 1)
    total_tokens, hidden = source.shape
    if (
        world_size not in _SUPPORTED_WORLD_SIZES
        or total_tokens <= 0
        or total_tokens % world_size != 0
        or hidden <= 0
        or hidden % 8 != 0
        or not is_cuda_sm(10, source.device)
    ):
        return None
    ws = get_or_create_cp_finalize_workspace(
        group,
        source.device,
        allow_init=False,
    )
    if (
        ws is None
        or not ws.verified_variants
        or not _workspace_fits(ws, total_tokens // world_size, hidden)
    ):
        return None
    output = torch.empty(
        (total_tokens // world_size, hidden),
        dtype=torch.bfloat16,
        device=source.device,
    )
    return CpFinalizeScatterTarget(output=output, workspace=ws, owned_output=True)
