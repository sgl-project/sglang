"""Fused gfx950 HIP kernels for DCP prefill KV and index-K gathering."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_KV_ROW_BYTES = 656
_INDEX_K_DIM = 128
_INDEX_K_ROW_BYTES = 132
_FP4_INDEX_K_ROW_BYTES = 68


class Fp4DcpGathered(NamedTuple):
    """Un-deinterleaved all-gathered FP4 index-K rank slabs [dcp_size * num_slots, 68]
    with compact [B + 1] request tables for zero-deinterleave prefill_filter_topk_fp4."""

    gathered: torch.Tensor
    req_kv_starts: torch.Tensor
    req_slot_starts: torch.Tensor
    num_slots: int
    num_rows: int
    dcp_size: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.num_rows, _FP4_INDEX_K_ROW_BYTES)

# Compact per-batch plan cache:
# (tuple(seq_lens), dcp_size, dcp_rank, device) ->
#   (req_kv_starts, req_slot_starts, owned_starts, owned_lens, num_slots, num_rows)
_COMPACT_PLAN_CACHE: dict = {}

# Per-batch sparse MLA DCP remap table cache:
# (tuple(seq_lens), tuple(extend_lens), T, dcp_size, device) ->
#   (dcp_kv_start, dcp_slot_base, dcp_mask, dcp_shift, num_slots)
_REMAP_PLAN_CACHE: dict = {}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "dcp_prefill_gather_hip",
        cuda_files=["dsa/dcp_prefill_gather_hip.cuh"],
        cuda_wrappers=[
            ("kv_gather_send", "DcpPrefillGatherHipKernel::kv_gather_send"),
            ("index_k_gather_send", "DcpPrefillGatherHipKernel::index_k_gather_send"),
            (
                "index_k_deinterleave_split",
                "DcpPrefillGatherHipKernel::index_k_deinterleave_split",
            ),
            (
                "fp4_index_k_gather_send",
                "DcpPrefillGatherHipKernel::fp4_index_k_gather_send",
            ),
            (
                "fp4_index_k_deinterleave",
                "DcpPrefillGatherHipKernel::fp4_index_k_deinterleave",
            ),
            (
                "cyclic_pack_indexer_inputs",
                "DcpPrefillGatherHipKernel::cyclic_pack_indexer_inputs",
            ),
            (
                "cyclic_pack_fp4_indexer_inputs",
                "DcpPrefillGatherHipKernel::cyclic_pack_fp4_indexer_inputs",
            ),
            (
                "cyclic_unshuffle_topk",
                "DcpPrefillGatherHipKernel::cyclic_unshuffle_topk",
            ),
        ],
    )


def compact_dcp_plan(
    seq_lens_cpu: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Tiny [B + 1] int32 prefix-sum tables for fused DCP send / recv kernels
    (avoids materializing O(sum(seq_lens)) send_idx / recv_idx tables)."""
    seq_tuple = tuple(int(x) for x in seq_lens_cpu.tolist())
    key = (seq_tuple, dcp_size, dcp_rank, device)
    cached = _COMPACT_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    B = len(seq_tuple)
    kv_starts_list = [0] * (B + 1)
    slot_starts_list = [0] * (B + 1)
    owned_starts_list = [0] * (B + 1)
    owned_lens_list = [0] * B
    for i, s in enumerate(seq_tuple):
        kv_starts_list[i + 1] = kv_starts_list[i] + s
        slots = (s + dcp_size - 1) // dcp_size
        slot_starts_list[i + 1] = slot_starts_list[i] + slots
        owned = max(0, (s - dcp_rank + dcp_size - 1) // dcp_size)
        owned_lens_list[i] = owned
        owned_starts_list[i + 1] = owned_starts_list[i] + owned
    num_rows = kv_starts_list[B]
    num_slots = slot_starts_list[B]
    # Pack all 4 small int32 arrays into one H2D copy.
    packed = torch.tensor(
        kv_starts_list + slot_starts_list + owned_starts_list + owned_lens_list,
        dtype=torch.int32,
        device=device,
    )
    o0 = 0
    o1 = o0 + B + 1
    o2 = o1 + B + 1
    o3 = o2 + B + 1
    plan = (
        packed[o0:o1],
        packed[o1:o2],
        packed[o2:o3],
        packed[o3 : o3 + B],
        num_slots,
        num_rows,
    )
    _COMPACT_PLAN_CACHE.clear()
    _COMPACT_PLAN_CACHE[key] = plan
    return plan


def dcp_sparse_mla_remap_plan(
    seq_lens_cpu: torch.Tensor,
    extend_seq_lens_cpu: list[int],
    num_q_tokens: int,
    dcp_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Per-query-token (dcp_kv_start, dcp_slot_base, dcp_mask, dcp_shift, num_slots)
    allowing sparse_mla_prefill_gfx950 to read directly from the un-deinterleaved
    all-gathered KV buffer [dcp_size * num_slots, 656]."""
    seq_tuple = tuple(int(x) for x in seq_lens_cpu.tolist())
    ext_tuple = tuple(int(x) for x in extend_seq_lens_cpu)
    key = (seq_tuple, ext_tuple, num_q_tokens, dcp_size, device)
    cached = _REMAP_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    B = len(seq_tuple)
    kv_starts_list = [0] * B
    slot_starts_list = [0] * B
    kv_acc = 0
    slot_acc = 0
    for i, s in enumerate(seq_tuple):
        kv_starts_list[i] = kv_acc
        slot_starts_list[i] = slot_acc
        kv_acc += s
        slot_acc += (s + dcp_size - 1) // dcp_size
    num_slots = slot_acc
    n_live = sum(ext_tuple)
    # Build on GPU from tiny [B] vectors via repeat_interleave (one H2D of 3*B ints).
    packed = torch.tensor(
        kv_starts_list + slot_starts_list + list(ext_tuple),
        dtype=torch.int32,
        device=device,
    )
    kv_s = packed[:B]
    sl_s = packed[B : 2 * B]
    ex_s = packed[2 * B : 3 * B]
    if n_live == num_q_tokens:
        dcp_kv_start = torch.repeat_interleave(kv_s, ex_s, output_size=n_live)
        dcp_slot_base = torch.repeat_interleave(sl_s, ex_s, output_size=n_live)
    else:
        dcp_kv_start = torch.zeros(num_q_tokens, dtype=torch.int32, device=device)
        dcp_slot_base = torch.zeros(num_q_tokens, dtype=torch.int32, device=device)
        if n_live > 0:
            dcp_kv_start[:n_live] = torch.repeat_interleave(
                kv_s, ex_s, output_size=n_live
            )
            dcp_slot_base[:n_live] = torch.repeat_interleave(
                sl_s, ex_s, output_size=n_live
            )
    dcp_mask = dcp_size - 1
    dcp_shift = dcp_size.bit_length() - 1
    plan = (dcp_kv_start, dcp_slot_base, dcp_mask, dcp_shift, num_slots)
    _REMAP_PLAN_CACHE.clear()
    _REMAP_PLAN_CACHE[key] = plan
    return plan


_DCP_KV_SEND_SLAB: dict[torch.device, torch.Tensor] = {}


def release_dcp_kv_send_slab(device: Optional[torch.device] = None) -> None:
    """Release cached DCP KV send scratch slab(s) so HIP empty_cache reclaims them."""
    if device is None:
        _DCP_KV_SEND_SLAB.clear()
    else:
        _DCP_KV_SEND_SLAB.pop(device, None)


def _get_dcp_kv_send_buf(device: torch.device, num_slots: int) -> torch.Tensor:
    need = num_slots * _KV_ROW_BYTES
    if need <= 32 * 1024 * 1024 or torch.cuda.is_current_stream_capturing():
        return torch.empty((num_slots, _KV_ROW_BYTES), dtype=torch.uint8, device=device)
    buf = _DCP_KV_SEND_SLAB.get(device)
    if buf is None or buf.numel() < need:
        _DCP_KV_SEND_SLAB.pop(device, None)
        del buf
        cap = max(512 * 1024 * 1024, ((need + 128 * 1024 * 1024 - 1) // (128 * 1024 * 1024)) * (128 * 1024 * 1024))
        buf = torch.empty((cap,), dtype=torch.uint8, device=device)
        _DCP_KV_SEND_SLAB[device] = buf
    return buf[:need].view(num_slots, _KV_ROW_BYTES)


def dcp_kv_gather_send_hip(
    kv_rows: torch.Tensor,
    row_ids: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
) -> tuple[torch.Tensor, int]:
    """Gather this rank's 656-B KV rows into [num_slots, 656] uint8 for all-gather."""
    _, slot_starts, owned_starts, _, num_slots, _ = compact_dcp_plan(
        seq_lens_cpu, dcp_size, dcp_rank, kv_rows.device
    )
    send_out = _get_dcp_kv_send_buf(kv_rows.device, num_slots)
    if num_slots > 0:
        if row_ids.dtype != torch.int64 or not row_ids.is_contiguous():
            row_ids = row_ids.to(torch.int64).contiguous()
        _jit_module().kv_gather_send(
            kv_rows, row_ids, slot_starts, owned_starts, send_out
        )
    return send_out, num_slots


def dcp_index_k_gather_all_hip(
    index_buf: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    dcp_group,
    dcp_size: int,
    dcp_rank: int,
    page_size: int,
    preshuffle: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused DCP prefill index-K gather: paged send gather -> all_gather ->
    de-interleave + split directly into contiguous (k_fp8 [N, 128], k_scale [N, 4]) uint8."""
    device = index_buf.device
    req_kv_starts, req_slot_starts, _, owned_lens, num_slots, num_rows = (
        compact_dcp_plan(seq_lens_cpu, dcp_size, dcp_rank, device)
    )
    if num_rows == 0 or num_slots == 0:
        return (
            torch.empty((0, _INDEX_K_DIM), dtype=torch.uint8, device=device),
            torch.empty((0, 4), dtype=torch.uint8, device=device),
        )
    bt = block_table
    if bt.dtype != torch.int32 or not bt.is_contiguous():
        bt = bt.to(torch.int32).contiguous()
    send_bytes = num_slots * _INDEX_K_DIM + ((num_slots * 4 + 127) & ~127)
    send_buf = torch.empty((send_bytes,), dtype=torch.uint8, device=device)
    mod = _jit_module()
    mod.index_k_gather_send(
        index_buf,
        bt,
        req_slot_starts,
        owned_lens,
        send_buf,
        int(page_size),
        int(num_slots),
        1 if preshuffle else 0,
    )
    gathered = torch.empty((dcp_size * send_bytes,), dtype=torch.uint8, device=device)
    # 132 % 4 == 0: pass as float32 so small/medium batches (<= 16 MiB) take AITER custom AG.
    dcp_group.all_gather_into_tensor(
        gathered.view(torch.float32), send_buf.view(torch.float32)
    )
    k_out = torch.empty((num_rows, _INDEX_K_DIM), dtype=torch.uint8, device=device)
    s_out = torch.empty((num_rows, 4), dtype=torch.uint8, device=device)
    mod.index_k_deinterleave_split(
        gathered,
        req_kv_starts,
        req_slot_starts,
        k_out,
        s_out,
        int(num_slots),
        int(dcp_size),
    )
    return k_out, s_out


def dcp_fp4_index_k_gather_raw_hip(
    payload_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    dcp_group,
    dcp_size: int,
    dcp_rank: int,
    page_keys: int,
) -> Fp4DcpGathered:
    """Fused DCP prefill FP4 index-K gather: paged HIP gather -> all_gather into
    un-deinterleaved [dcp_size * num_slots, 68] rank slabs (zero send/recv copies)."""
    device = payload_buf.device
    req_kv_starts, req_slot_starts, _, owned_lens, num_slots, num_rows = (
        compact_dcp_plan(seq_lens_cpu, dcp_size, dcp_rank, device)
    )
    if num_rows == 0 or num_slots == 0:
        return Fp4DcpGathered(
            gathered=torch.empty((0, _FP4_INDEX_K_ROW_BYTES), dtype=torch.uint8, device=device),
            req_kv_starts=req_kv_starts,
            req_slot_starts=req_slot_starts,
            num_slots=0,
            num_rows=0,
            dcp_size=dcp_size,
        )
    bt = block_table
    if bt.dtype != torch.int32 or not bt.is_contiguous():
        bt = bt.to(torch.int32).contiguous()
    send_buf = torch.empty(
        (num_slots, _FP4_INDEX_K_ROW_BYTES), dtype=torch.uint8, device=device
    )
    _jit_module().fp4_index_k_gather_send(
        payload_buf.contiguous(),
        scale_buf.contiguous(),
        bt,
        req_slot_starts,
        owned_lens,
        send_buf,
        int(page_keys),
        int(num_slots),
    )
    if dcp_size == 1:
        gathered = send_buf
    else:
        gathered = torch.empty(
            (dcp_size * num_slots, _FP4_INDEX_K_ROW_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        # 68 % 4 == 0: pass as float32 so small/medium batches take AITER custom AG.
        dcp_group.all_gather_into_tensor(
            gathered.view(torch.float32), send_buf.view(torch.float32)
        )
    return Fp4DcpGathered(
        gathered=gathered,
        req_kv_starts=req_kv_starts,
        req_slot_starts=req_slot_starts,
        num_slots=num_slots,
        num_rows=num_rows,
        dcp_size=dcp_size,
    )


def dcp_fp4_index_k_gather_deinterleaved_hip(
    payload_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    dcp_group,
    dcp_size: int,
    dcp_rank: int,
    page_keys: int,
) -> torch.Tensor:
    """Fused DCP prefill FP4 index-K gather returning contiguous [num_rows, 68] uint8."""
    raw = dcp_fp4_index_k_gather_raw_hip(
        payload_buf,
        scale_buf,
        block_table,
        seq_lens_cpu,
        dcp_group,
        dcp_size,
        dcp_rank,
        page_keys,
    )
    if raw.num_rows == 0 or raw.dcp_size == 1:
        return raw.gathered[: raw.num_rows]
    out = torch.empty(
        (raw.num_rows, _FP4_INDEX_K_ROW_BYTES),
        dtype=torch.uint8,
        device=raw.gathered.device,
    )
    _jit_module().fp4_index_k_deinterleave(
        raw.gathered,
        raw.req_kv_starts,
        raw.req_slot_starts,
        out,
        int(raw.num_slots),
        int(raw.dcp_size),
    )
    return out


CYCLIC_INDEXER_TILE = 32


def dcp_cyclic_split_plan(
    q_offset: int, dcp_size: int, dcp_rank: int, tile: int = CYCLIC_INDEXER_TILE
) -> tuple[int, int, int]:
    """Return ``(row_per, row_slot, my_rows)`` for block-cyclic DCP row splitting.

    Rank ``dcp_rank`` owns every ``dcp_size``-th tile of ``tile`` consecutive
    query rows, keeping intra-tile K-cache reuse for ``prefill_filter_topk``
    while eliminating 1.8x-3.0x straggler stalls across causal triangles and
    mixed-length LPM prefill batches.
    """
    num_tiles = (q_offset + tile - 1) // tile
    tiles_per_rank = (num_tiles + dcp_size - 1) // dcp_size
    row_per = tiles_per_rank * tile
    row_slot = dcp_rank * row_per
    full_tiles = q_offset // tile
    rem = q_offset - full_tiles * tile
    full_for_rank = (
        (full_tiles - dcp_rank + dcp_size - 1) // dcp_size
        if full_tiles > dcp_rank
        else 0
    )
    my_rows = full_for_rank * tile + (
        rem if (rem > 0 and (full_tiles % dcp_size) == dcp_rank) else 0
    )
    return row_per, row_slot, my_rows


def dcp_cyclic_pack_indexer_inputs_hip(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    seq_lens_expanded: torch.Tensor,
    offsets: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    my_rows: int,
    tile: int = CYCLIC_INDEXER_TILE,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Pack this rank's block-cyclic tiles into contiguous indexer inputs."""
    device = q_fp8.device
    q_dtype = q_fp8.dtype
    _, h, d = q_fp8.shape
    w_cols = weights.shape[1]
    q_in_u8 = q_fp8.contiguous().view(torch.uint8).view(q_fp8.shape[0], h * d)
    w_in = weights.contiguous()
    ks_in = ks.contiguous()
    ke_in = ke.contiguous()
    seq_in = seq_lens_expanded.contiguous()
    off_in = offsets.contiguous()

    q_out_u8 = torch.empty((my_rows, h * d), dtype=torch.uint8, device=device)
    w_out = torch.empty((my_rows, w_cols), dtype=torch.float32, device=device)
    ks_out = torch.empty((my_rows,), dtype=torch.int32, device=device)
    ke_out = torch.empty((my_rows,), dtype=torch.int32, device=device)
    seq_out = torch.empty((my_rows,), dtype=torch.int32, device=device)
    off_out = torch.empty((my_rows,), dtype=torch.int32, device=device)

    _jit_module().cyclic_pack_indexer_inputs(
        q_in_u8,
        w_in,
        ks_in,
        ke_in,
        seq_in,
        off_in,
        q_out_u8,
        w_out,
        ks_out,
        ke_out,
        seq_out,
        off_out,
        int(dcp_size),
        int(dcp_rank),
        int(tile),
    )
    return (
        q_out_u8.view(q_dtype).view(my_rows, h, d),
        w_out,
        ks_out,
        ke_out,
        seq_out,
        off_out,
    )


def dcp_cyclic_pack_fp4_indexer_inputs_hip(
    q_fp4,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    seq_lens_expanded: torch.Tensor,
    offsets: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    my_rows: int,
    tile: int = CYCLIC_INDEXER_TILE,
):
    """Pack this rank's block-cyclic tiles for MXFP4 prefill indexer inputs."""
    from sglang.kernels.ops.attention.dsa.fp4_index_hip import Fp4IndexQuery

    device = q_fp4.device
    qp = q_fp4.payload.contiguous()
    qs = q_fp4.scale.contiguous()
    _, h, d = qp.shape
    qs_tail = qs.shape[1:]
    qs_row_bytes = qs.numel() // qs.shape[0]
    w_in = weights.contiguous()
    w_dtype = w_in.dtype
    w_tail = w_in.shape[1:]
    w_row_bytes = (w_in.numel() // w_in.shape[0]) * w_in.element_size()

    qp_out_u8 = torch.empty((my_rows, h * d), dtype=torch.uint8, device=device)
    qs_out_u8 = torch.empty((my_rows, qs_row_bytes), dtype=torch.uint8, device=device)
    w_out_u8 = torch.empty((my_rows, w_row_bytes), dtype=torch.uint8, device=device)
    ks_out = torch.empty((my_rows,), dtype=torch.int32, device=device)
    ke_out = torch.empty((my_rows,), dtype=torch.int32, device=device)
    seq_out = torch.empty((my_rows,), dtype=torch.int32, device=device)
    off_out = torch.empty((my_rows,), dtype=torch.int32, device=device)

    _jit_module().cyclic_pack_fp4_indexer_inputs(
        qp.view(torch.uint8).view(qp.shape[0], h * d),
        qs.view(torch.uint8).view(qs.shape[0], qs_row_bytes),
        w_in.view(torch.uint8).view(w_in.shape[0], w_row_bytes),
        ks.contiguous(),
        ke.contiguous(),
        seq_lens_expanded.contiguous(),
        offsets.contiguous(),
        qp_out_u8,
        qs_out_u8,
        w_out_u8,
        ks_out,
        ke_out,
        seq_out,
        off_out,
        int(dcp_size),
        int(dcp_rank),
        int(tile),
    )
    return (
        Fp4IndexQuery(
            qp_out_u8.view(qp.dtype).view(my_rows, h, d),
            qs_out_u8.view(qs.dtype).view(my_rows, *qs_tail),
        ),
        w_out_u8.view(w_dtype).view(my_rows, *w_tail),
        ks_out,
        ke_out,
        seq_out,
        off_out,
    )


def dcp_cyclic_slice_cpu_tensor(
    t: torch.Tensor,
    q_offset: int,
    dcp_size: int,
    dcp_rank: int,
    tile: int = CYCLIC_INDEXER_TILE,
) -> torch.Tensor:
    """Block-cyclic slice of a 1D CPU tensor matching ``dcp_cyclic_pack_indexer_inputs_hip``."""
    # Build one strided view of the rank's tiles. The indexer calls this on
    # each dense prefill layer, even when reusing the batch's FP4 schedules.
    start = dcp_rank * tile
    if start >= q_offset:
        return t[:0]
    stride = dcp_size * tile
    rows = t[start:q_offset]
    if rows.numel() <= stride:
        return rows[:tile].clone(memory_format=torch.contiguous_format)

    blocks = rows.unfold(0, tile, stride)
    # unfold drops a partial tile. Only the rank owning it has 0 < tail < tile.
    tail = rows.numel() % stride
    if 0 < tail < tile:
        return torch.cat((blocks.reshape(-1), rows[-tail:]))
    return blocks.clone(memory_format=torch.contiguous_format).view(-1)


def dcp_cyclic_unshuffle_topk_hip(
    gathered: torch.Tensor,
    out: torch.Tensor,
    dcp_size: int,
    row_per: int,
    tile: int = CYCLIC_INDEXER_TILE,
) -> None:
    """Scatter gathered ``[dcp_size * row_per, topk]`` int32 back to row order ``out``."""
    _jit_module().cyclic_unshuffle_topk(
        gathered, out, int(dcp_size), int(row_per), int(tile)
    )
