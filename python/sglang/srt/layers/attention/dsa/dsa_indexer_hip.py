"""ROCm DSA index-K sharding and shared-request target-verify logits."""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsa import (
    aiter_paged_mqa_logits_persistent_schedule,
    aiter_paged_mqa_logits_verify,
)
from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.utils import is_gfx95_supported, print_info_once

logger = logging.getLogger(__name__)

_is_gfx95 = is_gfx95_supported()


class _PerForwardMemo:
    """Layers run in increasing layer_id order; a repeated or lower ID, or a new
    key, starts a new forward. Graph capture records the first layer's compute."""

    def __init__(self) -> None:
        self._key: Optional[Tuple[Any, ...]] = None
        self._last_layer_id = -1
        self._value: Optional[torch.Tensor] = None

    def get(
        self,
        key: Tuple[Any, ...],
        layer_id: int,
        compute: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        if key != self._key or layer_id <= self._last_layer_id:
            self._key = key
            self._value = compute()
        self._last_layer_id = layer_id
        return self._value


# Index-K write slots and paged-logits lengths of this DCP rank.
_dcp_local_store_loc = _PerForwardMemo()
# Target verify on the shared-index-K path: each request's full length and page-table row.
_verify_request_lens = _PerForwardMemo()
_verify_request_block_tables = _PerForwardMemo()
# FP4 index-K logits: each request's page-table row and its first query row
_fp4_request_block_tables = _PerForwardMemo()
_fp4_query_starts = _PerForwardMemo()
# Generic paged-logits path: per-row work table balanced over the real lengths.
_paged_logits_schedule = _PerForwardMemo()
# DCP target-verify shared-K logits: per-request page schedule shared across layers.
_dcp_verify_mqa_schedule = _PerForwardMemo()


def _localize_store_loc(
    out_loc: torch.Tensor, dcp_size: int, dcp_rank: int
) -> torch.Tensor:
    # Widened slot s lives on rank s % N at local row s // N; -1 skips the write.
    owned = (out_loc >= 0) & (out_loc % dcp_size == dcp_rank)
    return torch.where(owned, out_loc // dcp_size, -1)


def dcp_local_store_loc(
    forward_batch, layer_id: int, out_loc: torch.Tensor, dcp_size: int, dcp_rank: int
) -> torch.Tensor:
    """This rank's index-K rows for the widened write locs, -1 where AITER's store skips."""
    return _dcp_local_store_loc.get(
        key=(id(forward_batch), out_loc.data_ptr(), out_loc.shape),
        layer_id=layer_id,
        compute=lambda: _localize_store_loc(out_loc, dcp_size, dcp_rank),
    )


def store_fp4_index_k(
    forward_batch, pool, layer_id: int, key, dcp_size: int, dcp_rank: int
) -> None:
    """The MXFP4 index-K store: this DCP rank's rows of the batch's keys."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    out_loc = forward_batch.out_cache_loc
    if dcp_size > 1:
        out_loc = dcp_local_store_loc(
            forward_batch, layer_id, out_loc, dcp_size, dcp_rank
        )
    fp4_index_hip.store_fp4_index_k(
        key, *pool.get_index_k_fp4_buffers(layer_id), out_loc.contiguous()
    )


def dcp_paged_logits_grid(dcp_size: int, rows: int) -> dict:
    """AITER grid knobs for the DCP decode / verify paged logits on gfx950: four times
    the resident workgroups on half the chunk. On MI350X at DCP8, ~15k local keys a
    row: 72 rows 23.3 -> 14.0 us, 96 rows 29.5 -> 18.3 us. A key's score never spans
    chunks, so every row's logits are the same bits. Larger batches keep the
    defaults."""
    if dcp_size > 1 and 0 < rows <= 128:
        return {"WavePerEU": 8, "ChunkK": 128}
    return {}


def paged_logits_persistent_schedule(
    forward_batch, layer_id: int, lens: torch.Tensor, max_seq_len: int, **grid
) -> torch.Tensor:
    """The aiter persistent schedule for one query row per entry of lens, shared by the
    forward's layers; ``grid`` as the logits call's."""
    return _paged_logits_schedule.get(
        key=(id(forward_batch), lens.data_ptr(), lens.shape, max_seq_len)
        + tuple(grid.items()),
        layer_id=layer_id,
        compute=lambda: aiter_paged_mqa_logits_persistent_schedule(
            lens, max_seq_len, **grid
        ),
    )


def verify_shares_index_k(
    forward_batch,
    q_fp8: torch.Tensor,
    block_tables: torch.Tensor,
    page_size: int,
    q_offset: int,
    B: int,
    next_n: int,
    dcp_size: int,
) -> bool:
    # Verify rows come next_n per request with a page-table row each, unpadded.
    return (
        dcp_size == 1
        and forward_batch.forward_mode.is_target_verify()
        and next_n >= 2
        and q_fp8.shape[0] == q_offset == B * next_n
        and page_size == 64
        and block_tables.shape[0] >= q_offset
    )


def verify_paged_mqa_logits(
    forward_batch,
    layer_id: int,
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_seq_len: int,
    q_offset: int,
    B: int,
    next_n: int,
    kv_block_size: int,
) -> torch.Tensor:
    """Target-verify logits with each request's draft rows side by side over its
    index-K, where verify_shares_index_k holds."""
    print_info_once(
        "DSA indexer: target-verify logits run each request's "
        f"{next_n} draft rows side by side over its index-K"
    )
    # A request's last row carries its full length; its page table rows repeat.
    key = (id(forward_batch), q_offset, next_n)
    request_lens = _verify_request_lens.get(
        key=key,
        layer_id=layer_id,
        compute=lambda: lens.reshape(-1)[next_n - 1 : q_offset : next_n].contiguous(),
    )
    request_block_tables = _verify_request_block_tables.get(
        key=key,
        layer_id=layer_id,
        compute=lambda: block_tables[:q_offset:next_n].contiguous(),
    )
    return aiter_paged_mqa_logits_verify(
        q_fp8,
        kv_cache_fp8,
        weights,
        request_lens,
        request_block_tables,
        max_seq_len,
        q_offset=q_offset,
        B=B,
        next_n=next_n,
        kv_block_size=kv_block_size,
    )


def dcp_verify_shares_index_k(
    forward_batch,
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    block_tables: torch.Tensor,
    page_size: int,
    q_offset: int,
    B: int,
    next_n: int,
    dcp_size: int,
) -> bool:
    """Whether DCP target-verify rows share per-request preshuffled 64-key
    index-K pages and can run the gfx950 shared-K HIP kernel."""
    from sglang.kernels.ops.attention.dsa.dcp_verify_paged_mqa_logits_hip import (
        HEAD_DIM,
        MAX_BATCH_SIZE,
        NUM_HEADS,
        PAGE_SIZE,
        SUPPORTED_NEXT_N,
    )

    return (
        _is_gfx95
        and dcp_size > 1
        and forward_batch.forward_mode.is_target_verify()
        and 1 <= B <= MAX_BATCH_SIZE
        and next_n in SUPPORTED_NEXT_N
        and q_offset == B * next_n
        and q_fp8.shape[0] >= q_offset
        and tuple(q_fp8.shape[1:]) == (NUM_HEADS, HEAD_DIM)
        and q_fp8.dtype == torch.float8_e4m3fn
        and weights.shape[0] >= q_offset
        and weights.shape[1] == NUM_HEADS
        and weights.dtype == torch.float32
        and page_size == PAGE_SIZE
        and block_tables.shape[0] >= q_offset
        and block_tables.shape[1] > 0
        and kv_cache_fp8.is_contiguous()
    )


def dcp_verify_paged_mqa_logits(
    forward_batch,
    layer_id: int,
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    row_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_seq_len: int,
    B: int,
    next_n: int,
) -> torch.Tensor:
    """Shared-K preshuffled FP8 paged MQA logits for DCP target-verify on gfx950."""
    from sglang.kernels.ops.attention.dsa.dcp_verify_paged_mqa_logits_hip import (
        build_dcp_verify_mqa_schedule,
        dcp_verify_paged_mqa_logits_hip,
    )

    print_info_once(
        f"DSA indexer: gfx950 shared-K DCP target-verify logits (next_n={next_n})"
    )
    rl = row_lens.contiguous()
    schedule = _dcp_verify_mqa_schedule.get(
        key=(id(forward_batch), row_lens.data_ptr(), B, next_n, max_seq_len),
        layer_id=layer_id,
        compute=lambda: build_dcp_verify_mqa_schedule(rl, B, next_n, max_seq_len),
    )
    return dcp_verify_paged_mqa_logits_hip(
        q_fp8,
        kv_cache_fp8,
        weights,
        rl,
        block_tables,
        max_seq_len,
        B=B,
        next_n=next_n,
        schedule=schedule,
    )


# ---- the monokernel's K3.1 indexer (--enable-amd-monokernel, gfx950, no rope)


def hist_topk_workspace(indexer, config):
    """The monokernel's K3.1 indexer (no rope, its own projections): the paged logits
    with their histogram and the top-k in one launch (gfx950). Preallocate the
    workspace before pools are sized, or return None where it does not run."""
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )
    from sglang.srt.runtime_context import get_exec

    if not (
        aiter_can_use_preshuffle_paged_mqa()
        and indexer.skip_rope
        and get_exec().kernel.enable_amd_monokernel
        and not indexer.use_gfx950_fused_indexer
        and not indexer.fp4_index_k
    ):
        return None

    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
    from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
        _WORKSPACES,
        HEAD_DIM,
        INDEX_TOPK,
        N_HEADS,
        _workspace_key,
        prealloc_workspace,
        supported_hardware,
    )
    from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width

    if not (
        supported_hardware()
        and indexer.head_dim == HEAD_DIM
        and indexer.n_heads == N_HEADS
        and indexer.index_topk == INDEX_TOPK
        and indexer.num_init_tokens == 0
        and indexer.num_local_tokens == 0
    ):
        return None
    max_positions = getattr(config, "max_position_embeddings", 0) or 0
    if not max_positions or loader.modules_or_none() is None:
        return None
    # the req_to_token row width, then 4 more pages of slack
    req_to_token_row_width = get_req_to_token_row_width(max_positions)
    max_cols = (-(-req_to_token_row_width // 64) + 4) * 64
    device = torch.device("cuda", torch.cuda.current_device())
    prealloc_workspace(device=device, max_cols=max_cols, fp8_dtype=fp8_dtype)
    workspace = _WORKSPACES.get(_workspace_key(device, fp8_dtype))
    if workspace is not None:
        print_info_once("DSA indexer: gfx950 logits+histogram and one-launch top-k")
    return workspace


def init_indexer_hip(indexer, config) -> None:
    """Indexer.__init__'s AITER parts, after the gfx950 fused indexer's gate (which
    hist_topk_workspace reads)."""
    from sglang.srt.layers.attention.dsa.indexer_prologue_hip import (
        make_rocm_nope_prologue,
    )
    from sglang.srt.runtime_context import get_exec

    # MXFP4 index-K (Kimi-K3.1 on gfx950, DCP1 or DCP-sharded); the pool checks the setup
    indexer.fp4_index_k = get_exec().kernel.enable_dsa_fp4_indexer
    # gfx950 decode / verify / DCP1-FP4 draft-extend prologue of the NoPE indexer
    if _is_gfx95:
        indexer.rocm_nope_prologue = make_rocm_nope_prologue(indexer)
    if indexer.fp4_index_k:
        if indexer.rocm_nope_prologue is None:
            raise ValueError(
                "--enable-dsa-fp4-indexer requires a gfx950 NoPE DSA indexer with "
                "bf16 head gate and 128-dim head/block (e.g. Kimi-K3.1)"
            )
        if indexer.apply_hadamard:
            raise ValueError(
                "--enable-dsa-fp4-indexer requires index_apply_hadamard=False "
                "(RocmNoPEPrologue does not apply Hadamard rotation)"
            )
        if indexer.n_heads <= 0 or indexer.n_heads % 16 != 0 or indexer.n_heads > 64:
            raise ValueError(
                "--enable-dsa-fp4-indexer requires index_n_heads to be a positive "
                f"multiple of 16 up to 64, got {indexer.n_heads}"
            )
        # FP4 decode/verify uses fp4_topk_paged; skip allocating the FP8 hist-topk workspace.
        indexer._hist_topk = None
    else:
        indexer._hist_topk = hist_topk_workspace(indexer, config)
    # pick the prefill logits kernel now, not inside a graph capture
    _prefill_mqa_logits_fn()
    # pre-load gfx950 shared-K DCP verify logits module outside graph capture
    if (
        _is_gfx95
        and not indexer.fp4_index_k
        and indexer.n_heads == 32
        and indexer.head_dim == 128
    ):
        from sglang.kernels.ops.attention.dsa.dcp_verify_paged_mqa_logits_hip import (
            warm_dcp_verify_paged_mqa_logits,
        )

        warm_dcp_verify_paged_mqa_logits()
    indexer._filter_topk = _filter_topk_supported(indexer)
    if indexer._filter_topk:
        from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip

        # build the JIT modules at load, not in the first long prefill
        prefill_filter_topk_hip.build()


def hist_topk_paged(
    indexer, ws, forward_batch, layer_id, q_fp8, weights, seqlens, metadata
):
    """The paged logits and top-k as the gfx950 fused indexer's last two launches
    (physical page_size=1 slots, -1 padded, as metadata.topk_transform), or None
    for the standard path."""
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
    from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
        INDEX_TOPK,
        MAX_ROWS,
        PAGE_SIZE,
    )
    from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    mode = forward_batch.forward_mode
    if not (mode.is_decode_or_idle() or mode.is_target_verify()):
        return None
    if metadata.force_unfused_topk:
        return None
    pool = get_token_to_kv_pool()
    if pool.index_page_size != PAGE_SIZE or isinstance(
        pool, LayerSplitDSATokenToKVPool
    ):
        return None
    rows = q_fp8.shape[0]
    page_table_64 = metadata.get_page_table_64()
    seqlens = seqlens.reshape(-1)
    if not (1 <= rows <= MAX_ROWS) or seqlens.shape[0] != rows:
        return None
    if tuple(q_fp8.shape[1:]) != (indexer.n_heads, indexer.head_dim) or tuple(
        weights.shape
    ) != (rows, indexer.n_heads):
        return None  # an indexer TP split of the heads
    if (
        page_table_64 is None
        or page_table_64.shape[0] == 0
        or not page_table_64.is_contiguous()
        or page_table_64.dtype != torch.int32
        or seqlens.dtype != torch.int32
    ):
        return None
    n_pt, blocks = page_table_64.shape
    if blocks * PAGE_SIZE > ws.max_cols:
        return None
    _, _, logits_mod, topk_mod = loader.modules()
    kv_read = indexer._get_index_k_read_buffer(pool, layer_id).view(fp8_dtype)

    # TP-row-sharded DCP=1 hist+topk: all ranks in attn_tp_group hold identical
    # full index-K cache and query rows. Each rank scores ceil(rows / tp) rows
    # (1 row/rank at c1/c4 L=8 -> 8x less KV/logit traffic and LDS page-table
    # window k_scatter<2>) and gathers [tp * slot, 2048] int32 via custom AG.
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.runtime_context import get_parallel

    attn_tp_group = None
    if rows >= 2 and not is_cp_active(forward_batch):
        try:
            grp = get_parallel().attn_tp_group
            if grp is not None and grp.world_size > 1:
                attn_tp_group = grp
        except Exception:
            attn_tp_group = None

    if n_pt < rows and rows % n_pt:
        return None
    if attn_tp_group is not None:
        tp_size = attn_tp_group.world_size
        tp_rank = attn_tp_group.rank_in_group
        slot = (rows + tp_size - 1) // tp_size
        # Uniform workspace validation across all TP ranks before any collective.
        if n_pt < rows and slot > 1 and rows * blocks > ws.page_table.numel():
            return None
        r0 = tp_rank * slot
        r1 = min(r0 + slot, rows)
        my_rows = max(0, r1 - r0)
        buf = torch.empty(
            (tp_size * slot, INDEX_TOPK), dtype=torch.int32, device=q_fp8.device
        )
        if my_rows > 0:
            if n_pt < rows:
                k_per_req = rows // n_pt
                req0 = r0 // k_per_req
                req1 = (r1 - 1) // k_per_req
                if my_rows == 1:
                    # Single row: zero-copy view of its request's page table.
                    my_pt = page_table_64[req0 : req0 + 1]
                elif req0 == req1:
                    my_pt = ws.page_table[: my_rows * blocks].view(my_rows, blocks)
                    my_pt.copy_(page_table_64[req0 : req0 + 1].expand(my_rows, blocks))
                elif r0 % k_per_req == 0 and my_rows % k_per_req == 0:
                    n_req_here = my_rows // k_per_req
                    my_pt = ws.page_table[: my_rows * blocks].view(my_rows, blocks)
                    my_pt.view(n_req_here, k_per_req, blocks).copy_(
                        page_table_64[req0 : req0 + n_req_here].unsqueeze(1)
                    )
                else:
                    dst = ws.page_table[: rows * blocks].view(rows, blocks)
                    dst.view(n_pt, k_per_req, blocks).copy_(page_table_64.unsqueeze(1))
                    my_pt = dst[r0:r1]
            else:
                my_pt = page_table_64[r0:r1]
            if my_rows == 1:
                blocks_per_row = 192
                g_per_row = 192
            elif my_rows == 2:
                blocks_per_row = 128
                g_per_row = 128
            elif my_rows <= 4:
                blocks_per_row = 64
                g_per_row = 64
            else:
                blocks_per_row = loader.LOGITS_BLOCKS_PER_ROW
                g_per_row = loader.TOPK_G
            logits = ws.logits[:my_rows, : blocks * PAGE_SIZE]
            my_q = q_fp8[r0:r1].contiguous()
            my_w = weights[r0:r1].contiguous()
            my_sl = seqlens[r0:r1]

            def _run_local(dst_out: torch.Tensor) -> None:
                logits_mod.logits_hist(
                    my_q,
                    kv_read,
                    my_w,
                    my_sl,
                    my_pt,
                    logits,
                    ws.ghist[:my_rows],
                    blocks_per_row,
                )
                topk_mod.topk_transform(
                    logits,
                    my_sl,
                    my_pt,
                    dst_out,
                    ws.ghist[:my_rows],
                    ws.cursor[:my_rows],
                    ws.cand_idx[:my_rows],
                    ws.cand_val[:my_rows],
                    g_per_row,
                    PAGE_SIZE,
                )
        else:
            def _run_local(dst_out: torch.Tensor) -> None:
                pass

        from sglang.kernels.ops.attention.dsa.dsa_ll_allgather_hip import (
            dsa_ll_allgather_topk,
            get_or_create_dsa_ll_ag_comm,
        )

        ll_comm = get_or_create_dsa_ll_ag_comm(attn_tp_group, q_fp8.device)
        if ll_comm is not None and slot <= ll_comm.max_slots:
            if my_rows > 0:
                _run_local(buf[r0:r1])
            dsa_ll_allgather_topk(ll_comm, buf, slot)
            return buf if tp_size * slot == rows else buf[:rows]

        buf_f32 = buf.view(torch.float32)
        slot_f32 = buf[r0 : r0 + slot].view(torch.float32)

        def _stage(staged_f32: torch.Tensor, _src: torch.Tensor) -> None:
            if my_rows > 0:
                _run_local(staged_f32.view(torch.int32)[:my_rows])

        if not attn_tp_group.aiter_all_gather_staged(buf_f32, slot_f32, _stage):
            if my_rows > 0:
                _run_local(buf[r0:r1])
            attn_tp_group.all_gather_into_tensor(buf_f32, slot_f32)
        return buf if tp_size * slot == rows else buf[:rows]

    # draft rows share their request's table: broadcast into the workspace
    if n_pt < rows:
        if rows % n_pt or rows * blocks > ws.page_table.numel():
            return None
        dst = ws.page_table[: rows * blocks].view(rows, blocks)
        dst.view(n_pt, rows // n_pt, blocks).copy_(page_table_64.unsqueeze(1))
        page_table_64 = dst
    else:
        page_table_64 = page_table_64[:rows]
    logits = ws.logits[:rows, : blocks * PAGE_SIZE]
    out = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=q_fp8.device)
    logits_mod.logits_hist(
        q_fp8,
        kv_read,
        weights.contiguous(),
        seqlens,
        page_table_64,
        logits,
        ws.ghist[:rows],
        loader.LOGITS_BLOCKS_PER_ROW,
    )
    topk_mod.topk_transform(
        logits,
        seqlens,
        page_table_64,
        out,
        ws.ghist[:rows],
        ws.cursor[:rows],
        ws.cand_idx[:rows],
        ws.cand_val[:rows],
        loader.TOPK_G,
        PAGE_SIZE,
    )
    return out


def fuse_index_k_norm(indexer, forward_batch) -> bool:
    """Whether this call's index-K store also applies k_norm (one launch)."""
    from sglang.srt.layers.attention.dsa.dsa_indexer import _index_k_dcp
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.layernorm import LayerNorm
    from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    kn = indexer.k_norm
    mode = forward_batch.forward_mode
    if not (
        indexer.skip_rope
        and indexer.bf16_head_gate
        and not indexer.fp4_index_k
        and not indexer.use_dsa_indexer_fusion
        and not indexer.use_aiter_fused_fp8_writer
        and indexer.head_dim == 128
        and indexer.block_size == 128
        and indexer.scale_fmt == "ue8m0"
        and isinstance(kn, LayerNorm)
        and kn.use_bias
        and kn.elementwise_affine
        and kn.weight.dtype == torch.float32
        and kn.bias.dtype == torch.float32
        and (mode.is_decode_or_idle() or mode.is_target_verify())
        and not is_cp_active(forward_batch)
        and (
            _index_k_dcp()[0] == 1
            or (
                # DCP-sharded index-K: the fused store writes this rank's rows
                # (_index_k_store_slots), as AITER's store does
                not indexer.fp4_index_k
            )
        )
    ):
        return False
    pool = get_token_to_kv_pool()
    return pool.index_page_size in (16, 32, 64) and not isinstance(
        pool, LayerSplitDSATokenToKVPool
    )


def _index_k_store_slots(forward_batch, layer_id: int) -> torch.Tensor:
    """The fused index-K store's slots: out_cache_loc, or under a DCP-sharded
    index-K this rank's local rows (-1 skips), the locs AITER's store takes in
    Indexer._write_index_k_cache."""
    from sglang.srt.layers.attention.dsa.dsa_indexer import _index_k_dcp

    dcp_size, dcp_rank = _index_k_dcp()
    out_loc = forward_batch.out_cache_loc
    if dcp_size > 1:
        out_loc = dcp_local_store_loc(
            forward_batch, layer_id, out_loc, dcp_size, dcp_rank
        )
    return out_loc.contiguous()


def store_index_k_prenorm(indexer, forward_batch, layer_id: int, key) -> None:
    """Indexer._store_index_k_cache for k_norm's input: k_norm(key) quantized into
    the preshuffled FP8 index-K cache, one launch."""
    from sglang.kernels.ops.attention.dsa.index_k_norm_store import index_k_norm_store
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    pool = get_token_to_kv_pool()
    if hasattr(pool, "invalidate_index_buffer_for_layer"):
        pool.invalidate_index_buffer_for_layer(layer_id)
    if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
        return
    kn = indexer.k_norm
    index_k_norm_store(
        key,
        kn.weight,
        kn.bias,
        kn.variance_epsilon,
        pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype),
        _index_k_store_slots(forward_batch, layer_id),
        page_size=pool.index_page_size,
    )


def store_index_k_prenorm_and_q_gate(
    indexer, forward_batch, layer_id: int, key, query, gate
) -> Tuple[torch.Tensor, torch.Tensor]:
    """store_index_k_prenorm, then indexer_q_quant_head_gate, as one launch."""
    from sglang.kernels.ops.attention.dsa.head_gate import (
        indexer_front,
        indexer_q_quant_head_gate,
    )
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    query = query.view(-1, indexer.n_heads, indexer.head_dim)
    pool = get_token_to_kv_pool()
    if hasattr(pool, "invalidate_index_buffer_for_layer"):
        pool.invalidate_index_buffer_for_layer(layer_id)
    if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
        return indexer_q_quant_head_gate(
            query, gate, indexer.softmax_scale, indexer.scale_fmt
        )
    kn = indexer.k_norm
    from sglang.srt.mem_cache.memory_pool import take_deferred_dsa_kv_store

    return indexer_front(
        query,
        gate,
        indexer.softmax_scale,
        indexer.scale_fmt,
        key,
        kn.weight,
        kn.bias,
        kn.variance_epsilon,
        pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype),
        _index_k_store_slots(forward_batch, layer_id),
        # the attention's MLA KV write, when its layer deferred it here
        mla_kv_store=take_deferred_dsa_kv_store(),
        page_size=pool.index_page_size,
    )


def _fp4_fixed_table_cols(block_tables: torch.Tensor, *, forward_mode) -> int:
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    attn_backend = get_attn_backend()
    if isinstance(attn_backend, TboAttnBackend):
        attn_backend = attn_backend.primary
    if isinstance(attn_backend, HybridLinearAttnBackend):
        attn_backend = attn_backend.full_attn_backend
    if isinstance(attn_backend, HybridAttnBackend):
        attn_backend = attn_backend._select_backend(forward_mode)
    if not isinstance(attn_backend, DeepseekSparseAttnBackend):
        return block_tables.shape[1]
    # The HIP decode graphs' real table has a column per real_page_span tokens of req_to_token;
    # eager DCP1 batches take that width too, since it selects the AITER row-group variant.
    span = attn_backend.real_page_span
    return max(
        block_tables.shape[1],
        (attn_backend.req_to_token.shape[1] + span - 1) // span,
    )


def fp4_request_rows(
    forward_batch,
    layer_id: int,
    block_tables: torch.Tensor,
    q_offset: int,
    next_n: int,
    match_decode_graph_width: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Each request's page-table row (dense, as AITER's row-group logits index it) and
    the start of its ``next_n`` query rows."""
    key = (
        id(forward_batch),
        q_offset,
        next_n,
        block_tables.shape[1],
        match_decode_graph_width,
    )

    def _build_tables() -> torch.Tensor:
        cols = (
            _fp4_fixed_table_cols(block_tables, forward_mode=forward_batch.forward_mode)
            if match_decode_graph_width
            else block_tables.shape[1]
        )
        base = block_tables[:q_offset:next_n]
        if cols == base.shape[1] and base.stride(0) == cols and base.is_contiguous():
            return base
        padded = torch.empty(
            (base.shape[0], cols), dtype=base.dtype, device=base.device
        )
        padded[:, : base.shape[1]] = base
        if cols > base.shape[1]:
            padded[:, base.shape[1] :].zero_()
        return padded

    tables = _fp4_request_block_tables.get(
        key=key,
        layer_id=layer_id,
        compute=_build_tables,
    )
    starts = _fp4_query_starts.get(
        key=key,
        layer_id=layer_id,
        compute=lambda: torch.arange(
            0, q_offset + 1, next_n, dtype=torch.int32, device=block_tables.device
        ),
    )
    return tables, starts


def fp4_topk_paged(
    indexer,
    forward_batch,
    layer_id: int,
    query,
    weights: torch.Tensor,
    metadata,
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsa import fp4_index_hip
    from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import dcp_local_topk
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    from sglang.srt.runtime_context import get_parallel

    assert isinstance(query, fp4_index_hip.Fp4IndexQuery), (
        "FP4 index-K needs the FP4 prologue"
    )
    dcp_size = get_parallel().attn_dcp_size
    q_offset = sum(metadata.get_dsa_extend_len_cpu())
    if q_offset == 0:
        return torch.full(
            (query.shape[0], indexer.index_topk),
            -1,
            dtype=torch.int32,
            device=query.device,
        )
    pool = get_token_to_kv_pool()
    page_size = pool.index_page_size
    block_tables = metadata.get_page_table_64()
    mode = forward_batch.forward_mode
    if mode.is_target_verify() or mode.is_draft_extend_v2():
        seqlens_32 = metadata.get_seqlens_expanded()
    else:
        seqlens_32 = metadata.get_seqlens_int32()
    B = metadata.get_seqlens_int32().shape[0]
    if dcp_size == 1:
        assert B > 0 and q_offset % B == 0, (
            f"fp4_topk_paged expects uniform rows per request, got q_offset={q_offset}, B={B}"
        )
    next_n = max(q_offset // B if B > 0 else 1, 1)
    row_ends = (
        metadata.paged_mqa_ctx_lens_2d.view(-1)[:q_offset]
        if dcp_size > 1
        else seqlens_32.view(-1)[:q_offset]
    )
    request_tables, query_starts = fp4_request_rows(
        forward_batch=forward_batch,
        layer_id=layer_id,
        block_tables=block_tables,
        q_offset=q_offset,
        next_n=next_n,
        match_decode_graph_width=dcp_size == 1,
    )
    logits = fp4_index_hip.fp4_paged_mqa_logits(
        query[:q_offset],
        weights[:q_offset].squeeze(-1),
        *pool.get_index_k_fp4_buffers(layer_id),
        request_tables,
        query_starts,
        row_ends,
        block_tables.shape[1] * page_size,
    )
    if dcp_size > 1:
        # attention reads local KV slots and their counts
        topk_result = dcp_local_topk(
            logits,
            row_ends,
            seqlens_32.view(-1)[:q_offset],
            block_tables,
            indexer.index_topk,
            page_size,
            metadata.attn_metadata.topk_v2_plan,
            metadata.attn_metadata.dcp_topk_length,
        )
    else:
        indexer._mask_init_and_local_tokens(logits, row_ends)
        topk_result = metadata.topk_transform(logits, indexer.index_topk)
    if topk_result.shape[0] < query.shape[0]:
        pad_len = query.shape[0] - topk_result.shape[0]
        padding = torch.full(
            (pad_len, topk_result.shape[1]),
            -1,
            dtype=topk_result.dtype,
            device=topk_result.device,
        )
        topk_result = torch.cat([topk_result, padding], dim=0)
    return topk_result


def dcp_gather_index_k_hip(
    layer_id: int,
    block_tables: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused gfx950 DCP prefill index-K gather: reads directly from paged
    (preshuffled or linear) index-K cache into a 128-B-aligned split send buffer,
    all-gathers via float32 view, and de-interleaves + splits into contiguous
    (k_fp8 [N, 128], k_scale [N, 4]) uint8 in one pass. Returns None if the pool
    layout is unsupported so the caller keeps the generic path."""
    if not _is_gfx95 or torch.cuda.is_current_stream_capturing():
        return None
    from sglang.kernels.ops.attention.dsa.dcp_prefill_gather_hip import (
        dcp_index_k_gather_all_hip,
    )
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )
    from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    from sglang.srt.runtime_context import get_parallel

    pool = get_token_to_kv_pool()
    if isinstance(pool, LayerSplitDSATokenToKVPool):
        return None
    page_size = getattr(pool, "index_page_size", None)
    index_head_dim = getattr(pool, "index_head_dim", None)
    quant_block_size = getattr(pool, "quant_block_size", None)
    if (
        page_size is None
        or index_head_dim != 128
        or quant_block_size != 128
        or not hasattr(pool, "get_index_k_with_scale_buffer")
    ):
        return None
    preshuffle = aiter_can_use_preshuffle_paged_mqa()
    if preshuffle and (page_size % 16) != 0:
        return None
    buf = pool.get_index_k_with_scale_buffer(layer_id)
    if (
        buf.ndim != 2
        or buf.dtype != torch.uint8
        or buf.stride(1) != 1
        or buf.shape[1] != page_size * 132
    ):
        return None
    page_stride = buf.stride(0) if buf.shape[0] > 1 else buf.shape[1]
    if page_stride < buf.shape[1] or (page_stride % 16) != 0:
        return None
    parallel = get_parallel()
    return dcp_index_k_gather_all_hip(
        buf,
        block_tables,
        seq_lens_cpu,
        parallel.dcp_group,
        parallel.attn_dcp_size,
        parallel.attn_dcp_rank,
        page_size,
        preshuffle,
    )


def fp4_dcp_gather_index_k(
    layer_id: int,
    metadata,
    block_tables: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    *,
    raw_rows: bool = False,
):
    """Prefill under DCP: every request's MXFP4 index-K from all ranks, gathered as
    68-byte rows (and staged back into pages unless ``raw_rows=True``)."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip
    from sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip import (
        dcp_gather_request_rows,
    )
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    dcp_size, dcp_rank = parallel.attn_dcp_size, parallel.attn_dcp_rank
    payload_buf, scale_buf = get_token_to_kv_pool().get_index_k_fp4_buffers(layer_id)
    if dcp_size == 1:
        max_len = max(int(seq_lens_cpu.max()), 1) if seq_lens_cpu.numel() else 1
        rows = fp4_index_hip.gather_fp4_index_k_rows(
            payload_buf,
            scale_buf,
            block_tables.contiguous(),
            metadata.get_indexer_seq_len(),
            int(seq_lens_cpu.sum()),
            max_len,
        )
        if raw_rows:
            return rows
        return fp4_index_hip.stage_fp4_index_k_rows(rows)
    if _is_gfx95 and (dcp_size & (dcp_size - 1)) == 0:
        from sglang.kernels.ops.attention.dsa.dcp_prefill_gather_hip import (
            dcp_fp4_index_k_gather_deinterleaved_hip,
        )

        page_keys = fp4_index_hip._page_keys_from_buffers(payload_buf, scale_buf)
        gathered = dcp_fp4_index_k_gather_deinterleaved_hip(
            payload_buf,
            scale_buf,
            block_tables,
            seq_lens_cpu,
            parallel.dcp_group,
            dcp_size,
            dcp_rank,
            page_keys,
        )
        if raw_rows:
            return gathered
        return fp4_index_hip.stage_fp4_index_k_rows(gathered)
    local_lens_cpu = get_dcp_lens(seq_lens_cpu, dcp_size, dcp_rank)
    rows = fp4_index_hip.gather_fp4_index_k_rows(
        payload_buf,
        scale_buf,
        block_tables.contiguous(),
        get_dcp_lens(metadata.get_indexer_seq_len(), dcp_size, dcp_rank),
        int(local_lens_cpu.sum()),
        max(int(local_lens_cpu.max()), 1),
    )
    gathered = dcp_gather_request_rows(rows, seq_lens_cpu)
    if raw_rows:
        return gathered
    return fp4_index_hip.stage_fp4_index_k_rows(gathered)


def fp4_logits_plans(metadata) -> Optional[dict]:
    """The FP4 prefill logits schedules of an eager batch: every layer scores the same
    row chunks over the same key table, so the first keeps them (and their host read
    of ks) for the rest, on the batch's DSAMetadata outside its fields (a replace()
    copy starts empty). None under graph capture."""
    from sglang.srt.layers.attention.dsa_backend import DSAMetadata
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )

    if torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph():
        return None
    attn_metadata = metadata.attn_metadata
    if not isinstance(attn_metadata, DSAMetadata):
        return None
    plans = attn_metadata.__dict__.get("_fp4_logits_plans")
    if plans is None:
        plans = {}
        object.__setattr__(attn_metadata, "_fp4_logits_plans", plans)  # frozen
    return plans


def fp4_prefill_q(
    indexer,
    query: torch.Tensor,
    x,
    weights_raw: Optional[torch.Tensor] = None,
):
    """FP4 queries and the bf16 head gate the FP4 prefill logits read."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    gate = weights_raw if weights_raw is not None else indexer._project_head_gates(x)
    return fp4_index_hip.indexer_q_fp4_head_gate(
        query, gate, 1.0, torch.bfloat16
    )


def fp4_prefill(
    indexer,
    x,
    q_lora: torch.Tensor,
    positions: torch.Tensor,
    enable_dual_stream: bool,
    forward_batch,
    layer_id: int,
    act_quant,
):
    """FP4 index-K prefill outside the graph split op: store the keys, return
    fp4_prefill_q's queries and gate."""
    assert not isinstance(x, tuple) or len(x) == 3, "the gate needs bf16 input"
    query, key, weights_raw = indexer._get_q_k_bf16(
        q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
    )
    indexer._store_index_k_cache(
        forward_batch=forward_batch,
        layer_id=layer_id,
        key=key,
        act_quant=act_quant,
    )
    return fp4_prefill_q(indexer, query, x, weights_raw=weights_raw)


# once per process: a missing FlyDSL warns once, not once per layer
@functools.cache
def _prefill_mqa_logits_fn():
    # gfx950: AITER's FlyDSL fp8_mqa_logits instead of Triton; same fp8 inputs and
    # fp32 accumulation, only the summation order differs
    if _is_gfx95:
        try:
            from aiter.ops.flydsl import flydsl_fp8_mqa_logits

            return flydsl_fp8_mqa_logits
        except ImportError:
            logger.warning(
                "FlyDSL fp8_mqa_logits unavailable; DSA prefill indexer uses Triton",
                exc_info=True,
            )
    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

    return fp8_mqa_logits


def ragged_mqa_logits(
    indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8,
    ks: torch.Tensor,
    ke: torch.Tensor,
    metadata=None,
    ks_cpu: Optional[torch.Tensor] = None,
    plan_key: Optional[tuple] = None,
) -> torch.Tensor:
    """gfx950 prefill logits of the rows ``q`` over the gathered index-K ``kv_fp8``:
    the MXFP4 kernel for FP4 keys (with the batch's schedules, fp4_logits_plans, when
    ``metadata`` is given), else FlyDSL fp8_mqa_logits."""
    if indexer.fp4_index_k:
        from sglang.kernels.ops.attention.dsa import fp4_index_hip

        plans = None if metadata is None else fp4_logits_plans(metadata)
        return fp4_index_hip.fp4_ragged_mqa_logits(
            q,
            weights,
            indexer.softmax_scale,
            kv_fp8,
            ks,
            ke,
            plans,
            ks_cpu=ks_cpu,
            plan_key=plan_key,
        )
    kv, scale = kv_fp8
    # clean_logits=False: the top-k transform masks invalid positions via ks/ke
    return _prefill_mqa_logits_fn()(q, kv, scale, weights, ks, ke, clean_logits=False)


# Prefill extends whose rows see this many keys on average take the filter top-k,
_FILTER_TOPK_MIN_KEYS = 16384
# when a rank's rows also score this many (row, key) pairs: the filter's fixed launches
# lose to FlyDSL logits + v2 top-k below it, later at fewer rows (gfx950: 512 rows win
# from ~64K keys, not 49K; 1088 rows from ~20K)
_FILTER_TOPK_MIN_SCORES = 26 << 20
_FILTER_TOPK_MIN_SCORES_FROM_1K_ROWS = 20 << 20


_FILTER_TOPK_FP4_MIN_KEYS = 6144
_FILTER_TOPK_FP4_MIN_MAX_SEQ = 8192

def _filter_topk_supported(indexer) -> bool:
    """The indexer's fixed half of filter_topk_usable: SGLANG_DSA_FUSE_TOPK, gfx950,
    fp8 index K of the kernel's shape, and FlyDSL prefill logits, whose scores the
    filter reproduces."""
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip as filter_hip
    from sglang.srt.environ import envs

    return (
        envs.SGLANG_DSA_FUSE_TOPK.get()
        and _is_gfx95
        and not indexer.fp4_index_k
        and indexer.n_heads == filter_hip.NUM_HEADS
        and indexer.head_dim == filter_hip.HEAD_DIM
        and indexer.index_topk == filter_hip.TOPK
        and indexer.num_init_tokens == 0
        and indexer.num_local_tokens == 0
        and filter_hip.matches_prefill_logits(_prefill_mqa_logits_fn())
    )


def _fp4_filter_topk_usable(indexer, metadata, forward_batch) -> bool:
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip as filter_hip
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    if not (
        _is_gfx95
        and indexer.n_heads == filter_hip.NUM_HEADS
        and indexer.head_dim == filter_hip.HEAD_DIM
        and indexer.index_topk == filter_hip.TOPK
        and indexer.num_init_tokens == 0
        and indexer.num_local_tokens == 0
        and envs.SGLANG_DSA_FUSE_TOPK.get()
        and metadata.topk_backend.is_sgl_kernel()
        and not metadata.force_unfused_topk
        and metadata.topk_transform_method == TopkTransformMethod.RAGGED
        and metadata.attn_metadata.topk_indices_offset is not None
        and not torch.cuda.is_current_stream_capturing()
    ):
        return False
    # Enable filter top-k whenever the batch's row-weighted average key count
    # reaches _FILTER_TOPK_MIN_KEYS (short rows <= topk skip scoring via +inf
    # threshold and fast-path in candidate_topk_kernel, so packing a short/new
    # request alongside long cached requests keeps filter top-k active).
    total_ext = 0
    weighted_keys = 0
    max_seq = 0
    for seq_len, extend_len in zip(
        forward_batch.seq_lens_cpu, forward_batch.extend_seq_lens_cpu
    ):
        s = int(seq_len)
        e = int(extend_len)
        total_ext += e
        weighted_keys += e * (s - e // 2)
        if s > max_seq:
            max_seq = s
    min_avg = (
        _FILTER_TOPK_FP4_MIN_KEYS if indexer.fp4_index_k else _FILTER_TOPK_MIN_KEYS
    )
    min_max = (
        _FILTER_TOPK_FP4_MIN_MAX_SEQ if indexer.fp4_index_k else _FILTER_TOPK_MIN_KEYS
    )
    return (
        max_seq >= min_max
        and total_ext > 0
        and weighted_keys >= total_ext * min_avg
    )




def filter_topk_usable(
    indexer, metadata, forward_batch, rows: int = 0, n_kv: int = 0
) -> bool:
    """Whether the ragged top-k of this rank's ``rows`` extend rows over ``n_kv``
    gathered index K rows can come from prefill_filter_topk_hip: the top-k of the
    FlyDSL fp8_mqa_logits scores the dense path ranks, without the logits matrix."""
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip as filter_hip
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    if indexer.fp4_index_k:
        return _fp4_filter_topk_usable(indexer, metadata, forward_batch)
    if not (
        indexer._filter_topk
        and n_kv <= filter_hip.MAX_KEYS
        and metadata.topk_backend.is_sgl_kernel()
        and not metadata.force_unfused_topk
        and metadata.topk_transform_method == TopkTransformMethod.RAGGED
        and not torch.cuda.is_current_stream_capturing()
    ):
        return False
    # an extend of e tokens onto s total scores about e * (s - e / 2) keys; gate on the
    # batch's average, not its shortest row, which costs the filter little
    batch_rows = batch_keys = 0
    for seq_len, extend_len in zip(
        forward_batch.seq_lens_cpu.tolist(), forward_batch.extend_seq_lens_cpu
    ):
        batch_rows += extend_len
        batch_keys += extend_len * (seq_len - extend_len // 2)
    if rows >= 1024:
        min_scores = _FILTER_TOPK_MIN_SCORES_FROM_1K_ROWS
    else:
        min_scores = _FILTER_TOPK_MIN_SCORES
    return (
        batch_rows > 0
        and batch_keys >= batch_rows * _FILTER_TOPK_MIN_KEYS
        and rows * batch_keys >= batch_rows * min_scores
    )


def filter_topk_max_rows(budget_bytes: int, n_kv: int, rows: int) -> int:
    """Rows per filter_topk call within the dense logits' memory budget. The filter
    holds no [rows, keys] logits, so its chunks are far larger than the dense path's
    and each chunk streams the index K once."""
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip as filter_hip

    per_row = filter_hip.workspace_bytes_per_row(n_kv)
    return max(1, min(rows, budget_bytes // per_row))


def filter_topk(
    indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8,
    ks: torch.Tensor,
    ke: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Write the rows' ragged top-k to ``out`` (see filter_topk_usable)."""
    if indexer.fp4_index_k:
        from sglang.kernels.ops.attention.dsa import (
            prefill_filter_topk_fp4_hip as filter_fp4_hip,
        )

        filter_fp4_hip.prefill_filter_topk_fp4(
            q, weights, indexer.softmax_scale, kv_fp8, ks, ke,
            indexer.index_topk, out, offsets,
        )  # fmt: skip
        return
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip as filter_hip

    kv, scale = kv_fp8
    filter_hip.prefill_filter_topk(
        q.contiguous(),
        weights.contiguous(),
        kv,
        scale,
        ks,
        ke,
        indexer.index_topk,
        out,
        offsets,
    )


def tp_split_topk_rows(
    tp_split, rows: int, topk: int, device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """An equal-stride ``[world * max(sizes), topk]`` top-k buffer and this rank's
    ``rows`` of its slot, so the TP-split gather is aiter's in-place all-gather instead
    of PyNCCL ``all_gatherv``."""
    group = tp_split.group
    sizes = tp_split.rows_per_rank
    slot = max(sizes)
    buf = torch.empty((group.world_size * slot, topk), device=device, dtype=torch.int32)
    mine = group.rank_in_group * slot
    return buf, buf[mine : mine + rows]


def tp_split_gather_topk(tp_split, buf: torch.Tensor, out: torch.Tensor) -> None:
    """Gather ``tp_split_topk_rows``'s slots and write every rank's rows to ``out``
    in rank order, which is row order, without the slots' padding."""
    group = tp_split.group
    sizes = tp_split.rows_per_rank
    slot = buf.shape[0] // group.world_size
    mine = group.rank_in_group * slot
    # int32 rows travel as float32 bits (the custom all-gather is typed)
    group.all_gather_into_tensor(
        buf.view(torch.float32), buf[mine : mine + slot].view(torch.float32)
    )
    torch.cat([buf[r * slot : r * slot + n] for r, n in enumerate(sizes)], out=out)


class Fp32LayerNormHip(LayerNorm):
    """An fp32-weight LayerNorm (Kimi-K3.1's index k_norm) whose bf16 / fp16 input
    runs on gfx950 as fp32 math in one launch instead of upcast + layer_norm +
    downcast: the fused norm without a gate is a LayerNorm."""

    def forward_hip(self, x: torch.Tensor) -> torch.Tensor:
        if (
            _is_gfx95
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.dtype == torch.float32
            and self.elementwise_affine
        ):
            return rms_norm_gated(
                x=x,
                weight=self.weight,
                bias=self.bias if self.use_bias else None,
                eps=self.variance_epsilon,
                is_rms_norm=False,
            )
        return super().forward_hip(x)
