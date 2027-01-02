"""ROCm DSA index-K sharding and shared-request target-verify logits."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsa import (
    aiter_paged_mqa_logits_persistent_schedule,
    aiter_paged_mqa_logits_verify,
)
from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated
from sglang.srt.environ import envs
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.utils import is_gfx95_supported, is_gfx942_supported, print_info_once

if TYPE_CHECKING:
    from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows

logger = logging.getLogger(__name__)

_is_gfx95 = is_gfx95_supported()
_is_gfx942 = is_gfx942_supported()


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


class FlyDSLLogitsInputs(msgspec.Struct, frozen=True, kw_only=True):
    """Prefill logits inputs: Q [rows, num_heads, head_dim], K [keys, head_dim]."""

    num_heads: int
    head_dim: int
    q_dtype: torch.dtype
    kv_dtype: torch.dtype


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


def _localize_store_loc(
    out_loc: torch.Tensor, dcp_size: int, dcp_rank: int, skip_reserved: bool = False
) -> torch.Tensor:
    # Widened slot s lives on rank s % N at local row s // N; -1 skips the write.
    # Reserved slot 0 is padding on every rank: localized, it would become row 0.
    owned = (out_loc > 0 if skip_reserved else out_loc >= 0) & (
        out_loc % dcp_size == dcp_rank
    )
    return torch.where(owned, out_loc // dcp_size, -1)


def dcp_local_store_loc(
    forward_batch,
    layer_id: int,
    out_loc: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    skip_reserved: bool = False,
) -> torch.Tensor:
    """This rank's index-K rows for the widened write locs, -1 where AITER's store skips."""
    return _dcp_local_store_loc.get(
        key=(id(forward_batch), out_loc.data_ptr(), out_loc.shape, skip_reserved),
        layer_id=layer_id,
        compute=lambda: _localize_store_loc(out_loc, dcp_size, dcp_rank, skip_reserved),
    )


def store_fp4_index_k(
    forward_batch, pool, layer_id: int, key, dcp_size: int, dcp_rank: int
) -> None:
    """The MXFP4 index-K store: this DCP rank's rows of the batch's keys."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    # Global slot 0 is padding that many rows may name at once; a localized row 0
    # on a DCP rank is a real row, so the localization drops slot 0 instead.
    out_loc = forward_batch.out_cache_loc
    if dcp_size > 1:
        out_loc = dcp_local_store_loc(
            forward_batch, layer_id, out_loc, dcp_size, dcp_rank, skip_reserved=True
        )
    fp4_index_hip.store_fp4_index_k(
        key,
        *pool.get_index_k_fp4_buffers(layer_id),
        out_loc.contiguous(),
        skip_reserved=dcp_size == 1,
    )


def paged_logits_persistent_schedule(
    forward_batch, layer_id: int, lens: torch.Tensor, max_seq_len: int
) -> torch.Tensor:
    """The aiter persistent schedule for one query row per entry of lens, shared by the
    forward's layers."""
    return _paged_logits_schedule.get(
        key=(id(forward_batch), lens.data_ptr(), lens.shape, max_seq_len),
        layer_id=layer_id,
        compute=lambda: aiter_paged_mqa_logits_persistent_schedule(lens, max_seq_len),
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


_VSTREAM_MAX_REQ = 64  # verify_stream_logits.cuh kMaxReq


@functools.lru_cache(maxsize=None)
def _device_cus(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _index_k_fp8(kv_cache: torch.Tensor) -> torch.Tensor:
    """The served index-K pool buffer is uint8 (DSATokenToKVPool's
    index_k_with_scale_buffer_dtype; Indexer._get_topk_paged only reshapes it to
    [pages, 64, 1, 132]): the same bytes viewed as e4m3fn, no copy."""
    return (
        kv_cache.view(torch.float8_e4m3fn)
        if kv_cache.dtype == torch.uint8
        else kv_cache
    )


def _verify_stream_ok(
    q_fp8, kv_cache_fp8, weights, q_offset, B, next_n, kv_block_size
) -> bool:
    """The gfx950 page-streamed verify scorer takes this call (shapes are fixed at
    capture, so the choice is too).  The index-K pool may come as the server's
    uint8 buffer or as an e4m3fn view of it."""
    if not (
        _is_gfx95
        and kv_block_size == 64
        and 2 <= next_n <= 6
        and 1 <= B <= _VSTREAM_MAX_REQ
        and q_offset == B * next_n
        and q_fp8.dtype == torch.float8_e4m3fn
        and q_fp8.dim() == 3
        and tuple(q_fp8.shape[1:]) == (32, 128)
        and weights.dtype == torch.float32
        and kv_cache_fp8.dtype in (torch.float8_e4m3fn, torch.uint8)
        and kv_cache_fp8[0].numel() == 64 * 132
    ):
        return False
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

    return loader.verify_stream_module_or_none() is not None


def _verify_stream_logits(
    q_fp8, kv_cache_fp8, weights, lens, block_tables, max_seq_len, q_offset, next_n
) -> torch.Tensor:
    """Page-streamed target-verify logits (verify_stream_logits.cuh; technique:
    TokenSpeed #4245, 48e7944c, MIT): one launch on a CU-sized grid, the batch's
    pages split into equal runs, each page read once for all of its request's
    draft rows. Same fp32 [q_offset, max_seq_len] logits, each row valid up to
    its own length."""
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

    print_info_once(
        "DSA indexer: target-verify logits on the gfx950 page-streamed scorer "
        f"({next_n} draft rows per request share each index-K page; "
        f"index-K pool {kv_cache_fp8.dtype} read as float8_e4m3fn)"
    )
    logits = torch.empty(
        (q_offset, max_seq_len), device=q_fp8.device, dtype=torch.float32
    )
    w = weights[:q_offset]
    if not w.is_contiguous():
        w = w.contiguous()
    loader.verify_stream_module().verify_stream_logits(
        q_fp8[:q_offset].contiguous(),
        _index_k_fp8(kv_cache_fp8).view(kv_cache_fp8.shape[0], 64 * 132),
        w,
        lens.reshape(-1),
        block_tables,
        logits,
        next_n,
        loader.VSTREAM_BLOCKS_PER_CU * _device_cus(q_fp8.device.index),
    )
    return logits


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
    if _verify_stream_ok(
        q_fp8, kv_cache_fp8, weights, q_offset, B, next_n, kv_block_size
    ):
        return _verify_stream_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            lens,
            block_tables,
            max_seq_len,
            q_offset,
            next_n,
        )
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


# Top-2048 of the page-streamed verify logits (verify_topk.cuh): rows above the
# fused path's cap, up to _VTOPK_MAX_ROWS; a larger batch takes top-k v2.  200 is
# the largest verify graph at --cuda-graph-max-bs-decode 40 with 5 draft tokens.
_VTOPK_MAX_ROWS = 200
_VTOPK_WS: dict = {}


def _vtopk_workspace(device: torch.device):
    """ghist / cursor (zero in, zero out: k_scatter re-zeroes what it used) and the
    candidate buffers, one set per device, allocated once outside any capture
    (init_indexer_hip, before the memory pools are sized).  Used only from the
    forward stream, which also runs every micro-batch of two-batch overlap."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    ws = _VTOPK_WS.get(index)
    if ws is not None:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

    mod = loader.verify_topk_module_or_none()
    if mod is None:
        return None
    gh_row = mod.hist_stride()
    dev = torch.device("cuda", index)
    rows, cap = _VTOPK_MAX_ROWS, loader.VTOPK_CAP
    ws = {
        "mod": mod,
        "ghist": torch.zeros((rows, gh_row), dtype=torch.int32, device=dev),
        "cursor": torch.zeros((rows, 32), dtype=torch.int32, device=dev),
        "cand_idx": torch.empty((rows, cap), dtype=torch.int32, device=dev),
        "cand_val": torch.empty((rows, cap), dtype=torch.float32, device=dev),
    }
    _VTOPK_WS[index] = ws
    return ws


def verify_paged_topk(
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
    *,
    topk: int,
    topk_plan: torch.Tensor,
    row_lens: torch.Tensor,
) -> torch.Tensor:
    """Target-verify top-k above the fused path: int32 [q_offset, topk] physical
    page_size=1 slots (page * 64 + offset) of each row's exact top-k by logit, -1
    padded -- what verify_paged_mqa_logits + topk_transform_paged_v2(logits,
    row_lens, block_tables, out, 64, topk_plan) return.  On the page-streamed
    scorer's shapes the selection runs split over VTOPK_G workgroups per row
    (verify_topk.cuh) instead of top-k v2's one per row; elsewhere it is that
    pair of calls."""
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

    logits = verify_paged_mqa_logits(
        forward_batch, layer_id, q_fp8, kv_cache_fp8, weights, lens,
        block_tables, max_seq_len, q_offset, B, next_n, kv_block_size,
    )  # fmt: skip
    rl = row_lens.reshape(-1)
    ws = None
    if (
        topk == 2048
        and kv_block_size == 64
        and 1 <= q_offset <= _VTOPK_MAX_ROWS
        and rl.dtype == torch.int32
        and rl.is_contiguous()
        and rl.shape[0] >= q_offset
        and block_tables.dtype == torch.int32
        and block_tables.dim() == 2
        and block_tables.stride(1) == 1
        and block_tables.shape[0] >= q_offset
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
        and _verify_stream_ok(
            q_fp8, kv_cache_fp8, weights, q_offset, B, next_n, kv_block_size
        )
    ):
        ws = _vtopk_workspace(logits.device)
    out = torch.empty((q_offset, topk), dtype=torch.int32, device=logits.device)
    if ws is None:
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2

        topk_transform_paged_v2(logits, rl, block_tables, out, kv_block_size, topk_plan)
        return out
    print_info_once(
        "DSA indexer: target-verify top-2048 split over "
        f"{loader.VTOPK_G} workgroups per row (row histogram + k_scatter)"
    )
    ws["mod"].verify_topk(
        logits,
        rl,
        block_tables,
        out,
        ws["ghist"][:q_offset],
        ws["cursor"][:q_offset],
        ws["cand_idx"][:q_offset],
        ws["cand_val"][:q_offset],
        loader.VTOPK_G,
        kv_block_size,
        loader.VTOPK_NCOPY,
    )
    return out


def verify_topk_route(indexer, metadata, q_offset: int) -> bool:
    """Whether metadata.topk_transform would run top-k v2 on these verify logits with
    the indexer's own page table and expanded lengths (so verify_paged_topk returns
    what that pair returns)."""
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    am = metadata.attn_metadata
    plan = am.topk_v2_plan
    lengths = metadata.get_seqlens_expanded()
    return (
        indexer.verify_path
        and envs.SGLANG_DSA_FUSE_TOPK.get()
        and not metadata.force_unfused_topk
        and metadata.topk_backend.should_use_topk_v2()
        and metadata.topk_transform_method == TopkTransformMethod.PAGED
        and indexer.num_init_tokens == 0
        and indexer.num_local_tokens == 0
        and plan is not None
        and plan.shape[0] == q_offset + 1
        and lengths is not None
        and lengths.shape[0] == q_offset
        and am.real_page_table is not None
        and am.real_page_table.shape[0] == q_offset
        and metadata.get_page_table_64() is am.real_page_table
        and am.page_size == 64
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


def verify_path_possible(indexer) -> bool:
    """The static half of _verify_stream_ok and the split top-k's gate: gfx950, 32
    index heads x 128, top-2048, speculative decoding with 2..6 draft tokens.  Other
    indexers neither build the two modules nor hold their workspace."""
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    return (
        _is_gfx95
        and torch.cuda.is_available()
        and indexer.n_heads == 32
        and indexer.head_dim == 128
        and indexer.index_topk == 2048
        and spec.speculative_algorithm is not None
        and 2 <= (spec.speculative_num_draft_tokens or 0) <= 6
    )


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
    # the page-streamed verify scorer and the split-row top-k: built (JIT) and
    # given their workspace now, not in a graph warm-up, and only where they can run
    indexer.verify_path = verify_path_possible(indexer)
    if indexer.verify_path:
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

        loader.verify_stream_module_or_none()
        _vtopk_workspace(torch.device("cuda", torch.cuda.current_device()))
    # pick the prefill logits kernel now, not inside a graph capture
    _prefill_mqa_logits_fn()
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
    # draft rows share their request's table: broadcast into the workspace
    if n_pt < rows:
        if rows % n_pt or rows * blocks > ws.page_table.numel():
            return None
        dst = ws.page_table[: rows * blocks].view(rows, blocks)
        dst.view(n_pt, rows // n_pt, blocks).copy_(page_table_64.unsqueeze(1))
        page_table_64 = dst
    else:
        page_table_64 = page_table_64[:rows]
    _, _, logits_mod, topk_mod = loader.modules()
    kv_read = indexer._get_index_k_read_buffer(pool, layer_id).view(fp8_dtype)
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
        0,  # Keep the original per-row logits kernel.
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
        and _index_k_dcp()[0] == 1
    ):
        return False
    pool = get_token_to_kv_pool()
    return pool.index_page_size == 64 and not isinstance(
        pool, LayerSplitDSATokenToKVPool
    )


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
        forward_batch.out_cache_loc.contiguous(),
    )


def fp4_index_front_static_ok(indexer) -> bool:
    """Init-static portion of ``fuse_fp4_index_front`` (model/indexer geometry)."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    kn = indexer.k_norm
    return (
        indexer.fp4_index_k
        and indexer.skip_rope
        and indexer.bf16_head_gate
        and indexer.head_dim == 128
        and indexer.block_size == 128
        and isinstance(kn, Fp32LayerNormHip)
        and kn.use_bias
        and kn.elementwise_affine
        and fp4_index_hip.front_covered(indexer.n_heads, kn.weight, kn.bias)
    )


def fuse_fp4_index_front(
    indexer,
    forward_batch,
    *,
    num_rows: Optional[int] = None,
    device: Optional[torch.device] = None,
    static_ok: Optional[bool] = None,
) -> bool:
    """Whether the FP4 indexer's k_norm, key store, and query/gate pack run in one launch."""
    from sglang.kernels.ops.attention.fla.layernorm_gated import calc_rows_per_block
    from sglang.srt.layers.attention.dsa.dsa_indexer import _index_k_dcp
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    if static_ok is None:
        static_ok = fp4_index_front_static_ok(indexer)
    if not static_ok:
        return False
    mode = forward_batch.forward_mode
    dcp_size = _index_k_dcp()[0]
    if not (
        (
            mode.is_decode_or_idle()
            or mode.is_target_verify()
            or (dcp_size == 1 and mode.is_draft_extend_v2())
        )
        and not is_cp_active(forward_batch)
    ):
        return False
    if num_rows is not None and num_rows > 0:
        row_device = device if device is not None else indexer.k_norm.weight.device
        if row_device.type == "cuda" and calc_rows_per_block(num_rows, row_device) != 1:
            return False
    pool = get_token_to_kv_pool()
    inner_pool = pool.full_kv_pool if isinstance(pool, HybridLinearKVPool) else pool
    return pool.index_page_size == 64 and not isinstance(
        inner_pool, LayerSplitDSATokenToKVPool
    )


def _fp8_ds_mla_layer_buffer(
    pool, layer_id: int, rows: Fp8DsMlaRows, loc: torch.Tensor
) -> Optional[Tuple[torch.Tensor, bool, int, int]]:
    from sglang.kernels.ops.kvcache.mla_buffer import (
        set_mla_kv_buffer_fp8_ds_mla_covered,
    )
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool

    inner_pool = pool
    if isinstance(pool, HybridLinearKVPool):
        route = pool.layer_router.layer(layer_id)
        if not route.owner or route.view is not pool.full_kv_pool:
            return None
        inner_pool = pool.full_kv_pool
    if not (
        isinstance(inner_pool, DSATokenToKVPool)
        and inner_pool.dsa_kv_cache_store_fp8
        and inner_pool.supports_external_mla_kv_write
        and not inner_pool.write_loc_is_dcp_resolved
    ):
        return None
    kv_buffer = pool.get_key_buffer(layer_id)
    if kv_buffer.device != loc.device or not set_mla_kv_buffer_fp8_ds_mla_covered(
        kv_buffer, rows.k_nope, rows.k_rope
    ):
        return None
    inner_pool.detect_mla_write_oob(loc, "set_mla_kv_buffer (MLA, FP4 front)")
    return kv_buffer, inner_pool.kv_scale_ue8m0, *inner_pool.fp8_ds_mla_write_dcp()


def fp4_index_front_prenorm(
    indexer,
    forward_batch,
    layer_id: int,
    key: torch.Tensor,
    query: torch.Tensor,
    gate: torch.Tensor,
    mla_rows: Optional[Fp8DsMlaRows] = None,
) -> Optional[Tuple[Any, torch.Tensor]]:
    """Declined MLA rows retain the backend's KV write (``stored=False``)."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip
    from sglang.srt.layers.attention.dsa.dsa_indexer import _index_k_dcp
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    pool = get_token_to_kv_pool()
    out_loc = forward_batch.out_cache_loc
    dcp_size, dcp_rank = _index_k_dcp()
    kn = indexer.k_norm
    k_payload, k_scale = pool.get_index_k_fp4_buffers(layer_id)
    q_3d = query.view(-1, indexer.n_heads, indexer.head_dim)
    if not fp4_index_hip.front_operands_covered(
        key=key,
        norm_weight=kn.weight,
        norm_bias=kn.bias,
        k_payload=k_payload,
        k_scale=k_scale,
        loc=out_loc,
        query=q_3d,
        gate=gate,
    ):
        return None
    mla_store = (
        _fp8_ds_mla_layer_buffer(pool, layer_id, mla_rows, out_loc)
        if mla_rows is not None
        else None
    )
    mla_buffer, ue8m0, mla_world, mla_rank = mla_store or (None, False, 1, 0)
    return fp4_index_hip.indexer_fp4_front_prenorm(
        key=key,
        norm_weight=kn.weight,
        norm_bias=kn.bias,
        norm_eps=kn.variance_epsilon,
        k_payload=k_payload,
        k_scale=k_scale,
        loc=out_loc,
        query=q_3d,
        gate=gate,
        softmax_scale=indexer.softmax_scale,
        k_dcp_world_size=dcp_size,
        k_dcp_rank=dcp_rank,
        mla_rows=mla_rows if mla_buffer is not None else None,
        mla_kv_buffer=mla_buffer,
        mla_scale_ue8m0=ue8m0,
        mla_dcp_world_size=mla_world,
        mla_dcp_rank=mla_rank,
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
    if q_offset == 0 and dcp_size == 1:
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
        return dcp_local_topk(
            logits,
            row_ends,
            seqlens_32.view(-1)[:q_offset],
            block_tables,
            indexer.index_topk,
            page_size,
            metadata.attn_metadata.topk_v2_plan,
            metadata.attn_metadata.dcp_topk_length,
        )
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


def fp4_dcp_gather_index_k(
    layer_id: int, metadata, block_tables: torch.Tensor, seq_lens_cpu: torch.Tensor
):
    from sglang.kernels.ops.attention.dsa import fp4_index_hip
    from sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip import (
        dcp_gather_request_rows,
    )
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    dcp_size, dcp_rank = parallel.attn_dcp_size, parallel.attn_dcp_rank
    if dcp_size == 1:
        max_len = max(int(seq_lens_cpu.max()), 1) if seq_lens_cpu.numel() else 1
        rows = fp4_index_hip.gather_fp4_index_k_rows(
            *get_token_to_kv_pool().get_index_k_fp4_buffers(layer_id),
            block_tables.contiguous(),
            metadata.get_indexer_seq_len(),
            int(seq_lens_cpu.sum()),
            max_len,
        )
        return fp4_index_hip.stage_fp4_index_k_rows(rows)
    local_lens_cpu = get_dcp_lens(seq_lens_cpu, dcp_size, dcp_rank)
    rows = fp4_index_hip.gather_fp4_index_k_rows(
        *get_token_to_kv_pool().get_index_k_fp4_buffers(layer_id),
        block_tables.contiguous(),
        get_dcp_lens(metadata.get_indexer_seq_len(), dcp_size, dcp_rank),
        int(local_lens_cpu.sum()),
        max(int(local_lens_cpu.max()), 1),
    )
    return fp4_index_hip.stage_fp4_index_k_rows(
        dcp_gather_request_rows(rows, seq_lens_cpu)
    )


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


def fp4_prefill_q(indexer, query: torch.Tensor, x):
    """FP4 queries and the bf16 head gate the FP4 prefill logits read."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    return fp4_index_hip.indexer_q_fp4_head_gate(
        query, indexer._project_head_gates(x), 1.0, torch.bfloat16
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
    query, key, _ = indexer._get_q_k_bf16(
        q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
    )
    indexer._store_index_k_cache(
        forward_batch=forward_batch,
        layer_id=layer_id,
        key=key,
        act_quant=act_quant,
    )
    return fp4_prefill_q(indexer, query, x)


# once per process: a missing FlyDSL warns once, not once per layer
@functools.cache
def _prefill_mqa_logits_fn():
    # gfx950 / gfx942: AITER's FlyDSL fp8_mqa_logits instead of Triton;
    # same fp8 inputs and fp32 accumulation, only the fp32 operation order differs
    if _is_gfx95 or _is_gfx942:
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
) -> torch.Tensor:
    """gfx950 prefill logits of the rows ``q`` over the gathered index-K ``kv_fp8``:
    the MXFP4 kernel for FP4 keys (with the batch's schedules, fp4_logits_plans, when
    ``metadata`` is given), else FlyDSL fp8_mqa_logits."""
    if indexer.fp4_index_k:
        from sglang.kernels.ops.attention.dsa import fp4_index_hip

        plans = None if metadata is None else fp4_logits_plans(metadata)
        return fp4_index_hip.fp4_ragged_mqa_logits(
            q, weights, indexer.softmax_scale, kv_fp8, ks, ke, plans, ks_cpu=ks_cpu
        )
    kv, scale = kv_fp8
    # clean_logits=False: the top-k transform masks invalid positions via ks/ke
    return _prefill_mqa_logits_fn()(q, kv, scale, weights, ks, ke, clean_logits=False)


def warmup_flydsl_prefill_logits(
    *,
    inputs: FlyDSLLogitsInputs,
    clean_logits: bool,
    device: Optional[torch.device] = None,
) -> bool:
    """gfx942: False when FlyDSL fp8_mqa_logits cannot score ``inputs``;
    else it is built now, as each variant JIT-compiles at its first launch."""
    return _build_flydsl_prefill_logits(inputs, clean_logits, device)


# positional: functools.cache keys keyword arguments by the order a call writes them
@functools.cache
def _build_flydsl_prefill_logits(
    inputs: FlyDSLLogitsInputs, clean_logits: bool, device: Optional[torch.device]
) -> bool:
    if not _is_gfx942:
        return False
    logits_fn = _prefill_mqa_logits_fn()
    if logits_fn.__name__ != "flydsl_fp8_mqa_logits":
        return False
    device = device or torch.device("cuda", torch.cuda.current_device())
    config = f"{inputs}, clean_logits={clean_logits} on {device}"
    # the gfx942 kernel's 16x16x32 MFMA tiles 16 heads and 32 dims
    if inputs.num_heads % 16 or inputs.head_dim % 32:
        logger.info(
            "DSA indexer: FlyDSL prefill logits not used for %s: shape not tiled.",
            config,
        )
        return False
    variant = "none launched"
    try:
        from aiter.ops.flydsl.fp8_mqa_logits_kernels import KERNEL_VARIANTS

        # keys: twice AITER's _SplitPolicy.min_seq_len_kv for gfx942 (4096),
        # so the launch also splits the keys over the CUs and queries the device once
        rows, keys = 4, 8192
        q = torch.zeros(
            (rows, inputs.num_heads, inputs.head_dim), dtype=torch.uint8, device=device
        )
        kv = torch.zeros((keys, inputs.head_dim), dtype=torch.uint8, device=device)
        scale = torch.ones(keys, dtype=torch.float32, device=device)
        weights = torch.ones(
            (rows, inputs.num_heads), dtype=torch.float32, device=device
        )
        starts = torch.zeros(rows, dtype=torch.int32, device=device)
        ends = torch.full((rows,), keys, dtype=torch.int32, device=device)
        # None last: AITER's own choice, which raises when it has no variant to launch
        for variant in (*KERNEL_VARIANTS, None):
            logits_fn(
                q.view(inputs.q_dtype),
                kv.view(inputs.kv_dtype),
                scale,
                weights,
                starts,
                ends,
                clean_logits=clean_logits,
                variant=variant,
            )
    except Exception:
        # AITER may pick any variant for some shape; Triton scores every shape
        logger.warning(
            "DSA indexer: FlyDSL prefill logits warmup failed for %s (variant: %s); "
            "keeping Triton.",
            config,
            variant or "AITER's own choice",
            exc_info=True,
        )
        return False
    logger.info("DSA indexer: FlyDSL prefill logits on for %s.", config)
    return True


def kpool_flydsl_logits_inputs(
    *, num_heads: int, head_dim: int
) -> Optional[FlyDSLLogitsInputs]:
    """gfx942: the k-pool indexer's prefill logits inputs, built for FlyDSL now;
    None when the build is refused or fails (the indexer keeps Triton)."""
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

    # as IndexerKPool._fp8_mqa_logits gets them: act_quant's queries, K viewed as e4m3fn
    inputs = FlyDSLLogitsInputs(
        num_heads=num_heads,
        head_dim=head_dim,
        q_dtype=fp8_dtype,
        kv_dtype=torch.float8_e4m3fn,
    )
    built = warmup_flydsl_prefill_logits(inputs=inputs, clean_logits=True)
    return inputs if built else None


def flydsl_prefill_logits_fn(
    *,
    inputs: FlyDSLLogitsInputs,
    q: torch.Tensor,
    kv: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> Optional[Callable]:
    """FlyDSL fp8_mqa_logits, or None for rows other than ``inputs`` built at load;
    it reads weights and windows by raw pointer: contiguous fp32 and int32, or None."""
    given = FlyDSLLogitsInputs(
        num_heads=q.shape[1], head_dim=q.shape[2], q_dtype=q.dtype, kv_dtype=kv.dtype
    )
    if (
        given == inputs
        and weights.dtype == torch.float32
        and weights.is_contiguous()
        and ks.dtype == torch.int32
        and ke.dtype == torch.int32
    ):
        return _prefill_mqa_logits_fn()
    print_info_once(
        f"DSA indexer: FlyDSL prefill logits built for {inputs} skipped, keeping "
        f"Triton: got {given}, weights {weights.dtype} (contiguous: "
        f"{weights.is_contiguous()}), windows {ks.dtype} / {ke.dtype}"
    )
    return None


# Prefill extends whose rows see this many keys on average take the filter top-k,
_FILTER_TOPK_MIN_KEYS = 16384
# when a rank's rows also score this many (row, key) pairs: the filter's fixed launches
# lose to FlyDSL logits + v2 top-k below it, later at fewer rows (gfx950: 512 rows win
# from ~64K keys, not 49K; 1088 rows from ~20K)
_FILTER_TOPK_MIN_SCORES = 26 << 20
_FILTER_TOPK_MIN_SCORES_FROM_1K_ROWS = 20 << 20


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


def filter_topk_usable(indexer, metadata, forward_batch, rows: int, n_kv: int) -> bool:
    """Whether the ragged top-k of this rank's ``rows`` extend rows over ``n_kv``
    gathered index K rows can come from prefill_filter_topk_hip: the top-k of the
    FlyDSL fp8_mqa_logits scores the dense path ranks, without the logits matrix."""
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip as filter_hip
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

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


# Bytes a TP-split top-k gather buffer may take before the gather runs in rounds. A
# fixed size, so that every rank decides the same: the logits budget follows a card's
# free memory and must not decide a collective
TP_SPLIT_GATHER_MAX_BYTES = 1 << 30


def tp_split_topk_rows(
    tp_split,
    rows: int,
    topk: int,
    device,
    *,
    out: Optional[torch.Tensor] = None,
    max_bytes: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """An equal-stride ``[world * max(sizes), topk]`` top-k buffer and this rank's
    ``rows`` of its slot, so the TP-split gather is aiter's in-place all-gather instead
    of PyNCCL ``all_gatherv``. With ``max_bytes``, a buffer that would be larger has
    slots of the rows that fit, gathered in rounds, and this rank's rows are those of
    ``out``, the gathered top-k."""
    group = tp_split.group
    sizes = tp_split.rows_per_rank
    slot = max(sizes)
    if max_bytes is not None:
        # int32 rows; from the bound and host-side row counts alone, as on every rank
        slot_cap = max(1, max_bytes // (group.world_size * topk * 4))
        if slot > slot_cap:
            buf = torch.empty(
                (group.world_size * slot_cap, topk), device=device, dtype=torch.int32
            )
            # rank order is row order: where the gather would put this rank's rows
            return buf, out[tp_split.row_lo : tp_split.row_hi]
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
    if slot < max(sizes):
        # a buffer held to its byte bound: the largest shard takes several rounds
        _tp_split_gather_topk_rounds(tp_split, buf, out)
        return
    # int32 rows travel as float32 bits (the custom all-gather is typed)
    group.all_gather_into_tensor(
        buf.view(torch.float32), buf[mine : mine + slot].view(torch.float32)
    )
    torch.cat([buf[r * slot : r * slot + n] for r, n in enumerate(sizes)], out=out)


def _tp_split_gather_topk_rounds(
    tp_split, buf: torch.Tensor, out: torch.Tensor
) -> None:
    """``tp_split_gather_topk`` for slots smaller than the largest shard: every round
    all-gathers each shard's next slot of rows. ``out`` holds this rank's rows already;
    the other ranks' rows are copied to theirs."""
    group = tp_split.group
    sizes = tp_split.rows_per_rank
    world, rank = group.world_size, group.rank_in_group
    slot = buf.shape[0] // world
    starts = [sum(sizes[:r]) for r in range(world)]
    largest = max(sizes)
    for sent in range(0, largest, slot):
        # the last round's slots shrink to the rows still to come, so the rounds
        # move as many rows as the one padded gather
        width = min(slot, largest - sent)
        counts = [max(0, min(size - sent, width)) for size in sizes]
        wire = buf[: world * width]
        mine = wire[rank * width : (rank + 1) * width]
        row = starts[rank] + sent
        mine[: counts[rank]] = out[row : row + counts[rank]]
        # int32 rows travel as float32 bits (the custom all-gather is typed)
        group.all_gather_into_tensor(wire.view(torch.float32), mine.view(torch.float32))
        for r, count in enumerate(counts):
            if r != rank and count:
                row = starts[r] + sent
                out[row : row + count] = wire[r * width : r * width + count]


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
