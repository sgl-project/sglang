"""Weight-free TileLang MQA operators for the simple QSA indexer;
the torch implementations are the fallback and the reference."""

import functools
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils.device import (
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_npu,
    is_sail,
    is_sm100_supported,
)

_is_npu = is_npu()
_align_logits = is_cuda() or is_hip()

try:
    import flashinfer.comm  # noqa: F401
except ImportError:
    pass

try:
    import tilelang
    from tilelang import language as T

    HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    HAS_TILELANG = False


def _qsa_decode_padded_heads(query_heads: int, *, grouped: bool = False) -> int:
    # PPU and ungrouped ROCm need n16. The grouped kernel already combines
    # four rows of four heads, so ROCm can use the same padding as CUDA.
    head_alignment = 16 if is_sail() or (is_hip() and not grouped) else 8
    return max(
        head_alignment,
        ((query_heads + head_alignment - 1) // head_alignment) * head_alignment,
    )


def qsa_logits_width(width: int) -> int:
    """Ragged top-k v2 loads four fp32 scores at a time. Pad the storage only."""
    return (width + 3) // 4 * 4 if _align_logits else width


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    keys = k.shape[0]
    width = qsa_logits_width(keys)
    # Pad the small key operand in the torch fallback, never the full logits.
    if width != keys:
        k = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, width - keys))
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill_(~valid, -float("inf"))[:, :keys]


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[-1]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, qsa_logits_width(max_model_len)),
        -float("inf"),
        dtype=torch.float32,
        device=q.device,
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits[:, :max_model_len]


# TileLang dtype names of the scoring-kernel operands. The logits stay fp32.
_TILELANG_DTYPES = {
    torch.bfloat16: "bfloat16",
    torch.float8_e4m3fn: "float8_e4m3fn",
}


# Pipeline depth of the prefill kernels. On ROCm one stage: TileLang's HIP codegen
# rejects a pipelined loop with a symbolic trip count at two or more stages
# (tile-ai/tilelang#4424). Go back to 3 once the ROCm image ships TileLang v0.1.16+,
# which has tile-ai/tilelang#3356 and #3547.
_PREFILL_NUM_STAGES = 1 if is_hip() else 3


def _scoring_dtype(q: torch.Tensor, k: torch.Tensor) -> torch.dtype:
    """The dtype both GEMM operands run in: fp8 only when Q and K already are."""
    if q.dtype == torch.float8_e4m3fn or k.dtype == torch.float8_e4m3fn:
        if q.dtype != k.dtype:
            raise ValueError(
                "QSA fp8 scoring needs Q and the compressed K in the same dtype, "
                f"got q={q.dtype} k={k.dtype}"
            )
        return torch.float8_e4m3fn
    return torch.bfloat16


if HAS_TILELANG:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        dtype: str = "bfloat16",
    ):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")
        width = T.dynamic("width")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], dtype),  # type: ignore
            K: T.Tensor([keys, head_dim], dtype),  # type: ignore
            Logits: T.Tensor([rows, width], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
                q_shared = T.alloc_shared([block_q * heads, head_dim], dtype)
                k_shared = T.alloc_shared([block_n, head_dim], dtype)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                T.copy(Q[row_base * heads, 0], q_shared)
                for ni in T.Pipelined(
                    T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
                ):
                    T.copy(K[start_min + ni * block_n, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        Logits[row_base + qi, start_min + ni * block_n + n] = (
                            reduced[n, qi] / Scale
                        )

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_relative_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        key_splits: int = 1,
        min_scored_len: int = 0,
        dtype: str = "bfloat16",
    ):
        """The packed prefill kernel with request-relative columns: row r's score
        for key ``Starts[r] + j`` lands in ``Logits[r, j]``, so the workspace is
        [rows, longest request] instead of [rows, all keys of the batch]. A
        second grid dimension splits each row block's key range, which keeps the
        grid full when few rows are scored. With ``min_scored_len`` > 0, row
        blocks whose rows all fit ``min_scored_len`` skip scoring entirely."""
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")
        width = T.dynamic("width")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], dtype),  # type: ignore
            K: T.Tensor([keys, head_dim], dtype),  # type: ignore
            Logits: T.Tensor([rows, width], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(T.ceildiv(rows, block_q), key_splits, threads=threads) as (
                bx,
                by,
            ):
                q_shared = T.alloc_shared([block_q * heads, head_dim], dtype)
                k_shared = T.alloc_shared([block_n, head_dim], dtype)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                max_row_len = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                max_row_len = 0
                for qi in T.serial(block_q):
                    row_start = T.min(Starts[row_base + qi], keys)
                    row_end = T.min(Ends[row_base + qi], keys)
                    start_min = T.min(start_min, row_start)
                    end_max = T.max(end_max, row_end)
                    max_row_len = T.max(max_row_len, row_end - row_start)
                num_tiles = T.alloc_var(T.int32)
                num_tiles = 0
                if max_row_len > min_scored_len:
                    num_tiles = T.ceildiv(end_max - start_min, block_n)
                tiles_per_split = T.ceildiv(num_tiles, key_splits)
                tile_begin = by * tiles_per_split
                tile_count = T.max(T.min(num_tiles - tile_begin, tiles_per_split), 0)

                if tile_count > 0:
                    T.copy(Q[row_base * heads, 0], q_shared)
                for ti in T.Pipelined(tile_count, num_stages=num_stages):
                    key_base = start_min + (tile_begin + ti) * block_n
                    T.copy(K[key_base, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        column = key_base + n - Starts[row_base + qi]
                        # A row block can straddle requests; keep each row to
                        # its own window.
                        if column >= 0:
                            if column < width:
                                Logits[row_base + qi, column] = reduced[n, qi] / Scale

        return kernel

    @tilelang.jit
    def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(rows, threads=threads) as bx:
                tx = T.thread_binding(0, threads, thread="threadIdx.x")
                for block in T.Pipelined(T.ceildiv(keys, block_k)):
                    for item in T.serial(block_k // threads):
                        column = block * block_k + item * threads + tx
                        if column < Starts[bx] or column >= Ends[bx]:
                            Logits[bx, column] = -T.infinity(T.float32)

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        ctas_per_row: int = 1,
        min_scored_len: int = 0,
        threads: int = 128,
        dtype: str = "bfloat16",
        groups_per_cta: int = 0,
    ):
        # The MMA layout needs 64 GEMM rows; a compressed page has full_page // ratio,
        # so pages are packed as sub-pages of one 64-row tile.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], dtype),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], dtype),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            # groups_per_cta == 0: a fixed number of CTAs per row strides over that
            # row's groups, so the grid does not scale with the page-table width.
            # groups_per_cta > 0: each CTA scores that many consecutive groups and
            # the grid spans the page table; CTAs past a row's context exit at once.
            grid_y = (
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta)
                if groups_per_cta > 0
                else ctas_per_row
            )
            with T.Kernel(batch, grid_y, threads=threads) as (bx, cta):
                q_shared = T.alloc_shared([heads, head_dim], dtype)
                k_shared = T.alloc_shared([GROUP, head_dim], dtype)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                context_len = T.alloc_var(T.int32)
                context_len = ContextLens[bx]
                num_groups = T.ceildiv(context_len, GROUP)

                # Rows at or below min_scored_len select every block, so their
                # scores are never read. Branches on groups_per_cta are trace-time,
                # keeping ROCm-only terms out of the CUDA kernel.
                if (
                    context_len > min_scored_len and cta * groups_per_cta < num_groups
                    if groups_per_cta > 0
                    else context_len > min_scored_len
                ):
                    T.copy(Q[bx, 0, :, :], q_shared)
                    for step in T.serial(
                        groups_per_cta
                        if groups_per_cta > 0
                        else T.ceildiv(num_groups, ctas_per_row)
                    ):
                        group = (
                            cta * groups_per_cta + step
                            if groups_per_cta > 0
                            else step * ctas_per_row + cta
                        )
                        if group < num_groups:
                            # TileLang's pipeliner rejects dynamic loops around smem
                            # copies; unroll the sub-pages at the Python level.
                            for sp in range(sub_pages):
                                if (group * sub_pages + sp) * page_size < context_len:
                                    T.copy(
                                        KCache[
                                            PageTable[bx, group * sub_pages + sp],
                                            :,
                                            0,
                                            :,
                                        ],
                                        k_shared[
                                            sp * page_size : (sp + 1) * page_size, :
                                        ],
                                    )
                            T.gemm(
                                k_shared,
                                q_shared,
                                scores,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
                            for token, head in T.Parallel(GROUP, heads):
                                scores[token, head] = T.max(scores[token, head], 0.0)
                            T.reduce_sum(scores, reduced, dim=1, clear=True)
                            for token in T.Parallel(GROUP):
                                position = group * GROUP + token
                                if position < context_len:
                                    Logits[bx, position] = reduced[token] / Scale

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_grouped_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        ctas_per_row: int = 1,
        min_scored_len: int = 0,
        threads: int = 128,
        dtype: str = "bfloat16",
        page_table_grid: bool = False,
    ):
        GROUP = 64
        group_rows = 4
        score_heads = 4
        assert heads >= score_heads and heads % 8 == 0
        assert GROUP % page_size == 0
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], dtype),
            KCache: T.Tensor([pages, page_size, 1, head_dim], dtype),
            PageTable: T.Tensor([batch, max_pages], T.int32),
            ContextLens: T.Tensor([batch], T.int32),
            Logits: T.Tensor([batch, max_model_len], T.float32),
            Scale: T.float32,
        ):
            # On gfx950 each CTA handles one group; excess CTAs exit early.
            grid_y = (
                T.ceildiv(max_pages, sub_pages) if page_table_grid else ctas_per_row
            )
            with T.Kernel(T.ceildiv(batch, group_rows), grid_y, threads=threads) as (
                request,
                cta,
            ):
                row_base = request * group_rows
                q_shared = T.alloc_shared([group_rows, score_heads, head_dim], dtype)
                q_gemm = T.reshape(q_shared, (group_rows * score_heads, head_dim))
                k_shared = T.alloc_shared([GROUP, head_dim], dtype)
                scores = T.alloc_fragment([GROUP, group_rows * score_heads], T.float32)
                scores_3d = T.reshape(scores, (GROUP, group_rows, score_heads))
                reduced = T.alloc_fragment([GROUP, group_rows], T.float32)
                context_len = T.alloc_var(T.int32)
                table_row = T.alloc_var(T.int32)
                # Graph verify rows share page prefixes and have increasing lengths.
                table_row = T.min(row_base + group_rows - 1, batch - 1)
                context_len = ContextLens[table_row]
                num_groups = T.ceildiv(context_len, GROUP)
                if context_len > min_scored_len and cta < num_groups:
                    T.copy(
                        Q[
                            row_base : row_base + group_rows,
                            0,
                            0:score_heads,
                            0:head_dim,
                        ],
                        q_shared,
                    )
                    for step in T.serial(
                        1
                        if page_table_grid
                        else T.ceildiv(num_groups - cta, ctas_per_row)
                    ):
                        group = cta if page_table_grid else step * ctas_per_row + cta
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < context_len:
                                T.copy(
                                    KCache[
                                        PageTable[table_row, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[sp * page_size : (sp + 1) * page_size, :],
                                )
                        T.gemm(
                            k_shared,
                            q_gemm,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, qi, head in T.Parallel(
                            GROUP, group_rows, score_heads
                        ):
                            scores_3d[token, qi, head] = T.max(
                                scores_3d[token, qi, head], 0.0
                            )
                        T.reduce_sum(scores_3d, reduced, dim=2, clear=True)
                        for token, qi in T.Parallel(GROUP, group_rows):
                            position = group * GROUP + token
                            if row_base + qi < batch:
                                if (
                                    ContextLens[row_base + qi] > min_scored_len
                                    and position < ContextLens[row_base + qi]
                                ):
                                    Logits[row_base + qi, position] = (
                                        reduced[token, qi] / Scale
                                    )

        return kernel


def tilelang_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Validated TileLang packed prefill kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    width = qsa_logits_width(keys)
    if not rows or not keys:
        return torch.empty((rows, width), dtype=torch.float32, device=q.device)[
            :, :keys
        ]
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    # A torch.cat of the padding rows would copy the whole [rows, keys] fp32 matrix,
    # doubling the dominant prefill buffer; allocate pre-padded instead.
    logits = torch.zeros((padded_rows, width), dtype=torch.float32, device=q.device)
    scoring_dtype = _scoring_dtype(q, k)
    q_padded = q.to(scoring_dtype).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_kernel(
        heads=heads,
        head_dim=head_dim,
        block_q=block_q,
        num_stages=_PREFILL_NUM_STAGES,
        dtype=_TILELANG_DTYPES[scoring_dtype],
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(scoring_dtype).contiguous(),
        logits,
        starts,
        ends,
        float(score_scale or math.sqrt(head_dim)),
    )
    # Keep the physical width for the contiguous TileLang mask kernel.
    logits = logits[:rows]
    _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits[:, :keys]


# Key-split levels for the relative prefill kernel; few levels bound the
# TileLang specializations.
_PREFILL_KEY_SPLIT_LEVELS = (1, 2, 4, 8, 16, 32, 64)


def _prefill_key_splits(row_blocks: int, width: int, block_n: int, device) -> int:
    """Enough key splits for about two CTAs per SM, never more than the tiles."""
    wanted = -(-2 * _num_sms(device.index or 0) // max(row_blocks, 1))
    max_useful = max(1, -(-width // block_n))
    for level in _PREFILL_KEY_SPLIT_LEVELS:
        if level >= wanted or level >= max_useful:
            return level
    return _PREFILL_KEY_SPLIT_LEVELS[-1]


def torch_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """Reference for the request-relative layout: ``out[r, j]`` is row r's
    score for key ``row_starts[r] + j`` for ``j < row_ends[r] - row_starts[r]``,
    and -inf elsewhere."""
    del min_scored_len
    full = torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    columns = row_starts.to(q.device).long().reshape(-1, 1) + torch.arange(
        qsa_logits_width(width), device=q.device
    )
    valid = columns < row_ends.to(q.device).long().reshape(-1, 1)
    gathered = full.gather(1, columns.clamp(max=max(k.shape[0] - 1, 0)))
    return gathered.masked_fill_(~valid, -float("inf"))[:, :width]


def tilelang_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """Packed prefill scoring into request-relative columns.

    Returns fp32 [rows, width] where ``[r, :row_ends[r] - row_starts[r]]`` holds
    the same values ``tilelang_qsa_mqa_prefill`` puts at
    ``[r, row_starts[r]:row_ends[r]]``. Columns past a row's length are left
    undefined: callers must read only each row's own section (the fast top-k
    reads ``[start, start + length)``). With ``min_scored_len`` > 0, row blocks
    whose rows all fit ``min_scored_len`` are left unscored (only for a top-k
    that selects every block of a row that fits k without reading its scores).
    ``width`` must cover the longest row and comes from host lengths, so no
    device sync is needed to size it."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    padded_width = qsa_logits_width(width)
    if not rows or not keys:
        return torch.full(
            (rows, padded_width), -float("inf"), dtype=torch.float32, device=q.device
        )[:, :width]
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    block_n = 64
    padding = (-rows) % block_q
    padded_rows = rows + padding
    logits = torch.empty(
        (padded_rows, padded_width), dtype=torch.float32, device=q.device
    )
    scoring_dtype = _scoring_dtype(q, k)
    q_padded = q.to(scoring_dtype).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_relative_kernel(
        heads=heads,
        head_dim=head_dim,
        block_n=block_n,
        block_q=block_q,
        key_splits=_prefill_key_splits(
            padded_rows // block_q, width, block_n, q.device
        ),
        min_scored_len=min_scored_len,
        num_stages=_PREFILL_NUM_STAGES,
        dtype=_TILELANG_DTYPES[scoring_dtype],
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(scoring_dtype).contiguous(),
        logits,
        starts,
        ends,
        float(score_scale or math.sqrt(head_dim)),
    )
    return logits[:rows, :width]


# CTAs per decode row: few enough levels to bound the TileLang specializations, and
# a grid of about four waves (at least one CTA per row).
_DECODE_CTAS_PER_ROW_LEVELS = (1, 16, 256)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _decode_ctas_per_row(rows: int, device: torch.device) -> int:
    wanted = -(-4 * _num_sms(device.index or 0) // max(rows, 1))
    for level in _DECODE_CTAS_PER_ROW_LEVELS:
        if level >= wanted:
            return level
    return _DECODE_CTAS_PER_ROW_LEVELS[-1]


def tilelang_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
    rows_per_request: int = 1,
    num_query_heads: Optional[int] = None,
) -> torch.Tensor:
    """Validated TileLang paged decode kernel with weights removed.

    With ``min_scored_len`` > 0, rows whose context length is at most that are not
    scored and the logits past each row's context length are left unset: only for
    a top-k that selects every block of a row that fits k and reads nothing past
    the length."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    logits = torch.empty(
        (q.shape[0], qsa_logits_width(max_model_len)),
        dtype=torch.float32,
        device=q.device,
    )
    if min_scored_len <= 0:
        logits.fill_(-float("inf"))
    # MI355X: four wavefronts per CTA (about 1.5x) and consecutive groups per CTA over
    # a page-table-wide grid (bit-exact); other devices keep the kernel defaults. Two
    # groups per CTA up to 48 rows, four above: measured fastest at each row count
    # (q.shape[0] is fixed per CUDA graph; the per-row context is not known here).
    is_gfx95 = is_gfx95_supported()
    gfx95_launch = (
        {"threads": 256, "groups_per_cta": 2 if q.shape[0] <= 48 else 4}
        if is_gfx95
        else {}
    )
    # An empty page table would give the page-table-wide grid zero CTAs.
    if (
        not q.shape[0]
        or not max_model_len
        or (gfx95_launch and not page_table.shape[1])
    ):
        return logits[:, :max_model_len]
    query_heads, head_dim = q.shape[1:]
    use_grouped = (
        rows_per_request == 4
        and q.shape[0] <= 380
        and q.shape[0] % 4 == 0
        and (query_heads if num_query_heads is None else num_query_heads) == 4
        and head_dim == 128
        and page_size == 16
        and q.is_cuda
        and (
            (is_gfx95 and query_heads <= 16)
            or (
                not is_hip()
                and query_heads <= 8
                and q.shape[0] >= 64
                and torch.cuda.get_device_capability(q.device) == (10, 7)
            )
        )
    )
    # Zero-padding preserves the weight-free head sum on every path.
    kernel_heads = _qsa_decode_padded_heads(query_heads, grouped=use_grouped)
    scoring_dtype = _scoring_dtype(q, k_cache)
    q_kernel = q.to(scoring_dtype)
    if kernel_heads != query_heads:
        q_kernel = torch.cat(
            [
                q_kernel,
                q_kernel.new_zeros(q.shape[0], kernel_heads - query_heads, head_dim),
            ],
            dim=1,
        )
    if use_grouped:
        # MI355X: four wavefronts and one key group per CTA. SM107 keeps
        # its fixed grid of 32 CTAs per request.
        kernel = _tilelang_qsa_mqa_decode_grouped_kernel(
            heads=kernel_heads,
            head_dim=head_dim,
            page_size=page_size,
            ctas_per_row=32,
            min_scored_len=min_scored_len,
            threads=256 if is_gfx95 else 128,
            dtype=_TILELANG_DTYPES[scoring_dtype],
            page_table_grid=is_gfx95,
        )
    else:
        kernel = _tilelang_qsa_mqa_decode_kernel(
            heads=kernel_heads,
            head_dim=head_dim,
            page_size=page_size,
            # The gfx95 launch ignores ctas_per_row (groups_per_cta sets the grid);
            # fixed so it does not multiply the kernel specializations.
            ctas_per_row=(
                1 if gfx95_launch else _decode_ctas_per_row(q.shape[0], q.device)
            ),
            min_scored_len=min_scored_len,
            dtype=_TILELANG_DTYPES[scoring_dtype],
            **gfx95_launch,
        )
    kernel(
        q_kernel.unsqueeze(1).contiguous(),
        k_cache.to(scoring_dtype).contiguous(),
        page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
        logits,
        float(score_scale or math.sqrt(head_dim)),
    )
    return logits[:, :max_model_len]


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    if _is_npu:
        if score_scale is not None:
            raise ValueError("Custom MQA scale is outside the model contract")
        from sgl_kernel_npu.operators.indexer import qsa_mqa_packed

        return qsa_mqa_packed(q, k, row_starts, row_ends)
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """Request-relative prefill scoring; see ``tilelang_qsa_mqa_prefill_relative``."""
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill_relative(
            q, k, row_starts, row_ends, width, score_scale, min_scored_len
        )
    return torch_qsa_mqa_prefill_relative(
        q, k, row_starts, row_ends, width, score_scale, min_scored_len
    )


_DECODE_UNIFORM_BLOCK_N = 64
_SM100_103_CAPABILITIES = ((10, 0), (10, 3))


def _uniform_decode_grid_n(
    num_requests: int, columns: int, device: torch.device
) -> int:
    num_tiles = triton.cdiv(columns, _DECODE_UNIFORM_BLOCK_N)
    if num_tiles <= 1:
        return 1
    num_sms = (
        _num_sms(
            device.index if device.index is not None else torch.cuda.current_device()
        )
        if device.type == "cuda"
        else 128
    )
    max_n_programs = max(1, triton.cdiv(num_sms * 4, max(num_requests, 1)))
    return min(num_tiles, max_n_programs)


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    context_lens_ptr,
    logits_ptr,
    inv_scale,
    stride_q_row,
    stride_q_head,
    stride_cache_page,
    stride_cache_tok,
    stride_table_row,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    MAX_MODEL_LEN: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HEADS_PADDED: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    N_DOT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_SCORED_LEN: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    """Share compressed K-cache loads across all verify rows of each request.

    Each CTA handles one request (``DECODE_QUERY_LEN`` consecutive rows) and
    strides across visible ``BLOCK_N`` compressed key tiles with step
    ``tl.num_programs(1)``, bounding launch grids even for long-context tables.
    """
    request = tl.program_id(0)
    prog_n = tl.program_id(1)
    num_progs_n = tl.num_programs(1)
    N_ROWS: tl.constexpr = N_DOT // NUM_HEADS_PADDED
    query_offsets = tl.arange(0, N_ROWS)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(context_lens_ptr + rows, mask=valid_query_offsets, other=0)
    max_visible = tl.max(visible, axis=0)
    if max_visible <= MIN_SCORED_LEN:
        return

    num_columns = tl.minimum(PAGE_TABLE_WIDTH * PAGE_SIZE, MAX_MODEL_LEN)
    num_visible_tiles = tl.cdiv(tl.minimum(max_visible, num_columns), BLOCK_N)
    if prog_n >= num_visible_tiles:
        return

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, N_DOT)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    q_rows = (request * DECODE_QUERY_LEN + query_offset).to(tl.int64)
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    # Verify rows share page prefixes with increasing lengths; the last row holds
    # all pages visible to the request (matching TileLang's grouped contract).
    table_row = (request * DECODE_QUERY_LEN + (DECODE_QUERY_LEN - 1)).to(tl.int64)
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(prog_n, num_visible_tiles, num_progs_n, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = (columns < max_visible) & (columns < num_columns)
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + table_row * stride_table_row + logical_page,
            mask=live,
            other=0,
        )
        physical_page = tl.maximum(physical_page, 0)
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_page
            + page_offset[:, None] * stride_cache_tok
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(scores, (BLOCK_N, N_ROWS, NUM_HEADS_PADDED))
        summed = tl.sum(scores, axis=2) * inv_scale
        tl.store(
            logits_ptr
            + rows[None, :].to(tl.int64) * stride_logits_row
            + columns[:, None],
            summed,
            mask=valid_query_offsets[None, :]
            & (visible[None, :] > MIN_SCORED_LEN)
            & (columns[:, None] < num_columns)
            & (columns[:, None] < visible[None, :]),
        )


def triton_qsa_mqa_decode_uniform(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
    rows_per_request: int = 1,
    num_query_heads: Optional[int] = None,
) -> torch.Tensor:
    """Blackwell uniform-batch paged MQA decode sharing K-cache across verify rows."""
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    num_rows, padded_heads, head_dim = q.shape
    num_heads = padded_heads if num_query_heads is None else num_query_heads
    if rows_per_request <= 0:
        raise ValueError(
            "Uniform QSA MQA decode requires rows_per_request > 0, "
            f"got {rows_per_request}"
        )
    if num_heads <= 0 or num_heads > padded_heads:
        raise ValueError(
            f"Uniform QSA MQA decode requires 0 < num_query_heads <= {padded_heads}, "
            f"got {num_heads}"
        )
    if num_rows % rows_per_request != 0:
        raise ValueError(
            f"Uniform QSA MQA decode requires rows ({num_rows}) divisible by "
            f"rows_per_request ({rows_per_request})"
        )
    logits_width = qsa_logits_width(max_model_len)
    if min_scored_len > 0:
        logits = torch.empty(
            (num_rows, logits_width), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (num_rows, logits_width),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if num_rows == 0 or max_model_len == 0 or page_table.shape[1] == 0:
        return logits[:, :max_model_len]

    scoring_dtype = _scoring_dtype(q, k_cache)
    q_in = q[:, :num_heads, :]
    if q_in.dtype != scoring_dtype:
        q_in = q_in.to(scoring_dtype)
    if q_in.stride(2) != 1:
        q_in = q_in.contiguous()
    k_in = k_cache.to(scoring_dtype).contiguous()
    pt_in = page_table.to(device=q.device, dtype=torch.int32).contiguous()
    lens_in = context_lens.to(device=q.device, dtype=torch.int32).contiguous()

    page_size = int(k_in.shape[1])
    page_table_width = int(pt_in.shape[1])
    num_requests = num_rows // rows_per_request
    columns = min(page_table_width * page_size, max_model_len)
    grid = (
        num_requests,
        _uniform_decode_grid_n(num_requests, columns, q.device),
    )
    inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))
    dql_pad = triton.next_power_of_2(rows_per_request)
    nh_pad = triton.next_power_of_2(num_heads)
    n_dot = max(16, dql_pad * nh_pad)
    # FP8 tl.dot requires K >= 32.
    block_d = max(32, triton.next_power_of_2(head_dim))
    _qsa_mqa_paged_uniform_kernel[grid](
        q_in,
        k_in,
        pt_in,
        lens_in,
        logits,
        inv_scale,
        q_in.stride(0),
        q_in.stride(1),
        k_in.stride(0),
        k_in.stride(1),
        pt_in.stride(0),
        logits.stride(0),
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=page_table_width,
        MAX_MODEL_LEN=max_model_len,
        NUM_HEADS=num_heads,
        NUM_HEADS_PADDED=nh_pad,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        DECODE_QUERY_LEN=rows_per_request,
        N_DOT=n_dot,
        BLOCK_N=_DECODE_UNIFORM_BLOCK_N,
        MIN_SCORED_LEN=min_scored_len,
        STAGES=2,
        num_warps=1 if scoring_dtype == torch.float8_e4m3fn else 2,
    )
    return logits[:, :max_model_len]


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
    rows_per_request: int = 1,
    num_query_heads: Optional[int] = None,
) -> torch.Tensor:
    if _is_npu:
        if score_scale is not None:
            raise ValueError("Custom MQA scale is outside the model contract")
        from sgl_kernel_npu.operators.indexer import qsa_mqa_paged

        return qsa_mqa_paged(q, k_cache, page_table, context_lens, max_model_len)
    if (
        q.is_cuda
        and not is_hip()
        and is_sm100_supported()
        and not is_batch_invariant_mode_enabled()
        and rows_per_request > 1
        and q.shape[0] >= 96
        and q.shape[0] % rows_per_request == 0
        and torch.cuda.get_device_capability(q.device) in _SM100_103_CAPABILITIES
    ):
        return triton_qsa_mqa_decode_uniform(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            score_scale,
            min_scored_len=min_scored_len,
            rows_per_request=rows_per_request,
            num_query_heads=num_query_heads,
        )
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_decode(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            score_scale,
            min_scored_len=min_scored_len,
            rows_per_request=rows_per_request,
            num_query_heads=num_query_heads,
        )
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


__all__ = [
    "HAS_TILELANG",
    "qsa_mqa_decode",
    "qsa_mqa_prefill",
    "qsa_mqa_prefill_relative",
    "tilelang_qsa_mqa_decode",
    "tilelang_qsa_mqa_prefill",
    "tilelang_qsa_mqa_prefill_relative",
    "torch_qsa_mqa_decode",
    "torch_qsa_mqa_prefill",
    "torch_qsa_mqa_prefill_relative",
    "triton_qsa_mqa_decode_uniform",
]
