"""Weight-free TileLang MQA operators for the simple QSA indexer;
the torch implementations are the fallback and the reference."""

import functools
import math
from typing import Optional

import torch

from sglang.srt.utils.device import (
    is_gfx95_supported,
    is_hip,
    is_npu,
)

_is_npu = is_npu()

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
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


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
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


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

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], dtype),  # type: ignore
            K: T.Tensor([keys, head_dim], dtype),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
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
                        Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                            n, qi
                        ]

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
        dtype: str = "bfloat16",
    ):
        """The packed prefill kernel with request-relative columns: row r's score
        for key ``Starts[r] + j`` lands in ``Logits[r, j]``, so the workspace is
        [rows, longest request] instead of [rows, all keys of the batch]. A
        second grid dimension splits each row block's key range, which keeps the
        grid full when few rows are scored."""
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
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))
                num_tiles = T.ceildiv(end_max - start_min, block_n)
                tiles_per_split = T.ceildiv(num_tiles, key_splits)
                tile_begin = by * tiles_per_split
                tile_count = T.max(T.min(num_tiles - tile_begin, tiles_per_split), 0)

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
                                Logits[row_base + qi, column] = reduced[n, qi]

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
    ):
        GROUP = 64
        group_rows = 4
        score_heads = 4
        assert heads == 8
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
            with T.Kernel(
                T.ceildiv(batch, group_rows), ctas_per_row, threads=threads
            ) as (request, cta):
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
                    for step in T.serial(T.ceildiv(num_groups - cta, ctas_per_row)):
                        group = step * ctas_per_row + cta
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

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            # Every global index below is clamped or proven in range, so the loads
            # are unconditional and issue together instead of one branch at a time.
            tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        }
    )
    def _tilelang_qsa_mqa_decode_grouped_gfx95_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 16,
        min_scored_len: int = 0,
        threads: int = 256,
        dtype: str = "bfloat16",
        groups_per_cta: int = 1,
    ):
        # MI355X verify rows: four consecutive rows x four real heads fill one
        # 16-wide MFMA tile, so a K group shared by the rows is read once. Each group
        # checks that every row maps each page it needs to the longest row's pool
        # page; otherwise (rows of different requests) it scores row by row.
        # Requires batch % 4 == 0 (checked by the caller).
        GROUP = 64
        group_rows = 4
        score_heads = 4
        assert heads >= score_heads
        assert GROUP % page_size == 0
        assert groups_per_cta == 1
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
            with T.Kernel(
                T.ceildiv(batch, group_rows),
                T.ceildiv(max_pages, sub_pages),
                threads=threads,
            ) as (request, group):
                row_base = request * group_rows
                q_shared = T.alloc_shared([group_rows, score_heads, head_dim], dtype)
                q_gemm = T.reshape(q_shared, (group_rows * score_heads, head_dim))
                k_shared = T.alloc_shared([GROUP, head_dim], dtype)
                scores = T.alloc_fragment([GROUP, group_rows * score_heads], T.float32)
                scores_3d = T.reshape(scores, (GROUP, group_rows, score_heads))
                reduced = T.alloc_fragment([GROUP, group_rows], T.float32)
                lens = T.alloc_local([group_rows], T.int32)
                table = T.alloc_local([group_rows, sub_pages], T.int32)
                pids = T.alloc_local([sub_pages], T.int32)
                context_len = T.alloc_var(T.int32)
                shared_pages = T.alloc_var(T.int32)
                # Independent loads first: the four lengths and the group's page-table
                # entries of all four rows (column clamped into the table).
                for qi in T.unroll(group_rows):
                    lens[qi] = ContextLens[row_base + qi]
                    for sp in T.unroll(sub_pages):
                        table[qi, sp] = PageTable[
                            row_base + qi,
                            T.min(group * sub_pages + sp, max_pages - 1),
                        ]
                context_len = 0
                for qi in T.unroll(group_rows):
                    if lens[qi] <= min_scored_len:
                        lens[qi] = 0
                    if lens[qi] > context_len:
                        context_len = lens[qi]
                        for sp in T.unroll(sub_pages):
                            pids[sp] = table[qi, sp]
                if group * GROUP < context_len:
                    T.copy(
                        Q[
                            row_base : row_base + group_rows,
                            0,
                            0:score_heads,
                            0:head_dim,
                        ],
                        q_shared,
                    )
                    shared_pages = 1
                    for qi in T.unroll(group_rows):
                        for sp in T.unroll(sub_pages):
                            if (group * sub_pages + sp) * page_size < lens[
                                qi
                            ] and table[qi, sp] != pids[sp]:
                                shared_pages = 0
                    if shared_pages == 1:
                        # Pages past the context are loaded from a clamped index and
                        # never written out.
                        for sp in T.unroll(sub_pages):
                            T.copy(
                                KCache[
                                    T.max(T.min(pids[sp], pages - 1), 0),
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
                            if position < lens[qi] and position < max_model_len:
                                Logits[row_base + qi, position] = (
                                    reduced[token, qi] / Scale
                                )
                    else:
                        for qr in T.serial(group_rows):
                            if group * GROUP < lens[qr]:
                                for sp in T.unroll(sub_pages):
                                    T.copy(
                                        KCache[
                                            T.max(T.min(table[qr, sp], pages - 1), 0),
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
                                    if (
                                        qi == qr
                                        and position < lens[qi]
                                        and position < max_model_len
                                    ):
                                        Logits[row_base + qi, position] = (
                                            reduced[token, qi] / Scale
                                        )

        return kernel

    # MI355X verify rows, LDS-free form of the grouped kernel above: each wavefront
    # scores one 16-key sub-page for four rows x four heads with K and Q loaded from
    # global memory straight into MFMA operand registers (no shared memory, no
    # barriers). The head-dim order inside the MFMA chain is a fixed permutation, so
    # the fp32 sums differ from the LDS kernel only by summation order.
    _QSA_DIRECT_SRC = r"""
#include <hip/hip_runtime.h>
#include <tl_templates/hip/common.h>
template <int HEADS, int MIN_SCORED>
__device__ __forceinline__ void qsa_mqa_direct_page(
    const bfloat16_t* __restrict__ Q, const bfloat16_t* __restrict__ K,
    const int* __restrict__ PT, const int* __restrict__ Lens,
    float* __restrict__ Logits, float scale, int max_pages, int pages,
    int max_model_len, int request, int group) {
  const int tid = (int)threadIdx.x;
  const int lane = tid & 63;
  const int sp = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row_base = request * 4;
  const int col = min(group * 4 + sp, max_pages - 1);
  int lens[4];
  int tab[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    lens[qi] = Lens[row_base + qi];
    tab[qi] = PT[(long)(row_base + qi) * (long)max_pages + col];
  }
  int ctx = 0;
  int pid = 0;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    if (lens[qi] <= MIN_SCORED) lens[qi] = 0;
    if (lens[qi] > ctx) { ctx = lens[qi]; pid = tab[qi]; }
  }
  const int pos0 = (group * 4 + sp) * 16;
  if (pos0 >= ctx) return;
  bool shared = true;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi)
    if (pos0 < lens[qi] && tab[qi] != pid) shared = false;
  const int t = lane & 15;
  __shared__ uint4 qsa_lds[4][16 * 17];
  uint4* wlds = qsa_lds[sp];
  const int kg = lane >> 4;
  // Q operand: column t = (row t>>2, head t&3); chunks i*4+kg of 8 elements.
  const bfloat16_t* qp = Q + ((long)(row_base + (t >> 2)) * HEADS + (t & 3)) * 128 + kg * 8;
  uint4 qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) qv[i] = *(const uint4*)(qp + i * 32);
  const int pos = pos0 + t;
  const long out_base = (long)row_base * (long)max_model_len + pos;
#pragma unroll 1
  for (int qr = 0; qr < 4; ++qr) {
    int page;
    if (shared) {
      page = pid;
    } else {
      if (pos0 >= lens[qr]) continue;
      page = tab[qr];
    }
    page = max(min(page, pages - 1), 0);
    // Coalesced page load (each instruction reads 1 KiB contiguously), then a
    // wave-private LDS transpose into the MFMA operand layout (no CTA barrier).
    const uint4* kp = (const uint4*)(K + (long)page * 2048) + lane;
    uint4 kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
      u32x4 x = __builtin_nontemporal_load((const u32x4*)(kp + i * 64));
      kv[i] = make_uint4(x.x, x.y, x.z, x.w);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) wlds[(i * 4 + kg) * 17 + t] = kv[i];
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] = wlds[t * 17 + i * 4 + kg];
    __builtin_amdgcn_wave_barrier();
    float32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bfloat16x4_vec* qa = (const bfloat16x4_vec*)&qv[i];
      const bfloat16x4_vec* ka = (const bfloat16x4_vec*)&kv[i];
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa[0], ka[0], acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa[1], ka[1], acc, 0, 0, 0);
    }
    float r = 0.f;
#pragma unroll
    for (int v = 0; v < 4; ++v) r = r + max(acc[v], 0.f);
    const int qi = kg;
    if ((shared || qi == qr) && pos < lens[qi] && pos < max_model_len)
      Logits[out_base + (long)qi * (long)max_model_len] = r / scale;
    if (shared) break;
  }
}
// P pages per wavefront (more K bytes in flight per wave, fewer CTAs).
typedef unsigned int qsa_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float qsa_mqa_score16(
    const uint4* __restrict__ qv, uint4* kv, uint4* wlds, int t, int kg) {
#pragma unroll
  for (int i = 0; i < 4; ++i) wlds[(i * 4 + kg) * 17 + t] = kv[i];
  __builtin_amdgcn_wave_barrier();
#pragma unroll
  for (int i = 0; i < 4; ++i) kv[i] = wlds[t * 17 + i * 4 + kg];
  __builtin_amdgcn_wave_barrier();
  float32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const bfloat16x4_vec* qa = (const bfloat16x4_vec*)&qv[i];
    const bfloat16x4_vec* ka = (const bfloat16x4_vec*)&kv[i];
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa[0], ka[0], acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa[1], ka[1], acc, 0, 0, 0);
  }
  float r = 0.f;
#pragma unroll
  for (int v = 0; v < 4; ++v) r = r + max(acc[v], 0.f);
  return r;
}
__device__ __forceinline__ void qsa_mqa_load_page(
    const bfloat16_t* __restrict__ K, int page, int lane, uint4* kv) {
  const uint4* kp = (const uint4*)(K + (long)page * 2048) + lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qsa_u32x4 x = __builtin_nontemporal_load((const qsa_u32x4*)(kp + i * 64));
    kv[i] = make_uint4(x.x, x.y, x.z, x.w);
  }
}
template <int HEADS, int MIN_SCORED, int P>
__device__ __forceinline__ void qsa_mqa_direct_pages(
    const bfloat16_t* __restrict__ Q, const bfloat16_t* __restrict__ K,
    const int* __restrict__ PT, const int* __restrict__ Lens,
    float* __restrict__ Logits, float scale, int max_pages, int pages,
    int max_model_len, int request, int group) {
  const int tid = (int)threadIdx.x;
  const int lane = tid & 63;
  const int sp = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row_base = request * 4;
  int lens[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) lens[qi] = Lens[row_base + qi];
  int tab[P][4];
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const int col = min((group * P + j) * 4 + sp, max_pages - 1);
#pragma unroll
    for (int qi = 0; qi < 4; ++qi)
      tab[j][qi] = PT[(long)(row_base + qi) * (long)max_pages + col];
  }
  int ctx = 0;
  int best = 0;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    if (lens[qi] <= MIN_SCORED) lens[qi] = 0;
    if (lens[qi] > ctx) { ctx = lens[qi]; best = qi; }
  }
  const int posg = (group * P * 4 + sp) * 16;
  if (posg >= ctx) return;
  const int t = lane & 15;
  __shared__ uint4 qsa_lds[4][16 * 17];
  uint4* wlds = qsa_lds[sp];
  const int kg = lane >> 4;
  const bfloat16_t* qp = Q + ((long)(row_base + (t >> 2)) * HEADS + (t & 3)) * 128 + kg * 8;
  uint4 qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) qv[i] = *(const uint4*)(qp + i * 32);
  const int qi = kg;
  bool all_shared = true;
  int pid[P];
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const int pos0 = posg + j * 64;
    int p = tab[j][0];
#pragma unroll
    for (int r = 1; r < 4; ++r) p = (r == best) ? tab[j][r] : p;
    pid[j] = p;
#pragma unroll
    for (int r = 0; r < 4; ++r)
      if (pos0 < lens[r] && tab[j][r] != p) all_shared = false;
  }
  if (all_shared) {
    uint4 kv[P][4];
#pragma unroll
    for (int j = 0; j < P; ++j)
      if (posg + j * 64 < ctx)
        qsa_mqa_load_page(K, max(min(pid[j], pages - 1), 0), lane, kv[j]);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const int pos = posg + j * 64 + t;
      if (posg + j * 64 >= ctx) break;
      const float r = qsa_mqa_score16(qv, kv[j], wlds, t, kg);
      if (pos < lens[qi] && pos < max_model_len)
        Logits[(long)(row_base + qi) * (long)max_model_len + pos] = r / scale;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const int pos0 = posg + j * 64;
    if (pos0 >= ctx) break;
    const int pos = pos0 + t;
    bool shared = true;
#pragma unroll
    for (int r = 0; r < 4; ++r)
      if (pos0 < lens[r] && tab[j][r] != pid[j]) shared = false;
#pragma unroll 1
    for (int qr = 0; qr < 4; ++qr) {
      int page;
      if (shared) {
        page = pid[j];
      } else {
        if (pos0 >= lens[qr]) continue;
        page = tab[j][qr];
      }
      page = max(min(page, pages - 1), 0);
      uint4 kv[4];
      qsa_mqa_load_page(K, page, lane, kv);
      const float r = qsa_mqa_score16(qv, kv, wlds, t, kg);
      if ((shared || qi == qr) && pos < lens[qi] && pos < max_model_len)
        Logits[(long)(row_base + qi) * (long)max_model_len + pos] = r / scale;
      if (shared) break;
    }
  }
}
"""

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        }
    )
    def _tilelang_qsa_mqa_decode_direct_gfx95_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 16,
        min_scored_len: int = 0,
        dtype: str = "bfloat16",
        pages_per_wave: int = 1,
    ):
        assert head_dim == 128 and page_size == 16 and heads >= 4
        sub_pages = 4 * pages_per_wave
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")
        func = (
            "qsa_mqa_direct_page<%d, %d>" % (heads, min_scored_len)
            if pages_per_wave == 1
            else "qsa_mqa_direct_pages<%d, %d, %d>"
            % (heads, min_scored_len, pages_per_wave)
        )

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], dtype),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], dtype),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                T.ceildiv(batch, 4), T.ceildiv(max_pages, sub_pages), threads=256
            ) as (request, group):
                T.import_source(_QSA_DIRECT_SRC)
                T.call_extern(
                    "handle",
                    func,
                    T.address_of(Q[0, 0, 0, 0]),
                    T.address_of(KCache[0, 0, 0, 0]),
                    T.address_of(PageTable[0, 0]),
                    T.address_of(ContextLens[0]),
                    T.address_of(Logits[0, 0]),
                    Scale,
                    max_pages,
                    pages,
                    max_model_len,
                    request,
                    group,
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
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    # A torch.cat of the padding rows would copy the whole [rows, keys] fp32 matrix,
    # doubling the dominant prefill buffer; allocate pre-padded instead.
    logits = torch.zeros((padded_rows, keys), dtype=torch.float32, device=q.device)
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
    )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits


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
) -> torch.Tensor:
    """Reference for the request-relative layout: ``out[r, j]`` is row r's
    score for key ``row_starts[r] + j`` for ``j < row_ends[r] - row_starts[r]``,
    and -inf elsewhere."""
    full = torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    columns = row_starts.to(q.device).long().reshape(-1, 1) + torch.arange(
        width, device=q.device
    )
    valid = columns < row_ends.to(q.device).long().reshape(-1, 1)
    gathered = full.gather(1, columns.clamp(max=max(k.shape[0] - 1, 0)))
    return gathered.masked_fill(~valid, -float("inf"))


def tilelang_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed prefill scoring into request-relative columns.

    Returns fp32 [rows, width] where ``[r, :row_ends[r] - row_starts[r]]`` holds
    the same values ``tilelang_qsa_mqa_prefill`` puts at
    ``[r, row_starts[r]:row_ends[r]]``. Columns past a row's length are left
    undefined: callers must read only each row's own section (the fast top-k
    reads ``[start, start + length)``). ``width`` must cover the longest row
    and comes from host lengths, so no device sync is needed to size it."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    if not rows or not keys:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    block_n = 64
    padding = (-rows) % block_q
    padded_rows = rows + padding
    logits = torch.empty((padded_rows, width), dtype=torch.float32, device=q.device)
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
        num_stages=_PREFILL_NUM_STAGES,
        dtype=_TILELANG_DTYPES[scoring_dtype],
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(scoring_dtype).contiguous(),
        logits,
        starts,
        ends,
    )
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    return logits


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


_GFX95_GROUPED_THREADS = 256


def _gfx95_grouped_groups_per_cta(rows: int) -> int:
    # Measured on MI355X (graph replay, 4..128 verify rows): one group per CTA over
    # the page-table-wide grid is fastest or within noise at every row count.
    return 1


def _direct_pages_per_wave(rows: int) -> int:
    # Measured on MI355X (graph replay, cold cache): two pages per wavefront win
    # 2-5% from 4 requests up (bandwidth bound) and lose latency on 1-2 requests;
    # four win from 24 requests up; eight pages per wavefront lose everywhere.
    if rows >= 96:
        return 4
    return 2 if rows >= 16 else 1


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
    if min_scored_len > 0:
        logits = torch.empty(
            (q.shape[0], max_model_len), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (q.shape[0], max_model_len),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    # MI355X: four wavefronts per CTA (about 1.5x) and consecutive groups per CTA over
    # a page-table-wide grid (bit-exact); other devices keep the kernel defaults. Two
    # groups per CTA up to 48 rows, four above: measured fastest at each row count
    # (q.shape[0] is fixed per CUDA graph; the per-row context is not known here).
    gfx95_launch = (
        {"threads": 256, "groups_per_cta": 2 if q.shape[0] <= 48 else 4}
        if is_gfx95_supported()
        else {}
    )
    # An empty page table would give the page-table-wide grid zero CTAs.
    if (
        not q.shape[0]
        or not max_model_len
        or (gfx95_launch and not page_table.shape[1])
    ):
        return logits
    # CUDA MMA accepts an eight-wide N dimension, while ROCm MFMA requires
    # sixteen. Zero-padding preserves the weight-free head sum on both paths.
    query_heads, head_dim = q.shape[1:]
    head_alignment = 16 if is_hip() else 8
    kernel_heads = max(
        head_alignment,
        ((query_heads + head_alignment - 1) // head_alignment) * head_alignment,
    )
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
    use_grouped = (
        rows_per_request == 4
        and 64 <= q.shape[0] <= 380
        and q.shape[0] % 4 == 0
        and (query_heads if num_query_heads is None else num_query_heads) == 4
        and kernel_heads == 8
        and head_dim == 128
        and page_size == 16
        and not is_hip()
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device) == (10, 7)
    )
    # MI355X verify rows: the rows of a request share one page-table row, so four
    # rows x four real heads fill one 16-wide MFMA tile and each K group is read
    # once per request instead of once per row (the 16-head Q is zero past head 4).
    use_grouped_gfx95 = (
        bool(gfx95_launch)
        and rows_per_request == 4
        and q.shape[0] % 4 == 0
        and (query_heads if num_query_heads is None else num_query_heads) == 4
        and kernel_heads >= 4
    )
    q_arg = q_kernel.unsqueeze(1).contiguous()
    k_arg = k_cache.to(scoring_dtype).contiguous()
    table_arg = page_table.to(device=q.device, dtype=torch.int32).contiguous()
    lens_arg = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    scale = float(score_scale or math.sqrt(head_dim))
    if use_grouped_gfx95 and page_size == 16 and head_dim == 128:
        _tilelang_qsa_mqa_decode_direct_gfx95_kernel(
            heads=kernel_heads,
            head_dim=head_dim,
            page_size=page_size,
            min_scored_len=min_scored_len,
            dtype=_TILELANG_DTYPES[scoring_dtype],
            pages_per_wave=_direct_pages_per_wave(q.shape[0]),
        )(q_arg, k_arg, table_arg, lens_arg, logits, scale)
        return logits
    if use_grouped_gfx95:
        _tilelang_qsa_mqa_decode_grouped_gfx95_kernel(
            heads=kernel_heads,
            head_dim=head_dim,
            page_size=page_size,
            min_scored_len=min_scored_len,
            threads=_GFX95_GROUPED_THREADS,
            dtype=_TILELANG_DTYPES[scoring_dtype],
            groups_per_cta=_gfx95_grouped_groups_per_cta(q.shape[0]),
        )(q_arg, k_arg, table_arg, lens_arg, logits, scale)
        return logits
    kernel = (
        _tilelang_qsa_mqa_decode_grouped_kernel
        if use_grouped
        else _tilelang_qsa_mqa_decode_kernel
    )
    # The gfx95 launch ignores ctas_per_row (groups_per_cta sets the grid); fixed so it
    # does not multiply the kernel specializations.
    ctas = (
        32
        if use_grouped
        else (1 if gfx95_launch else _decode_ctas_per_row(q.shape[0], q.device))
    )
    kernel(
        heads=kernel_heads,
        head_dim=head_dim,
        page_size=page_size,
        ctas_per_row=ctas,
        min_scored_len=min_scored_len,
        dtype=_TILELANG_DTYPES[scoring_dtype],
        **gfx95_launch,
    )(q_arg, k_arg, table_arg, lens_arg, logits, scale)
    return logits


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
) -> torch.Tensor:
    """Request-relative prefill scoring; see ``tilelang_qsa_mqa_prefill_relative``."""
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill_relative(
            q, k, row_starts, row_ends, width, score_scale
        )
    return torch_qsa_mqa_prefill_relative(
        q, k, row_starts, row_ends, width, score_scale
    )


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
]
