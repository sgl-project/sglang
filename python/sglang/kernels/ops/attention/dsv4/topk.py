from __future__ import annotations

import logging
from typing import Optional

import torch
from packaging.version import InvalidVersion, Version

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_xpu

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .utils import make_name

logger = logging.getLogger(__name__)


@cache_once
def _jit_topk_v2_module(
    deterministic: bool = False,
    bf16_scores: bool = False,
    trigger_at_entry: bool = False,
):
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    # The DSA decode context-parallel merge needs index-ordered ties on its own
    # calls, whatever the process-wide mode.
    mode = 2 if deterministic else envs.SGLANG_TOPK_V2_MODE.get()
    assert mode in (0, 1, 2), f"SGLANG_TOPK_V2_MODE must be 0, 1 or 2, got {mode}"
    extra_cuda_cflags = [f"-DSGL_TOPK_MODE={mode}"]
    if bf16_scores:
        extra_cuda_cflags.append("-DSGL_TOPK_SCORE_BF16")
    if trigger_at_entry:
        extra_cuda_cflags.append("-DSGL_TOPK_TRIGGER_AT_ENTRY")
    arch = current_arch()
    # on CUDA, ptxas schedules kernels in parallel to speed up compilation
    if arch.cuda is not None:
        extra_cuda_cflags.append("-Xptxas=--split-compile=0")
    # Enable each cluster path only when its occupancy probe reports capacity.
    if arch.cuda is not None and arch.cuda.supports_cluster:
        probes = [(8, 2), (16, 1)]
        # The sm_103 small-batch split asks whether its C8 launch fits at one CTA per SM;
        # elsewhere SGL_TOPK_V2_MAX_C8_OCC1 keeps its zero default.
        if arch.cuda.is_sm(10, 3):
            probes.insert(0, (8, 1))
        for cluster_size, occupancy in probes:
            try:
                max_active_clusters = get_max_active_clusters(
                    cluster_size=cluster_size,
                    occupancy=occupancy,
                )
            except NoSchedulableClustersError:
                max_active_clusters = 0
            extra_cuda_cflags.append(
                f"-DSGL_TOPK_V2_MAX_C{cluster_size}_OCC{occupancy}={max_active_clusters}"
            )
        # B200 and B300 can report the same cluster count and share the sm_100
        # family build, so the device selects the B200-tuned plan column.
        extra_cuda_cflags.append(
            f"-DSGL_TOPK_V2_DEVICE_SM100={int(arch.cuda.is_sm(10, 0))}"
        )
        # The small-batch Register4 cutoff is measured on sm_103 only.
        extra_cuda_cflags.append(
            f"-DSGL_TOPK_V2_DEVICE_SM103={int(arch.cuda.is_sm(10, 3))}"
        )
    args = make_cpp_args(arch.cuda is not None and arch.supports_pdl)
    kernel = f"TopKKernel<{args}>"
    wrappers = [
        ("topk_transform_paged", f"{kernel}::transform_paged"),
        ("topk_transform_ragged", f"{kernel}::transform_ragged"),
        ("topk_transform_packed", f"{kernel}::transform_packed"),
        ("topk_transform_candidates", f"{kernel}::transform_candidates"),
        ("topk_transform_candidates_paged", f"{kernel}::transform_candidates_paged"),
        ("topk_plan", f"{kernel}::plan"),
        ("topk_transform_kpool", f"{kernel}::transform_kpool"),
        ("topk_transform_kpool_ragged", f"{kernel}::transform_kpool_ragged"),
    ]
    return load_jit(
        make_name("topk_v2"),
        *args,
        f"mode{mode}"
        + ("_bf16" if bf16_scores else "")
        + ("_entry" if trigger_at_entry else ""),
        extra_cuda_cflags=extra_cuda_cflags,
        cuda_files=["deepseek_v4/topk_v2.cuh"],
        cuda_wrappers=wrappers,
    )


@cache_once
def _jit_topk_bf16_small_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("topk_bf16_small"),
        *args,
        cuda_files=["deepseek_v4/topk_bf16_small.cuh"],
        cuda_wrappers=[("topk_transform", f"TopKBF16Kernel<{args}>::transform")],
    )


def topk_transform_bf16_small(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
) -> None:
    """bf16 top-k for rows of at most 16384 scores (the DeepSeek-V4.1 sparse
    indexer's consumer rows), fused with a page-table transform.

    Row ``b`` selects the ``k = out_page_indices.shape[1]`` best of its first
    ``seq_lens[b]`` scores (``k`` at most 2048); a selected index ``i`` is
    written as ``page_table[b, i // page_size] * page_size + i % page_size``,
    in no particular order, and ``-1`` fills the slots past
    ``min(k, seq_lens[b])``. Selection is exact (two radix passes over the raw
    bf16 bytes locate the k-th largest value); which of the elements equal to
    it fill the last slots is arbitrary. NaN scores are not supported.
    """
    _jit_topk_bf16_small_module().topk_transform(
        scores, seq_lens, page_table, out_page_indices, page_size
    )


def topk_transform_paged_aot(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """The ROCm / XPU AOT paged top-k (top-k <= 1024), for those platforms with
    SGLANG_OPT_USE_TOPK_V2 off. CUDA has no such kernel: use
    :func:`topk_transform_paged_v2`."""
    if is_hip_runtime():
        torch.ops.sgl_kernel.deepseek_v4_topk_transform_512(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    elif is_xpu():
        torch.ops.sgl_kernel.topk_transform(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    else:
        raise RuntimeError("CUDA paged top-k runs topk_transform_paged_v2")


# metadata is (batch+1, 2) int32: row 0 = {cluster_threshold, num_cluster_items};
# rows 1..N = {batch_id, seq_len} of items routed to the persistent cluster pool.
_PLAN_METADATA_INTS_PER_BATCH = 2


def plan_topk_v2(
    seq_lens: torch.Tensor,
    static_threshold: int = -1,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Preprocess the per-batch routing plan for :func:`topk_transform_paged_v2`.
    NOTE: every entry of ``seq_lens`` must be NON-NEGATIVE.

    :param static_threshold: If a batch item has `seq_len` > `static_threshold`,
                             prefer the cluster implementation.
                             Negative number means internal heuristic.
    """
    module = _jit_topk_v2_module()
    bs = seq_lens.shape[0]
    metadata = (
        seq_lens.new_empty(bs + 1, _PLAN_METADATA_INTS_PER_BATCH)
        if out is None
        else out
    )
    module.topk_plan(seq_lens, metadata, static_threshold)
    return metadata


def topk_v2_plan_is_written(seq_lens: torch.Tensor) -> bool:
    """Whether :func:`plan_topk_v2` writes a plan for these lengths. Small
    batches and devices without clusters leave the plan buffer untouched."""
    probe = torch.full(
        (seq_lens.shape[0] + 1, _PLAN_METADATA_INTS_PER_BATCH),
        -1,
        dtype=torch.int32,
        device=seq_lens.device,
    )
    _jit_topk_v2_module().topk_plan(seq_lens, probe, -1)
    return probe[0, 1].item() != -1


def topk_transform_ragged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_offsets: torch.Tensor,
    out_indices: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    """Ragged (prefill) fused top-k for a contiguous-KV score matrix.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]`` (``ks =
    row_starts[i]``, 0 when ``row_starts`` is omitted) and writes
    ``selected_position + out_offsets[i]`` into ``out_indices``, ``-1`` padded.
    With the production convention ``out_offsets == row_starts`` that is the
    column index itself, i.e. the token's slot in the batch's flattened KV.

    Unlike :func:`topk_transform_paged_v2` this needs no page table and no plan
    (the cluster path only pays off for very few rows, and prefill has many).

    NOTE: ``scores`` is written in place -- the <= 3 columns ahead of each
    row's window that the 16-byte-aligned read base pulls in are masked out.
    They are invalid for that row and the buffer must have no other consumer.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.
    """
    if is_xpu():
        torch.ops.sgl_kernel.topk_transform_ragged(
            scores,
            seq_lens,
            out_indices,
            out_offsets,
            row_starts,
        )
        return
    module = _jit_topk_v2_module(deterministic, scores.dtype == torch.bfloat16)
    module.topk_transform_ragged(scores, seq_lens, row_starts, out_offsets, out_indices)


# Candidate rows longer than this split over a cluster of blocks.
_CANDIDATES_CLUSTER_FLOOR = 16384


def _candidates_cluster_size(rows: int) -> int:
    # SM90 / SM100 only, as SUPPORT_CLUSTER in topk_impl.cuh builds the cluster path.
    arch = current_arch()
    if rows <= 0 or not (arch.is_sm(9) or arch.is_sm(10)):
        return 0
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    for size in (4, 2):
        try:
            if rows <= get_max_active_clusters(size, occupancy=1):
                return size
        except NoSchedulableClustersError:
            continue
    return 0


def topk_transform_candidates_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_candidates: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    row_starts: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    cluster_size: Optional[int] = None,
    cluster_floor: int = _CANDIDATES_CLUSTER_FLOOR,
) -> None:
    """Ragged top-k emitting candidates for a distributed top-k merge.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]`` (``ks
    = row_starts[i]``, 0 when omitted) exactly as :func:`topk_transform_ragged_v2`
    does, and writes ``out_candidates[i]`` (``[topk, 2]`` int32) = (fp32 score
    bits, ``position * dcp_size + dcp_rank``) per selected position, ``(0, -1)``
    padded: local position ``l`` of rank ``dcp_rank`` is global position
    ``l * dcp_size + dcp_rank`` under decode context parallelism.

    ``cluster_size`` None picks one from the row count (rows starting at
    column 0 only); 0 keeps one block per row.

    NOTE: ``scores`` is written in place as for the ragged entry point.
    """
    if cluster_size is None:
        rows = seq_lens.shape[0]
        cluster_size = 0 if row_starts is not None else _candidates_cluster_size(rows)
    _jit_topk_v2_module(deterministic).topk_transform_candidates(
        scores,
        seq_lens,
        row_starts,
        out_candidates,
        dcp_size,
        dcp_rank,
        cluster_size,
        cluster_floor,
    )


def topk_transform_paged_candidates_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_candidates: torch.Tensor,
    world: int,
    rank: int,
    row_starts: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    cluster_floor: Optional[int] = None,
    page_bits: int = 0,
    overflow_rows: Optional[torch.Tensor] = None,
    coarse_bits: int = 10,
) -> None:
    """:func:`topk_transform_candidates_v2` for rows split by page.

    Local position ``l`` of rank ``rank`` is global position
    ``((l >> b) * world + rank) << b | (l & (2**b - 1))`` with ``page_bits`` b
    (b = 0 is the token interleave). ``cluster_floor`` (no ``row_starts``) splits
    rows longer than it across a cluster at coarse bin width ``coarse_bits``
    (10 / 11 / 12); the selection stays exact. ``overflow_rows`` (int32 [1])
    counts rows redone past the tie buffer.

    NOTE: ``scores`` is written in place as for the ragged entry point.
    """
    _jit_topk_v2_module(deterministic).topk_transform_candidates_paged(
        scores,
        seq_lens,
        row_starts,
        out_candidates,
        world,
        rank,
        -1 if cluster_floor is None else int(cluster_floor),
        int(page_bits),
        overflow_rows,
        int(coarse_bits),
    )


# Decode batches where FlashInfer's self-sampling GVR kernel (top_k_varlen
# backend "gvr_2") on the whole score buffer beats v2 on B200 with fp32 scores,
# measured in test/registered/kernels/benchmark/attention/bench_dsv4_topk_gvr2.py.
# v2 gives each of up to 33 long rows its own C8 cluster and queues the rest;
# from 34 rows gvr_2 is faster on real DeepSeek-V4 indexer scores, except as
# below.
TOPK_V2_GVR2_MIN_ROWS = 34
# A few rows past this length among short ones: v2 gives those a cluster,
# gvr_2 one CTA each.
_GVR2_LONG_ROW = 65536  # columns
_GVR2_MIN_FILL = 0.4  # mean / max of seq_lens
# Up to this many rows (decode or verify) with the longest in (16K, 25K]
# columns, v2 is faster back to back (real DeepSeek-V4 rows, B200, FlashInfer
# with the gvr_2 fixes).
_GVR2_V2_BAND_MAX_ROWS = 74
_GVR2_V2_BAND_LO = 16384  # columns, exclusive
_GVR2_V2_BAND_HI = 25600  # columns, inclusive
_GVR2_TOPK = 512
# Placeholder: the first FlashInfer release with flashinfer-ai/flashinfer#11235,
# whose gvr_2 sample and split fixes the rule above was measured with.
_GVR2_MIN_FLASHINFER = "0.8.0"


@cache_once
def topk_v2_supports_gvr2() -> bool:
    """Whether :func:`select_topk_v2_gvr2` may pick gvr_2 in this process:
    sm_100 (the validated device), a non-deterministic top-k mode, and a
    FlashInfer at ``_GVR2_MIN_FLASHINFER`` or later, whose gvr_2 writes
    physical slots through a page table and carries the fixes the selection
    rule was measured with. Anything else keeps v2 for every batch."""
    if is_xpu() or is_hip_runtime() or envs.SGLANG_TOPK_V2_MODE.get() == 2:
        return False
    arch = current_arch()
    if arch.cuda is None or not arch.cuda.is_sm(10, 0):
        return False
    try:
        import flashinfer
        from flashinfer import top_k_varlen
        from flashinfer.cute_dsl import is_cute_dsl_available
    except ImportError as e:
        logger.info("DSV4 top-k keeps v2 for every decode batch: %s", e)
        return False
    try:
        too_old = Version(flashinfer.__version__) < Version(_GVR2_MIN_FLASHINFER)
    except (AttributeError, TypeError, InvalidVersion):  # no version to compare
        too_old = True
    if too_old:
        logger.info(
            "DSV4 top-k keeps v2 for every decode batch: FlashInfer %s is not "
            "known to carry the gvr_2 fixes (%s or later)",
            getattr(flashinfer, "__version__", "(no version)"),
            _GVR2_MIN_FLASHINFER,
        )
        return False
    supported = top_k_varlen.is_backend_supported("gvr_2", 100) and (
        is_cute_dsl_available()
    )
    if not supported:
        logger.info(
            "DSV4 top-k keeps v2 for every decode batch: this FlashInfer's "
            "gvr_2 lacks sm_100 support or the CuTe DSL"
        )
    return supported


def select_topk_v2_gvr2(num_rows: int, max_seq_len: int, sum_seq_lens: int) -> bool:
    """Whether a decode batch should take :func:`topk_transform_paged_v2`'s
    ``use_gvr2`` path. Takes host-side numbers (active rows, their longest and
    total ``seq_lens``), so a CUDA graph per choice can be picked before replay.
    Either choice is exact; the numbers may be estimates."""
    if num_rows < TOPK_V2_GVR2_MIN_ROWS or not topk_v2_supports_gvr2():
        return False
    if (
        num_rows <= _GVR2_V2_BAND_MAX_ROWS
        and _GVR2_V2_BAND_LO < max_seq_len <= _GVR2_V2_BAND_HI
    ):
        return False
    return (
        max_seq_len <= _GVR2_LONG_ROW
        or sum_seq_lens >= _GVR2_MIN_FILL * max_seq_len * num_rows
    )


def topk_transform_paged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: Optional[torch.Tensor],
    out_raw_indices: Optional[torch.Tensor] = None,
    *,
    deterministic: bool = False,
    trigger_at_entry: bool = False,
    use_gvr2: bool = False,
) -> None:
    """Fused top-k + optional page-table transform (DeepSeek-V4 top-k v2 kernel).

    Output mode is chosen from ``page_tables`` and ``out_raw_indices`` and
    resolved to a device-side template parameter, so an unused page-table gather
    is compiled out rather than skipped at runtime:

    * ``page_tables=None`` -- ``out_page_indices`` receives the raw selected
      indices and no page table is read.
    * ``page_tables`` given -- ``out_page_indices`` receives the page-table
      transform of them.
    * Both outputs given -- ``out_page_indices`` receives the page-table
      transform and ``out_raw_indices`` receives the selected raw indices.

    For the packed (DSA extend prefill) layout see
    :func:`topk_transform_packed_v2`.

    NOTE: every entry of `seq_lens` must be NON-NEGATIVE, and `metadata` must
    come from :func:`plan_topk_v2` over the same `seq_lens` values.
    A length of 0 is the valid way to express "no tokens": the row takes the
    trivial path and the output is guaranteed to be all -1.

    Among scores equal to the k-th largest, which fill the last slots is
    arbitrary, unless ``deterministic`` builds this call in top-k mode 2
    (``SGLANG_TOPK_V2_MODE``): then the smallest indices do (the merge of the
    DSA decode context-parallel top-k relies on it). The same holds for
    the candidates and packed entry points.

    ``trigger_at_entry`` builds a separate module whose kernels release their PDL
    dependents at entry instead of after the selection: only for a dependent
    that reads nothing this call writes before its own PDL wait (the Kimi K3.1
    megakernel's MLA query, which co-runs with the selection).

    ``use_gvr2`` (from :func:`select_topk_v2_gvr2`) runs a paged fp32 call
    with a single output through FlashInfer's GVR kernel instead, without the
    plan; other calls ignore it. The output contract is unchanged. With
    ``use_gvr2``, ``metadata`` may be None: a call it cannot serve plans for
    itself.
    """
    if (
        use_gvr2
        and page_tables is not None
        and out_raw_indices is None
        and not deterministic
        and not trigger_at_entry
        and scores.dtype == torch.float32
        and out_page_indices.shape[1] == _GVR2_TOPK
        and page_tables.is_contiguous()
        # v2 reads the pages of each row's length; gvr_2 needs the score width.
        and page_tables.shape[1] * page_size >= scores.shape[1]
        and topk_v2_supports_gvr2()
    ):
        from flashinfer import top_k_varlen

        top_k_varlen(
            scores,
            seq_lens,
            _GVR2_TOPK,
            page_table=page_tables,
            page_size=page_size,
            out_indices=out_page_indices,
            backend="gvr_2",
        )
        return
    if metadata is None:
        assert use_gvr2, "metadata comes from plan_topk_v2"
        metadata = plan_topk_v2(seq_lens)
    if is_xpu():
        if out_raw_indices is not None:
            topk_transform_paged_aot(
                scores,
                seq_lens,
                page_tables,
                out_page_indices,
                page_size,
                out_raw_indices,
            )
            return
        torch.ops.sgl_kernel.topk_transform_paged(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            metadata,
        )
        return
    module = _jit_topk_v2_module(deterministic, trigger_at_entry=trigger_at_entry)
    module.topk_transform_paged(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        metadata,
        out_raw_indices,
    )


def topk_transform_kpool_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    metadata: torch.Tensor,
    *,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """GLM k-pool top-k over per-pool scores, fused with pool expansion, the
    ``token_seq_lens % pool_size`` tail and the page-table or offset transform.

    ``metadata`` is :func:`plan_topk_v2` over ``pool_lens``. The kernel reads it
    before its PDL wait, so plan before launching the kernel that writes ``scores``.
    """
    _jit_topk_v2_module().topk_transform_kpool(
        scores,
        pool_lens,
        token_seq_lens,
        page_table,
        out_offsets,
        out,
        page_size,
        pool_size,
        metadata,
    )


def topk_transform_kpool_ragged_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    *,
    row_starts: Optional[torch.Tensor] = None,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    """Ragged (prefill) :func:`topk_transform_kpool_v2`: row ``i`` selects among
    ``scores[i, ks : ks + pool_lens[i]]`` (``ks = row_starts[i]``, 0 when omitted);
    no plan is needed. Deterministic mode fixes tie membership, not output order.

    NOTE: ``scores`` is written in place, as in :func:`topk_transform_ragged_v2`.
    """
    _jit_topk_v2_module(deterministic).topk_transform_kpool_ragged(
        scores,
        pool_lens,
        row_starts,
        token_seq_lens,
        page_table,
        page_table_row_index,
        out_offsets,
        out,
        page_size,
        pool_size,
    )


def topk_transform_packed_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    *,
    row_starts: torch.Tensor,
    row_to_batch: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    """Packed (DSA extend prefill) fused top-k + page-table transform.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]``
    (``ks = row_starts[i]``) and writes the page-table transform of the selected
    row-local positions into ``out_page_indices``, ``-1`` padded. Prefill expands
    one request into many query-token rows, so ``row_to_batch[i]`` (optional,
    ``(rows,)`` int32) names the ``page_tables`` row of the request row ``i``
    belongs to; omitting it indexes the table by score row. ``row_to_batch`` is
    not range-checked.

    This is :func:`topk_transform_ragged_v2` with a page-table output instead of
    an additive offset. Like ragged, it dispatches the implementation per row at
    runtime, so it needs no plan and no :func:`plan_topk_v2` metadata.

    NOTE: ``scores`` is MODIFIED IN PLACE -- the <= 3 columns ahead of each row's
    window that the 16-byte-aligned read base pulls in are masked out. They are
    invalid for that row and the buffer must have no other consumer, so do not
    pass a view with overlapping rows.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.
    """
    module = _jit_topk_v2_module(deterministic, scores.dtype == torch.bfloat16)
    module.topk_transform_packed(
        scores,
        seq_lens,
        row_starts,
        page_tables,
        out_page_indices,
        page_size,
        row_to_batch,
    )


def topk_transform_sparse(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    blocks: torch.Tensor,
    out_indices: torch.Tensor,
) -> None:
    """Top-``k`` (``k = out_indices.shape[1]``) of each row of the bf16 sparse
    ``logits`` within its first ``valid_lens[b]`` columns, ``-1`` padded, unordered;
    column ``j`` is written as ``blocks[b, j // 8] * 8 + j % 8``: pool slots for the
    published blocks as pool slots / 8, compressed positions for logical ids."""
    topk_transform_bf16_small(
        logits, valid_lens, blocks, out_indices, CANDIDATE_BLOCK_SIZE
    )
