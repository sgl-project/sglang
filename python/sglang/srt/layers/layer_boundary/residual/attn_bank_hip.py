"""The FFN read of Kimi-K3's gfx950 row-sharded latent-MoE tail
(``AttnBankState.ffn_row_shard``): the attention output's sum completed onto
this rank's 1/TP of the rows and read there, leaving the written residual on the
shard. With SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM the stream stays on those
(possibly short) row shards, and the next read aggregates the bank there and
gathers what it read."""

from dataclasses import dataclass
from functools import partial
import os
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.contracts import ReadoutFusion
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import get_bool_env_var

if TYPE_CHECKING:
    from sglang.srt.layers.attn_residual import AttnResidual
    from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBankState

# Minimum total tokens to pipeline gather_row_shards with attention in_proj
# (3 chunks along per-rank width >= 256 -> >= 64 rows/rank per chunk at TP8).
_GATHER_INPROJ_MIN_TOKENS = 2048


def _overlap_gather_inproj_enabled() -> bool:
    return (
        not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and get_bool_env_var("SGLANG_ROCM_K3_OVERLAP_GATHER_INPROJ", "true")
    )


def prefill_zerocopy_mode() -> str:
    """Zero-copy / fast-copy mode for Kimi-K3 prefill strided gather/scatter copies.

    Controlled by ``SGLANG_ROCM_K3_PREFILL_ZEROCOPY``:
      - ``"0"`` (default): existing PyTorch ``.copy_()`` / ``.reshape()`` behavior.
      - ``"bmm"``: zero-copy ``torch.bmm`` writing directly into strided
        ``[world, m, N]`` views / reading directly from ``[world, m, K]`` views.
      - ``"hip"``: 128-bit ``uint4`` non-temporal HIP 3D strided copy kernel
        (``kimi_k3/strided_copy_gfx950.cuh``), keeping tuned GEMM kernels intact.
    """
    raw = os.environ.get("SGLANG_ROCM_K3_PREFILL_ZEROCOPY", "hip").strip().lower()
    if raw in ("", "0", "false", "off"):
        return "0"
    if raw in ("bmm", "hip"):
        return raw
    raise ValueError(
        f"SGLANG_ROCM_K3_PREFILL_ZEROCOPY must be '0', 'bmm', or 'hip', got {raw!r}"
    )


@cache_once
def _strided_copy_module():
    return load_jit(
        "kimi_k3_strided_copy_gfx950",
        cuda_files=["kimi_k3/strided_copy_gfx950.cuh"],
        cuda_wrappers=[
            ("copy_3d_nt", "KimiK3StridedCopyHip::copy_3d_nt"),
            ("copy_3d_wb", "KimiK3StridedCopyHip::copy_3d_wb"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def copy_3d_strided_hip(
    src: torch.Tensor, dst: torch.Tensor, *, nt_store: bool = True
) -> bool:
    """Copy 3D strided ``src`` [B, M, D] into ``dst`` [B, M, D] using the 128-bit
    ``uint4`` HIP strided copy kernel when alignment and layout permit.

    Returns True if handled by the HIP kernel, False if the caller should fall
    back to ``dst.copy_(src)``.
    """
    if not (
        src.is_cuda
        and dst.is_cuda
        and src.ndim == 3
        and dst.ndim == 3
        and src.shape == dst.shape
        and src.dtype == dst.dtype
        and src.stride(2) == 1
        and dst.stride(2) == 1
        and src.shape[0] <= 65535
    ):
        return False
    if src.numel() == 0:
        return True
    elem = src.element_size()
    if (
        (src.shape[2] * elem) % 16 != 0
        or (src.stride(0) * elem) % 16 != 0
        or (src.stride(1) * elem) % 16 != 0
        or (dst.stride(0) * elem) % 16 != 0
        or (dst.stride(1) * elem) % 16 != 0
        or (src.data_ptr() % 16) != 0
        or (dst.data_ptr() % 16) != 0
    ):
        return False
    mod = _strided_copy_module()
    if nt_store:
        mod.copy_3d_nt(src, dst)
    else:
        mod.copy_3d_wb(src, dst)
    return True


@dataclass
class DeferredRowShard:
    """Row-sharded normed attention input deferred from ``gather_stream_read``
    so the attention's row-independent ``in_proj`` can overlap 3-chunk
    all-gathers on the high-priority side stream with main-stream GEMMs."""

    rows: torch.Tensor
    num_tokens: int
    dummy: torch.Tensor


@dataclass(frozen=True)
class RowShardRead:
    """A layer's row-sharded FFN read (``AttnBankState.ffn_row_shard``)."""

    # Whether a batch of this many tokens completes the attention output's sum
    # onto this rank's 1/TP of the rows, reads the FFN input there and gathers
    # it, leaving the written residual on the shard for an FFN that consumes
    # it there (K3's row-sharded MoE tail on gfx950).
    takes: Callable[[int], bool]
    # The FFN's own work on this rank's normed rows and the gather of what it
    # needs, in place of gathering the normed input. Takes the padded rows and
    # the token count; False leaves the gather to the read.
    shard_front: Optional[Callable[[torch.Tensor, int], bool]] = None
    # Attention output already summed onto this rank's padded row shard
    # (row_shard_o_proj), or None to reduce-scatter hidden_states here.
    attn_rows: Optional[Callable[[int], Optional[torch.Tensor]]] = None
    # Optional async chunked attention-output reduce-scatter (ChunkedReduceScatter)
    # and chunked MoE front consumer so AttnRes + front + topk/quant/pack
    # overlap RS chunks 1..K-1 on the high-priority side stream.
    attn_rows_async: Optional[Callable[[int], object]] = None
    shard_front_chunked: Optional[Callable[..., bool]] = None


def row_shard(num_tokens: int, world: int, rank: int) -> Tuple[int, int]:
    """(first row, number of real rows) of rank's 1/world of num_tokens padded to a
    multiple of world; 0 real rows when the shard lies past the last token."""
    rows = -(-num_tokens // world)
    start = rank * rows
    return start, max(0, min(rows, num_tokens - start))


def gather_row_shards(rows: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """All num_tokens rows from every rank's row_shard of them (each rank's
    shard padded to the equal all-gather width)."""
    group = get_parallel().attn_tp_group
    width = -(-num_tokens // group.world_size)
    if rows.shape[0] < width:
        rows = torch.nn.functional.pad(rows, (0, 0, 0, width - rows.shape[0]))
    gathered = rows.new_empty(width * group.world_size, rows.shape[1])
    group.all_gather_into_tensor(gathered, rows.contiguous())
    return gathered[:num_tokens]


def pipelined_gather_bounds(
    width: int, ratios: Tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0)
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]]:
    """3-chunk bounds along per-rank ``width`` rows aligned to 64 rows so each
    all-gathered chunk has a clean GEMM M tile multiple."""
    if width < 256:
        return None
    r0, r1 = ratios
    c0 = ((int(round(width * r0)) + 32) // 64) * 64
    c1 = ((int(round(width * r1)) + 32) // 64) * 64
    c0 = max(64, min(c0, width - 128))
    c1 = max(c0 + 64, min(c1, width - 64))
    if not (0 < c0 < c1 < width):
        return None
    return ((0, c0), (c0, c1), (c1, width))


def _pipelined_gather_eligible(rows: torch.Tensor, num_tokens: int) -> bool:
    if not (
        _overlap_gather_inproj_enabled()
        and rows.dim() == 2
        and rows.dtype == torch.bfloat16
        and num_tokens >= _GATHER_INPROJ_MIN_TOKENS
    ):
        return False
    group = get_parallel().attn_tp_group
    if group.world_size <= 1:
        return False
    width = -(-num_tokens // group.world_size)
    if width < 256:
        return False
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream

    return _eager_side_stream() is not None


def gather_row_shards_pipelined(
    rows: torch.Tensor,
    num_tokens: int,
    project_chunk: Callable[[torch.Tensor], Tuple[torch.Tensor, ...]],
    *,
    ratios: Tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0),
    out_specs: Optional[Tuple[Tuple[int, torch.dtype], ...]] = None,
    project_chunk_into: Optional[
        Callable[[torch.Tensor, int, Tuple[torch.Tensor, ...]], None]
    ] = None,
) -> Tuple[torch.Tensor, ...]:
    """3-chunk pipelined all-gather of row shards overlapped with a row-wise
    projection ``project_chunk(x_chunk) -> (y0, y1, ...)``.

    All 3 chunk buffers are allocated on ``main`` (total bytes == one full
    gather buffer; 0 extra VRAM) before recording the input event, gathered
    back-to-back on the high-priority side stream, and projected on ``main`` as
    each chunk's event completes.

    When ``SGLANG_ROCM_K3_PREFILL_ZEROCOPY=bmm`` and ``out_specs`` /
    ``project_chunk_into`` are provided, each chunk projects directly into
    the strided ``[world, b - a, N]`` slice of ``outs_full`` (zero HBM scatter
    copy). When ``SGLANG_ROCM_K3_PREFILL_ZEROCOPY=hip``, the scatter uses the
    128-bit ``uint4`` non-temporal HIP strided copy kernel.
    """
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream

    group = get_parallel().attn_tp_group
    world = group.world_size
    width = -(-num_tokens // world)
    side_stream = _eager_side_stream()
    bounds = (
        pipelined_gather_bounds(width, ratios)
        if side_stream is not None and world > 1
        else None
    )
    if bounds is None:
        return project_chunk(gather_row_shards(rows, num_tokens))

    if rows.shape[0] < width:
        rows_c = torch.nn.functional.pad(
            rows, (0, 0, 0, width - rows.shape[0])
        ).contiguous()
    else:
        rows_c = rows.contiguous()

    main = torch.cuda.current_stream(rows_c.device)
    # Allocate all chunk receive buffers on main before ev_in so no prior main
    # kernel can still alias their storage when side_stream writes to them.
    x_chunks: list[Optional[torch.Tensor]] = [
        rows_c.new_empty(world * (b - a), rows_c.shape[1]) for a, b in bounds
    ]
    ev_in = torch.cuda.Event()
    ev_in.record(main)

    events: list[torch.cuda.Event] = []
    with torch.cuda.stream(side_stream):
        side_stream.wait_event(ev_in)
        for (a, b), x_c in zip(bounds, x_chunks):
            assert x_c is not None
            group.all_gather_into_tensor(x_c, rows_c[a:b])
            ev = torch.cuda.Event()
            ev.record(side_stream)
            events.append(ev)

    zc_mode = prefill_zerocopy_mode()
    use_bmm = (
        zc_mode == "bmm"
        and out_specs is not None
        and project_chunk_into is not None
    )
    use_hip_copy = zc_mode == "hip"

    outs_full: Optional[list[torch.Tensor]] = None
    try:
        for i, (a, b) in enumerate(bounds):
            main.wait_event(events[i])
            x_c = x_chunks[i]
            x_chunks[i] = None
            assert x_c is not None
            if use_bmm:
                assert out_specs is not None and project_chunk_into is not None
                if outs_full is None:
                    outs_full = [
                        rows_c.new_empty((world, width, n_out), dtype=dt)
                        for n_out, dt in out_specs
                    ]
                dsts = tuple(full[:, a:b] for full in outs_full)
                project_chunk_into(x_c, world, dsts)
                del x_c
            else:
                ys = project_chunk(x_c)
                del x_c
                m = b - a
                if outs_full is None:
                    outs_full = [
                        y.new_empty((world, width, *y.shape[1:])) for y in ys
                    ]
                for full, y in zip(outs_full, ys):
                    src_3d = y.view(world, m, *y.shape[1:])
                    dst_3d = full[:, a:b]
                    if not (
                        use_hip_copy
                        and src_3d.ndim == 3
                        and copy_3d_strided_hip(src_3d, dst_3d, nt_store=True)
                    ):
                        dst_3d.copy_(src_3d)
                del ys
    except BaseException:
        main.wait_stream(side_stream)
        raise
    del rows_c, x_chunks, events
    assert outs_full is not None
    return tuple(
        full.view(world * width, *full.shape[2:])[:num_tokens]
        for full in outs_full
    )


def stream_rows(rows: int, total: int, parallel) -> Optional[slice]:
    """_bank_rows of a row-sharded stream: the bank rows of this rank's row_shard
    when ``rows`` is its (possibly short or empty) row count, else None."""
    if not envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.get():
        return None
    start, valid = row_shard(total, parallel.attn_tp_size, parallel.attn_tp_rank)
    return slice(start, start + valid) if rows == valid else None


def gather_stream_read(bank: "AttnResidual", normed: torch.Tensor) -> torch.Tensor:
    """An attention read of a stream the MoE tail left on row shards, read there:
    its normed input gathered onto every row (the residual stays on the shard).
    Any other read as it is."""
    total = bank.block_residual.shape[0]
    if (
        not envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.get()
        or normed.shape[0] == total
    ):
        return normed
    defer_slot = bank.__dict__.get("_defer_gather_slot")
    if defer_slot is not None and _pipelined_gather_eligible(normed, total):
        dummy = normed.new_empty(1, 1).expand(total, normed.shape[1])
        defer_slot.append(DeferredRowShard(normed, total, dummy))
        return dummy
    return gather_row_shards(normed, total)


def gather_stream_output(
    bank: "AttnResidual", read: tuple, rows: Optional[slice]
) -> Tuple[tuple, Optional[slice]]:
    """The output read of a stream the MoE tail left on (possibly short) row
    shards: (the read with its normed rows gathered, None). Any other read
    returns (read, rows) for AttnBankOutputRead's own gather."""
    if rows is None or not envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.get():
        return read, rows
    total = bank.block_residual.shape[0]
    return (gather_row_shards(read[0], total), read[1]), None


def _padded_rows(hidden_states: torch.Tensor, rows: int) -> torch.Tensor:
    """hidden_states padded to ``rows`` rows for an equal-shard reduce-scatter:
    in place when its storage already extends that far (an o_proj that wrote
    into padded rows), else a padded copy. The pad rows only reach rows past
    the last token, which no read keeps."""
    hidden_size = hidden_states.shape[1]
    if hidden_states.is_contiguous() and (
        hidden_states.untyped_storage().nbytes() // hidden_states.element_size()
        >= hidden_states.storage_offset() + rows * hidden_size
    ):
        return hidden_states.as_strided(
            (rows, hidden_size), hidden_states.stride(), hidden_states.storage_offset()
        )
    return torch.nn.functional.pad(
        hidden_states, (0, 0, 0, rows - hidden_states.shape[0])
    )


def reduce_scatter_rows_and_read_ffn_input(
    state: "AttnBankState", hidden_states, residual, forward_batch, norm
):
    """The attention output's sum onto this rank's 1/TP of the rows (padded
    to a multiple of TP), the FFN read there, and the all-gather of the
    normed input. Returns (normed input on every row, written residual on
    this rank's padded shard, zero past the last token)."""
    num_tokens, hidden_size = hidden_states.shape
    read = state.ffn_row_shard
    if not read.takes(num_tokens):
        return None
    group = get_parallel().attn_tp_group
    world, rank = group.world_size, group.rank_in_group
    padded = -(-num_tokens // world) * world
    rows = padded // world
    if read.attn_rows_async is not None:
        reduced = read.attn_rows_async(num_tokens)
    elif read.attn_rows is not None:
        reduced = read.attn_rows(num_tokens)
    else:
        reduced = None
    start, valid = row_shard(num_tokens, world, rank)
    if reduced is not None and not isinstance(reduced, torch.Tensor):
        from sglang.srt.models.kimi_k3_amd.row_shard_o_proj import (
            ChunkedReduceScatter,
        )

        assert isinstance(reduced, ChunkedReduceScatter)
        rs = reduced
        main = torch.cuda.current_stream(rs.out.device)
        if valid == 0:
            main.wait_stream(rs.side_stream)
            rs.partials.clear()
            normed = rs.out.new_zeros(rows, hidden_size)
            written = rs.out.new_zeros(rows, hidden_size)
        else:
            bank = state.bank.require()
            if residual is not None and residual.shape[0] == num_tokens:
                residual = residual[start : start + valid]

            if getattr(bank, "staged", None) is not None:
                main.wait_stream(rs.side_stream)
                rs.partials.clear()
                n_all, w_all = bank.forward(
                    rs.out[:valid],
                    residual,
                    state.ffn_score_proj,
                    state.ffn_score_norm,
                    norm,
                    rows=slice(start, start + valid),
                )
                if valid == rows:
                    normed, written = n_all, w_all
                else:
                    normed = rs.out.new_empty(rows, hidden_size)
                    written = rs.out.new_empty(rows, hidden_size)
                    normed[:valid].copy_(n_all)
                    written[:valid].copy_(w_all)
                    normed[valid:].zero_()
                    written[valid:].zero_()
            else:
                from sglang.kernels.ops.attention.attn_res_hip import (
                    attn_res_hip,
                    supports_attn_res_hip,
                )
                from sglang.srt.layers.attn_residual import get_cw
                from sglang.srt.utils import is_hip

                nvb = bank.num_valid_blocks
                use_direct_hip = (
                    is_hip()
                    and nvb >= 1
                    and supports_attn_res_hip(hidden_size, nvb)
                )
                cw = (
                    get_cw(state.ffn_score_proj, state.ffn_score_norm)
                    if use_direct_hip
                    else None
                )
                normed = rs.out.new_empty(rows, hidden_size)
                # When residual is None and direct HIP applies, rs.out (owned
                # exclusively by this ChunkedReduceScatter) already holds the
                # materialized prefix rows at their exact destination slice.
                alias_written = (
                    use_direct_hip
                    and residual is None
                    and rs.out.shape == (rows, hidden_size)
                    and rs.out.is_contiguous()
                )
                written = (
                    rs.out if alias_written else rs.out.new_empty(rows, hidden_size)
                )

                def _read_chunk(a: int, b: int) -> None:
                    va, vb = a, min(b, valid)
                    if va < vb:
                        if use_direct_hip:
                            res_c = None if residual is None else residual[va:vb]
                            out_c = rs.out[va:vb]
                            attn_res_hip(
                                out_c if res_c is None else res_c,
                                bank.block_residual[start + va : start + vb],
                                cw,
                                norm.weight,
                                normed[va:vb],
                                nvb,
                                state.ffn_score_norm.variance_epsilon,
                                norm.variance_epsilon,
                                addend=None if res_c is None else out_c,
                                prefix_out=None if res_c is None else written[va:vb],
                                write_prefix=False,
                            )
                            if res_c is None and not alias_written:
                                written[va:vb].copy_(out_c)
                        else:
                            n_c, w_c = bank.forward(
                                rs.out[va:vb],
                                None if residual is None else residual[va:vb],
                                state.ffn_score_proj,
                                state.ffn_score_norm,
                                norm,
                                rows=slice(start + va, start + vb),
                            )
                            normed[va:vb].copy_(n_c)
                            written[va:vb].copy_(w_c)
                    if vb < b:
                        pad_lo = max(a, valid)
                        normed[pad_lo:b].zero_()
                        written[pad_lo:b].zero_()

                if (
                    read.shard_front_chunked is not None
                    and read.shard_front_chunked(rs, num_tokens, normed, _read_chunk)
                ):
                    return (
                        normed.new_empty(1, 1).expand(num_tokens, hidden_size),
                        written,
                    )

                try:
                    for idx, (a, b, ev) in enumerate(rs.chunks):
                        main.wait_event(ev)
                        rs.partials[idx] = None
                        _read_chunk(a, b)
                except BaseException:
                    main.wait_stream(rs.side_stream)
                    rs.partials.clear()
                    raise
                rs.partials.clear()
    else:
        if reduced is None:
            if padded != num_tokens:
                hidden_states = _padded_rows(hidden_states, padded)
            reduced = hidden_states.new_empty(rows, hidden_size)
            group.reduce_scatter_tensor(reduced, hidden_states.contiguous())
        if valid == 0:
            # this rank's padded rows all lie past the last token
            normed = reduced.new_zeros(rows, hidden_size)
            written = reduced.new_zeros(rows, hidden_size)
        else:
            if residual is not None and residual.shape[0] == num_tokens:
                residual = residual[start : start + valid]
            # else a row-sharded stream already left the residual on this rank's rows
            normed, written = state.bank.require().forward(
                reduced[:valid],
                residual,
                state.ffn_score_proj,
                state.ffn_score_norm,
                norm,
                rows=slice(start, start + valid),
            )
            if valid < rows:
                pad = (0, 0, 0, rows - valid)
                normed = torch.nn.functional.pad(normed, pad)
                written = torch.nn.functional.pad(written, pad)
    if read.shard_front is not None and read.shard_front(normed, num_tokens):
        # the FFN keeps what it gathered; its input rows are never read
        return normed.new_empty(1, 1).expand(num_tokens, hidden_size), written
    gathered = normed.new_empty(padded, hidden_size)
    group.all_gather_into_tensor(gathered, normed.contiguous())
    return gathered[:num_tokens], written


def row_sharded_ffn_read(state: "AttnBankState") -> ReadoutFusion:
    """The FFN readout's kernel that takes the batches ``state.ffn_row_shard``
    accepts."""
    return ReadoutFusion(
        SumGroup.ATTN_TP,
        partial(reduce_scatter_rows_and_read_ffn_input, state),
        reads=True,
    )
