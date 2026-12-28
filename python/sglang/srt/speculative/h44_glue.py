"""H44 per-cycle glue cuts for the EAGLE topk-1 decode step (opt-in, bitwise identical).

* ``SGLANG_OPT_KDA_CONV_COMMIT_ONE_LAUNCH``: the KDA verify commit's conv rollback + track snapshot. The stock
  loop issues, per conv group, ``fused_conv_window_scatter_with_mask`` for the accept set and again
  for the track set, and each call first launches its own int32 casts and an ``arange`` for the
  source rows (about 7 graph nodes per cycle for GLM-5.3-Flash). This issues the existing
  single-launch ``fused_conv_window_scatter_multi`` kernel instead: the same (src -> dst) element
  copies (source row = request index, as the ``arange`` gives; steps < 0 skipped; same bounds
  checks), for both index sets, in one launch. The accept and track sets write disjoint pool
  slots (the working slot vs the ping-pong track slot), so their order does not matter.
* ``SGLANG_OPT_SPEC_STEP_GRAPH_GLUE_CHECK``: on eager (non-captured) calls, run the stock path on cloned
  destinations too and compare every byte (diagnostic; slow).
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


CONV_MULTI = _on("SGLANG_OPT_KDA_CONV_COMMIT_ONE_LAUNCH")
CHECK = _on("SGLANG_OPT_SPEC_STEP_GRAPH_GLUE_CHECK")
DIAG = _on("SGLANG_OPT_SPEC_STEP_GRAPH_GLUE_DIAG")

_logged = set()
check_stats = {"checked": 0, "mismatch": 0}


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info("H44 glue: " + msg, *args)


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


_meta_cache: dict = {}


def kda_conv_commit_multi(
    spec_state,
    state_batch_indices: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices,
    mamba_steps_to_track,
    src_indices_raw,
) -> bool:
    """One launch for every conv group's accept rollback and track snapshot. False = not
    applicable (the caller runs the stock loop)."""
    from sglang.kernels.ops.mamba import mamba_state_scatter_triton as ms

    if src_indices_raw is not None:
        return False
    pairs = [
        (conv, window)
        for conv, window in zip(spec_state.conv, spec_state.intermediate_conv_window)
        if conv.numel() > 0
    ]
    if not pairs or not ms._conv_multi_eligible(pairs):
        return False
    if state_batch_indices.ndim != 1 or last_correct_step_indices.ndim != 1:
        return False
    if state_batch_indices.shape[0] != last_correct_step_indices.shape[0]:
        return False
    track = mamba_track_indices is not None and mamba_steps_to_track is not None
    if track and (
        mamba_track_indices.ndim != 1
        or mamba_steps_to_track.shape != mamba_track_indices.shape
    ):
        return False
    # fused_conv_window_scatter_multi builds a device descriptor table on a cache miss
    # (a host-to-device copy): never inside a capture. The table depends only on the
    # pool tensors, so the warm-up steps fill it before any capture.
    key = tuple(
        (dst.data_ptr(), src.data_ptr())
        + tuple(src.stride())
        + tuple(dst.stride())
        + tuple(dst.shape)
        for dst, src in pairs
    )
    if ms._conv_multi_meta_cache.get(key) is None:
        if _capturing():
            _log_once("cap-miss", "conv multi: descriptor not cached at capture; stock loop")
            return False
    ref = None
    if CHECK and not _capturing():
        # Stock loop on a scratch pool holding only the touched slots (remapped indices).
        cache = pairs[0][0].shape[1]
        sets = [state_batch_indices] + ([mamba_track_indices] if track else [])
        slots = sorted({int(x) for t in sets for x in t.tolist() if 0 <= int(x) < cache})
        if slots:
            pos = {v: i for i, v in enumerate(slots)}
            def remap(t):
                return torch.tensor([pos.get(int(x), -1) for x in t.tolist()], dtype=torch.int64, device=t.device)
            sel = torch.tensor(slots, dtype=torch.int64, device=state_batch_indices.device)
            ref = (sel, [])
            for dst, src in pairs:
                scratch = dst.index_select(1, sel).contiguous()
                ms.fused_conv_window_scatter_with_mask(
                    scratch, src, remap(state_batch_indices), last_correct_step_indices, None
                )
                if track:
                    ms.fused_conv_window_scatter_with_mask(
                        scratch, src, remap(mamba_track_indices), mamba_steps_to_track, None
                    )
                ref[1].append(scratch)
    ms.fused_conv_window_scatter_multi(
        pairs,
        state_batch_indices,
        last_correct_step_indices,
        mamba_track_indices if track else None,
        mamba_steps_to_track if track else None,
    )
    if ref is not None:
        sel, scratches = ref
        ok = all(
            torch.equal(r.view(torch.int16), dst.index_select(1, sel).view(torch.int16))
            for (dst, _), r in zip(pairs, scratches)
        )
        check_stats["checked"] += 1
        if not ok:
            check_stats["mismatch"] += 1
        if not ok or check_stats["checked"] % 200 == 1:
            logger.info("H44 CHECK conv multi: %s (checked %d, mismatched %d)",
                        "OK" if ok else "MISMATCH", check_stats["checked"], check_stats["mismatch"])
    _log_once("conv", "conv multi on: %d conv groups, track=%s", len(pairs), track)
    return True


# --------------------------------------------------------------------------------------------
# Step-graph replay prelude: input copy + host ints in one launch (SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE)
# --------------------------------------------------------------------------------------------

import triton
import triton.language as tl

PRELUDE = _on("SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE")


@triton.jit(
    do_not_specialize=["sizes", "cols", "source_strides", "dest_strides"],
    do_not_specialize_on_alignment=["sizes", "cols", "source_strides", "dest_strides"],
)
def _small_copy_ints_kernel(
    sources,
    destinations,
    sizes,
    cols,
    source_strides,
    dest_strides,
    int_destinations,
    int_encoded,
    BIT_WIDTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``_small_copy_kernel`` (sglang/kernels/ops/memory/small_copy.py), same per-field code, plus
    one extra field row that writes host ints as ``_write_host_ints_kernel`` does."""
    field = tl.program_id(0)
    offsets = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    for i in tl.static_range(len(BIT_WIDTHS)):
        if field == i:
            src_offset = (
                offsets // cols[i] * source_strides[i][0]
                + offsets % cols[i] * source_strides[i][1]
            )
            dst_offset = (
                offsets // cols[i] * dest_strides[i][0]
                + offsets % cols[i] * dest_strides[i][1]
            )
            src = sources[i]
            dst = destinations[i]
            if BIT_WIDTHS[i] == 8:
                src = src.to(tl.pointer_type(tl.uint8))
                dst = dst.to(tl.pointer_type(tl.uint8))
            elif BIT_WIDTHS[i] == 16:
                src = src.to(tl.pointer_type(tl.uint16))
                dst = dst.to(tl.pointer_type(tl.uint16))
            elif BIT_WIDTHS[i] == 32:
                src = src.to(tl.pointer_type(tl.uint32))
                dst = dst.to(tl.pointer_type(tl.uint32))
            elif BIT_WIDTHS[i] == 64:
                src = src.to(tl.pointer_type(tl.uint64))
                dst = dst.to(tl.pointer_type(tl.uint64))
            values = tl.load(src + src_offset, offsets < sizes[i], other=0)
            tl.store(dst + dst_offset, values, offsets < sizes[i])
    if (field == len(BIT_WIDTHS)) & (tl.program_id(1) == 0):
        for i in tl.static_range(len(int_encoded)):
            for j in tl.static_range(len(int_encoded[i])):
                tl.store(int_destinations[i] + j, int_encoded[i][j] >> 4)


def small_copy_with_ints(dsts, srcs, int_dsts, int_values) -> bool:
    """``try_small_copy(dsts, srcs)`` and ``write_host_ints(int_dsts, int_values)`` in one launch.
    The int destinations must not overlap any copy source or destination (checked). False = not
    applicable (nothing was launched); the caller then runs the two calls."""
    from sglang.kernels.ops.memory import small_copy as sc

    if len(dsts) < 2 or len(dsts) != len(srcs) or len(int_dsts) != len(int_values):
        return False
    supported = (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    )
    device = dsts[0].device
    if device.type != "cuda":
        return False
    sizes, cols, src_strides, dst_strides, bit_widths = [], [], [], [], []
    src_ranges, dst_ranges = [], []
    # --- identical acceptance rules to try_small_copy ---
    for dst, src in zip(dsts, srcs):
        if (
            dst.dtype not in supported
            or src.dtype not in supported
            or dst.device != device
            or src.device != device
            or dst.shape != src.shape
            or dst.ndim not in (1, 2)
            or dst.numel() > 8192
            or dst.requires_grad
            or src.requires_grad
            or src.is_neg()
            or dst.is_neg()
        ):
            return False
        same_dtype = dst.dtype == src.dtype
        if not same_dtype and not (
            dst.dtype in (torch.int32, torch.int64) and src.dtype in (torch.int32, torch.int64)
        ):
            return False
        n = dst.numel()
        c = max(dst.shape[-1], 1)
        ds = dst.stride() if dst.ndim == 2 else (0, dst.stride(0))
        ss = src.stride() if src.ndim == 2 else (0, src.stride(0))
        if ds[1] <= 0 or (dst.ndim == 2 and ds[0] < c * ds[1]):
            return False
        sizes.append(n)
        cols.append(c)
        src_strides.append(ss)
        dst_strides.append(ds)
        bit_widths.append(dst.element_size() * 8 if same_dtype else 0)
        for tensor, ranges in ((src, src_ranges), (dst, dst_ranges)):
            first = tensor.data_ptr()
            extent = (
                (sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride())) + 1)
                * tensor.element_size()
                if n
                else 0
            )
            ranges.append((first, first + extent))
    for i, (first, last) in enumerate(dst_ranges):
        for j, (other_first, other_last) in enumerate(src_ranges):
            if first < other_last and other_first < last:
                if (
                    i != j
                    or dsts[i].data_ptr() != srcs[i].data_ptr()
                    or dsts[i].stride() != srcs[i].stride()
                    or dsts[i].dtype != srcs[i].dtype
                ):
                    return False
        for other_first, other_last in dst_ranges[:i]:
            if first < other_last and other_first < last:
                return False
    # --- the host-int destinations (write_host_ints' rules) and their disjointness ---
    for dst, row in zip(int_dsts, int_values):
        if (
            dst.device != device
            or dst.dtype not in (torch.int32, torch.int64)
            or dst.ndim != 1
            or not dst.is_contiguous()
            or dst.numel() != len(row)
        ):
            return False
        lo, hi = dst.data_ptr(), dst.data_ptr() + dst.numel() * dst.element_size()
        for a, b in src_ranges + dst_ranges:
            if lo < b and a < hi:
                return False
    largest = max(sizes)
    encoded = tuple(tuple(16 * int(v) + 3 for v in row) for row in int_values)
    _small_copy_ints_kernel[(len(dsts) + 1, max(1, triton.cdiv(largest, 256)))](
        tuple(srcs),
        tuple(dsts),
        tuple(sizes),
        tuple(cols),
        tuple(src_strides),
        tuple(dst_strides),
        tuple(int_dsts),
        encoded,
        tuple(bit_widths),
        BLOCK=256,
    )
    _log_once("prelude", "prelude: %d input copies + %d host-int rows in one launch", len(dsts), len(int_dsts))
    return True


# --------------------------------------------------------------------------------------------
# FutureMap publish inside the step graph (SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH)
# --------------------------------------------------------------------------------------------

GRAPH_PUBLISH = _on("SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH")


def graph_publish_target(on_publish):
    """(future_map, future_indices) when ``on_publish`` is the scheduler's
    ``partial(FutureMap.publish, future_indices)`` and the publish is a plain index_put of the
    new seq lens plus the publish_ready event (no relay, no confidence relay); else None."""
    import functools

    if not isinstance(on_publish, functools.partial) or on_publish.keywords:
        return None
    fn = on_publish.func
    fm = getattr(fn, "__self__", None)
    if fm is None or getattr(fn, "__name__", "") != "publish" or len(on_publish.args) != 1:
        return None
    if getattr(fm, "_relay", None) is not None or getattr(fm, "needs_confidence_relay", False):
        return None
    if not fm.spec_algo.is_some():
        return None
    return fm, on_publish.args[0]


def publish_in_graph(fm, static_indices: torch.Tensor, new_seq_lens: torch.Tensor) -> None:
    """The device part of ``FutureMap.publish`` (captured into the step graph)."""
    fm.new_seq_lens_buf[static_indices] = new_seq_lens.to(fm.new_seq_lens_buf.dtype)


def publish_host_part(fm) -> None:
    """The rest of ``FutureMap.publish`` after the graph replay: the publish_ready event."""
    if fm.publish_ready is None:
        fm.publish_ready = torch.get_device_module(fm.device).Event()
    fm.publish_ready.record()
    fm._publish_fresh = True


def log_chain_tree_conditions(batch, draft_tokens, topk, num_steps, num_draft_tokens, mask_mode,
                              verify_mask, fill_mask, tree_mask_buf) -> None:
    """Diagnostic: why build_eagle_verify_input does (not) take the topk-1 chain tree path."""
    key = (tuple(draft_tokens.shape), str(mask_mode), verify_mask is None, bool(fill_mask))
    if key in _logged:
        return
    _logged.add(key)
    logger.info(
        "H44 DIAG chain tree: seq_lens cuda=%s topk=%s num_draft_tokens=%s num_steps=%s "
        "draft_tokens shape=%s dtype=%s bs=%s mask_mode=%s verify_mask=%s fill_mask=%s "
        "tree_mask_buf=%s",
        batch.seq_lens.is_cuda, topk, num_draft_tokens, num_steps, tuple(draft_tokens.shape),
        draft_tokens.dtype, batch.seq_lens.shape[0], mask_mode,
        None if verify_mask is None else type(verify_mask).__name__, fill_mask,
        None if tree_mask_buf is None else (tuple(tree_mask_buf.shape), tree_mask_buf.dtype),
    )


_named_checks: dict = {}


def record_check(name: str, ok: bool) -> None:
    """SGLANG_OPT_SPEC_STEP_GRAPH_GLUE_CHECK bookkeeping for the step-graph checks (mega runner)."""
    st = _named_checks.setdefault(name, [0, 0])
    st[0] += 1
    st[1] += 0 if ok else 1
    if not ok or st[0] % 500 == 1:
        logger.info("H44 CHECK %s: %s (checked %d, mismatched %d)", name, "OK" if ok else "MISMATCH", st[0], st[1])
