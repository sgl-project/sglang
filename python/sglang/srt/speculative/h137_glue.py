"""H137: host seams of the B1 speculative decode cycle (opt-in; bitwise identical outputs).

* ``SGLANG_OPT_SPEC_DECODE_TRACE=<n>`` (diagnostic, rank 0 only): for two consecutive decode iterations of
  the PD-decode overlap loop, starting at the n-th decode batch, log every CUDA aten op, every
  ``write_host_ints`` launch and every cross-stream wait/record with its stream and a short Python
  stack. Used to attribute the eager launches in the inter-graph window. Adds host time to the
  two traced iterations only.
* ``SGLANG_OPT_SPEC_LAZY_KV_LENS_UPLOAD=1``: ``eagle_prepare_for_decode`` uploads the per-request KV-length
  pair (H27 host ints) only when the step allocates new KV pages, the only case that reads them
  (``alloc_for_spec_decode`` with ``num_needed_tokens > 0``). In the other steps the upload is a
  dead write on the schedule stream, which sits behind the WAR fence of the previous step and
  delays the next forward by its launch and a cross-stream hop.
"""

from __future__ import annotations

import logging
import os
import traceback

import torch
from typing import Optional

from sglang.srt.presets.glm53_flash import C1

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def lazy_kvlens() -> bool:
    return _on("SGLANG_OPT_SPEC_LAZY_KV_LENS_UPLOAD")


# --------------------------------------------------------------------------------------------
# Diagnostic trace
# --------------------------------------------------------------------------------------------

_TRACE_AT = int(os.environ.get("SGLANG_OPT_SPEC_DECODE_TRACE", "0") or 0)
_state = {"n": 0, "active": False, "seq": 0, "done": False}


def _stack(skip: int = 2, keep: int = 9) -> str:
    frames = traceback.extract_stack()[:-skip]
    out = []
    for f in reversed(frames):
        fn = f.filename
        if "sglang" in fn or "sgl_nvidia_mega" in fn:
            parts = fn.replace("\\", "/").split("/")
            out.append(f"{'/'.join(parts[-2:])}:{f.lineno}:{f.name}")
            if len(out) >= keep:
                break
    return " < ".join(out)


def _cur_stream() -> int:
    try:
        return int(torch.cuda.current_stream().cuda_stream)
    except Exception:
        return -1


def trace_active() -> bool:
    return _state["active"]


def trace_note(what: str) -> None:
    if _state["active"]:
        _state["seq"] += 1
        logger.info("H137 TRACE #%d s=%x %s | %s", _state["seq"], _cur_stream(), what, _stack(3))


_orig = {}


def _install_patches() -> None:
    if _orig:
        return
    _orig["wait_stream"] = torch.cuda.Stream.wait_stream
    _orig["wait_event"] = torch.cuda.Stream.wait_event
    _orig["record"] = torch.cuda.Event.record
    _orig["ev_wait"] = torch.cuda.Event.wait

    def wait_stream(self, other):
        trace_note(f"Stream({int(self.cuda_stream):x}).wait_stream({int(other.cuda_stream):x})")
        return _orig["wait_stream"](self, other)

    def wait_event(self, ev):
        trace_note(f"Stream({int(self.cuda_stream):x}).wait_event(ev{id(ev) & 0xffff:x})")
        return _orig["wait_event"](self, ev)

    def record(self, stream=None):
        s = stream.cuda_stream if stream is not None else _cur_stream()
        trace_note(f"Event(ev{id(self) & 0xffff:x}).record(on {int(s):x})")
        return _orig["record"](self, stream) if stream is not None else _orig["record"](self)

    def ev_wait(self, stream=None):
        s = stream.cuda_stream if stream is not None else _cur_stream()
        trace_note(f"Event(ev{id(self) & 0xffff:x}).wait(on {int(s):x})")
        return _orig["ev_wait"](self, stream) if stream is not None else _orig["ev_wait"](self)

    torch.cuda.Stream.wait_stream = wait_stream
    torch.cuda.Stream.wait_event = wait_event
    torch.cuda.Event.record = record
    torch.cuda.Event.wait = ev_wait


def _remove_patches() -> None:
    if not _orig:
        return
    torch.cuda.Stream.wait_stream = _orig.pop("wait_stream")
    torch.cuda.Stream.wait_event = _orig.pop("wait_event")
    torch.cuda.Event.record = _orig.pop("record")
    torch.cuda.Event.wait = _orig.pop("ev_wait")


class _Mode(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if _state["active"]:
            cuda = False
            for a in list(args) + list((kwargs or {}).values()):
                if isinstance(a, torch.Tensor) and a.is_cuda:
                    cuda = True
                    break
            if not cuda and isinstance(out, torch.Tensor) and out.is_cuda:
                cuda = True
            if cuda:
                shp = tuple(out.shape) if isinstance(out, torch.Tensor) else ""
                dt = str(out.dtype).replace("torch.", "") if isinstance(out, torch.Tensor) else ""
                trace_note(f"aten {func} -> {dt}{shp}")
        return out


_mode = {"m": None}


def trace_tick(is_decode: bool, rank0: bool) -> None:
    """Called once per decode-loop iteration after the batch is chosen, before it is launched.
    Tracing runs from the TRACE_AT-th decode batch's launch to just before the (TRACE_AT+2)-th."""
    if _TRACE_AT <= 0 or _state["done"] or not rank0 or not is_decode:
        return
    _state["n"] += 1
    n = _state["n"]
    if n == _TRACE_AT:
        logger.info("H137 TRACE begin at decode batch %d", n)
        _install_patches()
        _state["active"] = True
        _mode["m"] = _Mode()
        _mode["m"].__enter__()
    elif n >= _TRACE_AT + 2 and _mode["m"] is not None:
        _mode["m"].__exit__(None, None, None)
        _mode["m"] = None
        _state["active"] = False
        _state["done"] = True
        _remove_patches()
        logger.info("H137 TRACE end at decode batch %d", n)


# --------------------------------------------------------------------------------------------
# SGLANG_OPT_SPEC_STEP_GRAPH_RING_PUBLISH: the step graph's output-ring commit and the FutureMap seq-lens
# publish (h44_glue.publish_in_graph) in one launch at the end of the step graph
# --------------------------------------------------------------------------------------------

import triton
import triton.language as tl


def ring_publish_on() -> bool:
    return _on("SGLANG_OPT_SPEC_STEP_GRAPH_RING_PUBLISH")


@triton.jit
def _ring_publish_kernel(ring_a, ring_b, slot_ptr, a, b, buf, idx, nsl, NA: tl.constexpr, NB: tl.constexpr,
                         STRIDE_A: tl.constexpr, STRIDE_B: tl.constexpr,
                         NI: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr, IBLOCK: tl.constexpr):
    """h79_glue._ring_commit_kernel, then buf[idx[i]] = nsl[i] (cast to buf's dtype) for i < NI."""
    slot = tl.load(slot_ptr)
    offs = tl.arange(0, BLOCK)
    va = tl.load(a + offs, mask=offs < NA)
    tl.store(ring_a + slot * STRIDE_A + offs, va, mask=offs < NA)
    vb = tl.load(b + offs, mask=offs < NB)
    tl.store(ring_b + slot * STRIDE_B + offs, vb, mask=offs < NB)
    io = tl.arange(0, IBLOCK)
    rows = tl.load(idx + io, mask=io < NI, other=0).to(tl.int64)
    vals = tl.load(nsl + io, mask=io < NI, other=0)
    tl.store(buf + rows, vals.to(buf.dtype.element_ty), mask=io < NI)
    tl.debug_barrier()
    tl.store(slot_ptr, (slot + 1) % SIZE)


def ring_commit_publish(ring_a, ring_b, slot, a, b, size, buf, static_indices, new_seq_lens) -> bool:
    """``h79_glue.ring_commit(...)`` + ``h44_glue.publish_in_graph(fm, static_indices, new_seq_lens)``
    (``buf`` = fm.new_seq_lens_buf) in one launch. False = not applicable (nothing launched)."""
    if (
        not (a.is_contiguous() and b.is_contiguous())
        or ring_a.dtype != a.dtype
        or ring_b.dtype != b.dtype
        or ring_a.shape[1:] != a.shape
        or ring_b.shape[1:] != b.shape
        or ring_a.shape[0] != size
        or ring_b.shape[0] != size
        or size < 1
        or not ring_a[0].is_contiguous()
        or not ring_b[0].is_contiguous()
        or ring_a.stride(0) < a.numel()
        or ring_b.stride(0) < b.numel()
        or slot.dtype != torch.int64
        or slot.numel() != 1
        or max(a.numel(), b.numel()) > 4096
        or buf.dim() != 1
        or not buf.is_contiguous()
        or buf.dtype not in (torch.int32, torch.int64)
        or new_seq_lens.dtype not in (torch.int32, torch.int64)
        or static_indices.dtype not in (torch.int32, torch.int64)
        or static_indices.dim() != 1
        or not static_indices.is_contiguous()
        or not new_seq_lens.is_contiguous()
        or new_seq_lens.dim() != 1
        or new_seq_lens.numel() != static_indices.numel()
        or static_indices.numel() > 64
        or static_indices.numel() == 0
    ):
        return False
    block = max(16, triton.next_power_of_2(max(a.numel(), b.numel(), 1)))
    ni = static_indices.numel()
    _ring_publish_kernel[(1,)](ring_a, ring_b, slot, a, b, buf, static_indices, new_seq_lens, NA=a.numel(),
                               NB=b.numel(), STRIDE_A=ring_a.stride(0), STRIDE_B=ring_b.stride(0),
                               NI=ni, SIZE=size, BLOCK=block,
                               IBLOCK=max(16, triton.next_power_of_2(ni)), num_warps=1)
    if not _logged_rp:
        _logged_rp.append(1)
        logger.info("H137 ring commit + seq-lens publish: one launch (%d + %d elements, %d rows)",
                    a.numel(), b.numel(), ni)
    return True


_logged_rp = []


# --------------------------------------------------------------------------------------------
# SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_FOLD: the B1 step's two eager input ops (the FutureMap seq-lens gather
# ``new_seq_lens_buf[future_indices]`` and the relayed bonus-token cast ``bonus_tokens.to(int64)``)
# are deferred and done by the step graph's prelude launch (h79_glue.prelude + these fields),
# which writes both the live tensor and the graph's static input. Any path that does not replay
# runs them first as the stock ops into the live tensors (``flush_pending``), before anything
# reads them. Values are identical (an indexed load and an integer widening).
# --------------------------------------------------------------------------------------------


class Fold:
    __slots__ = ("out", "src", "idx")

    def __init__(self, out, src, idx):
        self.out = out  # live tensor (unwritten until the prelude or a flush)
        self.src = src
        self.idx = idx  # None = a dtype-converting copy of src


_fold = {"ready": False, "pending": []}


def set_fold_consumer(ready: bool) -> None:
    """Called by the step-graph runner when it is enabled (it consumes the folds)."""
    _fold["ready"] = bool(ready)


def fold_on() -> bool:
    return _fold["ready"] and _on("SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_FOLD")


def _fold_ok(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dim() == 1 and t.is_contiguous() and t.dtype in (torch.int32, torch.int64)


def defer_gather(src: torch.Tensor, idx: torch.Tensor) -> Optional[torch.Tensor]:
    """``src[idx]`` (1-D int gather) deferred to the prelude; None = not deferrable (caller runs stock)."""
    if not (_fold_ok(src) and _fold_ok(idx) and 0 < idx.numel() <= 64) or len(_fold["pending"]) >= 4:
        return None
    out = torch.empty(idx.shape[0], dtype=src.dtype, device=src.device)
    _fold["pending"].append(Fold(out, src, idx))
    return out


def defer_cast(src: torch.Tensor, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """``src.to(dtype)`` (int widening/narrowing of a small 1-D tensor) deferred to the prelude."""
    if not (_fold_ok(src) and 0 < src.numel() <= 8192) or dtype not in (torch.int32, torch.int64) \
            or len(_fold["pending"]) >= 4:
        return None
    out = torch.empty(src.shape[0], dtype=dtype, device=src.device)
    _fold["pending"].append(Fold(out, src, None))
    return out


def take():
    p, _fold["pending"] = _fold["pending"], []
    return p


def flush(folds) -> None:
    """The stock ops, into the live tensors (same values as the eager path)."""
    for f in folds or ():
        if f.idx is None:
            f.out.copy_(f.src)
        else:
            f.out.copy_(f.src[f.idx])


def flush_pending() -> None:
    flush(take())


@triton.jit(
    do_not_specialize=["sizes", "cols", "source_strides", "dest_strides", "g_stride0", "g_stride1"],
    do_not_specialize_on_alignment=["sizes", "cols", "source_strides", "dest_strides", "g_stride0", "g_stride1"],
)
def _h137_prelude_kernel(
    sources,
    destinations,
    sizes,
    cols,
    source_strides,
    dest_strides,
    int_destinations,
    int_encoded,
    g_mapping,
    g_stride0,
    g_stride1,
    g_rpi,
    g_out,
    g_encoded_pos,
    x_src,
    x_idx,
    x_dst_a,
    x_dst_b,
    X_N: tl.constexpr,
    BIT_WIDTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """h79_glue._prelude_kernel (same code for its fields) plus 1-D gathers
    ``x_dst_a[i] = x_dst_b[i] = x_src[x_idx[i]]`` in the host-int field."""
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
        for i in tl.static_range(len(g_encoded_pos)):
            pos = g_encoded_pos[i] >> 4
            row = tl.load(g_rpi + i).to(tl.int64)
            v = tl.load(g_mapping + row * g_stride0 + tl.maximum(pos, 0).to(tl.int64) * g_stride1)
            v = tl.where(pos >= 0, v, tl.zeros_like(v))
            tl.store(g_out + i, v)
        for k in tl.static_range(len(X_N)):
            for i in tl.static_range(X_N[k]):
                row = tl.load(x_idx[k] + i).to(tl.int64)
                v = tl.load(x_src[k] + row)
                da = x_dst_a[k]
                tl.store(da + i, v.to(da.dtype.element_ty))
                db = x_dst_b[k]
                tl.store(db + i, v.to(db.dtype.element_ty))


def _ranges(t):
    a = t.data_ptr()
    extent = t.numel()
    if extent and not t.is_contiguous():
        extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    return a, a + extent * t.element_size()


@triton.jit
def _compact_prelude_kernel(
    sources, destinations, mapping, map_row, map_pos, track,
    lengths, index, static_len, live_len, scalar, encoded,
    SIZES: tl.constexpr, STARTS: tl.constexpr, BITS: tl.constexpr,
    MAP_S0: tl.constexpr, MAP_S1: tl.constexpr,
    HAS_SCALAR: tl.constexpr, BLOCK: tl.constexpr,
):
    # One warp per contiguous block. Assign CTAs only to live blocks, so a
    # one-element field doesn't occupy a 4096-element launch rectangle.
    pid = tl.program_id(0)
    if pid == 0:
        row = tl.load(index).to(tl.int64)
        val = tl.load(lengths + row)
        tl.store(static_len, val)
        tl.store(live_len, val)
        if HAS_SCALAR:
            tl.store(scalar, encoded >> 4)
        pos = map_pos >> 4
        request = tl.load(map_row).to(tl.int64)
        slot = tl.load(mapping + request * MAP_S0 + tl.maximum(pos, 0).to(tl.int64) * MAP_S1)
        tl.store(track, tl.where(pos >= 0, slot, tl.zeros_like(slot)))
    for i in tl.static_range(len(SIZES)):
        if (pid >= STARTS[i]) & (pid < STARTS[i + 1]):
            offsets = (pid - STARTS[i]) * BLOCK + tl.arange(0, BLOCK)
            src = sources[i]
            dst = destinations[i]
            # Preserve raw bits, including floating point payloads. The only
            # cross-type copies admitted by _h44_args are integer casts.
            if BITS[i] == 8:
                src = src.to(tl.pointer_type(tl.uint8))
                dst = dst.to(tl.pointer_type(tl.uint8))
            elif BITS[i] == 16:
                src = src.to(tl.pointer_type(tl.uint16))
                dst = dst.to(tl.pointer_type(tl.uint16))
            elif BITS[i] == 32:
                src = src.to(tl.pointer_type(tl.uint32))
                dst = dst.to(tl.pointer_type(tl.uint32))
            elif BITS[i] == 64:
                src = src.to(tl.pointer_type(tl.uint64))
                dst = dst.to(tl.pointer_type(tl.uint64))
            values = tl.load(src + offsets, mask=offsets < SIZES[i], other=0)
            tl.store(dst + offsets, values, mask=offsets < SIZES[i])


_COMPACT_PRELUDE = _on("SGLANG_OPT_SPEC_COMPACT_PRELUDE")


def prelude(dsts, srcs, int_dsts, int_values, pending, gather_dst, gathers) -> bool:
    """``h79_glue.prelude(dsts, srcs, int_dsts, int_values, pending, gather_dst)`` plus
    ``gathers`` = [(src, idx, static_dst, live_dst)], each ``static_dst = live_dst = src[idx]``.
    False = not applicable (nothing launched)."""
    from sglang.srt.speculative import h79_glue

    if (
        gather_dst.dtype != pending.mapping.dtype
        or gather_dst.ndim != 1
        or not gather_dst.is_contiguous()
        or gather_dst.numel() != len(pending.positions)
        or pending.mapping.dim() != 2
        or pending.req_pool_indices.dim() != 1
        or pending.req_pool_indices.shape[0] != len(pending.positions)
        or any(d.data_ptr() == gather_dst.data_ptr() for d in dsts)
        or len(gathers) > 4
    ):
        return False
    args = h79_glue._h44_args(dsts, srcs, int_dsts, int_values)
    if args is None:
        return False
    sizes, cols, src_strides, dst_strides, bit_widths, encoded, largest = args
    written = [_ranges(gather_dst)] + [_ranges(d) for d in dsts] + [_ranges(d) for d in int_dsts]
    read = [_ranges(s) for s in srcs] + [_ranges(pending.mapping), _ranges(pending.req_pool_indices)]
    for src, idx, da, db in gathers:
        for t in (src, idx, da, db):
            if not _fold_ok(t):
                return False
        if da.numel() != idx.numel() or db.numel() != idx.numel():
            return False
        read += [_ranges(src), _ranges(idx)]
        for d in (da, db):
            written.append(_ranges(d))
    # every written range disjoint from every other written range and from every read range
    for i, (a, b) in enumerate(written):
        for j, (c, d) in enumerate(written):
            if i != j and a < d and c < b:
                return False
        for c, d in read:
            if a < d and c < b:
                return False
    g_enc = tuple(16 * int(p) + 3 for p in pending.positions)
    if (
        _COMPACT_PRELUDE
        and len(g_enc) == 1
        and len(gathers) == 1
        and gathers[0][1].numel() == 1
        and (not encoded or (len(encoded) == 1 and len(encoded[0]) == 1))
        and all(t.is_contiguous() for t in (*srcs, *dsts))
    ):
        starts = [1]
        for n in sizes:
            starts.append(starts[-1] + (n + 127) // 128)
        _compact_prelude_kernel[(starts[-1],)](
            tuple(srcs), tuple(dsts), pending.mapping, pending.req_pool_indices, g_enc[0],
            gather_dst, *gathers[0], int_dsts[0] if encoded else gather_dst,
            encoded[0][0] if encoded else 3, tuple(sizes), tuple(starts), tuple(bit_widths),
            pending.mapping.stride(0), pending.mapping.stride(1), bool(encoded),
            BLOCK=128, num_warps=1,
        )
        if not _logged_pf:
            _logged_pf.append(1)
            logger.info("Compact spec prelude: %d fields in %d CTAs", len(sizes), starts[-1])
        return True
    _h137_prelude_kernel[(len(dsts) + 1, max(1, triton.cdiv(largest, 256)))](
        tuple(srcs),
        tuple(dsts),
        tuple(sizes),
        tuple(cols),
        tuple(src_strides),
        tuple(dst_strides),
        tuple(int_dsts),
        encoded,
        pending.mapping,
        pending.mapping.stride(0),
        pending.mapping.stride(1),
        pending.req_pool_indices,
        gather_dst,
        g_enc,
        tuple(g[0] for g in gathers),
        tuple(g[1] for g in gathers),
        tuple(g[2] for g in gathers),
        tuple(g[3] for g in gathers),
        tuple(int(g[1].numel()) for g in gathers),
        tuple(bit_widths),
        BLOCK=256,
    )
    if not _logged_pf:
        _logged_pf.append(1)
        logger.info("H137 prelude fold: %d input copies + %d host-int rows + mamba-track gather + %d gathers "
                    "in one launch", len(dsts), len(int_dsts), len(gathers))
    return True


_logged_pf = []


def check_none_pending() -> None:
    """After the worker call: every deferral must have been consumed or flushed by then."""
    if _fold["pending"]:
        n = len(_fold["pending"])
        flush_pending()
        logger.error("H137 prelude fold: %d deferred input op(s) were neither folded nor flushed by the step; "
                     "flushed late (a reader may have seen unwritten data); disabling the fold", n)
        _fold["ready"] = False


CHECK = _on("SGLANG_OPT_SPEC_DECODE_PRELUDE_CHECK")
_check = {"checked": 0, "mismatch": 0}


def check_prelude(fold_at, static_inputs) -> None:
    """Diagnostic (host sync): the folded values equal the stock ops' values, in both the static
    input and the live tensor."""
    ok = True
    for i, f in fold_at.items():
        ref = f.src.to(f.out.dtype) if f.idx is None else f.src[f.idx]
        ok = ok and torch.equal(ref, f.out) and torch.equal(ref.to(static_inputs[i].dtype), static_inputs[i])
    _check["checked"] += 1
    if not ok:
        _check["mismatch"] += 1
        logger.warning("H137 CHECK prelude fold: MISMATCH (%d of %d)", _check["mismatch"], _check["checked"])
    if _check["checked"] in (1, 10, 100, 1000, 10000):
        logger.info("H137 CHECK prelude fold: %d checked, %d mismatched", _check["checked"], _check["mismatch"])


@triton.jit
def _pd_stage_kernel(
    sources, destinations, lengths, rows, static_lengths, live_lengths,
    scalar, encoded, mapping, requests, slot_positions, track,
    WIDTH: tl.constexpr, SIZES: tl.constexpr, STARTS: tl.constexpr,
    BITS: tl.constexpr, STRIDE: tl.constexpr, HAS_SCALAR: tl.constexpr,
    HAS_TRACK: tl.constexpr, BLOCK: tl.constexpr,
):
    """Stage a small decode batch. Block zero handles the per-request metadata."""
    pid = tl.program_id(0)
    if pid == 0:
        lane = tl.arange(0, 8)
        active = lane < WIDTH
        row = tl.load(rows + lane, active, 0).to(tl.int64)
        value = tl.load(lengths + row, active, 0)
        tl.store(static_lengths + lane, value, active)
        tl.store(live_lengths + lane, value, active)
        if HAS_SCALAR:
            tl.store(scalar, encoded >> 4)
        if HAS_TRACK:
            for i in tl.static_range(WIDTH):
                pos = slot_positions[i] >> 4
                req = tl.load(requests + i).to(tl.int64)
                offset = req * STRIDE[0] + tl.maximum(pos, 0).to(tl.int64) * STRIDE[1]
                v = tl.load(mapping + offset)
                tl.store(track + i, tl.where(pos >= 0, v, tl.zeros_like(v)))
    # Each contiguous tile is assigned exactly once, including partial tiles.
    for i in tl.static_range(len(SIZES)):
        if (pid >= STARTS[i]) & (pid < STARTS[i + 1]):
            offsets = (pid - STARTS[i]) * BLOCK + tl.arange(0, BLOCK)
            src, dst = sources[i], destinations[i]
            # Reinterpret equal-width copies to preserve NaNs and signed zero.
            # BITS[i] == 0 is a checked integer cast.
            if BITS[i] == 8:
                src = src.to(tl.pointer_type(tl.uint8))
                dst = dst.to(tl.pointer_type(tl.uint8))
            elif BITS[i] == 16:
                src = src.to(tl.pointer_type(tl.uint16))
                dst = dst.to(tl.pointer_type(tl.uint16))
            elif BITS[i] == 32:
                src = src.to(tl.pointer_type(tl.uint32))
                dst = dst.to(tl.pointer_type(tl.uint32))
            elif BITS[i] == 64:
                src = src.to(tl.pointer_type(tl.uint64))
                dst = dst.to(tl.pointer_type(tl.uint64))
            values = tl.load(src + offsets, offsets < SIZES[i], 0)
            tl.store(dst + offsets, values, offsets < SIZES[i])


def try_pd_stage(static, live, folds, pending, int_dsts, int_values) -> bool:
    """Fold seq lengths, token widening and optional track slots into wide input staging.

    Return False before dispatch for unsupported cases. The caller still owns
    all deferred inputs and the single optional simulated-length draw.
    """
    if C1:
        return False

    from sglang.srt.speculative import h44_glue, h79_glue

    if CHECK or h44_glue.CHECK or h79_glue.CHECK or len(static) != len(live) or len(folds) > 2:
        return False
    if len(int_values) > 1 or (int_values and len(int_values[0]) != 1):
        return False
    # Missing or repeated destinations must take the standard flush path.
    by_id = {id(f.out): f for f in folds}
    if len(by_id) != len(folds) or (pending is not None and id(pending.out) in by_id):
        return False
    track = None
    gather = None
    dsts, srcs = [], []
    for dst, src in zip(static, live):
        if pending is not None and src is pending.out:
            if track is not None:
                return False
            track = dst
            continue
        f = by_id.get(id(src))
        if f is None:
            dsts.append(dst)
            srcs.append(src)
        elif f.idx is None:
            dsts.extend((dst, f.out))
            srcs.extend((f.src, f.src))
        elif gather is None:
            gather = f.src, f.idx, dst, f.out
        else:
            return False
    if gather is None or any(sum(x is f.out for x in live) != 1 for f in folds):
        return False
    lengths, rows, static_lens, live_lens = gather
    n = rows.numel()
    if (
        not 0 < n <= 8
        or not all(_fold_ok(x) and x.device == rows.device for x in gather)
        or static_lens.shape != rows.shape
        or live_lens.shape != rows.shape
        or static_lens.dtype != lengths.dtype
        or live_lens.dtype != lengths.dtype
        or not all(x.is_contiguous() and x.device == rows.device for x in (*dsts, *srcs))
    ):
        return False
    reads = [*srcs, lengths, rows]
    writes = [*dsts, *int_dsts, static_lens, live_lens]
    if pending is not None:
        mapping, req = pending.mapping, pending.req_pool_indices
        if (
            track is None
            or len(pending.positions) != n
            or not _fold_ok(track)
            or not _fold_ok(req)
            or track.shape != rows.shape
            or req.shape != rows.shape
            or mapping.ndim != 2
            or mapping.dtype != track.dtype
            or any(t.device != rows.device for t in (mapping, req, track))
            or any(p >= mapping.shape[1] for p in pending.positions)
        ):
            return False
        positions = tuple(16 * int(p) + 3 for p in pending.positions)
        strides = mapping.stride()
        reads.extend((mapping, req))
        writes.append(track)
    else:
        # Dead arguments when the decode worker has no tracked state.
        mapping, req, track = lengths, rows, live_lens
        positions, strides = (), (0, 0)
    args = h79_glue._h44_args(dsts, srcs, int_dsts, int_values, max_field=32768)
    if args is None:
        return False
    sizes, _, _, _, bits, encoded, _ = args
    # Ranges are half-open. Every write must be disjoint from all reads and
    # all other writes. Multiple reads from a shared source are safe.
    spans = sorted([(*_ranges(t), False) for t in reads if t.numel()]
                   + [(*_ranges(t), True) for t in writes if t.numel()])
    read_end = write_end = 0
    for lo, hi, writer in spans:
        if lo < write_end or (writer and lo < read_end):
            return False
        if writer:
            write_end = hi
        else:
            read_end = max(read_end, hi)

    block = 128
    starts = [1]
    for size in sizes:
        starts.append(starts[-1] + (size + block - 1) // block)
    _pd_stage_kernel[(starts[-1],)](
        tuple(srcs), tuple(dsts), *gather,
        int_dsts[0] if encoded else static_lens, encoded[0][0] if encoded else 3,
        mapping, req, positions, track, n, tuple(sizes), tuple(starts), tuple(bits),
        tuple(strides), bool(encoded), pending is not None, block, num_warps=1,
    )
    key = n, pending is not None, bool(encoded)
    if key not in _pd_staged:
        _pd_staged.add(key)
        logger.info("PD fused stage rows=%d track=%s scalar=%s fields=%d", *key, len(sizes))
    return True


_pd_staged = set()
