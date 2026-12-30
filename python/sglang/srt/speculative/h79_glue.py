"""H79: the B1 decode step's inter-graph prelude (opt-in, bitwise identical).

Between two speculative step-graph replays the forward stream runs a short eager chain: the
FutureMap seq-lens gather (on the schedule stream, behind the publish event), the mamba-track slot
gather, the step graph's input copy and the simulated-length write. Each is a 1-3 us kernel with a
2-3 us eager launch gap, and the schedule-stream hop adds two event waits.

* ``SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS``: the spec-v2 seq-lens gather runs stream-ordered on the forward
  stream (the path SGLang already takes on HIP) when no backend needs the CPU seq lens: the publish
  that produced the rows is earlier on the same stream, so no event wait or schedule-stream hop.
* ``SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER`` (with the step graph's H44 prelude): the mamba-track slot gather is
  deferred and done by the step graph's prelude launch, straight into the graph's static input
  (same formula as ``h27_glue._mamba_track_kernel``). If the step does not replay, the deferred
  gather runs as the stock kernel into the live tensor before anything reads it.
* ``SGLANG_OPT_SPEC_DRAFT_DECODE_GROUPED_COPY``: the draft-decode replay prep copies the hidden state and the DSA
  seed rows in its grouped small-copy launch at small batch (two fewer copy nodes per step).
* ``SGLANG_OPT_SPEC_AB_SWITCH_FILE``: a runtime A/B switch for same-server pairs (measurement only). The
  step-graph runner polls the file once per decode step; "1" turns the H44 prelude, the H44 graph
  publish and the two H79 items on, "0" off, and drops the captured step graphs so they are
  recaptured with the new setting. Flip it only while the server is idle (every TP rank then sees
  the same value at the same step; the capture runs a TP barrier).
* ``SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS_CHECK``: the replay also runs the stock gather into the live tensor and compares
  it with the static input (host sync; diagnostic).
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

SEQ_ORDERED_ENV = "SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS"
PRELUDE_ENV = "SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER"
AB_FILE_ENV = "SGLANG_OPT_SPEC_AB_SWITCH_FILE"
# The envs the A/B switch flips (read per call by their users).
AB_ENVS = (
    "SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE",
    "SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH",
    SEQ_ORDERED_ENV,
    PRELUDE_ENV,
    "SGLANG_OPT_SPEC_DRAFT_DECODE_GROUPED_COPY",
    "SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH",
)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


CHECK = _on("SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS_CHECK")
check_stats = {"checked": 0, "mismatch": 0}
_logged = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info("H79 glue: " + msg, *args)


def seq_ordered() -> bool:
    return _on(SEQ_ORDERED_ENV)


def prelude_on() -> bool:
    return _on(PRELUDE_ENV)


# --------------------------------------------------------------------------------------------
# Runtime A/B switch
# --------------------------------------------------------------------------------------------

_ab_state = {"mtime": None, "value": None}


def poll_ab() -> Optional[bool]:
    """None = unchanged (or no switch); True/False = the switch just changed to on/off and the
    envs were set accordingly."""
    path = os.environ.get(AB_FILE_ENV, "")
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_mtime_ns == _ab_state["mtime"]:
        return None
    _ab_state["mtime"] = st.st_mtime_ns
    try:
        with open(path) as f:
            value = f.read().strip() == "1"
    except OSError:
        return None
    if value == _ab_state["value"]:
        return None
    first = _ab_state["value"] is None
    _ab_state["value"] = value
    # H88: SGLANG_OPT_SPEC_AB_SWITCH_ENVS (comma list) replaces the flipped set, e.g. to A/B the H88
    # items on top of an H79 bundle that stays on in both arms.
    names = [n.strip() for n in os.environ.get("SGLANG_OPT_SPEC_AB_SWITCH_ENVS", "").split(",") if n.strip()]
    for name in names or AB_ENVS:
        os.environ[name] = "1" if value else "0"
    logger.info("H79 A/B switch: %s (%s)", "on" if value else "off", "initial" if first else "changed")
    return value


# --------------------------------------------------------------------------------------------
# Deferred mamba-track gather
# --------------------------------------------------------------------------------------------


class PendingGather:
    __slots__ = ("out", "mapping", "req_pool_indices", "positions")

    def __init__(self, out, mapping, req_pool_indices, positions):
        self.out = out
        self.mapping = mapping
        self.req_pool_indices = req_pool_indices
        self.positions = positions


_defer = {"on": False, "pending": None}


def begin_defer() -> None:
    _defer["on"] = True
    _defer["pending"] = None


def end_defer() -> Optional[PendingGather]:
    _defer["on"] = False
    p = _defer["pending"]
    _defer["pending"] = None
    return p


def maybe_defer_mamba_track(mapping, req_pool_indices, positions) -> Optional[torch.Tensor]:
    """Called by ``h27_glue.gather_mamba_track_indices_host`` after its shape checks. Returns the
    (unwritten) output tensor when the gather is deferred, else None."""
    if not _defer["on"] or _defer["pending"] is not None:
        return None
    out = torch.empty(len(positions), dtype=mapping.dtype, device=mapping.device)
    _defer["pending"] = PendingGather(out, mapping, req_pool_indices, list(positions))
    return out


def flush(p: Optional[PendingGather]) -> None:
    """Run a deferred gather as the stock kernel into its live tensor."""
    if p is None:
        return
    from sglang.srt.speculative import h27_glue

    enc = tuple(16 * int(x) + 3 for x in p.positions)
    h27_glue._mamba_track_kernel[(1,)](
        p.mapping, p.mapping.stride(0), p.mapping.stride(1), p.req_pool_indices, p.out, enc, num_warps=1
    )


# --------------------------------------------------------------------------------------------
# Prelude: input copy + host ints + mamba-track gather in one launch
# --------------------------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["sizes", "cols", "source_strides", "dest_strides", "g_stride0", "g_stride1"],
    do_not_specialize_on_alignment=["sizes", "cols", "source_strides", "dest_strides", "g_stride0", "g_stride1"],
)
def _prelude_kernel(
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
    BIT_WIDTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``h44_glue._small_copy_ints_kernel`` (same copy and host-int code) plus one field that does
    ``h27_glue._mamba_track_kernel``'s gather into ``g_out``."""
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


def prelude(dsts, srcs, int_dsts, int_values, pending: PendingGather, gather_dst: torch.Tensor) -> bool:
    """``small_copy_with_ints(dsts, srcs, int_dsts, int_values)`` plus the deferred gather written
    into ``gather_dst`` (the static twin of ``pending.out``, which must not be in ``dsts``).
    False = not applicable (nothing launched)."""
    from sglang.srt.speculative import h44_glue

    if (
        gather_dst.dtype != pending.mapping.dtype
        or gather_dst.ndim != 1
        or not gather_dst.is_contiguous()
        or gather_dst.numel() != len(pending.positions)
        or pending.mapping.dim() != 2
        or pending.req_pool_indices.dim() != 1
        or pending.req_pool_indices.shape[0] != len(pending.positions)
        or any(d.data_ptr() == gather_dst.data_ptr() for d in dsts)
    ):
        return False
    # Reuse H44's acceptance rules by a dry run of its argument builder.
    args = _h44_args(dsts, srcs, int_dsts, int_values)
    if args is None:
        return False
    sizes, cols, src_strides, dst_strides, bit_widths, encoded, largest = args
    lo, hi = gather_dst.data_ptr(), gather_dst.data_ptr() + gather_dst.numel() * gather_dst.element_size()
    for t in list(dsts) + list(srcs) + list(int_dsts):
        a = t.data_ptr()
        b = a + t.numel() * t.element_size()
        if lo < b and a < hi:
            return False
    g_enc = tuple(16 * int(p) + 3 for p in pending.positions)
    _prelude_kernel[(len(dsts) + 1, max(1, triton.cdiv(largest, 256)))](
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
        tuple(bit_widths),
        BLOCK=256,
    )
    _log_once(
        "prelude",
        "prelude: %d input copies + %d host-int rows + mamba-track gather in one launch",
        len(dsts),
        len(int_dsts),
    )
    return True


def _h44_args(dsts, srcs, int_dsts, int_values, *, max_field=8192):
    """The launch arguments ``h44_glue.small_copy_with_ints`` would use, or None where it would
    decline (same rules, copied)."""
    supported = (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    )
    if len(dsts) < 1 or len(dsts) != len(srcs) or len(int_dsts) != len(int_values):
        return None
    device = dsts[0].device
    if device.type != "cuda":
        return None
    sizes, cols, src_strides, dst_strides, bit_widths = [], [], [], [], []
    src_ranges, dst_ranges = [], []
    for dst, src in zip(dsts, srcs):
        if (
            dst.dtype not in supported
            or src.dtype not in supported
            or dst.device != device
            or src.device != device
            or dst.shape != src.shape
            or dst.ndim not in (1, 2)
            or dst.numel() > max_field
            or dst.requires_grad
            or src.requires_grad
            or src.is_neg()
            or dst.is_neg()
        ):
            return None
        same_dtype = dst.dtype == src.dtype
        if not same_dtype and not (
            dst.dtype in (torch.int32, torch.int64) and src.dtype in (torch.int32, torch.int64)
        ):
            return None
        n = dst.numel()
        c = max(dst.shape[-1], 1)
        ds = dst.stride() if dst.ndim == 2 else (0, dst.stride(0))
        ss = src.stride() if src.ndim == 2 else (0, src.stride(0))
        if ds[1] <= 0 or (dst.ndim == 2 and ds[0] < c * ds[1]):
            return None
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
                    return None
        for other_first, other_last in dst_ranges[:i]:
            if first < other_last and other_first < last:
                return None
    for dst, row in zip(int_dsts, int_values):
        if (
            dst.device != device
            or dst.dtype not in (torch.int32, torch.int64)
            or dst.ndim != 1
            or not dst.is_contiguous()
            or dst.numel() != len(row)
        ):
            return None
        lo, hi = dst.data_ptr(), dst.data_ptr() + dst.numel() * dst.element_size()
        for a, b in src_ranges + dst_ranges:
            if lo < b and a < hi:
                return None
    encoded = tuple(tuple(16 * int(v) + 3 for v in row) for row in int_values)
    return sizes, cols, src_strides, dst_strides, bit_widths, encoded, max(sizes)


def record_check(ok: bool) -> None:
    check_stats["checked"] += 1
    if not ok:
        check_stats["mismatch"] += 1
        logger.warning("H79 CHECK prelude gather: MISMATCH (%d of %d)", check_stats["mismatch"], check_stats["checked"])
    if check_stats["checked"] in (1, 10, 100, 1000, 10000):
        logger.info("H79 CHECK prelude gather: %d checked, %d mismatched", check_stats["checked"], check_stats["mismatch"])


# --------------------------------------------------------------------------------------------
# Step-graph output ring commit in one launch (SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH)
# --------------------------------------------------------------------------------------------

RING_ENV = "SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH"


def ring_on() -> bool:
    return _on(RING_ENV)


@triton.jit
def _ring_commit_kernel(ring_a, ring_b, slot_ptr, a, b, NA: tl.constexpr, NB: tl.constexpr, SIZE: tl.constexpr,
                        BLOCK: tl.constexpr):
    """ring_a[slot] = a; ring_b[slot] = b; slot = (slot + 1) % SIZE (index_copy_ x2 + add_ + remainder_)."""
    slot = tl.load(slot_ptr)
    offs = tl.arange(0, BLOCK)
    va = tl.load(a + offs, mask=offs < NA)
    tl.store(ring_a + slot * NA + offs, va, mask=offs < NA)
    vb = tl.load(b + offs, mask=offs < NB)
    tl.store(ring_b + slot * NB + offs, vb, mask=offs < NB)
    tl.debug_barrier()
    tl.store(slot_ptr, (slot + 1) % SIZE)


def ring_commit(ring_a, ring_b, slot, a, b, size) -> bool:
    """False = not applicable (the caller runs the stock ops)."""
    if (
        not (ring_a.is_contiguous() and ring_b.is_contiguous() and a.is_contiguous() and b.is_contiguous())
        or ring_a.dtype != a.dtype
        or ring_b.dtype != b.dtype
        or ring_a.shape[1:] != a.shape
        or ring_b.shape[1:] != b.shape
        or ring_a.shape[0] != size
        or ring_b.shape[0] != size
        or slot.dtype != torch.int64
        or slot.numel() != 1
        or max(a.numel(), b.numel()) > 4096
    ):
        return False
    block = max(16, triton.next_power_of_2(max(a.numel(), b.numel(), 1)))
    _ring_commit_kernel[(1,)](ring_a, ring_b, slot, a, b, NA=a.numel(), NB=b.numel(), SIZE=size, BLOCK=block,
                              num_warps=1)
    _log_once("ring", "ring commit: one launch (%d + %d elements)", a.numel(), b.numel())
    return True
