"""H137: host seams of the B1 speculative decode cycle (opt-in; bitwise identical outputs).

* ``SGLANG_OPT_H137_TRACE=<n>`` (diagnostic, rank 0 only): for two consecutive decode iterations of
  the PD-decode overlap loop, starting at the n-th decode batch, log every CUDA aten op, every
  ``write_host_ints`` launch and every cross-stream wait/record with its stream and a short Python
  stack. Used to attribute the eager launches in the inter-graph window. Adds host time to the
  two traced iterations only.
* ``SGLANG_OPT_H137_LAZY_KVLENS=1``: ``eagle_prepare_for_decode`` uploads the per-request KV-length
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

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def lazy_kvlens() -> bool:
    return _on("SGLANG_OPT_H137_LAZY_KVLENS")


# --------------------------------------------------------------------------------------------
# Diagnostic trace
# --------------------------------------------------------------------------------------------

_TRACE_AT = int(os.environ.get("SGLANG_OPT_H137_TRACE", "0") or 0)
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
# SGLANG_OPT_H137_RING_PUBLISH: the step graph's output-ring commit and the FutureMap seq-lens
# publish (h44_glue.publish_in_graph) in one launch at the end of the step graph
# --------------------------------------------------------------------------------------------

import triton
import triton.language as tl


def ring_publish_on() -> bool:
    return _on("SGLANG_OPT_H137_RING_PUBLISH")


@triton.jit
def _ring_publish_kernel(ring_a, ring_b, slot_ptr, a, b, buf, idx, nsl, NA: tl.constexpr, NB: tl.constexpr,
                         NI: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr, IBLOCK: tl.constexpr):
    """h79_glue._ring_commit_kernel, then buf[idx[i]] = nsl[i] (cast to buf's dtype) for i < NI."""
    slot = tl.load(slot_ptr)
    offs = tl.arange(0, BLOCK)
    va = tl.load(a + offs, mask=offs < NA)
    tl.store(ring_a + slot * NA + offs, va, mask=offs < NA)
    vb = tl.load(b + offs, mask=offs < NB)
    tl.store(ring_b + slot * NB + offs, vb, mask=offs < NB)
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
                               NB=b.numel(), NI=ni, SIZE=size, BLOCK=block,
                               IBLOCK=max(16, triton.next_power_of_2(ni)), num_warps=1)
    if not _logged_rp:
        _logged_rp.append(1)
        logger.info("H137 ring commit + seq-lens publish: one launch (%d + %d elements, %d rows)",
                    a.numel(), b.numel(), ni)
    return True


_logged_rp = []
