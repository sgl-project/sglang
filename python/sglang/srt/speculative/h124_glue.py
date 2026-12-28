"""H124: B1 graph-seam trims (opt-in, bitwise identical; every switch defaults off).

* ``SGLANG_OPT_GRAPH_CAPTURE_SMALL_COPY``: while a CUDA graph is being captured, a same-dtype, same-shape,
  contiguous device-to-device ``Tensor.copy_`` of at most 64K elements is captured as one Triton
  bit-copy kernel node instead of a memcpy node (the copy-engine node costs a 2-4 us transition at
  the B1 seams). Byte-for-byte the same result; overlapping or non-contiguous copies, dtype casts,
  broadcasts and host copies keep the stock path. Eager code is untouched.
* ``SGLANG_OPT_SMALL_EMBEDDING_GATHER``: a replicated (tp 1) embedding lookup of at most 64 rows is one Triton
  row gather that reads the int32/int64 ids directly (stock: an int64 cast + torch's
  indexSelectSmallIndex at <<<32, 128>>>, ~7 us for 6 rows at 6K hidden). Rows are copied bitwise.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


GRAPH_COPY = _on("SGLANG_OPT_GRAPH_CAPTURE_SMALL_COPY")
EMBED = _on("SGLANG_OPT_SMALL_EMBEDDING_GATHER")
_MAX_COPY = 65536
_MAX_EMBED_ROWS = 64
_logged = set()
stats = {"graph_copy": 0, "embed": 0}


def _log_once(key, msg, *args):
    if key not in _logged:
        _logged.add(key)
        logger.info("H124 " + msg, *args)


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["src", "dst"])
def _bitcopy_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(dst + offs, tl.load(src + offs, mask=m), mask=m)


_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _graph_copy(dst: torch.Tensor, src) -> bool:
    if not isinstance(src, torch.Tensor) or type(dst) is not torch.Tensor or type(src) is not torch.Tensor:
        return False
    if not (dst.is_cuda and src.is_cuda and dst.device == src.device):
        return False
    n = dst.numel()
    if (
        n == 0
        or n > _MAX_COPY
        or dst.dtype != src.dtype
        or dst.shape != src.shape
        or not dst.is_contiguous()
        or not src.is_contiguous()
        or dst.requires_grad
        or src.is_neg()
        or src.is_conj()
        or dst.is_neg()
        or dst.is_conj()
        or dst.dtype.is_complex
    ):
        return False
    if not torch.cuda.is_current_stream_capturing():
        return False
    nbytes = n * dst.element_size()
    a, b = dst.data_ptr(), src.data_ptr()
    if a < b + nbytes and b < a + nbytes:
        return False
    w = 8
    while w > 1 and (nbytes % w or a % w or b % w):
        w //= 2
    try:
        dv = dst.view(-1).view(torch.uint8)
        sv = src.view(-1).view(torch.uint8)
        if w > 1:
            dv = dv.view(_BITS[w])
            sv = sv.view(_BITS[w])
    except RuntimeError:
        return False
    m = nbytes // w
    block = 1024 if m > 256 else 256
    _bitcopy_kernel[(triton.cdiv(m, block),)](sv, dv, m, BLOCK=block, num_warps=4)
    stats["graph_copy"] += 1
    _log_once("copy", "graph copy: device copies captured as bit-copy kernels (first: %d B)", nbytes)
    return True


_installed = [False]
_warmed = [False]


def _warm(device) -> None:
    # Compile every (width, block) variant before any capture: the capture-time path then only launches.
    _warmed[0] = True
    for w, dt in _BITS.items():
        for m in (1, 300):
            a = torch.zeros(m, dtype=dt, device=device)
            b = torch.empty_like(a)
            block = 1024 if m > 256 else 256
            _bitcopy_kernel[(triton.cdiv(m, block),)](a, b, m, BLOCK=block, num_warps=4)


def install() -> None:
    """Patch ``torch.Tensor.copy_`` once (GRAPH_COPY only). Idempotent."""
    if not GRAPH_COPY or _installed[0]:
        return
    _installed[0] = True
    orig = torch.Tensor.copy_

    def copy_(self, src, non_blocking=False):
        if not torch.compiler.is_compiling():
            if not _warmed[0] and self.is_cuda and not torch.cuda.is_current_stream_capturing():
                _warm(self.device)
            if _graph_copy(self, src):
                return self
        return orig(self, src, non_blocking)

    copy_.__doc__ = orig.__doc__
    torch.Tensor.copy_ = copy_
    _log_once("install", "graph copy installed (capture-only bit-copy kernels for small D2D copies)")


@triton.jit
def _embed_rows_kernel(ids, weight, out, H, w_stride, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tok = tl.load(ids + r).to(tl.int64)
    m = c < H
    tl.store(out + r.to(tl.int64) * H + c, tl.load(weight + tok * w_stride + c, mask=m), mask=m)


def embed(weight: torch.Tensor, ids: torch.Tensor, out_alloc):
    """Rows ``weight[ids]`` (as ``F.embedding(ids.long(), weight)``), or None when not applicable.
    ``out_alloc(shape, dtype)`` allocates the output (the caller's symmetric-memory context)."""
    if not EMBED:
        return None
    if (
        ids.dim() != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_cuda
        or not ids.is_contiguous()
        or ids.numel() == 0
        or ids.numel() > _MAX_EMBED_ROWS
        or weight.dim() != 2
        or weight.stride(1) != 1
        or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or weight.device != ids.device
    ):
        return None
    n, H = ids.numel(), weight.shape[1]
    out = out_alloc((n, H), weight.dtype)
    wv, ov = weight, out
    if weight.dtype != torch.float32:
        wv, ov = weight.view(torch.int16), out.view(torch.int16)
    else:
        wv, ov = weight.view(torch.int32), out.view(torch.int32)
    block = 1024
    _embed_rows_kernel[(n, triton.cdiv(H, block))](ids, wv, ov, H, weight.stride(0), BLOCK=block, num_warps=4)
    stats["embed"] += 1
    _log_once("embed", "embed: %d-row replicated lookup as one Triton row gather (hidden %d)", n, H)
    return out


install()
