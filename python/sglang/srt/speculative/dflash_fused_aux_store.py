"""R5-B: the split aux append's store (`DFlashWorkerV2._aux_store_decode`) in one kernel.

After the accept, the split aux append (R4-C) writes each request's committed rows of
the verify block's projected draft context into every MLA draft layer's KV pool (the
DCP owner rule), into the rank-local draft window ring, and into the transformer
corrector's context window. As SGLang's per-layer writers that is ~96 small kernels
in a CUDA graph (index math, FP8 casts and one scatter per layer and pool), ~170 us
of launch-bound work the next round's draft waits for. Here one Triton kernel does
all of it from the device-side commit lengths:

    grid (rows, layers + corrector); a program writes one row of one layer:
      row i < commit_lens[req]  ->  pool:  loc != 0 and loc % dcp == rank:
                                           row loc // dcp  = fp8(k_nope) | fp8(k_pe)
                                    ring:  ring_loc != 0:  row ring_loc = the same bytes
      corrector program, kept rows (the last committed window):
                                    corrector kv[1 + req * W + pos % W] = context row

Bytes are those of SGLang's writers. Their FP8 cast is torch's ``.to(float8_e4m3fn)``
or, for a pool that casts on write, Triton's (``set_mla_kv_buffer_cast_triton``); on
GB300 with image v2's torch (2.14.1+cu130) both are the hardware's saturating RNE
conversion, equal over all 65536 bf16 bit patterns (task b02d5017's unit test checks
this exhaustively), so the kernel casts with Triton's. Rows SGLang's
writers skip (past commit, reserved slot 0, another rank's slots, the corrector's
sink row 0, which the corrector never reads) are not written. A layout this module
does not reproduce declines (`FusedAuxStore.build` returns a reason) and the round
keeps SGLang's writers.

Switch: ``SGLANG_NVIDIA_MEGAKERNEL_R5B`` ("1" = both parts, "0" = v11mk's round;
or a comma list of ``store`` (this kernel) and ``early`` (the store launched right
after the accept, beside the KDA commit; the megakernel runtime reads it)).
``SGLANG_DFLASH_R5B_CHECK=N``: the first N stores run SGLang's writers and then
this kernel and compare every touched row (parity check; synchronizes).
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

R5B_ENV = "SGLANG_NVIDIA_MEGAKERNEL_R5B"
R5B_PARTS = ("store", "early")
R5B_CHECK_ENV = "SGLANG_DFLASH_R5B_CHECK"


def r5b_parts() -> frozenset:
    """The enabled R5-B parts (rank-uniform: every rank reads the same environment)."""
    value = os.environ.get(R5B_ENV, "1").strip().lower()
    if value in ("0", "false", "off", "no", ""):
        return frozenset()
    if value in ("1", "true", "on", "yes"):
        return frozenset(R5B_PARTS)
    parts = frozenset(p.strip() for p in value.replace("+", ",").split(",") if p.strip())
    unknown = parts - set(R5B_PARTS)
    if unknown:
        raise ValueError(f"{R5B_ENV}={value!r}: unknown parts {sorted(unknown)}")
    return parts


def r5b_check_rounds() -> int:
    try:
        return max(0, int(os.environ.get(R5B_CHECK_ENV, "0")))
    except ValueError:
        return 0


# --------------------------------------------------------------------------- kernel


@triton.jit
def _row_offset(loc, row_stride, page_stride, PAGE: tl.constexpr):
    if PAGE == 1:
        return loc * row_stride
    return (loc // PAGE) * page_stride + (loc % PAGE) * row_stride


@triton.jit
def _fused_aux_store_kernel(
    nope_addr_ptr,  # int64[L]: bf16 [rows, NOPE] rows (stride nope_stride_ptr[l])
    pe_addr_ptr,  # int64[L]: bf16 [rows, PE]
    nope_stride_ptr,  # int64[L], elements
    pe_stride_ptr,
    pool_addr_ptr,  # int64[L]: byte base of each layer's pool buffer
    pool_row_ptr,  # int64[L]: row stride (bytes)
    pool_page_ptr,  # int64[L]: page stride (bytes; paged buffers only)
    ring_addr_ptr,
    ring_row_ptr,
    ring_page_ptr,
    loc_ptr,  # int64[rows]: the pool write ids (widened under DCP)
    ring_loc_ptr,  # int64[rows]
    commit_ptr,  # int32[bs]
    ctx_ptr,  # int16 [rows, CORR_W]: the corrector's projected context
    ctx_stride,
    corr_ptr,  # int16 corrector kv rows
    corr_row_stride,
    rpi_ptr,  # [bs] corrector req pool indices
    pos_ptr,  # int64[rows]
    corr_rows_per_req,
    corr_span,
    NUM_LAYERS: tl.constexpr,
    BLOCK: tl.constexpr,
    NOPE: tl.constexpr,
    PE: tl.constexpr,
    POOL_DCP: tl.constexpr,
    POOL_RANK: tl.constexpr,
    POOL_PAGE: tl.constexpr,
    HAS_RING: tl.constexpr,
    RING_PAGE: tl.constexpr,
    HAS_CORR: tl.constexpr,
    CORR_W: tl.constexpr,
    CORR_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    b = row // BLOCK
    i = row - b * BLOCK
    commit = tl.load(commit_ptr + b).to(tl.int32)
    if layer < NUM_LAYERS:
        if i < commit:
            offs_n = tl.arange(0, NOPE)
            offs_p = tl.arange(0, PE)
            nope_src = tl.load(nope_addr_ptr + layer).to(tl.pointer_type(tl.bfloat16))
            pe_src = tl.load(pe_addr_ptr + layer).to(tl.pointer_type(tl.bfloat16))
            xn = tl.load(nope_src + row * tl.load(nope_stride_ptr + layer) + offs_n)
            xp = tl.load(pe_src + row * tl.load(pe_stride_ptr + layer) + offs_p)
            fn = xn.to(tl.float8e4nv)
            fp = xp.to(tl.float8e4nv)
            loc = tl.load(loc_ptr + row).to(tl.int64)
            if (loc != 0) & (loc % POOL_DCP == POOL_RANK):
                dst = loc // POOL_DCP
                base = tl.load(pool_addr_ptr + layer).to(tl.pointer_type(tl.uint8))
                base += _row_offset(
                    dst,
                    tl.load(pool_row_ptr + layer),
                    tl.load(pool_page_ptr + layer),
                    POOL_PAGE,
                )
                fbase = base.to(tl.pointer_type(tl.float8e4nv))
                tl.store(fbase + offs_n, fn)
                tl.store(fbase + NOPE + offs_p, fp)
            if HAS_RING:
                rloc = tl.load(ring_loc_ptr + row).to(tl.int64)
                if rloc != 0:
                    rbase = tl.load(ring_addr_ptr + layer).to(tl.pointer_type(tl.uint8))
                    rbase += _row_offset(
                        rloc,
                        tl.load(ring_row_ptr + layer),
                        tl.load(ring_page_ptr + layer),
                        RING_PAGE,
                    )
                    frbase = rbase.to(tl.pointer_type(tl.float8e4nv))
                    tl.store(frbase + offs_n, fn)
                    tl.store(frbase + NOPE + offs_p, fp)
    else:
        if HAS_CORR:
            # The block's last committed window (verify_locs' keep rule).
            if (i < commit) & (i >= commit - corr_span):
                rpi = tl.load(rpi_ptr + b).to(tl.int64)
                pos = tl.load(pos_ptr + row).to(tl.int64)
                m = pos % corr_rows_per_req
                m = tl.where(m < 0, m + corr_rows_per_req, m)
                dst = corr_ptr + (1 + rpi * corr_rows_per_req + m) * corr_row_stride
                src = ctx_ptr + row * ctx_stride
                for off in tl.static_range(0, CORR_W, CORR_BLOCK):
                    o = off + tl.arange(0, CORR_BLOCK)
                    msk = o < CORR_W
                    tl.store(dst + o, tl.load(src + o, mask=msk), mask=msk)


# ----------------------------------------------------------------- layout resolve


class _Decline(Exception):
    pass


class _Target:
    """One layer's destination as SGLang's writer addresses it."""

    __slots__ = ("buffer", "row_stride", "page_size", "page_stride", "dcp", "rank", "triton_cast")

    def __init__(self, buffer, row_stride, page_size, page_stride, dcp, rank, triton_cast):
        self.buffer = buffer
        self.row_stride = row_stride
        self.page_size = page_size
        self.page_stride = page_stride
        self.dcp = dcp
        self.rank = rank
        self.triton_cast = triton_cast

    def signature(self):
        return (self.page_size, self.dcp, self.rank, self.triton_cast)


def _same_impl(view, base, *names) -> bool:
    return all(getattr(type(view), n, None) is getattr(base, n, None) for n in names)


def _resolve_target(pool, attn, *, nope_dim: int, pe_dim: int) -> _Target:
    """Where (and how) `store_context_kv` writes layer ``attn``'s rows of ``pool``,
    for the layouts whose writer this kernel reproduces; else _Decline."""
    from sglang.kernels.ops.kvcache.paged_rows import paged_layout
    from sglang.srt.mem_cache.kv.layout.mla import MLAView
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
    from sglang.srt.runtime_context import get_parallel

    if torch.version.hip is not None:
        raise _Decline("ROCm")
    router = getattr(pool, "layer_router", None)
    if router is None:
        raise _Decline(f"{type(pool).__name__} has no layer router")
    kvl = router.layer(attn.layer_id)
    if type(kvl).store_mla_prefix.__qualname__ != "KVLayer.store_mla_prefix":
        raise _Decline(f"layer router {type(kvl).__name__}")
    view = kvl.view
    if kvl.plain:
        layer_id = attn.layer_id
    else:
        if not kvl.owner:
            raise _Decline("a window sub-pool layer")
        layer_id = kvl.view_layer_id
    if isinstance(view, MLATokenToKVPool):
        if not _same_impl(
            view,
            MLATokenToKVPool,
            "set_mla_kv_buffer",
            "set_mla_kv_buffer_prefix_valid",
            "_write_mla_kv_buffer",
            "_scatter_mla_rows",
        ):
            raise _Decline(f"{type(view).__name__} overrides the MLA writer")
        if not kvl.plain:
            raise _Decline("a routed MLATokenToKVPool layer")
        if getattr(view, "dsa_kv_cache_store_fp8", False):
            raise _Decline("fp8_ds_mla rows")
        if view.dtype != torch.float8_e4m3fn:
            raise _Decline(f"pool dtype {view.dtype}")
        buf = view.kv_buffer[layer_id - view.start_layer]
        span = int(view._write_loc_dcp_span)
        rank = int(get_parallel().attn_dcp_rank) if span > 1 else 0
        triton_cast = bool(getattr(view, "fp8_cast_on_write", False))
        if triton_cast:
            # set_mla_kv_buffer_cast_triton: flat rows at kv_buffer.stride(0).
            return _Target(buf, int(buf.stride(0)), 1, 0, span, rank, True)
        paged = paged_layout(buf)
        if paged is not None and span != 1:
            raise _Decline("a paged DCP-sharded buffer")
    elif isinstance(view, MLAView):
        if not _same_impl(
            view, MLAView, "set_mla_kv_buffer", "set_mla_kv_buffer_prefix_valid"
        ):
            raise _Decline(f"{type(view).__name__} overrides the MLA writer")
        if view.dtype != torch.float8_e4m3fn:
            raise _Decline(f"view dtype {view.dtype}")
        buf = view.kv_buffer[layer_id]
        span, rank = 1, 0
        paged = paged_layout(buf)
    else:
        raise _Decline(f"view {type(view).__name__}")
    if buf.element_size() != 1:
        raise _Decline(f"store dtype {buf.dtype}")
    if paged is not None:
        # The kernel addresses paged rows (_row_offset), but SGLang's own paged
        # writer is not validated against it (it faults in the unit test's paged
        # case), so such a pool keeps SGLang's writers.
        raise _Decline("paged rows")
    page_size, page_stride, row_stride = 1, 0, int(buf.stride(0))
    if int(buf.shape[-1]) < nope_dim + pe_dim or int(buf.stride(-1)) != 1:
        raise _Decline(f"row of {int(buf.shape[-1])} bytes")
    return _Target(buf, row_stride, page_size, page_stride, span, rank, False)


def _addr(tensors: Sequence[torch.Tensor], device) -> torch.Tensor:
    return torch.tensor([int(t.data_ptr()) for t in tensors], dtype=torch.int64, device=device)


def _ints(values: Sequence[int], device) -> torch.Tensor:
    return torch.tensor([int(v) for v in values], dtype=torch.int64, device=device)


class FusedAuxStore:
    """One store graph's fused kernel over fixed sources (the projection graph's
    outputs) and fixed destinations (the draft pool, ring and corrector window)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @classmethod
    def build(
        cls,
        *,
        attns: Sequence,
        kv: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        pool,
        ring_pool,
        corrector_context,
        context: Optional[torch.Tensor],
        rows: int,
        bs: int,
    ):
        """(FusedAuxStore, None) or (None, why not)."""
        try:
            return cls._build(
                attns=attns,
                kv=kv,
                pool=pool,
                ring_pool=ring_pool,
                corrector_context=corrector_context,
                context=context,
                rows=rows,
                bs=bs,
            ), None
        except _Decline as e:
            return None, str(e)

    @classmethod
    def _build(cls, *, attns, kv, pool, ring_pool, corrector_context, context, rows, bs):
        if rows % bs:
            raise _Decline(f"{rows} rows for {bs} requests")
        if len(attns) != len(kv) or not kv:
            raise _Decline("layer count")
        nope_dim = int(kv[0][0].shape[-1])
        pe_dim = int(kv[0][1].shape[-1])
        if nope_dim & (nope_dim - 1) or pe_dim & (pe_dim - 1):
            raise _Decline(f"latent {nope_dim} + rope {pe_dim} (not powers of two)")
        device = kv[0][0].device
        nopes, pes = [], []
        for k_nope, k_pe in kv:
            for t, dim in ((k_nope, nope_dim), (k_pe, pe_dim)):
                if t.dtype != torch.bfloat16:
                    raise _Decline(f"projection dtype {t.dtype}")
                if int(t.shape[0]) != rows or int(t.shape[-1]) != dim:
                    raise _Decline(f"projection shape {tuple(t.shape)}")
                if t.dim() == 3 and int(t.shape[1]) != 1:
                    raise _Decline(f"projection shape {tuple(t.shape)}")
                if int(t.stride(-1)) != 1:
                    raise _Decline("strided projection rows")
            nopes.append(k_nope)
            pes.append(k_pe)
        pool_t = [_resolve_target(pool, a, nope_dim=nope_dim, pe_dim=pe_dim) for a in attns]
        if len({t.signature() for t in pool_t}) != 1:
            raise _Decline("layers of the draft pool differ in layout")
        ring_t = None
        if ring_pool is not None:
            ring_t = [
                _resolve_target(ring_pool, a, nope_dim=nope_dim, pe_dim=pe_dim)
                for a in attns
            ]
            if len({t.signature() for t in ring_t}) != 1:
                raise _Decline("layers of the window ring differ in layout")
            if ring_t[0].dcp != 1:
                raise _Decline("a DCP-sharded window ring")
        corr = None
        if corrector_context is not None:
            ring = corrector_context.ring
            kvbuf = corrector_context.kv
            if ring.paged or ring.dcp_size != 1 or ring.sink_rows != 1:
                raise _Decline("a paged or DCP corrector window")
            if context is None or context.dtype != kvbuf.dtype or kvbuf.element_size() != 2:
                raise _Decline("corrector context dtype")
            width = int(kvbuf[0].numel())
            if (
                int(context.shape[0]) != rows
                or int(context[0].numel()) != width
                or not context.is_contiguous()
                or not kvbuf.is_contiguous()
            ):
                raise _Decline("corrector context shape")
            corr = dict(
                ctx=context.view(rows, width).view(torch.int16),
                kv=kvbuf.view(kvbuf.shape[0], width).view(torch.int16),
                rows_per_req=int(ring.rows_per_req),
                span=int(ring.span),
                width=width,
            )
        p0 = pool_t[0]
        r0 = ring_t[0] if ring_t is not None else None
        return cls(
            rows=rows,
            bs=bs,
            block=rows // bs,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            layers=len(kv),
            device=device,
            # keep the sources and destinations alive with the graph
            keep=(nopes, pes, [t.buffer for t in pool_t], [t.buffer for t in (ring_t or [])]),
            nope_addr=_addr(nopes, device),
            pe_addr=_addr(pes, device),
            nope_stride=_ints([t.stride(0) for t in nopes], device),
            pe_stride=_ints([t.stride(0) for t in pes], device),
            pool_addr=_addr([t.buffer for t in pool_t], device),
            pool_row=_ints([t.row_stride for t in pool_t], device),
            pool_page=_ints([t.page_stride for t in pool_t], device),
            pool_targets=pool_t,
            ring_targets=ring_t,
            ring_addr=_addr([t.buffer for t in ring_t], device) if ring_t else None,
            ring_row=_ints([t.row_stride for t in ring_t], device) if ring_t else None,
            ring_page=_ints([t.page_stride for t in ring_t], device) if ring_t else None,
            pool_dcp=p0.dcp,
            pool_rank=p0.rank,
            pool_page_size=p0.page_size,
            pool_triton_cast=p0.triton_cast,
            ring_page_size=r0.page_size if r0 else 1,
            ring_triton_cast=r0.triton_cast if r0 else False,
            corr=corr,
        )

    def describe(self) -> str:
        return (
            f"layers={self.layers} rows={self.rows} pool(dcp={self.pool_dcp}, page="
            f"{self.pool_page_size}, cast={'triton' if self.pool_triton_cast else 'torch'})"
            f" ring={'none' if self.ring_targets is None else 'page=%d' % self.ring_page_size}"
            f" corrector={'yes' if self.corr else 'no'}"
        )

    def launch(
        self,
        *,
        loc: torch.Tensor,
        commit_lens: torch.Tensor,
        ring_loc: Optional[torch.Tensor],
        corrector_rpi: Optional[torch.Tensor],
        positions: Optional[torch.Tensor],
    ) -> None:
        has_ring = self.ring_targets is not None and ring_loc is not None
        has_corr = self.corr is not None and corrector_rpi is not None
        if self.ring_targets is not None and ring_loc is None:
            raise ValueError("R5-B fused aux store built with a window ring, run without")
        dummy = loc
        corr = self.corr
        grid = (self.rows, self.layers + (1 if has_corr else 0))
        _fused_aux_store_kernel[grid](
            self.nope_addr,
            self.pe_addr,
            self.nope_stride,
            self.pe_stride,
            self.pool_addr,
            self.pool_row,
            self.pool_page,
            self.ring_addr if has_ring else self.pool_addr,
            self.ring_row if has_ring else self.pool_row,
            self.ring_page if has_ring else self.pool_page,
            loc,
            ring_loc if has_ring else dummy,
            commit_lens,
            corr["ctx"] if has_corr else dummy,
            corr["ctx"].stride(0) if has_corr else 0,
            corr["kv"] if has_corr else dummy,
            corr["kv"].stride(0) if has_corr else 0,
            corrector_rpi if has_corr else dummy,
            positions if has_corr else dummy,
            corr["rows_per_req"] if has_corr else 1,
            corr["span"] if has_corr else 0,
            NUM_LAYERS=self.layers,
            BLOCK=self.block,
            NOPE=self.nope_dim,
            PE=self.pe_dim,
            POOL_DCP=self.pool_dcp,
            POOL_RANK=self.pool_rank,
            POOL_PAGE=self.pool_page_size,
            HAS_RING=has_ring,
            RING_PAGE=self.ring_page_size,
            HAS_CORR=has_corr,
            CORR_W=corr["width"] if has_corr else 1,
            CORR_BLOCK=min(1024, triton.next_power_of_2(corr["width"])) if has_corr else 1,
            num_warps=4,
        )

    # ---------------------------------------------------------- parity check
    def snapshot(
        self,
        *,
        loc: torch.Tensor,
        ring_loc: Optional[torch.Tensor],
        corrector_rpi: Optional[torch.Tensor],
        positions: Optional[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Every row the store may touch, copied out (pool rows at each loc's
        DCP-collapsed row, ring rows at each ring loc, corrector rows at each block
        position's window slot)."""
        out = []
        width = self.nope_dim + self.pe_dim
        loc = loc.to(torch.int64)
        for t in self.pool_targets:
            out.append(_gather_rows(t, loc // t.dcp, width))
        if self.ring_targets is not None and ring_loc is not None:
            for t in self.ring_targets:
                out.append(_gather_rows(t, ring_loc.to(torch.int64), width))
        if self.corr is not None and corrector_rpi is not None:
            c = self.corr
            rpi = corrector_rpi.to(torch.int64).repeat_interleave(self.block)
            slot = 1 + rpi * c["rows_per_req"] + torch.remainder(
                positions.to(torch.int64), c["rows_per_req"]
            )
            out.append(c["kv"].index_select(0, slot).clone())
        return out


def _gather_rows(t: _Target, rows: torch.Tensor, width: int) -> torch.Tensor:
    buf = t.buffer.view(torch.uint8) if t.buffer.dtype != torch.uint8 else t.buffer
    if t.page_size == 1:
        off = rows * t.row_stride
    else:
        off = (rows // t.page_size) * t.page_stride + (rows % t.page_size) * t.row_stride
    idx = off[:, None] + torch.arange(width, device=rows.device)[None, :]
    extent = 1 + sum((int(n) - 1) * int(s) for n, s in zip(buf.shape, buf.stride()))
    flat = torch.as_strided(buf, (extent,), (1,), buf.storage_offset())
    return flat.index_select(0, idx.reshape(-1)).view(-1, width).clone()
