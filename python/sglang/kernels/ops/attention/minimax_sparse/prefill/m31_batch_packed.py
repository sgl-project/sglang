"""Vectorized SGLang -> temporary AKR NVFP4 pages. One (token span, KV head) per workgroup."""
import functools
import threading

import torch
import triton
import triton.language as tl

from sglang.kernels.plugin_kernels.amd.ops import find_op, require_op

_PACK_OUT = threading.local()


def set_pack_out(buf):
    _PACK_OUT.buf = buf


def clear_pack_out():
    _PACK_OUT.buf = None


@triton.jit
def _batch_pack(Source, Map, Which, Seq, Req, Offset, Out, Step, Capacity, R:tl.constexpr, HEADS:tl.constexpr):
    block=tl.program_id(0)
    pg=block//(128//R)
    row0=(block%(128//R))*R
    t=row0+tl.arange(0,R)
    request=tl.load(Req+pg*2)
    pool=tl.load(Which+request).to(tl.int64)
    Size=tl.load(Seq+request)
    pos=tl.load(Offset+pg*2)*64+t
    valid=pos<Size
    ids=tl.load(Map+pool*Step+pos,valid,other=0).to(tl.int64)
    # Both signs can represent a valid slot. Keep the same modulo semantics as SGLang.
    ids=(ids+Capacity)%Capacity
    # Page order on both sides: K payloads of all heads, K scales of
    # all heads, then the same two groups for V. Only the within-head
    # nibble order and scale layout change in the scratch.
    h = tl.program_id(1)
    side: tl.constexpr = 9216 * HEADS
    p = (ids // 128) * (2 * side)
    token=ids%128
    col=tl.arange(0,64)
    data = p + h * 8192 + token * 64
    dst = Out + pg * (2 * side)
    payload = dst + h * 8192
    scales = dst + HEADS * 8192 + h * 1024
    k=tl.load(Source+data[:,None]+col[None,:],valid[:,None],other=0)
    tl.store(payload+t[:,None]*64+col[None,:],k)
    # Transpose V nibbles in groups of eight tokens. Each input byte is loaded once.
    v=tl.load(Source+side+data[:,None]+col[None,:],valid[:,None],other=0)
    x=tl.reshape(v,(R//8,4,2,64))
    x=tl.permute(x,(0,3,1,2))
    first,second=tl.split(x)
    lo=(first&15)|((second&15)<<4)
    hi=(first>>4)|(second&240)
    vals=tl.permute(tl.join(lo,hi),(0,1,3,2))
    tl.store(payload+side+row0*64+tl.arange(0,R*64),tl.reshape(vals,(R*64,)))
    g=tl.arange(0,8)
    scale = p + HEADS * 8192 + h * 1024 + token * 8
    ks=tl.load(Source+scale[:,None]+g[None,:],valid[:,None],other=0)
    vs=tl.load(Source+side+scale[:,None]+g[None,:],valid[:,None],other=0)
    loc=256*(t//32)+16*((t//8)%4)+4*(t%4)+2*((t//4)%2)
    tl.store(scales+loc[:,None]+64*(g[None,:]//2)+g[None,:]%2,ks)
    tl.store(scales+side+t[:,None]+128*g[None,:],vs)


_OP = "attention.minimax_m31.nvfp4.sparse_prefill_gqa16_d128_p128_top16"
ROW = 18432


@functools.cache
def _prefill_op():
    return require_op(_OP).nvfp4_sparse_prefill


def make_table(start,pages):
    cached = getattr(start, "_m31_table_cache", None)
    if cached is not None and cached[0] == pages:
        return cached[1]
    tbl = ((start[:,None]//2)+torch.arange(pages,dtype=torch.int32,device=start.device)[None,:]).int()
    try:
        start._m31_table_cache = (pages, tbl)
    except Exception:
        pass
    return tbl


def repack(src,slots,which,seq,req,pos,pages):
    heads = pages.shape[1] // 2
    assert heads in (1, 4)
    assert src.dtype == torch.uint8 and src.ndim == 2 and src.shape[1] == ROW * heads
    assert src.is_contiguous()
    assert slots.dtype in (torch.int32,torch.int64) and slots.ndim==2 and slots.stride(1)==1
    assert seq.numel()>=1 and which.numel()==seq.numel()
    assert all(x.is_contiguous() and x.dtype in (torch.int32,torch.int64) and x.device==src.device
               for x in (seq,which,req,pos))
    assert req.numel()==pos.numel()==2*pages.shape[0] and 0<pages.shape[0]<=32768
    assert pages.dtype==torch.uint8 and pages.shape[1:]==(2 * heads,128,72) and pages.is_contiguous()
    _batch_pack[(pages.size(0), heads)](
        src, slots, which, seq, req, pos, pages, slots.stride(0),
        src.size(0) * 128, 128, heads, num_warps=4,
    )


def apply(q,src,slots,which,seq,top,meta,packed,table,scale,*,convert=True):
    ids,positions,_,req,pos,span=meta
    assert span==packed.size(0)*2 and table.size(0)==seq.numel()
    heads = packed.shape[1] // 2
    assert q.is_contiguous() and q.dtype==torch.bfloat16 and q.shape[1:]==(16 * heads,128)
    assert top.shape==(heads,q.size(0),16) and top.dtype==torch.int32
    if convert:
        repack(src,slots,which,seq,req,pos,packed)
    nvfp4_sparse_prefill = _prefill_op()
    pack_buf = getattr(_PACK_OUT, "buf", None)
    if (
        heads == 1 and pack_buf is not None
        and pack_buf.dtype == torch.uint8
        and pack_buf.shape == (q.size(0), 2112)
        and pack_buf.is_contiguous()
        and pack_buf.device == q.device
    ):
        _PACK_OUT.buf = None
        nvfp4_sparse_prefill(
            q, packed, top, table, ids, positions, 1, scale, q,
            pack_out=pack_buf, compute_dtype="fp16", lazy_rescale=True,
        )
        return pack_buf
    out=torch.empty_like(q)
    nvfp4_sparse_prefill(q,packed,top,table,ids,positions,heads,scale,out,compute_dtype="fp16",lazy_rescale=True)
    return out



def pages(k, v):
    """Validate all four slab views. Return metadata over the original storage."""
    first = k.payload
    n = first.shape[0]
    if not first.is_cuda or n < 1 or first.data_ptr() % 16:
        raise ValueError("Invalid page base")
    heads = first.shape[1]
    row = ROW * heads
    expected = ((k.payload, 0, 64), (k.scales, 8192 * heads, 8),
                (v.payload, 9216 * heads, 64), (v.scales, 17408 * heads, 8))
    for t, offset, dim in expected:
        if (t.dtype != torch.uint8 or t.device != first.device or
                t.shape != (n, heads, 128, dim) or t.stride(0) != row or
                (heads > 1 and t.stride(1) != dim * 128) or
                t.stride(2) != dim or t.stride(3) != 1 or
                t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr() or
                t.data_ptr() != first.data_ptr() + offset):
            raise ValueError("Expected contiguous SGLang NVFP4 cache components")
    return first.as_strided((n, 2 * heads, 128, 72), (row, 9216, 72, 1))



_AKR_SCRATCH: dict = {}


def _get_scratch(count: int, device: torch.device) -> torch.Tensor:
    buf = _AKR_SCRATCH.get(device)
    if buf is None or buf.shape[0] < count:
        # One unit is a single head in one 128-token page (18,432 bytes).
        cap = max(count, 2048)
        buf = torch.empty((cap, 2, 128, 72), device=device, dtype=torch.uint8)
        _AKR_SCRATCH[device] = buf
    return buf[:count]


def forward(q, k, v, top, slots, which, seq, meta, scale):
    heads = k.num_heads
    if heads == 4:
        # Preserve the per-head Gluon fallback on other layouts and images.
        op, _ = find_op(_OP)
        supports = getattr(op, "supports_nvfp4_sparse_prefill", None)
        if (
            supports is None
            or not supports(q.shape[1], heads, q.shape[2], top.shape[-1], 128)
            or slots.ndim != 2
            or slots.stride(1) != 1
            or slots.device != q.device
            or slots.dtype not in (torch.int32, torch.int64)
            or seq.numel() == 0
            or which.numel() != seq.numel()
            or meta[-1] <= 0
            or meta[-1] % 2
            or any(
                t.dtype not in (torch.int32, torch.int64)
                or t.device != q.device
                or not t.is_contiguous()
                for t in (seq, which, meta[3], meta[4])
            )
        ):
            return None
    try:
        slab = pages(k, v).view(-1, ROW * heads)
    except ValueError:
        # Separate payload/scale planes require the strided gather for any TP.
        return None
    count = meta[-1] // 2
    packed = _get_scratch(count * heads, q.device).view(count, 2 * heads, 128, 72)
    table = make_table(meta[2], count)
    return apply(q, slab, slots, which, seq, top, meta, packed, table, scale)
