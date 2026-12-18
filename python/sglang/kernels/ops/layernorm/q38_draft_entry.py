"""Qwen3.8 MTP draft entry (SGLANG_Q38_DRAFT_ENTRY_CAT=1): the input fusion as one prep kernel plus one GEMM.

Stock: fc_embedding(gemma_norm_e(e)) broadcast over the HC streams + fc_hidden(gemma_norm_h(h) per stream), as
norm, GEMM (+ split-K reduce), norm, GEMM, add. Here the prep writes a[r*G + s] = [norm_e(e[r]) | norm_h(h[r])[s]]
and one GEMM against w_cat = [W_e | W_h] (K = 2H) yields the sum in fp32 with one bf16 rounding (stock rounds both
products and the sum): Q2, through the forward-pass gate."""
import torch
import triton
import triton.language as tl


@triton.jit
def _entry_prep_kernel(
    e_ptr, e_stride, h_ptr, h_stride, we_ptr, wh_ptr, a_ptr, eps_e, eps_h, ids_ptr,
    H: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr, IDS: tl.constexpr,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    r = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    # IDS (DRAFT1 F2): e is the embedding table and row r reads e[ids[r]] (the draft's embedding gather folded in)
    er = tl.load(ids_ptr + r).to(tl.int64) if IDS else r
    offs = tl.arange(0, BLOCK)
    acc_e = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(0, H, BLOCK):
        x = tl.load(e_ptr + er * e_stride + k + offs).to(tl.float32)
        acc_e += x * x
    acc_h = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(0, G * H, BLOCK):
        x = tl.load(h_ptr + r * h_stride + k + offs).to(tl.float32)
        acc_h += x * x
    rstd_e = tl.rsqrt(tl.sum(acc_e, axis=0) / H + eps_e)
    rstd_h = tl.rsqrt(tl.sum(acc_h, axis=0) / (G * H) + eps_h)
    out = a_ptr + (r * G + s) * (2 * H)
    for k in tl.static_range(0, H, BLOCK):
        x = tl.load(e_ptr + er * e_stride + k + offs).to(tl.float32)
        w = tl.load(we_ptr + k + offs).to(tl.float32)
        tl.store(out + k + offs, (x * rstd_e * (1.0 + w)).to(a_ptr.dtype.element_ty))
    for k in tl.static_range(0, H, BLOCK):
        x = tl.load(h_ptr + r * h_stride + s * H + k + offs).to(tl.float32)
        w = tl.load(wh_ptr + s * H + k + offs).to(tl.float32)
        tl.store(out + H + k + offs, (x * rstd_h * (1.0 + w)).to(a_ptr.dtype.element_ty))


def entry_prep(e, h, w_e, eps_e, w_h, eps_h, hc_count, pdl=True, out=None, ids=None):
    """e [R, H], h [R, G*H] (rows contiguous), Gemma norm weights w_e [H], w_h [G*H] -> a [R*G, 2H].
    ids [R] (int32/int64): e is the embedding table and row r uses e[ids[r]]."""
    rows, hidden = (ids.numel(), e.shape[1]) if ids is not None else e.shape
    assert h.shape == (rows, hc_count * hidden) and e.stride(1) == 1 and h.stride(1) == 1
    assert hidden % 512 == 0 and w_e.is_contiguous() and w_h.is_contiguous()
    a = out if out is not None else torch.empty((rows * hc_count, 2 * hidden), dtype=e.dtype, device=e.device)
    if rows:
        _entry_prep_kernel[(rows, hc_count)](
            e, e.stride(0), h, h.stride(0), w_e, w_h, a, eps_e, eps_h, ids,
            H=hidden, G=hc_count, BLOCK=512, PDL=pdl, IDS=ids is not None, num_warps=4, launch_pdl=pdl,
        )
    return a


def cat_weight(w_e, w_h):
    """[W_e | W_h]: [N, 2K] for the single GEMM."""
    return torch.cat([w_e, w_h], dim=1).contiguous()
