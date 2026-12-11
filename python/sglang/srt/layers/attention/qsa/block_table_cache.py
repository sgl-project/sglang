"""SGLANG_Q38_QSA_BLOCK_TABLE_CACHE: L44 btable: one Triton launch for the TRT verify block table built in pool_union_ws_sm103._trt_verify_tables / _trt_verify.

table[r, c] = req_to_token[row_requests[r * width], c * page] // page  (int32, [rows // width, ncols], same as torch)
ridx[i]     = i // width                                                (int32, [rows // width * width])
Floor division by a power-of-two page is an arithmetic shift, so negative slots match torch's floor_divide too.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _btable_kernel(r2t, r2t_stride, row_req, rr_stride, table, ridx, ncols, width, nridx,
                   PAGE: tl.constexpr, SHIFT: tl.constexpr, BLOCK: tl.constexpr, WP2: tl.constexpr):
    r = tl.program_id(0)
    cb = tl.program_id(1)
    req = tl.load(row_req + r * width * rr_stride).to(tl.int64)
    offs = cb * BLOCK + tl.arange(0, BLOCK)
    m = offs < ncols
    v = tl.load(r2t + req * r2t_stride + offs.to(tl.int64) * PAGE, mask=m, other=0)
    tl.store(table + r * ncols + offs, v >> SHIFT, mask=m)
    if (cb == 0) & (r < nridx):
        j = tl.arange(0, WP2)
        tl.store(ridx + r * width + j, tl.zeros([WP2], tl.int32) + r, mask=j < width)


def btable(req_to_token, row_requests, rows, width, page=64, max_tokens=262016, block=512, out=None):
    assert req_to_token.dtype == torch.int32 and req_to_token.stride(1) == 1
    assert page & (page - 1) == 0
    n = triton.cdiv(row_requests.shape[0], width)  # rows of row_requests[::width]
    nr = rows // width
    ncols = triton.cdiv(min(req_to_token.shape[1], max_tokens), page)
    if out is None:
        table = torch.empty(n, ncols, dtype=torch.int32, device=req_to_token.device)
        ridx = torch.empty(nr * width, dtype=torch.int32, device=req_to_token.device)
    else:
        table, ridx = out
    _btable_kernel[(n, triton.cdiv(ncols, block))](
        req_to_token, req_to_token.stride(0), row_requests, row_requests.stride(0), table, ridx, ncols, width, nr,
        PAGE=page, SHIFT=page.bit_length() - 1, BLOCK=block, WP2=triton.next_power_of_2(width), num_warps=4)
    return table, ridx
