# SPDX-License-Identifier: Apache-2.0
"""Layer-local KVarN compute. All buffers belong to the caller."""

import torch
import triton

from sglang.srt.environ import envs

from .attention import _attention, _reduce
from .quant import _append_kv, _bind_sinks, _flush, _flush_square, _rotate, _rotate_qkv

_TRACE = envs.SGLANG_KVARN_NVTX.get()


def kvarn_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    keys: tuple,
    values: tuple,
    table: torch.Tensor,
    req: torch.Tensor,
    seq: torch.Tensor,
    starts: torch.Tensor | None,
    ext: torch.Tensor | None,
    loc: torch.Tensor,
    rotation: torch.Tensor,
    workspace: tuple,
    scale: float,
    directory,
    counts=None,
    decode_plan=None,
    candidates=None,
    verify_width=0,
    draft_step=-1,
    accepted=None,
) -> torch.Tensor:
    """FP16/BF16 causal MHA/GQA on CUDA SM80+, with 64/128-token pages.

    Inputs are token-major, possibly sliced from fused QKV. A missing ext
    denotes one decode token per request. Returned storage is borrowed until
    the next layer. Read all prefix data before replacing the private tail.
    """
    qr, kr, vr, acc, out, partial = workspace
    n = q.shape[0]
    bs = req.numel()
    nq, d = qr.shape[1:]
    h = kr.shape[1]
    g = keys[0].shape[2]
    s = keys[2].shape[0]
    vb = values[0].shape[-1] * 8 // d
    decode = ext is None and not verify_width
    if (
        d not in (64, 128, 256)
        or g not in (64, 128)
        or vb not in (2, 4)
        or nq % h
        or nq // h > 16
    ):
        raise ValueError("Unsupported KVarN geometry")
    if n > qr.shape[0] or bs > partial.shape[0] or (decode and n != bs):
        raise ValueError("KVarN batch exceeds the configured workspace")
    for x, y in ((q, qr), (k, kr), (v, vr)):
        nh = y.shape[1]
        if (
            x.dtype != out.dtype
            or x.numel() != n * nh * d
            or x.stride(-1) != 1
            or (x.ndim == 3 and x.stride(1) != d)
        ):
            raise ValueError("KVarN expects dense heads matching model dtype and size")
    if verify_width and draft_step < 0 and accepted is None:
        # Rotate straight into persistent per-layer staging for target verify.
        kr, vr = candidates
    blocks = triton.cdiv(n * nq, 16) + 2 * triton.cdiv(n * h, 16)
    column_blocks = triton.cdiv(d, 128)
    if _TRACE:
        torch.cuda.nvtx.range_push("Hadamard QKV")
    _rotate_qkv[(blocks, column_blocks)](
        q,
        k,
        v,
        rotation,
        qr,
        kr,
        vr,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        n,
        nq,
        h,
        d,
    )
    if _TRACE:
        torch.cuda.nvtx.range_pop()
    splits, warps = (decode_plan or (partial.shape[2], 4)) if decode else (1, 4)
    if splits > partial.shape[2]:
        raise ValueError("KVarN split count exceeds reserved scratch")
    block = 16 if decode else 32
    grid = (bs, h, splits) if decode else (bs, nq, triton.cdiv(n, block))
    if verify_width:
        block = 16
        width = verify_width
        grid = (bs, h, 1 if draft_step >= 0 else width)
        if draft_step >= 0:
            for dst, src in zip(candidates, (kr, vr)):
                dst[draft_step : bs * width : width].copy_(src[:bs])
            kr, vr = candidates
    else:
        _bind_sinks[(1,)](
            directory,
            table,
            req,
            seq,
            starts,
            ext,
            loc,
            table.stride(0),
            bs,
            g,
            s,
            triton.next_power_of_2(s + 1),
            decode,
        )
    _attention[grid](
        qr,
        kr,
        vr,
        *keys,
        *values,
        directory,
        table,
        req,
        seq,
        starts,
        ext,
        acc,
        partial,
        table.stride(0),
        scale,
        nq,
        h,
        g,
        d,
        s,
        vb,
        block,
        splits,
        decode,
        verify_width,
        draft_step,
        num_warps=warps,
        num_stages=1,
    )
    if splits > 1:
        _reduce[(bs * nq,)](partial, acc, d, splits)
    if not verify_width:
        commit_pages(
            kr, vr, keys, values, req, seq, starts, ext, loc, n, directory, counts
        )
    elif accepted is not None:
        offsets = torch.arange(bs, device=req.device, dtype=torch.int32) * verify_width
        commit_verified(
            kr,
            vr,
            keys,
            values,
            table,
            req,
            seq + accepted,
            offsets,
            accepted,
            loc,
            verify_width,
            directory,
            counts,
        )
    _rotate[(triton.cdiv(n * nq, 16), column_blocks)](
        acc, rotation, out, nq * d, n * nq, nq, d
    )
    return out[:n].view(n, nq * d)


def commit_pages(
    kr, vr, keys, values, req, seq, starts, ext, loc, n, directory, counts=None
):
    """Publish completed pages and the private tail for one layer."""
    bs = req.numel()
    h, d = kr.shape[1:]
    g = keys[0].shape[2]
    s = keys[2].shape[0]
    vb = values[0].shape[-1] * 8 // d
    decode = ext is None
    if _TRACE:
        torch.cuda.nvtx.range_push("eligibility/gather/Sinkhorn/quantize/pack/store")
    if d == g:
        _flush_square[(bs, 2 * h, triton.cdiv(n, g))](
            kr,
            vr,
            req,
            seq,
            starts,
            ext,
            loc,
            *keys,
            *values,
            directory,
            h,
            g,
            s,
            vb,
            decode,
            counts,
            num_warps=8,
        )
    else:
        for x, buffers, key, bits in (
            (kr, keys, True, 4),
            (vr, values, False, vb),
        ):
            payload, meta, sink, tail = buffers
            _flush[(bs, h, triton.cdiv(n, g))](
                x,
                req,
                seq,
                starts,
                ext,
                loc,
                tail,
                sink,
                directory,
                payload,
                meta,
                h,
                g,
                d,
                s,
                key,
                bits,
                decode,
                counts,
                num_warps=8,
            )
    if _TRACE:
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("publish private tail")
    _append_kv[(bs, h)](
        kr,
        vr,
        req,
        seq,
        starts,
        ext,
        loc,
        keys[3],
        values[3],
        h,
        g,
        d,
        decode,
    )
    if _TRACE:
        torch.cuda.nvtx.range_pop()


def commit_verified(
    kr,
    vr,
    keys,
    values,
    table,
    req,
    seq,
    starts,
    ext,
    loc,
    width,
    directory,
    counts=None,
):
    bs = req.numel()
    g = keys[0].shape[2]
    s = keys[2].shape[0]
    decode = False
    _bind_sinks[(1,)](
        directory,
        table,
        req,
        seq,
        starts,
        ext,
        loc,
        table.stride(0),
        bs,
        g,
        s,
        triton.next_power_of_2(s + 1),
        decode,
    )
    commit_pages(
        kr, vr, keys, values, req, seq, starts, ext, loc, width, directory, counts
    )
