# SPDX-License-Identifier: Apache-2.0
"""Selected video blocks for MAGI-2 on SM90, using Triton Sage."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_sage(
    X, X8, XS, Mean, V, V8, VS, n, rows, heads: tl.constexpr, BLOCK: tl.constexpr
):
    # Q64/K128 symmetric per-block INT8. The final K tile is zero-padded
    # in packed storage only, so the suffix cannot affect amax or P@V.
    b = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    t = b * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, 128)
    src = (t.to(tl.int64)[:, None] * heads + h) * 128 + d[None, :]
    dst = (h * rows * BLOCK + t[:, None]) * 128 + d[None, :]
    x = tl.load(X + src, t[:, None] < n, 0.0).to(tl.float32)
    if Mean is not None:
        mu = tl.load(Mean + h * 128 + d)
        x = tl.where(t[:, None] < n, x - mu[None, :], 0.0)
    scale = tl.max(tl.abs(x)) / 127.0 + 1.0e-7
    z = x / scale
    z = (z + tl.where(z >= 0.0, 0.5, -0.5)).to(tl.int8)
    tl.store(X8 + dst, z)
    tl.store(XS + h * rows + b, scale)
    if V is not None:
        # Column-major inside one K128 tile, with all 16 KiB consecutive.
        v = tl.load(V + src, t[:, None] < n, 0.0).to(tl.float32)
        vs = tl.load(VS + h * 128 + d)
        vdst = ((h * rows + b) * 128 + d[None, :]) * BLOCK + tl.arange(0, BLOCK)[
            :, None
        ]
        tl.store(V8 + vdst, (v / vs[None, :]).to(tl.float8e4nv))


@triton.jit
def _sage_online(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    Mean,
    Ids,
    Out,
    LSE,
    n,
    nb,
    keep,
    H: tl.constexpr,
    M: tl.constexpr,
    HALF: tl.constexpr,
    PV_ACC: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    group = h // 8
    q0 = row * M
    t = q0 + tl.arange(0, M)
    d = tl.arange(0, 128)
    kpos = tl.arange(0, 128)
    qbase = Q + (h * n + t[:, None]) * 128 + d[None, :]
    q = tl.load(qbase)
    qs = tl.load(QS + h * (n // 64) + q0 // 64)
    route = Ids + (h * nb + q0 // 128) * keep
    mu = tl.load(Mean + group * 128 + d)
    correction = (
        tl.sum(q.to(tl.float32) * mu[None, :], axis=1) * qs * 0.08838834764831845
    )
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 128), tl.float32)
    padded = nb * 128
    for j in tl.range(0, keep):
        block = tl.load(route + j)
        kt = block * 128 + kpos
        k = tl.load(K + (group * padded + kt[:, None]) * 128 + d[None, :])
        ks = tl.load(KS + group * nb + block)
        v = tl.load(V + ((group * nb + block) * 128 + d[None, :]) * 128 + kpos[:, None])
        # exp2 arguments use log2(e) / sqrt(128).
        score = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        score *= qs * ks * 0.12751743082459868
        if HALF:
            score = tl.where(kt[None, :] < n, score, -float("inf"))
        peak = tl.maximum(maximum, tl.max(score, axis=1))
        alpha = tl.exp2(maximum - peak)
        p = tl.exp2(score - peak[:, None])
        denom = denom * alpha + tl.sum(p, axis=1)
        # Keep P and V in E4M3. The absolute softmax denominator uses
        # the FP32 probabilities before the FP8 rounding.
        p8 = (p * 256.0).to(tl.float8e4nv)
        # A fresh FP8 MMA accumulator for every K128. Feeding the running
        # result back into SM90 FP8 WGMMA loses low bits on every tile.
        part = tl.dot(p8, v, out_dtype=tl.float32, max_num_imprecise_acc=PV_ACC)
        acc = tl.fma(acc, alpha[:, None], part)
        maximum = peak
    vs = tl.load(VS + group * 128 + d)
    y = (acc / (denom * 256.0)[:, None]) * vs[None, :]
    dst = Out + (t.to(tl.int64)[:, None] * H + h) * 128 + d[None, :]
    # K centering cancels in the normalized output, but changes the
    # relative mass of this partition against the context and focusEven.
    lse = (maximum + tl.log2(denom)) * 0.6931471805599453 + correction
    tl.store(dst, y)
    tl.store(LSE + h * n + t, lse)


@torch.inference_mode()
def _sage_selected(q, k, v, ids, n_video):
    """SGLang Sage-style INT8 QK and FP8 PV, two Q64 tiles per routed Q128."""
    n, h, g = n_video, q.shape[1], k.shape[1]
    nb, keep = ids.shape[1:]
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        if keep == 0:
            return (
                torch.zeros_like(q[:n]),
                q.new_full((h, n), -float("inf"), dtype=torch.float32),
            )
        mean = k[:n].mean(dim=0, dtype=torch.float32)
        vs = v[:n].abs().amax(dim=0).float().clamp_min_(1.0e-12).div_(2.25)
        q8 = q.new_empty((h, n, 128), dtype=torch.int8)
        k8 = k.new_empty((g, nb * 128, 128), dtype=torch.int8)
        v8 = v.new_empty((g, nb, 128, 128), dtype=torch.float8_e4m3fn)
        qs = q.new_empty((h, n // 64), dtype=torch.float32)
        ks = k.new_empty((g, nb), dtype=torch.float32)
        _pack_sage[(n // 64, h)](
            q, q8, qs, None, None, None, None, n, n // 64, h, 64, num_warps=4
        )
        _pack_sage[(nb, g)](k, k8, ks, mean, v, v8, vs, n, nb, g, 128, num_warps=8)
        y = torch.empty_like(q[:n])
        lse = q.new_empty((h, n), dtype=torch.float32)
        _sage_online[(n // 64, h)](
            q8,
            k8,
            v8,
            qs,
            ks,
            vs,
            mean,
            ids,
            y,
            lse,
            n,
            nb,
            keep,
            h,
            64,
            n % 128 != 0,
            128,
            num_stages=2,
            num_warps=4,
        )
        return y, lse
