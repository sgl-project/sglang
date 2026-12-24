# SPDX-License-Identifier: Apache-2.0
"""PyTorch oracle for the windowed SSA2 planner."""

import math

import torch


def _mm32(a, b):
    if a.is_cuda and a.dtype == torch.bfloat16:
        return torch.bmm(a, b, out_dtype=torch.float32)
    return torch.bmm(a.float(), b.float())


def _ritz(samples, basis):
    # Uncentered second moments of up to 1024 regularly spaced raw tokens.
    m = _mm32(samples.transpose(1, 2), samples) * (1.0 / samples.shape[1])
    mq, mk = m.chunk(2, 0)
    u = basis.expand(mq.shape[0], -1, -1)
    eye = torch.eye(8, device=m.device, dtype=torch.float32)
    for _ in range(2):
        z = mk @ (mq @ u)
        length = z.norm(dim=1, keepdim=True)
        u = torch.where(length > 1e-12, z / length.clamp_min(1e-12), basis)
        gram = u.transpose(1, 2) @ (mq @ u)
        gram = (gram + gram.transpose(1, 2)) * 0.5
        ridge = (gram.diagonal(dim1=-2, dim2=-1).mean(-1) * 1e-4).clamp_min(1e-8)
        L = torch.linalg.cholesky_ex(gram + ridge[:, None, None] * eye).L
        u = torch.linalg.solve_triangular(L, u.transpose(1, 2), upper=False).transpose(
            1, 2
        )
    v = mq @ u
    gram = v.transpose(1, 2) @ (mk @ v)
    # Sort the Ritz vectors and fix their signs before discrete binning.
    rot = torch.linalg.eigh(0.5 * (gram + gram.transpose(1, 2))).eigenvectors.flip(-1)
    u, v = u @ rot, v @ rot
    pivot = u.gather(1, u.abs().argmax(dim=1, keepdim=True))
    sign = torch.where(pivot < 0, -1.0, 1.0)
    return torch.cat((u * sign, v * sign), 0).bfloat16()


def _morton(centers, axes):
    p = (centers @ axes).float()
    stride = (p.shape[1] + 4095) // 4096
    var, mean = torch.var_mean(p[:, ::stride], dim=1, correction=0, keepdim=True)
    z = (p - mean) * torch.rsqrt(var.clamp_min(1.0e-8))
    digits = (z * (8.0 / 6.0) + 4.0).clamp(0, 7).to(torch.int32)
    lane = torch.arange(7, -1, -1, device=p.device, dtype=torch.int32)
    code = torch.zeros_like(digits[..., 0])
    for bit in range(3):
        code |= (((digits >> bit) & 1) << (8 * bit + lane)).sum(-1, dtype=torch.int32)
    n = code.shape[1]
    pad = (-n) % 512
    bins = torch.nn.functional.pad(code, (0, pad), value=1 << 24).reshape(
        code.shape[0], -1, 512
    )
    ids = bins.argsort(dim=-1, stable=True)
    ids = ids + torch.arange(0, n, 512, device=code.device)[None, :, None]
    return ids.flatten(1)[:, :n]


def _scores(qp, km):
    h, c = qp.shape[:2]
    scores = torch.empty((h, c // 4, c // 4), device=qp.device, dtype=torch.float32)
    # Bounded FP32 scratch for long sequences.
    for i in range(0, c, 512):
        a = _mm32(qp[:, i : i + 512].contiguous(), km.transpose(1, 2))
        r = a.shape[1]
        a = a.view(h, r // 4, 4, c // 4, 4)
        for dim in (4, 2):
            m = a.amax(dim)
            a = m + torch.log2(torch.exp2(a - m.unsqueeze(dim)).sum(dim))
        scores[:, i // 4 : (i + r) // 4] = a * math.log(2.0)
    return scores


def sample_ids(c, per_frame, h, device):
    # F selects one intact original K16 group per stratum, before any sort.
    start = torch.arange(0, c, 16, device=device)[None, :]
    head = torch.arange(h, device=device)[:, None]
    rot = (5 * (start // per_frame) + 3 * ((start % per_frame) // 16) + 7 * head) % 16
    side = rot // 8
    return start + (side * 8 + (rot + side * 3) % 8) % (c - start).clamp_max(16)


def _correction(sq, km, vm, mask, kk, kv):
    h, n, d = sq.shape
    nb = n // 64
    missed = torch.empty_like(sq)
    lse = torch.empty((h, n), dtype=torch.float32, device=sq.device)
    # Chunk the query tensor. Never construct the full N x N/64 matrix.
    for start in range(0, n, 4096):
        q = sq[:, start : start + 4096].contiguous()
        r = q.shape[1]
        m = torch.full((h, r), -1.0e20, device=sq.device, dtype=torch.float32)
        denom = torch.zeros_like(m)
        acc = torch.zeros_like(q, dtype=torch.float32)
        for j in range(0, nb, 64):
            selected = mask[
                :, start // 64 : (start + r) // 64, j : j + 64
            ].repeat_interleave(64, 1)
            z = _mm32(q, km[:, j : j + 64].transpose(1, 2)) * (
                d**-0.5 * math.log2(math.e)
            )
            z.masked_fill_(selected, -torch.inf)
            peak = torch.maximum(m, z.amax(-1))
            p = torch.exp2(z - peak[..., None])
            rescale = torch.exp2(m - peak)
            denom = denom * rescale + p.sum(-1)
            acc = acc * rescale[..., None] + _mm32(p.bfloat16(), vm[:, j : j + 64])
            m = peak
        out = acc / denom[..., None]
        weight = (m + torch.log2(denom * 64.0)) * math.log(2.0)
        variance = (_mm32(q, kk) * q.float()).sum(-1) / d
        weight += 0.5 * variance.clamp(0.0, 6.0)
        out += _mm32(q, kv) * (d**-0.5)
        missed[:, start : start + r] = out.bfloat16()
        lse[:, start : start + r] = weight
    return missed, lse


def _select(scores, iq, ik, frame, keep):
    h, n = iq.shape
    parent = torch.arange(n, device=ik.device).expand_as(ik) // 64
    inv = torch.empty_like(ik).scatter_(1, ik, parent)
    anchors = iq[:, 8::16]
    for off in (-frame, 0, frame):
        j = anchors + off
        col = inv.gather(1, torch.where((j >= 0) & (j < n), j, anchors))
        scores.scatter_(2, col.reshape(h, -1, 4), torch.inf)
    ids = scores.argsort(dim=2, descending=True, stable=True)[:, :, :keep]
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(2, ids, True)
    return ids.sort(dim=2).values.int(), mask, inv


def _run(qkv, keep, iq, ik):
    t, y, x, h = qkv.shape[:4]
    n = t * y * x
    assert (y * x) % 16 == n % 64 == 0 and 12 <= keep < n // 64
    q, k, v = qkv.reshape(n, h, 3, 128).permute(2, 1, 0, 3).unbind(0)

    def gather(a, i):
        return a.gather(1, i[..., None].expand(-1, -1, 128))

    sq, sk, sv = gather(q, iq), gather(k, ik), gather(v, ik)
    qp = (
        sq.view(h, -1, 16, 128).float().mean(2) * (128**-0.5 * math.log2(math.e))
    ).bfloat16()
    kp = sk.view(h, -1, 16, 128).float().mean(2).bfloat16()
    ids, mask, parent = _select(_scores(qp, kp), iq, ik, y * x, keep)
    km, vm = [a.view(h, -1, 64, 128).float().mean(2) for a in (sk, sv)]
    groups = sample_ids(n // 16, y * x // 16, h, qkv.device)
    # A sampled original K16 may map to 16 different sorted parents.
    physical = (groups[:, :, None] * 16 + torch.arange(16, device=qkv.device)).flatten(
        1
    )
    p = parent.gather(1, physical)
    dk = (gather(k, physical).float() - gather(km, p)).bfloat16()
    dv = (gather(v, physical).float() - gather(vm, p)).bfloat16()
    norm = 1.0 / physical.shape[1]
    kk = (dk.transpose(1, 2) @ dk) * norm
    kv = (dk.transpose(1, 2) @ dv) * norm
    tail, lse = _correction(sq, km.bfloat16(), vm.bfloat16(), mask, kk, kv)
    return sq, sk, sv, iq.int(), ik.int(), ids, tail, lse


def ssa2_reference(qkv, keep):
    """Independently compute the eight preprocessing results from packed QKV."""
    basis = torch.randn(
        128,
        8,
        generator=torch.Generator(device="cpu").manual_seed(0),
        device="cpu",
        dtype=torch.float32,
    )
    basis = (basis / basis.norm(dim=0, keepdim=True)).to(qkv.device)
    t, y, x, h = qkv.shape[:4]
    n = t * y * x
    q, k, v = qkv.view(n, h, 3, 128).permute(2, 1, 0, 3).unbind(0)
    step = (n + 1023) // 1024
    axes = _ritz(torch.cat([q[:, ::step], k[:, ::step]], 0).contiguous(), basis)
    iq, ik = _morton(torch.cat([q, k], 0), axes).chunk(2, 0)
    return _run(qkv, keep, iq, ik)
