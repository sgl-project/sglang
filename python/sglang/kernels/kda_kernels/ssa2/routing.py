# SPDX-License-Identifier: Apache-2.0
"""Ritz Q/K ordering and 4x4 subblock routing for BF16 MAGI-2 GQA."""

from functools import lru_cache
from threading import local

import torch
import triton
import triton.language as tl

from .eigh import BatchedEigh
from .layout import check_qkv


@triton.jit
def _moments(X, M, n, S: tl.constexpr, QUERY: tl.constexpr):
    # One stratified sample per interval. Cycle through all heads in a GQA group.
    g = tl.program_id(1)
    r = tl.program_id(0) // 4 * 32 + tl.arange(0, 32)
    c = tl.program_id(0) % 4 * 32 + tl.arange(0, 32)
    a = tl.zeros((32, 32), tl.float32)
    for j in range(0, 2048, 64):
        i = j + tl.arange(0, 64)
        t = (i.to(tl.int64) * n + n // 2) // 2048
        h = g * 8 + (i % 8) if QUERY else g
        p = X + t * S + h * 128
        x = tl.load(p[:, None] + r[None, :])
        y = tl.load(p[:, None] + c[None, :])
        a = tl.dot(tl.trans(x), y, a)
    tl.store(M + g * 16384 + r[:, None] * 128 + c[None, :], a * (1.0 / 2048))


@triton.jit
def _orth(U, V, A, B):
    # Pivoted modified Gram-Schmidt in the pooled query metric, V = Mq U.
    g = tl.program_id(0)
    r = tl.arange(0, 128)
    c = tl.arange(0, 8)
    off = g * 1024 + r[:, None] * 8 + c[None, :]
    u = tl.load(U + off)
    v = tl.load(V + off)
    for j in tl.range(0, 8, loop_unroll_factor=1):
        norm = tl.sum(u * v, 0)
        pivot = tl.argmax(norm, axis=0)
        m = c == pivot
        best = tl.max(norm, 0)
        # A constant or very short input can exhaust the subspace early.
        inv = tl.where(best > 1.0e-14, tl.rsqrt(tl.maximum(best, 1.0e-14)), 0.0)
        x = tl.sum(tl.where(m[None, :], u, 0.0), 1) * inv
        y = tl.sum(tl.where(m[None, :], v, 0.0), 1) * inv
        tl.store(A + g * 1024 + r * 8 + j, x)
        tl.store(B + g * 1024 + r * 8 + j, y)
        z = tl.sum(x[:, None] * v, 0)
        u = tl.where(m[None, :], 0.0, u - x[:, None] * z[None, :])
        v = tl.where(m[None, :], 0.0, v - y[:, None] * z[None, :])


@lru_cache(maxsize=32)
def _seed(device):
    # Warm once per device. The initial synchronous copy completes before reuse.
    generator = torch.Generator(device="cpu").manual_seed(0)
    return torch.randn(
        (128, 8), generator=generator, device="cpu", dtype=torch.float32
    ).to(device)


_solvers = local()


def _solver(device):
    # cuSOLVER handles have mutable stream state. Keep each on one CPU thread.
    devices = _solvers.__dict__.setdefault("devices", {})
    if device not in devices:
        solver = BatchedEigh()
        devices[device] = solver if solver.available() else None
    return devices[device]


def _rotation(gram):
    # Keep the solve and its status on the device in both eager and graph mode.
    solver = _solver(gram.device)
    h = gram.shape[0]
    size = None if solver is None else solver.workspace_bytes(h, gram.data_ptr())
    if size is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Ritz graph capture requires SGLang BatchedEigh and device-only cuSOLVER"
            )
        return torch.linalg.eigh((gram + gram.mT) * 0.5).eigenvectors.flip(-1)
    a = (gram + gram.mT) * 0.5
    values = gram.new_empty((h, 8))
    info = gram.new_empty((h,), dtype=torch.int32)
    work = gram.new_empty((size,), dtype=torch.uint8)
    solver.set_stream(torch.cuda.current_stream().cuda_stream)
    solver.solve(
        h, a.data_ptr(), values.data_ptr(), info.data_ptr(), work.data_ptr(), size
    )
    # Symmetry makes the row-major input a legal column-major matrix. The
    # output eigenvectors are columns of its transpose, in ascending order.
    return a.mT.flip(-1).contiguous()


def _fit(q, k, n):
    groups = k.shape[1]
    mq = q.new_empty((groups, 128, 128), dtype=torch.float32)
    mk = torch.empty_like(mq)
    for x, m, query in ((q, mq, True), (k, mk, False)):
        _moments[(16, groups)](x, m, n, x.stride(0), query, num_warps=2)
    seed = _seed(q.device)
    v = torch.bmm(mq, seed.expand(groups, -1, -1))
    for _ in range(2):
        u = torch.bmm(mk, v)
        w = torch.bmm(mq, u)
        a, v = torch.empty_like(u), torch.empty_like(w)
        _orth[(groups,)](u, w, a, v, num_warps=1)

    # Rebuild Mq U before the final 8x8 Rayleigh-Ritz rotation.
    v = torch.bmm(mq, a)
    gram = torch.bmm(v.transpose(1, 2), torch.bmm(mk, v))
    rot = _rotation(gram)
    a, v = torch.bmm(a, rot), torch.bmm(v, rot)
    pivot = a.gather(1, a.abs().argmax(dim=1, keepdim=True))
    sign = torch.where(pivot < 0, -1.0, 1.0)
    return (a * sign).bfloat16(), (v * sign).bfloat16()


@triton.jit
def _project(X, Axes, P, n, S: tl.constexpr, GROUP: tl.constexpr, WIDE: tl.constexpr):
    i, h = tl.program_id(0), tl.program_id(1)
    t = i * 128 + tl.arange(0, 128)
    if WIDE:
        t = t.to(tl.int64)
        h = h.to(tl.int64)
    d = tl.arange(0, 128)
    e = tl.arange(0, 16)
    x = tl.load(X + (t * S + h * 128)[:, None] + d[None, :], t[:, None] < n, 0.0)
    b = tl.load(Axes + (h // GROUP) * 1024 + d[:, None] * 8 + (e % 8)[None, :])
    z = tl.dot(x, b)
    tl.store(
        P + (h * 8 + e[None, :]) * n + t[:, None],
        z,
        (e[None, :] < 8) & (t[:, None] < n),
    )


@triton.jit
def _stats(P, Stats, n, step, ns: tl.constexpr):
    # Keep the same constant FP32 denominator as the reference normalization.
    g = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, 4096)
    x = tl.load(P + g * n + i * step, i < ns, 0.0).to(tl.float32)
    mean = tl.sum(x, 0) / ns
    delta = tl.where(i < ns, x - mean, 0.0)
    var = tl.sum(delta * delta, 0) / ns
    tl.store(Stats + g * 2, mean)
    tl.store(Stats + g * 2 + 1, tl.rsqrt(tl.maximum(var, 1.0e-8)))


@triton.jit
def _rank(P, Order, Stats, n):
    # Use 22 high Morton bits and nine original-position bits. Padded tokens
    # sort last, even when a real token has the maximum Morton code.
    w, h = tl.program_id(0), tl.program_id(1).to(tl.int64)
    i = tl.arange(0, 512)
    t = w * 512 + i
    valid = t < n
    code = tl.zeros((512,), tl.int32)
    for a in tl.static_range(8):
        x = tl.load(P + (h * 8 + a) * n + t, valid, 0.0).to(tl.float32)
        mean = tl.load(Stats + (h * 8 + a) * 2)
        rs = tl.load(Stats + (h * 8 + a) * 2 + 1)
        z = (x - mean) * rs
        digit = tl.minimum(tl.maximum(z * (8.0 / 6.0) + 4.0, 0.0), 7.0).to(tl.int32)
        spread = (digit & 1) | ((digit & 2) << 7) | ((digit & 4) << 14)
        code = code | (spread << (7 - a))
    key = tl.where(valid, code >> 2, 0x3FFFFF)
    orig = tl.sort((key << 9) | i, dim=0) & 511
    tl.store(Order + h * n + t, w * 512 + orig, valid)


@triton.jit
def _gather(
    X,
    V,
    Order,
    Out,
    VO,
    n,
    total,
    S: tl.constexpr,
    VS: tl.constexpr,
    H: tl.constexpr,
    WIDE: tl.constexpr,
):
    row, h = tl.program_id(0), tl.program_id(1)
    t = row * 32 + tl.arange(0, 32)
    pos = tl.load(Order + h.to(tl.int64) * n + t, t < n, 0)
    pos = tl.where(t < n, pos, t)
    if WIDE:
        t = t.to(tl.int64)
        pos = pos.to(tl.int64)
    off = h * 128 + tl.arange(0, 128)
    dst = t[:, None] * (H * 128) + off[None, :]
    mask = t[:, None] < total
    x = tl.load(X + pos[:, None] * S + off[None, :], mask, 0.0)
    tl.store(Out + dst, x, mask)
    if V is not None:
        v = tl.load(V + pos[:, None] * VS + off[None, :], mask, 0.0)
        tl.store(VO + dst, v, mask)


def _apply(x, v, axes, n):
    total, h, _ = x.shape
    vs = v.stride(0) if v is not None else 0
    wide = total * max(x.stride(0), vs) >= 2**31
    p = x.new_empty((h, 8, n))
    _project[(triton.cdiv(n, 128), h)](
        x, axes, p, n, x.stride(0), 8 if v is None else 1, wide, num_warps=4
    )
    step = triton.cdiv(n, 4096)
    stats = x.new_empty((h, 8, 2), dtype=torch.float32)
    _stats[(h * 8,)](p, stats, n, step, triton.cdiv(n, step), num_warps=4)
    order = x.new_empty((h, n), dtype=torch.int32)
    _rank[(triton.cdiv(n, 512), h)](p, order, stats, n, num_warps=4)
    del p, stats
    out = x.new_empty(x.shape)
    vo = v.new_empty(v.shape) if v is not None else None
    _gather[(triton.cdiv(total, 32), h)](
        x, v, order, out, vo, n, total, x.stride(0), vs, h, wide, num_warps=4
    )
    return out, vo, order


@torch.no_grad()
def reorder(q, k, v, n_video):
    """Return sorted NHD Q/K/V including the unchanged suffix, and video Q order.

    order[h, i] is the original token position for sorted query i in head h.
    Each KV head has its own permutation shared between K and V.
    """
    if v is None:
        raise ValueError("reorder requires a value tensor")
    check_qkv(q, k, n_video, v)
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        qa, ka = _fit(q, k, n_video)
        ks, vs, _ = _apply(k, v, ka, n_video)
        qs, _, order = _apply(q, None, qa, n_video)
        return qs, ks, vs, order


@triton.jit
def _pool32(
    X,
    Means,
    n,
    nb,
    S: tl.constexpr,
    QUERY: tl.constexpr,
    ALIGNED: tl.constexpr,
    WIDE: tl.constexpr,
):
    j, h = tl.program_id(0), tl.program_id(1)
    # Duplicate the final two subblocks for a half parent, exactly as mean128.
    src = tl.minimum(j, n // 64 - 1) if ALIGNED else j
    t = src * 64 + tl.arange(0, 64)
    if WIDE:
        t = t.to(tl.int64)
        h = h.to(tl.int64)
    d = tl.arange(0, 128)
    p = X + (t * S + h * 128)[:, None] + d[None, :]
    if ALIGNED:
        x = tl.load(p)
    else:
        x = tl.load(p, t[:, None] < n, 0.0)
    val = tl.sum(tl.reshape(x.to(tl.float32), (2, 32, 128)), axis=1)
    sub = j * 2 + tl.arange(0, 2)
    if ALIGNED:
        val *= 1.0 / 32.0
    else:
        count = tl.minimum(32, tl.maximum(1, n - sub * 32))
        val = val / count[:, None]
    if QUERY:
        val *= 0.12751743082459868  # log2(e) / sqrt(128), before BF16 rounding
    tl.store(Means + (h * nb * 4 + sub[:, None]) * 128 + d[None, :], val)


def _pool(x, n, nb, query):
    means = x.new_empty((x.shape[1], nb * 4, 128))
    _pool32[(2 * nb, x.shape[1])](
        x,
        means,
        n,
        nb,
        x.stride(0),
        query,
        n % 64 == 0,
        len(x) * x.stride(0) >= 2**31,
        num_warps=2,
    )
    return means


@triton.jit
def _log_weights(sub, n):
    # Only unaligned tails need a correction. Give each nonempty subblock its
    # fraction of the parent mass, normalized so the four weights sum to four.
    count = tl.maximum(0, tl.minimum(32, n - sub * 32))
    parent = tl.minimum(128, n - sub // 4 * 128)
    # Avoid an all-minus-infinity reduction on wholly padded parents.
    return tl.where(parent > 0, tl.log2((count * 4.0) / tl.maximum(1, parent)), 0.0)


@triton.jit
def _scores(
    Q,
    K,
    S,
    n,
    nb,
    start,
    rows,
    pitch,
    chunk,
    ALIGNED: tl.constexpr,
    M: tl.constexpr,
    PANELS: tl.constexpr,
):
    # Q and K here are head-major BF16 subblock means. Keep a single K tile
    # resident over the Q panels. Do both logsumexp reductions in registers.
    pm, pn, h = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    col = pn * 128 + tl.arange(0, 128)
    d = tl.arange(0, 128)
    b = tl.load(
        K + ((h // 8) * (4 * nb) + col[:, None]) * 128 + d[None, :],
        col[:, None] < 4 * nb,
        0.0,
    )
    bt = tl.trans(b)
    for panel in tl.range(0, PANELS, num_stages=2):
        base = (pm * PANELS + panel) * M
        row = start * 4 + base + tl.arange(0, M)
        a = tl.load(
            Q + (h * (4 * nb) + row[:, None]) * 128 + d[None, :],
            row[:, None] < 4 * nb,
            0.0,
        )
        z = tl.dot(a, bt)
        if not ALIGNED:
            z += _log_weights(col, n)[None, :]
        # Preserve the SM103 4x4 reduction tree, including the order of adds.
        k0, k1 = tl.split(tl.reshape(z, (M // 4, 4, 32, 2, 2)))
        c0, c2 = tl.split(k0)
        c1, c3 = tl.split(k1)
        m1 = tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3))
        sq = m1 + tl.log2(
            (tl.exp2(c0 - m1) + tl.exp2(c2 - m1))
            + (tl.exp2(c1 - m1) + tl.exp2(c3 - m1))
        )
        if not ALIGNED:
            sq += tl.reshape(_log_weights(row, n), (M // 4, 4, 1))
        sq4 = tl.reshape(tl.trans(sq, 0, 2, 1), (M // 4, 32, 2, 2))
        q0, q1 = tl.split(sq4)
        s0, s2 = tl.split(q0)
        s1, s3 = tl.split(q1)
        m2 = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
        fs = ((tl.exp2(s0 - m2) + tl.exp2(s1 - m2)) + tl.exp2(s2 - m2)) + tl.exp2(
            s3 - m2
        )
        out = (m2 + tl.log2(fs)) * 0.6931471805599453
        rm = base // 4 + tl.arange(0, M // 4)
        rn = pn * 32 + tl.arange(0, 32)
        tl.store(
            S + (h * chunk + rm[:, None]) * pitch + rn[None, :], out, rm[:, None] < rows
        )


@triton.jit(do_not_specialize=["keep"])
def _select(S, Ids, keep, nb, start, pitch, chunk, BLOCK: tl.constexpr):
    row, h = tl.program_id(0), tl.program_id(1).to(tl.int64)
    idx = tl.arange(0, BLOCK)
    valid = idx < nb
    s = tl.load(S + (h * chunk + row) * pitch + idx, valid, -float("inf"))
    if BLOCK <= 256:
        ordered = tl.sort(s, dim=0)
        cutoff = tl.sum(tl.where(idx == BLOCK - keep, ordered, 0.0))
        gt = (s > cutoff) & valid
        eq = (s == cutoff) & valid
    else:
        # Float flip makes unsigned byte order agree with FP32 score order.
        bits = s.to(tl.int32, bitcast=True)
        key = (bits ^ ((bits >> 31) | (-2147483648))).to(tl.uint32, bitcast=True)
        prefix = tl.zeros((), tl.uint32)
        active = valid
        need = keep
        bins = tl.arange(0, 256)
        done = tl.zeros((), tl.int1)
        for shift in tl.static_range(24, -1, -8):
            if not done:
                digit = ((key >> shift) & 255).to(tl.int32)
                # Inactive lanes in bin zero cannot change any count above
                # the wanted digit. This also works without histogram(mask=).
                hist = tl.histogram(tl.where(active, digit, 0), 256)
                ge = tl.cumsum(hist, axis=0, reverse=True)
                chosen = tl.max(tl.where(ge >= need, bins, -1), axis=0)
                need -= tl.sum(tl.where(bins > chosen, hist, 0), axis=0)
                count = tl.sum(tl.where(bins == chosen, hist, 0), axis=0)
                active &= digit == chosen
                prefix |= chosen.to(tl.uint32) << shift
                done = count == need
        gt = (key > prefix) & valid
        eq = (key == prefix) & valid

    # One exclusive scan counts both strict winners and ties. Rows of at most
    # 8192 elements fit two signed 16-bit counters. Emit winners in K order.
    room = keep - tl.sum(tl.where(gt, 1, 0))
    packed = tl.where(gt, 1, 0) + tl.where(eq, 65536, 0)
    before = tl.cumsum(packed, 0) - packed
    rank = before >> 16
    pos = (before & 65535) + tl.minimum(rank, room)
    selected = gt | (eq & (rank < room))
    tl.store(Ids + (h * nb + start + row) * keep + pos, idx, selected)


_SCORE_BYTES = 256 << 20


def _route(qm, km, n, nb, keep):
    h = qm.shape[0]
    # SM120 has a smaller shared-memory budget. Use one 64x128 panel there.
    small_tile = torch.cuda.get_device_capability(qm.device)[0] >= 12 or nb <= 64
    m, panels, warps = (64, 1, 4) if small_tile else (128, 4, 8)
    tile = m * panels // 4
    pitch = triton.cdiv(nb, 32) * 32
    width = max(32, triton.next_power_of_2(nb))
    # Each chunk scores whole K rows. No approximation or top-k merge across
    # chunks. The wide-row fallback also needs room for PyTorch sort indices.
    budget = _SCORE_BYTES if width <= 8192 else _SCORE_BYTES // 4
    chunk = min(nb, max(1, budget // (4 * h * pitch * tile)) * tile)
    scores = qm.new_empty((h, chunk, pitch), dtype=torch.float32)
    ids = qm.new_empty((h, nb, keep), dtype=torch.int32)
    for start in range(0, nb, chunk):
        rows = min(nb - start, chunk)
        _scores[(triton.cdiv(rows, tile), pitch // 32, h)](
            qm,
            km,
            scores,
            n,
            nb,
            start,
            rows,
            pitch,
            chunk,
            n % 64 == 0,
            m,
            panels,
            num_warps=warps,
            num_stages=1 if small_tile else 4,
        )
        if width <= 8192:
            _select[(rows, h)](
                scores,
                ids,
                keep,
                nb,
                start,
                pitch,
                chunk,
                width,
                num_warps=1 if width <= 256 else (4 if width <= 2048 else 8),
            )
        else:
            order = scores[:, :rows, :nb].argsort(dim=-1, descending=True, stable=True)
            ids[:, start : start + rows].copy_(order[..., :keep].sort(dim=-1).values)
            del order
    return ids


@torch.no_grad()
def select128(qs, ks, n_video, keep):
    """Return ascending int32 K128 IDs [H, ceil(n_video/128), keep].

    Pass (ceil(n_video/128) + 9) // 10 for 90% sparsity. Ties prefer lower IDs.
    """
    h = check_qkv(qs, ks, n_video)
    nb = triton.cdiv(n_video, 128)
    if type(keep) is not int or not 0 <= keep <= nb:
        raise ValueError("keep must be in [0, ceil(n_video/128)]")
    with torch.cuda.device(qs.device), torch.autocast("cuda", enabled=False):
        if keep == 0 or keep == nb:
            indices = torch.arange(keep, dtype=torch.int32, device=qs.device)
            return indices.expand(h, nb, keep).contiguous()
        qm = _pool(qs, n_video, nb, True)
        km = _pool(ks, n_video, nb, False)
        return _route(qm, km, n_video, nb, keep)
