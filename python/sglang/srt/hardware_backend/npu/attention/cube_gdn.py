"""Ascend Cube GDN verification for four-token chains and deferred state commit.

For each normalized key k and decay d = exp(g), the recurrence is
    u = sigmoid(beta) * (v - d * S @ k)
    S = d * S + u @ k.T
The four outputs only need projections of S onto the next keys and queries.
Compute the initial projections and pairwise inner products on Cube, then
apply each rank-one update to the projections on Vector. Only commit needs
to materialize a full state, once the accepted prefix length is known.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["nk", "nv", "pitch"])
def pack(
    X,
    P,
    nk,
    nv,
    pitch,
    ROWS: tl.constexpr,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    p = tl.program_id(0)
    i = tl.arange(0, ROWS)
    j = tl.arange(0, K)
    row = (p // nk * T + i % T) * (2 * nk * K + nv * V) + (
        p % nk + tl.where(i < T, nk, 0)
    ) * K
    x = tl.load(X + row[:, None] + j[None, :]).to(tl.float32)
    norm = tl.rsqrt(tl.sum(x * x, 1) + 1e-6)
    tl.store(P + p * pitch + i[:, None] * K + j[None, :], x * norm[:, None])


@triton.jit(do_not_specialize=["pitch"])
def gram(P, A, pitch, K: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, 16)
    j = tl.arange(0, K)
    x = tl.load(P + p * pitch + i[:, None] * K + j[None, :])
    tl.store(A + p * 256 + i[:, None] * 16 + i[None, :], tl.dot(x, tl.trans(x)))


@triton.jit(do_not_specialize=["nv", "ratio", "pitch"])
def project(
    S, Ids, P, Z, nv, ratio, pitch, K: tl.constexpr, V: tl.constexpr, ROWS: tl.constexpr
):
    p = tl.program_id(0)
    slot = tl.maximum(tl.load(Ids + p // nv), 0).to(tl.int64)
    i = tl.arange(0, V)
    j = tl.arange(0, K)
    t = tl.arange(0, 16)
    state = tl.load(S + (slot * nv + p % nv) * V * K + i[:, None] * K + j[None, :]).to(
        tl.bfloat16
    )
    x = tl.load(P + p // ratio * pitch + t[:, None] * K + j[None, :])
    tl.store(
        Z + p * ROWS * V + t[:, None] * V + i[None, :],
        tl.dot(x, tl.trans(state)),
        t[:, None] < ROWS,
    )


@triton.jit(do_not_specialize=["nk", "nv", "ratio"])
def four(
    X,
    Beta,
    G,
    SavedG,
    Z,
    A,
    U,
    Y,
    nk,
    nv,
    ratio,
    K: tl.constexpr,
    V: tl.constexpr,
    R: tl.constexpr,
):
    # A program covers adjacent V heads of one request. Keep the four
    # rank-one updates in registers for all subsequent projections.
    base = tl.program_id(0) * R
    p = base + tl.arange(0, R)
    row = base // nv
    head = base % nv + tl.arange(0, R)
    i = tl.arange(0, V)
    # A is a 16x16 Gram matrix for [k0..k3, q0..q3, padding].
    # Entry (s, t) projects update s onto key t, (s, 4+t) onto query t.
    a = A + p // ratio * 256
    z = Z + p[:, None] * 8 * V + i[None, :]

    k = tl.load(z + 0 * V)
    q = tl.load(z + 4 * V)
    idx = (row * 4 + 0) * nv + head
    decay = tl.load(G + idx)
    tl.store(SavedG + idx, decay)
    d0 = tl.exp(decay)[:, None]
    off = (row * 4 + 0) * (2 * nk * K + nv * V) + 2 * nk * K + head * V
    x = tl.load(X + off[:, None] + i[None, :]).to(tl.float32)
    u0 = (x - k * d0) * (tl.sigmoid(tl.load(Beta + idx).to(tl.float32)))[:, None]
    y = (q * d0 + u0 * tl.load(a + 4)[:, None]) * (K**-0.5)
    tl.store(U + idx[:, None] * V + i[None, :], u0)
    tl.store(Y + idx[:, None] * V + i[None, :], y)

    k = tl.load(z + 1 * V)
    q = tl.load(z + 5 * V)
    k = k * d0 + u0 * tl.load(a + 1)[:, None]
    q = q * d0 + u0 * tl.load(a + 5)[:, None]
    idx = (row * 4 + 1) * nv + head
    decay = tl.load(G + idx)
    tl.store(SavedG + idx, decay)
    d1 = tl.exp(decay)[:, None]
    off = (row * 4 + 1) * (2 * nk * K + nv * V) + 2 * nk * K + head * V
    x = tl.load(X + off[:, None] + i[None, :]).to(tl.float32)
    u1 = (x - k * d1) * (tl.sigmoid(tl.load(Beta + idx).to(tl.float32)))[:, None]
    y = (q * d1 + u1 * tl.load(a + 21)[:, None]) * (K**-0.5)
    tl.store(U + idx[:, None] * V + i[None, :], u1)
    tl.store(Y + idx[:, None] * V + i[None, :], y)

    k = tl.load(z + 2 * V)
    q = tl.load(z + 6 * V)
    k = k * d0 + u0 * tl.load(a + 2)[:, None]
    q = q * d0 + u0 * tl.load(a + 6)[:, None]
    k = k * d1 + u1 * tl.load(a + 18)[:, None]
    q = q * d1 + u1 * tl.load(a + 22)[:, None]
    idx = (row * 4 + 2) * nv + head
    decay = tl.load(G + idx)
    tl.store(SavedG + idx, decay)
    d2 = tl.exp(decay)[:, None]
    off = (row * 4 + 2) * (2 * nk * K + nv * V) + 2 * nk * K + head * V
    x = tl.load(X + off[:, None] + i[None, :]).to(tl.float32)
    u2 = (x - k * d2) * (tl.sigmoid(tl.load(Beta + idx).to(tl.float32)))[:, None]
    y = (q * d2 + u2 * tl.load(a + 38)[:, None]) * (K**-0.5)
    tl.store(U + idx[:, None] * V + i[None, :], u2)
    tl.store(Y + idx[:, None] * V + i[None, :], y)

    k = tl.load(z + 3 * V)
    q = tl.load(z + 7 * V)
    k = k * d0 + u0 * tl.load(a + 3)[:, None]
    q = q * d0 + u0 * tl.load(a + 7)[:, None]
    k = k * d1 + u1 * tl.load(a + 19)[:, None]
    q = q * d1 + u1 * tl.load(a + 23)[:, None]
    k = k * d2 + u2 * tl.load(a + 35)[:, None]
    q = q * d2 + u2 * tl.load(a + 39)[:, None]
    idx = (row * 4 + 3) * nv + head
    decay = tl.load(G + idx)
    tl.store(SavedG + idx, decay)
    d3 = tl.exp(decay)[:, None]
    off = (row * 4 + 3) * (2 * nk * K + nv * V) + 2 * nk * K + head * V
    x = tl.load(X + off[:, None] + i[None, :]).to(tl.float32)
    u3 = (x - k * d3) * (tl.sigmoid(tl.load(Beta + idx).to(tl.float32)))[:, None]
    y = (q * d3 + u3 * tl.load(a + 55)[:, None]) * (K**-0.5)
    tl.store(U + idx[:, None] * V + i[None, :], u3)
    tl.store(Y + idx[:, None] * V + i[None, :], y)


@triton.jit
def read_tile(
    S, Ids, task, L, slots, nv, K: tl.constexpr, V: tl.constexpr, B: tl.constexpr
):
    p = task // (V // B)
    layer = p % L
    bh = p // L
    slot = tl.maximum(tl.load(Ids + bh // nv), 0).to(tl.int64)
    i = task % (V // B) * B + tl.arange(0, B)
    j = tl.arange(0, K)
    ptr = (
        S
        + ((layer.to(tl.int64) * slots + slot) * nv + bh % nv) * V * K
        + i[:, None] * K
        + j[None, :]
    )
    return tl.load(ptr)


@triton.jit
def update_tile(
    S,
    P,
    U,
    G,
    Steps,
    Dst,
    task,
    x,
    L,
    slots,
    n,
    nv,
    ratio,
    pitch,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    B: tl.constexpr,
):
    p = task // (V // B)
    layer = p % L
    bh = p // L
    row = bh // nv
    last = tl.load(Steps + row)
    slot = tl.load(Dst + row).to(tl.int64)
    i = task % (V // B) * B + tl.arange(0, B)
    j = tl.arange(0, K)
    state = x.to(tl.float32)
    idx = (layer * n + row) * T * nv + bh % nv
    key = P + bh // ratio * pitch + layer * T * K
    # For a full acceptance, fold the subsequent decays into each
    # residual. Shorter prefixes use the recurrence up to last (inclusive).
    if last == 3:
        d3 = tl.load(G + idx + 3 * nv)
        d2 = tl.load(G + idx + 2 * nv) + d3
        d1 = tl.load(G + idx + nv) + d2
        state *= tl.exp(tl.load(G + idx) + d1)
        for t in tl.static_range(4):
            u = tl.load(U + (idx + t * nv) * V + i)
            k = tl.load(key + t * K + j).to(tl.float32)
            if t == 0:
                u *= tl.exp(d1)
            elif t == 1:
                u *= tl.exp(d2)
            elif t == 2:
                u *= tl.exp(d3)
            state += u[:, None] * k[None, :]
    else:
        for t in range(0, last + 1):
            u = tl.load(U + (idx + t * nv) * V + i)
            k = tl.load(key + t * K + j).to(tl.float32)
            state = state * tl.exp(tl.load(G + idx + t * nv)) + u[:, None] * k[None, :]
    if (last >= 0) & (slot >= 0):
        ptr = (
            S
            + ((layer.to(tl.int64) * slots + slot) * nv + bh % nv) * V * K
            + i[:, None] * K
            + j[None, :]
        )
        tl.store(ptr, state)


@triton.jit(do_not_specialize=["L", "slots", "n", "nv", "ratio", "pitch"])
def commit(
    S,
    Ids,
    P,
    U,
    G,
    Steps,
    Dst,
    active,
    L,
    slots,
    n,
    nv,
    ratio,
    pitch,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
):
    pid = tl.program_id(0)
    total = L * active * nv * (V // B)
    if pid >= total:
        return
    # Prefetch the next task before applying this tile's accepted updates.
    current = read_tile(S, Ids, pid, L, slots, nv, K, V, B)
    count = (total - 1 - pid) // C
    for it in range(count):
        task = pid + it * C
        nxt = read_tile(S, Ids, task + C, L, slots, nv, K, V, B)
        update_tile(
            S,
            P,
            U,
            G,
            Steps,
            Dst,
            task,
            current,
            L,
            slots,
            n,
            nv,
            ratio,
            pitch,
            T,
            K,
            V,
            B,
        )
        current = nxt
    update_tile(
        S,
        P,
        U,
        G,
        Steps,
        Dst,
        pid + count * C,
        current,
        L,
        slots,
        n,
        nv,
        ratio,
        pitch,
        T,
        K,
        V,
        B,
    )


def supports_cube_verify(batch, nk, nv, steps, key_dim, value_dim, topk, dtype):
    return (
        1 <= batch <= 64
        and steps == 4
        and topk == 1
        and key_dim == value_dim == 128
        and 0 < nk <= nv <= 64
        and nv % 2 == 0
        and nv % nk == 0
        and nv // nk <= 4
        and dtype == torch.bfloat16
    )


class CubeVerify:
    """One graph bucket. Alias its otherwise unused snapshot pool for scratch.

    Verify saves normalized keys, residuals and log decay. Projected states and
    Gram matrices are temporary. The next layer's keys overwrite the previous
    queries. The final layer reserves all 16 rows for the Cube load.
    """

    def __init__(self, state, snapshots, batch, nk):
        from sgl_kernel_npu.utils.triton_utils import get_device_properties

        layers, _, nv, v, k = state.shape
        self.nk = nk
        self.cores = get_device_properties()[1]
        self.pitch = ((layers - 1) * 4 + 16) * k
        group = 1
        while group < 8 and batch * nv > self.cores * group:
            group *= 2
        while nv % group:
            group //= 2
        self.group = group
        buf = snapshots.view(-1)

        def reserve(*dims, dtype=torch.float32):
            nonlocal buf
            size = torch.Size(dims).numel() * (2 if dtype == torch.float32 else 1)
            data, buf = buf[:size], buf[size:]
            return data.view(dtype).view(dims)

        self.p = reserve(batch * nk, self.pitch, dtype=torch.bfloat16)
        self.u = reserve(layers, batch, 4, nv, v)
        self.g = reserve(layers, batch, 4, nv)
        self.gram = reserve(batch * nk, 16, 16)
        self.proj = reserve(batch * nv, 8, v)

    def verify(self, layer, x, state, ids, beta, g):
        n, _, nv = g.shape
        nk = self.nk
        p = self.p[:, layer * 4 * 128 :]
        out = x.new_empty((n, 4, nv, 128))
        pack[(n * nk,)](x, p, nk, nv, self.pitch, 8, 4, 128, 128)
        gram[(n * nk,)](p, self.gram, self.pitch, 128)
        project[(n * nv,)](
            state, ids, p, self.proj, nv, nv // nk, self.pitch, 128, 128, 8
        )
        four[(n * nv // self.group,)](
            x,
            beta,
            g,
            self.g[layer],
            self.proj,
            self.gram,
            self.u[layer],
            out,
            nk,
            nv,
            nv // nk,
            128,
            128,
            self.group,
        )
        return out

    def publish(self, state, src, dst, steps):
        layers, batch, _, nv = self.g.shape
        active = steps.numel()
        assert active <= batch
        if active:
            commit[(self.cores,)](
                state,
                src,
                self.p,
                self.u,
                self.g,
                steps,
                dst,
                active,
                layers,
                state.stride(0) // state.stride(1),
                batch,
                nv,
                nv // self.nk,
                self.pitch,
                4,
                128,
                128,
                64,
                self.cores,
            )
