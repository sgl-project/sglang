"""Paired sparse GQA prefill for a single request on SM80."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mark(
    Indices, Bits, CuQ, CuK, Lengths, Rows, LIMIT: tl.constexpr, WORDS: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    base = Indices + row * 2051
    start = tl.load(base + col * 4)
    valid = (start >= 0) & (start <= LIMIT - 4) & ((start & 3) == 0)
    for i in tl.static_range(1, 4):
        valid &= tl.load(base + col * 4 + i) == start + i
    ids = start >> 2
    ok = (tl.load(CuQ) == 0) & (tl.load(CuQ + 1) == Rows)
    ok &= (tl.load(CuK) == 0) & (tl.load(CuK + 1) == LIMIT)
    ok &= tl.load(Lengths) == LIMIT
    first = tl.load(base + 2048)
    for i in tl.static_range(3):
        token = tl.load(base + 2048 + i)
        ok &= (token == -1) | ((first >= 0) & (token == first + i) & (token < LIMIT))
        if i > 0:
            ok &= (token == -1) | (tl.load(base + 2047 + i) >= 0)
    # A causal tail starts at the next open block.
    ok &= (first == -1) | ((first & 3) == 0)
    valid &= (first == -1) | (start < first)
    tl.atomic_or(
        Bits + row * WORDS + (ids >> 5),
        1 << (ids & 31),
        mask=valid & ok,
        sem="relaxed",
    )


@triton.jit
def _compact(Bits, Blocks, Counts, WORDS: tl.constexpr):
    pair = tl.program_id(0)
    block = tl.arange(0, WORDS * 32)
    word = pair * 2 * WORDS + block // 32
    a = tl.load(Bits + word)
    b = tl.load(Bits + word + WORDS)
    # Low bits select the first row, the second row or both.
    tag = ((a >> (block % 32)) & 1) | (((b >> (block % 32)) & 1) << 1)
    keep = (tag != 0).to(tl.int32)
    rank = tl.cumsum(keep, 0)
    tl.store(Blocks + pair * 1024 + rank - 1, block * 4 + tag, tag != 0)
    # Missing, invalid and repeated blocks all reduce the bitmap cardinality.
    complete = (tl.sum(tag & 1, 0) == 512) & (tl.sum(tag & 2, 0) == 1024)
    tl.store(Counts + pair, tl.where(complete, tl.sum(keep, 0), -1))


@triton.jit
def _attend(
    Q,
    K,
    V,
    Indices,
    Blocks,
    Counts,
    Partial,
    Stats,
    LIMIT: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pair = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    d = tl.arange(0, 256)
    m = tl.arange(0, 16)
    # One pair of queries fills a 16-row MMA tile for each KV head.
    row = pair * 2 + m // 8
    qhead = row * 16 + head * 8 + m % 8
    q = tl.load(Q + qhead[:, None] * 256 + d[None, :])
    mx = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 256), 0.0, tl.float32)
    # A rejected pair runs no tiles, including the two partial tails.
    count_blocks = tl.load(Counts + pair)
    end = tl.where(count_blocks < 0, -64, count_blocks * 4)
    for start in range(split * 64, end + 6, SPLITS * 64):
        x = start + tl.arange(0, 64)
        packed = tl.load(Blocks + pair * 1024 + x // 4, x < end, 0)
        # A partial final block belongs only to its source row.
        tail = x - end
        use_tail = (tail >= 0) & (tail < 6)
        rest = tl.load(
            Indices + (pair * 2 + tail // 3) * 2051 + 2048 + tail % 3, use_tail, -1
        )
        token = tl.where(x < end, (packed & -4) + x % 4, rest)
        tag = tl.where(x < end, packed & 3, tl.where(tail < 3, 1, 2))
        valid = (token >= 0) & (token < LIMIT)

        selected = ((tag[None, :] & (1 << (m[:, None] // 8))) != 0) & valid[None, :]
        offset = token[:, None] * 512 + head * 256 + d[None, :]
        k = tl.load(K + offset, valid[:, None], 0.0)
        v = tl.load(V + offset, valid[:, None], 0.0)
        scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 16)
        dot = tl.where(selected, scores, -float("inf"))
        new = tl.maximum(mx, tl.max(dot, 1))
        safe = tl.where(new == -float("inf"), 0.0, new)
        alpha = tl.exp2(mx - safe)
        prob = tl.exp2(dot - safe[:, None])
        acc = tl.dot(prob.to(v.dtype), v, acc * alpha[:, None])
        z = z * alpha + tl.sum(prob, 1)
        mx = new
    idx = qhead * SPLITS + split
    if SPLITS == 1:
        tl.store(
            Partial + idx[:, None] * 256 + d[None, :],
            acc / tl.where(z > 0, z, 1.0)[:, None],
        )
    else:
        tl.store(Partial + idx[:, None] * 256 + d[None, :], acc)
        tl.store(Stats + idx * 2, mx)
        tl.store(Stats + idx * 2 + 1, z)


@triton.jit
def _merge(
    Partial,
    Stats,
    Out,
):
    i = tl.program_id(0)
    a = tl.arange(0, 4) + i * 4
    d = tl.arange(0, 256)
    m = tl.load(Stats + a * 2)
    z = tl.load(Stats + a * 2 + 1)
    peak = tl.max(m, 0)
    w = tl.exp2(m - tl.where(peak == -float("inf"), 0.0, peak))
    acc = tl.load(Partial + a[:, None] * 256 + d[None, :])
    denom = tl.sum(z * w, 0)
    value = tl.sum(acc * w[:, None], 0) / tl.where(denom > 0, denom, 1.0)

    tl.store(Out + i * 256 + d, value)


def paired_prefill(
    q,
    k,
    v,
    indices,
    cu_q,
    cu_k,
    kv_lens,
):
    """Run FP16 prefill over packed K/V with -1 padded causal tails.
    Each row must contain 512 distinct complete four-token blocks. The caller
    guarantees the selected positions are causal and belong to one request.
    """
    n = q.shape[0]
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (8, 0):
        raise ValueError("Paired QSA requires SM80")
    if n == 0 or n % 2 or q.shape != (n, 16, 256):
        raise ValueError(
            "Expected an even number of rows and 16 query heads of size 256"
        )
    limit = k.shape[0]
    if k.shape != (limit, 2, 256) or v.shape != k.shape:
        raise ValueError("Expected packed KV with two heads of size 256")
    out = torch.empty_like(q)
    data = (q, k, v)
    metadata = (cu_q, cu_k, kv_lens)
    if any(t.dtype != torch.int32 for t in metadata):
        raise ValueError("Expected int32 packed lengths")
    tensors = (*data, indices, *metadata)
    if not 2048 <= limit <= 16384 or indices.shape != (n, 2051):
        raise ValueError("Unsupported paired QSA context or index layout")
    if any(x.device != q.device or not x.is_contiguous() for x in tensors):
        raise ValueError("Paired QSA requires contiguous tensors on the query device")
    if any(x.dtype != torch.float16 for x in data) or indices.dtype != torch.int32:
        raise ValueError("Unexpected QSA data or index dtype")
    words = triton.next_power_of_2(triton.cdiv(limit, 128))
    splits = 1 if n >= 1024 else 4
    with torch.cuda.device(q.device):
        bits = torch.zeros((n, words), dtype=torch.int32, device=q.device)
        blocks = torch.empty((n // 2, 1024), dtype=torch.int32, device=q.device)
        counts = torch.empty((n // 2,), dtype=torch.int32, device=q.device)
        partial = (
            torch.empty((n, 16, 4, 256), dtype=torch.float32, device=q.device)
            if splits > 1
            else out
        )
        stats = (
            torch.empty((n, 16, 4, 2), dtype=torch.float32, device=q.device)
            if splits > 1
            else out
        )
        _mark[(n,)](indices, bits, cu_q, cu_k, kv_lens, n, limit, words)
        _compact[(n // 2,)](bits, blocks, counts, words)
        if not torch.cuda.is_current_stream_capturing() and (counts < 0).any().item():
            raise ValueError("Invalid paired QSA selection or request metadata")
        _attend[(n // 2, 2, splits)](
            q,
            k,
            v,
            indices,
            blocks,
            counts,
            partial,
            stats,
            limit,
            splits,
            num_warps=4,
            num_stages=3,
        )
        if splits > 1:
            _merge[(n * 16,)](partial, stats, out, num_warps=1)
    return out
