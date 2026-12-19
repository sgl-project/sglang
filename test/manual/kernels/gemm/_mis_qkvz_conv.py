import triton
import triton.language as tl


@triton.jit
def _project_and_convolve(
    x,
    weights,
    conv,
    table,
    qkv_out,
    z_out,
    K: tl.constexpr,
    QKV: tl.constexpr,
    Z: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    features: tl.constexpr = (QKV + Z) // BN
    pid = tl.program_id(0)
    tile = table + 6 * (pid // features)
    feature = pid % features * BN
    source = tl.load(tile)
    destination = tl.load(tile + 1)
    count = tl.load(tile + 2)
    query_start = tl.load(tile + 3)
    history_end = tl.load(tile + 4)
    is_item_start = tl.load(tile + 5)

    # Each tile recomputes up to three halo projections to avoid a global QKV buffer.
    row = tl.arange(0, BM) - 3
    channel = feature + tl.arange(0, BN)
    x_row = tl.where(row < 0, history_end + row, source + row)
    valid_x = (x_row >= query_start) & (row < count)
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // BK):
        k = block * BK + tl.arange(0, BK)
        a = tl.load(x + x_row[:, None] * K + k[None, :], valid_x[:, None], 0)
        b = tl.load(weights + channel[None, :] * K + k[:, None])
        acc = tl.dot(a, b, acc)

    projected = acc.to(tl.float16)
    real = (row >= 0) & (row < count)
    if feature < QKV:
        projected = tl.where(
            ((row < 0) & (is_item_start != 0))[:, None],
            projected.to(tl.bfloat16).to(tl.float16),
            projected,
        )
        result = tl.full((BM, BN), 0, tl.float32)
        col = tl.arange(0, BN)
        for tap in tl.static_range(4):
            ids = tl.broadcast_to(tl.maximum(row + tap, 0)[:, None], (BM, BN))
            values = tl.gather(projected, ids, axis=0)
            w = tl.load(conv + (feature + col) * 4 + tap)
            result += values * w[None, :]
        result = result / (1 + tl.exp(-result))
        tl.store(
            qkv_out + (destination + row[:, None]) * QKV + channel[None, :],
            result,
            real[:, None],
        )
    else:
        tl.store(
            z_out + (source + row[:, None]) * Z + channel[None, :] - QKV,
            projected,
            real[:, None],
        )


def project_and_convolve(x, weight, conv, table, *, tile_m, tile_n):
    tokens, hidden = x.shape
    qkv = conv.shape[0]
    z = weight.shape[0] - qkv
    if (
        hidden % 32
        or qkv % tile_n
        or z <= 0
        or z % tile_n
        or conv.shape != (qkv, 4)
        or weight.shape[1] != hidden
        or any(not t.is_contiguous() for t in (x, weight, conv, table))
    ):
        raise ValueError("GDN fused prototype requires dense aligned QKVZ weights")
    qkv_out = x.new_empty((tokens, qkv))
    z_out = x.new_empty((tokens, z))
    features = (qkv + z) // tile_n
    _project_and_convolve[(table.shape[0] * features,)](
        x,
        weight,
        conv,
        table,
        qkv_out,
        z_out,
        hidden,
        qkv,
        z,
        tile_m,
        tile_n,
        32,
        num_warps=4,
        num_stages=3,
    )
    return qkv_out, z_out
