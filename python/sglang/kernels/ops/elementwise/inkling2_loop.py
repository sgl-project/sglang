import functools

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled


@triton.jit
def _controller_norm(
    Dest,
    Message,
    Normed,
    T,
    DEST_STRIDE,
    MESSAGE_STRIDE,
    eps,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < W
    dest = tl.load(Dest + m * DEST_STRIDE + t * W + cols, valid, other=0)
    message = tl.load(Message + m * MESSAGE_STRIDE + t * W + cols, valid, other=0)
    dest_rstd = libdevice.rsqrt(tl.div_rn(tl.sum(dest * dest), W) + eps)
    message_rstd = libdevice.rsqrt(tl.div_rn(tl.sum(message * message), W) + eps)
    out = Normed + (m * T + t) * (2 * W)
    tl.store(out + cols, (dest * dest_rstd).to(tl.bfloat16), valid)
    tl.store(out + W + cols, (message * message_rstd).to(tl.bfloat16), valid)


@triton.jit
def _controller_down(
    Normed,
    Down,
    Partials,
    T,
    R: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Per 1024-wide K group partials of normed @ down.T, summed in group order
    unless SPLIT, where each program writes one group's partial."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    GROUPS: tl.constexpr = (K + 1023) // 1024
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    z = tl.program_id(2)
    if SPLIT:
        m = z // GROUPS
        first = z % GROUPS
        count = 1
    else:
        m = z
        first = 0
        count = GROUPS
    out = Partials + (z.to(tl.int64) * T) * R
    X = Normed + (m.to(tl.int64) * T) * K
    Wd = Down + m.to(tl.int64) * R * K
    ks = tl.arange(0, BLOCK_K)
    total = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for group in range(first, first + count):
        partial = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for tile in range(1024 // BLOCK_K):
            k = group * 1024 + tile * BLOCK_K + ks
            x = tl.load(
                X + rows[:, None].to(tl.int64) * K + k[None, :],
                (rows[:, None] < T) & (k[None, :] < K),
                other=0,
            )
            w = tl.load(
                Wd + cols[None, :] * K + k[:, None],
                (cols[None, :] < R) & (k[:, None] < K),
                other=0,
            )
            partial = tl.dot(x, w, partial)
        if group == first:
            total = partial
        else:
            total = total + partial
    tl.store(
        out + rows[:, None].to(tl.int64) * R + cols[None, :],
        total,
        (rows[:, None] < T) & (cols[None, :] < R),
    )


@triton.jit(do_not_specialize=["TILES"])
def _controller_mix(
    Partials,
    Gain,
    Forget,
    Dest,
    Message,
    Out,
    T,
    DEST_STRIDE,
    MESSAGE_STRIDE,
    W: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES,
    STATIC_TILES: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Rows BLOCK_M x columns [pid2 * COLS, (pid2 + 1) * COLS) of controller pid1."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    m = tl.program_id(1).to(tl.int64)
    if STATIC_TILES:
        COLS: tl.constexpr = STATIC_TILES * BLOCK_N
    else:
        COLS = TILES * BLOCK_N
    first = tl.program_id(2) * COLS
    rank = tl.arange(0, BLOCK_R)
    row_ok = rows[:, None] < T
    hidden_ok = row_ok & (rank[None, :] < R)
    p = Partials + (m * GROUPS * T + rows[:, None]) * R + rank[None, :]
    hidden = tl.load(p, hidden_ok, other=0)
    for group in tl.static_range(1, GROUPS):
        hidden = hidden + tl.load(p + group * T * R, hidden_ok, other=0)
    hidden = hidden.to(tl.bfloat16)
    for start in tl.range(first, first + COLS, BLOCK_N, num_stages=STAGES):
        cols = start + tl.arange(0, BLOCK_N)
        col_ok = cols[None, :] < W
        weight_ok = col_ok & (rank[:, None] < R)
        weights = m * W * R + cols[None, :] * R + rank[:, None]
        offsets = rows[:, None].to(tl.int64) * W + cols[None, :]
        mask = row_ok & col_ok
        dest = tl.load(Dest + m * DEST_STRIDE + offsets, mask, other=0)
        message = tl.load(Message + m * MESSAGE_STRIDE + offsets, mask, other=0)
        gain = tl.dot(hidden, tl.load(Gain + weights, weight_ok, other=0))
        forget = tl.dot(hidden, tl.load(Forget + weights, weight_ok, other=0))
        output = (1.0 - libdevice.tanh(forget)) * dest + libdevice.tanh(gain) * message
        tl.store(Out + m * T * W + offsets, output, mask)


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.cache
def _max_shared_mem(device_index: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return props["max_shared_mem"]


def _stacked(rows: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, int]:
    """Base tensor and per-module element stride of equally shaped fp32 rows,
    without a copy when they already sit at a constant stride (0 for repeats)."""
    base = rows[0]
    assert base.dtype == torch.float32 and base.ndim == 2 and base.is_contiguous()
    assert all(
        r.shape == base.shape and r.dtype == base.dtype and r.is_contiguous()
        for r in rows
    )
    if len(rows) == 1:
        return base, 0
    step = rows[1].data_ptr() - base.data_ptr()
    if step % 4 == 0 and all(
        r.data_ptr() == base.data_ptr() + i * step for i, r in enumerate(rows)
    ):
        return base, step // 4
    return torch.stack(rows), base.numel()


def message_controllers(dests, messages, down, gain, forget, eps=1e-6):
    """Mix messages[i] into dests[i] with controller i of the stacked weights into
    row i of the (len(dests), tokens, width) output:
    (1 - tanh(h @ forget.T)) * dest + tanh(h @ gain.T) * message, where h is the
    bf16 down projection of the bf16 RMS-normalized (dest, message) pair."""
    num, rank, k = down.shape
    assert len(dests) == len(messages) == num
    assert gain.shape == forget.shape == (num, k // 2, rank)
    assert down.dtype == gain.dtype == forget.dtype == torch.bfloat16
    assert down.is_contiguous() and gain.is_contiguous() and forget.is_contiguous()
    dest, dest_stride = _stacked(tuple(dests))
    message, message_stride = _stacked(tuple(messages))
    tokens, width = dests[0].shape
    assert width * 2 == k and messages[0].shape == dests[0].shape
    out = torch.empty((num, tokens, width), dtype=torch.float32, device=dest.device)
    if not tokens:
        return out
    pdl = is_arch_support_pdl()
    launch = {"launch_pdl": True} if pdl else {}
    normed = torch.empty((num, tokens, k), dtype=torch.bfloat16, device=dest.device)
    _controller_norm[(tokens, num)](
        dest,
        message,
        normed,
        tokens,
        dest_stride,
        message_stride,
        eps,
        width,
        triton.next_power_of_2(width),
        pdl,
        num_warps=8,
        enable_fp_fusion=False,
        **launch,
    )
    groups = triton.cdiv(k, 1024)
    decode = tokens <= 16
    split = tokens <= 4096
    block_m = 16 if decode else 64
    block_n = 16 if decode else 64
    block_k = 256 if tokens <= 1024 else 64
    # 64 x 64 tiles with 256-wide K stages need 128 KB of shared memory; SM120 has 99 KB.
    # gfx950's Triton pipeline needs 195 KB of its 160 KB LDS for them.
    if (
        not decode
        and block_k == 256
        and (_max_shared_mem(dest.device.index) < 1 << 17 or torch.version.hip)
    ):
        block_k = 128
    partial_groups = groups if split else 1
    partials = torch.empty(
        (num, partial_groups, tokens, rank), dtype=torch.float32, device=dest.device
    )
    _controller_down[
        (triton.cdiv(tokens, block_m), triton.cdiv(rank, block_n), num * partial_groups)
    ](
        normed,
        down,
        partials,
        tokens,
        rank,
        k,
        split,
        block_m,
        block_n,
        block_k,
        pdl,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
        **launch,
    )
    mix_m, mix_n = (16, 64) if decode else (32, 64)
    row_blocks, col_tiles = triton.cdiv(tokens, mix_m), triton.cdiv(width, mix_n)
    tiles_per_program = (
        1
        if decode
        else max(1, col_tiles * row_blocks * num // (12 * _sm_count(dest.device.index)))
    )
    # Keep single-tile and single-controller partitions static.
    _controller_mix[(row_blocks, num, triton.cdiv(col_tiles, tiles_per_program))](
        partials,
        gain,
        forget,
        dest,
        message,
        out,
        tokens,
        dest_stride,
        message_stride,
        width,
        rank,
        max(16, triton.next_power_of_2(rank)),
        partial_groups,
        mix_m,
        mix_n,
        tiles_per_program,
        tiles_per_program if tiles_per_program == 1 or num == 1 else 0,
        1 if decode else 3,
        pdl,
        num_warps=4 if decode else 8,
        enable_fp_fusion=False,
        **launch,
    )
    return out


FUSED_CONTROLLER_MAX_TOKENS = 64
FUSED_3K_MAX_TOKENS = 4
_ACT_DTYPES = (torch.bfloat16, torch.float32)


@functools.cache
def _supports_fast_tanh(device_index: int) -> bool:
    """PTX `tanh.approx.f32` requires NVIDIA SM75+ (disabled on ROCm/HIP and pre-Turing)."""
    return torch.version.hip is None and torch.cuda.get_device_capability(
        device_index
    ) >= (7, 5)


def _tensors_ok(tensors, device, shape, dtypes) -> bool:
    return all(
        t.is_cuda and t.device == device and t.shape == shape and t.dtype in dtypes
        for t in tensors
    )


def can_use_fused_cross_pass_controller(
    blocks,
    destinations,
    controller_weights,
    norm_weight,
    *,
    pre_weight=None,
    output_dtype: torch.dtype | None = torch.bfloat16,
    max_tokens: int = FUSED_CONTROLLER_MAX_TOKENS,
) -> bool:
    """Return True iff the fused decode cross-pass controller path is valid and enabled."""
    if (
        torch.version.hip is not None
        or is_batch_invariant_mode_enabled()
        or pre_weight is not None
        or output_dtype != torch.bfloat16
        or not blocks
        or not destinations
        or controller_weights is None
        or norm_weight is None
        or len(controller_weights) != 3
    ):
        return False
    b0 = blocks[0]
    if not b0.is_cuda or b0.ndim != 2 or not (0 < b0.shape[0] <= max_tokens):
        return False
    tokens, width = b0.shape
    dev, num_streams = b0.device, len(destinations)
    if not (
        _tensors_ok(blocks, dev, (tokens, width), _ACT_DTYPES)
        and _tensors_ok(destinations, dev, (tokens, width), _ACT_DTYPES)
        and norm_weight.is_cuda
        and norm_weight.device == dev
        and norm_weight.dtype in _ACT_DTYPES
        and norm_weight.shape in ((width,), (num_streams, width))
    ):
        return False
    down, gain, forget = controller_weights
    return (
        all(
            w.is_cuda
            and w.device == dev
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.ndim == 3
            for w in (down, gain, forget)
        )
        and down.shape[0] >= num_streams
        and down.shape[2] == 2 * width
        and gain.shape == forget.shape == (down.shape[0], width, down.shape[1])
    )


@triton.jit
def _fast_tanh(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


def _stacked_norm_weight(
    norm_weight: torch.Tensor, num_streams: int, width: int
) -> tuple[torch.Tensor, int]:
    if norm_weight.ndim == 1:
        assert norm_weight.shape == (width,)
        return norm_weight.contiguous(), 0
    assert norm_weight.shape == (num_streams, width)
    return norm_weight.contiguous(), width


@triton.jit
def _fused_attn_res_norm(
    Blocks,
    Queries,
    Dest,
    Message,
    Normed,
    HAccum,
    T,
    DEST_STRIDE,
    eps,
    N_BLOCKS: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused Cross-Pass AttnRes + Controller Norm (+ free HAccum zeroing)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_W)
    valid = cols < W
    inv_W = 1.0 / W

    rs = tl.arange(0, BLOCK_R)
    tl.store(HAccum + (m * T + t) * R + rs, 0.0, rs < R)

    q = tl.load(Queries + m * W + cols, valid, other=0.0).to(tl.float32)
    dst = tl.load(Dest + m * DEST_STRIDE + t * W + cols, valid, other=0.0).to(
        tl.float32
    )

    # Online softmax over N_BLOCKS (unrolled at compile time via static_range)
    max_l = -1e38
    exp_sum = 0.0
    msg = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for n in tl.static_range(N_BLOCKS):
        xn = tl.load(Blocks[n] + t * W + cols, valid, other=0.0).to(tl.float32)
        rstd_n = libdevice.rsqrt(tl.sum(xn * xn) * inv_W + 1e-6)
        logit = tl.sum(xn * q) * rstd_n
        new_max = tl.maximum(max_l, logit)
        alpha = libdevice.exp(max_l - new_max)
        beta = libdevice.exp(logit - new_max)
        msg = msg * alpha + (beta * rstd_n) * xn
        exp_sum = exp_sum * alpha + beta
        max_l = new_max
    msg = msg / exp_sum

    tl.store(Message + (m * T + t) * W + cols, msg, valid)

    dst_rstd = libdevice.rsqrt(tl.sum(dst * dst) * inv_W + eps)
    msg_rstd = libdevice.rsqrt(tl.sum(msg * msg) * inv_W + eps)
    out = Normed + (m * T + t) * (2 * W)
    tl.store(out + cols, (dst * dst_rstd).to(tl.bfloat16), valid)
    tl.store(out + W + cols, (msg * msg_rstd).to(tl.bfloat16), valid)


@triton.jit
def _fast_down_matmul_atomic(
    Normed,
    Down,
    HAccum,
    T,
    H_STRIDE_M,
    R: tl.constexpr,
    K: tl.constexpr,
    K_GROUP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """High-parallelism split-K Tensor-Core Down projection -> atomic_add into HAccum."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    z = tl.program_id(2)
    m = (z // GROUPS).to(tl.int64)
    g = z % GROUPS

    X = Normed + (m * T) * K
    Wd = Down + m * R * K
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_base = g * K_GROUP
    for step in tl.static_range(K_GROUP // BLOCK_K):
        k = k_base + step * BLOCK_K + ks
        x = tl.load(
            X + rows[:, None].to(tl.int64) * K + k[None, :],
            (rows[:, None] < T) & (k[None, :] < K),
            other=0,
        )
        w = tl.load(
            Wd + cols[None, :] * K + k[:, None],
            (cols[None, :] < R) & (k[:, None] < K),
            other=0,
        )
        acc = tl.dot(x, w, acc)
    tl.atomic_add(
        HAccum + m * H_STRIDE_M + rows[:, None].to(tl.int64) * R + cols[None, :],
        acc,
        mask=(rows[:, None] < T) & (cols[None, :] < R),
    )


@triton.jit
def _fused_attn_res_norm_down_decode(
    B0,
    B1,
    Queries,
    Dest,
    Down,
    Message,
    HAccum,
    T,
    DEST_STRIDE,
    H_STRIDE_M,
    eps,
    W: tl.constexpr,
    R: tl.constexpr,
    K_GROUP: tl.constexpr,
    GROUPS_PER_HALF: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """3-kernel decode fast path (T <= 4, N=2): half-split fused AttnRes + Norm + Down."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1)
    z = tl.program_id(2)
    TOTAL_G: tl.constexpr = 2 * GROUPS_PER_HALF
    m = (z // TOTAL_G).to(tl.int64)
    g = z % TOTAL_G

    cols = tl.arange(0, BLOCK_W)
    valid = cols < W
    inv_W = 1.0 / W
    is_msg_half = g >= GROUPS_PER_HALF
    local_g = tl.where(is_msg_half, g - GROUPS_PER_HALF, g)

    r_offs = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
    r_ok = r_offs < R
    K: tl.constexpr = 2 * W
    ks = tl.arange(0, BLOCK_K)
    k_base = local_g * K_GROUP
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)

    if is_msg_half:
        x0 = tl.load(B0 + t * W + cols, valid, other=0.0).to(tl.float32)
        x1 = tl.load(B1 + t * W + cols, valid, other=0.0).to(tl.float32)
        q = tl.load(Queries + m * W + cols, valid, other=0.0).to(tl.float32)
        rstd0 = libdevice.rsqrt(tl.sum(x0 * x0) * inv_W + 1e-6)
        rstd1 = libdevice.rsqrt(tl.sum(x1 * x1) * inv_W + 1e-6)
        l0 = tl.sum(x0 * q) * rstd0
        l1 = tl.sum(x1 * q) * rstd1
        ml = tl.maximum(l0, l1)
        e0 = libdevice.exp(l0 - ml)
        e1 = libdevice.exp(l1 - ml)
        inv_s = 1.0 / (e0 + e1)
        s0, s1 = e0 * rstd0 * inv_s, e1 * rstd1 * inv_s
        msg = s0 * x0 + s1 * x1
        if (r_blk == 0) & (local_g == 0):
            tl.store(Message + (m * T + t) * W + cols, msg, valid)
        rstd = libdevice.rsqrt(tl.sum(msg * msg) * inv_W + eps)
        Wd = Down + m * R * K + W
        for step in tl.static_range(K_GROUP // BLOCK_K):
            k = k_base + step * BLOCK_K + ks
            k_ok = k < W
            b0_k = tl.load(B0 + t * W + k, k_ok, other=0.0).to(tl.float32)
            b1_k = tl.load(B1 + t * W + k, k_ok, other=0.0).to(tl.float32)
            x_val = ((s0 * b0_k + s1 * b1_k) * rstd).to(tl.bfloat16).to(tl.float32)
            w = tl.load(
                Wd + r_offs[:, None].to(tl.int64) * K + k[None, :],
                r_ok[:, None] & k_ok[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w * x_val[None, :], axis=1)
    else:
        dst_full = tl.load(Dest + m * DEST_STRIDE + t * W + cols, valid, other=0.0).to(
            tl.float32
        )
        rstd = libdevice.rsqrt(tl.sum(dst_full * dst_full) * inv_W + eps)
        Wd = Down + m * R * K
        for step in tl.static_range(K_GROUP // BLOCK_K):
            k = k_base + step * BLOCK_K + ks
            k_ok = k < W
            d_k = tl.load(Dest + m * DEST_STRIDE + t * W + k, k_ok, other=0.0).to(
                tl.float32
            )
            x_val = (d_k * rstd).to(tl.bfloat16).to(tl.float32)
            w = tl.load(
                Wd + r_offs[:, None].to(tl.int64) * K + k[None, :],
                r_ok[:, None] & k_ok[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w * x_val[None, :], axis=1)

    tl.atomic_add(HAccum + m * H_STRIDE_M + t * R + r_offs, acc, mask=r_ok)


@triton.jit
def _fast_mix_single_h(
    HAccum,
    Gain,
    Forget,
    Dest,
    Message,
    Out,
    T,
    DEST_STRIDE,
    H_STRIDE_M,
    W: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-load H controller mix with overlapped Dest/Message loads + hw/portable tanh."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    m = tl.program_id(1).to(tl.int64)
    first = tl.program_id(2) * BLOCK_N
    rank = tl.arange(0, BLOCK_R)
    row_ok = rows[:, None] < T

    hidden = tl.load(
        HAccum + m * H_STRIDE_M + rows[:, None].to(tl.int64) * R + rank[None, :],
        row_ok & (rank[None, :] < R),
        other=0.0,
    ).to(tl.bfloat16)

    for start in tl.range(first, first + BLOCK_N, BLOCK_N, num_stages=STAGES):
        cols = start + tl.arange(0, BLOCK_N)
        col_ok = cols[None, :] < W
        w_offs = m * W * R + cols[None, :].to(tl.int64) * R + rank[:, None]
        w_ok = col_ok & (rank[:, None] < R)
        offsets = rows[:, None].to(tl.int64) * W + cols[None, :]
        mask = row_ok & col_ok
        dst = tl.load(Dest + m * DEST_STRIDE + offsets, mask, other=0.0)
        msg = tl.load(Message + m * T * W + offsets, mask, other=0.0)
        gain = tl.dot(hidden, tl.load(Gain + w_offs, w_ok, other=0))
        forget = tl.dot(hidden, tl.load(Forget + w_offs, w_ok, other=0))
        if USE_FAST_TANH:
            g_act = _fast_tanh(gain)
            f_act = _fast_tanh(forget)
        else:
            g_act = libdevice.tanh(gain)
            f_act = libdevice.tanh(forget)
        output = (1.0 - f_act) * dst + g_act * msg
        tl.store(Out + m * T * W + offsets, output, mask)


@triton.jit
def _batched_rmsnorm_bf16(
    X,
    Weight,
    Out,
    HAccum,
    T,
    WEIGHT_STRIDE,
    H_STRIDE_M,
    eps,
    W: tl.constexpr,
    R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RESET_H: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Multi-stream RMSNorm (handles shared [W] or stacked [M, W] weights in 1 kernel)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_W)
    valid = cols < W
    off = (m * T + t) * W + cols
    x = tl.load(X + off, valid, other=0.0).to(tl.float32)
    w = tl.load(Weight + m * WEIGHT_STRIDE + cols, valid, other=0.0).to(tl.float32)
    rstd = libdevice.rsqrt(tl.sum(x * x) * (1.0 / W) + eps)
    tl.store(Out + off, (x * rstd * w).to(tl.bfloat16), valid)
    if RESET_H:
        rs = tl.arange(0, BLOCK_R)
        tl.store(HAccum + m * H_STRIDE_M + t * R + rs, 0.0, rs < R)


def fused_cross_pass_controller(
    blocks: list[torch.Tensor] | tuple[torch.Tensor, ...],
    scaled_queries: torch.Tensor,
    destinations: tuple[torch.Tensor, ...],
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    h_scratch: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Fused cross-pass loop controller + output RMSNorm (returns BF16 [M, T, W]).

    When `h_scratch` is provided as a caller-owned, pre-zeroed contiguous FP32 buffer of
    shape (>= M, >= T, R) and `T <= 4, N == 2`, runs the 3-kernel decode fast path and
    resets the touched `[M, T, R]` slice back to `0.0` before returning.
    """
    if not blocks:
        raise ValueError("fused_cross_pass_controller requires at least one block")
    num_streams, rank, k = down.shape
    tokens, width = blocks[0].shape
    if k != 2 * width:
        raise ValueError(f"down last dim {k} must equal 2 * width ({2 * width})")
    if len(destinations) != num_streams:
        raise ValueError(
            f"expected {num_streams} destinations, got {len(destinations)}"
        )
    if scaled_queries.shape != (num_streams, width):
        raise ValueError(
            f"scaled_queries shape {tuple(scaled_queries.shape)} must equal {(num_streams, width)}"
        )
    assert scaled_queries.dtype == torch.float32
    assert gain.shape == forget.shape == (num_streams, width, rank)
    assert down.dtype == gain.dtype == forget.dtype == torch.bfloat16
    assert down.is_contiguous() and gain.is_contiguous() and forget.is_contiguous()
    assert all(b.shape == (tokens, width) for b in blocks)
    assert all(d.shape == (tokens, width) for d in destinations)

    blocks_c = tuple(b.contiguous() for b in blocks)
    q_c = scaled_queries.contiguous()
    dest, dest_stride = _stacked(tuple(d.float().contiguous() for d in destinations))
    nw, weight_stride = _stacked_norm_weight(norm_weight, num_streams, width)
    out = torch.empty(
        (num_streams, tokens, width), dtype=torch.bfloat16, device=dest.device
    )
    if not tokens:
        return out

    dev_idx = (
        dest.device.index
        if dest.device.index is not None
        else torch.cuda.current_device()
    )
    pdl = is_arch_support_pdl()
    fast_tanh = _supports_fast_tanh(dev_idx)
    launch = {"launch_pdl": True} if pdl else {}
    block_w = triton.next_power_of_2(width)
    block_r = max(16, triton.next_power_of_2(rank))
    k_group = 512
    message = torch.empty(
        (num_streams, tokens, width), dtype=torch.float32, device=dest.device
    )
    mixed = torch.empty(
        (num_streams, tokens, width), dtype=torch.float32, device=dest.device
    )

    # 3-kernel decode path (T <= 4, N == 2, valid caller-owned pre-zeroed h_scratch)
    use_3k = (
        tokens <= FUSED_3K_MAX_TOKENS
        and len(blocks_c) == 2
        and h_scratch is not None
        and h_scratch.is_cuda
        and h_scratch.device == dest.device
        and h_scratch.dtype == torch.float32
        and h_scratch.is_contiguous()
        and h_scratch.ndim == 3
        and h_scratch.shape[0] >= num_streams
        and h_scratch.shape[1] >= tokens
        and h_scratch.shape[2] == rank
    )
    if use_3k:
        h_stride_m = h_scratch.stride(0)
        groups_per_half = triton.cdiv(width, k_group)
        block_rn = 8 if num_streams == 1 else 16
        _fused_attn_res_norm_down_decode[
            (tokens, triton.cdiv(rank, block_rn), num_streams * 2 * groups_per_half)
        ](
            blocks_c[0],
            blocks_c[1],
            q_c,
            dest,
            down,
            message,
            h_scratch,
            tokens,
            dest_stride,
            h_stride_m,
            eps,
            width,
            rank,
            k_group,
            groups_per_half,
            block_w,
            block_rn,
            256,
            pdl,
            num_warps=4,
            **launch,
        )
        _fast_mix_single_h[
            (triton.cdiv(tokens, 16), num_streams, triton.cdiv(width, 64))
        ](
            h_scratch,
            gain,
            forget,
            dest,
            message,
            mixed,
            tokens,
            dest_stride,
            h_stride_m,
            width,
            rank,
            block_r,
            16,
            64,
            1,
            fast_tanh,
            pdl,
            num_warps=4,
            **launch,
        )
        _batched_rmsnorm_bf16[(tokens, num_streams)](
            mixed,
            nw,
            out,
            h_scratch,
            tokens,
            weight_stride,
            h_stride_m,
            norm_eps,
            width,
            rank,
            block_w,
            block_r,
            True,
            pdl,
            num_warps=8,
            **launch,
        )
        return out

    # 4-kernel batched decode path (5 <= T <= 64, N != 2, or h_scratch is None)
    normed = torch.empty(
        (num_streams, tokens, k), dtype=torch.bfloat16, device=dest.device
    )
    h_accum = torch.empty(
        (num_streams, tokens, rank), dtype=torch.float32, device=dest.device
    )
    h_stride_m = tokens * rank

    _fused_attn_res_norm[(tokens, num_streams)](
        blocks_c,
        q_c,
        dest,
        message,
        normed,
        h_accum,
        tokens,
        dest_stride,
        eps,
        len(blocks_c),
        width,
        rank,
        block_w,
        block_r,
        pdl,
        num_warps=8,
        **launch,
    )
    groups = triton.cdiv(k, k_group)
    bm = 16 if tokens <= 16 else (32 if tokens <= 32 else 64)
    block_k = (
        128
        if bm == 64 and (_max_shared_mem(dev_idx) < 1 << 17 or torch.version.hip)
        else 256
    )
    _fast_down_matmul_atomic[
        (triton.cdiv(tokens, bm), triton.cdiv(rank, 16), num_streams * groups)
    ](
        normed,
        down,
        h_accum,
        tokens,
        h_stride_m,
        rank,
        k,
        k_group,
        groups,
        bm,
        16,
        block_k,
        pdl,
        num_warps=4,
        num_stages=2,
        **launch,
    )
    decode = tokens <= 16
    bm_mix = 16 if decode else 32
    _fast_mix_single_h[
        (triton.cdiv(tokens, bm_mix), num_streams, triton.cdiv(width, 64))
    ](
        h_accum,
        gain,
        forget,
        dest,
        message,
        mixed,
        tokens,
        dest_stride,
        h_stride_m,
        width,
        rank,
        block_r,
        bm_mix,
        64,
        1 if decode else 3,
        fast_tanh,
        pdl,
        num_warps=4 if decode else 8,
        **launch,
    )
    _batched_rmsnorm_bf16[(tokens, num_streams)](
        mixed,
        nw,
        out,
        h_accum,
        tokens,
        weight_stride,
        h_stride_m,
        norm_eps,
        width,
        rank,
        block_w,
        block_r,
        False,
        pdl,
        num_warps=8,
        **launch,
    )
    return out
