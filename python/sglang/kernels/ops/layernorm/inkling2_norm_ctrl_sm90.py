import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

NORM_CTRL_HIDDEN_SIZE = 2304
NORM_CTRL_GATE_RANK = 64
NORM_CTRL_DECODE_MAX_TOKENS = 64
NORM_CTRL_MEDIUM_MAX_TOKENS = 256


def _require_sm90() -> None:
    if not current_arch().is_sm(9, 0):
        raise RuntimeError("inkling2_norm_ctrl_sm90 requires NVIDIA SM90 (Hopper)")


@cache_once
def _module():
    _require_sm90()
    return load_jit(
        "inkling2_norm_ctrl_sm90",
        cuda_files=["inkling2/norm_ctrl_sm90.cuh"],
        cuda_wrappers=[
            (
                "attn_res_norm_bf16",
                "inkling2_norm_ctrl_sm90::attn_res_norm_bf16",
            ),
            (
                "loop_pre_attn_s1",
                "inkling2_norm_ctrl_sm90::loop_pre_attn_s1",
            ),
            (
                "loop_pre_mlp_s1",
                "inkling2_norm_ctrl_sm90::loop_pre_mlp_s1",
            ),
            (
                "ctrl_down_decode",
                "inkling2_norm_ctrl_sm90::ctrl_down_decode",
            ),
            (
                "ctrl_up_merge_rmsnorm",
                "inkling2_norm_ctrl_sm90::ctrl_up_merge_rmsnorm",
            ),
            (
                "rmsnorm_f32_to_bf16",
                "inkling2_norm_ctrl_sm90::rmsnorm_f32_to_bf16",
            ),
        ],
    )


@triton.jit
def _tanh_approx(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _ctrl_up_reconstruct_merge_attn_prefill(
    H,
    Gain,
    Forget,
    B0,
    B1,
    B2,
    Partial,
    Prev0,
    Prev1,
    DestW,
    MsgW,
    Out,
    T,
    N_STACK: tl.constexpr,
    IS_LOCAL: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COLS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """High-occupancy 3-stream-fused controller up-projection + reconstruct-merge.

    Reads the BF16 residual blocks and previous-pass message blocks once across all
    three attention controller streams (Q, K, V) per (BLOCK_M, BLOCK_N) tile, using
    Hopper MUFU tanh.approx.f32 and low shared memory (2-4 CTAs/SM).
    """
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    first = tl.program_id(1) * COLS
    rank = tl.arange(0, R)
    row_ok = rows < T
    row_mask = row_ok[:, None]
    T64 = tl.cast(T, tl.int64)
    rows64 = rows.to(tl.int64)
    N_SRC: tl.constexpr = N_STACK + 1

    h_base = rows64[:, None] * R + rank[None, :]
    h0 = tl.load(H + h_base, row_mask, other=0.0)
    h1 = tl.load(H + T64 * R + h_base, row_mask, other=0.0)
    h2 = tl.load(H + 2 * T64 * R + h_base, row_mask, other=0.0)

    dw_base = rows64 * N_SRC
    dw0_0 = tl.load(DestW + dw_base, row_ok, other=0.0)[:, None]
    if N_STACK >= 2:
        dw0_1 = tl.load(DestW + dw_base + 1, row_ok, other=0.0)[:, None]
    if N_STACK >= 3:
        dw0_2 = tl.load(DestW + dw_base + 2, row_ok, other=0.0)[:, None]
    dw0_l = tl.load(DestW + dw_base + N_STACK, row_ok, other=0.0)[:, None]

    if not IS_LOCAL:
        dw1_base = T64 * N_SRC + dw_base
        dw1_0 = tl.load(DestW + dw1_base, row_ok, other=0.0)[:, None]
        if N_STACK >= 2:
            dw1_1 = tl.load(DestW + dw1_base + 1, row_ok, other=0.0)[:, None]
        if N_STACK >= 3:
            dw1_2 = tl.load(DestW + dw1_base + 2, row_ok, other=0.0)[:, None]
        dw1_l = tl.load(DestW + dw1_base + N_STACK, row_ok, other=0.0)[:, None]

        dw2_base = 2 * T64 * N_SRC + dw_base
        dw2_0 = tl.load(DestW + dw2_base, row_ok, other=0.0)[:, None]
        if N_STACK >= 2:
            dw2_1 = tl.load(DestW + dw2_base + 1, row_ok, other=0.0)[:, None]
        if N_STACK >= 3:
            dw2_2 = tl.load(DestW + dw2_base + 2, row_ok, other=0.0)[:, None]
        dw2_l = tl.load(DestW + dw2_base + N_STACK, row_ok, other=0.0)[:, None]

    mw_base = rows64 * 2
    mw0_0 = tl.load(MsgW + mw_base, row_ok, other=0.0)[:, None]
    mw0_1 = tl.load(MsgW + mw_base + 1, row_ok, other=0.0)[:, None]
    mw1_0 = tl.load(MsgW + T64 * 2 + mw_base, row_ok, other=0.0)[:, None]
    mw1_1 = tl.load(MsgW + T64 * 2 + mw_base + 1, row_ok, other=0.0)[:, None]
    mw2_0 = tl.load(MsgW + 2 * T64 * 2 + mw_base, row_ok, other=0.0)[:, None]
    mw2_1 = tl.load(MsgW + 2 * T64 * 2 + mw_base + 1, row_ok, other=0.0)[:, None]

    s_w_stride: tl.constexpr = W * R
    out_s_stride = T64 * W

    for start in tl.range(first, first + COLS, BLOCK_N, num_stages=1):
        cols = start + tl.arange(0, BLOCK_N)
        off = rows64[:, None] * W + cols[None, :]
        x0 = tl.load(B0 + off, row_mask, other=0.0).to(tl.float32)
        xp = tl.load(Partial + off, row_mask, other=0.0).to(tl.float32)
        if IS_LOCAL:
            dest0 = dw0_0 * x0 + dw0_l * xp
            if N_STACK >= 2:
                dest0 = dest0 + dw0_1 * tl.load(B1 + off, row_mask, other=0.0).to(
                    tl.float32
                )
            if N_STACK >= 3:
                dest0 = dest0 + dw0_2 * tl.load(B2 + off, row_mask, other=0.0).to(
                    tl.float32
                )
            dest1 = dest0
            dest2 = dest0
        else:
            dest0 = dw0_0 * x0 + dw0_l * xp
            dest1 = dw1_0 * x0 + dw1_l * xp
            dest2 = dw2_0 * x0 + dw2_l * xp
            if N_STACK >= 2:
                x1 = tl.load(B1 + off, row_mask, other=0.0).to(tl.float32)
                dest0 = dest0 + dw0_1 * x1
                dest1 = dest1 + dw1_1 * x1
                dest2 = dest2 + dw2_1 * x1
            if N_STACK >= 3:
                x2 = tl.load(B2 + off, row_mask, other=0.0).to(tl.float32)
                dest0 = dest0 + dw0_2 * x2
                dest1 = dest1 + dw1_2 * x2
                dest2 = dest2 + dw2_2 * x2

        p0 = tl.load(Prev0 + off, row_mask, other=0.0).to(tl.float32)
        p1 = tl.load(Prev1 + off, row_mask, other=0.0).to(tl.float32)
        w_base = cols[None, :].to(tl.int64) * R + rank[:, None]

        f0 = tl.dot(h0, tl.load(Forget + w_base))
        g0 = tl.dot(h0, tl.load(Gain + w_base))
        out0 = (1.0 - _tanh_approx(f0)) * dest0 + _tanh_approx(g0) * (
            mw0_0 * p0 + mw0_1 * p1
        )
        tl.store(Out + off, out0, row_mask)

        f1 = tl.dot(h1, tl.load(Forget + s_w_stride + w_base))
        g1 = tl.dot(h1, tl.load(Gain + s_w_stride + w_base))
        out1 = (1.0 - _tanh_approx(f1)) * dest1 + _tanh_approx(g1) * (
            mw1_0 * p0 + mw1_1 * p1
        )
        tl.store(Out + out_s_stride + off, out1, row_mask)

        f2 = tl.dot(h2, tl.load(Forget + 2 * s_w_stride + w_base))
        g2 = tl.dot(h2, tl.load(Gain + 2 * s_w_stride + w_base))
        out2 = (1.0 - _tanh_approx(f2)) * dest2 + _tanh_approx(g2) * (
            mw2_0 * p0 + mw2_1 * p1
        )
        tl.store(Out + 2 * out_s_stride + off, out2, row_mask)


@triton.jit
def _ctrl_up_reconstruct_merge_mlp_prefill(
    H,
    Gain,
    Forget,
    B0,
    B1,
    B2,
    Partial,
    Addend,
    Prev0,
    Prev1,
    DestW,
    MsgW,
    Out,
    T,
    N_STACK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COLS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """High-occupancy single-stream controller up-projection + reconstruct-merge for pre-MLP."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    first = tl.program_id(1) * COLS
    rank = tl.arange(0, R)
    row_ok = rows < T
    row_mask = row_ok[:, None]
    rows64 = rows.to(tl.int64)
    N_SRC: tl.constexpr = N_STACK + 1

    h = tl.load(H + rows64[:, None] * R + rank[None, :], row_mask, other=0.0)

    dw_base = rows64 * N_SRC
    dw0 = tl.load(DestW + dw_base, row_ok, other=0.0)[:, None]
    if N_STACK >= 2:
        dw1 = tl.load(DestW + dw_base + 1, row_ok, other=0.0)[:, None]
    if N_STACK >= 3:
        dw2 = tl.load(DestW + dw_base + 2, row_ok, other=0.0)[:, None]
    dwl = tl.load(DestW + dw_base + N_STACK, row_ok, other=0.0)[:, None]

    mw_base = rows64 * 2
    mw0 = tl.load(MsgW + mw_base, row_ok, other=0.0)[:, None]
    mw1 = tl.load(MsgW + mw_base + 1, row_ok, other=0.0)[:, None]

    for start in tl.range(first, first + COLS, BLOCK_N, num_stages=2):
        cols = start + tl.arange(0, BLOCK_N)
        off = rows64[:, None] * W + cols[None, :]
        x0 = tl.load(B0 + off, row_mask, other=0.0).to(tl.float32)
        xp = tl.load(Partial + off, row_mask, other=0.0).to(tl.float32)
        if HAS_ADDEND:
            xp = xp + tl.load(Addend + off, row_mask, other=0.0).to(tl.float32)
        dest = dw0 * x0 + dwl * xp
        if N_STACK >= 2:
            dest = dest + dw1 * tl.load(B1 + off, row_mask, other=0.0).to(tl.float32)
        if N_STACK >= 3:
            dest = dest + dw2 * tl.load(B2 + off, row_mask, other=0.0).to(tl.float32)

        p0 = tl.load(Prev0 + off, row_mask, other=0.0).to(tl.float32)
        p1 = tl.load(Prev1 + off, row_mask, other=0.0).to(tl.float32)
        msg = mw0 * p0 + mw1 * p1

        w_base = cols[None, :].to(tl.int64) * R + rank[:, None]
        f = tl.dot(h, tl.load(Forget + w_base))
        g = tl.dot(h, tl.load(Gain + w_base))
        out = (1.0 - _tanh_approx(f)) * dest + _tanh_approx(g) * msg
        tl.store(Out + off, out, row_mask)


def _prefill_cols(tokens: int) -> int:
    if tokens >= 2048:
        return 384
    if tokens >= 1024:
        return 192
    return 64


def _blocks_ok(blocks, partial) -> bool:
    return all(
        b.is_cuda
        and b.dtype == torch.bfloat16
        and b.device == partial.device
        and b.shape == partial.shape
        for b in blocks
    )


def can_use_attn_res_norm_sm90(
    blocks,
    partial,
    queries,
    norm_w,
    *,
    normalize_values,
    pre_weight=None,
    addend=None,
) -> bool:
    if (
        not normalize_values
        or pre_weight is not None
        or not partial.is_cuda
        or partial.dtype != torch.bfloat16
        or partial.ndim != 2
        or partial.shape[0] <= 0
        or partial.shape[1] != NORM_CTRL_HIDDEN_SIZE
        or not (0 <= len(blocks) <= 4)
        or not _blocks_ok(blocks, partial)
        or (
            addend is not None
            and (
                not addend.is_cuda
                or addend.dtype != torch.bfloat16
                or addend.device != partial.device
                or addend.shape != partial.shape
            )
        )
        or not queries.is_cuda
        or queries.dtype != torch.float32
        or queries.device != partial.device
        or queries.ndim not in (1, 2)
        or queries.shape[-1] != NORM_CTRL_HIDDEN_SIZE
        or norm_w is None
        or not norm_w.is_cuda
        or norm_w.dtype != torch.bfloat16
        or norm_w.device != partial.device
        or norm_w.ndim not in (1, 2)
        or norm_w.shape[-1] != NORM_CTRL_HIDDEN_SIZE
        or not current_arch().is_sm(9, 0)
        or is_batch_invariant_mode_enabled()
    ):
        return False
    num_q = 1 if queries.ndim == 1 else queries.shape[0]
    num_nw = 1 if norm_w.ndim == 1 else norm_w.shape[0]
    return num_q in (1, 3) and num_nw == num_q


def can_use_loop_ctrl_sm90(
    blocks,
    partial,
    prev_blocks,
    ctrl_weights,
    norm_w,
    gate_rank,
    *,
    normalize_values,
    addend=None,
) -> bool:
    if (
        not normalize_values
        or ctrl_weights is None
        or norm_w is None
        or not partial.is_cuda
        or partial.dtype != torch.bfloat16
        or partial.ndim != 2
        or partial.shape[0] <= 0
        or partial.shape[1] != NORM_CTRL_HIDDEN_SIZE
        or gate_rank != NORM_CTRL_GATE_RANK
        or not (1 <= len(blocks) <= 3)
        or len(prev_blocks) != 2
        or not _blocks_ok(blocks, partial)
        or not _blocks_ok(prev_blocks, partial)
        or (
            addend is not None
            and (
                not addend.is_cuda
                or addend.dtype != torch.bfloat16
                or addend.device != partial.device
                or addend.shape != partial.shape
            )
        )
        or not norm_w.is_cuda
        or norm_w.dtype != torch.bfloat16
        or norm_w.device != partial.device
        or not all(
            w.is_cuda and w.dtype == torch.bfloat16 and w.device == partial.device
            for w in ctrl_weights
        )
        or not current_arch().is_sm(9, 0)
        or is_batch_invariant_mode_enabled()
    ):
        return False
    return True


def _pad_blocks(blocks, max_blocks: int, *, min_blocks: int = 0):
    if not (min_blocks <= len(blocks) <= max_blocks):
        raise ValueError(
            f"expected between {min_blocks} and {max_blocks} blocks, got {len(blocks)}"
        )
    blocks_c = [b.contiguous() for b in blocks]
    while len(blocks_c) < max_blocks:
        blocks_c.append(None)
    return tuple(blocks_c)


def attn_res_norm_bf16(
    blocks,
    partial,
    addend,
    scaled_queries,
    norm_w,
    *,
    eps=1e-6,
    norm_eps=1e-6,
):
    b0, b1, b2, b3 = _pad_blocks(blocks, 4)
    q = scaled_queries.unsqueeze(0) if scaled_queries.ndim == 1 else scaled_queries
    q = q.contiguous()
    nw = norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w
    nw = nw.contiguous()
    partial_c = partial.contiguous()
    addend_c = addend.contiguous() if addend is not None else None
    num_q = q.shape[0]
    tokens, width = partial_c.shape
    out = torch.empty(
        (num_q, tokens, width), dtype=torch.bfloat16, device=partial_c.device
    )
    if tokens:
        _module().attn_res_norm_bf16(
            b0,
            b1,
            b2,
            b3,
            partial_c,
            addend_c,
            q,
            nw,
            out,
            float(eps),
            float(norm_eps),
        )
    return out


def loop_pre_attn_rmsnorm(
    blocks,
    partial,
    attn_q,
    prev_blocks,
    cross_q,
    ctrl_weights,
    norm_w,
    *,
    is_local,
    eps=1e-6,
    norm_eps=1e-6,
):
    b0, b1, b2 = _pad_blocks(blocks, 3, min_blocks=1)
    n_stack = len(blocks)
    if len(prev_blocks) != 2:
        raise ValueError(
            f"loop_pre_attn_rmsnorm requires exactly 2 prev_blocks, got {len(prev_blocks)}"
        )
    partial_c = partial.contiguous()
    tokens, width = partial_c.shape
    dev = partial_c.device
    out = torch.empty((3, tokens, width), dtype=torch.bfloat16, device=dev)
    if tokens == 0:
        return out, torch.empty((0, 2), dtype=torch.float32, device=dev)

    q_attn = attn_q.unsqueeze(0) if attn_q.ndim == 1 else attn_q
    q_attn = q_attn.contiguous()
    q_cross = cross_q.contiguous()
    prev0, prev1 = prev_blocks[0].contiguous(), prev_blocks[1].contiguous()
    q_streams = 1 if is_local else 3

    dest_w = torch.empty(
        (q_streams, tokens, n_stack + 1), dtype=torch.float32, device=dev
    )
    msg_w = torch.empty((4, tokens, 2), dtype=torch.float32, device=dev)

    mod = _module()
    down, gain, forget = ctrl_weights
    down_3 = down[:3].contiguous()
    gain_3 = gain[:3].contiguous()
    forget_3 = forget[:3].contiguous()
    nw = (norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w).contiguous()

    if tokens <= NORM_CTRL_DECODE_MAX_TOKENS:
        norm_dest = torch.empty(
            (q_streams, tokens, width), dtype=torch.bfloat16, device=dev
        )
        norm_msg = torch.empty((3, tokens, width), dtype=torch.bfloat16, device=dev)
        mod.loop_pre_attn_s1(
            b0,
            b1,
            b2,
            partial_c,
            q_attn,
            prev0,
            prev1,
            q_cross,
            dest_w,
            msg_w,
            norm_dest,
            norm_msg,
            1 if is_local else 0,
            float(eps),
        )
        h_buf = torch.empty(
            (3, tokens, NORM_CTRL_GATE_RANK), dtype=torch.bfloat16, device=dev
        )
        mod.ctrl_down_decode(norm_dest, norm_msg, down_3, h_buf, 1 if is_local else 0)
        del norm_dest, norm_msg
        fg_buf = torch.empty((3, tokens, 2 * width), dtype=torch.float32, device=dev)
        mod.ctrl_up_merge_rmsnorm(
            b0,
            b1,
            b2,
            partial_c,
            None,
            prev0,
            prev1,
            dest_w,
            msg_w[:3],
            h_buf,
            gain_3,
            forget_3,
            nw,
            fg_buf,
            out,
            1 if is_local else 0,
            float(norm_eps),
        )
        return out, msg_w[3]

    cat_3x = torch.empty((3, tokens, 2 * width), dtype=torch.bfloat16, device=dev)
    mod.loop_pre_attn_s1(
        b0,
        b1,
        b2,
        partial_c,
        q_attn,
        prev0,
        prev1,
        q_cross,
        dest_w,
        msg_w,
        cat_3x,
        None,
        1 if is_local else 0,
        float(eps),
    )
    h_buf = torch.bmm(cat_3x, down_3.transpose(1, 2))
    del cat_3x

    if tokens <= NORM_CTRL_MEDIUM_MAX_TOKENS:
        fg_buf = torch.empty((3, tokens, 2 * width), dtype=torch.float32, device=dev)
        mod.ctrl_up_merge_rmsnorm(
            b0,
            b1,
            b2,
            partial_c,
            None,
            prev0,
            prev1,
            dest_w,
            msg_w[:3],
            h_buf,
            gain_3,
            forget_3,
            nw,
            fg_buf,
            out,
            1 if is_local else 0,
            float(norm_eps),
        )
        return out, msg_w[3]

    pdl = is_arch_support_pdl()
    launch = {"launch_pdl": True} if pdl else {}
    cols = _prefill_cols(tokens)
    out_f32 = torch.empty((3, tokens, width), dtype=torch.float32, device=dev)
    _ctrl_up_reconstruct_merge_attn_prefill[(triton.cdiv(tokens, 32), width // cols)](
        h_buf,
        gain_3,
        forget_3,
        b0,
        b1 if b1 is not None else b0,
        b2 if b2 is not None else b0,
        partial_c,
        prev0,
        prev1,
        dest_w,
        msg_w[:3],
        out_f32,
        tokens,
        N_STACK=n_stack,
        IS_LOCAL=bool(is_local),
        W=width,
        R=NORM_CTRL_GATE_RANK,
        BLOCK_M=32,
        BLOCK_N=64,
        COLS=cols,
        USE_PDL=pdl,
        num_warps=8,
        enable_fp_fusion=False,
        **launch,
    )
    del h_buf, dest_w
    mod.rmsnorm_f32_to_bf16(out_f32, nw, out, float(norm_eps))
    return out, msg_w[3]


def loop_pre_mlp_rmsnorm(
    blocks,
    partial,
    addend,
    mlp_q,
    prev_blocks,
    mlp_msg_w,
    ctrl_weights,
    norm_w,
    *,
    eps=1e-6,
    norm_eps=1e-6,
):
    b0, b1, b2 = _pad_blocks(blocks, 3, min_blocks=1)
    n_stack = len(blocks)
    if len(prev_blocks) != 2:
        raise ValueError(
            f"loop_pre_mlp_rmsnorm requires exactly 2 prev_blocks, got {len(prev_blocks)}"
        )
    partial_c = partial.contiguous()
    addend_c = addend.contiguous() if addend is not None else None
    tokens, width = partial_c.shape
    dev = partial_c.device
    out = torch.empty((1, tokens, width), dtype=torch.bfloat16, device=dev)
    if tokens == 0:
        return out[0]

    q_mlp = (mlp_q.unsqueeze(0) if mlp_q.ndim == 1 else mlp_q).contiguous()
    prev0, prev1 = prev_blocks[0].contiguous(), prev_blocks[1].contiguous()
    mw_c = mlp_msg_w.contiguous()
    dest_w = torch.empty((1, tokens, n_stack + 1), dtype=torch.float32, device=dev)
    cat_1x = torch.empty((1, tokens, 2 * width), dtype=torch.bfloat16, device=dev)

    mod = _module()
    mod.loop_pre_mlp_s1(
        b0,
        b1,
        b2,
        partial_c,
        addend_c,
        q_mlp,
        prev0,
        prev1,
        mw_c,
        dest_w,
        cat_1x,
        float(eps),
    )

    down, gain, forget = ctrl_weights
    sl = slice(3, 4) if down.shape[0] == 4 else slice(0, 1)
    down_1 = down[sl].contiguous()
    gain_1 = gain[sl].contiguous()
    forget_1 = forget[sl].contiguous()
    nw = (norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w).contiguous()

    if tokens <= NORM_CTRL_DECODE_MAX_TOKENS:
        h_buf = torch.empty(
            (1, tokens, NORM_CTRL_GATE_RANK), dtype=torch.bfloat16, device=dev
        )
        mod.ctrl_down_decode(cat_1x, None, down_1, h_buf, 0)
        del cat_1x
    else:
        h_buf = torch.bmm(cat_1x, down_1.transpose(1, 2))
        del cat_1x

    if tokens <= NORM_CTRL_MEDIUM_MAX_TOKENS:
        fg_buf = torch.empty((1, tokens, 2 * width), dtype=torch.float32, device=dev)
        mod.ctrl_up_merge_rmsnorm(
            b0,
            b1,
            b2,
            partial_c,
            addend_c,
            prev0,
            prev1,
            dest_w,
            mw_c.unsqueeze(0),
            h_buf,
            gain_1,
            forget_1,
            nw,
            fg_buf,
            out,
            1,
            float(norm_eps),
        )
        return out[0]

    pdl = is_arch_support_pdl()
    launch = {"launch_pdl": True} if pdl else {}
    cols = _prefill_cols(tokens)
    out_f32 = torch.empty((1, tokens, width), dtype=torch.float32, device=dev)
    _ctrl_up_reconstruct_merge_mlp_prefill[(triton.cdiv(tokens, 32), width // cols)](
        h_buf[0],
        gain_1[0],
        forget_1[0],
        b0,
        b1 if b1 is not None else b0,
        b2 if b2 is not None else b0,
        partial_c,
        addend_c if addend_c is not None else partial_c,
        prev0,
        prev1,
        dest_w[0],
        mw_c,
        out_f32[0],
        tokens,
        N_STACK=n_stack,
        HAS_ADDEND=addend_c is not None,
        W=width,
        R=NORM_CTRL_GATE_RANK,
        BLOCK_M=32,
        BLOCK_N=64,
        COLS=cols,
        USE_PDL=pdl,
        num_warps=8,
        enable_fp_fusion=False,
        **launch,
    )
    del h_buf, dest_w
    mod.rmsnorm_f32_to_bf16(out_f32, nw, out, float(norm_eps))
    return out[0]
