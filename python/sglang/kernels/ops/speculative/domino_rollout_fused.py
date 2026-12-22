"""Dense steps of the Domino transformer corrector's rollout, fused.

A corrector block (``sglang.srt.speculative.domino_corrector``) is twelve
launches per slot on a few rows. Here it is six: ``corrector_norm_gemm`` runs an
out-projection residual, the next RMSNorm and the next GEMM, with the MLP's
SiLU-and-mul as an epilogue; ``corrector_residual`` is the down projection; the
two attentions are unchanged. ``corrector_head_correction`` is the output head's
input for a slot.

Coverage: BF16 streams of at most ``MAX_TILED_ROWS`` rows and a power-of-two
width in [``MIN_WIDTH``, ``MAX_WIDTH``]. Sums accumulate in FP32 and round to BF16
where the unfused ops store, but in another order than their GEMMs, so a result
can differ from theirs in the last BF16 place.
"""

import functools

import torch
import triton
import triton.language as tl

# Automatic dispatch covers one tile. AgentX can opt into a grid of tiles
# for up to 256 requests (two streams each).
MAX_ROWS = 16
_TILE_ROWS = MAX_ROWS
MAX_TILED_ROWS = 512
# The GEMM tiles are 64 wide.
MIN_WIDTH = 64
# A program holds the whole [MAX_ROWS, width] residual: at width 1024 it no longer
# fits a launch's shared memory.
MAX_WIDTH = 512
_K_TILE = 64
# At width 512 the residual norm-GEMM needs up to 139,232 B of shared memory.
_WIDE_WIDTH = 512
_WIDE_SHARED_MEM = 136 * 1024


@functools.cache
def max_width(device_index: int) -> int:
    """The widest streams the launches cover on a GPU."""
    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    shared_mem = properties["max_shared_mem"]
    return _WIDE_WIDTH if shared_mem >= _WIDE_SHARED_MEM else _WIDE_WIDTH // 2


@triton.jit
def _norm_gemm_kernel(
    X,  # [x_rows, WIDTH] the streams before the residual
    RES_IN,  # [rows, RES_WIDTH] the out-projection input
    W_RES,  # [RES_WIDTH, WIDTH] input-major
    X_OUT,  # [rows, WIDTH] the streams after the residual
    NORM_W,  # [WIDTH]
    W_OUT,  # [WIDTH, OUT_WIDTH] input-major
    OUT,  # [rows, OUT_WIDTH], or [rows, OUT_WIDTH // 2] with ACT
    rows,
    x_row_stride,
    x_row_offset,
    TOKEN_TABLE,  # with HAS_GATHER: [vocab, WIDTH]
    PREVIOUS,  # [requests] token ids, previous_stride apart
    previous_stride,
    SLOT_IN,  # request b, stream s at SLOT_IN + b * slot_request_stride + s * WIDTH
    slot_request_stride,
    EPS: tl.constexpr,
    WIDTH: tl.constexpr,
    RES_WIDTH: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    OUT_TILE: tl.constexpr,
    K_TILE: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_GATHER: tl.constexpr,
    ACT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = (row < rows)[:, None]
    col = tl.arange(0, WIDTH)
    # Every program derives the same streams, so only program 0 stores them.
    if HAS_GATHER:
        request = row // 2
        token = tl.load(
            PREVIOUS + request * previous_stride, mask=row < rows, other=0
        ).to(tl.int64)
        token_in = tl.load(
            TOKEN_TABLE + token[:, None] * WIDTH + col[None, :],
            mask=row_mask,
            other=0.0,
        )
        slot_in = tl.load(
            SLOT_IN
            + request[:, None] * slot_request_stride
            + (row % 2)[:, None] * WIDTH
            + col[None, :],
            mask=row_mask,
            other=0.0,
        )
        x = (token_in.to(tl.float32) + slot_in.to(tl.float32)).to(X.dtype.element_ty)
        if pid == 0:
            tl.store(X + row[:, None] * WIDTH + col[None, :], x, mask=row_mask)
    else:
        x = tl.load(
            X + x_row_offset + row[:, None] * x_row_stride + col[None, :],
            mask=row_mask,
            other=0.0,
        )
    if HAS_RES:
        acc = tl.zeros([BLOCK_ROWS, WIDTH], tl.float32)
        for k_start in range(0, RES_WIDTH, K_TILE):
            k = k_start + tl.arange(0, K_TILE)
            res_in = tl.load(
                RES_IN + row[:, None] * RES_WIDTH + k[None, :], mask=row_mask, other=0.0
            )
            w_res = tl.load(W_RES + k[:, None] * WIDTH + col[None, :])
            acc = tl.dot(res_in, w_res, acc)
        # addmm_ rounds the sum of the product and the streams once.
        x = (acc + x.to(tl.float32)).to(X_OUT.dtype.element_ty)
        if pid == 0:
            tl.store(X_OUT + row[:, None] * WIDTH + col[None, :], x, mask=row_mask)
    x_wide = x.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x_wide * x_wide, axis=1) / WIDTH + EPS)
    norm_weight = tl.load(NORM_W + col).to(tl.float32)
    normed = ((x_wide * inv_rms[:, None]) * norm_weight[None, :]).to(X.dtype.element_ty)
    out_col = pid * OUT_TILE + tl.arange(0, OUT_TILE)
    w_out = W_OUT + col[:, None] * OUT_WIDTH + out_col[None, :]
    if ACT:
        half: tl.constexpr = OUT_WIDTH // 2
        # The unfused GEMM stores gate and up in the activation dtype.
        gate = tl.dot(normed, tl.load(w_out)).to(OUT.dtype.element_ty).to(tl.float32)
        up = tl.dot(normed, tl.load(w_out + half)).to(OUT.dtype.element_ty)
        out = gate / (1.0 + tl.exp(-gate)) * up.to(tl.float32)
        tl.store(
            OUT + row[:, None] * half + out_col[None, :],
            out.to(OUT.dtype.element_ty),
            mask=row_mask,
        )
    else:
        out = tl.dot(normed, tl.load(w_out))
        tl.store(
            OUT + row[:, None] * OUT_WIDTH + out_col[None, :],
            out.to(OUT.dtype.element_ty),
            mask=row_mask,
        )


@triton.jit
def _residual_kernel(
    X,  # [rows, WIDTH], updated in place: each program owns a column tile
    RES_IN,  # [rows, RES_WIDTH]
    W_RES,  # [RES_WIDTH, WIDTH] input-major
    rows,
    WIDTH: tl.constexpr,
    RES_WIDTH: tl.constexpr,
    OUT_TILE: tl.constexpr,
    K_TILE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = (row < rows)[:, None]
    out_col = tl.program_id(0) * OUT_TILE + tl.arange(0, OUT_TILE)
    acc = tl.zeros([BLOCK_ROWS, OUT_TILE], tl.float32)
    for k_start in range(0, RES_WIDTH, K_TILE):
        k = k_start + tl.arange(0, K_TILE)
        res_in = tl.load(
            RES_IN + row[:, None] * RES_WIDTH + k[None, :], mask=row_mask, other=0.0
        )
        w_res = tl.load(W_RES + k[:, None] * WIDTH + out_col[None, :])
        acc = tl.dot(res_in, w_res, acc)
    x_ptr = X + row[:, None] * WIDTH + out_col[None, :]
    x = tl.load(x_ptr, mask=row_mask, other=0.0).to(tl.float32)
    tl.store(x_ptr, (acc + x).to(X.dtype.element_ty), mask=row_mask)


@triton.jit
def _head_correction_kernel(
    STREAMS,  # [requests, NUM_STREAMS, WIDTH]; last stream is read
    NORM_W,  # [WIDTH]
    HIDDEN_PART,  # request b at HIDDEN_PART + b * hidden_part_stride, [EMB] FP32
    hidden_part_stride,
    STATE_T,  # state_t[k, e] at STATE_T + k * state_row_stride + e * state_col_stride
    state_row_stride,
    state_col_stride,
    OUT,  # [requests, EMB] FP32
    EPS: tl.constexpr,
    WIDTH: tl.constexpr,
    EMB: tl.constexpr,
    EMB_TILE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
):
    request = tl.program_id(0)
    emb = tl.program_id(1) * EMB_TILE + tl.arange(0, EMB_TILE)
    col = tl.arange(0, WIDTH)
    stream_idx = request * NUM_STREAMS + (NUM_STREAMS - 1)
    x = tl.load(STREAMS + stream_idx * WIDTH + col).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    state = (x * inv_rms) * tl.load(NORM_W + col).to(tl.float32)
    state_t = tl.load(
        STATE_T + col[:, None] * state_row_stride + emb[None, :] * state_col_stride
    )
    pre = tl.load(HIDDEN_PART + request * hidden_part_stride + emb) + tl.sum(
        state[:, None] * state_t, axis=0
    )
    tl.store(OUT + request * EMB + emb, pre / (1.0 + tl.exp(-pre)))


@triton.jit
def _cand_scores_bf16_kernel(
    UNARY,  # [bs, ..., K] bf16 or fp32, row stride unary_s0
    CAND_W,  # [bs, K, EMB] bf16/fp32 contiguous
    CORR,  # [bs, EMB] fp32 contiguous
    OUT,  # [bs, K] fp32 contiguous
    unary_s0,
    K,
    EMB: tl.constexpr,
    BLOCK_K: tl.constexpr,
    E_TILE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kt = tl.program_id(1)
    k_offs = kt * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    acc = tl.load(UNARY + b * unary_s0 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
    w_base = CAND_W + (b * K + k_offs[:, None].to(tl.int64)) * EMB
    c_base = CORR + b * EMB
    for e_start in range(0, EMB, E_TILE):
        e_offs = e_start + tl.arange(0, E_TILE)
        e_mask = e_offs < EMB
        c = tl.load(c_base + e_offs, mask=e_mask, other=0.0).to(tl.float32)
        w = tl.load(
            w_base + e_offs[None, :],
            mask=k_mask[:, None] & e_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * c[None, :], axis=1)
    tl.store(OUT + b * K + k_offs, acc, mask=k_mask)


def _check_streams(x: torch.Tensor) -> tuple[int, int]:
    rows, width = x.shape
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
    assert 0 < rows <= MAX_TILED_ROWS, rows
    assert (
        MIN_WIDTH <= width <= max_width(x.device.index) and width & (width - 1) == 0
    ), width
    return rows, width


def corrector_norm_gemm(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_out: torch.Tensor,
    *,
    res_in: torch.Tensor | None = None,
    w_res: torch.Tensor | None = None,
    x_out: torch.Tensor | None = None,
    act: bool = False,
    token_table: torch.Tensor | None = None,
    previous: torch.Tensor | None = None,
    slot_inputs: torch.Tensor | None = None,
    x_row_stride: int | None = None,
    x_row_offset: int = 0,
) -> torch.Tensor:
    """``rmsnorm(x) @ w_out``, [rows, out], after an optional update of ``x``.

    With ``res_in`` and ``w_res``, the streams are ``x + res_in @ w_res`` and are
    stored to ``x_out``. With ``token_table`` [vocab, width], ``previous``
    [requests] and ``slot_inputs`` [requests, 2, width], they are
    ``token_table[previous][:, None] + slot_inputs`` and are stored to ``x``. With
    ``act`` the result is the SiLU-and-mul of the product's halves. Weights are
    input-major and contiguous. Optional ``x_row_stride``/``x_row_offset`` select
    a strided row subset of ``x`` (e.g. stream 1 only) without copying.
    """
    x_rows, width = _check_streams(x)
    out_width = w_out.shape[1]
    assert w_out.shape[0] == width and w_out.is_contiguous()
    assert w_out.dtype == x.dtype
    if act:
        out_cols, out_tile = out_width // 2, 32
    else:
        out_cols, out_tile = out_width, 64
    assert out_cols % out_tile == 0, out_width
    has_res, has_gather = res_in is not None, token_table is not None
    assert not (has_res and has_gather)
    if x_row_stride is not None:
        assert has_res and x_out is not None
        rows = res_in.shape[0]
        assert 0 < rows <= x_rows
    else:
        rows = x_rows
        x_row_stride = width
        assert x_row_offset == 0
    out = x.new_empty((rows, out_cols))
    if has_res:
        assert x_out is not x and x_out.shape == (rows, width) and x_out.is_contiguous()
        assert res_in.shape[0] == rows and res_in.is_contiguous()
        assert w_res.shape == (res_in.shape[1], width) and w_res.is_contiguous()
        assert res_in.dtype == w_res.dtype == x_out.dtype == x.dtype
        assert res_in.shape[1] % _K_TILE == 0
    else:
        # Unread without HAS_RES: the kernel only needs pointers of a valid type.
        res_in, w_res, x_out = x, w_out, x
    if has_gather:
        assert token_table.shape[1] == width and token_table.is_contiguous()
        assert slot_inputs.shape == (rows // 2, 2, width) and rows % 2 == 0
        assert slot_inputs.stride()[1:] == (width, 1)
        assert token_table.dtype == slot_inputs.dtype == x.dtype
        assert previous.shape == (rows // 2,) and not previous.dtype.is_floating_point
        previous_stride, slot_request_stride = previous.stride(0), slot_inputs.stride(0)
    else:
        token_table, previous, slot_inputs = x, x, x
        previous_stride = slot_request_stride = 0
    _norm_gemm_kernel[(out_cols // out_tile, triton.cdiv(rows, _TILE_ROWS))](
        x,
        res_in,
        w_res,
        x_out,
        norm_weight,
        w_out,
        out,
        rows,
        x_row_stride,
        x_row_offset,
        token_table,
        previous,
        previous_stride,
        slot_inputs,
        slot_request_stride,
        EPS=eps,
        WIDTH=width,
        RES_WIDTH=res_in.shape[1],
        OUT_WIDTH=out_width,
        OUT_TILE=out_tile,
        K_TILE=_K_TILE,
        HAS_RES=has_res,
        HAS_GATHER=has_gather,
        ACT=act,
        BLOCK_ROWS=_TILE_ROWS,
        num_warps=4,
    )
    return out


def corrector_residual(
    x: torch.Tensor, res_in: torch.Tensor, w_res: torch.Tensor
) -> None:
    """``x += res_in @ w_res`` in place, rounded once; ``w_res`` is input-major."""
    rows, width = _check_streams(x)
    assert res_in.shape[0] == rows and res_in.is_contiguous()
    assert w_res.shape == (res_in.shape[1], width) and w_res.is_contiguous()
    assert res_in.dtype == w_res.dtype == x.dtype and res_in.shape[1] % _K_TILE == 0
    out_tile = 32
    _residual_kernel[(width // out_tile, triton.cdiv(rows, _TILE_ROWS))](
        x,
        res_in,
        w_res,
        rows,
        WIDTH=width,
        RES_WIDTH=res_in.shape[1],
        OUT_TILE=out_tile,
        K_TILE=_K_TILE,
        BLOCK_ROWS=_TILE_ROWS,
        num_warps=4,
    )


def corrector_head_correction(
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hidden_part: torch.Tensor,
    state_t: torch.Tensor,
) -> torch.Tensor:
    """``silu(hidden_part + rmsnorm(streams[:, -1].float()) @ state_t)``, [requests,
    emb] FP32: the output head's correction input for a slot."""
    bs, num_streams, width = streams.shape
    emb = state_t.shape[1]
    assert streams.is_cuda and streams.is_contiguous() and num_streams in (1, 2)
    assert width & (width - 1) == 0 and state_t.shape[0] == width
    assert state_t.dtype == hidden_part.dtype == torch.float32
    assert hidden_part.shape == (bs, emb) and hidden_part.stride(1) == 1
    emb_tile = 64 if emb % 64 == 0 else emb
    assert emb_tile & (emb_tile - 1) == 0, emb
    out = torch.empty((bs, emb), dtype=torch.float32, device=streams.device)
    _head_correction_kernel[(bs, emb // emb_tile)](
        streams,
        norm_weight,
        hidden_part,
        hidden_part.stride(0),
        state_t,
        state_t.stride(0),
        state_t.stride(1),
        out,
        EPS=eps,
        WIDTH=width,
        EMB=emb,
        EMB_TILE=emb_tile,
        NUM_STREAMS=num_streams,
        num_warps=4,
    )
    return out


def corrector_cand_scores_bf16(
    unary_scores_slot: torch.Tensor,
    candidate_weight: torch.Tensor,
    correction: torch.Tensor,
) -> torch.Tensor:
    """Compute ``unary_scores_slot.float() + candidate_weight.float() @ correction``
    in FP32 while keeping ``candidate_weight`` [bs, K, emb] in BF16 (halving HBM
    bandwidth and eliminating the per-step 50 MB FP32 cast).
    """
    bs, k, emb = candidate_weight.shape
    assert unary_scores_slot.is_cuda and unary_scores_slot.shape == (bs, k)
    assert unary_scores_slot.stride(1) == 1
    assert candidate_weight.is_cuda and candidate_weight.is_contiguous()
    assert correction.is_cuda and correction.is_contiguous()
    assert correction.shape == (bs, emb) and correction.dtype == torch.float32
    out = torch.empty((bs, k), dtype=torch.float32, device=candidate_weight.device)
    if bs and k:
        block_k = 64
        e_tile = min(64, triton.next_power_of_2(emb))
        _cand_scores_bf16_kernel[(bs, triton.cdiv(k, block_k))](
            unary_scores_slot,
            candidate_weight,
            correction,
            out,
            unary_scores_slot.stride(0),
            k,
            EMB=emb,
            BLOCK_K=block_k,
            E_TILE=e_tile,
            num_warps=4,
        )
    return out
