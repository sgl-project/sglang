"""Dense steps of the Domino transformer corrector's rollout, fused.

Coverage: CUDA, BF16 streams of at most ``MAX_ROWS`` rows and a power-of-two
width in [``MIN_WIDTH``, ``max_width(device)``]. Sums accumulate in FP32 and round
to BF16 where the unfused ops store, but in another order than their GEMMs, so a
result can differ from theirs in the last BF16 place.
"""

import functools

import torch
import triton
import triton.language as tl

# One program holds every row of the streams: 8 requests of 2 streams.
MAX_ROWS = 16
# The GEMM tiles are 64 wide.
MIN_WIDTH = 64
_K_TILE = 64
# A program holds the whole [MAX_ROWS, width] residual in shared memory. At width
# 512 the residual norm-GEMM needs 139,232 B on gfx950 and 135,168 B on sm_90 and
# sm_120, more than gfx942's 64 KB or sm_120's 99 KB per block.
_WIDE_WIDTH = 512
_WIDE_SHARED_MEM = 136 * 1024


@functools.cache
def max_width(device_index: int) -> int:
    """The widest streams the launches cover on a GPU."""
    utils = triton.runtime.driver.active.utils
    shared_mem = utils.get_device_properties(device_index)["max_shared_mem"]
    return _WIDE_WIDTH if shared_mem >= _WIDE_SHARED_MEM else _WIDE_WIDTH // 2


@triton.jit
def _norm_gemm_kernel(
    X,  # [rows, WIDTH] the streams before the residual
    RES_IN,  # [rows, RES_WIDTH] the out-projection input
    W_RES,  # [RES_WIDTH, WIDTH] input-major
    X_OUT,  # [rows, WIDTH] the streams after the residual
    NORM_W,  # [WIDTH]
    W_OUT,  # [WIDTH, OUT_WIDTH] input-major
    OUT,  # [rows, OUT_WIDTH], or [rows, OUT_WIDTH // 2] with ACT
    rows,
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
    row = tl.arange(0, BLOCK_ROWS)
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
        x = tl.load(X + row[:, None] * WIDTH + col[None, :], mask=row_mask, other=0.0)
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
    row = tl.arange(0, BLOCK_ROWS)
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
    STREAMS,  # [requests, 2, WIDTH]; stream 1 is read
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
):
    request = tl.program_id(0)
    emb = tl.program_id(1) * EMB_TILE + tl.arange(0, EMB_TILE)
    col = tl.arange(0, WIDTH)
    x = tl.load(STREAMS + (request * 2 + 1) * WIDTH + col).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    state = (x * inv_rms) * tl.load(NORM_W + col).to(tl.float32)
    state_t = tl.load(
        STATE_T + col[:, None] * state_row_stride + emb[None, :] * state_col_stride
    )
    pre = tl.load(HIDDEN_PART + request * hidden_part_stride + emb) + tl.sum(
        state[:, None] * state_t, axis=0
    )
    tl.store(OUT + request * EMB + emb, pre / (1.0 + tl.exp(-pre)))


def _check_streams(x: torch.Tensor) -> tuple[int, int]:
    rows, width = x.shape
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
    assert 0 < rows <= MAX_ROWS, rows
    assert MIN_WIDTH <= width <= max_width(x.device.index), width
    assert width & (width - 1) == 0, width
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
) -> torch.Tensor:
    """``rmsnorm(x) @ w_out``, [rows, out], after an optional update of ``x``.

    With ``res_in`` and ``w_res``, the streams are ``x + res_in @ w_res`` and are
    stored to ``x_out``. With ``token_table`` [vocab, width], ``previous``
    [requests] and ``slot_inputs`` [requests, 2, width], they are
    ``token_table[previous][:, None] + slot_inputs`` and are stored to ``x``. With
    ``act`` the result is the SiLU-and-mul of the product's halves. Weights are
    input-major and contiguous.
    """
    rows, width = _check_streams(x)
    out_width = w_out.shape[1]
    assert w_out.shape[0] == width and w_out.is_contiguous()
    assert w_out.dtype == x.dtype
    if act:
        out_cols, out_tile = out_width // 2, 32
    else:
        out_cols, out_tile = out_width, 64
    assert out_cols % out_tile == 0, out_width
    out = x.new_empty((rows, out_cols))
    has_res, has_gather = res_in is not None, token_table is not None
    assert not (has_res and has_gather)
    if has_res:
        assert x_out is not x and x_out.shape == x.shape and x_out.is_contiguous()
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
    _norm_gemm_kernel[(out_cols // out_tile,)](
        x,
        res_in,
        w_res,
        x_out,
        norm_weight,
        w_out,
        out,
        rows,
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
        BLOCK_ROWS=MAX_ROWS,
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
    _residual_kernel[(width // out_tile,)](
        x,
        res_in,
        w_res,
        rows,
        WIDTH=width,
        RES_WIDTH=res_in.shape[1],
        OUT_TILE=out_tile,
        K_TILE=_K_TILE,
        BLOCK_ROWS=MAX_ROWS,
        num_warps=4,
    )


def corrector_head_correction(
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hidden_part: torch.Tensor,
    state_t: torch.Tensor,
) -> torch.Tensor:
    """``silu(hidden_part + rmsnorm(streams[:, 1].float()) @ state_t)``, [requests,
    emb] FP32: the output head's correction input for a slot."""
    bs, num_streams, width = streams.shape
    emb = state_t.shape[1]
    assert streams.is_cuda and streams.is_contiguous() and num_streams == 2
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
        num_warps=4,
    )
    return out
