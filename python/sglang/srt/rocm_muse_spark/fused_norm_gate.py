"""Fused RMS-norm + sigmoid gate operation.

Fuses the pattern (when both are enabled):
    x_normed = rms_norm(x)  # per-head normalization
    output   = x_normed * sigmoid(g)

Supports all combinations of o_norm and o_gate being enabled/disabled.
Used in MuseSpark1x attention for the output norm + gate path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
    verify_reduce_norm_gate,
)
from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import fused_op_tuning
from sglang.srt.rocm_muse_spark.base_fused_op import BaseFusedOp, FusedOpBackend
from sglang.srt.utils.device import is_gfx95_supported

_is_gfx95 = is_gfx95_supported()
_RMS_NORM_GATE_DEFAULT_LAUNCH = {"block_m": 8, "num_warps": 4}

_USE_TLX_RMSNORM_GATE = envs.kernel_enabled("tlx_rmsnorm_gate")
# MI350X, 16 heads of 64: the two are within noise up to 256 rows; tlx.ops.rmsnorm_gate is 1.07x at 512, 1.28x at
# 2048 and 1.38x at 8192 rows. Both are bitwise equal.
_TLX_RMSNORM_GATE_MIN_ROWS = 512


def _as_grouped_gate_view(
    x: torch.Tensor, gate: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """Return a zero-copy ``[tokens, groups, group_width]`` gate view."""
    assert gate.ndim in (2, 3), "gate must be 2D or 3D"
    if gate.ndim == 2:
        assert gate.shape == x.shape, "flat gate shape must match x"
        gate = gate.unsqueeze(1)
    else:
        assert gate.shape[0] == x.shape[0], "gate token dimension must match x"

    assert gate.stride(-1) == 1, "gate's innermost dimension must be contiguous"
    assert gate.shape[-1] % head_dim == 0, (
        "gate group width must be divisible by head_dim"
    )
    assert gate.shape[1] * gate.shape[2] == x.shape[-1], (
        "grouped gate width must match x"
    )
    return gate


@triton.jit
def _lane_tree_row_sum(v, BLOCK_M: tl.constexpr):
    """Row sums of ``v`` [BLOCK_M, 64] in the order _rms_norm_gate_fwd_kernel's default launch on wave64 reduces
    16-byte-aligned rows (2 values per thread, 32 lanes per row): adjacent pairs, then lane partners t ^ 16, 8, 4, 2,
    1. Every step adds exactly two values, so the order does not depend on this kernel's own launch config."""
    s = tl.sum(tl.reshape(v, (BLOCK_M, 32, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (BLOCK_M, 2, 16)), axis=1)
    s = tl.sum(tl.reshape(s, (BLOCK_M, 2, 8)), axis=1)
    s = tl.sum(tl.reshape(s, (BLOCK_M, 2, 4)), axis=1)
    s = tl.sum(tl.reshape(s, (BLOCK_M, 2, 2)), axis=1)
    return tl.sum(s, axis=1)


@triton.jit
def _rms_norm_gate_fwd_kernel(
    X,  # [N, D] input (contiguous, row-stride = D)
    G,  # [T, groups, heads_per_group*D] gate values
    Y,  # [N, D] output
    W,  # [D] optional weight (effective weight, already adjusted for zcg)
    eps,
    N,  # total rows = tokens * H
    H,  # number of heads (for mapping kernel row to g indices)
    stride_g0,  # stride between gate tokens
    stride_g1,  # stride between gate groups
    SRC_ROWS,  # with SRC_WORLD: rows per source block of X
    HEADS_PER_GROUP: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_GATE: tl.constexpr,
    SRC_WORLD: tl.constexpr,
):
    # BLOCK_M (token, head) rows per program; fp32 RMS reduction over head_dim.
    # SRC_WORLD > 0: X is [SRC_WORLD, SRC_ROWS] token blocks and output token t = r * SRC_WORLD + w reads X token
    # w * SRC_ROWS + r (the Ulysses head-major result written token-major).
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < N
    cols = tl.arange(0, BD)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]

    x_rows = rows
    if SRC_WORLD > 0:
        token = rows // H
        x_rows = ((token % SRC_WORLD) * SRC_ROWS + token // SRC_WORLD) * H + rows % H
    x = tl.load(X + x_rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(
        tl.float32
    )

    if HAS_NORM:
        var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
        rstd = 1.0 / tl.sqrt(var + eps)
        x = x * rstd[:, None]
        if HAS_WEIGHT:
            w = tl.load(W + cols, mask=col_mask).to(tl.float32)
            x = x * w[None, :]

    # The canonical grouped gate view may be strided between tokens and groups.
    if HAS_GATE:
        token_idx = rows // H
        head_idx = rows % H
        group_idx = head_idx // HEADS_PER_GROUP
        head_in_group = head_idx % HEADS_PER_GROUP
        head_offset = group_idx * stride_g1 + head_in_group * D
        g = tl.load(
            G + token_idx[:, None] * stride_g0 + head_offset[:, None] + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        x = x * tl.sigmoid(g)

    tl.store(Y + rows[:, None] * D + cols[None, :], x, mask=mask)


@triton.jit
def _rms_norm_gate_quant_fp8_kernel(
    X,  # [W, M, HPW * D] Ulysses output all-to-all result (contiguous)
    G,  # [W, M, HPW * D] kept gate, contiguous rows
    XQ,  # [M, W * HPW * D] FP8 e4m3
    XS,  # [M] FP32
    eps,
    M,
    stride_gw,
    stride_gm,
    WB: tl.constexpr,
    HPW: tl.constexpr,
    D: tl.constexpr,
):
    # One token row: its W * HPW heads, each normed and gated exactly as _rms_norm_gate_fwd_kernel's default launch
    # (_lane_tree_row_sum), rounded to BF16, then quantized per row as fp8_prefill_gemm._quantize_rows_kernel does.
    r = tl.program_id(0)
    j = tl.arange(0, WB * HPW)
    c = tl.arange(0, D)
    w = (j // HPW).to(tl.int64)
    h = j % HPW
    live = (r < M) & (j < WB * HPW)
    x = tl.load(
        X
        + w[:, None] * M * HPW * D
        + r.to(tl.int64) * HPW * D
        + h[:, None] * D
        + c[None, :]
    ).to(tl.float32)
    squares = tl.where(live[:, None], x * x, 0.0)
    var = _lane_tree_row_sum(squares, WB * HPW) / D
    rstd = 1.0 / tl.sqrt(var + eps)
    x = x * rstd[:, None]
    g = tl.load(
        G
        + w[:, None] * stride_gw
        + r.to(tl.int64) * stride_gm
        + h[:, None] * D
        + c[None, :]
    ).to(tl.float32)
    x = (x * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-20)
    scale = tl.div_rn(amax, 448.0)
    inv = tl.div_rn(448.0, amax)
    xq = (x * inv).to(tl.float8e4nv)
    tl.store(XQ + r.to(tl.int64) * WB * HPW * D + j[:, None] * D + c[None, :], xq)
    tl.store(XS + r, scale)


def _rms_norm_gate_config(
    n_rows: int,
    num_heads: int,
    head_dim: int,
    gate_stride: int,
    input_dtype: torch.dtype,
    has_norm: bool,
    has_gate: bool,
    has_weight: bool,
    device_index: int,
    *,
    op_name: str = "rms_norm_gate",
) -> tuple[int, int, dict]:
    """Resolve launch parameters for the exact norm-gate input layout."""
    cfg = fused_op_tuning.resolve(
        op_name,
        _RMS_NORM_GATE_DEFAULT_LAUNCH,
        device_index=device_index,
        n_rows=n_rows,
        num_heads=num_heads,
        head_dim=head_dim,
        gate_stride=gate_stride,
        input_dtype=str(input_dtype),
        has_norm=has_norm,
        has_gate=has_gate,
        has_weight=has_weight,
    )
    extra = fused_op_tuning.split_extra(cfg, ("block_m", "num_warps"))
    return cfg["block_m"], cfg["num_warps"], extra


class FusedRMSNormGate(BaseFusedOp):
    """Fuses per-head RMS norm and/or sigmoid gate for attention output.

    Supports all four combinations of ``use_o_norm`` and ``use_o_gate``.
    When neither is enabled, acts as identity (reshape only).

    Holds a reference to the ``MuseSpark1xRMSNorm`` module (when present) for
    its config (eps, optional weight).  No additional learnable parameters
    are created.

    The input tensor ``x`` is contiguous. The Triton path normalizes flat and
    rank-grouped gates to the same zero-copy grouped view before execution.
    """

    def __init__(self, o_norm, use_o_gate: bool, head_dim: int):
        self._o_norm = o_norm
        self._use_o_gate = use_o_gate
        self._use_o_norm = o_norm is not None
        self._head_dim = head_dim
        self._eps = o_norm.eps if o_norm is not None else 0.0

        # Cache effective weight once at init (inference-only, weights are frozen).
        if self._use_o_norm and o_norm.has_weight:
            self._effective_weight = o_norm._get_effective_weight()
        else:
            self._effective_weight = None
        # The norm-gate the vendored TLX kernels implement: weightless norm, head dim 64.
        self._tlx_norm_gate = (
            self._use_o_norm
            and use_o_gate
            and self._effective_weight is None
            and head_dim == 64
        )

        super().__init__()

    def _backend_runtime_eligible(self, backend, x, g=None) -> bool:
        # Keep grouped gates on backends that do not materialize a flat copy.
        return (
            g is None
            or g.ndim != 3
            or backend
            in (
                FusedOpBackend.TRITON,
                FusedOpBackend.NATIVE,
                FusedOpBackend.TORCH_COMPILE,
            )
        )

    def tlx_decode_foldable(self, g) -> bool:
        """Whether the TLX paged decode can apply this norm-gate in its reduce: weightless norm, flat BF16 gate,
        head dim 64."""
        return (
            self._tlx_norm_gate
            and g is not None
            and g.ndim == 2
            and g.dtype == torch.bfloat16
            and g.stride(1) == 1
        )

    @property
    def eps(self) -> float:
        return self._eps

    def merges_verify_partials(self) -> bool:
        """Whether ``forward_verify_partials`` serves this op (norm always on, head dim 64)."""
        return self._use_o_norm and self._head_dim == 64

    def forward_verify_partials(
        self, state, x: torch.Tensor, g: torch.Tensor = None
    ) -> torch.Tensor:
        """Norm-gate of the attention output whose split-KV merge the verify kernels deferred (``state``);
        ``x`` is that unwritten output, used for its shape and dtype."""
        if g is not None:
            g = _as_grouped_gate_view(x, g, self._head_dim)
        return verify_reduce_norm_gate(
            state, x.shape, x.dtype, g if self._use_o_gate else None,
            self._eps, self._effective_weight,
        )  # fmt: skip

    def quant_fp8_heads_applies(self, heads: torch.Tensor, gate: torch.Tensor) -> bool:
        """Whether ``forward_quant_fp8_heads`` serves these inputs: norm and gate on, no weight, head dim 64,
        16-byte-aligned contiguous BF16 heads on the Triton backend, and the norm-gate resolving to its default launch on
        gfx950 (wave64): the layout whose row-sum order _lane_tree_row_sum replays."""
        if not (
            _is_gfx95
            and self._use_o_norm
            and self._use_o_gate
            and self._effective_weight is None
            and self._head_dim == 64
            and heads.dim() == 3
            and heads.dtype == torch.bfloat16
            and heads.is_contiguous()
            and heads.data_ptr() % 16 == 0
            and gate.shape == heads.shape
            and gate.dtype == torch.bfloat16
            and gate.stride(-1) == 1
        ):
            return False
        # The tile is one token row's heads: a power-of-two count (128 at TP4 and TP8).
        heads_per_row = heads.shape[0] * heads.shape[2] // 64
        if heads_per_row & (heads_per_row - 1):
            return False
        # _gated_heads passes a flat gate, which every backend accepts.
        flat = heads.view(-1, heads.shape[-1])
        if self._resolve_backend(flat, None) != FusedOpBackend.TRITON:
            return False
        world, rows, width = heads.shape
        launch = _rms_norm_gate_config(
            world * rows * width // 64, width // 64, 64, gate.stride(1), heads.dtype,
            True, True, False, heads.device.index,
        )  # fmt: skip
        default = _RMS_NORM_GATE_DEFAULT_LAUNCH
        return launch == (default["block_m"], default["num_warps"], {})

    def forward_quant_fp8_heads(
        self, heads: torch.Tensor, gate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``quantize_head_rows_fp8`` of the norm-gate of ``heads`` [W, M, HW] with ``gate`` [W, M, HW], in one pass
        (bitwise the two launches; call only when ``quant_fp8_heads_applies``)."""
        w, m, hw = heads.shape
        xq = torch.empty((m, w * hw), device=heads.device, dtype=torch.float8_e4m3fn)
        xs = torch.empty((m,), device=heads.device, dtype=torch.float32)
        if m:
            _rms_norm_gate_quant_fp8_kernel[(m,)](
                heads, gate, xq, xs, self._eps, m, gate.stride(0), gate.stride(1),
                WB=w, HPW=hw // 64, D=64, num_warps=8,
            )  # fmt: skip
        return xq, xs

    def forward_native(
        self,
        x: torch.Tensor,
        g: torch.Tensor = None,
    ) -> torch.Tensor:
        """Reference implementation using existing norm module.

        Args:
            x: ``[T, num_heads * head_dim]`` attention output (flat).
            g: Flat ``[T, H * D]`` or grouped ``[T, G, H/G * D]`` gate values.

        Returns:
            ``[T, num_heads * head_dim]`` output after optional norm and gate.
        """
        output_shape = x.shape
        D = self._head_dim
        if self._use_o_norm:
            x = self._o_norm(x.reshape(-1, D)).reshape(x.shape)
        if self._use_o_gate:
            if g.ndim == 3:
                x = x.reshape(g.shape)
            x = g.sigmoid() * x
        return x.reshape(output_shape)

    def forward_token_major(self, heads: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Norm-gate of the Ulysses output all-to-all result ``heads`` [world, rows, H * D] with its gate ``g``
        [rows, world, H * D] (may be strided over tokens), written token-major as [rows, world * H * D]."""
        world, rows = heads.shape[0], heads.shape[1]
        y = self.forward_triton(
            heads.view(world * rows, -1),
            g.reshape(world * rows, 1, -1),
            src_world=world,
        )
        return y.view(rows, -1)

    def forward_triton(
        self,
        x: torch.Tensor,
        g: torch.Tensor = None,
        src_world: int = 0,
    ) -> torch.Tensor:
        """Triton kernel: fused RMS norm + sigmoid gate in a single pass.

        Args:
            x: ``[T, num_heads * head_dim]`` attention output (flat).
            g: Flat ``[T, H * D]`` or grouped ``[T, G, H/G * D]`` gate values.

        Returns:
            ``[T, num_heads * head_dim]`` output after optional norm and gate.
        """
        D = self._head_dim
        H = x.shape[-1] // D

        assert x.is_contiguous(), "x must be contiguous"
        if (
            _USE_TLX_RMSNORM_GATE
            and x.shape[0] >= _TLX_RMSNORM_GATE_MIN_ROWS
            and self._tlx_norm_gate
            and g is not None
            and g.ndim == 2
        ):
            from sglang.kernels.ops.layernorm.tlx import (
                rmsnorm_gate,
                rmsnorm_gate_supported,
            )

            x_rows = x.view(x.shape[0], -1)
            if rmsnorm_gate_supported(x_rows, g):
                return rmsnorm_gate(x_rows, g, self._eps).view(x.shape)
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        y = torch.empty_like(x_flat)

        has_weight = self._effective_weight is not None
        BD = triton.next_power_of_2(D)
        if g is None:
            stride_g0 = 0
            stride_g1 = 0
            heads_per_group = H
        else:
            g = _as_grouped_gate_view(x, g, D)
            heads_per_group = g.shape[-1] // D
            stride_g0 = g.stride(0)
            stride_g1 = g.stride(1)
        device_index = x.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()

        block_m, num_warps, extra = _rms_norm_gate_config(
            N,
            H,
            D,
            stride_g0,
            x.dtype,
            self._use_o_norm,
            self._use_o_gate,
            has_weight,
            device_index,
        )
        grid = (triton.cdiv(N, block_m),)
        _rms_norm_gate_fwd_kernel[grid](
            X=x_flat,
            G=g,
            Y=y,
            W=self._effective_weight,
            eps=self._eps,
            N=N,
            H=H,
            stride_g0=stride_g0,
            stride_g1=stride_g1,
            HEADS_PER_GROUP=heads_per_group,
            D=D,
            BD=BD,
            BLOCK_M=block_m,
            HAS_WEIGHT=has_weight,
            HAS_NORM=self._use_o_norm,
            HAS_GATE=self._use_o_gate,
            SRC_ROWS=N // H // src_world if src_world else 0,
            SRC_WORLD=src_world,
            num_warps=num_warps,
            **extra,
        )

        return y.reshape(x.shape)
