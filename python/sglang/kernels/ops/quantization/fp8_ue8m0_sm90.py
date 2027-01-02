"""SM90 fused UE8M0 per-token-group FP8 activation quantization for TMA-aligned GEMM.

Produces FP8 E4M3FN activations alongside FP32 power-of-two (UE8M0) scales stored
directly in column-major 4-element TMA-aligned layout ``(G, ceil(M/4)*4).t()[:M]``
expected by Hopper SM90 DeepGEMM / FlashInfer block-scale GEMM kernels.

Numerical contract for finite BF16 inputs, targeting bitwise parity with SGLang's
CUDA ``per_token_group_quant_8bit_v2`` reference:
- Group size: 128 along K (arbitrary ``K = 128 * G``, ``G >= 1``).
- Floor: ``max(amax, float32(1e-10))`` in FP32.
- Ceiling power-of-two scale computed via IEEE-754 exponent/mantissa bit-ops on
  ``amax * float32(1.0 / 448.0)`` (exact FP32 bit pattern ``0x3B124925``).
- FP8 E4M3FN downcast with RTNE saturation to ``[-448.0, 448.0]``.
- Tail padding slots ``[M, ceil(M/4)*4)`` in the backing ``(G, ld)`` scale tensor
  are explicitly zeroed inside the same kernel launch by program ``m == M - 1``.
- Non-finite inputs (NaN / +-Inf): clamping ``scale_exp = min(127 + e, 255)``
  prevents ``NaN`` (``e == 129``) from overflowing ``256 << 23`` into ``-0.0``
  (``0x80000000``), and guarding ``e <= 127`` prevents ``127 - e`` from
  underflowing into ``0xFF800000`` (``-Inf``) on ``+-Inf``, setting
  ``inv_scale = 0.0`` while keeping all finite BF16 inputs (``e <= 120``)
  bit-identical.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_GROUP_SIZE = 128
_MAX_CUDA_GRID_Y = 65535


@triton.jit
def _ue128_tma_kernel(X, Q, S):
    g = tl.program_id(0)
    m = tl.program_id(1)
    G = tl.num_programs(0)
    M = tl.num_programs(1)
    ld = (M + 3) & -4

    offsets = (m * G + g) * 128 + tl.arange(0, 128)
    x = tl.load(X + offsets).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-10)
    # Construct exact FP32 bit pattern for 1.0f / 448.0f (0x3B124925) inside JIT
    # so default Triton compilation never touches a non-constexpr Python global.
    inv448 = tl.full((), 0x3B124925, tl.int32).to(tl.float32, bitcast=True)
    v = amax * inv448
    tl.static_assert(v.dtype == tl.float32)
    bits = v.to(tl.int32, bitcast=True)

    exponent = ((bits >> 23) & 255) - 127
    mantissa = bits & 0x007FFFFF
    e = exponent + (mantissa != 0).to(tl.int32)

    # Clamp scale exponent to 255 so NaN (if propagated with e == 129) never
    # overflows (127 + 129) << 23 == 0x80000000 (-0.0), and guard inv_scale on
    # e <= 127 so +-Inf (e == 128) never bitcasts 127 - e to 0xFF800000 (-Inf).
    # All finite BF16/FP32 inputs satisfy e <= 120.
    scale_exp = tl.minimum(127 + e, 255)
    scale = (scale_exp << 23).to(tl.float32, bitcast=True)
    inv_scale = tl.where(
        e <= 127,
        ((127 - e) << 23).to(tl.float32, bitcast=True),
        0.0,
    )

    z = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0)
    q = z.to(tl.float8e4nv, fp_downcast_rounding="rtne")

    tl.store(Q + offsets, q)
    tl.store(S + g * ld + m, scale)

    if m == M - 1:
        pad = M + tl.arange(0, 4)
        tl.store(S + g * ld + pad, 0.0, mask=pad < ld)


def _validate_inputs(x: torch.Tensor, group_size: int) -> tuple[int, int, int, int]:
    if group_size != _GROUP_SIZE:
        raise ValueError(f"Only group_size=128 is supported, got {group_size}.")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D activation tensor, got shape {tuple(x.shape)}.")
    if not x.is_cuda:
        raise ValueError("Expected CUDA tensor for SM90 UE8M0 quantization.")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Expected torch.bfloat16 input, got {x.dtype}.")
    if not x.is_contiguous():
        raise ValueError("Expected contiguous input tensor.")
    m, k = x.shape
    if m > _MAX_CUDA_GRID_Y:
        raise ValueError(f"M={m} exceeds CUDA grid.y limit {_MAX_CUDA_GRID_Y}.")
    if k <= 0 or k % _GROUP_SIZE != 0:
        raise ValueError(f"K must be a positive multiple of 128, got K={k}.")
    if m * k >= 2**31:
        raise ValueError(
            f"Input element count M*K={m * k} exceeds int32 indexing bound."
        )
    g = k // _GROUP_SIZE
    ld = (m + 3) & -4
    return m, k, g, ld


def _launch_ue128_tma(
    x: torch.Tensor,
    output_q: torch.Tensor,
    output_s_backing: torch.Tensor,
) -> None:
    m, k = x.shape
    if m == 0:
        return
    g = k // _GROUP_SIZE
    with torch.cuda.device(x.device):
        _ue128_tma_kernel[(g, m)](
            x,
            output_q,
            output_s_backing,
            num_warps=1,
            num_stages=1,
        )


def _is_missing_module(exc: ModuleNotFoundError, target: str) -> bool:
    return bool(exc.name) and (target == exc.name or target.startswith(exc.name + "."))


def _build_custom_op():
    """Register mutable-output custom op (preferring SGLang's helper when installed)."""
    _custom_op_mod = "sglang.srt.utils.custom_op"
    try:
        from sglang.srt.utils.custom_op import register_custom_op  # type: ignore
    except ModuleNotFoundError as exc:
        if not _is_missing_module(exc, _custom_op_mod):
            raise
        register_custom_op = None

    if register_custom_op is not None:

        @register_custom_op(
            op_name="per_token_group_quant_fp8_ue8m0_tma_out",
            mutates_args=["output_q", "output_s_backing"],
        )
        def _op(
            x: torch.Tensor,
            output_q: torch.Tensor,
            output_s_backing: torch.Tensor,
        ) -> None:
            _launch_ue128_tma(x, output_q, output_s_backing)

        return _op

    @torch.library.custom_op(
        "sglang_sm90::per_token_group_quant_fp8_ue8m0_tma_out",
        mutates_args=("output_q", "output_s_backing"),
    )
    def _op(
        x: torch.Tensor,
        output_q: torch.Tensor,
        output_s_backing: torch.Tensor,
    ) -> None:
        _launch_ue128_tma(x, output_q, output_s_backing)

    @_op.register_fake
    def _op_fake(
        x: torch.Tensor,
        output_q: torch.Tensor,
        output_s_backing: torch.Tensor,
    ) -> None:
        return None

    return _op


_ue128_tma_op = _build_custom_op()


def per_token_group_quant_fp8_ue8m0_tma(
    x: torch.Tensor,
    group_size: int = _GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 activations ``(M, K)`` to FP8 E4M3FN with TMA-aligned UE8M0 scales.

    Returns ``(q, s_tma)`` where:
    - ``q`` has shape ``(M, K)`` and dtype ``torch.float8_e4m3fn``.
    - ``s_tma`` is a column-major view ``backing.t()[:M]`` of shape ``(M, K // 128)``,
      stride ``(1, ceil(M / 4) * 4)``, dtype ``torch.float32``, with all tail padding
      slots ``[M, ld)`` deterministically zeroed.
    """
    m, k, g, ld = _validate_inputs(x, group_size)
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s_backing = torch.empty((g, ld), device=x.device, dtype=torch.float32)
    if m > 0:
        _ue128_tma_op(x, q, s_backing)
    return q, s_backing.t()[:m]
