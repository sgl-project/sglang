"""Fused post-norm + residual-add + pre-norm operation.

Fuses the repeated pattern:
    normed_branch = post_norm(branch)
    new_stream    = residual_add(stream, normed_branch)
    output        = pre_norm(new_stream.to(branch_dtype))

This pattern appears twice per decoder layer:
1. post_attn_norm + add_attn + pre_ffn_norm   (intra-layer)
2. post_ffn_norm  + add_ffn  + pre_attn_norm  (cross-layer, deferred)
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import fused_op_tuning
from sglang.srt.rocm_muse_spark.base_fused_op import BaseFusedOp
from sglang.srt.rocm_muse_spark.layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNormWithInputScale,
)

logger = logging.getLogger(__name__)

_USE_TLX_BOUNDARY_NORM = envs.SGLANG_USE_TLX_BOUNDARY_NORM.get()


def _fused_norm_residual_config(
    hidden_size: int,
    m_bucket: int,
    num_tokens: int,
    post_norm_is_input_scale: bool,
) -> tuple[int, int, dict]:
    """Resolve launch parameters for the exact residual-norm shape."""
    cfg = fused_op_tuning.resolve(
        "fused_norm_residual",
        {"num_warps": 8, "num_stages": 1},
        hidden_size=hidden_size,
        m_bucket=m_bucket,
        num_tokens=num_tokens,
        post_norm_is_input_scale=post_norm_is_input_scale,
    )
    extra = fused_op_tuning.split_extra(cfg, ("num_warps", "num_stages"))
    return cfg["num_warps"], cfg["num_stages"], extra


@triton.jit
def _fused_norm_residual_triton_kernel(
    BRANCH,
    STREAM,
    OUTPUT,
    NEW_STREAM_OUT,
    ROUTER_OUT,
    OUT_FP8,
    OUT_SCALE,
    POST_WEIGHT,
    PRE_WEIGHT,
    ALPHA,
    BETA,
    post_norm_eps,
    pre_norm_eps,
    split_stride,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    POST_NORM_IS_INPUT_SCALE: tl.constexpr,
    USE_RESIDUAL_GATE: tl.constexpr,
    RESIDUAL_GATE_CHANNEL_WISE: tl.constexpr,
    POST_NORM_HAS_WEIGHT: tl.constexpr,
    PRE_NORM_HAS_WEIGHT: tl.constexpr,
    HAS_ROUTER: tl.constexpr,
    PRE_NORM_BF16: tl.constexpr,
    M_BUCKET: tl.constexpr,
    HAS_FP8: tl.constexpr,
    BRANCH_SPLITS: tl.constexpr = 1,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if BRANCH_SPLITS == 2:
        # the branch's GEMM handed over its two FP32 split-K partials: the BF16 value its
        # sum kernel (bf16_tiled_small_m_gemm._sum_partials) would have written
        branch = tl.load(BRANCH + row * H + offs, mask=mask, other=0.0) + tl.load(
            BRANCH + split_stride + row * H + offs, mask=mask, other=0.0
        )
        branch = branch.to(tl.bfloat16).to(tl.float32)
    else:
        branch = tl.load(BRANCH + row * H + offs, mask=mask, other=0.0).to(tl.float32)

    if POST_NORM_IS_INPUT_SCALE:
        post_input = branch
        if POST_NORM_HAS_WEIGHT:
            post_weight = tl.load(POST_WEIGHT + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            post_input = (post_input * post_weight).to(tl.bfloat16).to(tl.float32)
        post_sum_sq = tl.sum(tl.where(mask, post_input * post_input, 0.0))
        post_rstd = tl.rsqrt(post_sum_sq / H + post_norm_eps)
        normed_branch = post_input * post_rstd
    else:
        post_sum_sq = tl.sum(tl.where(mask, branch * branch, 0.0))
        post_rstd = tl.rsqrt(post_sum_sq / H + post_norm_eps)
        normed_branch = branch * post_rstd
        if POST_NORM_HAS_WEIGHT:
            post_weight = tl.load(POST_WEIGHT + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            normed_branch = normed_branch * post_weight

    # MuseSpark1x norm modules return the input dtype. Branch tensors are bf16,
    # so preserve the native bf16 round-trip before residual add.
    normed_branch = normed_branch.to(tl.bfloat16).to(tl.float32)

    stream = tl.load(STREAM + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    if USE_RESIDUAL_GATE:
        if RESIDUAL_GATE_CHANNEL_WISE:
            alpha = tl.load(ALPHA + offs, mask=mask, other=0.0).to(tl.float32)
            beta = tl.load(BETA + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            alpha = tl.load(ALPHA).to(tl.float32)
            beta = tl.load(BETA).to(tl.float32)
        new_stream = alpha * stream + beta * normed_branch
    else:
        new_stream = stream + normed_branch

    tl.store(NEW_STREAM_OUT + row * H + offs, new_stream, mask=mask)

    pre_input = new_stream
    if PRE_NORM_BF16:
        pre_input = pre_input.to(tl.bfloat16).to(tl.float32)

    pre_sum_sq = tl.sum(tl.where(mask, pre_input * pre_input, 0.0))
    pre_rstd = tl.rsqrt(pre_sum_sq / H + pre_norm_eps)
    normed = pre_input * pre_rstd
    if PRE_NORM_HAS_WEIGHT:
        pre_weight = tl.load(PRE_WEIGHT + offs, mask=mask, other=0.0).to(tl.float32)
        normed = normed * pre_weight

    if PRE_NORM_BF16:
        normed = normed.to(tl.bfloat16).to(tl.float32)

    tl.store(OUTPUT + row * H + offs, normed, mask=mask)
    if HAS_ROUTER:
        tl.store(ROUTER_OUT + row * H + offs, normed, mask=mask)
    if HAS_FP8:
        # per-row FP8 e4m3 copy for the next layer's FP8 QKV GEMM (448 = e4m3 max)
        scale = tl.maximum(tl.max(tl.where(mask, tl.abs(normed), 0.0)), 1e-20) / 448.0
        tl.store(
            OUT_FP8 + row * H + offs, (normed / scale).to(tl.float8e4nv), mask=mask
        )
        tl.store(OUT_SCALE + row, scale)


# ---------------------------------------------------------------------------
# JIT compilation for the CUDA C kernel
# ---------------------------------------------------------------------------
class FusedPostNormResidualPreNorm(BaseFusedOp):
    """Fuses: post_norm(branch) + residual_add(stream, normed) + pre_norm(new_stream).

    Backends:
    - ``forward_native``: sequential PyTorch calls (reference implementation).
    - ``forward_torch_compile``: ``torch.compile``'d native.
    - ``forward_triton``: the fused kernel.
    """

    def __init__(self, post_norm, residual_add, pre_norm):
        # Store module references (weights are owned by the decoder layer module tree)
        self._post_norm = post_norm
        self._residual_add = residual_add
        self._pre_norm = pre_norm

        # Introspection flags for CUDA C kernel template specialization
        self._post_norm_is_input_scale = isinstance(
            post_norm, MuseSpark1xRMSNormWithInputScale
        )
        self._use_residual_gate = isinstance(
            residual_add, MuseSpark1xNormPreservingResidualConnection
        )
        self._pre_norm_is_input_scale = isinstance(
            pre_norm, MuseSpark1xRMSNormWithInputScale
        )
        self._hidden_size = post_norm.hidden_size
        super().__init__()

    def forward_native(
        self,
        stream: torch.Tensor,
        branch: torch.Tensor,
        branch_dtype: torch.dtype = torch.bfloat16,
        router_dtype: torch.dtype | None = None,
        pre_norm_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Reference implementation: call each module in sequence.

        Args:
            stream: residual stream ``[T, H]`` in residual dtype (e.g. fp32).
            branch: raw output from attention or MoE ``[T, H]`` in compute dtype, or the
                FP32 ``[2, T, H]`` split-K partials of the GEMM that produces it.
            branch_dtype: dtype to cast pre-norm input to (default ``torch.bfloat16``).
            router_dtype: when set, also return the pre-norm output cast to this
                dtype (e.g. ``torch.float32`` for MoE router input), fusing the
                cast into this op instead of doing it separately downstream.
            pre_norm_dtype: when set, cast new_stream to this dtype before pre_norm
                (e.g. ``torch.bfloat16`` for the final layer's numerical parity).

        Returns:
            output: pre-normalized result for the next compute block ``[T, H]``
                in *branch_dtype*.
            new_stream: updated residual stream ``[T, H]`` in the original
                residual dtype.
            router_input: pre-norm output cast to *router_dtype*, or ``None``
                when *router_dtype* is not set.
        """
        if branch.dim() == 3:
            assert branch.shape[0] == 2, (
                f"expected 2 split-K partials, got {branch.shape[0]}"
            )
            branch = (branch[0] + branch[1]).to(branch_dtype)
        normed_branch = self._post_norm(branch)
        new_stream = self._residual_add(stream, normed_branch)
        norm_input = (
            new_stream.to(pre_norm_dtype) if pre_norm_dtype is not None else new_stream
        )
        normed = self._pre_norm(norm_input)
        output = normed.to(branch_dtype)
        router_input = normed.to(router_dtype) if router_dtype is not None else None
        return output, new_stream, router_input

    def _triton_supported(
        self,
        stream: torch.Tensor,
        branch: torch.Tensor,
        branch_dtype: torch.dtype,
        router_dtype: torch.dtype | None,
        pre_norm_dtype: torch.dtype | None,
    ) -> bool:
        if branch.dim() == 3:
            branch_ok = (
                branch.dtype == torch.float32
                and branch.shape[0] == 2
                and branch.shape[1:] == stream.shape
            )
        else:
            branch_ok = branch.dtype == torch.bfloat16 and branch.shape == stream.shape
        return (
            branch_ok
            and branch_dtype == torch.bfloat16
            and stream.dtype == torch.float32
            and (router_dtype is None or router_dtype == torch.float32)
            and (pre_norm_dtype is None or pre_norm_dtype == torch.bfloat16)
            and stream.dim() == 2
            and branch.is_contiguous()
            and stream.is_contiguous()
        )

    def _ensure_cached_weights(self, branch_dtype: torch.dtype) -> None:
        """Cache the weight tensors the Triton kernel reads (called once)."""
        if hasattr(self, "_weights_cached"):
            return

        device = None
        # Find a parameter to determine device
        for mod in (self._post_norm, self._pre_norm):
            if hasattr(mod, "weight") and mod.weight is not None:
                device = mod.weight.device
                break
        if device is None and self._use_residual_gate:
            device = self._residual_add._alpha.device

        self._cc_post_weight = (
            self._post_norm._get_effective_weight().to(branch_dtype).contiguous()
            if self._post_norm.has_weight
            else torch.empty(0, dtype=torch.bfloat16, device=device)
        )
        self._cc_pre_weight = (
            self._pre_norm._get_effective_weight().to(branch_dtype).contiguous()
            if self._pre_norm.has_weight
            else torch.empty(0, dtype=torch.bfloat16, device=device)
        )
        if self._use_residual_gate:
            ra = self._residual_add
            if ra._alpha is not None:
                alpha, beta = ra._alpha, ra._beta
            else:
                # precompute_coefficients() hasn't been called yet — compute
                # alpha/beta from gate directly (same math, just not cached).
                with torch.no_grad():
                    w = ra.gate.view(1, -1).float() / ra.temperature
                    alpha, beta = ra._coefficients(w)
                    if not isinstance(alpha, torch.Tensor):
                        alpha = torch.tensor(alpha, device=device)
            self._cc_alpha = alpha.reshape(-1).float().contiguous()
            self._cc_beta = beta.reshape(-1).float().contiguous()
        else:
            self._cc_alpha = torch.empty(0, dtype=torch.float32, device=device)
            self._cc_beta = torch.empty(0, dtype=torch.float32, device=device)
        self._cc_empty_fp32 = torch.empty(0, dtype=torch.float32, device=device)
        self._weights_cached = True

    def tlx_boundary_supported(self) -> bool:
        """Whether the TLX boundary kernels take this boundary's operands: a weight after the pre-norm (not its
        input-scale form) and a scalar, per-channel or no residual gate."""
        self._ensure_cached_weights(torch.bfloat16)
        return not self._pre_norm_is_input_scale and self._cc_alpha.numel() in (
            0,
            1,
            self._hidden_size,
        )

    def forward_triton(
        self,
        stream: torch.Tensor,
        branch: torch.Tensor,
        branch_dtype: torch.dtype = torch.bfloat16,
        router_dtype: torch.dtype | None = None,
        pre_norm_dtype: torch.dtype | None = None,
        fp8_out: bool = False,
    ):
        """Fused Triton implementation for the BF16/FP32 path. With ``fp8_out`` the pre-norm output also comes as
        a per-row FP8 e4m3 copy + FP32 scales (two extra returns). ``branch`` may be the FP32 ``[2, M, H]`` split-K
        partials of its GEMM, summed and rounded here as that GEMM's sum kernel would."""
        if branch.numel() == 0 or not self._triton_supported(
            stream, branch, branch_dtype, router_dtype, pre_norm_dtype
        ):
            res = (
                self.forward_native(
                    stream, branch, branch_dtype, router_dtype, pre_norm_dtype=pre_norm_dtype
                )
                if branch.numel() == 0
                else self._fallback_triton_to_native(
                    stream, branch, branch_dtype, router_dtype, pre_norm_dtype=pre_norm_dtype
                )
            )  # fmt: skip
            if not fp8_out:
                return res
            from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_rows

            return (*res, *quantize_rows(res[0]))

        M, H = stream.shape

        self._ensure_cached_weights(branch_dtype)

        if (
            _USE_TLX_BOUNDARY_NORM
            and router_dtype is None
            and not fp8_out
            and self._cc_alpha.numel() in (0, 1, H)
        ):
            from sglang.kernels.ops.layernorm.tlx import (
                norm_residual_norm,
                norm_residual_norm_supported,
            )

            if norm_residual_norm_supported(stream, branch):
                output, new_stream = norm_residual_norm(
                    stream,
                    branch,
                    post_weight=(
                        self._cc_post_weight if self._post_norm.has_weight else None
                    ),
                    post_norm_input_scale=self._post_norm_is_input_scale,
                    pre_weight=(
                        self._cc_pre_weight if self._pre_norm.has_weight else None
                    ),
                    alpha=self._cc_alpha if self._use_residual_gate else None,
                    beta=self._cc_beta if self._use_residual_gate else None,
                    post_eps=self._post_norm.eps,
                    pre_eps=self._pre_norm.eps,
                    pre_norm_bf16=pre_norm_dtype is torch.bfloat16,
                )
                return output, new_stream, None

        output = torch.empty(M, H, dtype=branch_dtype, device=branch.device)
        new_stream_out = torch.empty(M, H, dtype=torch.float32, device=branch.device)
        out_fp8 = (
            torch.empty(M, H, dtype=torch.float8_e4m3fn, device=branch.device)
            if fp8_out
            else self._cc_empty_fp32
        )
        out_scale = (
            torch.empty(M, dtype=torch.float32, device=branch.device)
            if fp8_out
            else self._cc_empty_fp32
        )
        router_out = (
            torch.empty(M, H, dtype=torch.float32, device=branch.device)
            if router_dtype is not None
            else self._cc_empty_fp32
        )
        block_h = triton.next_power_of_2(H)
        # decode / mid / prefill regime for _fused_norm_residual_config.
        m_bucket = 0 if M <= 256 else (1 if M <= 2048 else 2)
        residual_gate_channel_wise = (
            self._use_residual_gate
            and self._residual_add.gate.numel() == self._hidden_size
        )

        num_warps, num_stages, extra = _fused_norm_residual_config(
            H, m_bucket, M, self._post_norm_is_input_scale
        )
        _fused_norm_residual_triton_kernel[(M,)](
            branch,
            stream,
            output,
            new_stream_out,
            router_out,
            out_fp8,
            out_scale,
            self._cc_post_weight,
            self._cc_pre_weight,
            self._cc_alpha,
            self._cc_beta,
            self._post_norm.eps,
            self._pre_norm.eps,
            M * H,
            H,
            block_h,
            self._post_norm_is_input_scale,
            self._use_residual_gate,
            residual_gate_channel_wise,
            self._post_norm.has_weight,
            self._pre_norm.has_weight,
            router_dtype is not None,
            pre_norm_dtype is torch.bfloat16,
            m_bucket,
            fp8_out,
            2 if branch.dim() == 3 else 1,
            num_warps=num_warps,
            num_stages=num_stages,
            **extra,
        )
        res = (
            output,
            new_stream_out,
            (router_out if router_dtype is not None else None),
        )
        return (*res, out_fp8, out_scale) if fp8_out else res

    def forward_fp8(
        self,
        stream: torch.Tensor,
        branch: torch.Tensor,
        branch_dtype: torch.dtype = torch.bfloat16,
        pre_norm_dtype: torch.dtype | None = None,
    ):
        """``forward`` plus the pre-norm output's per-row FP8 copy and scales: (output, stream, None, fp8, scale)."""
        return self.forward_triton(
            stream, branch, branch_dtype, None, pre_norm_dtype, fp8_out=True
        )


@triton.jit
def _embed_attn_norms_kernel(X, STREAM, OUT, W, embed_eps, eps, N: tl.constexpr):
    # One row: the weightless embedding RMSNorm in BF16 (F.rms_norm on BF16), the FP32 residual stream it starts, and
    # the first attention pre-norm of that stream (F.rms_norm on FP32 with the weight, cast to BF16).
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N)
    x = tl.load(X + row * N + offs).to(tl.float32)
    e = (
        (x * tl.rsqrt(tl.sum(x * x, axis=0) / N + embed_eps))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    tl.store(STREAM + row * N + offs, e)
    a = e * tl.rsqrt(tl.sum(e * e, axis=0) / N + eps) * tl.load(W + offs).to(tl.float32)
    tl.store(OUT + row * N + offs, a.to(tl.bfloat16))


def embed_attn_norms(
    x: torch.Tensor, embed_eps: float, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """(FP32 residual stream, BF16 first attention input) of the embedded BF16 rows ``x`` in one launch: the
    weightless embedding norm, its FP32 stream and the weighted attention pre-norm (the eager form runs 9 launches)."""
    m, n = x.shape
    stream = torch.empty((m, n), dtype=torch.float32, device=x.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m:
        _embed_attn_norms_kernel[(m,)](
            x.contiguous(),
            stream,
            out,
            weight,
            float(embed_eps),
            float(eps),
            n,
            num_warps=8,
        )
    return stream, out
