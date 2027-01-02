"""Activation kernels.

``silu_and_mul`` (``silu(x[..., :d]) * x[..., d:]``) is a
:class:`~sglang.kernels.fused_op.BaseFusedOp` with a pure-``torch`` reference
(``forward_native``) plus AOT (``sgl_kernel``), JIT CUDA and aiter backends
behind one ``(input, out)`` signature. The JIT backend additionally accepts
``expert_ids`` / ``expert_step`` — call ``forward_jit`` directly when those are
needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels import spec
from sglang.kernels.fused_op import BaseFusedOp, register_fused_op
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

if TYPE_CHECKING:
    import torch


class SiluAndMulOp(BaseFusedOp):
    """``out = silu(input[..., :d]) * input[..., d:]`` with ``d = input.shape[-1] // 2``."""

    op = "activation.silu_and_mul"
    # AOT spans CUDA+HIP; JIT is CUDA; AITER is an opt-in HIP path. By priority,
    # CUDA resolves to JIT and HIP resolves to AOT (matching production
    # defaults); AITER is registered and HIP-eligible but sits below AOT, so it
    # is available for explicit/forced selection without changing the default.
    priority = (
        KernelBackend.JIT,
        KernelBackend.AOT,
        KernelBackend.AITER,
        KernelBackend.TORCH,
    )
    capabilities = {
        KernelBackend.AOT: spec.CUDA_OR_HIP,
        KernelBackend.JIT: spec.CUDA_ONLY,
        KernelBackend.AITER: spec.HIP_ONLY,
    }

    def forward_native(
        self, input: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        import torch.nn.functional as F

        d = input.shape[-1] // 2
        result = F.silu(input[..., :d]) * input[..., d:]
        if out is None:
            return result
        out.copy_(result)
        return out

    def forward_aot(
        self, input: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        from sgl_kernel import silu_and_mul as aot_silu_and_mul

        return aot_silu_and_mul(input, out)

    def forward_jit(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        expert_ids: Optional[torch.Tensor] = None,
        expert_step: int = 1,
    ) -> torch.Tensor:
        from sglang.kernels.ops.activation.activation import (
            silu_and_mul as jit_silu_and_mul,
        )

        return jit_silu_and_mul(input, out, expert_ids, expert_step)

    def forward_aiter(
        self, input: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        import torch
        from aiter import silu_and_mul as _aiter_silu_and_mul

        d = input.shape[-1] // 2
        if out is None:
            out = torch.empty(
                (*input.shape[:-1], d), dtype=input.dtype, device=input.device
            )
        # aiter's ROCm silu_and_mul: (out, input, limit); limit=0.0 = no clamp,
        # matching the standard (unclamped) gated-SiLU used elsewhere.
        _aiter_silu_and_mul(out, input, 0.0)
        return out


_SILU_AND_MUL = register_fused_op(SiluAndMulOp(), __name__, "_SILU_AND_MUL")


def silu_and_mul(
    input: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``out = silu(input[..., :d]) * input[..., d:]`` with ``d = input.shape[-1] // 2``."""
    return _SILU_AND_MUL(input, out)


def situ_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor],
    beta: float,
    linear_beta: Optional[float],
    cast: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    from .kimi_k3_situ_and_mul import situ_and_mul as impl

    return impl(input, out, beta, linear_beta, cast)


def situ_and_mul_masked(
    input: torch.Tensor,
    out: Optional[torch.Tensor],
    masked_m: torch.Tensor,
    beta: float,
    linear_beta: Optional[float],
    topk: int = 8,
    expected_m: Optional[int] = None,
) -> torch.Tensor:
    from .kimi_k3_situ_and_mul import situ_and_mul_masked as impl

    return impl(input, out, masked_m, beta, linear_beta, topk, expected_m)


def situ_and_mul_post_quant_mxfp4(
    input: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    beta: float,
    linear_beta: Optional[float],
) -> None:
    from .kimi_k3_situ_and_mul import situ_and_mul_post_quant_mxfp4 as impl

    impl(input, output, output_scale, beta, linear_beta)


def situ_and_mul_masked_post_quant_mxfp4(
    input: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    masked_m: torch.Tensor,
    beta: float,
    linear_beta: Optional[float],
    topk: int = 8,
    expected_m: Optional[int] = None,
) -> None:
    from .kimi_k3_situ_and_mul import situ_and_mul_masked_post_quant_mxfp4 as impl

    impl(input, output, output_scale, masked_m, beta, linear_beta, topk, expected_m)


__all__ = [
    "situ_and_mul",
    "situ_and_mul_masked",
    "situ_and_mul_post_quant_mxfp4",
    "situ_and_mul_masked_post_quant_mxfp4",
    "SiluAndMulOp",
    "silu_and_mul",
]


# Triton kernel migrated into this group (from layers/triton_ops/softcap);
# registered for inventory. Import it from its module.
register_op("activation.softcap_inplace_logits", KernelBackend.TRITON, module="softcap")

for _op in (
    "activation.softcap_to_float32_logits",
    "activation.cast_to_float32_logits",
):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module="softcap")
del _op

register_op("activation.multimax", KernelBackend.TRITON, spec.CUDA_ONLY)


# Kernels introduced with Kimi-K3, inventoried by logical operator group.
register_op(
    "activation.situ_and_mul",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    module="kimi_k3_situ_and_mul",
)


# The new SiTU producers still belong to activation; device implementations stay
# lazily imported.
for _fn in (
    "situ_and_mul_masked",
    "situ_and_mul_post_quant_mxfp4",
    "situ_and_mul_masked_post_quant_mxfp4",
):
    register_op(
        f"activation.{_fn}",
        KernelBackend.JIT,
        spec.CUDA_ONLY,
        module="kimi_k3_situ_and_mul",
    )
del _fn

register_op(
    "activation.silu_and_mul_with_fp32_gate",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    module="activation",
)
for _fn in ("relu2", "new_gelu", "quick_gelu"):
    register_op(
        f"activation.{_fn}",
        KernelBackend.JIT,
        spec.CUDA_OR_HIP,
        module="activation",
    )
del _fn


register_op(
    "activation.silu_mul_nvfp4",
    KernelBackend.TRITON,
    spec.CUDA_SM100_OR_SM103,
    module="swiglu_nvfp4",
)

# MXFP8-quantizing SwiGLU producers; registered for inventory.
register_op(
    "activation.silu_mul_mxfp8",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="swiglu_mxfp8_swizzled",
)
for _fn in ("swiglu_oai_mxfp8", "swiglu_oai_mxfp8_deepgemm"):
    register_op(
        f"activation.{_fn}", KernelBackend.TRITON, module="swiglu_mxfp8_swizzled"
    )
del _fn
# SAIL goes through the CUDA interface; the dedicated-instruction constraint is
# checked by each implementation's cached factory.
for _fn in (
    "silu_and_mul_post_quant_mxfp4",
    "silu_and_mul_post_per_token_quant_fp8",
    "silu_and_mul_post_per_token_quant_int8",
    "silu_and_mul_masked_post_quant_mxfp4",
):
    register_op(
        f"activation.{_fn}", KernelBackend.JIT, spec.CUDA_ONLY, module="silu_mul_quant"
    )
del _fn
for _fn in ("silu_and_mul_clamp", "silu_and_mul_contig_post_quant"):
    register_op(
        f"activation.{_fn}",
        KernelBackend.JIT,
        spec.CUDA_OR_HIP,
        module="silu_and_mul_clamp",
    )
del _fn

register_op(
    "activation.silu_and_mul_quant_320",
    KernelBackend.TRITON,
    spec.CUDA_SM89_PLUS,
    module="silu_and_mul_block_quant",
)
register_op(
    "activation.silu_and_mul_block_quant_two_group",
    KernelBackend.TRITON,
    spec.CUDA_SM89_PLUS,
    module="silu_and_mul_block_quant",
)
register_op(
    "activation.inkling2_nvfp4_swiglu_quant_bf16_lowm_sm120",
    KernelBackend.JIT,
    spec.CUDA_SM12X,
    target="sglang.kernels.ops.activation.inkling2_swiglu_quant_lowm_sm120:"
    "nvfp4_swiglu_quant_bf16_lowm",
)
for _fn in ("silu_clamp_and_mul", "apply_head_sigmoid_gate"):
    register_op(
        f"activation.{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        module="silu_clamp_and_mul",
    )
del _fn
