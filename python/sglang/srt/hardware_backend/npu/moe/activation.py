from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators import activation as npu_activation_ops


# =============================================================================
# Abstract base for all activation variants
# =============================================================================
class BaseActivation(ABC):
    @abstractmethod
    def _apply_activation(
        self, *args, **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]: ...


# =============================================================================
# Concrete activation implementations
# =============================================================================
class NPUSwiglu(BaseActivation):
    def _apply_activation(self, hidden_states: torch.Tensor):
        return npu_activation_ops.swiglu(hidden_states), None


class NPUSwigluWithLimit(BaseActivation):
    """Clip gate/up before SiLU, keeping the floating output dtype."""

    def __init__(self, limit: float):
        self.limit = float(limit)

    def _apply_activation(self, hidden_states: torch.Tensor):
        return (
            torch.ops.npu.npu_clipped_swiglu(
                hidden_states,
                alpha=1.0,
                limit=self.limit,
                bias=0.0,
                interleaved=False,
            ),
            None,
        )


def _clipped_swiglu_quant(
    hidden_states: torch.Tensor,
    limit: float,
    group_list: Optional[torch.Tensor] = None,
    group_list_type: int = 1,
):
    """A3 DSV4 W8A8: clip before SiLU, then quantize each row for GMM2."""
    if group_list is not None:
        if group_list_type not in (0, 1):
            raise ValueError("group_list_type must be cumulative (0) or counts (1)")
        counts = group_list
        if group_list_type == 0:
            counts = torch.diff(group_list, prepend=group_list.new_zeros(1))
        if hidden_states.ndim == 3:
            # Expert-major fixed-capacity buffers used by low-latency dispatch.
            rows = torch.arange(hidden_states.shape[1], device=hidden_states.device)
            valid = rows[None, :] < counts[:, None]
        else:
            rows = torch.arange(hidden_states.shape[0], device=hidden_states.device)
            valid = rows < counts.sum()
        # Grouped matmul does not initialize unused capacity. Mask before SiLU
        # and reduction, so stale NaNs cannot leak into graph-padded outputs.
        hidden_states = hidden_states.masked_fill(~valid.unsqueeze(-1), 0)
    gate, up = hidden_states.float().chunk(2, dim=-1)
    values = F.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)
    scale = (values.abs().amax(-1) / 127.0).clamp_min(1e-30)
    # Same nearest-integer convention as the existing DeepEP swiglu_quant.
    quantized = torch.floor(values / scale.unsqueeze(-1) + 0.5).clamp(-128, 127)
    return quantized.to(torch.int8), scale


class NPUSwigluQuant(BaseActivation):
    def __init__(self, swiglu_limit: Optional[float] = None):
        self.swiglu_limit = swiglu_limit

    def _apply_activation(self, hidden_states: torch.Tensor):
        if self.swiglu_limit is not None:
            return _clipped_swiglu_quant(hidden_states, self.swiglu_limit)
        hidden_states, swiglu_out_scale = torch.ops.npu.npu_dequant_swiglu_quant(
            hidden_states,
            quant_mode=1,
            activate_left=True,
        )
        return hidden_states, swiglu_out_scale


class NPUSwigluDeepEPKernel(BaseActivation):
    """DeepEP grouped SwiGLU for the Ascend MoE runner; picks ``swiglu_quant`` vs the MiniMax
    SwiGLU-OAI variant (``swiglu_oai_quant``: ``gate*sigmoid(gate*alpha)*(up+1)`` w/ clamping)
    based on whether ``alpha``/``limit`` are given. The runner must forward
    ``gemm1_alpha``/``gemm1_clamp_limit`` here or experts fall back to wrong SwiGLU."""

    def __init__(
        self,
        need_quant: bool = True,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
        fused_limit: bool = False,
    ):
        self.need_quant = need_quant
        self.alpha = alpha
        self.limit = limit
        self.swiglu_limit = swiglu_limit
        # False keeps the eager clip-before-SiLU path; the fused kernel clamps
        # as min(silu(gate), limit) instead.
        self.fused_limit = fused_limit
        self._use_oai = alpha is not None and limit is not None
        self._fused_clipped_quant = None
        if swiglu_limit is not None:
            assert need_quant and not self._use_oai
        if swiglu_limit is not None and not fused_limit:
            from sgl_kernel_npu.operators.activation import swiglu_quant

            self._fused_clipped_quant = swiglu_quant
            return
        if self._use_oai:
            from sgl_kernel_npu.operators.activation import swiglu_oai_quant

            self._kernel = swiglu_oai_quant
        else:
            from sgl_kernel_npu.operators.activation import swiglu_quant

            self._kernel = swiglu_quant

    def _apply_activation(
        self,
        hidden_states: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ):
        if self.swiglu_limit is not None and not self.fused_limit:
            if (
                self._fused_clipped_quant is not None
                and hidden_states.device.type == "npu"
                and hidden_states.ndim == 2
                and hidden_states.is_contiguous()
                and group_list.is_contiguous()
            ):
                # Both grouped matmuls use this same metadata to delimit the
                # packed valid prefix. GMM2 skips the unwritten capacity rows.
                return self._fused_clipped_quant(
                    hidden_states,
                    group_list,
                    group_list_type,
                    limit=self.swiglu_limit,
                    clamp_before_silu=True,
                )
            return _clipped_swiglu_quant(
                hidden_states, self.swiglu_limit, group_list, group_list_type
            )
        if self._use_oai:
            hidden_states, per_token_scale = self._kernel(
                hidden_states,
                self.alpha,
                self.limit,
                need_quant=self.need_quant,
                group_list=group_list,
                group_list_type=group_list_type,
            )
        else:
            limit_kwargs = (
                {"do_limit": True, "limit": float(self.swiglu_limit)}
                if self.swiglu_limit is not None
                else {}
            )
            hidden_states, per_token_scale = self._kernel(
                hidden_states,
                group_list,
                group_list_type,
                need_quant=self.need_quant,
                **limit_kwargs,
            )
        if self.need_quant:
            return hidden_states, per_token_scale
        return hidden_states, None


class NPUSitu(BaseActivation):
    """SiTU activation and optional INT8 requantization for grouped rows."""

    def __init__(
        self,
        *,
        need_quant: bool,
        beta: float = 4.0,
        linear_beta: Optional[float] = 25.0,
    ):
        from sgl_kernel_npu.operators.activation import situ

        self.situ = situ
        self.need_quant = need_quant
        self.beta = float(beta)
        self.linear_beta = None if linear_beta is None else float(linear_beta)

    def _apply_activation(
        self,
        hidden_states: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ):
        return self.situ(
            hidden_states,
            group_list,
            group_list_type,
            need_quant=self.need_quant,
            beta=self.beta,
            linear_beta=self.linear_beta,
        )


class NPUSituMXFP8Quant(BaseActivation):
    """Ascend 950 AscendC grouped SiTU with valid-row MXFP8 quantization."""

    def __init__(self, *, beta: float = 4.0, linear_beta: float = 25.0):
        from sgl_kernel_npu.operators.activation import situ_mxfp8_quant

        self.situ_mxfp8_quant = situ_mxfp8_quant
        self.beta = float(beta)
        self.linear_beta = float(linear_beta)

    def _apply_activation(
        self,
        hidden_states: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ):
        return self.situ_mxfp8_quant(
            hidden_states,
            group_list,
            group_list_type,
            beta=self.beta,
            linear_beta=self.linear_beta,
        )


class NPUGeluAndMul(BaseActivation):
    def __init__(self):
        from sglang.srt.layers.activation import GeluAndMul

        self._gelu = GeluAndMul()

    def _apply_activation(self, hidden_states: torch.Tensor):
        return self._gelu(hidden_states), None


class NPUSwigluOAI(BaseActivation):
    def __init__(self, moe_runner_config=None):
        from sgl_kernel_npu.operators.activation import swiglu_oai

        self._kernel = swiglu_oai
        self._moe_runner_config = moe_runner_config

    def _apply_activation(self, hidden_states: torch.Tensor):
        # hidden_states is the output of the grouped matmul with shape
        # [num_tokens, 2 * inter].  The old swiglu_oai kernel derived the
        # gate_up dimension from layer.w13_weight.shape[2], which now fails
        # because w13_weight is stored un-transposed.  Instead we pass
        # the gate_up dimension explicitly from the tensor itself.
        alpha = 1.0
        clamp = None
        if self._moe_runner_config is not None:
            alpha = getattr(self._moe_runner_config, "gemm1_alpha", 1.0)
            clamp = getattr(self._moe_runner_config, "gemm1_clamp_limit", None)

        output = self._kernel(
            hidden_states,
            hidden_states.shape[-1],  # gate_up dim = 2 * inter
            alpha,
            clamp,
        )
        return output, None


class NPUSwigluStepAndMul(BaseActivation):
    def __init__(self, clamp_limit: Optional[float] = None):
        self._clamp_limit = clamp_limit

    def _apply_activation(self, hidden_states: torch.Tensor):
        if self._clamp_limit is not None:
            return self._swiglustep_and_mul(hidden_states, self._clamp_limit), None
        return npu_activation_ops.swiglu(hidden_states), None

    @staticmethod
    def _swiglustep_and_mul(x: torch.Tensor, limit: float = 7.0) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        gate = F.silu(gate).clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
        return gate * up


class NPUSwigluMxfp8Quant(BaseActivation):
    """DeepSeek-V4 grouped SwiGLU with MXFP8 requantization for GMM2."""

    def __init__(self, limit: float):
        self._limit = float(limit)

    def _apply_activation(
        self,
        hidden_states: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ):
        # The op sums the group list as per-expert counts and has no cumulative layout;
        # a cusum list passed through would silently process the wrong rows.
        if group_list_type != 1:
            raise ValueError(
                "swiglu_group_quant takes a per-expert count group list, got "
                f"group_list_type={group_list_type}"
            )
        from sgl_kernel_npu.operators.activation import swiglu_group_quant

        out, scale, _ = swiglu_group_quant(
            x=hidden_states,
            group_index=group_list,
            quant_mode=2,  # MX: one e8m0 scale per 32-element block
            group_list_type=0,  # sglang numbers the count layout 1, the op numbers it 0
            clamp_value=self._limit,
        )
        return out, scale


class NPUSwigluOAIMxfp8Quant(BaseActivation):
    """Non-interleaved SwiGLU-OAI with grouped MXFP8 requantization."""

    def __init__(self, *, alpha: float, beta: float, limit: float):
        import torch_npu

        self._kernel = torch_npu.npu_swiglu_mx_quant
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.limit = float(limit)

    @staticmethod
    def _as_counts(group_list: torch.Tensor, group_list_type: int) -> torch.Tensor:
        if group_list_type == 1:
            counts = group_list
        elif group_list_type == 0:
            counts = torch.diff(group_list, prepend=group_list.new_zeros(1))
        else:
            raise ValueError(
                "npu_swiglu_mx_quant requires a cumulative (0) or counts (1) "
                f"group list, got group_list_type={group_list_type}"
            )
        return counts.contiguous()

    def _apply_activation(
        self,
        hidden_states: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ):
        counts = self._as_counts(group_list, group_list_type)
        out, scale = self._kernel(
            hidden_states,
            group_index=counts,
            group_mode=0,
            activate_left=True,
            swiglu_mode=2,
            clamp_limit=self.limit,
            glu_alpha=self.alpha,
            glu_bias=self.beta,
            dst_type=torch.float8_e4m3fn,
        )
        if scale.ndim == 2:
            if scale.shape[-1] % 2:
                raise RuntimeError(
                    "npu_swiglu_mx_quant returned an odd number of MXFP8 scales: "
                    f"{tuple(scale.shape)}"
                )
            scale = scale.reshape(scale.shape[0], scale.shape[1] // 2, 2)
        elif scale.ndim != 3 or scale.shape[-1] != 2:
            raise RuntimeError(
                f"unexpected npu_swiglu_mx_quant scale shape: {tuple(scale.shape)}"
            )
        return out, scale


# =============================================================================
# Generic TP all‑gather wrapper – used by the runner when needed
# =============================================================================
class AllGatherActivationWrapper(BaseActivation):
    """
    Wraps any activation and adds an all‑gather along `dim` if TP > 1.

    This allows the runner to stay TP‑agnostic: the wrapper is applied
    transparently at construction time.
    """

    def __init__(self, inner: BaseActivation, dim: int = -1):
        self.inner = inner
        self.dim = dim

    def _apply_activation(self, *args, **kwargs):
        out, scale = self.inner._apply_activation(*args, **kwargs)
        if get_parallel().tp_size > 1:
            out = tensor_model_parallel_all_gather(out, dim=self.dim)
        return out, scale
