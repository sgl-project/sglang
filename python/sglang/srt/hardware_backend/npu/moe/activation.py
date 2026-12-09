import math
import re
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.distributed.communication_op import (
    tensor_model_parallel_all_gather,
)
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


_NPU_CLIPPED_SWIGLU_SUPPORT: dict[tuple[Optional[int], torch.dtype], bool] = {}

_NAMED_NPU_OP_RE = re.compile(
    r"(?<![/\\])\b(?:aclnn(?!_err_)[a-z0-9_]+|npu::[a-z0-9_]+|torch\.ops\.npu\.[a-z0-9_]+)\b"
    r"(?!\.(?:h|hpp|c|cc|cpp|py|so)\b)"
)
_TARGET_CLIPPED_SWIGLU_OPS = frozenset(
    {
        "aclnnclippedswiglu",
        "aclnnclippedswiglugetworkspacesize",
        "npu::npu_clipped_swiglu",
        "torch.ops.npu.npu_clipped_swiglu",
    }
)
_CANN_ERROR_CODE_RE = re.compile(
    r"(?:\berror\s*(?:code)?|\berrcode|\bret(?:urn)?\s*(?:code)?"
    r"|\bstatus\s*(?:code)?|\bcode)\s*(?:\bis\b\s*)?[:=#]?\s*(\d{6})\b"
)
_FATAL_EXECUTION_ERROR_RE = re.compile(
    r"(?:"
    r"\bout\s+of\s+memory\b|\boom\b"
    r"|\bstream\s+not\s+found\b|\binvalid\s+stream\b|\baclrt\b"
    r"|\baicore\b|\bdevice\s+(?:error(?!\s+type\s*[:=]?\s*0\b)|fault|lost|reset|offline)\b"
    r"|\bexecution\s+(?:error|failed|timeout)\b"
    r"|\bhccl\b|\btask\s+timeout\b"
    r")"
)
_INPUT_ATTR_RE = (
    r"\b(?:shape|layout|stride|strides|dim|dims|dimension|dimensions|ndim"
    r"|[0-8]d|batch\s*size|rank(?!\s*id\b)|dtype|data\s+type"
    r"|contiguous|non-?contiguous)\b(?!\s*(?:pointer\b|nullptr\b))"
)
_PRE_MODIFIER_RE = (
    r"(?:\s+(?:for|of|with|the|this|that|a|an|input|inputs|tensor|tensors"
    r"|self|x|last|inner|outer|non-?contiguous)){0,3}"
)
_PRE_RESTRICTION_RE = (
    r"\b(?:unsupported|not\s+support(?:ed)?|does\s+not\s+support"
    r"|not\s+implemented|unimplemented|invalid|not\s+valid"
    r"|must\s+be|should\s+be|only\s+supports?"
    r"|no\s+kernel(?:\s+(?:is\s+)?(?:found|available|implemented|registered))?\s+for)\b"
)
_POST_VALUE_RE = (
    r"(?:\s*=\s*(?:\([^)\n]{1,32}\)|\[[^\]\n]{1,32}\]|[a-z0-9_.\-]+))?"
)
_POST_RESTRICTION_RE = (
    r"\b(?:unsupported|not\s+support(?:ed)?|does\s+not\s+support"
    r"|not\s+implemented|unimplemented|invalid|not\s+valid"
    r"|out\s+of\s+range|must\s+be|should\s+be|exceed(?:s|ed)?|required)\b"
)
_COMPARATIVE_RESTRICTION_RE = (
    r"\b(?:unsupported|not\s+support(?:ed)?|does\s+not\s+support"
    r"|not\s+implemented|unimplemented|only\s+supports?)\b"
    r"[^\n;,.]{0,48}\b(?:rank(?!\s*id\b)|ndim|dim|dims|dimension|dimensions|shape|batch\s*size)\s*(?:[<>]=?|==|!=)\s*\d+"
)
_INPUT_UNSUPPORTED_RE = re.compile(
    rf"(?:{_PRE_RESTRICTION_RE}{_PRE_MODIFIER_RE}\s+{_INPUT_ATTR_RE}(?!\s*=)"
    rf"|{_INPUT_ATTR_RE}{_POST_VALUE_RE}(?:\s+(?:input|inputs|tensor|tensors|is|are|was|were|not|\([^)\n]{{1,32}}\)|\[[^\]\n]{{1,32}}\]|\d+)){{0,4}}\s+{_POST_RESTRICTION_RE}"
    rf"|{_COMPARATIVE_RESTRICTION_RE})"
)
_MISSING_CLIPPED_SWIGLU_SYMBOL_RE = re.compile(
    r"(?:"
    r"\b(?:aclnnclippedswiglu(?:getworkspacesize)?|npu_clipped_swiglu)\b"
    r"(?:[^\n]{0,80}\bnot\s+in\b[^\n]{0,40}\b(?:lib)?opapi\b"
    r"|\s+(?:function\s+|symbol\s+)?not\s+found\b)"
    r"|\bget\s+aclnnclippedswiglu(?:getworkspacesize)?\s+failed\b"
    r"|\bundefined\s+symbol:[^\n]*\baclnnclippedswiglu(?:getworkspacesize)?\b"
    r")"
)
_OP_UNAVAILABLE_RE = re.compile(
    r"(?:"
    r"\bcould\s+not\s+run\b[^\n]*\b(?:npu::npu_clipped_swiglu|npu_clipped_swiglu)\b"
    r"[^\n]*\bwith\s+arguments\s+from\s+the\s+['\"]?(?:privateuse1|npu)['\"]?\s+backend\b"
    r"|\bno\s+kernel\s+(?:is\s+)?(?:registered|implemented|available|found)\s+for\s+"
    r"(?:the\s+)?['\"]?(?:privateuse1|npu|ascend|cann|npu::npu_clipped_swiglu|npu_clipped_swiglu|aclnnclippedswiglu)['\"]?"
    r"(?:\s+backend)?(?=\s*(?:$|[.,;\n]))"
    r"|\b(?:op|operator|symbol)\s+not\s+found\b"
    r"|\b(?:unsupported|not\s+supported)\s+on\s+(?:this\s+)?(?:cann|soc|ascend|npu|device|chip|platform)\b(?=\s*(?:$|[.,;\n/]))"
    r"|\bunsupported\s+(?:soc|cann)\b"
    r"|\bdoes\s+not\s+support\s+this\s+(?:soc|cann|device|chip)\b"
    r"|\b(?:aclnnclippedswiglu|npu_clipped_swiglu)[^\n]{0,30}"
    r"\b(?:not\s+implemented|unimplemented)\b"
    r"(?=\s*(?:$|[.,;\n])|\s+on\s+(?:this\s+)?(?:cann|soc|ascend|npu|device|chip|platform)\b(?=\s*(?:$|[.,;\n/])))"
    r"|\b(?:not\s+implemented|unimplemented)\s+(?:for\s+['\"]?(?:privateuse1|npu|ascend)['\"]?(?:\s+backend)?(?=\s*(?:$|[.,;\n]))"
    r"|on\s+(?:this\s+)?(?:cann|soc|ascend|npu|device|chip|platform)\b(?=\s*(?:$|[.,;\n/])))"
    r")"
)


def _extract_cann_error_codes(msg: str) -> set[str]:
    """Extract 6-digit CANN error codes from error-code fields, ignoring PIDs."""
    return {m.group(1) for m in _CANN_ERROR_CODE_RE.finditer(msg)}


def _classify_clipped_swiglu_error(exc: Exception) -> Optional[str]:
    """Classify a ``npu_clipped_swiglu`` exception into fallback tiers.

    Returns:
        ``"input_unsupported"``: shape/layout/rank/dim/dtype-specific
            unsupported error (single-call fallback only; do not negative-cache).
        ``"op_unavailable"``: backend/CANN/SoC lacks the operator or symbol
            (safe to negative-cache ``(device, dtype) = False``).
        ``None``: OOM, foreign-op async error, null-pointer (CANN 161001),
            unattributed 161002, stream/device execution faults, or other
            errors (re-raise verbatim).
    """
    if isinstance(exc, torch.OutOfMemoryError):
        return None
    msg = str(exc).lower()
    # Never swallow or cache errors explicitly attributed to another NPU/aclnn
    # operator (e.g. an asynchronous aclnnGroupedMatmul failure surfaced here).
    named_ops = set(_NAMED_NPU_OP_RE.findall(msg))
    if named_ops and not (named_ops <= _TARGET_CLIPPED_SWIGLU_OPS):
        return None
    error_codes = _extract_cann_error_codes(msg)
    if (
        _FATAL_EXECUTION_ERROR_RE.search(msg)
        or "161001" in error_codes
        or "aclnn_err_param_nullptr" in msg
        or any(code.startswith(("507", "500")) for code in error_codes)
    ):
        return None
    # Check explicit tensor-restriction diagnostics first (strictly within the
    # same clause so log metadata like RankID:0 or "invalid parameter; input
    # shape=(4, 16)" never falsely triggers fallback).
    if _INPUT_UNSUPPORTED_RE.search(msg):
        return "input_unsupported"
    # Unattributed CANN 161002 (invalid param without a tensor restriction
    # diagnostic) must re-raise verbatim even if wrapped in NotImplementedError.
    if "161002" in error_codes or "aclnn_err_param_invalid" in msg:
        return None
    if _MISSING_CLIPPED_SWIGLU_SYMBOL_RE.search(msg) or _OP_UNAVAILABLE_RE.search(msg):
        return "op_unavailable"
    # Bare NotImplementedError without backend-unregistered diagnostics falls
    # back for this call only, preserving subsequent fused attempts.
    if isinstance(exc, NotImplementedError) and not msg.strip():
        return "input_unsupported"
    return None


def try_npu_clipped_swiglu(
    hidden_states: torch.Tensor, limit: float
) -> Optional[torch.Tensor]:
    """Run fused ``npu_clipped_swiglu`` when supported at runtime, else return None.

    A registered ``torch.ops.npu.npu_clipped_swiglu`` binding can still be
    unsupported by the underlying CANN build, Ascend SoC, or a specific input
    shape/layout. Only explicit op-unavailable or input-unsupported errors
    trigger fallback; OOM and unrelated runtime errors are re-raised verbatim.
    Negative caching is applied only for op/SoC unavailability, never for
    input shape/layout errors.
    """
    limit_val = float(limit)
    if (
        not (limit_val > 0.0 and math.isfinite(limit_val))
        or hidden_states.device.type != "npu"
        or hidden_states.layout != torch.strided
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or not (1 <= hidden_states.ndim <= 8)
        or hidden_states.shape[-1] % 2 != 0
    ):
        return None
    npu_ops = getattr(torch.ops, "npu", None)
    clipped_op = (
        getattr(npu_ops, "npu_clipped_swiglu", None) if npu_ops is not None else None
    )
    if clipped_op is None:
        return None

    cache_key = (getattr(hidden_states.device, "index", None), hidden_states.dtype)
    if _NPU_CLIPPED_SWIGLU_SUPPORT.get(cache_key) is False:
        return None

    try:
        out = clipped_op(
            hidden_states,
            alpha=1.0,
            limit=limit_val,
            bias=0.0,
            interleaved=False,
        )
    except (RuntimeError, NotImplementedError) as exc:
        err_kind = _classify_clipped_swiglu_error(exc)
        if err_kind is None:
            raise
        if err_kind == "op_unavailable":
            _NPU_CLIPPED_SWIGLU_SUPPORT[cache_key] = False
        return None

    _NPU_CLIPPED_SWIGLU_SUPPORT[cache_key] = True
    return out


class NPUSwigluWithLimit(BaseActivation):
    """Clip gate/up before SiLU, keeping the floating output dtype."""

    def __init__(self, limit: float):
        self.limit = float(limit)

    def _apply_activation(self, hidden_states: torch.Tensor):
        fused = try_npu_clipped_swiglu(hidden_states, self.limit)
        if fused is not None:
            return fused, None
        gate, up = hidden_states.float().chunk(2, dim=-1)
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        return (F.silu(gate) * up).to(hidden_states.dtype), None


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
        if swiglu_limit is not None:
            assert need_quant and not self._use_oai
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
