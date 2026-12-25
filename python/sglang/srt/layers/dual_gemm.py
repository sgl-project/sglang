"""Reusable model-layer integration for the small-batch dual GEMM kernel."""

from typing import TYPE_CHECKING, Literal, Optional, Union

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.utils import is_cuda
from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from sglang.kernels.ops.gemm.cutedsl_dual_gemm import DualGemmQuantMode
    from sglang.srt.layers.linear import (
        MergedColumnParallelLinear,
        RowParallelLinear,
    )

# DualGemm.mode for the SM120 QuACK GEMM; the other modes are the CuteDSL kernel's.
QUACK_SWIGLU = "quack_swiglu"


# SM100 / SM90: smallest token count that takes the QuACK prefill path. Below it,
# QuACK's default config loses to the decode dual GEMM / cuBLAS, and E2E TTFT
# was neutral at 512-1024 tokens (Qwen3-8B, B200).
QUACK_PREFILL_MIN_TOKENS = 2048
# A narrow gate_up (MoE shared experts, TP-sharded MLPs) also needs this many gate_up
# outputs per call (tokens x columns per rank). Measured on B200 and B300 (hidden
# 2048-5120, 256-2048 columns): QuACK loses to cuBLAS + silu_and_mul at 2M outputs
# and wins at 4M.
QUACK_PREFILL_MIN_OUTPUTS = 1 << 22


def _is_prefill_forward() -> bool:
    """Whether the running forward is an EXTEND or MIXED batch.

    The token gate alone would let a decode, target-verify or diffusion
    (DLLM_EXTEND) batch above ``QUACK_PREFILL_MIN_TOKENS`` take the QuACK
    prefill path. The prefill graph runner publishes its batch around capture
    and replay, and ModelRunner publishes every forward's batch. Decode
    CUDA-graph capture publishes neither, so it records the non-QuACK path.

    The executed ``forward_mode`` decides, not ``logical_forward_mode``: a
    decode batch that DP attention runs as an extend (the scheduler's
    ``convert_decode_to_extend``, or the MLP-sync relabel to a padded 1-token
    extend) replays the extend CUDA graphs, which were captured as EXTEND with
    this same choice, so eager must choose the same. Its MLP GEMM is the
    (padded) token count either way. Python-only: nothing is captured.
    """
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.runner_utils.forward_batch import (
        peek_forward_batch,
    )

    forward_batch = peek_forward_batch() or get_forward().forward_batch
    if forward_batch is None:
        return False
    return forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)


def _has_forward_hooks(*modules) -> bool:
    """Whether a forward hook is registered on any of ``modules`` (or globally).

    The fused path skips those modules' forward calls, so their hooks
    (``--forward-hooks``, tensor dumps) would stop firing above the token gate.
    """
    from torch.nn.modules import module as nn_module

    if nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks:
        return True
    return any(
        m is not None and (m._forward_hooks or m._forward_pre_hooks) for m in modules
    )


def _reaches_prefill_gate(x, min_tokens: int) -> bool:
    # is_compiling() first, so Dynamo never guards on the token count.
    return (
        not torch.compiler.is_compiling()
        and not isinstance(x, tuple)
        and x.dim() == 2
        and x.shape[0] >= min_tokens
    )


# The fused kernel select() picks: QuACK prefill, or the layer's small-batch mode.
DualGemmChoice = Literal["prefill", "mode"]


class DualGemm:
    """Dispatch fused gate/up projection and activation for compatible layers."""

    def __init__(
        self,
        gate_up_proj: Optional["MergedColumnParallelLinear"],
        down_proj: "RowParallelLinear",
        hidden_size: int,
        *,
        prefill_only: bool = False,
        activation: str = "swiglu",
    ) -> None:
        """``prefill_only``: take only the SM100/SM90 QuACK prefill path and leave
        smaller batches, and the decode dual GEMM, to the caller's unfused path. ``activation``
        is the gated activation the caller's ``act_fn`` computes: "swiglu"
        (SiluAndMul) or "geglu" (GeluAndMul(approximate="tanh"), prefill_only).
        ``gate_up_proj`` is None when the MLP keeps gate and up as separate layers
        (ModelSlim mixed precision); every path is then off."""
        assert activation in ("swiglu", "geglu"), activation
        assert prefill_only or activation == "swiglu", activation
        self.down_proj = down_proj
        self.max_tokens = 0
        self.activation = activation
        # None turns the small-batch dual GEMM off.
        self.mode: Optional[Union[DualGemmQuantMode, str]] = None
        if not prefill_only:
            self.mode = (
                QUACK_SWIGLU
                if self._use_quack_swiglu_gemm(gate_up_proj)
                else self._select_mode(gate_up_proj, hidden_size)
            )
        # SM100 / SM90: QuACK takes prefill-sized EXTEND / MIXED batches; the rest keep
        # self.mode. None turns it off.
        self.quack_prefill_min_tokens: Optional[int] = (
            max(
                QUACK_PREFILL_MIN_TOKENS,
                ceil_div(
                    QUACK_PREFILL_MIN_OUTPUTS,
                    gate_up_proj.output_size_per_partition,
                ),
            )
            if self._quack_prefill_eligible(gate_up_proj)
            else None
        )
        # False: select() can only return None.
        self.enabled = (
            self.mode is not None or self.quack_prefill_min_tokens is not None
        )
        # Only _select() reads it, and only when a path is on. CPU-only callers build
        # MLPs before the parallel config is published.
        self.tp_size = get_parallel().tp_size if self.enabled else 1

    def disable(self) -> None:
        """Turn every path off, for MLPs whose gate_up layout or activation differs."""
        self.mode = None
        self.quack_prefill_min_tokens = None
        self.enabled = False

    @staticmethod
    def _use_quack_swiglu_gemm(
        gate_up_proj: Optional["MergedColumnParallelLinear"],
    ) -> bool:
        if gate_up_proj is None or not is_cuda():
            return False

        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        return (
            isinstance(gate_up_proj.quant_method, UnquantizedLinearMethod)
            and envs.SGLANG_USE_QUACK_SWIGLU_GEMM.get()
            and current_arch().is_sm(12, 0)
            # Batch invariance overrides aten::mm, which the fused GEMM never calls.
            and not get_exec().deterministic.enable_deterministic_inference
            # On-policy RL must match the trainer's unfused bf16 SwiGLU bit for bit.
            and get_exec().deterministic.rl_on_policy_target is None
        )

    @staticmethod
    def _quack_prefill_eligible(
        gate_up_proj: Optional["MergedColumnParallelLinear"],
    ) -> bool:
        if gate_up_proj is None or not is_cuda():
            return False

        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        return (
            isinstance(gate_up_proj.quant_method, UnquantizedLinearMethod)
            and gate_up_proj.params_dtype == torch.bfloat16
            and (current_arch().is_sm(10) or current_arch().is_sm(9, 0))
            and not get_exec().deterministic.enable_deterministic_inference
            and get_exec().deterministic.rl_on_policy_target is None
            # --bf16-gemm-backend torch promises cuBLAS for every BF16 GEMM.
            and get_exec().kernel.bf16_gemm_backend != "torch"
        )

    def _select_mode(
        self,
        gate_up_proj: Optional["MergedColumnParallelLinear"],
        hidden_size: int,
    ) -> Optional["DualGemmQuantMode"]:
        if gate_up_proj is None or not is_cuda():
            return None

        from sglang.kernels.ops.gemm.cutedsl_dual_gemm import (
            MAX_DUAL_GEMM_DECODE_TOKENS,
            DualGemmQuantMode,
            can_use_dual_gemm,
        )
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        gate_up_method = gate_up_proj.quant_method
        if isinstance(gate_up_method, UnquantizedLinearMethod):
            mode = (
                DualGemmQuantMode.UNQUANT
                if gate_up_proj.params_dtype in (torch.bfloat16, torch.float16)
                else None
            )
        else:
            from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
                CompressedTensorsLinearMethod,
            )
            from sglang.srt.layers.quantization.compressed_tensors.schemes import (
                CompressedTensorsW8A8Fp8,
            )
            from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

            layers = (gate_up_proj, self.down_proj)
            native_fp8 = all(
                isinstance(layer.quant_method, Fp8LinearMethod)
                and not (
                    layer.quant_method.block_quant
                    or layer.quant_method.use_marlin
                    or layer.quant_method.use_mxfp8
                )
                for layer in layers
            )
            compressed_fp8 = all(
                isinstance(layer.quant_method, CompressedTensorsLinearMethod)
                and isinstance(layer.scheme, CompressedTensorsW8A8Fp8)
                and layer.scheme.weight_block_size is None
                for layer in layers
            )
            if gate_up_proj.params_dtype in (
                torch.bfloat16,
                torch.float16,
            ) and (native_fp8 or compressed_fp8):
                mode = (
                    DualGemmQuantMode.DYNAMIC_PER_TOKEN
                    if getattr(self.down_proj, "input_scale", None) is None
                    else DualGemmQuantMode.STATIC_PER_TENSOR
                )
            else:
                mode = None

        local_intermediate_size = gate_up_proj.output_partition_sizes[0]
        if mode is not None and can_use_dual_gemm(
            MAX_DUAL_GEMM_DECODE_TOKENS,
            hidden_size,
            local_intermediate_size,
            mode,
        ):
            self.max_tokens = MAX_DUAL_GEMM_DECODE_TOKENS
            return mode
        return None

    def _select(
        self,
        x,
        gate_up_proj: "MergedColumnParallelLinear",
        act_fn,
        may_take_prefill: bool,
    ) -> Optional[DualGemmChoice]:
        """The kernel this call takes ("prefill", "mode"), or None for the caller's path.
        Called by select() only, which has checked the token gate
        (``may_take_prefill``) and rejected short batches on prefill-only layers."""
        input_tensor = x[0] if isinstance(x, tuple) else x
        if not input_tensor.is_cuda:
            # e.g. the CPU engine on a host that also has a CUDA GPU.
            return None
        if hasattr(gate_up_proj, "base_layer") or (
            self.tp_size > 1 and get_forward().sp_active
        ):
            return None
        if _has_forward_hooks(gate_up_proj, act_fn):
            return None
        if may_take_prefill and _is_prefill_forward():
            from sglang.kernels.ops.gemm.quack_swiglu_gemm import (
                quack_swiglu_gemm_supported,
            )

            if quack_swiglu_gemm_supported(x, gate_up_proj.weight):
                return "prefill"
        if self.mode is None:
            return None
        if self.mode == QUACK_SWIGLU:
            from sglang.kernels.ops.gemm.quack_swiglu_gemm import (
                quack_swiglu_gemm_supported,
            )

            ok = not torch.compiler.is_compiling() and quack_swiglu_gemm_supported(
                input_tensor, gate_up_proj.weight
            )
            return "mode" if ok else None
        return "mode" if 1 <= input_tensor.shape[0] <= self.max_tokens else None

    def select(
        self, x, gate_up_proj: "MergedColumnParallelLinear", act_fn=None
    ) -> Optional[DualGemmChoice]:
        """The fused kernel for this call ("prefill" or "mode"), or None for the
        caller's unfused path. Pass it to __call__. ``act_fn``: the caller's
        activation module, so a forward hook on it keeps the unfused path (the
        fused kernels never call it)."""
        min_tokens = self.quack_prefill_min_tokens
        if min_tokens is None:
            if self.mode is None:
                return None
            return self._select(x, gate_up_proj, act_fn, may_take_prefill=False)
        may_take_prefill = _reaches_prefill_gate(x, min_tokens)
        if not may_take_prefill and self.mode is None:
            # Prefill-only layers (e.g. SM90, Gemma): a decode batch leaves here.
            return None
        return self._select(x, gate_up_proj, act_fn, may_take_prefill)

    def __call__(
        self,
        x,
        gate_up_proj: "MergedColumnParallelLinear",
        choice: DualGemmChoice,
    ):
        """``choice``: what select() returned for ``x`` ("prefill" or "mode"). Call
        only when it is not None."""
        if choice == "prefill":
            from sglang.kernels.ops.gemm import dual_gemm_swiglu_quack_prefill

            return dual_gemm_swiglu_quack_prefill(
                x, gate_up_proj.weight, self.activation
            )

        if self.mode == QUACK_SWIGLU:
            from sglang.kernels.ops.gemm import dual_gemm_swiglu_quack

            return dual_gemm_swiglu_quack(x, gate_up_proj.weight)

        if not self.mode.is_quantized:
            from sglang.kernels.ops.gemm import dual_gemm_swiglu

            return dual_gemm_swiglu(x, gate_up_proj.weight)

        from sglang.kernels.ops.gemm import dual_gemm_swiglu_fp8

        if isinstance(x, tuple):
            quantized_x, x_scale = x[:2]
            output_dtype = x[2] if len(x) > 2 else torch.bfloat16
        else:
            from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

            output_dtype = x.dtype
            quantized_x, x_scale = scaled_fp8_quant(
                x,
                gate_up_proj.input_scale,
                use_per_token_if_dynamic=True,
            )

        quantized_activation, activation_scale = dual_gemm_swiglu_fp8(
            quantized_x,
            gate_up_proj.weight.T,
            x_scale,
            gate_up_proj.weight_scale,
            self.down_proj.input_scale,
            quant_mode=self.mode,
        )
        # The down projection consumes this tuple without quantizing again. The
        # original dtype controls its output type.
        return quantized_activation, activation_scale, output_dtype
