"""Qwen MegaMoE decode routing and shared-expert scheduling on SAIL."""

from contextlib import nullcontext
from functools import partial

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.deep_gemm import entrypoint
from sglang.srt.hardware_backend.sail.moe.mega_moe import _mega_moe_mma_type
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    get_bf16_gemm_backend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_disagg, get_platform


class _DecodeRouter(ReplicatedLinear):
    """DeepGEMM needs contiguous BF16 NT operands on the same device.

    The Qwen4-Exp 2560 -> 512 projection and 2..32 decode rows are tuning
    choices for M890. Other sizes retain normal ReplicatedLinear dispatch.
    """

    def forward(self, x):
        if (
            not torch.compiler.is_compiling()
            and self.bias is None
            and type(self.quant_method) is UnquantizedLinearMethod
            and "apply" not in vars(self.quant_method)
            and x.is_cuda
            and x.ndim == 2
            and 2 <= x.shape[0] <= 32
            and x.shape[1] == 2560
            and self.weight.shape == (512, 2560)
            and x.dtype == self.weight.dtype == torch.bfloat16
            and x.device == self.weight.device
            and x.is_contiguous()
            and self.weight.is_contiguous()
            and get_bf16_gemm_backend().is_auto()
            and not is_batch_invariant_mode_enabled()
        ):
            try:
                return entrypoint.bf16_router_gemm_nt(x, self.weight), None
            except NotImplementedError:
                pass
        return super().forward(x)


def configure_mega_moe(config, is_nextn):
    """Choose the router before layer construction, preserving hooks and LoRA."""
    if getattr(config, "model_type", None) != "qwen4_exp_text":
        return ReplicatedLinear, None
    decode = not is_nextn and get_disagg().disaggregation_mode == "decode"
    tuned_shape = config.hidden_size == 2560 and config.num_experts == 512
    router = ReplicatedLinear
    if (
        decode
        and tuned_shape
        and get_platform().device_sm == 89
        and entrypoint.ENABLE_JIT_DEEPGEMM
        and callable(getattr(entrypoint.deep_gemm, "bf16_gemm_nt", None))
    ):
        router = _DecodeRouter
    # Top-10 and at most 192 verify rows delimit the overlap tuning window.
    # Neither limit is imposed by the gate or shared-add kernels.
    overlap = tuned_shape and config.num_experts_per_tok == 10
    if not (decode or overlap):
        return router, None
    return router, partial(_route_and_share, decode=decode, overlap=overlap)


def _route_and_share(block, x, batch, decode, overlap):
    mode = batch.forward_mode if batch is not None else None
    verify = mode is not None and mode.is_target_verify()
    gated = (
        block.shared_expert is not None
        and block.shared_expert_gate is not None
        and x.dtype == torch.bfloat16
    )
    defer_gate = decode and gated and mode is not None and (verify or mode.is_decode())
    overlap = (
        overlap
        and verify
        and gated
        and x.is_cuda
        and 0 < x.shape[0] <= 192
        and not block.enable_shared_expert_fusion
        and block.alt_stream is not None
        and envs.SGLANG_SAIL_QWEN_MEGAMOE_OVERLAP.get()
        and x.is_contiguous()
        and block.shared_expert_gate.weight.dtype == torch.bfloat16
        and block.shared_expert_gate.weight.is_contiguous()
        and not torch.compiler.is_compiling()
        and not is_in_breakable_cuda_graph()
        and _mega_moe_mma_type(block.experts) in ("fp4xfp4", "mxf4xmxf4")
    )
    stream = block.alt_stream if overlap else None
    if overlap:
        stream.wait_stream(torch.cuda.current_stream())
        x.record_stream(stream)
    else:
        logits, _ = block.gate(x)
    with torch.cuda.stream(stream) if overlap else nullcontext():
        shared = block._forward_shared_experts(x, apply_gate=not defer_gate)
        gate = block.shared_expert_gate(x) if defer_gate else None
    if overlap:
        logits, _ = block.gate(x)
    if shared is None:
        return logits, None
    return logits, partial(_finish_shared, shared, gate, stream)


def _finish_shared(shared, gate, stream, routed):
    if stream is not None:
        current = torch.cuda.current_stream()
        current.wait_stream(stream)
        shared.record_stream(current)
        if gate is not None:
            gate.record_stream(current)
    if gate is None:
        routed.add_(shared)
    else:
        from sglang.srt.hardware_backend.sail.moe.shared_gate_finalize import (
            sigmoid_gate_mul_add_bf16,
        )

        sigmoid_gate_mul_add_bf16(routed, shared, gate)
