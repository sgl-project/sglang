"""Shared setup for the CP MoE FP8 transport's multi-GPU test and benchmark."""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.layer_boundary.layout import Layout, SumGroup, TokenAxis
from sglang.srt.layers.layer_boundary.row_transport import TransportRows
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.models.deepseek_common.cp_moe_fp8_transport import CpMoeFp8Transport
from sglang.srt.runtime_context import get_parallel

HIDDEN = 4096


class RouterFixture:
    """Synthetic weights with the production gate and top-k kernels."""

    def __init__(self):
        torch.manual_seed(42)
        self.weight = (
            torch.randn(288, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.01
        )
        self.bias = torch.zeros(288, device="cuda", dtype=torch.float32)

    def gate(self, x):
        return linear_bf16_fp32(x, self.weight)

    def gate_and_topk(self, x, **_):
        return self.topk(x, self.gate(x))

    def topk(self, x, logits):
        weights, ids = moe_fused_gate(
            logits,
            self.bias,
            topk=9,
            scoring_func="sigmoid",
            num_fused_shared_experts=1,
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=False,
            num_expert_group=1,
            topk_group=1,
        )
        return StandardTopKOutput(weights, ids, None)


def init_attn_cp_world():
    rank = int(os.environ["LOCAL_RANK"])
    size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo")
    coord = ps.init_world_group(list(range(size)), rank, "nccl")
    get_parallel().override_permanently(
        world_group=coord,
        tp_group=coord,
        attn_cp_group=coord,
        tp_size=size,
        tp_rank=rank,
        attn_cp_size=size,
        attn_cp_rank=rank,
        attn_tp_size=1,
        attn_dp_size=1,
    )
    torch.cuda.set_stream(torch.cuda.Stream())
    coord.pynccl_comm = PyNcclCommunicator(coord.cpu_group, device=rank)
    return coord


def bf16_gather_then_route(layer, value):
    full = attn_cp_interleave_gather(value)
    topk = layer.topk(full, layer.gate(full))
    q, scale = sglang_per_token_group_quant_fp8(full, 128)
    return q, scale, topk.topk_weights, topk.topk_ids


def fp8_transport(layer, value, batch):
    """A transport whose Triton runner skips the DeepGEMM layout query."""
    bind = SimpleNamespace(
        moe=layer, runner_backend=SimpleNamespace(is_deep_gemm=lambda: False)
    )
    source = Layout(frozenset({TokenAxis.ATTN_CP}))
    rows = TransportRows(source, Layout(frozenset()), source, SumGroup.MOE_OUTPUT)
    return CpMoeFp8Transport(bind, value, batch, rows)
