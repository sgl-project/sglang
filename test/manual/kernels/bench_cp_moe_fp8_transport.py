"""Benchmark the CP MoE input preparation: BF16 gather vs FP8 transport.

Providers:
- ``bf16``: gather BF16 rows over attention CP, then route and quantize them
- ``fp8`` : route and quantize local rows, then gather the packed FP8 payload

Covers input preparation only, not the MoE GEMMs. Usage::

    python test/manual/kernels/bench_cp_moe_fp8_transport.py
"""

import atexit
import logging
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import get_benchmark_range, multigpu_bench_main
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.layer_boundary.layout import Layout, SumGroup, TokenAxis
from sglang.srt.layers.layer_boundary.row_transport import TransportRows
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.models.deepseek_common.cp_moe_fp8_transport import CpMoeFp8Transport
from sglang.srt.runtime_context import get_parallel

HIDDEN = 4096
TOTAL_ROWS = get_benchmark_range([4096, 8192, 17408, 32768, 65536], [8192])
WORLD_SIZES = [4]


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

    def gate_and_topk(self, x):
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


@cache_once
def _init():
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
    coord.pynccl_comm = PyNcclCommunicator(coord.cpu_group, device=rank)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    torch.cuda.set_stream(torch.cuda.Stream())
    return coord


@marker.parametrize("total_rows", TOTAL_ROWS)
@marker.benchmark("provider", ["bf16", "fp8"], gate=["fp8"])
def benchmark(total_rows: int, provider: str):
    coord = _init()
    layer = RouterFixture()
    x = torch.randn(
        total_rows // coord.world_size, HIDDEN, device="cuda", dtype=torch.bfloat16
    )
    if provider == "bf16":

        def fn(value):
            full = attn_cp_interleave_gather(value)
            topk = layer.topk(full, layer.gate(full))
            q, scale = sglang_per_token_group_quant_fp8(full, 128)
            return q, scale, topk.topk_weights, topk.topk_ids

    else:
        bind = SimpleNamespace(
            moe=layer, runner_backend=SimpleNamespace(is_deep_gemm=lambda: False)
        )
        source = Layout(frozenset({TokenAxis.ATTN_CP}))
        rows = TransportRows(source, Layout(frozenset()), source, SumGroup.MOE_OUTPUT)
        batch = SimpleNamespace(
            num_token_non_padded=None, global_num_token_non_padded_cpu=None
        )

        def fn(value):
            return CpMoeFp8Transport(bind, value, batch, rows).prepared

    return marker.do_bench(
        fn,
        input_args=(x,),
        graph_context_fn=lambda: coord.pynccl_comm.change_state(enable=True),
        sync_multigpu_fn=lambda: dist.barrier(coord.device_group),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    multigpu_bench_main(
        name=__name__,
        file=__file__,
        num_gpus=WORLD_SIZES,
        main_fn=benchmark.run,
    )
