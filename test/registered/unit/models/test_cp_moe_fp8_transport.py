"""CP MoE FP8 transport preparation and return collectives on four CUDA ranks.

python test/registered/unit/models/test_cp_moe_fp8_transport.py   # relaunches under torchrun
"""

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
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=240, stage="extra-b", runner_config="8-gpu-h200")


class RouterFixture:
    """Synthetic weights with the production gate and top-k kernels."""

    def __init__(self):
        torch.manual_seed(42)
        self.weight = torch.randn(288, 4096, device="cuda", dtype=torch.bfloat16) * 0.01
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


@torch.inference_mode()
def test_cp_moe_fp8_transport_chain():
    rank = int(os.environ["LOCAL_RANK"])
    size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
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
    layer = RouterFixture()
    bind = SimpleNamespace(
        moe=layer, runner_backend=SimpleNamespace(is_deep_gemm=lambda: False)
    )
    source = Layout(frozenset({TokenAxis.ATTN_CP}))
    rows = TransportRows(source, Layout(frozenset()), source, SumGroup.MOE_OUTPUT)
    batch = SimpleNamespace(
        num_token_non_padded=None, global_num_token_non_padded_cpu=7
    )
    torch.cuda.set_stream(torch.cuda.Stream())
    comm = PyNcclCommunicator(coord.cpu_group, device=rank)
    coord.pynccl_comm = comm

    def baseline(value):
        full = attn_cp_interleave_gather(value)
        topk = layer.topk(full, layer.gate(full))
        q, scale = sglang_per_token_group_quant_fp8(full, 128)
        return q, scale, topk.topk_weights, topk.topk_ids

    def optimized(value):
        transport = CpMoeFp8Transport(bind, value, batch, rows)
        assert transport.prepared is not None
        return transport.prepared

    try:
        with comm.change_state(enable=True):
            for total in (4096, 8192, 17408, 32768, 65536):
                torch.manual_seed(1234 + rank)
                x = torch.randn(
                    total // size, 4096, device="cuda", dtype=torch.bfloat16
                )
                for updated in (False, True):
                    if updated:
                        x.mul_(0.5).add_(0.1)
                    ref, actual = baseline(x), optimized(x)
                    torch.cuda.synchronize()
                    assert torch.equal(
                        ref[0].view(torch.uint8), actual[0].view(torch.uint8)
                    )
                    torch.testing.assert_close(ref[1], actual[1], rtol=0, atol=0)
                    assert torch.equal(ref[3], actual[3])
                    torch.testing.assert_close(ref[2], actual[2], rtol=1e-5, atol=1e-6)

                small = x[:3]
                fallback = CpMoeFp8Transport(bind, small, batch, rows)
                assert fallback.prepared is None
                torch.testing.assert_close(
                    fallback.input, attn_cp_interleave_gather(small)
                )
                with fallback.scope():
                    assert batch.global_num_token_non_padded_cpu == 3 * size
                assert batch.global_num_token_non_padded_cpu == 7
                partial = torch.full(
                    (3 * size, 8), rank + 1, device="cuda", dtype=torch.bfloat16
                )
                returned = fallback.return_output(partial)
                assert returned.shape == (3, 8)
                torch.testing.assert_close(
                    returned, torch.full_like(returned, size * (size + 1) / 2)
                )
                fallback.release()

                # Graph replay reads the updated input, not captured routing.
                optimized(x)
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = optimized(x)
                x.add_(0.1)
                graph.replay()
                expected = baseline(x)
                torch.cuda.synchronize()
                assert torch.equal(
                    captured[0].view(torch.uint8), expected[0].view(torch.uint8)
                )
                ref_ids, ref_order = expected[3].sort(dim=-1)
                new_ids, new_order = captured[3].sort(dim=-1)
                assert torch.equal(new_ids, ref_ids), "expert sets changed in replay"
                torch.testing.assert_close(captured[1], expected[1], rtol=0, atol=0)
                torch.testing.assert_close(
                    captured[2].gather(1, new_order),
                    expected[2].gather(1, ref_order),
                    rtol=1e-5,
                    atol=1e-6,
                )
                del graph, captured, expected
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[4], timeout=600)
