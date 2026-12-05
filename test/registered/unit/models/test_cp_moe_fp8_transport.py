"""CP MoE FP8 transport preparation and return collectives on four CUDA ranks.

python test/registered/unit/models/test_cp_moe_fp8_transport.py   # relaunches under torchrun
"""

from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.cp_moe_fp8_fixtures import (
    HIDDEN,
    RouterFixture,
    bf16_gather_then_route,
    fp8_transport,
    init_attn_cp_world,
)
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=240, stage="extra-b", runner_config="8-gpu-h200")


@torch.inference_mode()
def test_cp_moe_fp8_transport_chain():
    coord = init_attn_cp_world()
    rank, size = coord.rank_in_group, coord.world_size
    layer = RouterFixture()
    batch = SimpleNamespace(
        num_token_non_padded=None, global_num_token_non_padded_cpu=7
    )

    def optimized(value):
        prepared = fp8_transport(layer, value, batch).prepared
        assert prepared is not None
        return prepared

    try:
        with coord.pynccl_comm.change_state(enable=True):
            torch.manual_seed(1234 + rank)
            x = torch.randn(17408 // size, HIDDEN, device="cuda", dtype=torch.bfloat16)
            ref, actual = bf16_gather_then_route(layer, x), optimized(x)
            torch.cuda.synchronize()
            assert torch.equal(ref[0].view(torch.uint8), actual[0].view(torch.uint8))
            torch.testing.assert_close(ref[1], actual[1], rtol=0, atol=0)
            assert torch.equal(ref[3], actual[3])
            torch.testing.assert_close(ref[2], actual[2], rtol=1e-5, atol=1e-6)

            small = x[:3]
            fallback = fp8_transport(layer, small, batch)
            assert fallback.prepared is None
            torch.testing.assert_close(fallback.input, attn_cp_interleave_gather(small))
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
            expected = bf16_gather_then_route(layer, x)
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
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[4], timeout=600)
