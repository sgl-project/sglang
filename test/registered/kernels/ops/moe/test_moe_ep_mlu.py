"""Check EP2 BF16 MoE routing and graph replay against a CPU reference.

Uneven cross-rank routes expose wrong expert shards, token order or weights;
prefill and decode must select the transport required by each deepep mode.
Changing routes on replay exposes stale communication metadata. Two prefill
buckets share a layer to check that captured calls keep independent state.
All2AllV runs between prefill graph segments; CNCLEP stays inside the full
decode graph.
"""

import unittest

import torch

from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.moe.token_dispatcher.base import DispatchOutputFormat
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    enable_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_forward
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.mlu.kernels.moe import (
    deepseek_moe_reference,
    make_deepseek_moe,
    mlu_moe_test_context,
    moe_reference,
    spawn_mlu_workers,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=90, suite="extra-test-2-mlu")


@torch.inference_mode()
def _run_ep_worker(rank: int, init_method: str, mode: str):
    with mlu_moe_test_context(
        rank=rank,
        init_method=init_method,
        tp_size=2,
        ep_size=2,
        moe_a2a_backend="mlu",
        deepep_mode=mode,
        max_running_requests=16,
        chunked_prefill_size=16,
    ):
        torch.manual_seed(17)
        decoder = torch.nn.Module()
        with layer_stack():
            decoder.mlp = make_deepseek_moe(hidden_size=256)
            _, decoder.ffn_boundary = append_stages(
                (declare_attn(), torch.nn.Identity()),
                (declare_ffn(sparse=True), torch.nn.Identity()),
            )
        layer = decoder.mlp.experts
        reference = torch.nn.Module()
        reference.num_experts = 4
        reference.w13_weight = torch.randn(4, 256, 256, dtype=torch.bfloat16) * 0.02
        reference.w2_weight = torch.randn(4, 256, 128, dtype=torch.bfloat16) * 0.02
        layer.w13_weight.copy_(reference.w13_weight[rank * 2 : (rank + 1) * 2])
        layer.w2_weight.copy_(reference.w2_weight[rank * 2 : (rank + 1) * 2])
        rows = 7 - rank * 2
        x = torch.randn(rows, 256, dtype=torch.bfloat16) + rank * 0.25
        ids = torch.tensor([[0, 2], [2, 0], [2, 3], [0, 2], [2, 0], [1, 2], [0, 3]])
        ids = (ids[:rows] + rank) % 4
        weights = torch.rand(rows, 2) * 1.3 + 0.1
        inputs = x.to("mlu")
        routes = StandardTopKOutput(
            topk_weights=weights.to("mlu"),
            topk_ids=ids.to("mlu"),
            router_logits=None,
        )
        current_platform.post_load_model(decoder)
        if mode != "normal":
            # The FFN splits 16 rows over TP2. Each of the eight rows routes twice.
            assert layer.dispatcher.state.max_routes_per_rank == 16
        # An extra all-reduce after A2A would mix tokens from different ranks.
        with get_forward().scoped(is_extend_in_batch=True):
            actual = decoder.mlp(inputs[:5])
        expected = deepseek_moe_reference(decoder.mlp, x[:5], reference)
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=7.5e-3)

        expected_formats = {
            "normal": (DispatchOutputFormat.DEEPEP_NORMAL,) * 2,
            "auto": (
                DispatchOutputFormat.DEEPEP_NORMAL,
                DispatchOutputFormat.DEEPEP_LL,
            ),
            "low_latency": (DispatchOutputFormat.DEEPEP_LL,) * 2,
        }[mode]
        expected = moe_reference(reference, x, ids, weights)
        for is_prefill, expected_format in zip((True, False), expected_formats):
            with get_forward().scoped(is_extend_in_batch=is_prefill):
                dispatch_output = layer.dispatcher.dispatch(inputs, routes)
                assert dispatch_output.format == expected_format, (
                    f"mode={mode}, prefill={is_prefill}: "
                    f"expected {expected_format}, got {dispatch_output.format}"
                )
                combine_input = layer.run_moe_core(dispatch_output=dispatch_output)
                actual = layer.dispatcher.combine(combine_input=combine_input)
            torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=2e-3)
        is_prefill = mode != "low_latency"
        stream = torch.mlu.Stream()
        captures = []
        for bucket_rows in (rows, rows - 2) if is_prefill else (rows,):
            inputs = x[:bucket_rows].to("mlu")
            routes = StandardTopKOutput(
                topk_weights=weights[:bucket_rows].to("mlu"),
                topk_ids=ids[:bucket_rows].to("mlu"),
                router_logits=None,
            )
            stream.wait_stream(torch.mlu.current_stream())
            with (
                torch.mlu.stream(stream),
                get_forward().scoped(is_extend_in_batch=is_prefill),
            ):
                for _ in range(2):
                    layer(inputs + 0, routes) + 0
            torch.mlu.synchronize()
            if is_prefill:
                graph = BreakableCUDAGraph()
                with (
                    enable_breakable_cuda_graph(),
                    prefill_graph_scope(full_graph=False),
                    get_forward().scoped(is_extend_in_batch=True),
                    BreakableCUDAGraphCapture(
                        graph, pool=torch.mlu.graph_pool_handle(), stream=stream
                    ),
                ):
                    # Both captured segments must use the current replay's values.
                    actual = layer(inputs + 0, routes) + 0
            else:
                graph = torch.mlu.MLUGraph()
                with torch.mlu.graph(graph, stream=stream):
                    actual = layer(inputs + 0, routes) + 0
            captures.append((graph, inputs, routes, actual, bucket_rows))
        for step in (1, 2):
            # Replay A after capturing B, then alternate buckets on the same layer.
            for graph, inputs, routes, actual, bucket_rows in captures:
                new_x = x[:bucket_rows] + step * 0.25
                new_ids = (ids[:bucket_rows] + step) % 4
                new_weights = weights[:bucket_rows] / (step + 1)
                inputs.copy_(new_x)
                routes.topk_ids.copy_(new_ids)
                routes.topk_weights.copy_(new_weights)
                graph.replay()
                torch.testing.assert_close(
                    actual.cpu(),
                    moe_reference(reference, new_x, new_ids, new_weights),
                    rtol=2e-2,
                    atol=2e-3,
                )


def _run_alltoallv_worker(rank: int, init_method: str):
    for mode in ("normal", "auto"):
        _run_ep_worker(rank, f"{init_method}-{mode}", mode)


class TestMoeEPMLU(CustomTestCase):
    def test_alltoallv(self):
        spawn_mlu_workers(_run_alltoallv_worker, 2)

    def test_cnclep_capture_replay(self):
        spawn_mlu_workers(_run_ep_worker, 2, "low_latency")


if __name__ == "__main__":
    unittest.main()
