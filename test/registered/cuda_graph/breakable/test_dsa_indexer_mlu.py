"""Check the MLU prefill Indexer's eager boundary inside BCG.

The Indexer must run between graph segments on replay, not during capture;
its updated selections must reach the captured consumer on every replay.
Uses prepared projections and real cache/scoring, without model weights.

Run on one MLU:
    python test/registered/cuda_graph/breakable/test_dsa_indexer_mlu.py
"""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import mqa_logits_utils
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    enable_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    set_tc_piecewise_forward_context,
)
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.kernels.dsa_indexer_mlu import (
    create_forward_batch,
    create_indexer,
    enter_mlu_indexer_scope,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


class TestDSAIndexerBCGMLU(CustomTestCase):
    def test_prefill_eager_boundary_and_replay(self):
        enter_mlu_indexer_scope(self)
        indexer = create_indexer()
        case = create_forward_batch(prefill=True)
        q, k, weights = (t.to("mlu") for t in (case.q, case.k, case.weights))
        positions = torch.arange(q.shape[0], device="mlu")
        output = torch.empty_like(case.expected, device="mlu")
        eager_calls = []

        def project(q_lora, x, *args, **kwargs):
            self.assertFalse(torch.mlu.is_current_stream_capturing())
            eager_calls.append(True)
            return q_lora, x, None

        def pipeline():
            prepared_q = q + 0
            selected = indexer.forward_mlu(
                x=k,
                q_lora=prepared_q,
                positions=positions,
                forward_batch=case.batch,
                layer_id=0,
            )
            output.copy_(selected + 1)

        with (
            forward_context(ForwardContext(attn_backend=case.backend)),
            set_tc_piecewise_forward_context(
                forward_batch=case.batch,
                attention_layers=[],
                quant_config=None,
                moe_layers=[],
                moe_fusions=[],
                dsa_indexers=[indexer],
            ),
            patch.multiple(
                indexer,
                _get_q_k_bf16=Mock(side_effect=project),
                _project_and_scale_head_gates=Mock(return_value=weights),
                _get_mqa_logits_budget_bytes=Mock(return_value=2**30),
            ),
            patch.object(mqa_logits_utils, "MQA_LOGITS_STATIC_SKIP_ELEMS", 0),
        ):
            pipeline()  # Warm up real cache/scoring kernels outside capture.
            torch.mlu.synchronize()
            eager_calls.clear()
            graph = BreakableCUDAGraph()
            with enable_breakable_cuda_graph():
                with BreakableCUDAGraphCapture(graph, stream=torch.mlu.Stream()):
                    pipeline()
                self.assertEqual(eager_calls, [])
                self.assertEqual(len(graph._segments), 2)
            for step in range(2):
                q[:, :, :2].copy_(q[:, :, :2].flip(-1))
                output.fill_(-99)
                eager_calls.clear()
                with enable_breakable_cuda_graph():
                    graph.replay()
                actual = output.clone()
                self.assertEqual(len(eager_calls), 1)
                expected = indexer.forward_mlu(
                    x=k,
                    q_lora=q,
                    positions=positions,
                    forward_batch=case.batch,
                    layer_id=0,
                )
                torch.testing.assert_close(actual, expected + 1, rtol=0, atol=0)
                if step == 0:
                    first = actual.clone()
                else:
                    self.assertFalse(torch.equal(first, actual))


if __name__ == "__main__":
    unittest.main()
