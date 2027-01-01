"""Check MLU decode Indexer graph replay with changing requests and contexts.

Real metadata refresh, cache writes, scoring and selection are captured;
projections use prepared Q/K. After request reordering and context changes,
replay must match freshly prepared eager metadata without reentering Python.

Run on one MLU:
    python test/registered/cuda_graph/test_dsa_indexer_mlu.py
"""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.mlu.graph_runner.full_graph_backend import (
    FullMLUGraphBackend,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.kernels.dsa_indexer_mlu import (
    create_forward_batch,
    create_indexer,
    enter_mlu_indexer_scope,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


class TestDSAIndexerDecodeGraphMLU(CustomTestCase):
    def test_decode_capture_and_replay(self):
        enter_mlu_indexer_scope(self)
        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                self._check_capture_and_replay(chunked)

    def _check_capture_and_replay(self, chunked):
        indexer = create_indexer()
        case = create_forward_batch(prefill=False, lengths=[37440, 576, 37440])
        q, k, weights = (t.to("mlu") for t in (case.q, case.k, case.weights))
        positions = torch.arange(q.shape[0], device="mlu")
        capture_states = []
        attn_backend = case.backend
        attn_backend.device = q.device
        attn_backend.indexer_q_dtype = q.dtype
        attn_backend.init_cuda_graph_state(
            max_bs=case.batch.batch_size, max_num_tokens=q.shape[0]
        )
        # Two rows per chunk leaves a partial last chunk on the three-request batch.
        budget = patch(
            "sglang.srt.hardware_backend.mlu.attention.dsa_backend._paged_mqa_rows_per_chunk",
            return_value=2,
        )
        with budget if chunked else nullcontext():
            attn_backend.init_forward_metadata_out_graph(case.batch, in_capture=True)

        def project(q_lora, x, positions, **kwargs):
            capture_states.append(torch.mlu.is_current_stream_capturing())
            # Tag each write so stale positions or slots cannot pass on replay.
            key = x.clone()
            key[:, -1] = positions
            return q_lora, key, None

        def forward():
            return indexer.forward_mlu(
                x=k, q_lora=q, positions=positions, forward_batch=case.batch, layer_id=0
            )

        def graph_forward():
            attn_backend.init_forward_metadata_in_graph(case.batch)
            return forward()

        with (
            forward_context(ForwardContext(attn_backend=case.backend)),
            get_parallel().override(tp_group=NS(barrier=lambda: None)),
            patch.multiple(
                indexer,
                _get_q_k_bf16=Mock(side_effect=project),
                _project_and_scale_head_gates=Mock(return_value=weights),
                _get_mqa_logits_budget_bytes=Mock(return_value=2**30),
            ),
        ):
            backend = FullMLUGraphBackend(NS(device_module=torch.mlu, _profiler=None))
            self.addCleanup(backend.cleanup)
            shape = ShapeKey(size=case.batch.batch_size)
            with backend.capture_session(torch.mlu.Stream()):
                backend.capture_one(shape, graph_forward)
            self.assertTrue(capture_states[-1])
            cache = attn_backend.token_to_kv_pool.get_index_k_buffer(0)
            cache = cache.view(-1, k.shape[-1])
            expected_cache = cache.clone()
            for step, (requests, lengths) in enumerate(
                (
                    ([1, 2, 0], [576, 37440, 37440]),
                    ([0, 1, 2], [37439, 575, 37439]),
                )
            ):
                positions.add_(1)
                case.batch.req_pool_indices.copy_(
                    torch.tensor(requests, device=q.device)
                )
                case.batch.seq_lens_cpu.copy_(torch.tensor(lengths))
                case.batch.seq_lens.copy_(case.batch.seq_lens_cpu)
                case.batch.out_cache_loc.copy_(
                    attn_backend.req_to_token[
                        case.batch.req_pool_indices, case.batch.seq_lens - 1
                    ]
                )
                attn_backend.init_forward_metadata_out_graph(case.batch)
                # Poison the targets so a missed write cannot reuse a warmup key.
                slots = case.batch.out_cache_loc
                cache[slots] = -1
                expected_cache[slots] = k
                expected_cache[slots, -1] = positions.to(k.dtype)
                capture_states.clear()
                actual = backend.replay(shape, case.batch).clone()
                self.assertEqual(capture_states, [])
                torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
                attn_backend.init_forward_metadata(case.batch)
                torch.testing.assert_close(actual, forward(), rtol=0, atol=0)
                if step == 0:
                    first = actual.clone()
                else:
                    self.assertFalse(torch.equal(first, actual))


if __name__ == "__main__":
    unittest.main()
