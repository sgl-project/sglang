"""Check MLU Indexer selections against FP32 CPU scoring, without model weights.

Exercises K-only prefill and ragged/paged scoring with and without row chunking.
Q/K projection is replaced by prepared tensors; cache writes, batch metadata,
TMO scoring and physical-slot selection run their real implementations.

Run on one MLU:
    python test/registered/kernels/ops/attention/test_dsa_indexer_mlu.py
"""

import unittest
from unittest.mock import Mock, patch

import torch
import torch_mlu_ops

from sglang.srt.layers.attention import mqa_logits_utils
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.kernels.dsa_indexer_mlu import (
    create_forward_batch,
    create_indexer,
    enter_mlu_indexer_scope,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


class TestDSAIndexerMLU(CustomTestCase):
    def test_k_only_prefill_then_scoring(self):
        """The first scored chunk must see the key written at the top-k limit."""
        enter_mlu_indexer_scope(self)
        indexer = create_indexer()
        case = create_forward_batch(prefill=True, lengths=[indexer.index_topk + 2])
        batch = case.batch
        slots = batch.out_cache_loc
        prefix = batch.extend_prefix_lens_cpu[0]
        q, k, weights = (t.to("mlu") for t in (case.q, case.k, case.weights))
        cache = case.backend.token_to_kv_pool.get_index_k_buffer(0)
        cache = cache.view(-1, k.shape[-1])

        # Split the three new tokens into K-only prefill and scored prefill.
        with (
            forward_context(ForwardContext(attn_backend=case.backend)),
            patch.multiple(
                indexer,
                _get_k_bf16=Mock(return_value=k[:1]),
                _get_q_k_bf16=Mock(return_value=(q[1:], k[1:], None)),
                _project_and_scale_head_gates=Mock(return_value=weights[1:]),
            ),
        ):
            for start, end in ((0, 1), (1, 3)):
                batch.seq_lens_cpu.fill_(prefix + end)
                batch.seq_lens.fill_(prefix + end)
                batch.seq_lens_sum = prefix + end
                batch.extend_prefix_lens_cpu = [prefix + start]
                batch.extend_seq_lens_cpu = [end - start]
                batch.extend_seq_lens.fill_(end - start)
                batch.out_cache_loc = slots[start:end]
                case.backend.init_forward_metadata(batch)
                actual = indexer.forward_mlu(
                    x=k[start:end],
                    q_lora=q[start:end],
                    positions=torch.arange(prefix + start, prefix + end, device="mlu"),
                    forward_batch=batch,
                    layer_id=0,
                )
                torch.testing.assert_close(
                    cache[batch.out_cache_loc], k[start:end], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    actual.cpu().sort(1).values, case.expected[start:end].sort(1).values
                )

    def test_selection_matches_reference(self):
        enter_mlu_indexer_scope(self)
        for page_size in (1, 16, 32, 64, 128):
            for name, prefill, short, chunked in (
                ("k_only_prefill", True, True, False),
                ("prefill", True, False, False),
                ("chunked_prefill", True, False, True),
                ("decode", False, False, False),
                ("chunked_decode", False, False, True),
            ):
                if page_size != 64 and (short or chunked):
                    continue
                with (
                    self.subTest(case=name, page_size=page_size),
                    patch.object(
                        torch_mlu_ops,
                        "get_indexer_paged_mqa_logits_metadata",
                        wraps=torch_mlu_ops.get_indexer_paged_mqa_logits_metadata,
                    ) as scheduling,
                ):
                    indexer = create_indexer()
                    case = create_forward_batch(
                        prefill=prefill, short=short, page_size=page_size
                    )
                    self.assertEqual(scheduling.call_count, 0)
                    q, k, weights = (
                        t.to("mlu") for t in (case.q, case.k, case.weights)
                    )
                    scorer = (
                        "indexer_mqa_logits" if prefill else "indexer_paged_mqa_logits"
                    )
                    with (
                        forward_context(ForwardContext(attn_backend=case.backend)),
                        patch.multiple(
                            indexer,
                            _get_q_k_bf16=Mock(return_value=(q, k, None)),
                            _get_k_bf16=Mock(return_value=k),
                            _project_and_scale_head_gates=Mock(return_value=weights),
                            _get_mqa_logits_budget_bytes=Mock(
                                return_value=1024 if chunked else 2**30
                            ),
                        ),
                        patch.object(
                            mqa_logits_utils, "MQA_LOGITS_STATIC_SKIP_ELEMS", 0
                        ),
                        patch.object(
                            torch_mlu_ops, scorer, wraps=getattr(torch_mlu_ops, scorer)
                        ) as scoring,
                    ):
                        actual = indexer.forward_mlu(
                            x=k,
                            q_lora=q,
                            positions=torch.arange(q.shape[0], device="mlu"),
                            forward_batch=case.batch,
                            layer_id=0,
                        ).cpu()
                    self.assertEqual(
                        scoring.call_count, 0 if short else q.shape[0] if chunked else 1
                    )
                    if prefill and chunked:
                        # The tiny budget forces one whole request per K gather.
                        self.assertEqual(
                            max(
                                c.kwargs["kv"].shape[0] for c in scoring.call_args_list
                            ),
                            case.batch.seq_lens_cpu.max().item(),
                        )
                    self.assertEqual(
                        scheduling.call_count,
                        0 if prefill else q.shape[0] if chunked else 1,
                    )
                    torch.testing.assert_close(
                        actual.sort(1).values,
                        case.expected.sort(1).values,
                        rtol=0,
                        atol=0,
                    )


if __name__ == "__main__":
    unittest.main()
