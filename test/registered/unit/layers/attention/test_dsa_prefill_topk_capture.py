import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.dsa import dsa_prefill_cuda_graph
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mha
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"
_SPLIT = "sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph"
_CAPTURER = "sglang.srt.state_capturer.indexer_topk"

# One prefill batch of two 2-token prompts: the second request's keys start at
# row 2 of the batch-flattened KV, so its kernel indices are shifted by 2.
_SEQUENCE_TOPK = torch.tensor([[0, -1], [0, 1], [0, -1], [0, 1]], dtype=torch.int32)
_KERNEL_TOPK = torch.tensor([[0, -1], [0, 1], [2, -1], [2, 3]], dtype=torch.int32)
_LAYER_ID = 3


def _write_kernel_topk(topk_result):
    topk_result.copy_(_KERNEL_TOPK)
    return _SEQUENCE_TOPK.clone()


def _make_indexer(*, short_rows: bool):
    return SimpleNamespace(
        index_topk=2,
        alt_stream=None,
        dsa_enable_prefill_cp=False,
        use_gfx950_fused_indexer=False,
        use_dsa_indexer_fusion=True,
        _wk_gate_weight=None,
        _fuses_rope_at=lambda positions: True,
        rocm_nope_prologue=None,
        _aiter_fused_fp8_active=lambda forward_batch: False,
        _should_skip_logits_computation=lambda forward_batch: short_rows,
        _forward_cuda_k_only=lambda *args, topk_result, **kwargs: (
            None,
            _write_kernel_topk(topk_result),
        ),
        _fused_q_prepare_and_store=lambda *args, **kwargs: (None, None),
        _get_topk_ragged=lambda *args, x: (args[-1], _write_kernel_topk(args[-1])),
    )


class TestDSAPrefillTopkCapture(unittest.TestCase):
    def test_graph_prefill_captures_sequence_positions(self):
        """A prefill through the PCG/BCG indexer split op must capture sequence
        positions; capturing the kernel's batch-flattened KV indices shifts every
        request after the first in a batch past its own keys."""
        for short_rows in (True, False):
            with self.subTest(k_only=short_rows):
                indexer = _make_indexer(short_rows=short_rows)
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    extend_num_tokens=4,
                    attn_cp_metadata=None,
                )
                captured = []
                capturer = SimpleNamespace(
                    capture=lambda layer_id, topk_indices: captured.append(
                        (layer_id, topk_indices.clone())
                    )
                )
                with (
                    patch(
                        f"{_INDEXER}._is_in_piecewise_or_breakable_cuda_graph",
                        return_value=True,
                    ),
                    patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
                    patch(
                        f"{_INDEXER}.is_graph_dsa_split_op_surface", return_value=True
                    ),
                    patch(f"{_INDEXER}.is_in_breakable_cuda_graph", return_value=False),
                    # The registered op dispatches CUDA tensors only; run its body.
                    patch(
                        f"{_INDEXER}.pcg_dsa_indexer_prefill_split",
                        dsa_prefill_cuda_graph.pcg_dsa_indexer_prefill_split.__wrapped__,
                    ),
                    patch(
                        f"{_INDEXER}._broadcast_indexer_topk_from_rank0",
                        side_effect=lambda result: result,
                    ),
                    patch(f"{_SPLIT}._is_cuda", True),
                    patch(
                        f"{_SPLIT}.get_tc_piecewise_forward_context",
                        return_value=SimpleNamespace(
                            forward_batch=batch, dsa_indexers={_LAYER_ID: indexer}
                        ),
                    ),
                    patch(
                        f"{_SPLIT}.get_attn_backend",
                        return_value=SimpleNamespace(
                            get_indexer_metadata=lambda layer_id, forward_batch: None
                        ),
                    ),
                    patch(
                        f"{_CAPTURER}.get_global_indexer_capturer",
                        return_value=capturer,
                    ),
                ):
                    result = Indexer.forward_cuda(
                        indexer,
                        x=torch.empty((4, 8)),
                        q_lora=torch.empty((4, 8)),
                        positions=torch.tensor([0, 1, 0, 1]),
                        forward_batch=batch,
                        layer_id=_LAYER_ID,
                    )

                torch.testing.assert_close(result, _KERNEL_TOPK)
                self.assertEqual([layer_id for layer_id, _ in captured], [_LAYER_ID])
                torch.testing.assert_close(captured[0][1], _SEQUENCE_TOPK)

    def test_dense_prefill_requests_indices_while_capturing(self):
        """Dense (MHA) prefill reads no top-k, but the indexer captures one only
        when asked for indices; without them replay reads stale rows."""
        batch = SimpleNamespace(spec_info=None)
        for capturer, return_indices in ((SimpleNamespace(), True), (None, False)):
            with self.subTest(capturing=capturer is not None):
                run_indexer = Mock(return_value=None)
                with patch.object(
                    forward_mha, "get_global_indexer_capturer", return_value=capturer
                ):
                    forward_mha.forward_dsa_indexer_for_mha(
                        run_indexer,
                        hidden_states=None,
                        q_lora=None,
                        positions=None,
                        forward_batch=batch,
                    )
                self.assertIs(
                    run_indexer.call_args.kwargs["return_indices"], return_indices
                )


if __name__ == "__main__":
    unittest.main()
