import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    _make_eager_idle_topk_result,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"


class TestDSAIndexerIdle(unittest.TestCase):
    def test_builds_invalid_topk_rows_for_padded_idle_tokens(self):
        result = _make_eager_idle_topk_result(
            torch.empty((8, 16)),
            index_topk=4,
            return_indices=True,
        )

        self.assertEqual(result.shape, (8, 4))
        self.assertEqual(result.dtype, torch.int32)
        self.assertTrue(torch.all(result == -1))

    def test_returns_none_when_indices_are_not_consumed(self):
        self.assertIsNone(
            _make_eager_idle_topk_result(
                torch.empty((8, 16)),
                index_topk=4,
                return_indices=False,
            )
        )

    def test_eager_idle_short_circuits_before_paged_mqa(self):
        indexer = SimpleNamespace(index_topk=4)
        batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)

        with (
            patch(f"{_INDEXER}._is_cuda", True),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0",
                side_effect=lambda result: result,
            ),
            patch(
                f"{_INDEXER}.maybe_capture_indexer_topk",
                side_effect=lambda _layer_id, result: result,
            ),
        ):
            result = Indexer.forward_cuda(
                indexer,
                x=torch.empty((8, 16)),
                q_lora=torch.empty((8, 16)),
                positions=torch.empty((8,), dtype=torch.int64),
                forward_batch=batch,
                layer_id=3,
            )

        self.assertEqual(result.shape, (8, 4))
        self.assertTrue(torch.all(result == -1))

    def test_merged_k_gate_keeps_graph_storage_on_reload(self):
        indexer = SimpleNamespace(
            rocm_nope_prologue=None,
            bf16_head_gate=True,
            skip_rope=True,
            use_dsa_indexer_fusion=False,
            head_dim=4,
            n_heads=2,
            _wk_gate_weight=None,
            wk=torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16),
            weights_proj=torch.nn.Linear(8, 2, bias=False, dtype=torch.bfloat16),
        )
        with (
            patch(f"{_INDEXER}._is_cuda", True),
            patch(
                "sglang.kernels.ops.gemm.tiny_gemm.can_use_tiny_gemm", return_value=True
            ),
            torch.no_grad(),
        ):
            Indexer.prepare_merged_k_gate(indexer)
            captured = indexer._wk_gate_weight
            indexer.wk.weight.data.fill_(2)
            indexer.weights_proj.weight.data = torch.full_like(
                indexer.weights_proj.weight, 3
            )
            Indexer.prepare_merged_k_gate(indexer)
        self.assertIs(captured, indexer._wk_gate_weight)
        self.assertTrue(torch.all(captured[:4] == 2))
        self.assertTrue(torch.all(captured[4:] == 3))
        self.assertEqual(
            indexer.weights_proj.weight.data_ptr(), captured[4:].data_ptr()
        )

    def test_rocm_merged_k_gate_keeps_graph_storage_on_reload(self):
        from sglang.srt.layers.attention.dsa.indexer_prologue_hip import (
            RocmNoPEPrologue,
        )

        prologue = RocmNoPEPrologue()
        indexer = SimpleNamespace(
            head_dim=4,
            wk=torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16),
            weights_proj=torch.nn.Linear(8, 2, bias=False, dtype=torch.bfloat16),
        )
        with torch.no_grad():
            prologue.merge_k_gate(indexer)
            captured = prologue.k_gate_weight
            indexer.wk.weight.data.fill_(2)
            indexer.weights_proj.weight.data = torch.full_like(
                indexer.weights_proj.weight, 3
            )
            prologue.merge_k_gate(indexer)
        self.assertIs(captured, prologue.k_gate_weight)
        self.assertTrue(torch.all(captured[:4] == 2))
        self.assertTrue(torch.all(captured[4:] == 3))
        self.assertEqual(
            indexer.weights_proj.weight.data_ptr(), captured[4:].data_ptr()
        )

    def test_broadcast_skips_split_op_when_attn_tp_size_is_one(self):
        from sglang.srt.layers.attention.dsa.dsa_indexer import (
            _broadcast_indexer_topk_from_rank0,
        )

        indices = torch.zeros((4, 2), dtype=torch.int32)
        with (
            patch(
                f"{_INDEXER}.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1),
            ),
            patch(f"{_INDEXER}.is_in_tc_piecewise_cuda_graph", return_value=True),
            patch(
                f"{_INDEXER}.get_global_indexer_capturer", return_value=object()
            ),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0_impl",
                side_effect=AssertionError("must not broadcast when attn_tp_size == 1"),
            ),
        ):
            self.assertIs(_broadcast_indexer_topk_from_rank0(indices), indices)


if __name__ == "__main__":
    unittest.main()
