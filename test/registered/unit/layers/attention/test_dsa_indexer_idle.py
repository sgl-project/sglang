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
            patch(f"{_INDEXER}.get_global_indexer_capturer", return_value=object()),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0_impl",
                side_effect=AssertionError("must not broadcast when attn_tp_size == 1"),
            ),
        ):
            self.assertIs(_broadcast_indexer_topk_from_rank0(indices), indices)

    def test_wk_lora_bypasses_merged_k_gate_fast_path(self):
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        class _FakeWk:
            set_lora = True

            def __call__(self, x):
                return x + 1, None

        indexer = object.__new__(Indexer)
        indexer.use_dsa_indexer_fusion = False
        indexer.use_aiter_fused_fp8_writer = False
        indexer._wk_gate_weight = torch.zeros(4, 2)
        indexer.wk = _FakeWk()
        indexer.weights_proj = SimpleNamespace(set_lora=False)
        indexer.rocm_nope_prologue = None
        indexer.use_dual_stream = False
        indexer.use_fp8_act_quant = False
        indexer.index_topk = 4
        indexer.head_dim = 2
        indexer.n_heads = 2
        indexer.softmax_scale = 1.0
        indexer.k_norm = lambda k: k
        indexer.rotary_emb = None
        indexer._fused_q_prepare_and_store = lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("merged _wk_gate_weight path must not run when wk has LoRA")
        )

        called_wk = []

        def _fake_get_q_k_bf16(
            q_lora, x, positions, enable_dual_stream, forward_batch=None
        ):
            called_wk.append(indexer.wk(x)[0])
            return (
                torch.zeros(x.shape[0], 2, 2),
                called_wk[-1],
                None,
            )

        indexer._get_q_k_bf16 = _fake_get_q_k_bf16
        indexer._quantize_query = lambda q, _aq: (q, torch.ones(q.shape[0], 2))
        indexer._quantize_and_store_key = lambda k, _fb, _lid, _aq: None
        indexer._get_logits_head_gate = lambda x, qs: torch.ones(x.shape[0], 2)

        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            attn_cp_metadata=None,
            extend_num_tokens=None,
            out_cache_loc=torch.zeros(1, dtype=torch.int64),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros(1, 4, dtype=torch.int32)
            ),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            seq_lens=torch.ones(1, dtype=torch.int32),
            seq_lens_cpu=torch.ones(1, dtype=torch.int32),
            attn_backend=SimpleNamespace(
                forward_metadata=SimpleNamespace(
                    actual_seq_lens_kv=torch.ones(1, dtype=torch.int32)
                )
            ),
            spec_info=None,
            padded_static_len=-1,
        )
        with (
            patch(f"{_INDEXER}.is_in_tc_piecewise_cuda_graph", return_value=False),
            patch(f"{_INDEXER}.is_in_breakable_cuda_graph", return_value=False),
            patch(f"{_INDEXER}.is_cp_active", return_value=False),
            patch(f"{_INDEXER}.is_graph_dsa_split_op_surface", return_value=False),
            patch(f"{_INDEXER}._is_cuda", False),
            patch(f"{_INDEXER}._is_hip", False),
            patch(f"{_INDEXER}._is_xpu", False),
        ):
            indexer._forward_core(
                x=torch.zeros(1, 2),
                q_lora=torch.zeros(1, 2),
                positions=torch.zeros(1, dtype=torch.int64),
                forward_batch=batch,
                layer_id=0,
                return_indices=False,
            )
        self.assertEqual(len(called_wk), 1)


if __name__ == "__main__":
    unittest.main()
