"""CPU unit tests for FlashAttention block-bidirectional planning and dispatch."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.bidir_flash_attn import (
    load_bidir_flash_varlen,
    plan_bidir_flash_extend,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _req_to_token(rows: list[list[int]]) -> torch.Tensor:
    max_cols = max(len(r) for r in rows)
    table = torch.zeros((len(rows), max_cols), dtype=torch.int32)
    for i, row in enumerate(rows):
        table[i, : len(row)] = torch.tensor(row, dtype=torch.int32)
    return table


class TestBidirFlashAttnPlan(CustomTestCase):
    def test_pure_fresh_state_uses_identity_fast_path(self):
        table = _req_to_token([list(range(100, 164)), list(range(200, 296))])
        plan = plan_bidir_flash_extend(
            bidir_blocks=[(64, 64), (96, 96)],
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[64, 96],
            bidir_state_group_ids=[-1, -1],
            req_pool_indices=[0, 1],
            req_to_token=table,
            device=torch.device("cpu"),
        )
        self.assertIsNotNone(plan)
        self.assertTrue(plan.fresh_is_identity)
        self.assertIsNone(plan.fresh_idx)
        self.assertEqual(plan.fresh_cu.tolist(), [0, 64, 160])
        self.assertEqual(plan.fresh_max, 96)
        self.assertIsNone(plan.q_group_cu_q)
        self.assertIsNone(plan.nc_kv_cu_q)
        self.assertIsNone(plan.causal_cu_q)

    def test_shared_cached_state_questions_gather_state_once(self):
        # 3 questions share state A (slots 10..74), 2 questions share state B (slots 200..232).
        state_a = list(range(10, 74))
        state_b = list(range(200, 232))
        table = _req_to_token(
            [
                state_a + list(range(1000, 1012)),
                state_b + list(range(2000, 2008)),
                state_a + list(range(1100, 1116)),
                state_a + list(range(1200, 1210)),
                state_b + list(range(2100, 2114)),
            ]
        )
        plan = plan_bidir_flash_extend(
            bidir_blocks=[(64, 76), (32, 40), (64, 80), (64, 74), (32, 46)],
            extend_prefix_lens_cpu=[64, 32, 64, 64, 32],
            extend_seq_lens_cpu=[12, 8, 16, 10, 14],
            bidir_state_group_ids=[0, 1, 0, 0, 1],
            req_pool_indices=[0, 1, 2, 3, 4],
            req_to_token=table,
            device=torch.device("cpu"),
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.total_tokens, 60)
        self.assertFalse(plan.q_is_identity)
        self.assertEqual(plan.q_group_cu_q.tolist(), [0, 38, 60])
        self.assertEqual(plan.q_group_cu_k.tolist(), [0, 64, 96])
        self.assertEqual(plan.q_group_kv_slots.tolist(), state_a + state_b)
        self.assertEqual(plan.q_self_cu.tolist(), [0, 12, 28, 38, 46, 60])
        self.assertEqual(plan.q_self_max, 16)
        self.assertIsNone(plan.fresh_cu)
        self.assertIsNone(plan.causal_cu_q)

    def test_contiguous_single_group_questions_use_identity_fast_path(self):
        state = list(range(10, 50))
        table = _req_to_token(
            [state + list(range(100, 110)), state + list(range(200, 215))]
        )
        plan = plan_bidir_flash_extend(
            bidir_blocks=[(40, 50), (40, 55)],
            extend_prefix_lens_cpu=[40, 40],
            extend_seq_lens_cpu=[10, 15],
            bidir_state_group_ids=[0, 0],
            req_pool_indices=[0, 1],
            req_to_token=table,
            device=torch.device("cpu"),
        )
        self.assertTrue(plan.q_is_identity)
        self.assertIsNone(plan.q_idx)
        self.assertEqual(plan.q_group_cu_q.tolist(), [0, 25])
        self.assertEqual(plan.q_group_cu_k.tolist(), [0, 40])
        self.assertEqual(plan.q_group_kv_slots.tolist(), state)
        self.assertEqual(plan.q_self_cu.tolist(), [0, 10, 25])

    def test_mixed_batch_covers_every_extend_token_once(self):
        table = _req_to_token([list(range(i * 50, i * 50 + 25)) for i in range(4)])
        plan = plan_bidir_flash_extend(
            bidir_blocks=[(-1, -1), (0, 8), (10, 15), (10, 16)],
            extend_prefix_lens_cpu=[4, 0, 0, 6],
            extend_seq_lens_cpu=[6, 8, 15, 14],
            bidir_state_group_ids=[-1, -1, 0, 1],
            req_pool_indices=[0, 1, 2, 3],
            req_to_token=table,
            device=torch.device("cpu"),
        )
        self.assertEqual(plan.total_tokens, 43)
        covered = []
        for idx in (
            plan.fresh_idx,
            plan.nc_kv_q_idx,
            plan.q_idx,
            plan.causal_q_idx,
        ):
            self.assertIsNotNone(idx)
            covered.extend(idx.tolist())
        self.assertEqual(sorted(covered), list(range(43)))
        self.assertEqual(plan.fresh_cu.tolist(), [0, 8, 18])
        self.assertEqual(plan.nc_kv_cu_q.tolist(), [0, 4])
        self.assertEqual(plan.nc_kv_cu_k.tolist(), [0, 10])
        self.assertEqual(plan.q_group_cu_q.tolist(), [0, 5, 11])
        self.assertEqual(plan.q_group_cu_k.tolist(), [0, 10, 20])
        self.assertEqual(plan.causal_cu_q.tolist(), [0, 6, 10])
        self.assertEqual(plan.causal_cu_k.tolist(), [0, 10, 30])

    def test_load_bidir_flash_varlen_skips_pre_hopper_gpus(self):
        self.assertEqual(load_bidir_flash_varlen((8, 0)), (None, 0))
        self.assertEqual(load_bidir_flash_varlen((8, 9)), (None, 0))

    def test_triton_backend_dispatches_to_bidir_flash_with_default_layer_fields(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from sglang.srt.layers.attention.triton_backend import (
            ForwardMetadata,
            TritonAttnBackend,
        )
        from sglang.srt.layers.radix_attention import AttentionType
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.use_dense_fp8_chunked_prefill = False
        backend.is_gfx950_m31_draft = False
        backend.allow_bidirectional_attention_in_extend = False
        backend.dcp_size = 1
        backend.enable_deterministic = False
        backend.use_verify_gfx115 = False
        backend.verify_mla_draft_fwd = None
        backend.use_verify_shared_kv = False
        backend.use_verify_splitkv = False
        backend.dllm_attention = None
        backend.use_mla = False
        backend._bidir_fa_varlen = Mock()
        backend._bidir_fa_ver = 4
        backend.page_size = 1
        backend.draft_bf16_dot = False
        backend._window_write_locs = lambda: None
        backend._set_kv_buffer = Mock()
        backend._custom_mask_for_layer = lambda _layer: (None, None)
        backend._forward_extend_kernel = Mock(
            side_effect=AssertionError("expected FA fast path, not Triton kernel")
        )
        k_buf = torch.zeros((16, 2, 8), dtype=torch.bfloat16)
        v_buf = torch.zeros((16, 2, 8), dtype=torch.bfloat16)
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda _lid: SimpleNamespace(kv=lambda: (k_buf, v_buf))
            )
        )
        plan = plan_bidir_flash_extend(
            bidir_blocks=[(4, 4)],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[4],
            bidir_state_group_ids=[-1],
            req_pool_indices=[0],
            req_to_token=_req_to_token([[0, 1, 2, 3]]),
            device=torch.device("cpu"),
        )
        backend.forward_metadata = ForwardMetadata(
            attn_logits=None,
            attn_lse=None,
            max_extend_len=4,
            num_kv_splits=None,
            kv_indptr=None,
            kv_indices=None,
            qo_indptr=None,
            custom_mask=None,
            mask_indptr=None,
            block_boundaries=torch.tensor([[4, 4]], dtype=torch.int32),
            bidir_plan=plan,
        )
        # Matches RadixAttention defaults (notably xai_temperature_len=-1, logit_capping_method="tanh").
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=4,
            tp_k_head_num=2,
            tp_v_head_num=2,
            qk_head_dim=8,
            head_dim=8,
            v_head_dim=8,
            scaling=8**-0.5,
            logit_cap=0.0,
            logit_capping_method="tanh",
            sliding_window_size=-1,
            window_anchor_at_start=False,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            k_scale=None,
            v_scale=None,
            xai_temperature_len=-1,
            pack_gqa=None,
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            mha_one_shot=False,
            out_cache_loc=torch.arange(4, dtype=torch.int64),
        )
        q = torch.zeros((4, 32), dtype=torch.bfloat16)
        k = torch.zeros((4, 16), dtype=torch.bfloat16)
        v = torch.zeros((4, 16), dtype=torch.bfloat16)
        sentinel = torch.ones((4, 32), dtype=torch.bfloat16)
        with patch(
            "sglang.srt.layers.attention.triton_backend.forward_bidir_flash_extend",
            return_value=sentinel,
        ) as mock_fa:
            out = backend.forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache=False
            )
        mock_fa.assert_called_once()
        self.assertIs(out, sentinel)


if __name__ == "__main__":
    unittest.main()
