"""CPU unit tests for FlashAttention block-bidirectional planning and dispatch."""

import unittest
from types import SimpleNamespace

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

        k_buf = torch.zeros((16, 2, 8), dtype=torch.bfloat16)
        v_buf = torch.zeros((16, 2, 8), dtype=torch.bfloat16)
        kv_layers = SimpleNamespace(
            read=lambda _lid: SimpleNamespace(
                kv=lambda: (k_buf, v_buf),
                key=lambda: k_buf,
                value=lambda: v_buf,
            )
        )
        backend = SimpleNamespace(
            use_dense_fp8_chunked_prefill=False,
            is_gfx950_m31_draft=False,
            allow_bidirectional_attention_in_extend=False,
            dcp_size=1,
            enable_deterministic=False,
            _use_dflash_draft_verify=False,
            use_verify_gfx115=False,
            verify_mla_draft_fwd=None,
            use_verify_shared_kv=False,
            use_verify_splitkv=False,
            dllm_attention=None,
            use_mla=False,
            _bidir_fa_varlen=Mock(),
            _bidir_fa_ver=4,
            page_size=1,
            draft_bf16_dot=False,
            _window_write_locs=lambda: None,
            _can_run_dense_fp8_chunked_mha=lambda *_: False,
            _set_kv_buffer=Mock(),
            _custom_mask_for_layer=lambda _layer: (None, None),
            _forward_extend_kernel=Mock(
                side_effect=AssertionError("expected FA fast path, not Triton kernel")
            ),
            token_to_kv_pool=SimpleNamespace(layer_router=kv_layers),
            kv_layers=kv_layers,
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
            out = TritonAttnBackend.forward_extend(
                backend, q, k, v, layer, forward_batch, save_kv_cache=False
            )
        mock_fa.assert_called_once()
        self.assertIs(out, sentinel)

    def test_triton_backend_keeps_float32_on_triton_kernel(self):
        from unittest.mock import Mock, patch

        from sglang.srt.layers.attention.triton_backend import (
            ForwardMetadata,
            TritonAttnBackend,
        )
        from sglang.srt.layers.radix_attention import AttentionType
        from sglang.srt.model_executor.forward_mode import ForwardMode

        k_buf = torch.zeros((16, 2, 8), dtype=torch.float32)
        v_buf = torch.zeros((16, 2, 8), dtype=torch.float32)
        kv_layers = SimpleNamespace(
            read=lambda _lid: SimpleNamespace(
                kv=lambda: (k_buf, v_buf),
                key=lambda: k_buf,
                value=lambda: v_buf,
            )
        )
        backend = SimpleNamespace(
            use_dense_fp8_chunked_prefill=False,
            is_gfx950_m31_draft=False,
            allow_bidirectional_attention_in_extend=False,
            dcp_size=1,
            enable_deterministic=False,
            _use_dflash_draft_verify=False,
            use_verify_gfx115=False,
            verify_mla_draft_fwd=None,
            use_verify_shared_kv=False,
            use_verify_splitkv=False,
            dllm_attention=None,
            use_mla=False,
            _bidir_fa_varlen=Mock(),
            _bidir_fa_ver=4,
            page_size=1,
            draft_bf16_dot=False,
            _window_write_locs=lambda: None,
            _can_run_dense_fp8_chunked_mha=lambda *_: False,
            _set_kv_buffer=Mock(),
            _custom_mask_for_layer=lambda _layer: (None, None),
            _read_extend_kv_for_indices=lambda _lid, kv_idx, _mode, **_kw: (
                k_buf,
                v_buf,
                kv_idx,
                1,
                False,
            ),
            _forward_extend_kernel=Mock(),
            token_to_kv_pool=SimpleNamespace(layer_router=kv_layers),
            kv_layers=kv_layers,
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
            kv_indptr=torch.tensor([0, 0], dtype=torch.int32),
            kv_indices=torch.empty(0, dtype=torch.int64),
            qo_indptr=torch.tensor([0, 4], dtype=torch.int32),
            custom_mask=None,
            mask_indptr=None,
            windows={},
            block_boundaries=torch.tensor([[4, 4]], dtype=torch.int32),
            bidir_plan=plan,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=4,
            tp_k_head_num=2,
            tp_v_head_num=2,
            head_dim=8,
            qk_head_dim=8,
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
            extend_seq_lens_cpu=[4],
        )
        q = torch.zeros((4, 32), dtype=torch.float32)
        k = torch.zeros((4, 16), dtype=torch.float32)
        v = torch.zeros((4, 16), dtype=torch.float32)
        with patch(
            "sglang.srt.layers.attention.triton_backend.forward_bidir_flash_extend"
        ) as mock_fa:
            out = TritonAttnBackend.forward_extend(
                backend, q, k, v, layer, forward_batch, save_kv_cache=False
            )
        mock_fa.assert_not_called()
        backend._forward_extend_kernel.assert_called_once()
        self.assertEqual(out.dtype, torch.float32)

    def test_plan_translates_slots_through_read_source(self):
        from sglang.srt.mem_cache.kv.alloc.runner_ids import ReadTable

        # Virtual req_to_token rows:
        #   row 0: cached-state question (state [10, 11, 12], q [20, 21])
        #   row 1: sibling question sharing same state (state [10, 11, 12], q [22, 23])
        #   row 2: hybrid partial-state tail (prefix 1, state_end 3 -> reads [30, 31, 32])
        #   row 3: causal row (prefix 2, ext 1 -> reads [40, 41, 42])
        req_to_token = torch.zeros((4, 8), dtype=torch.int32)
        req_to_token[0, :5] = torch.tensor([10, 11, 12, 20, 21], dtype=torch.int32)
        req_to_token[1, :5] = torch.tensor([10, 11, 12, 22, 23], dtype=torch.int32)
        req_to_token[2, :3] = torch.tensor([30, 31, 32], dtype=torch.int32)
        req_to_token[3, :3] = torch.tensor([40, 41, 42], dtype=torch.int32)

        # Non-identity v2p mapping (simulates moved unified-memory pages).
        v2p = torch.arange(64, dtype=torch.int64) + 100
        read_source_v2p = ReadTable(
            ids=req_to_token,
            row_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            row_stride=req_to_token.stride(0),
            entry_page_size=1,
            is_translated=True,
            v2p=v2p,
        )
        plan = plan_bidir_flash_extend(
            bidir_blocks=[(3, 5), (3, 5), (3, 3), (-1, -1)],
            extend_prefix_lens_cpu=[3, 3, 1, 2],
            extend_seq_lens_cpu=[2, 2, 2, 1],
            bidir_state_group_ids=[0, 0, -1, -1],
            req_pool_indices=[0, 1, 2, 3],
            req_to_token=req_to_token,
            device=torch.device("cpu"),
            read_source=read_source_v2p,
        )
        self.assertEqual(plan.q_group_kv_slots.tolist(), [110, 111, 112])
        self.assertEqual(plan.nc_kv_slots.tolist(), [130, 131, 132])
        self.assertEqual(plan.causal_kv_slots.tolist(), [140, 141, 142])

        # Prebuilt translated table (ids != req_to_token, v2p=None, indexed by lane).
        plan_table = v2p[req_to_token.long()]
        read_source_table = ReadTable(
            ids=plan_table,
            row_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            row_stride=plan_table.stride(0),
            entry_page_size=1,
            is_translated=True,
            v2p=None,
        )
        plan2 = plan_bidir_flash_extend(
            bidir_blocks=[(3, 5), (3, 5), (3, 3), (-1, -1)],
            extend_prefix_lens_cpu=[3, 3, 1, 2],
            extend_seq_lens_cpu=[2, 2, 2, 1],
            bidir_state_group_ids=[0, 0, -1, -1],
            req_pool_indices=[0, 1, 2, 3],
            req_to_token=req_to_token,
            device=torch.device("cpu"),
            read_source=read_source_table,
        )
        self.assertEqual(plan2.q_group_kv_slots.tolist(), [110, 111, 112])
        self.assertEqual(plan2.nc_kv_slots.tolist(), [130, 131, 132])
        self.assertEqual(plan2.causal_kv_slots.tolist(), [140, 141, 142])

    def test_load_bidir_flash_varlen_checks_underlying_kernel_availability(self):
        from unittest.mock import patch

        with patch(
            "sglang.kernels.ops.attention.flash_attention_v4.is_flash_attention_v4_available",
            return_value=False,
        ):
            self.assertEqual(load_bidir_flash_varlen((10, 0)), (None, 0))

        with (
            patch(
                "sglang.kernels.ops.attention.flash_attention_v3._is_fa3_supported",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.attention.flash_attention_v3._load_fa3_kernels",
                side_effect=ImportError("No module named 'sgl_fa3'"),
            ),
        ):
            self.assertEqual(load_bidir_flash_varlen((9, 0)), (None, 0))

    def test_can_use_bidir_flash_dtypes_rejects_fp32_and_fp8_kv(self):
        from sglang.srt.layers.attention.bidir_flash_attn import (
            can_use_bidir_flash_dtypes,
        )

        self.assertTrue(can_use_bidir_flash_dtypes(torch.bfloat16, torch.bfloat16))
        self.assertTrue(
            can_use_bidir_flash_dtypes(torch.float16, torch.float16, torch.float16)
        )
        # FP32 activations (even with auto FP32 KV) stay on Triton.
        self.assertFalse(can_use_bidir_flash_dtypes(torch.float32, torch.float32))
        self.assertFalse(
            can_use_bidir_flash_dtypes(torch.float32, torch.float32, torch.float32)
        )
        # BF16 activations with FP8 KV cache skip planning and stay on Triton.
        self.assertFalse(
            can_use_bidir_flash_dtypes(torch.bfloat16, torch.float8_e4m3fn)
        )
        self.assertFalse(
            can_use_bidir_flash_dtypes(
                torch.bfloat16, torch.bfloat16, torch.float8_e4m3fn
            )
        )
        self.assertFalse(can_use_bidir_flash_dtypes(None, torch.bfloat16))

    def test_kv_gather_workspace_reuses_and_grows_buffers(self):
        from sglang.srt.layers.attention.bidir_flash_attn import (
            BidirKvGatherWorkspace,
        )

        ws = BidirKvGatherWorkspace()
        k_cache = torch.randn(32, 2, 16, dtype=torch.bfloat16)
        v_cache = torch.randn(32, 2, 16, dtype=torch.bfloat16)

        slots1 = torch.tensor([5, 1, 9, 2, 7], dtype=torch.int32)
        k1, v1 = ws.gather(k_cache, v_cache, slots1)
        self.assertTrue(torch.equal(k1, k_cache[slots1]))
        self.assertTrue(torch.equal(v1, v_cache[slots1]))
        k_ptr, v_ptr = k1.data_ptr(), v1.data_ptr()

        # Smaller or equal gather reuses the exact same backing buffers (no realloc).
        slots2 = torch.tensor([3, 10, 0], dtype=torch.int64)
        k2, v2 = ws.gather(k_cache, v_cache, slots2)
        self.assertEqual(k2.data_ptr(), k_ptr)
        self.assertEqual(v2.data_ptr(), v_ptr)
        self.assertTrue(torch.equal(k2, k_cache[slots2]))
        self.assertTrue(torch.equal(v2, v_cache[slots2]))

        # Larger gather grows cleanly and preserves exact values.
        slots3 = torch.arange(12, dtype=torch.int32)
        k3, v3 = ws.gather(k_cache, v_cache, slots3)
        self.assertEqual(k3.shape, (12, 2, 16))
        self.assertTrue(torch.equal(k3, k_cache[slots3]))
        self.assertTrue(torch.equal(v3, v_cache[slots3]))

    def test_forward_bidir_flash_extend_preserves_padded_bucket_shape(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.bidir_flash_attn import (
            forward_bidir_flash_extend,
        )

        layer = SimpleNamespace(
            tp_q_head_num=2,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=4,
            head_dim=4,
            v_head_dim=4,
            scaling=0.5,
            logit_cap=0.0,
            pack_gqa=None,
            k_scale=None,
            v_scale=None,
        )
        seen_q_rows = []

        def fake_fa(*, q, k, v, **kwargs):
            seen_q_rows.append(q.shape[0])
            out = torch.ones_like(q)
            if kwargs.get("return_softmax_lse"):
                lse = torch.zeros((q.shape[1], q.shape[0]), dtype=torch.float32)
                return out, lse
            return out

        # Fast path 1 (fresh_is_identity): 3 real tokens in an 8-token padded bucket.
        plan_fresh = plan_bidir_flash_extend(
            bidir_blocks=[(3, 3)],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[3],
            bidir_state_group_ids=[-1],
            req_pool_indices=[0],
            req_to_token=_req_to_token([[0, 1, 2]]),
            device=torch.device("cpu"),
        )
        q_pad = torch.zeros((8, 8), dtype=torch.bfloat16)
        k_pad = torch.zeros((8, 4), dtype=torch.bfloat16)
        v_pad = torch.zeros((8, 4), dtype=torch.bfloat16)
        kv = torch.zeros((16, 1, 4), dtype=torch.bfloat16)

        res_no_out = forward_bidir_flash_extend(
            plan=plan_fresh,
            q=q_pad,
            k=k_pad,
            v=v_pad,
            key_cache=kv,
            value_cache=kv,
            layer=layer,
            flash_attn_varlen_func=fake_fa,
            ver=4,
        )
        self.assertEqual(seen_q_rows, [3])
        self.assertEqual(tuple(res_no_out.shape), (8, 8))
        self.assertTrue(torch.all(res_no_out[:3] == 1))

        # Caller-supplied out: padded tail stays untouched (no extra zero-fill launch).
        seen_q_rows.clear()
        caller_out = torch.full((8, 8), 7, dtype=torch.bfloat16)
        res_with_out = forward_bidir_flash_extend(
            plan=plan_fresh,
            q=q_pad,
            k=k_pad,
            v=v_pad,
            key_cache=kv,
            value_cache=kv,
            layer=layer,
            flash_attn_varlen_func=fake_fa,
            ver=4,
            out=caller_out,
        )
        self.assertIs(res_with_out, caller_out)
        self.assertEqual(seen_q_rows, [3])
        self.assertTrue(torch.all(caller_out[:3] == 1))
        self.assertTrue(torch.all(caller_out[3:] == 7))

        # General path (mixed fresh + causal) with out=None preserves padded shape.
        seen_q_rows.clear()
        plan_mixed = plan_bidir_flash_extend(
            bidir_blocks=[(2, 2), (-1, -1)],
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[2, 2],
            bidir_state_group_ids=[-1, -1],
            req_pool_indices=[0, 1],
            req_to_token=_req_to_token([[0, 1], [2, 3]]),
            device=torch.device("cpu"),
        )
        res_mixed = forward_bidir_flash_extend(
            plan=plan_mixed,
            q=q_pad,
            k=k_pad,
            v=v_pad,
            key_cache=kv,
            value_cache=kv,
            layer=layer,
            flash_attn_varlen_func=fake_fa,
            ver=4,
        )
        self.assertEqual(seen_q_rows, [2, 2])
        self.assertEqual(tuple(res_mixed.shape), (8, 8))
        self.assertTrue(torch.all(res_mixed[:4] == 1))


if __name__ == "__main__":
    unittest.main()
