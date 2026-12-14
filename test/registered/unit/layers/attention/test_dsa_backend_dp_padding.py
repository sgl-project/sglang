import unittest
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import graph_utils
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa.utils import compute_dsa_seqlens
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _apply_q_row_plan,
    _plan_live_rows,
    _restore_live_rows,
    _RowPlan,
)
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _routed(pool):
    """A stand-in pool whose layers its own plain router hands out."""
    pool.start_layer, pool.layer_transfer_counter = 0, None
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


def _trtllm_backend(metadata, *, dsa_index_topk, **overrides):
    """A BF16 trtllm DSA backend stand-in for calling ``_forward_trtllm`` on CPU."""
    backend = SimpleNamespace(
        forward_metadata=metadata,
        _trtllm_fused_q=False,
        kv_cache_dtype=torch.bfloat16,
        kv_layers=_routed(
            SimpleNamespace(get_key_buffer=lambda _layer_id: torch.zeros((24, 3)))
        ).layer_router,
        physical_page_size=1,
        kv_cache_dim=3,
        use_fused_topk=False,
        qk_nope_head_dim=2,
        kv_lora_rank=2,
        qk_rope_head_dim=1,
        workspace_buffer=None,
        dsa_index_topk=dsa_index_topk,
        _multi_ctas_kv_counter_buffer=None,
        device="cpu",
        num_q_heads=2,
        num_dcp_q_heads=2,
        attn_dcp_size=1,
        dsa_shards_index_k=False,
    )
    backend.__dict__.update(overrides)
    backend._pad_topk_indices = MethodType(
        DeepseekSparseAttnBackend._pad_topk_indices, backend
    )
    backend._pad_trtllm_sparse_page_table = MethodType(
        DeepseekSparseAttnBackend._pad_trtllm_sparse_page_table, backend
    )
    backend._multi_ctas_kv_counter_for = MethodType(
        DeepseekSparseAttnBackend._multi_ctas_kv_counter_for, backend
    )
    return backend


class TestDSABackendDPPadding(CustomTestCase):
    def test_occupied_uneven_decode_with_idle_rank_selects_max_len(self):
        with (
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            ),
            patch(
                "sglang.srt.layers.dp_attention.dp_gather_width",
                return_value=4,
            ),
        ):
            mode = DpPaddingMode.get_dp_padding_mode(
                is_extend_in_batch=False,
                global_num_tokens=[8, 7, 6, 0],
            )
        self.assertEqual(mode, DpPaddingMode.MAX_LEN)

    def test_trim_and_restore_active_eager_decode_padding(self):
        q_all = torch.arange(8 * 2 * 3).view(8, 2, 3)
        topk_indices = torch.arange(8 * 4, dtype=torch.int32).view(8, 4)
        plan = _RowPlan(6, 2, 0)

        real_q, real_topk = _apply_q_row_plan(plan, q_all, topk_indices)

        self.assertTrue(torch.equal(real_q, q_all[:6]))
        self.assertTrue(torch.equal(real_topk, topk_indices[:6]))

        real_output = torch.ones((6, 1, 2, 5), dtype=torch.bfloat16)
        output = _restore_live_rows(real_output, plan)
        self.assertEqual(output.shape, (8, 1, 2, 5))
        self.assertTrue(torch.equal(output[:6], real_output))
        self.assertTrue(torch.all(output[6:] == 0))

    def test_pad_and_trim_metadata_padding(self):
        """FlashMLA takes one q row per metadata row: CP metadata padding is
        fed as zero queries with -1 indices and trimmed from the output."""
        q = torch.ones(2, 1, 2, 3)
        indices = torch.arange(2 * 1 * 4, dtype=torch.int32).view(2, 1, 4)
        plan = _RowPlan(2, 0, 3)

        padded_q, padded_indices = _apply_q_row_plan(plan, q, indices)

        self.assertEqual(padded_q.shape, (5, 1, 2, 3))
        self.assertTrue(torch.equal(padded_q[:2], q))
        self.assertTrue(torch.all(padded_q[2:] == 0))
        self.assertTrue(torch.equal(padded_indices[:2], indices))
        self.assertTrue(torch.all(padded_indices[2:] == -1))
        output = _restore_live_rows(torch.ones(5, 1, 2, 2), plan)
        self.assertEqual(output.shape, (2, 1, 2, 2))

    def test_sparse_prefill_restores_tp_padding(self):
        """Sparse prefill must preserve real rows and zero-pad to the TP extent."""
        for implementation in ("tilelang", "triton"):
            for real_rows in (1, 34):
                with self.subTest(implementation=implementation, real_rows=real_rows):
                    self._check_sparse_prefill_padding(implementation, real_rows)

    def test_tilelang_prefill_passes_lengths_to_split(self):
        lengths = torch.arange(1, 35, dtype=torch.int32)
        self._check_sparse_prefill_padding(
            "tilelang",
            34,
            expanded_lengths=lengths,
            lengths=lengths,
            expected_lengths=lengths,
        )

    def test_tilelang_prefill_trims_tp_padded_lengths(self):
        """TileLang keeps the row bounds when attention trims MLP-sync padding."""
        lengths = torch.arange(1, 130, dtype=torch.int32)
        self._check_sparse_prefill_padding(
            "tilelang",
            129,
            expanded_lengths=lengths,
            lengths=torch.nn.functional.pad(lengths, (0, 3)),
            expected_lengths=lengths,
        )

    def test_tilelang_prefill_drops_misaligned_lengths(self):
        """A surplus that includes a real metadata row must fall back."""
        lengths = torch.arange(1, 131, dtype=torch.int32)
        self._check_sparse_prefill_padding(
            "tilelang",
            129,
            expanded_lengths=lengths,
            lengths=torch.nn.functional.pad(lengths, (0, 2)),
        )

    def _check_sparse_prefill_padding(
        self,
        implementation,
        real_rows,
        *,
        expanded_lengths=None,
        lengths=None,
        expected_lengths=None,
    ):
        rows = (real_rows + 3) // 4 * 4
        q = torch.arange(rows * 2 * 3, dtype=torch.float32).view(rows, 2, 3)
        layer = SimpleNamespace(
            layer_id=0,
            head_dim=3,
            qk_head_dim=3,
            v_head_dim=2,
            tp_q_head_num=2,
            is_cross_attention=False,
            scaling=1.0,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.arange(rows),
            out_cache_loc_is_physical=False,
            positions=torch.arange(rows),
            mha_return_lse=False,
            _attn_output=None,
        )
        values = torch.arange(real_rows * 2 * 2, dtype=torch.float32).view(
            1, real_rows, 2, 2
        )
        kernel = ModuleType(
            "sglang.kernels.ops.attention.dsa."
            + (
                "tilelang_kernel"
                if implementation == "tilelang"
                else "triton_sparse_mla"
            )
        )

        def fake_sparse_fwd(**kwargs):
            query = kwargs.get("q", kwargs.get("q_nope"))
            self.assertEqual(query.shape[0], real_rows)
            if implementation == "tilelang":
                self.assertEqual(kwargs["indices"].shape[0], real_rows)
                self.assertTrue(kwargs["use_split_topk_lengths"])
                if expected_lengths is None:
                    self.assertIsNone(kwargs["topk_lengths"])
                else:
                    torch.testing.assert_close(kwargs["topk_lengths"], expected_lengths)
            return values

        setattr(
            kernel,
            "tilelang_sparse_fwd"
            if implementation == "tilelang"
            else "triton_sparse_mla_fwd",
            fake_sparse_fwd,
        )
        backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        backend.dsa_shards_index_k = False
        backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
        backend.__dict__.update(
            dsa_prefill_impl=implementation,
            use_mha=False,
            use_fused_topk=True,
            use_tilelang_topk_lengths=lengths is not None,
            hisparse_coordinator=None,
            dsa_index_kpool=4 if lengths is not None else 1,
            forward_metadata=SimpleNamespace(
                max_seq_len_k=64,
                dcp_gathered_prefill=False,
                dsa_cache_seqlens_int32=lengths,
                dsa_seqlens_expanded=expanded_lengths,
            ),
            token_to_kv_pool=_routed(
                SimpleNamespace(
                    get_key_buffer=lambda _: torch.zeros(64, 1, 3),
                    set_mla_kv_buffer=lambda *args: None,
                )
            ),
            _resolve_kpool_tail_backend=lambda indices, impl: impl,
            _check_kpool_tail_backend=lambda *args: None,
            get_topk_transform_method=lambda _: TopkTransformMethod.PAGED,
            _pad_topk_indices=lambda indices, n: indices[:n],
            _get_fused_topk_page_table=lambda indices: indices,
        )
        backend._forward_tilelang = MethodType(
            DeepseekSparseAttnBackend._forward_tilelang, backend
        )
        backend.forward = MethodType(DeepseekSparseAttnBackend.forward_extend, backend)
        with (
            patch.dict("sys.modules", {kernel.__name__: kernel}),
            patch.object(graph_utils, "get_attn_backend", return_value=backend),
            patch(
                "sglang.srt.layers.attention.dsa_backend.concat_mla_absorb_q_general",
                side_effect=lambda q, rope: torch.cat((q, rope), dim=-1),
            ),
        ):
            output = graph_utils._attention_on_real_rows(
                layer,
                real_rows,
                q,
                torch.zeros(rows, 1, 3),
                torch.zeros(rows, 1, 2),
                batch,
                True,
                topk_indices=torch.zeros(rows, 64, dtype=torch.int32),
            )

        self.assertEqual(output.shape, (rows, 2, 2))
        torch.testing.assert_close(output[:real_rows], values[0])
        self.assertTrue(torch.all(output[real_rows:] == 0))
        self.assertEqual(batch.out_cache_loc.shape[0], rows)

    def test_tilelang_decode_keeps_live_tail_of_reused_topk(self):
        """A draft step crossing a KPool boundary must keep the seed's live tail."""
        num_queries, num_heads, head_dim = 65, 8, 512
        topk, kpool, seed_len = 2048, 4, 2051
        q = torch.zeros(num_queries, num_heads, head_dim, dtype=torch.bfloat16)
        kv = torch.zeros(seed_len + 1, 1, head_dim, dtype=torch.bfloat16)
        layer = SimpleNamespace(
            layer_id=0,
            head_dim=head_dim,
            v_head_dim=head_dim,
            tp_q_head_num=num_heads,
            is_cross_attention=False,
            scaling=0.0625,
        )
        seq_lens = torch.full((num_queries,), seed_len + 1, dtype=torch.int32)
        lengths = compute_dsa_seqlens(seq_lens, topk, kpool)
        seed_indices = torch.arange(seed_len, dtype=torch.int32).expand(num_queries, -1)
        fresh_indices = seed_indices.clone()
        fresh_indices[:, topk:] = -1
        backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        backend.__dict__.update(
            dsa_decode_impl="tilelang",
            dsa_index_kpool=kpool,
            dsa_topk_backend=DSATopKBackend.SGL_KERNEL,
            forward_metadata=SimpleNamespace(dsa_cache_seqlens_int32=lengths),
            hisparse_coordinator=None,
            token_to_kv_pool=_routed(SimpleNamespace(get_key_buffer=lambda _: kv)),
            use_fused_topk=True,
            use_tilelang_topk_lengths=True,
        )
        launches = []
        kernel = ModuleType("sglang.kernels.ops.attention.dsa.tilelang_kernel")

        def fake_sparse_fwd(
            *, q, indices, topk_lengths, use_split_topk_lengths, **kwargs
        ):
            launches.append((indices, topk_lengths, use_split_topk_lengths))
            return q.unsqueeze(0)

        kernel.tilelang_sparse_fwd = fake_sparse_fwd
        with patch.dict("sys.modules", {kernel.__name__: kernel}):
            for reused, indices, expected_lengths in (
                (True, seed_indices, None),
                (False, fresh_indices, lengths),
            ):
                with self.subTest(reused=reused):
                    backend.forward_decode(
                        q,
                        None,
                        None,
                        layer,
                        SimpleNamespace(reuse_dsa_topk_indices=reused),
                        topk_indices=indices,
                    )
                    page_table, launch_lengths, split_lengths_enabled = launches.pop()
                    torch.testing.assert_close(page_table[:, 0, :seed_len], indices)
                    self.assertIs(launch_lengths, expected_lengths)
                    self.assertTrue(split_lengths_enabled)

    def test_rejects_metadata_larger_than_physical_batch(self):
        with (
            patch(
                "sglang.srt.layers.attention.dsa_backend."
                "dsa_cache_seqlens_may_be_padded",
                return_value=False,
            ),
            self.assertRaisesRegex(
                AssertionError, "metadata rows \\(3\\) exceed q rows \\(2\\)"
            ),
        ):
            _plan_live_rows(2, 3, SimpleNamespace())

    def _check_trtllm_padding(self, *, is_prefill, per_token_seq_lens=False):
        metadata = SimpleNamespace(
            cache_seqlens_int32=torch.tensor([8, 12], dtype=torch.int32),
            page_table_1=torch.zeros((2, 12), dtype=torch.int32),
            max_seq_len_k=12,
        )
        backend = _trtllm_backend(metadata, dsa_index_topk=2)

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            head_dim=3,
            k_scale_float=None,
            scaling=1.0,
        )
        forward_batch = SimpleNamespace()
        q = torch.arange(4 * 2 * 3, dtype=torch.float32).view(4, 2, 3)
        topk_indices = torch.arange(4 * 2, dtype=torch.int32).view(4, 2)
        seq_lens = None
        if per_token_seq_lens:
            metadata.cache_seqlens_int32 = torch.tensor([12], dtype=torch.int32)
            seq_lens = torch.tensor([9, 10, 11, 12], dtype=torch.int32)
            backend.use_fused_topk = True
            backend._get_fused_topk_page_table = lambda indices: indices
        elif is_prefill:
            # The CP graph bridge has removed padded Q rows; metadata was
            # planned for the physical shard before entering the eager break.
            q = q[:2]
            topk_indices = topk_indices[:2]
            metadata.cache_seqlens_int32 = torch.tensor(
                [8, 12, 0, 0], dtype=torch.int32
            )
            backend.use_fused_topk = True
            backend._get_fused_topk_page_table = lambda indices: indices

        flashinfer = ModuleType("flashinfer")
        flashinfer_decode = ModuleType("flashinfer.decode")
        captured = {}

        def fake_decode(**kwargs):
            captured.update(kwargs)
            rows = kwargs["query"].shape[0]
            return torch.ones((rows, 1, 2, 2), dtype=torch.bfloat16)

        flashinfer_decode.trtllm_batch_decode_with_kv_cache_mla = fake_decode
        flashinfer.decode = flashinfer_decode

        def fake_transform(*, page_table, topk_indices, page_size):
            self.assertEqual(page_table.shape[0], 2)
            self.assertEqual(topk_indices.shape[0], 2)
            self.assertEqual(page_size, 1)
            return torch.zeros((2, 2), dtype=torch.int32)

        with (
            patch.dict(
                "sys.modules",
                {
                    "flashinfer": flashinfer,
                    "flashinfer.decode": flashinfer_decode,
                },
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.transform_index_page_table_decode",
                side_effect=fake_transform,
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.dsa_use_prefill_cp",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.grow_multi_ctas_kv_counter_buffer_if_needed",
                return_value=None,
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend."
                "dsa_cache_seqlens_may_be_padded",
                return_value=is_prefill and not per_token_seq_lens,
            ),
        ):
            output = DeepseekSparseAttnBackend._forward_trtllm(
                backend,
                q=q,
                k=torch.empty((4, 1, 2)),
                v=torch.empty((4, 1, 2)),
                layer=layer,
                forward_batch=forward_batch,
                seq_lens=(
                    metadata.cache_seqlens_int32 if seq_lens is None else seq_lens
                ),
                save_kv_cache=False,
                topk_indices=topk_indices,
                is_prefill=is_prefill,
            )

        if per_token_seq_lens:
            self.assertEqual(captured["query"].shape, (4, 1, 2, 3))
            self.assertEqual(captured["seq_lens"].tolist(), [9, 10, 11, 12])
            self.assertEqual(output.shape, (4, 1, 2, 2))
            self.assertTrue(torch.all(output == 1))
            return
        self.assertEqual(captured["query"].shape, (2, 1, 2, 3))
        self.assertEqual(captured["seq_lens"].tolist(), [8, 12])
        self.assertEqual(output.shape, (2 if is_prefill else 4, 1, 2, 2))
        self.assertTrue(torch.all(output[:2] == 1))
        self.assertTrue(torch.all(output[2:] == 0))


if __name__ == "__main__":
    unittest.main()
