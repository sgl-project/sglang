import sys
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention import merge_state
from sglang.srt.layers.attention import graph_utils
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.sparse_rows import SparseRowCache
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _apply_q_row_plan,
    _plan_live_rows,
    _restore_live_rows,
    _RowPlan,
    _supports_mha_one_shot,
)
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.forward_batch import set_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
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
        _trtllm_prefill_shard_q=False,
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
        loop_fused_h64_decode=False,
        sparse_rows=lambda kv, **kwargs: SparseRowCache(kv, page_size=1),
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


def _shard_q_backend(metadata=None, *, dsa_index_topk=2048):
    return _trtllm_backend(
        metadata,
        dsa_index_topk=dsa_index_topk,
        _trtllm_prefill_shard_q=True,
        _prims_ts_prefill_shard_q=False,
        use_mha=False,
    )


class TestDSABackendDPPadding(CustomTestCase):
    @patch("torch.cuda.is_current_stream_capturing", return_value=False)
    @patch("sglang.srt.layers.attention.dsa_backend.is_cp_active", return_value=False)
    def test_small_prefill_skips_shard_q_checks(self, cp_active, capturing):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            global_num_token_non_padded_cpu=511,
            seq_lens_cpu=torch.tensor([32768]),
            mm_input_embeds=None,
            contains_image_inputs=lambda: self.fail("unexpected image scan"),
        )
        buf = torch.zeros((511, 4), dtype=torch.bfloat16)
        self._trtllm_attn_out(buf, extend_len=511, prefill_batch=batch)
        cp_active.assert_not_called()
        capturing.assert_not_called()

    def test_idle_graph_skips_shard_q_planning(self):
        """Graph padding can give an idle attention group a full extend batch."""
        backend = _shard_q_backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            global_num_token_non_padded_cpu=0,
            seq_lens_cpu=torch.tensor([1024]),
            spec_info=None,
        )
        with (
            patch(
                "sglang.srt.layers.attention.dsa_backend.is_cp_active",
                return_value=False,
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            bounds = DeepseekSparseAttnBackend._prefill_shard_q_bounds(
                backend, batch, [1024]
            )
        self.assertEqual(bounds, {})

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

    def _check_sparse_prefill_padding(self, implementation, real_rows):
        rows = (real_rows + 3) // 4 * 4
        q = torch.arange(rows * 2 * 3, dtype=torch.float32).view(rows, 2, 3)
        layer = RadixAttention(2, 3, 1.0, 1, 0, v_head_dim=2)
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
            hisparse_coordinator=None,
            dsa_index_kpool=1,
            forward_metadata=SimpleNamespace(
                max_seq_len_k=64, dcp_gathered_prefill=False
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

    def test_trtllm_decode_runs_real_rows_then_restores_physical_batch(self):
        self._check_trtllm_padding(is_prefill=False)

    def test_trtllm_prefill_narrows_metadata_to_live_cp_queries(self):
        self._check_trtllm_padding(is_prefill=True)

    def test_trtllm_prefill_plans_on_per_token_seq_lens(self):
        # One request of four tokens: cache_seqlens_int32 has one row, but the
        # prefill caller passes dsa_cache_seqlens_int32 with one row per token.
        self._check_trtllm_padding(is_prefill=True, per_token_seq_lens=True)

    def _trtllm_attn_out(
        self,
        attn_output,
        *,
        mode=ForwardMode.EXTEND,
        is_prefill=True,
        bs=1,
        extend_len=4,
        kernel_heads=None,
        prefill_batch=None,
    ):
        """Run _forward_trtllm with forward_batch._attn_output set; the fake trtllm-gen
        writes into out= when given, as the kernel does. Returns the result and the out= it
        got."""
        real_rows = bs * extend_len
        metadata = SimpleNamespace(
            cache_seqlens_int32=torch.full((bs,), 12, dtype=torch.int32),
            page_table_1=torch.zeros((real_rows, 12), dtype=torch.int32),
            dsa_extend_seq_lens_list=[extend_len] * bs,
            cu_seqlens_q=torch.arange(0, real_rows + 1, extend_len, dtype=torch.int32),
            max_seq_len_k=12,
        )
        if prefill_batch is None:
            backend = _trtllm_backend(metadata, dsa_index_topk=2)
        else:
            backend = _shard_q_backend(metadata, dsa_index_topk=2)
            backend._shard_q_group = lambda: self.fail("unexpected ShardQ group lookup")
            plan = DeepseekSparseAttnBackend._prefill_shard_q_bounds(
                backend, prefill_batch, [extend_len] * bs
            )
            self.assertNotIn("shard_q_bounds", plan)
            self.assertTrue(plan["skip_trtllm_shard_q"])
            metadata.__dict__.update(plan)
            prefill_batch.mm_inputs = None
            prefill_batch._attn_output = attn_output
        layer = RadixAttention(2, 3, 1.0, 1, 0, v_head_dim=2)
        captured = {}

        def fake_decode(**kwargs):
            captured["out"] = kwargs.get("out")
            query = kwargs["query"]
            out = captured["out"]
            if out is None:
                out = torch.empty(
                    (query.shape[0], 1, query.shape[2], 2), dtype=torch.bfloat16
                )
            out.fill_(1)
            return out

        flashinfer = ModuleType("flashinfer")
        flashinfer_decode = ModuleType("flashinfer.decode")
        flashinfer_decode.trtllm_batch_decode_with_kv_cache_mla = fake_decode
        flashinfer.decode = flashinfer_decode
        backend_module = "sglang.srt.layers.attention.dsa_backend"
        with (
            patch.dict(
                "sys.modules",
                {"flashinfer": flashinfer, "flashinfer.decode": flashinfer_decode},
            ),
            patch(
                f"{backend_module}.transform_index_page_table_prefill",
                side_effect=lambda *, output_num_tokens, **_: torch.zeros(
                    (output_num_tokens, 2), dtype=torch.int32
                ),
            ),
            patch(
                f"{backend_module}.transform_index_page_table_decode",
                side_effect=lambda *, topk_indices, **_: torch.zeros(
                    (topk_indices.shape[0], 2), dtype=torch.int32
                ),
            ),
            patch(f"{backend_module}.dsa_use_prefill_cp", return_value=False),
            patch(
                f"{backend_module}.grow_multi_ctas_kv_counter_buffer_if_needed",
                return_value=None,
            ),
            patch(
                f"{backend_module}.dsa_cache_seqlens_may_be_padded", return_value=False
            ),
            patch(
                f"{backend_module}.trtllm_padded_heads",
                side_effect=lambda n: n if kernel_heads is None else kernel_heads,
            ),
        ):
            output = DeepseekSparseAttnBackend._forward_trtllm(
                backend,
                q=torch.ones((real_rows, 2, 3)),
                k=torch.empty((real_rows, 1, 2)),
                v=torch.empty((real_rows, 1, 2)),
                layer=layer,
                forward_batch=prefill_batch
                or SimpleNamespace(forward_mode=mode, _attn_output=attn_output),
                seq_lens=torch.full((real_rows,), 12, dtype=torch.int32),
                save_kv_cache=False,
                topk_indices=torch.zeros((real_rows, 2), dtype=torch.int32),
                is_prefill=is_prefill,
            )
        return SimpleNamespace(output=output, out=captured["out"])

    @patch("torch.cuda.is_current_stream_capturing", return_value=False)
    @patch("sglang.srt.layers.attention.dsa_backend.is_cp_active", return_value=False)
    def test_image_prefill_stays_replicated_after_embedding(self, *_):
        """Image inputs are consumed before attention can decide to exchange rows."""
        image = SimpleNamespace(contains_image_inputs=lambda: True)
        for inputs in ([image], [None, image], [None]):
            with self.subTest(inputs=inputs):
                rows = len(inputs) * 1024
                lens = torch.full((len(inputs),), 1024)
                batch = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=len(inputs),
                    input_ids=torch.zeros(rows, dtype=torch.long),
                    req_pool_indices=torch.arange(len(inputs)),
                    seq_lens=lens,
                    seq_lens_cpu=lens,
                    out_cache_loc=torch.arange(rows),
                    seq_lens_sum=rows,
                    global_num_token_non_padded_cpu=rows,
                    mm_inputs=inputs if any(inputs) else None,
                    mm_input_embeds=None if any(inputs) else torch.zeros(rows, 4),
                )
                buf = torch.zeros((rows, 4), dtype=torch.bfloat16)
                run = self._trtllm_attn_out(
                    buf, bs=len(inputs), extend_len=1024, prefill_batch=batch
                )
                self.assertEqual(run.output.data_ptr(), buf.data_ptr())
                self.assertTrue(torch.all(buf == 1))

    def test_trtllm_prefill_writes_into_the_attention_output(self):
        """An exactly matching bf16 output buffer is trtllm-gen's out=, so the eager
        attention step has nothing to copy."""
        buf = torch.zeros((4, 2 * 2), dtype=torch.bfloat16)
        run = self._trtllm_attn_out(buf)
        self.assertIsNotNone(run.out)
        self.assertEqual(run.out.data_ptr(), buf.data_ptr())
        self.assertEqual(tuple(run.out.shape), (4, 1, 2, 2))
        self.assertTrue(torch.all(buf == 1))
        # The eager attention step skips its copy when the result starts at the buffer.
        self.assertEqual(run.output.data_ptr(), buf.data_ptr())

    def test_trtllm_attention_output_falls_back_to_a_copy(self):
        """Outside its conditions the kernel allocates (no out=) and leaves the buffer alone. Each buffer
        is a contiguous bf16 buffer of the kernel output's exact size unless that is the case, so only
        the named condition declines."""
        bf16 = dict(dtype=torch.bfloat16)
        cases = {
            "no output buffer": (None, {}),
            "float32 buffer": (torch.zeros((4, 4)), {}),
            "fewer rows": (torch.zeros((3, 4), **bf16), {}),
            "non-contiguous buffer": (torch.zeros((4, 4), **bf16).t(), {}),
            # rows x kernel heads x kv_lora_rank
            "padded kernel heads": (torch.zeros((4, 8), **bf16), dict(kernel_heads=4)),
            "decode": (
                torch.zeros((4, 4), **bf16),
                dict(mode=ForwardMode.DECODE, is_prefill=False, bs=4, extend_len=1),
            ),
        }
        for name, (buf, kwargs) in cases.items():
            with self.subTest(name):
                run = self._trtllm_attn_out(buf, **kwargs)
                self.assertIsNone(run.out)
                if buf is not None:
                    self.assertTrue(torch.all(buf == 0))

    def _check_trtllm_padding(self, *, is_prefill, per_token_seq_lens=False):
        metadata = SimpleNamespace(
            cache_seqlens_int32=torch.tensor([8, 12], dtype=torch.int32),
            page_table_1=torch.zeros((2, 12), dtype=torch.int32),
            max_seq_len_k=12,
        )
        backend = _trtllm_backend(metadata, dsa_index_topk=2)

        layer = RadixAttention(2, 3, 1.0, 1, 0, v_head_dim=2)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND if is_prefill else ForwardMode.DECODE,
            _attn_output=None if is_prefill else torch.full((4, 4), -7.0),
        )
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
        if not is_prefill:
            self.assertTrue(torch.all(forward_batch._attn_output == -7))


def test_merge_banks_hopper_output_contract():
    """Hopper must reject a destination buffer instead of silently ignoring it."""
    backend = SimpleNamespace(device_sm_major=9)
    prefix = (torch.full((2, 2, 2), 2.0), torch.zeros(2, 2))
    current = (torch.full((2, 2, 2), 6.0), torch.zeros(2, 2))
    valid_rows = torch.tensor([True, False])
    output = torch.full((2, 2, 2), -7.0)
    kwargs = dict(
        prefix=prefix,
        current=current,
        num_heads=2,
        lse_scale=1.0,
        valid_rows=valid_rows,
    )
    with patch(
        "sglang.srt.layers.attention.merge_state.merge_state",
        return_value=(torch.full((2, 2, 2), 4.0), torch.zeros(2, 2)),
    ) as hopper_merge:
        with pytest.raises(ValueError, match="caller-supplied.*SM100"):
            dsa_loop._merge_banks(backend, **kwargs, out=output)
        torch.testing.assert_close(output, torch.full_like(output, -7))
        hopper_merge.assert_not_called()

        result = dsa_loop._merge_banks(backend, **kwargs, out=None)
        hopper_merge.assert_called_once()
        torch.testing.assert_close(
            hopper_merge.call_args.args, (prefix[0], prefix[1], current[0], current[1])
        )
    torch.testing.assert_close(result[0], torch.full_like(result[0], 4))
    assert torch.count_nonzero(result[1]) == 0


@pytest.mark.parametrize(
    "tokens,dual_bank,breakable,step,heads,out_dtype,sm_major",
    [
        (4, False, False, 8, 64, torch.bfloat16, 10),
        (3, False, True, 2, 64, torch.bfloat16, 10),
        (0, False, True, 2, 64, torch.bfloat16, 10),
        (4, True, False, 8, 64, torch.bfloat16, 10),
        (3, True, True, 2, 64, torch.bfloat16, 10),
        (0, True, False, 2, 64, torch.bfloat16, 10),
        (3, False, True, 2, 16, torch.bfloat16, 10),
        (3, False, True, 2, 80, torch.bfloat16, 10),
        (3, True, True, 2, 64, torch.float16, 10),
        (3, True, True, 2, 64, torch.bfloat16, 9),
    ],
)
def test_trtllm_prefill_writes_graph_output(
    tokens, dual_bank, breakable, step, heads, out_dtype, sm_major
):
    rows, width = 4, 4
    layer = RadixAttention(heads, 3, 1.0, 1, 0, v_head_dim=2)
    layer.loop_prefix_layer_id = 1 if dual_bank else None
    slots = torch.zeros(tokens, width, dtype=torch.int32)
    lens = torch.full((tokens,), width, dtype=torch.int32)
    metadata = SimpleNamespace(cache_seqlens_int32=lens, max_seq_len_k=width)
    backend = _trtllm_backend(
        metadata,
        dsa_index_topk=width,
        use_fused_topk=True,
        _get_fused_topk_page_table=lambda indices: indices,
        workspace_buffer=torch.empty(32, dtype=torch.uint8),
        device_sm_major=sm_major,
    )
    backend._multi_ctas_kv_counter_for = lambda rows: None
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        global_num_token_non_padded_cpu=tokens,
        out_cache_loc=torch.arange(rows),
        positions=torch.arange(rows),
        _attn_output=None,
        mha_return_lse=False,
    )
    output = torch.full((rows, heads * 2), float("nan"), dtype=out_dtype)
    calls = []

    def attention(q, k, v, layer, batch, save_kv_cache, **kwargs):
        result = DeepseekSparseAttnBackend._forward_trtllm(
            backend,
            q,
            k,
            v,
            layer,
            batch,
            lens,
            save_kv_cache=False,
            is_prefill=True,
            **kwargs,
        )
        if dual_bank and sm_major < 10:
            assert result.data_ptr() != output.data_ptr()
            assert torch.isnan(output).all()
        elif heads <= 64 and out_dtype == torch.bfloat16:
            assert result.data_ptr() == output.data_ptr()
        return result

    backend.forward = attention
    flashinfer = ModuleType("flashinfer")
    decode = ModuleType("flashinfer.decode")
    flashinfer.decode = decode

    def kernel(*, query, out=None, lse=None, **kwargs):
        calls.append(query.shape[0])
        if out is None:
            out = torch.empty((*query.shape[:-1], 2), dtype=torch.bfloat16)
        out.fill_(2)
        if lse is not None:
            lse.zero_()
        return out

    decode.trtllm_batch_decode_with_kv_cache_mla = kernel

    def merge(out, a, a_lse, b, b_lse, valid_rows, *args, **kwargs):
        out.copy_((a + b) / 2)
        out[~valid_rows] = 0

    with (
        patch.dict(
            sys.modules, {"flashinfer": flashinfer, "flashinfer.decode": decode}
        ),
        patch(
            "sglang.srt.layers.attention.dsa.dsa_dcp.SPARSE_MLA_MAX_ROWS_PER_LAUNCH",
            step,
        ),
        patch(
            "sglang.srt.layers.attention.dsa.dsa_dcp.trtllm_rows_per_call",
            return_value=step,
        ),
        patch.object(
            dsa_loop,
            "_current_bank_window",
            return_value=(slots, torch.ones(tokens, dtype=torch.bool), lens),
        ),
        patch.object(
            dsa_loop, "_bank_rows", return_value=[(torch.zeros(1), slots)] * 2
        ),
        patch.object(merge_state, "_merge_attn_banks_kernel") as merge_kernel,
        patch(
            "sglang.srt.layers.attention.merge_state.merge_state",
            side_effect=lambda a, a_lse, b, b_lse: ((a + b) / 2, a_lse),
        ) as hopper_merge,
        patch.object(
            dsa_loop,
            "forward_dual_bank_trtllm",
            wraps=dsa_loop.forward_dual_bank_trtllm,
        ) as dual_bank_forward,
        patch(
            "sglang.srt.layers.radix_attention.allocate_attention_outputs",
            return_value=(output, None),
        ),
        patch(
            "sglang.srt.layers.radix_attention.is_in_breakable_cuda_graph",
            return_value=breakable,
        ),
        forward_context(ForwardContext(backend)),
        set_forward_batch(batch),
        prefill_graph_scope(
            full_graph=not breakable, raw_num_tokens=tokens, zero_padded_tail=True
        ),
    ):
        merge_kernel.__getitem__.return_value = merge
        result = layer(
            torch.zeros(rows, heads, 3, dtype=torch.bfloat16),
            None,
            None,
            batch,
            save_kv_cache=False,
            topk_indices=torch.zeros(rows, width, dtype=torch.int32),
        )
    if dual_bank and sm_major < 10:
        assert dual_bank_forward.call_args.kwargs["out"] is None
        hopper_merge.assert_called_once()
    assert result is output
    torch.testing.assert_close(output[:tokens], torch.full_like(output[:tokens], 2))
    assert torch.count_nonzero(output[tokens:]) == 0
    assert sum(calls) == tokens * (2 if dual_bank else 1)
    assert max(calls, default=0) <= step
    assert batch._attn_output is None
    assert batch.positions.shape[0] == batch.out_cache_loc.shape[0] == rows


class TestDSADeterministicPrefillPath(CustomTestCase):
    def test_deterministic_never_takes_the_dense_one_shot_prefill(self):
        """The dense prefill is chosen per batch, so under deterministic inference a short prompt ran dense
        alone and sparse next to a request longer than the dense threshold, and its output changed."""
        for dense, dcp, shards, pool in (
            (True, 1, False, None),
            (True, 2, True, None),
            (True, 2, False, None),
            (True, 1, False, object()),
            (False, 1, False, None),
        ):
            with (
                self.subTest(
                    dense=dense, dcp=dcp, shards=shards, pool=pool is not None
                ),
                patch(
                    "sglang.srt.layers.attention.dsa_backend.dsa_supports_dense_attention",
                    return_value=dense,
                ),
            ):
                kwargs = dict(
                    hf_config=SimpleNamespace(),
                    attn_dcp_size=dcp,
                    shards_index_k=shards,
                    kv_shard_pool=pool,
                )
                self.assertFalse(_supports_mha_one_shot(**kwargs, deterministic=True))
                self.assertEqual(
                    _supports_mha_one_shot(**kwargs, deterministic=False),
                    dense and (dcp == 1 or shards) and pool is None,
                )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
