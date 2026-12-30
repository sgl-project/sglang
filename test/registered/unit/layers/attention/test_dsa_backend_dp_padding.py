import importlib.util
import unittest
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

import sglang
from sglang.srt.layers.attention import graph_utils
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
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
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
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


class TestSailIndexerFormat(CustomTestCase):
    def test_format_and_cache_size_follow_device_and_explicit_choices(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail import attention

        fp4 = envs.SGLANG_OPT_USE_FP4_INDEXER_CACHE
        bf16 = envs.SGLANG_SAIL_BF16_INDEXER
        platform = SimpleNamespace(device_sm=80)

        def check(fmt, size, **kwargs):
            self.assertEqual(attention.indexer_format(**kwargs), fmt)
            self.assertEqual(attention.indexer_bytes_per_token(128, **kwargs), size)

        with (
            patch.object(attention, "get_platform", return_value=platform),
            fp4.override(False),
            bf16.override(False),
        ):
            fp4.clear()
            check("int8", 132)
            check("int8", 132, index_kpool=4)
            with self.assertRaisesRegex(ValueError, "requires SM89"):
                attention.indexer_format(fp4_requested=True)
            with (
                fp4.override(True),
                self.assertRaisesRegex(ValueError, "requires SM89"),
            ):
                attention.indexer_format()

            platform.device_sm = 89
            check("fp4", 68)
            check("fp8", 132, index_kpool=4)
            with fp4.override(False):
                check("fp8", 132)
                check("fp4", 68, fp4_requested=True)
            with bf16.override(True):
                check("bf16", 256)
                with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                    attention.indexer_format(fp4_requested=True)
                with (
                    fp4.override(True),
                    self.assertRaisesRegex(ValueError, "mutually exclusive"),
                ):
                    attention.indexer_format()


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

    def test_sail_split_query_pads_heads_and_sink_together(self):
        from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
            SailDeepseekSparseAttnBackend,
        )

        def sparse_fwd(*, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
            self.assertEqual(q.shape, (2, padded, 3))
            self.assertEqual(attn_sink.shape, (padded,))
            torch.testing.assert_close(q[:, :heads], torch.cat((nope, rope), dim=-1))
            torch.testing.assert_close(attn_sink[:heads], sink)
            self.assertTrue(torch.all(q[:, heads:] == 0))
            self.assertTrue(torch.all(attn_sink[heads:] == 0))
            return q[..., :d_v], None, None

        class Backend(SailDeepseekSparseAttnBackend):
            def __init__(self):
                self._sink_pad_cache = {}

            _call_flash_mla_sparse_fwd = staticmethod(sparse_fwd)

        backend = Backend()
        for heads, padded in ((48, 64), (64, 64), (96, 128)):
            with (
                self.subTest(heads=heads),
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_backend_fused_qpad.concat_mla_absorb_q_general",
                    side_effect=lambda q, r, out=None: torch.cat(
                        (q, r), dim=-1, out=out
                    ),
                ),
            ):
                nope = torch.arange(4 * heads).reshape(2, heads, 2).float()
                rope = torch.ones(2, heads, 1)
                sink = torch.arange(heads).float()
                result = backend._forward_flashmla_sparse(
                    q_all=None,
                    kv_cache=torch.empty(2, 1, 3),
                    v_head_dim=2,
                    page_table_1=torch.zeros(2, 4, dtype=torch.int32),
                    sm_scale=1.0,
                    attn_sink=sink,
                    q_parts=(nope, rope),
                )
                torch.testing.assert_close(result, nope)

    def test_flashmla_padding_hooks_keep_native_layout_and_restore_sail_rows(self):
        from sglang.srt.hardware_backend.sail.attention.flashmla_backend import (
            SailFlashMLABackend,
        )
        from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend

        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
            for dflash in (False, True):
                for real_bs in (0, 2, 3):
                    with self.subTest(mode=mode, dflash=dflash, real_bs=real_bs):
                        window = 4 if dflash and mode.is_target_verify() else 6
                        q = torch.arange(3 * window * 8).reshape(3 * window, 8)
                        batch = SimpleNamespace(
                            batch_size=3,
                            forward_mode=mode,
                            spec_algorithm=SimpleNamespace(
                                is_dflash_family=lambda: dflash
                            ),
                            spec_info=SimpleNamespace(draft_token_num=4),
                        )
                        backend = SimpleNamespace(
                            num_draft_tokens=6,
                            forward_metadata=SimpleNamespace(
                                block_kv_indices=torch.empty(real_bs, 2)
                            ),
                        )
                        native_q, native_bs = FlashMLABackend._trim_extend_query(
                            backend, q, batch
                        )
                        self.assertIs(native_q, q)
                        self.assertEqual(native_bs, 3)
                        trimmed, bs = SailFlashMLABackend._trim_extend_query(
                            backend, q, batch
                        )
                        self.assertEqual(bs, real_bs)
                        torch.testing.assert_close(trimmed, q[: real_bs * window])
                        self.assertIs(
                            FlashMLABackend._restore_extend_output(
                                backend, trimmed, len(q)
                            ),
                            trimmed,
                        )
                        restored = SailFlashMLABackend._restore_extend_output(
                            backend, trimmed, len(q)
                        )
                        self.assertEqual(restored.shape, q.shape)
                        torch.testing.assert_close(restored[: len(trimmed)], trimmed)
                        self.assertTrue(torch.all(restored[len(trimmed) :] == 0))

    def test_dflash_backend_policy_is_lazy_and_platform_specific(self):
        from sglang.srt.arg_groups.choices import (
            DFLASH_MLA_ONLY_DRAFT_BACKENDS,
            dflash_mla_only_draft_backends,
        )

        self.assertEqual(
            dflash_mla_only_draft_backends(is_sail=False),
            DFLASH_MLA_ONLY_DRAFT_BACKENDS,
        )
        self.assertEqual(
            dflash_mla_only_draft_backends(is_sail=True), ("flashmla", "triton")
        )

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
        layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=2, head_dim=3, k_scale_float=None, scaling=1.0
        )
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


class TestSailDSAFA3Contract(CustomTestCase):
    def setUp(self):
        from sglang.srt.runtime_context import reset_context

        reset_context()
        self.addCleanup(reset_context)

    def _load_wrapper(self, vendor):
        wheel = ModuleType("flash_attn_interface")
        wheel.flash_attn_with_kvcache = vendor
        wheel.flash_attn_varlen_func = lambda **kw: kw["q"] + kw["v"]
        wheel.get_scheduler_metadata = lambda *args: None
        debug = ModuleType("sgl_kernel.debug_utils")
        debug.maybe_wrap_debug_kernel = lambda fn: fn
        name = "sglang.srt.hardware_backend.sail.attention.flash_attention"
        path = (
            Path(sglang.__file__).parent
            / "srt/hardware_backend/sail/attention/flash_attention.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        wrapper = importlib.util.module_from_spec(spec)
        with patch.dict(
            "sys.modules",
            {"flash_attn_interface": wheel, "sgl_kernel.debug_utils": debug},
        ):
            spec.loader.exec_module(wrapper)
        return name, wrapper

    def test_only_qv_emulation_preserves_scores_and_reuses_zero_cache(self):
        caches = []

        def vendor(*, q, k_cache, v_cache, qv, softmax_scale, **kwargs):
            self.assertNotIn("only_qv", kwargs)
            caches.append(k_cache)
            scores = torch.einsum(
                "qhd,kd->qhk", q.float(), k_cache.flatten(0, 2).float()
            )
            scores += torch.einsum(
                "qhd,kd->qhk", qv.float(), v_cache.flatten(0, 2).float()
            )
            return torch.einsum(
                "qhk,kd->qhd",
                (scores * softmax_scale).softmax(-1),
                v_cache.flatten(0, 2).float(),
            )

        _, wrapper = self._load_wrapper(vendor)
        values = torch.tensor([[[[1.0, 0.0]], [[0.0, 2.0]], [[3.0, 1.0]]]])
        for value in (1.0, 2.0):
            qv = torch.full((2, 2, 2), value)
            out = wrapper.flash_attn_with_kvcache(
                None, None, values, qv=qv, only_qv=True
            )
            scores = torch.einsum("qhd,kd->qhk", qv, values[0, :, 0]) / 2**0.5
            expected = torch.einsum("qhk,kd->qhd", scores.softmax(-1), values[0, :, 0])
            torch.testing.assert_close(out, expected)
        self.assertIs(caches[0], caches[1])
        self.assertTrue(torch.all(caches[0] == 0))

    def test_dsa_zero_rope_uses_native_vendor_mode(self):
        def vendor(*, qv, v_cache, only_qv=False, **kwargs):
            self.assertTrue(only_qv)
            return qv + v_cache.sum(dim=(0, 1, 2))

        name, wrapper = self._load_wrapper(vendor)
        from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
            SailDeepseekSparseAttnBackend,
        )

        inputs = SimpleNamespace(dsa_index_kpool=1, num_splits=1)
        inputs._call_flash_attn_with_kvcache = MethodType(
            SailDeepseekSparseAttnBackend._call_flash_attn_with_kvcache, inputs
        )
        qv = torch.ones((2, 2, 2))
        kv = torch.arange(6, dtype=torch.float32).view(3, 1, 2)
        with patch.dict("sys.modules", {name: wrapper}):
            out = DeepseekSparseAttnBackend._forward_fa3(
                inputs,
                q_rope=torch.empty((2, 2, 0)),
                kv_cache=kv,
                v_head_dim=2,
                q_nope=qv,
                page_table=torch.tensor([[0, 1], [1, 2]], dtype=torch.int32),
                cache_seqlens=torch.tensor([2, 2], dtype=torch.int32),
                cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
                cu_seqlens_k=torch.tensor([0, 2, 4], dtype=torch.int32),
                max_seqlen_q=1,
                sm_scale=0.5,
                logit_cap=0.0,
                page_size=1,
            )
            torch.testing.assert_close(out, qv + kv.sum(dim=(0, 1)))
            cu_seqlens = torch.arange(3, dtype=torch.int32)
            torch.testing.assert_close(
                SailDeepseekSparseAttnBackend._call_flash_attn_varlen_func(
                    inputs,
                    q=qv,
                    k=qv,
                    v=qv * 2,
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_k=cu_seqlens,
                    max_seqlen_q=1,
                    max_seqlen_k=1,
                ),
                qv * 3,
            )

    def test_int8_cache_rejected_without_losing_in_place_updates(self):
        def vendor(**kwargs):
            raise AssertionError("invalid cache must not reach the vendor")

        _, wrapper = self._load_wrapper(vendor)
        for name in ("k_cache", "v_cache"):
            with self.subTest(cache=name):
                caches = {
                    key: torch.zeros((1, 2, 1, 2)) for key in ("k_cache", "v_cache")
                }
                caches[name] = torch.ones((1, 2, 1, 2), dtype=torch.int8)
                with self.assertRaisesRegex(ValueError, f"{name} with dtype=int8"):
                    wrapper.flash_attn_with_kvcache(torch.ones((1, 1, 2)), **caches)
                self.assertEqual(caches[name].dtype, torch.int8)
                self.assertTrue(torch.all(caches[name] == 1))

    def test_vendor_qv_error_is_actionable_and_other_errors_are_preserved(self):
        for message in (
            "q_v is only supported for Hopper GPUs",
            "unrelated launch failure",
        ):
            error = RuntimeError(message)

            def vendor(**kwargs):
                raise error

            _, wrapper = self._load_wrapper(vendor)
            with (
                self.subTest(message=message),
                self.assertRaises(RuntimeError) as caught,
            ):
                wrapper.flash_attn_with_kvcache(torch.ones((1, 1, 2)), None, None)
            if "q_v" in message:
                self.assertIn("--dsa-decode-backend flashmla_kv", str(caught.exception))
                self.assertIs(caught.exception.__cause__, error)
            else:
                self.assertIs(caught.exception, error)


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
    unittest.main()
