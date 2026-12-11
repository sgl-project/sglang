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

        backend = SailDeepseekSparseAttnBackend.__new__(SailDeepseekSparseAttnBackend)
        backend.dsa_index_kpool, backend.num_splits = 1, 1
        qv = torch.ones((2, 2, 2))
        kv = torch.arange(6, dtype=torch.float32).view(3, 1, 2)
        with patch.dict("sys.modules", {name: wrapper}):
            out = backend._forward_fa3(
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
                backend._call_flash_attn_varlen_func(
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


if __name__ == "__main__":
    unittest.main()
