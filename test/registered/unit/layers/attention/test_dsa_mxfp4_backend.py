"""DSA backend dispatch for the GLM-5.3 MXFP4 KV cache; GPU kernels are mocked."""

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt.layers.attention import dsa_backend as backend
from sglang.srt.layers.attention.dsa import mxfp4_glm_backend as mxfp4_backend
from sglang.srt.layers.attention.dsa import mxfp4_glm_consumer as consumer
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnMultiStepBackend
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mla_rocm as model,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def mxfp4_pool():
    """Stand-in for an ``mxfp4_ds_mla`` MLA/DSA pool: the flag the lane keys on and
    one uint8 [slots, 1, 400] layer buffer."""
    kv = torch.zeros((129, 1, 400), dtype=torch.uint8)
    return NS(
        dsa_kv_cache_store_mxfp4=True,
        kv=kv,
        get_key_buffer=mock.Mock(return_value=kv),
        set_mla_kv_buffer=mock.Mock(),
    )


class UnwiredBackend(backend.DeepseekSparseAttnBackend):
    """The DSA backend without its model-runner wiring; make_backend sets the fields
    the MXFP4 lane and the forward paths read."""

    def __init__(self):
        pass


class UnwiredMultiStepBackend(DeepseekSparseAttnMultiStepBackend):
    """The multi-step wrapper without its model runner; the test sets the step backends."""

    def __init__(self):
        pass


class Mode:
    def __init__(self, name):
        self.name = name

    def is_decode_or_idle(self):
        return self.name in ("decode", "idle")

    def is_idle(self):
        return self.name == "idle"

    def is_extend_without_speculative(self):
        return self.name == "extend"

    def is_target_verify(self):
        return self.name == "verify"

    def is_draft_extend_v2(self):
        return self.name == "draft_extend"


def make_backend(
    *, mxfp4=True, heads=32, tp=2, initialize=True, two_batch_overlap=False
):
    obj = UnwiredBackend()
    obj.device = torch.device("cpu")
    obj.num_q_heads = heads
    obj.kv_lora_rank = 512
    obj.qk_rope_head_dim = 64
    obj.kv_cache_dim = 400 if mxfp4 else 576
    obj.kv_cache_dtype = torch.uint8 if mxfp4 else torch.float8_e4m3fn
    obj.hisparse_coordinator = None
    obj.speculative_num_draft_tokens = None
    obj.max_kv_len = 128
    obj.real_page_span = 64
    obj.dsa_shards_index_k = False
    obj.attn_dcp_size = 1
    obj.dsa_index_kpool = 1
    obj.physical_page_size = 64
    obj.dsa_index_topk = 2048
    obj.dsa_prefill_impl = obj.dsa_decode_impl = (
        "mxfp4_ds_mla" if mxfp4 else "flashmla_sparse"
    )
    obj.dsa_kv_cache_store_fp8 = False
    obj.use_mha = False
    obj.supports_mha_one_shot = True
    obj.req_to_token = torch.zeros((4, 128), dtype=torch.int32)
    obj.use_fused_topk = True
    obj._trtllm_fused_q = False
    obj._flashmla_kv_pad_q_in_place = False
    obj._multi_ctas_kv_counter_buffer = None
    obj.dsa_topk_backend = NS(
        is_sgl_kernel=lambda: True,
        is_flashinfer=lambda: False,
        should_use_topk_v2=lambda: True,
    )
    obj.token_to_kv_pool = (
        mxfp4_pool()
        if mxfp4
        else NS(
            dsa_kv_cache_store_mxfp4=False,
            get_key_buffer=mock.Mock(side_effect=AssertionError("generic getter")),
            set_mla_kv_buffer=mock.Mock(side_effect=AssertionError("generic store")),
        )
    )

    def layer_router():
        def _store_mla(layer, loc_info, k, k_rope):
            obj.token_to_kv_pool.set_mla_kv_buffer(layer, loc_info.loc, k, k_rope)

        return NS(
            layer=lambda _layer_id: NS(store_mla=_store_mla),
            read=lambda layer_id: NS(
                key=lambda: obj.token_to_kv_pool.get_key_buffer(layer_id)
            ),
        )

    obj.token_to_kv_pool.layer_router = layer_router()
    obj.mxfp4_lane = None
    obj._resolve_kpool_tail_backend = lambda topk, impl: impl
    obj._check_kpool_tail_backend = mock.Mock()
    obj._memory_saver_adapter = NS(region=lambda **kw: nullcontext())
    obj._ensure_multi_ctas_kv_counter_capacity = mock.Mock()
    obj._compute_flashmla_metadata = mock.Mock(return_value=None)
    obj.forward_metadata = NS(
        max_seq_len_k=128,
        page_table_1=torch.zeros((2, 128), dtype=torch.int32),
        dsa_cache_seqlens_int32=torch.tensor([128, 128], dtype=torch.int32),
        dsa_extend_seq_lens_list=[1, 1],
        cu_seqlens_q=torch.arange(3, dtype=torch.int32),
        dcp_gathered_prefill=False,
    )
    if initialize:
        with (
            mock.patch.object(
                mxfp4_backend, "get_parallel", return_value=NS(attn_tp_size=tp)
            ),
            mock.patch.object(
                mxfp4_backend,
                "get_exec",
                return_value=NS(overlap=NS(enable_two_batch_overlap=two_batch_overlap)),
            ),
            mock.patch.object(mxfp4_backend, "_check_indexer_layout"),
        ):
            obj.mxfp4_lane = mxfp4_backend.GLM53MXFP4AttentionLane.create(
                obj, is_hip=True, is_gfx95=True
            )
    return obj


def inputs(mode="extend", *, rows=2, heads=32, split=True):
    q = torch.zeros((rows, heads, 512 if split else 576), dtype=torch.bfloat16)
    rope = torch.zeros((rows, heads, 64), dtype=torch.bfloat16) if split else None
    k = torch.zeros((rows, 1, 512), dtype=torch.bfloat16)
    kr = torch.zeros((rows, 1, 64), dtype=torch.bfloat16)
    indices = torch.full((rows, 2048), -1, dtype=torch.int32)
    indices[:, :2] = torch.tensor([65, 1], dtype=torch.int32)
    layer = NS(
        layer_id=0,
        is_cross_attention=False,
        tp_q_head_num=heads,
        tp_k_head_num=1,
        v_head_dim=512,
        head_dim=576,
        scaling=0.0625,
    )
    batch = NS(
        forward_mode=Mode(mode),
        out_cache_loc=torch.arange(1, rows + 1, dtype=torch.int64),
        out_cache_loc_is_physical=False,
    )
    return dict(
        q=q,
        k=k,
        v=k,
        layer=layer,
        forward_batch=batch,
        q_rope=rope,
        k_rope=kr,
        topk_indices=indices,
    )


class TestDSAMXFP4Backend(CustomTestCase):
    def test_incompatible_initialization_fails_before_allocation(self):
        for field, value in (
            ("hisparse_coordinator", object()),
            ("attn_dcp_size", 2),
            ("dsa_index_kpool", 2),
            ("dsa_prefill_impl", "tilelang"),
            ("dsa_decode_impl", "aiter"),
            ("kv_cache_dtype", torch.float8_e4m3fn),
            ("kv_cache_dim", 576),
            ("physical_page_size", 32),
        ):
            obj = make_backend(initialize=False)
            setattr(obj, field, value)
            with (
                self.subTest(field=field),
                self.assertRaises((RuntimeError, ValueError)),
            ):
                mxfp4_backend.GLM53MXFP4AttentionLane.create(
                    obj, is_hip=True, is_gfx95=True
                )
        with self.assertRaises(ValueError):
            make_backend(two_batch_overlap=True)
        with self.assertRaises(ValueError):
            mxfp4_backend.GLM53MXFP4AttentionLane.create(
                make_backend(initialize=False), is_hip=True, is_gfx95=False
            )
        make_backend(heads=16, tp=4)
        make_backend(heads=32, tp=2)
        for heads, tp in ((16, 2), (32, 4), (64, 1), (8, 8)):
            with (
                self.subTest(heads=heads, tp=tp),
                self.assertRaises((ValueError, RuntimeError)),
            ):
                make_backend(heads=heads, tp=tp)

    def test_extend_writes_writer_shaped_rows_and_reads_the_layer_buffer(self):
        obj = make_backend()
        args = inputs()
        # Flat [T, 512] / [T, 64] rows, as the model hands them on some paths.
        args["k"], args["k_rope"] = args["k"].view(2, 512), args["k_rope"].view(2, 64)
        with mock.patch.object(
            consumer, "glm53_mxfp4_prefill", return_value=object()
        ) as call:
            result = obj.forward_extend(**args)
        self.assertIs(result, call.return_value)
        _, loc, k, k_rope = obj.token_to_kv_pool.set_mla_kv_buffer.call_args.args
        self.assertIs(loc, args["forward_batch"].out_cache_loc)
        # set_mla_kv_buffer_mxfp4 accepts exactly [N, 1, 512] / [N, 1, 64] BF16.
        self.assertEqual((k.shape, k_rope.shape), ((2, 1, 512), (2, 1, 64)))
        self.assertEqual(k_rope.dtype, torch.bfloat16)
        self.assertEqual(k.data_ptr(), args["k"].data_ptr())
        self.assertIs(call.call_args.args[0], obj.token_to_kv_pool.kv)
        self.assertEqual(call.call_args.args[3].shape, (2, 1, 2048))

    def test_verify_and_draft_extend_use_the_prefill_kernel(self):
        for name in ("verify", "draft_extend"):
            obj = make_backend()
            with (
                self.subTest(mode=name),
                mock.patch.object(consumer, "glm53_mxfp4_prefill") as call,
                mock.patch.object(
                    consumer,
                    "glm53_mxfp4_decode",
                    side_effect=AssertionError("decode lane"),
                ),
            ):
                result = obj.forward_extend(**inputs(name, split=False))
            self.assertIs(result, call.return_value)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(obj._check_kpool_tail_backend.call_args.args[2], "prefill")

    def test_eager_decode_builds_the_ragged_index_stream(self):
        obj = make_backend()
        args = inputs("decode")
        with mock.patch.object(consumer, "glm53_mxfp4_decode") as call:
            obj.forward_decode(**args)
        values = call.call_args.args
        self.assertIs(values[0], obj.token_to_kv_pool.kv)
        torch.testing.assert_close(values[3], args["topk_indices"].view(-1))
        torch.testing.assert_close(
            values[4], torch.tensor([0, 2048, 4096], dtype=torch.int32)
        )
        self.assertTrue(torch.isneginf(values[5]).all())
        self.assertFalse(call.call_args.kwargs.get("capture_safe", False))

    def test_graph_state_reuses_owned_buffers_and_rejects_mismatches(self):
        obj = make_backend()
        obj.mxfp4_lane.init_graph_state(8)
        indices_ptr = obj.mxfp4_lane.kv_indices.data_ptr()
        output_ptr = obj.mxfp4_lane.decode_out.data_ptr()
        for tick in range(2):
            args = inputs("decode")
            args["topk_indices"][:, 0] = 70 + tick
            with mock.patch.object(consumer, "glm53_mxfp4_decode") as call:
                obj.forward_decode(**args)
            self.assertEqual(call.call_args.args[3].data_ptr(), indices_ptr)
            self.assertEqual(call.call_args.kwargs["out"].data_ptr(), output_ptr)
            self.assertTrue(call.call_args.kwargs["capture_safe"])
            self.assertEqual(int(obj.mxfp4_lane.kv_indices[0]), 70 + tick)
        for rows in (1, 2, 5):
            with mock.patch.object(consumer, "glm53_mxfp4_prefill") as call:
                obj.forward_extend(**inputs("verify", rows=rows))
            self.assertEqual(
                call.call_args.kwargs["out"].data_ptr(),
                obj.mxfp4_lane.prefill_out.data_ptr(),
            )
            self.assertEqual(call.call_args.kwargs["out"].shape[0], rows)
        lane = obj.mxfp4_lane
        for getter in (
            lambda: lane.get_topk_workspace(num_rows=9, topk=2048),
            lambda: lane.get_dummy_logits(num_rows=2, topk=1024),
            lambda: lane.get_prefill_out(num_rows=9),
        ):
            with self.assertRaises(RuntimeError):
                getter()
        lane.topk_out = lane.topk_out.float()
        with self.assertRaises(RuntimeError):
            lane.get_topk_workspace(num_rows=2, topk=2048)

    def test_wrong_modes_and_dense_paths_fail_before_cache_write(self):
        for phase, name in (
            ("decode", "verify"),
            ("decode", "draft_extend"),
            ("decode", "mixed"),
            ("extend", "mixed"),
            ("extend", "decode"),
        ):
            obj = make_backend()
            with (
                self.subTest(phase=phase, mode=name),
                self.assertRaises(NotImplementedError),
            ):
                getattr(obj, "forward_" + phase)(**inputs(name))
            obj.token_to_kv_pool.set_mla_kv_buffer.assert_not_called()
        obj = make_backend()
        obj.use_mha = True
        obj.mxfp4_lane.require_mode(Mode("extend"), phase="prefill", use_mha=True)
        for mode, phase in (
            ("verify", "prefill"),
            ("draft_extend", "prefill"),
            ("decode", "decode"),
        ):
            with self.subTest(mode=mode), self.assertRaises(RuntimeError):
                obj.mxfp4_lane.require_mode(Mode(mode), phase=phase, use_mha=True)
        with self.assertRaises(RuntimeError):
            obj.forward_extend(**inputs())
        obj.token_to_kv_pool.set_mla_kv_buffer.assert_not_called()

    def test_fp8_keeps_the_generic_store_and_attention(self):
        for phase in ("extend", "decode"):
            obj = make_backend(mxfp4=False)
            args = inputs(phase)
            obj.token_to_kv_pool.set_mla_kv_buffer = mock.Mock()
            kv = torch.empty((129, 1, 576), dtype=torch.float8_e4m3fn)
            obj.token_to_kv_pool.get_key_buffer = mock.Mock(return_value=kv)
            obj._forward_flashmla_sparse = mock.Mock(return_value=object())
            with mock.patch.object(
                backend, "concat_mla_absorb_q_general", return_value=args["q"]
            ):
                result = getattr(obj, "forward_" + phase)(**args)
            self.assertIs(result, obj._forward_flashmla_sparse.return_value)
            self.assertIs(obj._forward_flashmla_sparse.call_args.kwargs["kv_cache"], kv)
            obj.token_to_kv_pool.set_mla_kv_buffer.assert_called_once()

    def test_unfused_decode_passes_the_owned_transform_destination(self):
        obj = make_backend()
        obj.mxfp4_lane.init_graph_state(2)
        obj.use_fused_topk = False
        args = inputs("decode")

        def transform(**kw):
            kw["result"].copy_(args["topk_indices"])
            return kw["result"]

        with (
            mock.patch.object(
                backend, "transform_index_page_table_decode", side_effect=transform
            ) as transform_call,
            mock.patch.object(consumer, "glm53_mxfp4_decode"),
        ):
            obj.forward_decode(**args)
        rows = args["topk_indices"].shape[0]
        torch.testing.assert_close(
            obj.mxfp4_lane.page_table_result[:rows], args["topk_indices"]
        )
        self.assertEqual(
            transform_call.call_args.kwargs["result"].data_ptr(),
            obj.mxfp4_lane.page_table_result.data_ptr(),
        )


class TestDSAMXFP4MHAOneShotPrefill(CustomTestCase):
    def _batch(self, seq, prefix):
        return NS(
            forward_mode=NS(is_extend_without_speculative=lambda: True),
            seq_lens_cpu=torch.tensor(seq),
            extend_prefix_lens_cpu=list(prefix),
            get_max_chunk_capacity=lambda: 32768,
        )

    def _decide(self, batch, *, aiter=True):
        obj = make_backend()
        obj._is_in_tc_piecewise_cuda_graph = lambda: False
        obj._is_in_breakable_cuda_graph = lambda: False
        with (
            mock.patch.object(backend, "_IS_GFX95", True),
            mock.patch.object(backend, "_USE_AITER_GFX95", aiter),
            mock.patch.object(backend, "is_dsa_enable_prefill_cp", lambda: False),
        ):
            return obj._glm_mxfp4_use_mha_one_shot(batch)

    def test_dense_mha_only_for_short_prefix_free_prefill(self):
        self.assertTrue(self._decide(self._batch([1024] * 16, [0] * 16)))
        # A cached prefix would need its K/V read back from the packed MXFP4 cache.
        self.assertFalse(self._decide(self._batch([1024, 1024], [0, 512])))
        # Longer than index_topk: the sparse kernel no longer sees every key.
        self.assertFalse(self._decide(self._batch([4096], [0])))
        # Over one chunk.
        self.assertFalse(self._decide(self._batch([2048] * 17, [0] * 17)))
        # SGLANG_USE_AITER=0: the MHA prepare would write a combined row.
        self.assertFalse(self._decide(self._batch([1024], [0]), aiter=False))

    def test_backend_and_pool_default_to_no_mxfp4(self):
        from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache

        self.assertIsNone(backend.DeepseekSparseAttnBackend.mxfp4_lane)
        self.assertFalse(RoutedKVCache.dsa_kv_cache_store_mxfp4)


class ActualMode(Mode):
    def is_idle(self):
        return self.name == "idle"

    def is_decode(self):
        return self.name == "decode"

    def is_mixed(self):
        return self.name == "mixed"


class Probe(model.DeepseekMLARocmForwardMixin):
    pass


def attention(dtype="mxfp4_ds_mla"):
    obj = Probe()
    obj.kv_cache_dtype = dtype
    obj.current_attention_backend = "dsa"
    obj.rotary_emb = NS(
        is_neox_style=False,
        cos_cache=torch.zeros((1, 32)),
        sin_cache=torch.zeros((1, 32)),
    )
    obj.num_local_heads = 32
    obj.kv_lora_rank = 512
    obj.dcp_size = 1
    obj.w_kc = torch.empty((1,), dtype=torch.float8_e4m3fn)
    obj.use_deep_gemm_bmm = False
    obj._fuse_rope_for_trtllm_mla = lambda _: False
    obj.is_dcp_mla_decode_phase = lambda _: False
    obj.attn_mqa = mock.Mock(
        return_value=torch.zeros((2, 32, 512), dtype=torch.bfloat16)
    )
    obj.o_proj = lambda x: (x, None)
    obj.next_skip_topk = None
    obj.save_kv_cache = True
    return obj


class TestModelBridge(CustomTestCase):
    def test_mxfp4_pool_bypasses_generic_fused_writers(self):
        with (
            mock.patch.object(model, "_use_aiter_gfx95", True),
            mock.patch.object(
                model,
                "get_exec",
                return_value=NS(
                    kernel=NS(dsa_decode_backend="triton", dsa_prefill_backend="triton")
                ),
            ),
        ):
            self.assertFalse(attention()._skip_rope_for_dsa_tilelang_fused())
            self.assertTrue(attention("fp8_e4m3")._skip_rope_for_dsa_tilelang_fused())
            self.assertFalse(model._can_fuse_bmm_rope_cat_and_cache(attention()))
            self.assertTrue(
                model._can_fuse_bmm_rope_cat_and_cache(attention("fp8_e4m3"))
            )
        pool = NS(
            dsa_kv_cache_store_mxfp4=True,
            get_key_buffer=mock.Mock(side_effect=AssertionError("generic getter")),
        )
        q = torch.zeros((2, 32, 512), dtype=torch.bfloat16)
        with mock.patch.object(model, "get_token_to_kv_pool", return_value=pool):
            with self.assertRaises(RuntimeError):
                model._fused_rope_cat_and_cache(
                    attention("fp8_e4m3"),
                    q,
                    q,
                    q,
                    q,
                    torch.arange(2),
                    torch.arange(2),
                )
            with self.assertRaises(RuntimeError):
                model._fused_bmm_rope_cat_and_cache(
                    NS(), None, None, None, None, None, None
                )
        pool.get_key_buffer.assert_not_called()

    def test_model_core_passes_bf16_rope_and_k_to_the_backend(self):
        for name in ("decode", "verify", "draft_extend"):
            obj = attention()
            q = torch.zeros((2, 32, 512), dtype=torch.bfloat16)
            qr = torch.zeros((2, 16, 64), dtype=torch.bfloat16)
            k = torch.zeros((2, 1, 512), dtype=torch.bfloat16)
            kr = torch.zeros((2, 1, 64), dtype=torch.bfloat16)
            topk = torch.full((2, 2048), -1, dtype=torch.int32)
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.object(
                        model,
                        "_fused_rope_cat_and_cache",
                        side_effect=AssertionError("generic fused write"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        model,
                        "_fused_bmm_rope_cat_and_cache",
                        side_effect=AssertionError("generic BMM write"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        model,
                        "rocm_absorb_v_bmm",
                        return_value=torch.zeros((2, 2048), dtype=torch.bfloat16),
                    )
                )
                result = obj.forward_absorb_rocm_core(
                    q_pe=qr,
                    k_pe=kr,
                    q_nope_out=q,
                    k_nope=k,
                    forward_batch=NS(forward_mode=ActualMode(name)),
                    zero_allocator=None,
                    positions=torch.arange(2),
                    topk_indices=topk,
                    llama_4_scaling=None,
                )
            self.assertEqual(result.shape, (2, 2048))
            args = obj.attn_mqa.call_args
            self.assertIs(args.args[1], k)
            self.assertIs(args.kwargs["q_rope"], qr)
            self.assertIs(args.kwargs["k_rope"], kr)
            self.assertIs(args.kwargs["topk_indices"], topk)
            self.assertTrue(args.kwargs.get("save_kv_cache", True))

    def test_multistep_graph_init_allocates_independent_step_buffers(self):
        multi = UnwiredMultiStepBackend()
        multi.speculative_num_steps = 4
        multi.attn_backends = [make_backend() for _ in range(3)]
        multi.init_cuda_graph_state(2, 6)
        ptrs = [obj.mxfp4_lane.topk_out.data_ptr() for obj in multi.attn_backends]
        self.assertEqual(len(set(ptrs)), 3)
        for obj in multi.attn_backends:
            self.assertEqual(obj.mxfp4_lane.topk_out.shape, (6, 2048))
            self.assertEqual(obj.mxfp4_lane.prefill_out.shape, (6, 32, 512))


if __name__ == "__main__":
    unittest.main()
