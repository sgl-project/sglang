"""GPU tests through SGLang forward_extend/forward_decode, without model weights."""

import inspect
import unittest
from unittest.mock import patch

import torch
from triton.runtime.errors import OutOfResources

from sglang.kernels.ops.attention.utlx.paged import (
    _launch_config,
    layer_unsupported_reason,
    unified_attention,
    unsupported_reason,
)
from sglang.srt.layers.attention.aiter_backend import ForwardMetadata
from sglang.srt.layers.attention.tlx_backend import TLX_PHASES, TlxAttnBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.kernels.tlx_attention import make_paged_case, paged_reference
from sglang.test.test_utils import CustomTestCase


class TensorPool:
    def __init__(self, k, v):
        self.k, self.v = k.flatten(0, 1), v.flatten(0, 1)
        self.start_layer, self.layer_num = 0, 1
        self.layer_transfer_counter = None
        self.layer_router = PlainPoolRouter(self, "full")

    def get_kv_buffer(self, layer):
        return self.k, self.v

    def get_key_buffer(self, layer):
        return self.k

    def get_value_buffer(self, layer):
        return self.v

    def set_kv_buffer(self, layer, loc, k, v, k_scale=None, v_scale=None):
        k = k if k_scale is None else k.float() / k_scale
        v = v if v_scale is None else v.float() / v_scale
        self.k[loc] = k.to(self.k.dtype)
        self.v[loc] = v.to(self.v.dtype)


class TestTlxBackend(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if (
            torch.version.hip is None
            or not torch.cuda.is_available()
            or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1250")
        ):
            raise unittest.SkipTest("requires gfx1250 and the uTLX TDM extension")

    def case(self, qlens, klens, window=-1):
        args, reference = make_paged_case(
            fp8=True, qlens=qlens, klens=klens, window=window
        )
        backend = object.__new__(TlxAttnBackend)
        backend._tlx_attention = unified_attention
        backend._tlx_parameters = frozenset(
            inspect.signature(unified_attention).parameters
        )
        backend._tlx_unsupported_reason = unsupported_reason
        backend._tlx_layer_unsupported_reason = layer_unsupported_reason
        backend._tlx_launch_config = _launch_config
        backend._tlx_fallback_reasons = set()
        backend._tlx_failed_configs = {}
        backend._tlx_dispatched = set()
        # Every phase on uTLX, so the cases below exercise the kernels.
        backend._tlx_phases = frozenset(TLX_PHASES)
        backend._tlx_routed_phases = set()
        backend.use_mla = False
        backend.use_triton_unified_attention = True
        backend._use_unified_verify = True
        backend.use_sliding_window_kv_pool = False
        backend.kv_cache_is_vectorized_5d = False
        backend.use_muse_attention_paths = False
        backend._muse_ck_block_prefill = False
        backend.muse_extend_fp8_q = False
        backend.muse_extend_gluon = False
        backend.muse_extend_fly = False
        backend._muse_extend_fp8_logged = False
        backend.dcp_world_size = 1
        backend.kv_cache_dtype = args["k"].dtype
        backend.input_dtype = args["out"].dtype
        backend.page_size = args["k"].shape[1]
        backend.device = args["q"].device
        backend.logits_soft_cap = 0.0
        backend.q_scale = torch.tensor([0.63], device="cuda")
        backend.k_scale, backend.v_scale = args["k_descale"], args["v_descale"]
        backend.token_to_kv_pool = TensorPool(args["k"], args["v"])
        backend.deterministic_prefill_max_q = None
        backend.forward_metadata = ForwardMetadata(
            kv_indptr=torch.tensor(
                [0, *torch.tensor(klens).cumsum(0).tolist()],
                device="cuda",
                dtype=torch.int32,
            ),
            kv_indices=args["block_table"],
            qo_indptr=args["cu_seqlens_q"],
            kv_last_page_len=torch.tensor(
                [n % backend.page_size or backend.page_size for n in klens],
                device="cuda",
                dtype=torch.int32,
            ),
            max_q_len=max(qlens),
            batch_max_kv_len=max(klens),
        )
        # Use real request metadata and RadixAttention objects. Only the pool
        # allocation and ModelRunner startup are replaced with small fixtures.
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=len(qlens),
            input_ids=torch.zeros(sum(qlens), device="cuda", dtype=torch.int64),
            req_pool_indices=torch.arange(len(qlens), device="cuda", dtype=torch.int64),
            seq_lens=args["seqused_k"].clone(),
            out_cache_loc=torch.zeros(sum(qlens), device="cuda", dtype=torch.int64),
            seq_lens_sum=sum(klens),
        )
        batch.seq_lens_cpu = torch.tensor(klens)
        batch.extend_seq_lens = torch.tensor(qlens, device="cuda", dtype=torch.int64)
        batch.extend_prefix_lens_cpu = [k - q for k, q in zip(klens, qlens)]
        layer = RadixAttention(
            args["q"].shape[1],
            args["q"].shape[2],
            args["softmax_scale"],
            args["k"].shape[2],
            0,
            sliding_window_size=window + 1 if window >= 0 else -1,
        )
        layer.k_scale, layer.v_scale = args["k_descale"], args["v_descale"]
        tokens = torch.arange(
            args["block_table"].shape[1] * backend.page_size, device="cuda"
        )
        backend.req_to_token = (
            args["block_table"][:, tokens // backend.page_size].long()
            * backend.page_size
            + tokens % backend.page_size
        ).contiguous()
        return backend, batch, layer, args, reference

    def assert_accuracy(self, actual, reference):
        self.assertTrue(torch.isfinite(actual).all().item())
        error = (
            (actual.reshape(reference.shape).double() - reference)
            .square()
            .mean()
            .sqrt()
        )
        self.assertLess((error / reference.square().mean().sqrt()).item(), 0.02)

    def test_prefill_and_cached_prefix(self):
        for window in (-1, 31, 2047):
            with self.subTest(window=window):
                backend, batch, layer, args, reference = self.case(
                    (17, 129), (17, 2048), window
                )
                output = backend.forward_extend(
                    args["q"], None, None, layer, batch, save_kv_cache=False
                )
                self.assert_accuracy(output, reference)
                self.assertFalse(backend._tlx_fallback_reasons)
                self.assertTrue(
                    any(key[0] == "extend" for key in backend._tlx_dispatched)
                )

    def test_dflash_verify(self):
        for window in (-1, 31, 2047):
            with self.subTest(window=window):
                backend, batch, layer, args, reference = self.case(
                    (8, 8), (71, 2051), window
                )
                batch.forward_mode = ForwardMode.TARGET_VERIFY
                batch.seq_lens -= 8
                output = backend.forward_extend(
                    args["q"], None, None, layer, batch, save_kv_cache=False
                )
                self.assert_accuracy(output, reference)
                self.assertFalse(backend._tlx_fallback_reasons)
                self.assertTrue(
                    any(key[0] == "target_verify" for key in backend._tlx_dispatched)
                )

    def test_decode_with_fp8_cache(self):
        backend, batch, layer, args, reference = self.case((1, 1), (71, 2051), 2047)
        batch.forward_mode = ForwardMode.DECODE
        output = backend.forward_decode(
            args["q"], None, None, layer, batch, save_kv_cache=False
        )
        self.assert_accuracy(output, reference)
        self.assertFalse(backend._tlx_fallback_reasons)
        self.assertTrue(any(key[0] == "decode" for key in backend._tlx_dispatched))

    def test_fp8_decode_fallback_quantizes_queries_for_aiter(self):
        backend, batch, layer, args, _ = self.case((1, 1), (71, 2051))
        batch.forward_mode = ForwardMode.DECODE
        sinks = torch.zeros(args["q"].shape[1], device="cuda", dtype=torch.float32)
        expected_q, expected_descale = backend._quantize_q_fp8(args["q"])

        with patch(
            "sglang.srt.layers.attention.aiter_backend.unified_attention"
        ) as aiter_attention:
            backend.forward_decode(
                args["q"], None, None, layer, batch, save_kv_cache=False, sinks=sinks
            )

        aiter_attention.assert_called_once()
        kwargs = aiter_attention.call_args.kwargs
        self.assertIs(kwargs["sinks"], sinks)
        self.assertEqual(kwargs["q"].dtype, expected_q.dtype)
        self.assertIs(kwargs["q_descale"], expected_descale)
        torch.testing.assert_close(
            kwargs["q"].view(torch.uint8), expected_q.view(torch.uint8)
        )
        self.assertTrue(backend._tlx_fallback_reasons)

    def test_fp8_prefill_q_stays_unquantized_on_utlx(self):
        backend, batch, layer, args, reference = self.case((17, 129), (17, 2048))
        backend._fp8_prefill_q_enabled = True
        with patch.object(
            backend, "_quantize_q_fp8", wraps=backend._quantize_q_fp8
        ) as quantize:
            output = backend.forward_extend(
                args["q"], None, None, layer, batch, save_kv_cache=False
            )
        quantize.assert_not_called()
        self.assert_accuracy(output, reference)
        self.assertFalse(backend._tlx_fallback_reasons)
        self.assertTrue(any(key[0] == "extend" for key in backend._tlx_dispatched))

    def test_fp8_prefill_q_routed_to_aiter_is_quantized(self):
        backend, batch, layer, args, _ = self.case((17, 129), (17, 2048))
        backend._fp8_prefill_q_enabled = True
        backend._tlx_phases = frozenset({"decode"})
        expected_q, expected_descale = backend._quantize_q_fp8(args["q"])

        with patch(
            "sglang.srt.layers.attention.aiter_backend.unified_attention"
        ) as aiter_attention:
            backend.forward_extend(
                args["q"], None, None, layer, batch, save_kv_cache=False
            )

        aiter_attention.assert_called_once()
        kwargs = aiter_attention.call_args.kwargs
        self.assertIs(kwargs["q_descale"], expected_descale)
        torch.testing.assert_close(
            kwargs["q"].view(torch.uint8), expected_q.view(torch.uint8)
        )
        self.assertFalse(backend._tlx_dispatched)

    def test_verify_graph_replay_updates_lengths_and_pages(self):
        backend, batch, layer, args, _ = self.case((8, 8), (71, 2051), 31)
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.seq_lens -= 8
        backend.forward_extend(args["q"], None, None, layer, batch, save_kv_cache=False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = backend.forward_extend(
                args["q"], None, None, layer, batch, save_kv_cache=False
            )
        batch.seq_lens.copy_(torch.tensor((31 - 8, 1025 - 8), device="cuda"))
        args["block_table"][0, :2] = args["block_table"][0, :2].flip(0)
        expected = paged_reference(args, (8, 8), (31, 1025))
        for _ in range(30):
            graph.replay()
            self.assert_accuracy(output, expected)

    def test_prefill_writes_calibrated_cache(self):
        qlens, klens = (17, 9), (31, 79)
        backend, batch, layer, args, _ = self.case(qlens, klens)
        locations = torch.cat(
            [
                backend.req_to_token[i, k - q : k]
                for i, (q, k) in enumerate(zip(qlens, klens))
            ]
        )
        batch.out_cache_loc = locations
        incoming_k = torch.randn(
            (sum(qlens), 2, 64), device="cuda", dtype=torch.bfloat16
        )
        incoming_v = torch.randn_like(incoming_k)
        expected_k, expected_v = args["k"].float(), args["v"].float()
        expected_k.flatten(0, 1)[locations] = (
            (incoming_k.float() / args["k_descale"]).to(torch.float8_e4m3fn).float()
        )
        expected_v.flatten(0, 1)[locations] = (
            (incoming_v.float() / args["v_descale"]).to(torch.float8_e4m3fn).float()
        )
        reference = paged_reference(
            args | {"k": expected_k, "v": expected_v}, qlens, klens
        )
        output = backend.forward_extend(
            args["q"], incoming_k, incoming_v, layer, batch, save_kv_cache=True
        )
        self.assert_accuracy(output, reference)
        torch.testing.assert_close(args["k"].float(), expected_k, rtol=0, atol=0)
        torch.testing.assert_close(args["v"].float(), expected_v, rtol=0, atol=0)

    def test_softcap_falls_back_with_correct_output(self):
        from aiter.ops.triton.attention.unified_attention import (
            unified_attention as aiter_attention,
        )

        backend, _, _, args, _ = self.case((3, 3), (31, 79))
        args["softcap"] = 10.0
        args["q_descale"] = None
        expected = torch.empty_like(args["out"])
        aiter_attention(**(args | {"out": expected, "q_descale": None}))
        backend._run_unified_attention(forward_mode=ForwardMode.EXTEND, **args)
        torch.testing.assert_close(args["out"], expected)
        self.assertTrue(backend._tlx_fallback_reasons)

    def test_phase_classification(self):
        for mode, max_seqlen_q, window_left, phase in (
            (ForwardMode.DECODE, 1, -1, "decode"),
            (ForwardMode.TARGET_VERIFY, 8, 2046, "decode"),
            (ForwardMode.EXTEND, 8, -1, "prefill_short"),
            (ForwardMode.EXTEND, 1023, -1, "prefill_short"),
            (ForwardMode.EXTEND, 1024, -1, "prefill_long"),
            (ForwardMode.EXTEND, 4096, 2046, "prefill_window"),
        ):
            with self.subTest(mode=mode, max_seqlen_q=max_seqlen_q):
                self.assertEqual(
                    TlxAttnBackend._phase(mode, max_seqlen_q, window_left),
                    phase,
                )

    def test_routed_phase_runs_aiter(self):
        from aiter.ops.triton.attention.unified_attention import (
            unified_attention as aiter_attention,
        )

        backend, _, _, args, _ = self.case((17, 129), (17, 2063))
        backend._tlx_phases = frozenset({"decode"})
        args["softcap"] = 0.0
        args["q_descale"] = None
        expected = torch.empty_like(args["out"])
        aiter_attention(**(args | {"out": expected}))
        backend._run_unified_attention(forward_mode=ForwardMode.EXTEND, **args)
        torch.testing.assert_close(args["out"], expected)
        self.assertEqual(backend._tlx_routed_phases, {"prefill_short"})
        self.assertFalse(backend._tlx_dispatched)

    def test_override_keeps_aiter_kernels_for_unsupported_layers(self):
        backend, _, _, _, _ = self.case((1, 1), (71, 2051))
        backend._tlx_phases = frozenset({"decode"})
        sinks = torch.zeros(16, device="cuda", dtype=torch.float32)
        muse_layer = dict(
            num_heads=16, head_dim=64, scaling=0.125, num_kv_heads=2, layer_id=0
        )
        for name, layer_args, layer_sinks, expected in (
            ("supported", {}, None, True),
            ("sinks", {}, sinks, False),
            ("softcap", {"logit_cap": 30.0}, None, False),
            ("head_dim", {"head_dim": 256}, None, False),
            ("gqa_ratio", {"num_kv_heads": 3}, None, False),
        ):
            with self.subTest(name=name):
                layer = RadixAttention(**(muse_layer | layer_args))
                self.assertIs(
                    backend._prefer_unified_attention_override(
                        ForwardMode.TARGET_VERIFY, 8, -1, layer, layer_sinks
                    ),
                    expected,
                )
        layer = RadixAttention(16, 64, 0.125, 2, 0)
        self.assertFalse(
            backend._prefer_unified_attention_override(
                ForwardMode.EXTEND, 128, -1, layer, None
            )
        )

    def test_build_failure_falls_back_once_per_config(self):
        from aiter.ops.triton.attention.unified_attention import (
            unified_attention as aiter_attention,
        )

        backend, _, _, args, _ = self.case((17, 129), (17, 2063))
        args["softcap"] = 0.0
        args["q_descale"] = None
        expected = torch.empty_like(args["out"])
        aiter_attention(**(args | {"out": expected}))
        failing = patch.object(
            backend,
            "_tlx_attention",
            side_effect=OutOfResources(2**20, 2**18, "shared memory"),
        )
        with failing as tlx_attention:
            for _ in range(2):
                args["out"].zero_()
                backend._run_unified_attention(forward_mode=ForwardMode.EXTEND, **args)
                torch.testing.assert_close(args["out"], expected)
        tlx_attention.assert_called_once()
        self.assertEqual(len(backend._tlx_failed_configs), 1)
        self.assertTrue(
            any("cannot build" in reason for reason in backend._tlx_fallback_reasons)
        )
        self.assertFalse(backend._tlx_dispatched)

    def test_build_failure_keeps_other_layouts_on_utlx(self):
        from aiter.ops.triton.attention.unified_attention import (
            unified_attention as aiter_attention,
        )

        backend, _, _, args, _ = self.case((17, 129), (17, 2063))
        args["softcap"] = 0.0
        args["q_descale"] = None
        q = args["q"]
        # Q as a slice of a fused QKV projection: same shape, token stride 1280, not 1024.
        fused = torch.zeros(
            (q.shape[0], (q.shape[1] + 2 * args["k"].shape[2]) * q.shape[2]),
            device="cuda",
            dtype=q.dtype,
        )
        strided = fused[:, : q.shape[1] * q.shape[2]].view(q.shape)
        strided.copy_(q)
        self.assertNotEqual(strided.stride(0), q.stride(0))
        expected = torch.empty_like(args["out"])
        aiter_attention(**(args | {"out": expected}))
        build = backend._tlx_attention

        def fails_for_strided_q(**kwargs):
            if not kwargs["q"].is_contiguous():
                raise OutOfResources(2**20, 2**18, "shared memory")
            return build(**kwargs)

        with patch.object(
            backend, "_tlx_attention", side_effect=fails_for_strided_q
        ) as tlx_attention:
            for _ in range(2):
                args["out"].zero_()
                backend._run_unified_attention(
                    forward_mode=ForwardMode.EXTEND, **(args | {"q": strided})
                )
                torch.testing.assert_close(args["out"], expected)
            self.assertEqual(tlx_attention.call_count, 1)
            self.assertFalse(backend._tlx_dispatched)
            args["out"].zero_()
            backend._run_unified_attention(forward_mode=ForwardMode.EXTEND, **args)
            self.assertEqual(tlx_attention.call_count, 2)
        self.assertEqual(len(backend._tlx_failed_configs), 1)
        self.assertTrue(backend._tlx_dispatched)
        self.assertTrue(torch.isfinite(args["out"]).all().item())
        self.assertTrue(args["out"].abs().sum().item() > 0)


if __name__ == "__main__":
    unittest.main()
