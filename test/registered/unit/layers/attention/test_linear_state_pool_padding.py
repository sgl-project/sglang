import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
    FlashInferGDNKernel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _kernel():
    kernel = FlashInferGDNKernel.__new__(FlashInferGDNKernel)
    kernel._prefill_needs_fp32_state = True
    kernel._aligned_input_buffers = {}
    kernel._aligned_parameter_cache = {}
    kernel._alignment_fallback_warned = False
    return kernel


def _states():
    envelope = torch.full((8, 48), 19.0)
    states = torch.as_strided(envelope, (8, 1, 4, 4), (48, 16, 4, 1))
    states[0].fill_(float("nan"))
    states[1].fill_(3)
    return states


class TestLinearStatePoolPadding(CustomTestCase):
    def test_decode_hands_flashinfer_the_pool_and_raw_indices(self):
        """Decode updates the pool in place on every architecture; FlashInfer maps padding to the sink."""
        kernel = _kernel()
        states = _states()
        indices = torch.tensor([1, -1, -1, 0], dtype=torch.int32)
        captured = {}

        def decode(**kw):
            captured.update(kw)
            return torch.full_like(kw["v"], 7), None

        kernel._decode_fn = decode
        qkv = torch.ones((1, 4, 1, 4))
        gate = torch.zeros((1, 4, 1))
        result = kernel.decode(
            qkv,
            qkv,
            qkv,
            gate,
            gate,
            A_log=torch.zeros(1, dtype=torch.bfloat16),
            dt_bias=torch.zeros(1),
            ssm_states=states,
            cache_indices=indices,
            query_start_loc=torch.arange(5, dtype=torch.int32),
        )
        self.assertIsNone(captured["state"])
        self.assertIs(captured["initial_state"], states)
        torch.testing.assert_close(captured["initial_state_indices"], indices)
        self.assertEqual(captured["A_log"].dtype, torch.float32)
        torch.testing.assert_close(states[2:], torch.full((6, 1, 4, 4), 19.0))
        torch.testing.assert_close(result, torch.full((1, 4, 1, 4), 7.0))

    def test_flashinfer_prefill_uses_the_same_sink_for_either_state_dtype(self):
        """Empty prefill lanes neither gather reserved-tail state nor scatter into it."""
        for needs_fp32_state in (True, False):
            with self.subTest(needs_fp32_state=needs_fp32_state):
                kernel = _kernel()
                kernel._prefill_needs_fp32_state = needs_fp32_state
                states = _states()
                captured = {}

                def prefill(**kw):
                    captured["initial"] = kw["initial_state"].clone()
                    kw["output_state"].copy_(kw["initial_state"] + 2)
                    return torch.zeros_like(kw["v"]), kw["output_state"]

                kernel._prefill_fn = prefill
                qkv = torch.ones((1, 1, 1, 4))
                gate = torch.zeros((1, 1, 1))
                with patch(
                    "sglang.kernels.ops.attention.fla.l2norm.gdn_prefill_qkv_prepare_fwd",
                    side_effect=lambda q, k, v: (q, k, v),
                ):
                    kernel.extend(
                        qkv,
                        qkv,
                        qkv,
                        gate,
                        gate,
                        ssm_states=states,
                        cache_indices=torch.tensor([1, -1, -1, 0], dtype=torch.int32),
                        query_start_loc=torch.tensor(
                            [0, 1, 1, 1, 1], dtype=torch.int32
                        ),
                    )
                self.assertEqual(torch.count_nonzero(captured["initial"][1:]), 0)
                torch.testing.assert_close(states[1], torch.full((1, 4, 4), 5.0))
                self.assertEqual(torch.count_nonzero(states[0]), 0)
                torch.testing.assert_close(states[2:], torch.full((6, 1, 4, 4), 19.0))

    def test_cutedsl_prefill_passes_a_backed_slot_for_empty_sequences(self):
        """KDA clamps empty slots to 0 for CuTe TMA; GDN keeps PAD_SLOT_ID (-1)
        so Sm100ChunkHKernel exits early without touching slot 0."""
        from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
            CuteDSLGDNKernel,
        )
        from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import (
            CuteDSLKDAKernel,
        )

        expected_by_cls = {
            CuteDSLGDNKernel: [1, -1, -1],
            CuteDSLKDAKernel: [1, 0, 0],
        }
        for cls, expected in expected_by_cls.items():
            with self.subTest(kernel=cls.__name__):
                kernel = cls.__new__(cls)
                kernel._l2norm_fn = lambda t: t
                kernel._prepare_meta_fn = lambda *args, **kw: (None, None)
                captured = {}

                def extend(*args, **kw):
                    captured["indices"] = kw.get(
                        "initial_state_indices", kw.get("h0_indices")
                    )
                    return torch.zeros((1, 1, 1, 4)), None

                kernel._extend_fn = extend
                qkv = torch.ones((1, 1, 1, 4))
                gate = torch.zeros((1, 1, 1))
                kernel.extend(
                    qkv,
                    qkv,
                    qkv,
                    gate,
                    gate,
                    ssm_states=_states(),
                    cache_indices=torch.tensor([1, -1, -1], dtype=torch.int32),
                    query_start_loc=torch.tensor([0, 1, 1, 1], dtype=torch.int32),
                )
                torch.testing.assert_close(
                    captured["indices"], torch.tensor(expected, dtype=torch.int32)
                )

    def test_cutedsl_gdn_extend_returns_intermediate_states_for_extra_buffer_tracking(
        self,
    ):
        """CuteDSL GDN extend returns per-chunk h when needs_track_state is set."""
        from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
            CuteDSLGDNKernel,
        )

        kernel = CuteDSLGDNKernel()
        kernel._l2norm_fn = lambda t: t
        kernel._prepare_meta_fn = lambda cu_seqlens, total_len, chunk_size=64: (
            torch.zeros((5, 2), dtype=torch.int32),
            torch.tensor([0, 2, 5], dtype=torch.int32),
        )

        # 5 chunks across 2 varlen sequences (seq0: 2 chunks, seq1: 3 chunks)
        fake_h = (
            torch.arange(5 * 1 * 4 * 4, dtype=torch.bfloat16)
            .reshape(1, 5, 1, 4, 4)
            .contiguous()
        )
        seen_kwargs = []

        def fake_extend(**kw):
            seen_kwargs.append(kw)
            out = torch.zeros((1, 10, 1, 4), dtype=torch.bfloat16)
            if kw.get("return_intermediate_states"):
                return out, kw["initial_state"], fake_h
            return out, kw["initial_state"]

        kernel._extend_fn = fake_extend
        ssm_states = torch.zeros((8, 1, 4, 4), dtype=torch.float32)
        qkv = torch.ones((1, 10, 1, 4), dtype=torch.bfloat16)
        gate = torch.zeros((1, 10, 1), dtype=torch.float32)
        cache_indices = torch.tensor([1, 2], dtype=torch.int32)
        query_start_loc = torch.tensor([0, 4, 10], dtype=torch.int32)

        # default path (no tracking): return_intermediate_states omitted, h is None
        _, _, h_none = kernel.extend(
            qkv,
            qkv,
            qkv,
            gate,
            gate,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            needs_track_state=False,
        )
        self.assertIsNone(h_none)
        self.assertNotIn("return_intermediate_states", seen_kwargs[-1])

        # extra_buffer tracking path: returns h and feeds _track_mamba_state_extend cleanly
        _, _, h = kernel.extend(
            qkv,
            qkv,
            qkv,
            gate,
            gate,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            needs_track_state=True,
        )
        self.assertTrue(seen_kwargs[-1].get("return_intermediate_states"))
        self.assertIs(h, fake_h)

        # track seq0 chunk 1 (offset 0+1=1 -> dst slot 4) and seq1 chunk 2 (offset 2+2=4 -> dst slot 5)
        metadata = SimpleNamespace(
            has_mamba_track_mask=True,
            track_ssm_h_src=torch.tensor([1, 4], dtype=torch.int64),
            track_ssm_h_dst=torch.tensor([4, 5], dtype=torch.int64),
            track_ssm_recompute_dst=None,
            track_ssm_final_src=torch.tensor([], dtype=torch.int64),
            track_ssm_final_dst=torch.tensor([], dtype=torch.int64),
        )
        MambaAttnBackendBase._track_mamba_state_extend(
            None, None, h, ssm_states, metadata
        )
        torch.testing.assert_close(ssm_states[4], fake_h[0, 1].float())
        torch.testing.assert_close(ssm_states[5], fake_h[0, 4].float())

    def test_cutedsl_gdn_extend_in_graph_tail_zero_and_kwargs(self):
        """Graph-mode CuteDSL GDN skips prepare_meta, clears only the tail, and
        only requests intermediate states h when tracking is active."""
        from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
            CuteDSLGDNKernel,
        )

        kernel = CuteDSLGDNKernel()
        kernel._l2norm_fn = lambda t: t
        kernel._prepare_meta_fn = lambda *args, **kw: (_ for _ in ()).throw(
            AssertionError("prepare_meta must not run in graph mode")
        )
        seen_kwargs = []
        fake_h = torch.ones((1, 4, 1, 4, 4), dtype=torch.bfloat16)

        def fake_extend(**kw):
            seen_kwargs.append(kw)
            out = torch.full((1, 8, 1, 4), 7.0, dtype=torch.bfloat16)
            if kw.get("return_intermediate_states"):
                return out, kw["initial_state"], fake_h
            return out, kw["initial_state"]

        kernel._extend_fn = fake_extend
        ssm_states = torch.zeros((4, 1, 4, 4), dtype=torch.float32)
        qkv = torch.ones((1, 8, 1, 4), dtype=torch.bfloat16)
        gate = torch.zeros((1, 8, 1), dtype=torch.float32)
        chunk_indices = torch.zeros((4, 2), dtype=torch.int32)
        chunk_offsets = torch.tensor([0, 1, 1, 1], dtype=torch.int32)

        for total, needs_track in ((5, False), (8, False), (0, False), (5, True)):
            with self.subTest(total=total, needs_track=needs_track):
                cu = torch.tensor([0, total, total, total], dtype=torch.int32)
                out, _, h = kernel.extend(
                    qkv,
                    qkv,
                    qkv,
                    gate,
                    gate,
                    ssm_states=ssm_states,
                    cache_indices=torch.tensor([1, -1, -1], dtype=torch.int32),
                    query_start_loc=cu,
                    chunk_indices=chunk_indices,
                    chunk_offsets=chunk_offsets,
                    needs_track_state=needs_track,
                )
                kw = seen_kwargs[-1]
                self.assertNotIn("core_attn_out", kw)
                if needs_track:
                    self.assertTrue(kw.get("return_intermediate_states"))
                    self.assertIs(h, fake_h)
                else:
                    self.assertNotIn("return_intermediate_states", kw)
                    self.assertIsNone(h)
                if total > 0:
                    torch.testing.assert_close(
                        out[:, :total],
                        torch.full((1, total, 1, 4), 7.0, dtype=out.dtype),
                    )
                if total < 8:
                    self.assertEqual(torch.count_nonzero(out[:, total:]).item(), 0)

    def test_gdn_prefill_graph_idle_dp_rank_has_zero_logical_chunks(self):
        """Idle DP ranks and trailing DP dummy rows get zero logical chunks so
        o_cutedsl never reads unwritten h/v_new."""
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
            GDNPrefillGraphMetadata,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = SimpleNamespace(
            _translate_mamba_indices=lambda x: x,
            _fold_decode_ring_before_extend=lambda forward_batch: None,
            req_to_token_pool=SimpleNamespace(
                get_mamba_indices=lambda req_pool_indices: req_pool_indices.to(
                    torch.int32
                )
            ),
            prefill_graph_metadata=None,
            forward_metadata=None,
        )
        meta = GDNPrefillGraphMetadata.allocate(
            num_tokens=128,
            max_seqs_cap=8,
            track=False,
            cache_index_dtype=torch.int32,
            device=torch.device("cpu"),
        )
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            logical_forward_mode=ForwardMode.IDLE,
            batch_size=1,
            _original_batch_size=0,
            global_num_token_non_padded_cpu=0,
            req_pool_indices=torch.tensor([0], dtype=torch.int32),
            extend_seq_lens_cpu=[128],
            extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
            mamba_track_indices=None,
            mamba_track_mask=None,
        )
        cache_indices = GDNAttnBackend._prefill_graph_cache_indices(backend, idle_batch)
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            GDNAttnBackend._fill_prefill_graph_metadata(
                backend,
                meta=meta,
                forward_batch=idle_batch,
                cache_indices=cache_indices,
            )
        self.assertEqual(meta.chunk_offsets[-1].item(), 0)
        self.assertEqual(meta.cu_seqlens[-1].item(), 0)
        self.assertEqual(meta.num_logical_tokens[0].item(), 0)
        self.assertTrue(bool((meta.cache_indices == -1).all()))

        padded_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            logical_forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            _original_batch_size=1,
            global_num_token_non_padded_cpu=32,
            req_pool_indices=torch.tensor([3, 0], dtype=torch.int32),
            extend_seq_lens_cpu=[32, 96],
            extend_prefix_lens=torch.tensor([64, 0], dtype=torch.int32),
            mamba_track_indices=None,
            mamba_track_mask=None,
        )
        cache_indices = GDNAttnBackend._prefill_graph_cache_indices(
            backend, padded_batch
        )
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            GDNAttnBackend._fill_prefill_graph_metadata(
                backend,
                meta=meta,
                forward_batch=padded_batch,
                cache_indices=cache_indices,
            )
        self.assertEqual(meta.chunk_offsets[-1].item(), 1)
        self.assertEqual(meta.cu_seqlens[-1].item(), 32)
        self.assertEqual(meta.num_logical_tokens[0].item(), 32)
        self.assertEqual(meta.cache_indices[0].item(), 3)
        self.assertTrue(bool((meta.cache_indices[1:] == -1).all()))

    def test_gdn_zero_padding_tail_bounded_window_and_idle(self):
        """Bounded post-conv clear touches at most max_rows past num_logical and
        leaves idle ranks and unreachable tail rows untouched."""
        from sglang.kernels.ops.mamba.gdn_prefill_track import gdn_zero_padding_tail
        from sglang.srt.layers.attention.linear.gdn_prefill_graph import GDN_CHUNK_SIZE

        max_rows = GDN_CHUNK_SIZE - 1
        x = torch.full((256, 8), 3.0, dtype=torch.bfloat16)
        gdn_zero_padding_tail(
            x, torch.tensor([129], dtype=torch.int32), max_rows=max_rows
        )
        self.assertTrue(bool((x[:129] == 3.0).all()))
        self.assertEqual(torch.count_nonzero(x[129 : 129 + max_rows]).item(), 0)
        self.assertTrue(bool((x[129 + max_rows :] == 3.0).all()))

        idle_x = torch.full((256, 8), 5.0, dtype=torch.bfloat16)
        gdn_zero_padding_tail(
            idle_x, torch.tensor([0], dtype=torch.int32), max_rows=max_rows
        )
        self.assertTrue(bool((idle_x == 5.0).all()))

        full_x = torch.full((256, 8), 7.0, dtype=torch.bfloat16)
        gdn_zero_padding_tail(
            full_x, torch.tensor([256], dtype=torch.int32), max_rows=max_rows
        )
        self.assertTrue(bool((full_x == 7.0).all()))

    def test_gdn_backend_lazy_cutedsl_import_and_hicache_event_capture(self):
        """gdn_backend keeps gdn_cutedsl lazy and hooks into HiCache graph events."""
        import ast
        from pathlib import Path

        from sglang.srt.layers.attention.linear import gdn_backend as gdn_backend_mod
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.model_executor.runner_backend.utils import (
            _needs_hicache_event_capture,
        )

        tree = ast.parse(Path(gdn_backend_mod.__file__).read_text())
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("gdn_cutedsl", node.module)

        class _FakeGDN(GDNAttnBackend):
            def __init__(self):
                pass

        model_runner = SimpleNamespace(
            attn_backend=SimpleNamespace(
                use_captured_forward_metadata_for_breakable_cuda_graph=True,
                linear_attn_backend=_FakeGDN(),
            )
        )
        with patch(
            "sglang.srt.model_executor.runner_backend.utils.get_memory",
            return_value=SimpleNamespace(
                enable_hierarchical_cache=True,
                enable_unified_cache_external_linker=False,
            ),
        ):
            self.assertTrue(_needs_hicache_event_capture(model_runner))
        with patch(
            "sglang.srt.model_executor.runner_backend.utils.get_memory",
            return_value=SimpleNamespace(
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=False,
            ),
        ):
            self.assertFalse(_needs_hicache_event_capture(model_runner))

        order = []
        meta = SimpleNamespace(
            track=False,
            cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
            cache_indices=torch.tensor([1], dtype=torch.int32),
            has_initial_state=torch.tensor([False]),
            conv_block_table=torch.zeros((1, 2), dtype=torch.int32),
            chunk_indices=torch.zeros((1, 2), dtype=torch.int32),
            chunk_offsets=torch.tensor([0, 1], dtype=torch.int32),
            num_logical_tokens=torch.tensor([4], dtype=torch.int32),
        )
        fake_kernel = SimpleNamespace(
            supports_cutedsl_prefill_graph=True,
            supports_track_state_snapshot=False,
        )
        fake_backend = SimpleNamespace(
            prefill_graph_metadata=meta,
            kernel_dispatcher=SimpleNamespace(
                extend_kernel=fake_kernel,
                extend=lambda **kw: (torch.zeros((1, 4, 1, 4)), None, None),
            ),
            state_layer_cache=lambda lid: (
                order.append(("cache", lid))
                or SimpleNamespace(
                    conv=[torch.zeros((2, 12, 3))],
                    temporal=torch.zeros((2, 1, 4, 4)),
                )
            ),
            _split_prefill_qkv=lambda layer, x: (
                torch.zeros((1, 4, 1, 4)),
                torch.zeros((1, 4, 1, 4)),
                torch.zeros((1, 4, 1, 4)),
            ),
            _prefill_gates=lambda layer, a, b: (
                torch.zeros((1, 4, 1)),
                torch.zeros((1, 4, 1)),
            ),
        )
        layer = SimpleNamespace(
            layer_id=7,
            conv_weights=torch.zeros((12, 4)),
            bias=None,
            activation="silu",
        )
        with (
            patch(
                "sglang.srt.model_executor.runner_backend_utils.hicache_graph_events.capture_layer_wait",
                side_effect=lambda lid: order.append(("wait", lid)),
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdn_backend.causal_conv1d_fn_triton",
                side_effect=lambda x, *args, **kw: x,
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdn_backend.gdn_zero_padding_tail"
            ) as mock_zero_tail,
        ):
            GDNAttnBackend._forward_extend_in_graph(
                fake_backend,
                layer=layer,
                mixed_qkv=torch.zeros((4, 12)),
                a=torch.zeros((4, 1)),
                b=torch.zeros((4, 1)),
            )
        self.assertEqual(order, [("wait", 7), ("cache", 7)])
        mock_zero_tail.assert_called_once()

    def test_prefill_graph_max_bs_fallback_logs_once(self):
        """Exceeding the captured linear graph max batch size logs once."""
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )

        runner = SimpleNamespace(
            _is_full_backend=False,
            _fa4_prefill=False,
            _captured_attn_metadata_max_bs=128,
            _logged_captured_attn_max_bs_fallback=False,
        )
        with self.assertLogs(
            "sglang.srt.model_executor.runner.prefill_cuda_graph_runner", level="INFO"
        ) as logs:
            self.assertFalse(
                PrefillCudaGraphRunner.can_replay_locally(
                    runner,
                    batch_size=256,
                    num_tokens=4096,
                    prefix_lens=None,
                    contains_mm_inputs=False,
                    lora_ineligible=False,
                    is_mixed=False,
                    input_embeds=None,
                    replace_embeds=None,
                    has_bidir_blocks=False,
                    is_target_verify=False,
                    capture_hidden_mode=None,
                    return_logprob=False,
                    batch_max_context_len=16,
                )
            )
            self.assertFalse(
                PrefillCudaGraphRunner.can_replay_locally(
                    runner,
                    batch_size=256,
                    num_tokens=4096,
                    prefix_lens=None,
                    contains_mm_inputs=False,
                    lora_ineligible=False,
                    is_mixed=False,
                    input_embeds=None,
                    replace_embeds=None,
                    has_bidir_blocks=False,
                    is_target_verify=False,
                    capture_hidden_mode=None,
                    return_logprob=False,
                    batch_max_context_len=16,
                )
            )
        self.assertEqual(len(logs.output), 1)
        self.assertIn("SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS", logs.output[0])


if __name__ == "__main__":
    unittest.main()
