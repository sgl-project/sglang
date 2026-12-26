import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
    _pad_retrieve_tree_links,
)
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
        """CuTe TMA can load H0 for an empty sequence, so its slot must stay backed."""
        from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
            CuteDSLGDNKernel,
        )
        from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import (
            CuteDSLKDAKernel,
        )

        for cls in (CuteDSLGDNKernel, CuteDSLKDAKernel):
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
                    captured["indices"], torch.tensor([1, 0, 0], dtype=torch.int32)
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

    def test_pad_retrieve_tree_links_fills_padded_rows_with_sentinel(self):
        """Eager tree-verify metadata pads short/idle link tables with -1 for padded DP rows."""
        idle_next = torch.full((0, 4), -1, dtype=torch.int64)
        idle_sib = torch.full((0, 4), -1, dtype=torch.int64)
        next_t, sib_t, parent_t = _pad_retrieve_tree_links(idle_next, idle_sib, bs=2)
        self.assertEqual(next_t.shape, (2, 4))
        self.assertEqual(sib_t.shape, (2, 4))
        self.assertEqual(parent_t.shape, (2, 4))
        self.assertTrue(bool((next_t == -1).all()))
        self.assertTrue(bool((sib_t == -1).all()))

        active_next = torch.tensor([[1, 3, -1, -1]], dtype=torch.int64)
        active_sib = torch.tensor([[-1, 2, -1, -1]], dtype=torch.int64)
        next_t, sib_t, parent_t = _pad_retrieve_tree_links(
            active_next, active_sib, bs=3
        )
        self.assertEqual(parent_t.shape, (3, 4))
        self.assertTrue(torch.equal(next_t[:1], active_next))
        self.assertTrue(torch.equal(sib_t[:1], active_sib))
        self.assertTrue(bool((next_t[1:] == -1).all()))
        self.assertTrue(bool((sib_t[1:] == -1).all()))

        # Unpadded batch reuses input tensors without extra copies.
        same_next, same_sib, same_parent = _pad_retrieve_tree_links(
            active_next, active_sib, bs=1
        )
        self.assertIs(same_next, active_next)
        self.assertIs(same_sib, active_sib)
        self.assertEqual(same_parent.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
