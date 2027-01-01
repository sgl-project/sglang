"""Fused RoPE + KV store: the attention layer skips its own store only when
RoPE wrote K/V."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import sgl_kernel

from sglang.srt.layers import radix_attention
from sglang.srt.layers.attention import fused_set_kv_buffer
from sglang.srt.layers.rotary_embedding import base as rope_base

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_DIM = 4


class TestRadixAttentionRopeStore(CustomTestCase):
    def _forward(self, positions, can_fuse, enabled):
        rope = MagicMock(
            side_effect=lambda pos, q, k, fused_set_kv_buffer_arg=None: (q, k)
        )
        rope.can_fuse_kv_store.return_value = can_fuse
        layer = radix_attention.RadixAttention(1, _DIM, 1.0, 1, 0, rotary_emb=rope)
        backend = MagicMock()
        q = k = v = torch.zeros(2, _DIM)
        with (
            patch.object(radix_attention, "get_attn_backend", return_value=backend),
            patch.object(
                radix_attention, "padded_extend_real_tokens", return_value=None
            ),
            patch.object(
                fused_set_kv_buffer, "enable_fused_set_kv_buffer", return_value=enabled
            ),
            patch.object(
                fused_set_kv_buffer,
                "create_fused_set_kv_buffer_arg",
                return_value=sentinel.fused_arg,
            ),
        ):
            layer(q, k, v, SimpleNamespace(), positions=positions)
        save_kv_cache = backend.forward.call_args.args[5]
        rope_arg = (
            rope.call_args.kwargs.get("fused_set_kv_buffer_arg")
            if rope.called
            else None
        )
        return rope.called, rope_arg, save_kv_cache

    def test_backend_skips_its_store_only_when_rope_writes_kv(self):
        positions = torch.arange(2)
        cases = [
            ((positions, True, True), (True, sentinel.fused_arg, False)),
            ((positions, False, True), (True, None, True)),
            ((positions, True, False), (True, None, True)),
            ((None, True, True), (False, None, True)),
        ]
        for args, expected in cases:
            with self.subTest(
                can_fuse=args[1], enabled=args[2], rope=args[0] is not None
            ):
                self.assertEqual(self._forward(*args), expected)

    def test_can_fuse_kv_store_rejects_cuda_fallback_and_force_native(self):
        """Non-standard CUDA head_dim (e.g. Phi-3 head_dim=96) uses the fallback
        kernel and _force_native uses forward_native; both reject fused KV store."""
        cases = [
            # (is_cuda, is_hip, head_dim, rotary_dim, force_native, expected)
            (True, False, 128, 128, False, True),
            (True, False, 96, 96, False, False),
            (True, False, 128, 64, False, False),
            (True, False, 128, 128, True, False),
            (False, True, 128, 128, False, True),
            (False, True, 128, 128, True, False),
        ]
        for is_cuda, is_hip, head_dim, rotary_dim, force_native, expected in cases:
            with (
                self.subTest(
                    is_cuda=is_cuda,
                    is_hip=is_hip,
                    head_dim=head_dim,
                    rotary_dim=rotary_dim,
                    force_native=force_native,
                ),
                patch.object(rope_base, "_is_cuda", is_cuda),
                patch.object(rope_base, "_is_hip", is_hip),
                patch.object(rope_base, "_is_cpu", False),
                patch.object(rope_base, "_is_xpu", False),
                patch.object(rope_base, "_is_npu", False),
                patch.object(rope_base, "_is_musa", False),
                patch.object(rope_base, "_is_mps", False),
                patch.object(rope_base, "_is_mlu", False),
                patch.object(
                    rope_base.current_platform,
                    "is_out_of_tree",
                    return_value=False,
                ),
                patch.object(
                    rope_base,
                    "publish_role",
                    return_value="actor" if force_native else None,
                ),
                patch.object(
                    rope_base,
                    "get_exec",
                    return_value=SimpleNamespace(
                        deterministic=SimpleNamespace(
                            rl_on_policy_target="x" if force_native else None
                        )
                    ),
                ),
                patch.object(
                    sgl_kernel,
                    "rotary_embedding",
                    MagicMock(),
                    create=True,
                ),
                patch.object(
                    rope_base.RotaryEmbedding,
                    "_compute_cos_sin_cache",
                    lambda self: torch.zeros(128, self.rotary_dim),
                ),
            ):
                rope = rope_base.RotaryEmbedding(
                    head_dim, rotary_dim, 128, 10000, True, torch.bfloat16
                )
                self.assertEqual(rope.can_fuse_kv_store(head_dim), expected)

    def test_cuda_gate_rejects_kv_scales_while_hip_allows_them(self):
        pool = SimpleNamespace(
            dtype=torch.bfloat16,
            layer_router=SimpleNamespace(sub_pool=lambda name: None),
        )
        forward_batch = SimpleNamespace(dcp_kv_mask=None)
        scale = torch.nn.Parameter(torch.tensor(1.0))

        def _gate(is_cuda, is_hip, k_scale, v_scale):
            layer = SimpleNamespace(k_scale=k_scale, v_scale=v_scale)
            with (
                patch.object(fused_set_kv_buffer, "_is_cuda", is_cuda),
                patch.object(fused_set_kv_buffer, "_is_hip", is_hip),
                patch.object(
                    fused_set_kv_buffer,
                    "get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=False),
                ),
                patch.object(
                    fused_set_kv_buffer, "get_token_to_kv_pool", return_value=pool
                ),
                patch.object(fused_set_kv_buffer, "is_cp_active", return_value=False),
            ):
                return fused_set_kv_buffer.enable_fused_set_kv_buffer(
                    forward_batch, layer
                )

        self.assertTrue(_gate(True, False, None, None))
        self.assertFalse(_gate(True, False, scale, None))
        self.assertFalse(_gate(True, False, None, scale))
        self.assertFalse(_gate(True, False, scale, scale))
        self.assertTrue(_gate(False, True, scale, scale))

    def test_radix_attention_keeps_separate_kv_store_when_layer_has_kv_scales(self):
        """Regression: layers with KV scales (e.g. FP8 quant with bf16 KV cache)
        must skip CUDA fused RoPE+KV store before create_fused_set_kv_buffer_arg."""
        kv_buf = torch.zeros(4, 1, _DIM, dtype=torch.bfloat16)

        class _StubRope:
            def can_fuse_kv_store(self, head_dim):
                return True

            def __call__(self, pos, q, k, fused_set_kv_buffer_arg=None):
                if fused_set_kv_buffer_arg is not None:
                    loc = fused_set_kv_buffer_arg.cache_loc
                    fused_set_kv_buffer_arg.k_buffer[loc] = 7.0
                return q, k

        class _StubBackend:
            def forward(self, q, k, v, attn_layer, fb, save_kv_cache, **kw):
                if save_kv_cache:
                    kv_buf[fb.out_cache_loc] = k.to(kv_buf.dtype)
                    return torch.ones_like(q)
                return torch.full_like(q, 2.0)

        layer = radix_attention.RadixAttention(
            1, _DIM, 1.0, 1, 0, rotary_emb=_StubRope()
        )
        layer.k_scale = torch.nn.Parameter(torch.tensor(1.0))
        layer.v_scale = torch.nn.Parameter(torch.tensor(1.0))

        pool = SimpleNamespace(
            dtype=torch.bfloat16,
            layer_router=SimpleNamespace(sub_pool=lambda name: None),
        )
        kv_layers = SimpleNamespace(
            read=lambda layer_id: SimpleNamespace(
                key=lambda: kv_buf, value=lambda: kv_buf
            )
        )
        backend = _StubBackend()
        q = torch.zeros(2, _DIM, dtype=torch.bfloat16)
        k = torch.full((2, _DIM), 3.0, dtype=torch.bfloat16)
        v = torch.zeros(2, _DIM, dtype=torch.bfloat16)
        forward_batch = SimpleNamespace(out_cache_loc=torch.arange(2), dcp_kv_mask=None)
        positions = torch.arange(2)

        with (
            patch.object(radix_attention, "get_attn_backend", return_value=backend),
            patch.object(
                radix_attention, "padded_extend_real_tokens", return_value=None
            ),
            patch.object(fused_set_kv_buffer, "_is_cuda", True),
            patch.object(fused_set_kv_buffer, "_is_hip", False),
            patch.object(
                fused_set_kv_buffer,
                "get_parallel",
                return_value=SimpleNamespace(dcp_enabled=False),
            ),
            patch.object(
                fused_set_kv_buffer, "get_token_to_kv_pool", return_value=pool
            ),
            patch.object(fused_set_kv_buffer, "get_kv_layers", return_value=kv_layers),
            patch.object(fused_set_kv_buffer, "is_cp_active", return_value=False),
        ):
            out_with_scales = layer(q, k, v, forward_batch, positions=positions)
            torch.testing.assert_close(out_with_scales, torch.ones_like(q))
            torch.testing.assert_close(kv_buf[:2], k.unsqueeze(1))

            # Without scales on the same CUDA bf16 pool, the fused write engages.
            kv_buf.zero_()
            layer.k_scale = None
            layer.v_scale = None
            out_without_scales = layer(q, k, v, forward_batch, positions=positions)
            torch.testing.assert_close(out_without_scales, torch.full_like(q, 2.0))
            torch.testing.assert_close(kv_buf[:2], torch.full_like(kv_buf[:2], 7.0))


if __name__ == "__main__":
    unittest.main()
