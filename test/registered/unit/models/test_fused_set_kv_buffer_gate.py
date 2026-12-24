"""Fused RoPE + KV store: the attention layer skips its own store only when
RoPE wrote K/V."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import torch

from sglang.srt.layers import radix_attention
from sglang.srt.layers.attention import fused_set_kv_buffer
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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
                    rope_base.RotaryEmbedding,
                    "_compute_cos_sin_cache",
                    lambda self: torch.zeros(128, self.rotary_dim),
                ),
            ):
                rope = rope_base.RotaryEmbedding(
                    head_dim, rotary_dim, 128, 10000, True, torch.bfloat16
                )
                self.assertEqual(rope.can_fuse_kv_store(head_dim), expected)


if __name__ == "__main__":
    unittest.main()
