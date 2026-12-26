"""Fused RoPE + KV store: the attention layer skips its own store only when
RoPE wrote K/V."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import torch

from sglang.srt.layers import radix_attention
from sglang.srt.layers.attention import fused_set_kv_buffer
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
        backend.fp8_query_dtype.return_value = None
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


if __name__ == "__main__":
    unittest.main()
