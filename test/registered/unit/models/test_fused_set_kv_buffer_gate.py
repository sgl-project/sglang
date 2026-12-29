"""Fused RoPE + KV store: the attention layer skips its own store only when
RoPE wrote K/V."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import torch

from sglang.srt.layers import radix_attention
from sglang.srt.layers.attention import fused_set_kv_buffer
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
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

    def test_enable_fused_set_kv_buffer_disabled_for_direct_mis_kv(self):
        pool = SimpleNamespace(
            dtype=torch.bfloat16,
            layer_router=SimpleNamespace(sub_pool=lambda _kind: None),
        )
        cases = [
            ("decode", False, SimpleNamespace(token_to_kv_pool=pool), True),
            ("wrapper_no_metadata", True, SimpleNamespace(token_to_kv_pool=pool), True),
            (
                "direct_mis_false",
                True,
                SimpleNamespace(
                    token_to_kv_pool=pool,
                    forward_metadata=SimpleNamespace(direct_mis_kv=False),
                ),
                True,
            ),
            (
                "direct_mis_true",
                True,
                SimpleNamespace(
                    token_to_kv_pool=pool,
                    forward_metadata=SimpleNamespace(direct_mis_kv=True),
                ),
                False,
            ),
        ]
        for label, is_prefill_only, backend, expected in cases:
            batch = SimpleNamespace(
                is_prefill_only=is_prefill_only,
                dcp_kv_mask=None,
            )
            with (
                self.subTest(case=label),
                forward_context(ForwardContext(attn_backend=backend)),
                patch.object(fused_set_kv_buffer, "_is_cuda", True),
                patch.object(fused_set_kv_buffer, "_is_hip", False),
                patch.object(
                    fused_set_kv_buffer,
                    "get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=False),
                ),
                patch.object(fused_set_kv_buffer, "is_cp_active", return_value=False),
            ):
                self.assertEqual(
                    fused_set_kv_buffer.enable_fused_set_kv_buffer(batch), expected
                )


if __name__ == "__main__":
    unittest.main()
