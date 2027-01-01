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


class TestCudaFusedStoreScaleCompatibility(CustomTestCase):
    def _create_cuda_arg(self, pool_dtype, *, k_scale, v_scale):
        buffer = torch.zeros(4, _HEADS, _DIM, dtype=pool_dtype)
        layer_kv = SimpleNamespace(key=lambda: buffer, value=lambda: buffer)
        router = SimpleNamespace(read=lambda layer_id: layer_kv)
        pool = SimpleNamespace(dtype=pool_dtype, layer_router=router)
        layer = _layer(0, sliding_window_size=-1)
        layer.k_scale = k_scale
        layer.v_scale = v_scale
        loc = torch.tensor([0, 1], dtype=torch.int32)
        value = torch.zeros(2, _HEADS * _DIM, dtype=torch.bfloat16)
        with (
            patch.object(fused_set_kv_buffer, "_is_hip", False),
            patch.object(
                fused_set_kv_buffer, "get_token_to_kv_pool", return_value=pool
            ),
            patch.object(fused_set_kv_buffer, "get_kv_layers", return_value=router),
        ):
            return fused_set_kv_buffer.create_fused_set_kv_buffer_arg(
                value,
                layer,
                SimpleNamespace(out_cache_loc=loc),
            )

    def test_cuda_bf16_fused_store_allows_present_kv_scale_parameters(self):
        arg = self._create_cuda_arg(
            torch.bfloat16,
            k_scale=torch.nn.Parameter(torch.tensor(1.0), requires_grad=False),
            v_scale=torch.nn.Parameter(torch.tensor(1.0), requires_grad=False),
        )
        self.assertEqual(arg.k_buffer.shape, (4, _HEADS * _DIM))
        self.assertEqual(arg.v_buffer.shape, (4, _HEADS * _DIM))

    def test_cuda_non_bf16_fused_store_still_rejects_kv_scales(self):
        with self.assertRaisesRegex(AssertionError, "scale not supported"):
            self._create_cuda_arg(
                torch.float8_e4m3fn,
                k_scale=torch.nn.Parameter(torch.tensor(0.5), requires_grad=False),
                v_scale=torch.nn.Parameter(torch.tensor(0.25), requires_grad=False),
            )


if __name__ == "__main__":
    unittest.main()
