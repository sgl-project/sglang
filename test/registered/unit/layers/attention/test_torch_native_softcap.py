"""Check attention logit softcapping in torch_native with a cached prefix."""

import unittest
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.torch_native_backend import (  # noqa: E402
    TorchNativeAttnBackend,
)
from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTorchNativeSoftcap(CustomTestCase):
    def test_extend_and_decode(self):
        # Cross a query block boundary, with three keys already cached.
        length, prefix = 132, 3
        rng = torch.Generator().manual_seed(42)
        q = torch.randn(length - prefix, 4, 8, generator=rng) * 4
        k = torch.randn(length, 2, 8, generator=rng) * 4
        v = torch.randn(length, 2, 8, generator=rng)
        runner = Mock(device="cpu")
        runner.req_to_token_pool.req_to_token = torch.arange(length)[None]
        cache = runner.token_to_kv_pool.layer_router.read.return_value
        cache.key.return_value = k
        cache.value.return_value = v
        backend = TorchNativeAttnBackend(runner)
        batch = Mock(
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([length]),
            extend_prefix_lens=torch.tensor([prefix]),
            extend_seq_lens=torch.tensor([length - prefix]),
            encoder_lens=None,
        )

        for window in (-1, 4):
            for cap in (0.0, 2.0):
                layer = RadixAttention(
                    num_heads=4,
                    head_dim=8,
                    scaling=0.25,
                    num_kv_heads=2,
                    layer_id=0,
                    sliding_window_size=window,
                    logit_cap=cap,
                )
                # Compare with a dense reference using explicit GQA expansion.
                keys = k.repeat_interleave(2, dim=1).transpose(0, 1)
                values = v.repeat_interleave(2, dim=1).transpose(0, 1)
                scores = (q.transpose(0, 1) @ keys.transpose(1, 2)) * layer.scaling
                if cap:
                    scores = cap * torch.tanh(scores / cap)
                distance = torch.arange(prefix, length)[:, None] - torch.arange(length)
                visible = distance >= 0
                if window >= 0:
                    visible &= distance <= window
                weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
                expected = (weights @ values).transpose(0, 1).flatten(1)

                for fn, n in (
                    (backend.forward_extend, len(q)),
                    (backend.forward_decode, 1),
                ):
                    with self.subTest(mode=fn.__name__, window=window, cap=cap):
                        out = fn(
                            q[-n:].flatten(1),
                            None,
                            None,
                            layer,
                            batch,
                            save_kv_cache=False,
                        )
                        torch.testing.assert_close(out, expected[-n:])


if __name__ == "__main__":
    unittest.main()
