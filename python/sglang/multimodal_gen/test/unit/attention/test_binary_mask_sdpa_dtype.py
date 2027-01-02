"""A binary mask must reach SDPA as a boolean, not as an additive float.

On torch_npu, SDPA is markedly slower given a float additive mask than a
boolean one at the same shape, while the two agree on every query row that
keeps at least one key. A regression to the float form would therefore pass
every accuracy check and every other test here, and surface only as lost
throughput.
"""

import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.layers.attention.layer import LocalAttention
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context

OPENPI_ATTENTION_MASK_VALUE = -2.3819763e38


class _DecliningImpl:
    """A backend that cannot serve the mask, so the SDPA fallback runs."""

    def forward_masked(self, q, k, v, *, blocked_mask, attn_metadata=None):
        return None


def _attention():
    attention = LocalAttention.__new__(LocalAttention)
    nn.Module.__init__(attention)
    attention.attn_impl = _DecliningImpl()
    attention.is_cross_attention = False
    attention.allow_cudnn_sdp = False
    attention.softmax_scale = 0.125
    return attention


class TestBinaryMaskSdpaDtype(unittest.TestCase):
    def _run(self, qkv, additive, *, mask_is_binary):
        seen = {}
        real = torch.nn.functional.scaled_dot_product_attention

        def capture(*args, **kwargs):
            seen["mask"] = kwargs["attn_mask"]
            return real(*args, **kwargs)

        with set_forward_context(0, None):
            with patch.object(
                torch.nn.functional, "scaled_dot_product_attention", capture
            ):
                output = _attention().forward(
                    *qkv, attn_mask=additive, mask_is_binary=mask_is_binary
                )
        return seen["mask"], output

    def test_binary_mask_arrives_as_bool_without_changing_attended_rows(self):
        torch.manual_seed(0)
        qkv = [torch.randn(1, 6, 2, 8) for _ in range(3)]
        blocked = torch.zeros(1, 1, 6, 6, dtype=torch.bool)
        blocked[:, :, :, 4:] = True
        additive = torch.where(blocked, OPENPI_ATTENTION_MASK_VALUE, 0.0)

        as_bool, from_bool = self._run(qkv, additive, mask_is_binary=True)
        as_float, from_float = self._run(qkv, additive, mask_is_binary=False)

        self.assertEqual(as_bool.dtype, torch.bool)
        self.assertTrue(torch.is_floating_point(as_float))
        self.assertEqual(as_bool.shape, blocked.shape)
        torch.testing.assert_close(from_bool, from_float)


if __name__ == "__main__":
    unittest.main()
