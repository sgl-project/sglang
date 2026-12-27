"""
Unit tests for the prefill-only skip-KV path in the Ascend attention backend
(--prefill-only-disable-kv-cache on NPU, issue #1413).

Runs CPU-only: torch_npu and the NPU attention op are mocked, following the
same pattern as test_npu_ascend_backend.py.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch  # noqa: E402

# Loaded before the torch_npu mock below: importing transformers runs
# accelerate's find_spec("torch_npu"), which fails on a mock without __spec__.
import sglang.srt.hf_transformers  # noqa: F402

# Mock NPU-only modules before importing the source module.
for _ in (
    "triton",
    "triton.language",
    "torchvision",
    "torchvision.transforms",
    "torchvision.transforms.functional",
    "torch_npu",
    "torch_npu.contrib",
    "sgl_kernel_npu",
    "sgl_kernel_npu.attention",
    "sgl_kernel_npu.operators",
    "sgl_kernel_npu.operators.attention",
    "sglang.srt.speculative",
    "sglang.srt.speculative.decoupled_spec_io",
    "sglang.srt.speculative.spec_info",
    "sglang.srt.speculative.eagle_info",
):
    sys.modules.setdefault(_, MagicMock())

from sglang.srt.hardware_backend.npu.attention.ascend_backend import (  # noqa: E402
    AscendAttnBackend,
)

H_Q, H_KV, D_QK, D_V = 4, 2, 128, 128
SCALE = 0.125


def _make_qkv(num_token_padding, valid_tokens, lens):
    t = num_token_padding
    q = torch.randn(t, H_Q * D_QK)
    k = torch.randn(t, H_KV * D_QK)
    v = torch.randn(t, H_KV * D_V)
    fake_self = SimpleNamespace(
        fia_mask=torch.zeros(2048, 2048, dtype=torch.bool),
        forward_metadata=SimpleNamespace(extend_seq_lens_cpu_int=lens),
    )
    # mirror AscendAttnBackend._can_use_tnd
    fake_self._can_use_tnd = lambda layer_: (
        (layer_.qk_head_dim == layer_.v_head_dim and layer_.qk_head_dim in (128, 192, 256))
        or (layer_.qk_head_dim == 192 and layer_.v_head_dim == 128)
    )
    layer = SimpleNamespace(
        qk_head_dim=D_QK,
        v_head_dim=D_V,
        tp_q_head_num=H_Q,
        tp_k_head_num=H_KV,
        tp_v_head_num=H_KV,
        scaling=SCALE,
    )
    fb = SimpleNamespace(global_num_token_non_padded_cpu=valid_tokens)
    return fake_self, layer, fb, q, k, v


class TestForwardExtendNoKvCache(unittest.TestCase):
    def test_shapes_cu_seqlens_and_padding(self):
        fake_self, layer, fb, q, k, v = _make_qkv(4, 3, [2, 1])
        captured = {}

        def fake_op(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            valid = kwargs.get("actual_seq_lengths", [])[-1]
            return (
                torch.randn(valid, H_Q, D_V),
                torch.randn(valid, H_Q),
            )

        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend.fused_infer_attention_score",
            side_effect=fake_op,
            create=True,
        ) as op:
            out = AscendAttnBackend._forward_extend_no_kv_cache(
                fake_self, q, k, v, layer, fb
            )

        self.assertEqual(op.call_count, 1)
        self.assertEqual(captured["kwargs"]["input_layout"], "TND")
        self.assertEqual(captured["kwargs"]["actual_seq_lengths"], [2, 3])
        self.assertEqual(captured["kwargs"]["actual_seq_lengths_kv"], [2, 3])
        self.assertEqual(captured["kwargs"]["scale"], SCALE)
        self.assertEqual(captured["kwargs"]["num_heads"], H_Q)
        self.assertEqual(captured["kwargs"]["num_key_value_heads"], H_KV)
        # query passed compact (valid tokens only), reshaped to (T, H, D)
        self.assertEqual(tuple(captured["args"][0].shape), (3, H_Q, D_QK))
        # output re-padded to the original padded token count and flattened
        self.assertEqual(tuple(out.shape), (4, H_Q * D_V))
        self.assertTrue(torch.all(out[3:] == 0).item())
        self.assertFalse(torch.all(out[:3] == 0).item())

    def test_no_padding_passes_through(self):
        fake_self, layer, fb, q, k, v = _make_qkv(3, 3, [3])
        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend.fused_infer_attention_score",
            return_value=(torch.randn(3, H_Q, D_V), None),
            create=True,
        ):
            out = AscendAttnBackend._forward_extend_no_kv_cache(
                fake_self, q, k, v, layer, fb
            )
        self.assertEqual(tuple(out.shape), (3, H_Q * D_V))

    def test_gqa_kwargs_use_kv_head_count(self):
        fake_self, layer, fb, q, k, v = _make_qkv(2, 2, [2])
        layer.tp_k_head_num = 1
        layer.tp_v_head_num = 1
        k = torch.randn(2, 1 * D_QK)
        v = torch.randn(2, 1 * D_V)
        captured = {}

        def fake_op(*args, **kwargs):
            captured["args"] = args
            captured.update(kwargs)
            return torch.randn(2, H_Q, D_V), None

        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend.fused_infer_attention_score",
            side_effect=fake_op,
            create=True,
        ):
            AscendAttnBackend._forward_extend_no_kv_cache(fake_self, q, k, v, layer, fb)
        self.assertEqual(captured["num_key_value_heads"], 1)
        self.assertEqual(tuple(captured["args"][1].shape), (2, 1, D_QK))


    def test_rejects_unsupported_head_dim(self):
        fake_self, layer, fb, q, k, v = _make_qkv(2, 2, [2])
        layer.qk_head_dim = 64
        layer.v_head_dim = 64
        with self.assertRaisesRegex(ValueError, "TND-supported"):
            AscendAttnBackend._forward_extend_no_kv_cache(fake_self, q, k, v, layer, fb)

    def test_mask_limit_rejects_long_single_sequence(self):
        # The causal-mask capacity guard bounds the *per-sequence* length
        # (TND row budget), not the batch total: a batch over the limit with
        # every sequence under it must still pass.
        fake_self, layer, fb, q, k, v = _make_qkv(5000, 5000, [2500, 2500])
        with self.assertRaisesRegex(ValueError, "causal mask"):
            AscendAttnBackend._forward_extend_no_kv_cache(fake_self, q, k, v, layer, fb)

    def test_mask_limit_accepts_batch_of_short_sequences(self):
        # Batch total above 2048 rows but each sequence <= 2048: allowed.
        fake_self, layer, fb, q, k, v = _make_qkv(4000, 4000, [2000, 2000])
        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend.fused_infer_attention_score",
            return_value=(torch.randn(4000, H_Q, D_V), None),
            create=True,
        ):
            out = AscendAttnBackend._forward_extend_no_kv_cache(
                fake_self, q, k, v, layer, fb
            )
        self.assertEqual(tuple(out.shape), (4000, H_Q * D_V))


if __name__ == "__main__":
    unittest.main()
