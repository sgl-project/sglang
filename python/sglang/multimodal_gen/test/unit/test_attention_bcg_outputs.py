"""DiT attention break points write their outputs into buffers allocated
before the break, so a replay refreshes the tensors the next captured segment
reads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.layers.attention import layer
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)


class _CountingImpl:
    def __init__(self):
        self.calls = 0

    def preprocess_qkv(self, qkv, _attn_metadata):
        return qkv

    def postprocess_output(self, output, _attn_metadata):
        return output

    def forward(self, q, k, v, attn_metadata=None):
        self.calls += 1
        return torch.full_like(q, float(self.calls))


def _attention(cls):
    attention = cls.__new__(cls)
    nn.Module.__init__(attention)
    attention.attn_impl = _CountingImpl()
    attention.backend = AttentionBackendEnum.FA
    attention.is_cross_attention = False
    attention.sp_attention_mode = "ulysses"
    attention.sp_attention_mode_is_auto = False
    return attention


class TestAttentionBCGOutputs(unittest.TestCase):
    def _capture_and_replay(self, attention, *args, **kwargs):
        graph = bcg.BreakableCUDAGraph()
        capture = SimpleNamespace(
            end_current_segment=lambda: None,
            begin_next_segment=lambda: None,
            register_eager_call=graph._break_fns.append,
            retain_for_replay=lambda value: value,
        )
        with (
            patch.object(layer, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(
                layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch.object(layer, "get_sp_parallel_rank", return_value=0),
            patch.object(layer, "get_sp_world_size", return_value=1),
            patch.object(
                layer, "sequence_model_parallel_all_to_all_4D", lambda x, **_: x
            ),
            patch.object(layer, "sequence_model_parallel_all_gather", lambda x, **_: x),
        ):
            with bcg.use_breakable_capture_recorder(capture):
                captured = attention(*args, **kwargs)
            self.assertEqual(len(graph._break_fns), 1)
            self.assertIsNone(graph._break_fns[0]())
        return captured

    def test_flux_cudnn_capture_follows_the_dynamic_backend(self):
        q = torch.zeros(1, 32, 2, 128, dtype=torch.bfloat16)
        attention = _attention(layer.USPAttention)
        attention.capture_cudnn_attention = True
        attention.backend = AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
        with (
            patch.object(layer, "get_request_skip_softmax_params", return_value=None),
            patch.object(layer, "get_forward_context") as context,
            patch.object(attention.attn_impl, "_use_cudnn_sdpa", create=True) as use,
        ):
            context.return_value.attn_metadata = None
            use.return_value = False
            self.assertFalse(layer._captures_cudnn_attention(attention, (q, q, q), {}))
            use.return_value = True
            self.assertTrue(layer._captures_cudnn_attention(attention, (q, q, q), {}))
            self.assertFalse(
                layer._captures_cudnn_attention(attention, (q, q, q), {"attn_mask": q})
            )
            attention.backend = AttentionBackendEnum.FA
            self.assertFalse(layer._captures_cudnn_attention(attention, (q, q, q), {}))

    def test_local_attention_replays_into_captured_output(self):
        q = torch.zeros(1, 4, 2, 3)
        output = self._capture_and_replay(_attention(layer.LocalAttention), q, q, q)
        self.assertTrue(torch.all(output == 1))

    def test_ulysses_attention_replays_into_captured_tuple(self):
        q = torch.zeros(1, 4, 2, 3)
        replicated_q = torch.zeros(1, 2, 2, 3)
        attention = _attention(layer.UlyssesAttention)
        output, replicated_output = self._capture_and_replay(attention, q, q, q)
        self.assertTrue(torch.all(output == 1))
        self.assertIsNone(replicated_output)

        output, replicated_output = self._capture_and_replay(
            attention,
            q,
            q,
            q,
            replicated_q=replicated_q,
            replicated_k=replicated_q,
            replicated_v=replicated_q,
        )
        self.assertEqual(output.shape, q.shape)
        self.assertEqual(replicated_output.shape, replicated_q.shape)
        self.assertTrue(torch.all(output == 2))
        self.assertTrue(torch.all(replicated_output == 2))


if __name__ == "__main__":
    unittest.main()
