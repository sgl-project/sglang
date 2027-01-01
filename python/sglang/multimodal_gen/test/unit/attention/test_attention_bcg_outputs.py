"""DiT attention break points write their outputs into buffers allocated
before the break, so a replay refreshes the tensors the next captured segment
reads."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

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

    def test_cudnn_only_capture_uses_the_selected_backend_and_dense_arguments(self):
        q = torch.zeros(1, 32, 2, 128, dtype=torch.bfloat16)
        attention = _attention(layer.USPAttention)
        attention.capture_dense_attention = "cudnn"
        native = Mock(return_value="captured")
        eager_break = Mock(return_value="break")
        with (
            patch.object(layer, "eager_on_graph", return_value=eager_break),
            patch.object(layer, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(
                layer, "get_sequence_parallel_world_size", return_value=1
            ) as sp,
            patch.object(
                layer, "get_request_skip_softmax_params", return_value=None
            ) as skip,
            patch.object(layer, "get_forward_context") as context,
            patch.object(attention.attn_impl, "_use_cudnn_sdpa", create=True) as use,
        ):
            run = layer._make_breakable_attention_forward(native)
            context.return_value.quality = "lossless"
            context.return_value.attn_metadata = None
            attention.backend = AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
            use.return_value = True
            self.assertEqual(run(attention, q=q, k=q, v=q), "captured")
            self.assertEqual(
                run(attention, q, q, q, None, num_replicated_prefix=4), "captured"
            )
            self.assertEqual(run(attention, q, q, q, None, 4), "captured")
            zimage = dict(
                num_replicated_suffix=8, skip_sequence_parallel_override=False
            )
            self.assertEqual(run(attention, q, q, q, **zimage), "captured")
            self.assertEqual(run(attention, q, q, q, attn_mask=q, **zimage), "break")
            self.assertEqual(
                run(attention, q, q, q, attn_mask_meta={}, **zimage), "break"
            )
            sp.return_value = 2
            self.assertEqual(run(attention, q, q, q, **zimage), "break")
            sp.return_value = 1
            self.assertEqual(run(attention, q, q, q, q), "break")
            self.assertEqual(run(attention, q, q, q, seq_lens=[32]), "break")
            use.return_value = False
            self.assertEqual(run(attention, q, q, q), "break")
            # DYNAMIC_CUDNN_SDPA routing to FlashInfer CuTe-DSL captures only
            # when the direct CUDA-graph-safe prebuilt cubin path is ready.
            with (
                patch.object(
                    attention.attn_impl,
                    "_use_flashinfer_cute_dsl",
                    create=True,
                    return_value=True,
                ),
                patch.object(
                    attention.attn_impl,
                    "_can_capture_flashinfer_cute_dsl",
                    create=True,
                    return_value=True,
                ) as can_fi,
            ):
                self.assertEqual(run(attention, q, q, q), "captured")
                can_fi.return_value = False
                self.assertEqual(run(attention, q, q, q), "break")
            attention.backend = AttentionBackendEnum.FLASHINFER_CUTE_DSL
            with patch.object(
                attention.attn_impl,
                "can_capture_direct",
                create=True,
                return_value=True,
            ) as can_direct:
                self.assertEqual(run(attention, q, q, q), "captured")
                can_direct.return_value = False
                self.assertEqual(run(attention, q, q, q), "break")
            attention.backend = AttentionBackendEnum.TORCH_CUDNN_SDPA
            self.assertEqual(run(attention, q, q, q), "captured")
            skip.return_value = object()
            self.assertEqual(run(attention, q, q, q), "break")
            skip.return_value = None
            attention.backend = AttentionBackendEnum.FA
            self.assertEqual(run(attention, q, q, q), "break")
            attention.backend = AttentionBackendEnum.TORCH_CUDNN_SDPA
            context.return_value.quality = "high"
            self.assertEqual(run(attention, q, q, q), "break")
            attention.capture_dense_attention = False
            sp.reset_mock()
            self.assertEqual(run(attention, q, q, q), "break")
            sp.assert_not_called()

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
