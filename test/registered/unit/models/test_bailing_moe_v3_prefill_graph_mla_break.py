"""Bailing MLA layers under a breakable prefill CUDA graph on trtllm_mla.

The MLA layer runs as one eager break that must dispatch exactly like an eager
forward: on the live rows only, with M-RoPE positions sliced on the token axis,
without the BCG flag, and without trtllm_mla's FlashInfer fallback.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    enable_breakable_cuda_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.models import bailing_moe_v3
from sglang.srt.models.bailing_moe_v3 import BailingMoELinearDecoderLayer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_HIDDEN = 4
_PADDED_ROWS = 8


class _TrtllmMlaBackend:
    """Stands in for TRTLLMMLABackend; the model only reads these two fields."""

    def __init__(self, *, disable_chunked_prefix_cache=False):
        self.disable_chunked_prefix_cache = disable_chunked_prefix_cache
        self.forward_prefill_metadata = SimpleNamespace(
            fallback_to_flashinfer_impl=True
        )


class _AttnTpContext:
    def __init__(self, input_scattered=False):
        self.input_scattered = input_scattered
        self.attn_inputs = None

    def set_attn_inputs(self, attn_inputs):
        self.attn_inputs = attn_inputs


class _RecordingMLA:
    def __init__(self, tp_context):
        self.tp_context = tp_context
        self.calls = []

    def prepare_qkv_latent(self, hidden_states, forward_batch):
        return hidden_states

    def __call__(self, *, positions, hidden_states, forward_batch, zero_allocator):
        self.calls.append(
            {
                "in_bcg": is_in_breakable_cuda_graph(),
                "positions": positions.clone(),
                "rows": hidden_states.shape[0],
                "registered_rows": self.tp_context.attn_inputs.hidden_states_local.shape[
                    0
                ],
                "cache_rows": forward_batch.out_cache_loc.shape[0],
            }
        )
        return hidden_states * 2


class TestBailingMlaPrefillGraphBreak(CustomTestCase):
    def _patch(self, stack, *, backend, tp_context, forward_batch=None):
        attn_backend = SimpleNamespace(resolve=lambda forward_mode: backend)
        stack.enter_context(
            patch.object(bailing_moe_v3, "TRTLLMMLABackend", _TrtllmMlaBackend)
        )
        stack.enter_context(
            patch.object(bailing_moe_v3, "get_attn_backend", lambda: attn_backend)
        )
        stack.enter_context(
            patch.object(bailing_moe_v3, "get_attn_tp_context", lambda: tp_context)
        )
        if forward_batch is not None:
            stack.enter_context(
                patch.object(bailing_moe_v3, "get_forward_batch", lambda: forward_batch)
            )

    def test_break_runs_live_rows_on_the_eager_dispatch(self):
        hidden_states = torch.arange(
            _PADDED_ROWS * _HIDDEN, dtype=torch.float32
        ).reshape(_PADDED_ROWS, _HIDDEN)
        cases = {
            "rope": torch.arange(_PADDED_ROWS),
            "mrope": torch.arange(3 * _PADDED_ROWS).reshape(3, _PADDED_ROWS),
        }
        for name, positions in cases.items():
            for num_real in (5, 0):
                with self.subTest(positions=name, num_real=num_real), ExitStack() as s:
                    backend = _TrtllmMlaBackend()
                    tp_context = _AttnTpContext()
                    layer = SimpleNamespace(attention=_RecordingMLA(tp_context))
                    forward_batch = SimpleNamespace(
                        global_num_token_non_padded_cpu=num_real,
                        forward_mode=ForwardMode.EXTEND,
                        out_cache_loc=torch.arange(_PADDED_ROWS),
                        positions=torch.arange(_PADDED_ROWS),
                    )
                    self._patch(
                        s,
                        backend=backend,
                        tp_context=tp_context,
                        forward_batch=forward_batch,
                    )
                    output = torch.full_like(hidden_states, float("nan"))
                    with enable_breakable_cuda_graph():
                        BailingMoELinearDecoderLayer._eager_mla_attention(
                            layer, hidden_states, positions, output
                        )
                        self.assertTrue(is_in_breakable_cuda_graph())

                    expected = torch.zeros_like(hidden_states)
                    expected[:num_real] = hidden_states[:num_real] * 2
                    torch.testing.assert_close(output, expected)
                    self.assertEqual(forward_batch.out_cache_loc.shape[0], _PADDED_ROWS)
                    if num_real == 0:
                        self.assertEqual(layer.attention.calls, [])
                        continue
                    (call,) = layer.attention.calls
                    self.assertFalse(call["in_bcg"])
                    torch.testing.assert_close(
                        call["positions"], positions[..., :num_real]
                    )
                    self.assertEqual(call["rows"], num_real)
                    self.assertEqual(call["registered_rows"], num_real)
                    self.assertEqual(call["cache_rows"], num_real)
                    self.assertFalse(
                        backend.forward_prefill_metadata.fallback_to_flashinfer_impl
                    )

    def test_break_only_replaces_trtllm_mla_chunked_prefix_prefill(self):
        flashinfer_like = SimpleNamespace(disable_chunked_prefix_cache=False)
        cases = [
            ("trtllm_mla chunked prefix", _TrtllmMlaBackend(), {}, True),
            (
                "trtllm_mla without chunked prefix cache",
                _TrtllmMlaBackend(disable_chunked_prefix_cache=True),
                {},
                False,
            ),
            ("other MLA backend", flashinfer_like, {}, False),
            ("outside BCG", _TrtllmMlaBackend(), {"in_bcg": False}, False),
            (
                "outside prefill graph",
                _TrtllmMlaBackend(),
                {"in_scope": False},
                False,
            ),
            (
                "target verify",
                _TrtllmMlaBackend(),
                {"mode": ForwardMode.TARGET_VERIFY},
                False,
            ),
            ("scattered input", _TrtllmMlaBackend(), {"scattered": True}, False),
        ]
        for name, backend, overrides, expected in cases:
            with self.subTest(name), ExitStack() as s:
                self._patch(
                    s,
                    backend=backend,
                    tp_context=_AttnTpContext(overrides.get("scattered", False)),
                )
                s.enter_context(
                    patch.object(
                        bailing_moe_v3,
                        "is_in_prefill_graph_scope",
                        lambda: overrides.get("in_scope", True),
                    )
                )
                s.enter_context(
                    patch.object(
                        bailing_moe_v3,
                        "is_in_breakable_cuda_graph",
                        lambda: overrides.get("in_bcg", True),
                    )
                )
                forward_batch = SimpleNamespace(
                    forward_mode=overrides.get("mode", ForwardMode.EXTEND)
                )
                self.assertEqual(
                    BailingMoELinearDecoderLayer._run_mla_as_prefill_graph_break(
                        forward_batch
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
