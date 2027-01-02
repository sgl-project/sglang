"""Non-CUDA decoder parameter-name preservation and Q8KV8 sparse prefill dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import (
    sparse_prefill_route_enabled,
)
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import sparse_prefill_kernel_num_heads
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _SparsePrefillBackend:
    """Backend state read by the sparse-prefill route helpers."""

    def __init__(self, **overrides):
        self.trtllm_attn = False
        self.is_dsv41 = True
        self.mega_attn = False
        self._prefer_sparse_prefill = True
        self.forward_metadata = SimpleNamespace(late_layer_tail=None)
        self.token_to_kv_pool = SimpleNamespace(request_window=None)
        self.dsv4_prefill_backend = "flashmla_sparse_q8"
        vars(self).update(overrides)

    def _use_sparse_prefill(self, forward_batch, *, num_qo_tokens):
        return sparse_prefill_route_enabled(
            forward_batch, num_qo_tokens=num_qo_tokens, backend=self
        )


def _kernel_num_heads(backend, *, num_tokens, heads, forward_batch):
    return sparse_prefill_kernel_num_heads(
        num_tokens,
        n_heads=64,
        n_local_heads=heads,
        attn_tp_size=64 // heads,
        is_dsv41=True,
        forward_batch=forward_batch,
        attn_backend=backend,
    )


class TestPlatformDispatch(unittest.TestCase):
    def test_q8_sparse_prefill_query_heads_follow_runtime_route(self):
        """Native Q must reach ETAP; decode, verify and CP keep their padded Q."""
        from sglang.srt.layers.attention import deepseek_v4_backend as backend_mod
        from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = _SparsePrefillBackend()
        platform = SimpleNamespace(is_sm90=True, is_sm120=False)
        with (
            patch.object(deepseek_v4, "get_platform", return_value=platform),
            patch.object(backend_mod, "get_platform", return_value=platform),
            patch.object(backend_mod, "is_cp_active", side_effect=lambda b: b.cp),
        ):
            for heads in (8, 16, 32):
                for prefill, mode, cp, expected in (
                    ("flashmla_sparse_q8", ForwardMode.EXTEND, False, heads),
                    ("auto", ForwardMode.EXTEND, False, 64),
                    ("flashmla_sparse_q8", ForwardMode.DECODE, False, 64),
                    ("flashmla_sparse_q8", ForwardMode.TARGET_VERIFY, False, 64),
                    ("flashmla_sparse_q8", ForwardMode.DRAFT_EXTEND_V2, False, 64),
                    ("flashmla_sparse_q8", ForwardMode.EXTEND, True, 64),
                ):
                    with self.subTest(heads=heads, prefill=prefill, mode=mode, cp=cp):
                        backend.dsv4_prefill_backend = prefill
                        batch = SimpleNamespace(
                            forward_mode=mode,
                            cp=cp,
                            attn_cp_metadata=InterleaveContextParallelMetadata(),
                        )
                        self.assertEqual(
                            _kernel_num_heads(
                                backend, num_tokens=1, heads=heads, forward_batch=batch
                            ),
                            expected,
                        )

    def test_q8_sparse_prefill_query_heads_follow_breakable_replay(self):
        """A breakable bucket keeps padded Q when a replay can take the paged route."""
        from sglang.srt.layers.attention import deepseek_v4_backend as backend_mod
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.model_executor.runner_utils.prefill_graph import (
            prefill_graph_scope,
        )

        backend = _SparsePrefillBackend(_prefer_sparse_prefill=False)
        platform = SimpleNamespace(is_sm90=True, is_sm120=False)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, attn_cp_metadata=None)
        # Half of the sparse bucket stays above the sparse-prefill token
        # threshold; half of the paged bucket falls below it.
        threshold = backend_mod._LARGE_INDEXER_QUERY_THRESHOLD
        paged_bucket, sparse_bucket = 2 * threshold, 2 * (threshold + 1)

        def kernel_heads(num_tokens, **scope):
            with prefill_graph_scope(full_graph=False, **scope):
                return _kernel_num_heads(
                    backend, num_tokens=num_tokens, heads=16, forward_batch=batch
                )

        with (
            patch.object(deepseek_v4, "get_platform", return_value=platform),
            patch.object(backend_mod, "get_platform", return_value=platform),
            patch.object(backend_mod, "is_cp_active", return_value=False),
        ):
            self.assertEqual(kernel_heads(paged_bucket), 16)
            with prefill_graph_scope(full_graph=True):
                self.assertEqual(kernel_heads(paged_bucket), 16)
            self.assertEqual(
                kernel_heads(paged_bucket, min_replay_num_tokens=paged_bucket // 2),
                64,
            )
            self.assertEqual(kernel_heads(paged_bucket, min_replay_num_tokens=1), 64)
            self.assertEqual(
                kernel_heads(sparse_bucket, min_replay_num_tokens=sparse_bucket // 2),
                16,
            )


class _LinkedLayer(NonCudaDecoderMixin, torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hc_pre_from_prev_sublayer = True
        self.engram = None
        self.weight = torch.nn.Parameter(torch.zeros(1))


class TestBindNext(CustomTestCase):
    def test_weight_update_keeps_parameter_names_after_linking_layers(self):
        """Weight updates need each linked layer's original parameter names."""
        layers = torch.nn.ModuleList(_LinkedLayer() for _ in range(3))
        expected_names = ["0.weight", "1.weight", "2.weight"]

        for _ in range(2):
            for index, layer in enumerate(layers):
                successor = layers[index + 1] if index + 1 < len(layers) else None
                layer.bind_next(successor)

            params = dict(layers.named_parameters())
            self.assertEqual(list(params), expected_names)
            for index, name in enumerate(expected_names):
                self.assertIs(params[name], layers[index].weight)

        self.assertIs(layers[0]._next_layer, layers[1])
        self.assertIs(layers[1]._next_layer, layers[2])
        self.assertIsNone(layers[2]._next_layer)
        layers[0].bind_next(None)
        self.assertIsNone(layers[0]._next_layer)


if __name__ == "__main__":
    unittest.main()
