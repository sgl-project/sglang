"""The breakable backend keeps every output leaf on the rows it was produced on."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


def _backend(runner_rows=None):
    backend = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
    backend._cuda_graph_runner = SimpleNamespace(
        cuda_graph_output_rows=lambda output: runner_rows
    )
    return backend


def _stored(backend, output, bucket):
    """What capture keeps for replay: copy into the shared buffer, then cut."""
    rows = backend._output_rows(output, bucket)
    buffer = backend._alloc_full_buffer(output, bucket)
    backend._copy_output_to_buffer(output, buffer, rows)
    return backend._slice_output(buffer, output, rows)


class TestBreakableOutputRows(CustomTestCase):
    def test_sequence_parallel_leaves_keep_their_own_rows(self):
        # A 16-token bucket on TP 8: hidden on this rank's 2 rows, the aux
        # hidden states gathered on all 16 (K3 DFLASH captures under SP).
        hidden, aux = torch.randn(2, 4), torch.randn(16, 12)
        stored_hidden, stored_aux = _stored(_backend(), (hidden, aux), 16)
        torch.testing.assert_close(stored_hidden, hidden)
        torch.testing.assert_close(stored_aux, aux)

    def test_pp_proxy_leaves_keep_their_own_rows(self):
        proxy = PPProxyTensors(
            {
                "hidden_states": torch.randn(2, 4),
                "dspark_hidden_states": torch.randn(16, 12),
            }
        )
        stored = _stored(_backend(), proxy, 16)
        for key, tensor in proxy.tensors.items():
            torch.testing.assert_close(stored.tensors[key], tensor)

    def test_rows_above_the_bucket_are_clamped(self):
        stored = _stored(_backend(), [torch.randn(20, 4), None], 16)
        self.assertEqual(stored[0].shape[0], 16)
        self.assertIsNone(stored[1])

    def test_runner_reported_rows_apply_to_every_leaf(self):
        output = (torch.randn(8, 4), torch.randn(8, 12))
        stored = _stored(_backend(runner_rows=3), output, 8)
        self.assertEqual([t.shape[0] for t in stored], [3, 3])


if __name__ == "__main__":
    unittest.main()
