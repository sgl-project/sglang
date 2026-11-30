"""Unit coverage for SWAKVPool.set_kv_buffer with a pre-translated window loc.

The attention backend translates out_cache_loc once per forward and passes it
in via a ``KVWriteLoc`` (loc + its window sub-pool's ``window_locs`` entry) on
the loc_info argument; set_kv_buffer uses that entry directly for SWA layers
and asserts it is provided. The per-backend
cuda-graph buffer plumbing is covered by the backend SWA integration tests.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch

from sglang.srt.layers.attention.dots_hybrid_backend import DotsSWAMLAAttnBackend
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDotsDraftSWAOutCacheLoc(CustomTestCase):
    def test_metadata_sees_only_current_step_and_forward_batch_is_restored(self):
        backend = object.__new__(FlashAttentionBackend)
        backend.topk = 2
        backend.speculative_num_steps = 3
        backend.speculative_step_id = 1

        seen = []
        backend.init_forward_metadata_out_graph = MagicMock(
            side_effect=lambda forward_batch, in_capture=False: seen.append(
                forward_batch.out_cache_loc.clone()
            )
        )

        wrapper = object.__new__(DotsSWAMLAAttnBackend)
        wrapper.backend = backend
        wrapper._active_backend = backend
        wrapper._prefill_metadata = None

        original = torch.arange(12)
        forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=original,
            spec_info=object(),
        )

        wrapper.init_forward_metadata_out_graph(forward_batch)

        torch.testing.assert_close(seen[0], torch.tensor([1, 4, 7, 10]))
        self.assertIs(forward_batch.out_cache_loc, original)


if __name__ == "__main__":
    unittest.main()
