import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_req():
    return types.SimpleNamespace(
        decode_batch_idx=0,
        kv=types.SimpleNamespace(kv_committed_len=3, kv_allocated_len=3),
        beam_group=None,
    )


def _make_decode_batch():
    batch = ScheduleBatch(reqs=[_make_req(), _make_req()])
    batch.device = "cpu"
    batch.model_config = types.SimpleNamespace(is_encoder_decoder=False)
    batch.spec_algorithm = types.SimpleNamespace(is_none=lambda: True)
    batch.hisparse_coordinator = None
    batch.seq_lens = torch.tensor([3, 5], dtype=torch.int64)
    batch.seq_lens_cpu = torch.tensor([3, 5], dtype=torch.int64)
    batch.orig_seq_lens = torch.tensor([3, 5], dtype=torch.int32)
    return batch


class TestPrepareForDecodeSeqLensOwnership(unittest.TestCase):
    def test_decode_seq_lens_bump_is_out_of_place(self):
        """Each prepare_for_decode call rebinds seq-lens tensors to new +1 objects without mutating the old ones."""
        batch = _make_decode_batch()

        # The mamba-extra-buffer predicate reads the published bags, so the
        # fixture publishes a config with the strategy off.
        override = get_context().override_server_args(
            mamba_radix_cache_strategy="no_buffer"
        )
        override.install()
        self.addCleanup(override.restore)
        with patch(
            "sglang.srt.managers.schedule_batch.alloc_for_decode",
            return_value=torch.tensor([6, 7], dtype=torch.int64),
        ):
            for step in range(1, 3):
                prev_seq_lens = batch.seq_lens
                prev_seq_lens_cpu = batch.seq_lens_cpu
                prev_orig_seq_lens = batch.orig_seq_lens
                prev_values = (
                    prev_seq_lens.clone(),
                    prev_seq_lens_cpu.clone(),
                    prev_orig_seq_lens.clone(),
                )

                batch.prepare_for_decode()

                self.assertIsNot(batch.seq_lens, prev_seq_lens)
                self.assertIsNot(batch.seq_lens_cpu, prev_seq_lens_cpu)
                self.assertIsNot(batch.orig_seq_lens, prev_orig_seq_lens)
                expected = torch.tensor([3 + step, 5 + step], dtype=torch.int64)
                self.assertTrue(torch.equal(batch.seq_lens, expected))
                self.assertTrue(torch.equal(batch.seq_lens_cpu, expected))
                self.assertTrue(
                    torch.equal(batch.orig_seq_lens, expected.to(torch.int32))
                )
                self.assertTrue(torch.equal(prev_seq_lens, prev_values[0]))
                self.assertTrue(torch.equal(prev_seq_lens_cpu, prev_values[1]))
                self.assertTrue(torch.equal(prev_orig_seq_lens, prev_values[2]))


class TestPrepareForDecodeAdoptsAllocatorSeqLens(unittest.TestCase):
    def test_published_seq_lens_next_is_adopted_once_per_step(self):
        """A published seq_lens_next becomes the next seq_lens exactly once, leaving
        the tensor an in-flight forward still holds unchanged."""
        batch = _make_decode_batch()

        override = get_context().override_server_args(
            mamba_radix_cache_strategy="no_buffer"
        )
        override.install()
        self.addCleanup(override.restore)

        def alloc_and_publish(batch, token_per_req):
            # What the paged branch of alloc_for_decode hands over: the tensor it
            # had to build to size its own allocation.
            batch.seq_lens_next = batch.seq_lens + token_per_req
            return torch.tensor([6, 7], dtype=torch.int64)

        with patch(
            "sglang.srt.managers.schedule_batch.alloc_for_decode",
            side_effect=alloc_and_publish,
        ):
            held = []
            for step in range(1, 3):
                prev_seq_lens = batch.seq_lens
                prev_values = prev_seq_lens.clone()

                batch.prepare_for_decode()

                # Cleared on consumption, so the next step cannot re-adopt a
                # length that has already been applied.
                self.assertIsNone(batch.seq_lens_next)
                self.assertIsNot(batch.seq_lens, prev_seq_lens)
                self.assertTrue(torch.equal(prev_seq_lens, prev_values))

                expected = torch.tensor([3 + step, 5 + step], dtype=torch.int64)
                self.assertTrue(torch.equal(batch.seq_lens, expected))
                self.assertTrue(torch.equal(batch.seq_lens_cpu, expected))
                held.append((batch.seq_lens, expected))

            # Every adopted tensor is still what it was when the step published it.
            for tensor, expected in held:
                self.assertTrue(torch.equal(tensor, expected))


if __name__ == "__main__":
    unittest.main()
