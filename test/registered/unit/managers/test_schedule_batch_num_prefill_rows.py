import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNumPrefillRows(unittest.TestCase):
    def test_counts_the_leading_extend_rows(self):
        def batch(mode, *, decoding_reqs=None, num_mixed=0):
            return SimpleNamespace(
                forward_mode=mode,
                reqs=[None] * 4,
                decoding_reqs=decoding_reqs,
                mix_running_indices_cpu=torch.zeros(num_mixed),
            )

        def rows(*args, **kwargs):
            return ScheduleBatch.num_prefill_rows(batch(*args, **kwargs))

        self.assertEqual(rows(ForwardMode.EXTEND), 4)
        # The trailing rows of a mixed batch decode.
        self.assertEqual(rows(ForwardMode.MIXED, num_mixed=3), 1)
        self.assertEqual(rows(ForwardMode.EXTEND, decoding_reqs=[None]), 0)
        self.assertEqual(rows(ForwardMode.DECODE), 0)


if __name__ == "__main__":
    unittest.main()
