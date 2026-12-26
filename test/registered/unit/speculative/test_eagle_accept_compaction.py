"""An EAGLE tree budget below ``num_steps + 1`` still yields the accepted path.

``accept_index`` is ``num_steps + 1`` wide, but a request owns only
``num_draft_tokens`` slots, so with top-k above 1 the path can be padded past
the end of its own block.
"""

import unittest

import torch

from sglang.srt.speculative.eagle_worker_common import _compact_accept_to_front
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestEagleAcceptCompaction(CustomTestCase):
    def test_tree_budget_below_steps_plus_one(self):
        # num_steps 4 and num_draft_tokens 4: five columns, four slots per request.
        accept_index = torch.tensor(
            [[0, 1, 3, -1, -1], [4, 6, -1, -1, -1]], dtype=torch.int32
        )
        for tail in ((), (3,)):  # token ids, hidden states
            x = torch.arange(8).view(8, *([1] * len(tail))).expand(8, *tail)
            out = _compact_accept_to_front(x, accept_index, 2, num_draft_tokens=4)
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(torch.equal(out[:3], x[[0, 1, 3]]))
            self.assertTrue(torch.equal(out[4:6], x[[4, 6]]))


if __name__ == "__main__":
    unittest.main()
