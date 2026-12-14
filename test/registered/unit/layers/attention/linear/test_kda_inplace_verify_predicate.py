"""The one-token in-place verify is limited to EAGLE without elastic EP.

The KDA backend and the commit both read this predicate; if they disagree the
verify and the commit take different paths.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.attention.linear import utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _inplace(*, algo="EAGLE", elastic_ep=None, draft_token_num=1):
    exec_bag = SimpleNamespace(moe=SimpleNamespace(elastic_ep_backend=elastic_ep))
    spec_bag = SimpleNamespace(speculative_algorithm=algo)
    with (
        patch.object(utils, "get_exec", return_value=exec_bag),
        patch.object(utils, "get_spec", return_value=spec_bag),
    ):
        return utils.kda_replayssm_verify_commits_in_place(draft_token_num)


class TestKdaInplaceVerifyPredicate(CustomTestCase):
    def test_one_token_eagle_takes_inplace(self):
        self.assertTrue(_inplace())

    def test_multi_token_keeps_the_ring(self):
        self.assertFalse(_inplace(draft_token_num=3))

    def test_non_eagle_keeps_the_ring(self):
        self.assertFalse(_inplace(algo="DFLASH"))

    def test_elastic_ep_keeps_the_ring(self):
        # A rank-fault rebalance re-runs the forward; an in-place verify would
        # apply the root token twice.
        self.assertFalse(_inplace(elastic_ep="mooncake"))


if __name__ == "__main__":
    unittest.main()
