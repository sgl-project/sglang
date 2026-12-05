import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.utils import compute_num_reserved_tokens
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _override_spec(**kwargs):
    defaults = {
        "speculative_algorithm": None,
        "speculative_eagle_topk": None,
        "speculative_num_steps": None,
        "speculative_num_draft_tokens": None,
        "max_speculative_num_draft_tokens": None,
    }
    defaults.update(kwargs)
    spec = SimpleNamespace(**defaults)
    return (
        patch("sglang.srt.managers.utils.get_spec", return_value=spec),
        patch("sglang.srt.runtime_context.get_spec", return_value=spec),
    )


class TestComputeNumReservedTokens(CustomTestCase):
    def test_non_eagle_returns_zero(self):
        p1, p2 = _override_spec(speculative_algorithm=None)
        with p1, p2:
            self.assertEqual(compute_num_reserved_tokens(), 0)

    def test_eagle_with_unset_draft_tokens_does_not_crash(self):
        p1, p2 = _override_spec(
            speculative_algorithm="NEXTN",
            speculative_eagle_topk=0,
            speculative_num_steps=1,
            speculative_num_draft_tokens=None,
            max_speculative_num_draft_tokens=None,
        )
        with p1, p2:
            self.assertEqual(compute_num_reserved_tokens(), 0)

    def test_eagle_uses_topk_times_steps_when_draft_tokens_unset(self):
        p1, p2 = _override_spec(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=2,
            speculative_num_steps=3,
            speculative_num_draft_tokens=None,
            max_speculative_num_draft_tokens=None,
        )
        with p1, p2:
            self.assertEqual(compute_num_reserved_tokens(), 6)

    def test_eagle_handles_none_topk_or_steps(self):
        p1, p2 = _override_spec(
            speculative_algorithm="EAGLE3",
            speculative_eagle_topk=None,
            speculative_num_steps=None,
            speculative_num_draft_tokens=4,
            max_speculative_num_draft_tokens=None,
        )
        with p1, p2:
            self.assertEqual(compute_num_reserved_tokens(), 4)

    def test_eagle_uses_max_draft_tokens_when_larger(self):
        p1, p2 = _override_spec(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=2,
            speculative_num_steps=2,
            speculative_num_draft_tokens=6,
            max_speculative_num_draft_tokens=8,
        )
        with p1, p2:
            self.assertEqual(compute_num_reserved_tokens(), 8)


if __name__ == "__main__":
    unittest.main()
