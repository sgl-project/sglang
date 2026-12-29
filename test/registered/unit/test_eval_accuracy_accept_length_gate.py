"""Unit coverage for the speculative accept-length gate in eval_accuracy_kit.

A missing avg_spec_accept_length (zero speculative forwards: the draft never
engaged) must fail a suite that sets an accept-length threshold, instead of
silently passing GSM8K without exercising speculation.
"""

import unittest
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits import eval_accuracy_kit

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Probe:
    """Minimal TestCase stand-in: its assertions raise AssertionError, matching
    how _check_accept_length reports a failed gate (so the test can assert that
    the gate fails without failing the enclosing test)."""

    def fail(self, msg=None):
        raise AssertionError(msg)

    def assertIsNotNone(self, obj, msg=None):
        if obj is None:
            raise AssertionError(msg)

    def assertTrue(self, expr, msg=None):
        if not expr:
            raise AssertionError(msg)

    def assertGreater(self, a, b, msg=None):
        if not a > b:
            raise AssertionError(msg or f"{a!r} not greater than {b!r}")


def _server_info(internal_state):
    resp = MagicMock()
    resp.json.return_value = {"internal_states": [internal_state]}
    return resp


class TestAcceptLengthGate(unittest.TestCase):
    def _check(self, internal_state, threshold):
        with (
            patch.object(
                eval_accuracy_kit.requests,
                "get",
                return_value=_server_info(internal_state),
            ),
            patch.object(eval_accuracy_kit, "dump_metric"),
        ):
            eval_accuracy_kit._check_accept_length(
                _Probe(), "http://localhost:0", threshold
            )

    def test_missing_metric_with_threshold_fails(self):
        # Zero speculative forwards: the metric is omitted entirely.
        with self.assertRaises(AssertionError):
            self._check({}, threshold=3.8)

    def test_none_value_with_threshold_fails(self):
        with self.assertRaises(AssertionError):
            self._check({"avg_spec_accept_length": None}, threshold=3.8)

    def test_non_finite_with_threshold_fails(self):
        with self.assertRaises(AssertionError):
            self._check({"avg_spec_accept_length": float("nan")}, threshold=3.8)

    def test_unreadable_server_info_with_threshold_fails(self):
        requests = eval_accuracy_kit.requests
        with (
            patch.object(requests, "get", side_effect=requests.ConnectionError),
            self.assertRaises(AssertionError),
        ):
            eval_accuracy_kit._check_accept_length(_Probe(), "http://localhost:0", 3.8)

    def test_below_threshold_fails(self):
        with self.assertRaises(AssertionError):
            self._check({"avg_spec_accept_length": 3.0}, threshold=3.8)

    def test_present_above_threshold_passes(self):
        # A real speculative run above the bar must pass cleanly.
        self._check({"avg_spec_accept_length": 4.1}, threshold=3.8)

    def test_missing_without_threshold_is_quiet(self):
        # Suites that set no threshold keep the prior permissive behavior.
        self._check({}, threshold=None)


if __name__ == "__main__":
    unittest.main()
