"""Tests for sglang.test.eventually."""

import asyncio
import time
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.eventually import eventually
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestEventually(CustomTestCase):
    def test_returns_value_once_check_passes(self):
        calls = []

        @eventually(timeout=5, interval=0.01)
        def check():
            calls.append(None)
            assert len(calls) >= 3
            return "done"

        self.assertEqual(check(), "done")
        self.assertEqual(len(calls), 3)

    def test_timeout_reraises_last_error_with_context(self):
        @eventually(timeout=0.2, interval=0.05)
        def never():
            assert False, "still not ready"

        start = time.monotonic()
        with self.assertRaises(AssertionError) as caught:
            never()
        self.assertLess(time.monotonic() - start, 1.0)
        message = str(caught.exception)
        self.assertIn("still not ready", message)
        self.assertIn("attempts", message)
        self.assertIsInstance(caught.exception.__cause__, AssertionError)

    def test_zero_timeout_runs_once(self):
        calls = []

        @eventually(timeout=0)
        def check():
            calls.append(None)
            raise AssertionError

        with self.assertRaises(AssertionError):
            check()
        self.assertEqual(len(calls), 1)

    def test_unlisted_exception_propagates_immediately(self):
        calls = []

        @eventually(timeout=5, interval=0.01)
        def check():
            calls.append(None)
            raise KeyError("boom")

        with self.assertRaises(KeyError):
            check()
        self.assertEqual(len(calls), 1)

    def test_custom_exceptions_are_retried(self):
        calls = []

        @eventually(timeout=5, interval=0.01, exceptions=(ConnectionError,))
        def check():
            calls.append(None)
            if len(calls) < 2:
                raise ConnectionError
            return len(calls)

        self.assertEqual(check(), 2)

    def test_async_check(self):
        calls = []

        @eventually(timeout=5, interval=0.01)
        async def check():
            calls.append(None)
            await asyncio.sleep(0)
            assert len(calls) >= 2
            return "ok"

        self.assertEqual(asyncio.run(check()), "ok")
        self.assertEqual(len(calls), 2)

    def test_rejects_negative_arguments(self):
        with self.assertRaises(ValueError):
            eventually(timeout=-1)


if __name__ == "__main__":
    unittest.main()
