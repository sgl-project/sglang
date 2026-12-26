from __future__ import annotations

import logging
import unittest
from unittest.mock import Mock

import torch

from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.runner import stats_logger as stats_logger_module
from sglang.srt.kv_canary.runner.health_checker import KernelRunCounterHealthChecker
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary import read_fence_probe
from sglang.test.kv_canary.runner_test_base import (
    CanaryManagerTestCase,
    make_config,
    make_manager,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=13, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


class TestReadFenceProbe(CustomTestCase):
    def test_cached_extension_needs_exact_counts_on_its_own_step(self):
        def stats(step, verified, written, violations=0):
            return (
                f"[canary] runner=target step={step} protected_tokens={verified + written} "
                f"verify_tokens={verified} write_tokens={written} sweep_passes=0 "
                f"violations={violations}\n"
            )

        marker = f"{read_fence_probe.MARKER} step=6 prefix=8 extend=2 rewritten=9\n"
        check = read_fence_probe.check_cached_extension
        baseline = stats(5, 10, 20)
        armed = stats(6, 26, 24)
        good = marker + baseline + armed
        self.assertTrue(check(good))
        self.assertFalse(check(baseline + armed))
        self.assertFalse(check(marker + armed))
        self.assertFalse(check(marker + baseline + stats(7, 26, 24)))
        for verified, written in (
            (0, 4),
            (8, 4),
            (16, 0),
            (16, 2),
            (1, 1),
            (17, 4),
            (16, 5),
        ):
            with (
                self.subTest(verified=verified, written=written),
                self.assertRaisesRegex(AssertionError, "Step 6 expected"),
            ):
                check(marker + baseline + stats(6, 10 + verified, 20 + written))
        for bad in (
            stats(7, 30, 30, violations=1),
            marker.replace("step=6", "step=-1"),
            marker.replace("rewritten=9", "rewritten=7"),
            marker.replace("prefix=8", "prefix=0"),
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                check(good + bad)


class TestSelfUnitManagerHealth(CanaryManagerTestCase):
    def test_kernel_run_counter_watchdog_raises_on_zero(self) -> None:
        """Verify the kernel watchdog raises when counters stop advancing."""
        manager = make_manager(device=self.device)
        manager._outer_step_counter = 1000
        manager._device_state.kernel_run_counters.zero_()
        manager._health_checker.step()
        manager._outer_step_counter = 2000
        with self.assertRaises(RuntimeError):
            manager._health_checker.step()

    def test_kernel_run_counter_watchdog_ignores_sweep_when_sweep_is_disabled(
        self,
    ) -> None:
        """Verify the watchdog ignores disabled sweep counters."""
        config = make_config(sweep_interval=0)
        manager = make_manager(device=self.device, config=config)
        manager._device_state.kernel_run_counters.zero_()
        for tag in (CanaryLaunchTag.HEAD_FULL, CanaryLaunchTag.TAIL_FULL):
            manager._device_state.kernel_run_counters[tag.value] = 1

        manager._outer_step_counter = 1000
        manager._health_checker.step()
        manager._outer_step_counter = 2000
        manager._health_checker.step()

    def test_kernel_run_counter_watchdog_expects_sweep_on_target_only(
        self,
    ) -> None:
        """The scheduler attaches the radix cache only to the target runner:
        a draft runner never sweeps, while a target whose sweep never launches
        must still fail the watchdog."""

        def check_twice(*, is_draft: bool) -> None:
            manager = make_manager(
                device=self.device,
                config=make_config(sweep_interval=100),
                is_eagle_draft_decode=is_draft,
            )
            counters = manager._device_state.kernel_run_counters
            counters.zero_()
            for step in (1000, 2000):
                for tag in (CanaryLaunchTag.HEAD_FULL, CanaryLaunchTag.TAIL_FULL):
                    counters[tag.value] += 1
                manager._outer_step_counter = step
                manager._health_checker.step()

        check_twice(is_draft=True)
        with self.assertRaisesRegex(RuntimeError, "SWEEP_FULL"):
            check_twice(is_draft=False)

    def test_periodic_stats_log_every_n_step(self) -> None:
        """Verify periodic stats are logged at the configured interval with separate verify/write counts."""
        config = make_config(stats_print_every_n_steps=5)
        manager = make_manager(device=self.device, config=config)
        manager._device_state.verify_slot_counters.fill_(3)
        manager._device_state.write_slot_counters.fill_(4)
        n_tags = len(CanaryLaunchTag)

        with self.assertLogs(stats_logger_module.logger.name, level=logging.INFO) as cm:
            for _ in range(11):
                manager._stats_logger.step()
                manager._outer_step_counter += 1
        log_text = "\n".join(cm.output)
        self.assertIn(f"protected_tokens={7 * n_tags}", log_text)
        self.assertIn(f"verify_tokens={3 * n_tags}", log_text)
        self.assertIn(f"write_tokens={4 * n_tags}", log_text)
        self.assertEqual(manager.verify_tokens, 3 * n_tags)
        self.assertEqual(manager.write_tokens, 4 * n_tags)
        self.assertTrue("step=5" in log_text or "step=10" in log_text)


class TestKernelRunCounterDeltaCheck(CustomTestCase):
    """Pure host-side regression tests for the watchdog's delta semantics."""

    def _make_checker(
        self,
        *,
        active_tags: tuple[CanaryLaunchTag, ...],
        outer_step: int,
    ) -> KernelRunCounterHealthChecker:
        config = Mock(spec=CanaryConfig)
        config.sweep_interval = 0
        num_tags = len(CanaryLaunchTag)
        device_state = Mock(spec=CanaryDeviceState)
        device_state.kernel_run_counters = torch.zeros(num_tags, dtype=torch.int64)
        return KernelRunCounterHealthChecker(
            config=config,
            is_draft_runner=False,
            device_state=device_state,
            active_tags=active_tags,
            outer_step_counter_getter=lambda: outer_step,
            d2h_stream=Mock(),
        )

    def _host_tensor(self, value: int) -> torch.Tensor:
        return torch.full((len(CanaryLaunchTag),), value, dtype=torch.int64)

    def test_first_check_raises_when_counter_never_incremented(self) -> None:
        active_tags = (CanaryLaunchTag.HEAD_FULL, CanaryLaunchTag.TAIL_FULL)
        checker = self._make_checker(active_tags=active_tags, outer_step=100)

        host_counters = torch.zeros(len(CanaryLaunchTag), dtype=torch.int64)
        with self.assertRaises(RuntimeError) as cm:
            checker._postprocess_on_host(host_counters)
        message = str(cm.exception)
        self.assertIn(CanaryLaunchTag.HEAD_FULL.name, message)
        self.assertIn(CanaryLaunchTag.TAIL_FULL.name, message)
        self.assertIn("did not increase", message)

    def test_second_check_raises_when_delta_is_zero(self) -> None:
        active_tags = (CanaryLaunchTag.HEAD_FULL,)
        checker = self._make_checker(active_tags=active_tags, outer_step=100)

        checker._postprocess_on_host(self._host_tensor(1))
        with self.assertRaises(RuntimeError) as cm:
            checker._postprocess_on_host(self._host_tensor(1))
        message = str(cm.exception)
        self.assertIn(CanaryLaunchTag.HEAD_FULL.name, message)
        self.assertIn("did not increase", message)

    def test_no_raise_when_counter_increases(self) -> None:
        active_tags = (CanaryLaunchTag.HEAD_FULL, CanaryLaunchTag.TAIL_FULL)
        checker = self._make_checker(active_tags=active_tags, outer_step=100)

        for value in (1, 5, 12, 100):
            checker._postprocess_on_host(self._host_tensor(value))


if __name__ == "__main__":
    unittest.main()
