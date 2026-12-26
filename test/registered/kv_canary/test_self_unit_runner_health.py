from __future__ import annotations

import logging
import unittest
from unittest.mock import Mock, patch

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

    def test_idle_drains_last_sweep_sample_once(self) -> None:
        manager = make_manager(
            device=self.device, config=make_config(sweep_interval=100)
        )
        manager._outer_step_counter = 100
        for tag in (CanaryLaunchTag.HEAD_FULL, CanaryLaunchTag.TAIL_FULL):
            manager._device_state.kernel_run_counters[tag.value] = 1
        manager._health_checker.step()
        with self.assertRaisesRegex(RuntimeError, "SWEEP_FULL"):
            manager.drain()
        manager.drain()  # No new sample or duplicate alert.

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

    def _sample(self, checker, value):
        sample = checker._compute_on_device()
        sample["counters"] = torch.full_like(sample["counters"], value)
        return sample

    def test_first_check_raises_when_counter_never_incremented(self) -> None:
        active_tags = (CanaryLaunchTag.HEAD_FULL, CanaryLaunchTag.TAIL_FULL)
        checker = self._make_checker(active_tags=active_tags, outer_step=100)

        with self.assertRaises(RuntimeError) as cm:
            checker._postprocess_on_host(self._sample(checker, 0))
        message = str(cm.exception)
        self.assertIn(CanaryLaunchTag.HEAD_FULL.name, message)
        self.assertIn(CanaryLaunchTag.TAIL_FULL.name, message)
        self.assertIn("did not increase", message)

    def test_second_check_raises_when_delta_is_zero(self) -> None:
        active_tags = (CanaryLaunchTag.HEAD_FULL,)
        checker = self._make_checker(active_tags=active_tags, outer_step=100)

        checker._postprocess_on_host(self._sample(checker, 1))
        with self.assertRaises(RuntimeError) as cm:
            checker._postprocess_on_host(self._sample(checker, 1))
        message = str(cm.exception)
        self.assertIn(CanaryLaunchTag.HEAD_FULL.name, message)
        self.assertIn("did not increase", message)

    def test_no_raise_when_counter_increases(self) -> None:
        active_tags = (CanaryLaunchTag.HEAD_FULL, CanaryLaunchTag.TAIL_FULL)
        checker = self._make_checker(active_tags=active_tags, outer_step=100)

        for value in (1, 5, 12, 100):
            checker._postprocess_on_host(self._sample(checker, value))

    def test_sweep_watchdog_cadence_and_missed_launch(self) -> None:
        """Delayed watchdog samples must count sweeps due before the step increment."""
        from sglang.srt.kv_canary.runner import sweep as sweep_module

        def simulate(interval, attach_at, *, draft=False, omit=None):
            step = 0
            config = Mock(
                spec=CanaryConfig, sweep_interval=interval, real_kv_hash_mode=0
            )
            counters = torch.zeros(len(CanaryLaunchTag), dtype=torch.int64)
            state = Mock(
                spec=CanaryDeviceState,
                kernel_run_counters=counters,
                violation_log=Mock(),
            )
            sweep = sweep_module.SweepOrchestrator(
                config=config,
                device_state=state,
                bands=(Mock(),),
                endpoints=(),
                outer_step_counter_getter=lambda: step,
            )
            checker = KernelRunCounterHealthChecker(
                config=config,
                is_draft_runner=draft,
                device_state=state,
                active_tags=(CanaryLaunchTag.SWEEP_FULL,),
                outer_step_counter_getter=lambda: step,
                d2h_stream=Mock(),
                first_eligible_step_getter=lambda: sweep.first_eligible_step,
            )

            def launch(**kwargs):
                if step != omit:
                    counters[CanaryLaunchTag.SWEEP_FULL.value] += 1

            with (
                patch.object(sweep_module, "build_verify_plan_radix_sweep"),
                patch.object(sweep_module, "launch_endpoints_sweep", launch),
            ):
                # The latest second sweep is at step 599 (attach at 99, interval 500).
                # Deliver each sample three forwards later, after any late attachment.
                pending = None
                while step < 603:
                    if step == attach_at:
                        sweep.attach_radix_cache(Mock())
                    sweep.maybe_run_sweep()
                    step += 1
                    sample = checker._compute_on_device()
                    if sample is not None:
                        sample["counters"] = sample["counters"].clone()
                        pending = sample
                    if pending is not None and step == pending["sampled_step"] + 3:
                        checker._postprocess_on_host(pending)
                        pending = None

        for interval in (0, 1, 100, 101, 500):
            for anchor in (0, 1, 50, 99):
                with self.subTest(interval=interval, attach=anchor):
                    simulate(interval, anchor)
            if interval:
                # Attaching after the first sample cannot repair it.
                for anchor in (100, None):
                    with self.subTest(interval=interval, attach=anchor):
                        with self.assertRaisesRegex(
                            RuntimeError, "SWEEP_FULL.*step=100"
                        ):
                            simulate(interval, anchor)
        simulate(500, None, draft=True)

        # A sweep due exactly at a sample boundary belongs to the next window.
        for interval, anchor, omitted, alarm in (
            (1, 0, 51, 100),
            (1, 0, 151, 200),
            (500, 0, 500, 600),
            (101, 99, 200, 300),
        ):
            with self.subTest(interval=interval, omitted=omitted):
                with self.assertRaisesRegex(RuntimeError, f"SWEEP_FULL.*step={alarm}"):
                    simulate(interval, anchor, omit=omitted)


if __name__ == "__main__":
    unittest.main()
