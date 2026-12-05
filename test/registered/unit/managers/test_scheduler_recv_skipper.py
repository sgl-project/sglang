import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as scheduler_module  # noqa: E402
from sglang.srt.managers.scheduler_components.recv_skipper import (  # noqa: E402
    SchedulerRecvSkipper,
)
from sglang.srt.managers.scheduler_input_blocker import (  # noqa: E402
    SchedulerInputBlocker,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _publish(case, interval, attn_dp_size=1):
    """Publish the config the skipper reads; the double is a published config,
    not an injected object."""
    override = get_context().override_server_args(
        scheduler_recv_interval=interval,
        tp_size=attn_dp_size,
        attn_dp_size=attn_dp_size,
    )
    override.install()
    case.addCleanup(override.restore)


def _batch(forward_mode, recv_skipper_forward_mode=None):
    return SimpleNamespace(
        forward_mode=forward_mode,
        recv_skipper_forward_mode=recv_skipper_forward_mode,
    )


class TestSchedulerRecvSkipper(CustomTestCase):
    def test_decode_accumulates_until_threshold(self):
        # DECODE weight = 1: recv only every `interval` decode steps.
        _publish(self, 3)
        skipper = SchedulerRecvSkipper.maybe_create()
        decode = _batch(ForwardMode.DECODE)
        self.assertFalse(skipper.handle(decode))  # counter 1
        self.assertFalse(skipper.handle(decode))  # counter 2
        self.assertTrue(skipper.handle(decode))  # counter 3 -> recv, reset
        self.assertFalse(skipper.handle(decode))  # counter 1 again

    def test_prefill_triggers_recv_immediately(self):
        # Non-decode passes use the large default weight: recv right away.
        _publish(self, 50)
        skipper = SchedulerRecvSkipper.maybe_create()
        self.assertTrue(skipper.handle(_batch(ForwardMode.EXTEND)))

    def test_dp_uses_synced_mode_not_local(self):
        # Local EXTEND (weight 1000) must be ignored in favor of the synced
        # DECODE (weight 1); a recv here would mean the local mode leaked in.
        _publish(self, 50, attn_dp_size=2)
        skipper = SchedulerRecvSkipper.maybe_create()
        self.assertFalse(skipper.handle(_batch(ForwardMode.EXTEND, ForwardMode.DECODE)))

    def test_dp_synced_extend_triggers_recv(self):
        _publish(self, 50, attn_dp_size=2)
        skipper = SchedulerRecvSkipper.maybe_create()
        self.assertTrue(skipper.handle(_batch(ForwardMode.IDLE, ForwardMode.EXTEND)))

    def test_derive_forward_mode(self):
        derive = SchedulerRecvSkipper.derive_forward_mode
        decode = ForwardMode.DECODE.value
        extend = ForwardMode.EXTEND.value
        mixed = ForwardMode.MIXED.value
        idle = ForwardMode.IDLE.value
        prebuilt = ForwardMode.PREBUILT.value
        verify = ForwardMode.TARGET_VERIFY.value

        # All ranks idle/prebuilt: same bucket as "no last batch".
        self.assertIsNone(derive([idle, idle]))
        self.assertIsNone(derive([prebuilt, idle]))

        # Any extend-like rank forces the immediate-recv bucket.
        self.assertEqual(derive([decode, extend, idle]), ForwardMode.EXTEND)
        self.assertEqual(derive([mixed, decode]), ForwardMode.EXTEND)

        # Pure decode-like steps keep the slow-recv weights.
        self.assertEqual(derive([decode, idle, decode]), ForwardMode.DECODE)
        self.assertEqual(derive([verify, verify]), ForwardMode.TARGET_VERIFY)
        self.assertEqual(derive([verify, decode]), ForwardMode.DECODE)


class TestSchedulerInputBlockerSwitch(CustomTestCase):
    def test_colocated_batch_gen_accepts_the_declared_boolean_spellings(self):
        """SGLANG_ENABLE_COLOCATED_BATCH_GEN is a declared boolean, so "yes" turns
        the scheduler's input blocker on just as "1" does."""
        _publish(self, 1)
        for value, enabled in (("1", True), ("yes", True), ("0", False)):
            with (
                self.subTest(value=value),
                envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.override(value),
                get_parallel().override(attn_tp_rank=0, attn_cp_rank=0),
                patch.object(scheduler_module, "create_scheduler_watchdog"),
            ):
                scheduler = scheduler_module.Scheduler.__new__(
                    scheduler_module.Scheduler
                )
                scheduler.server_args = SimpleNamespace(elastic_ep_backend=None)
                scheduler.init_watch_dog_memory_saver_input_blocker()
                self.assertEqual(
                    isinstance(scheduler.input_blocker, SchedulerInputBlocker),
                    enabled,
                )

    def test_input_blocker_noop_matches_dp_leader_ranks(self):
        """Only ranks that pull raw requests (attn_tp_rank == 0 and attn_cp_rank == 0)
        run the blocker in active mode; all other ranks must use noop=True so
        handle(None) does not fail its assertion."""
        override = get_context().override_server_args(
            scheduler_recv_interval=1,
            tp_size=4,
            attn_cp_size=2,
        )
        override.install()
        self.addCleanup(override.restore)
        for attn_tp_rank, attn_cp_rank, expected_noop in (
            (0, 0, False),
            (1, 0, True),
            (0, 1, True),
            (1, 1, True),
        ):
            with (
                self.subTest(attn_tp_rank=attn_tp_rank, attn_cp_rank=attn_cp_rank),
                envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.override("1"),
                get_parallel().override(
                    attn_tp_rank=attn_tp_rank, attn_cp_rank=attn_cp_rank
                ),
                patch.object(scheduler_module, "create_scheduler_watchdog"),
            ):
                scheduler = scheduler_module.Scheduler.__new__(
                    scheduler_module.Scheduler
                )
                scheduler.server_args = SimpleNamespace(elastic_ep_backend=None)
                scheduler.init_watch_dog_memory_saver_input_blocker()
                self.assertIsInstance(scheduler.input_blocker, SchedulerInputBlocker)
                self.assertEqual(scheduler.input_blocker._noop, expected_noop)


if __name__ == "__main__":
    unittest.main()
