"""The fault detector stands down during any resize: a grow moves the width too."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.elastic_ep import elastic_ep
from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPStateManager,
    maybe_rebalance_after_rank_fault,
)
from sglang.test.test_utils import CustomTestCase

LAUNCH_SIZE = 4


def _explode(*args):
    raise AssertionError("rebalance ran while the width was moving")


def _rebalance_after_fault():
    return maybe_rebalance_after_rank_fault(
        eplb_manager=SimpleNamespace(rebalance=_explode)
    )


class _StateFixture(CustomTestCase):
    def setUp(self):
        saved = ElasticEPStateManager._instance
        self.addCleanup(setattr, ElasticEPStateManager, "_instance", saved)
        ElasticEPStateManager._instance = None

    def _state(self, pending, **attrs):
        inst = ElasticEPStateManager.__new__(ElasticEPStateManager)
        attrs = dict(effective_ep_size=LAUNCH_SIZE, pending_ep_size=pending, **attrs)
        for name, value in attrs.items():
            setattr(inst, name, value)
        ElasticEPStateManager._instance = inst
        return inst


class TestRebalanceStandsDownMidResize(_StateFixture):
    def test_at_a_settled_width_the_comparison_runs(self):
        """The guard must not disable fault detection outright."""
        compare = mock.Mock(return_value=True)
        self._state(None, is_active_equal_last=compare)
        self.assertFalse(_rebalance_after_fault())
        compare.assert_called_once_with()


class TestMooncakeMembership(_StateFixture):
    def test_fault_rebalances_once_and_does_not_readmit_a_peer(self):
        for device in ("cpu", "device"):
            with self.subTest(device=device):
                group = SimpleNamespace(
                    active_ranks=torch.ones(4, dtype=torch.int32),
                    active_ranks_cpu=torch.ones(4, dtype=torch.int32),
                )
                state = ElasticEPStateManager._build_state(
                    ep_size=4, device=torch.device("cpu")
                )
                state.effective_ep_size = 4
                manager = mock.Mock()
                manager.rebalance.return_value = iter(())
                with (
                    mock.patch.object(ElasticEPStateManager, "_instance", state),
                    mock.patch.object(
                        ElasticEPStateManager,
                        "_poll_faults",
                        ElasticEPStateManager._poll_faults_mooncake_pg,
                    ),
                    mock.patch.object(
                        elastic_ep,
                        "get_parallel",
                        return_value=SimpleNamespace(tp_group=group),
                    ),
                ):
                    mask = (
                        group.active_ranks_cpu
                        if device == "cpu"
                        else group.active_ranks
                    )
                    mask[1] = 0
                    self.assertTrue(
                        maybe_rebalance_after_rank_fault(eplb_manager=manager)
                    )
                    mask[1] = 1
                    self.assertFalse(
                        maybe_rebalance_after_rank_fault(eplb_manager=manager)
                    )
                    self.assertEqual(state.active_ranks_cpu.tolist(), [1, 0, 1, 1])
                    manager.rebalance.assert_called_once()


class _ExplodingSelf:
    """A rebalance that gets past the guard trips the first attribute it touches."""

    _rebalance_disabled_reason = None
    _rebalance_disabled_logged = False

    @property
    def _rebalance_layers_per_chunk(self):
        raise AssertionError("periodic rebalance ran while the width was moving")


class TestPeriodicRebalanceStandsDownMidResize(_StateFixture):
    """The periodic path collectives over WORLD; a first resize lacks ``has_scaled``."""

    def _drain(self, pending, has_scaled):
        from sglang.srt.eplb.eplb_manager import EPLBManager

        phase = "pending" if pending is not None else "serving_shrunk"
        self._state(pending, has_scaled=has_scaled, scale_phase=phase)
        return list(EPLBManager.rebalance(_ExplodingSelf()))

    def test_any_resize_stands_down(self):
        # First shrink, first grow (has_scaled False: the gap closed), a later resize.
        for pending, has_scaled in (
            (LAUNCH_SIZE - 1, False),
            (LAUNCH_SIZE + 2, False),
            (LAUNCH_SIZE - 1, True),
        ):
            with self.subTest(pending=pending, has_scaled=has_scaled):
                self.assertEqual(self._drain(pending, has_scaled), [])

    def test_settled_width_still_rebalances(self):
        """The guard must not disable the periodic path outright."""
        with self.assertRaises(AssertionError):
            self._drain(None, has_scaled=False)


if __name__ == "__main__":
    unittest.main()
