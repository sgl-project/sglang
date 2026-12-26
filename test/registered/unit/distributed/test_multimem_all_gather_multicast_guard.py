"""MultimemAllGatherer asks the device for CUDA multicast before the
symmetric-memory rendezvous, and falls back to NCCL when there is none."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators import (
    symm_workspace,
    triton_symm_mem_ag,
)
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_HIDDEN_SIZE = 64
_WORLD_SIZE = 2


def _gatherer() -> MultimemAllGatherer:
    """A gatherer that has not built its state, without __init__'s platform
    and topology probes."""
    gatherer = MultimemAllGatherer.__new__(MultimemAllGatherer)
    gatherer._max_tokens = 8
    gatherer._skip_entry_sync = False
    gatherer._state = MultimemAllGatherer._UNINIT
    return gatherer


class TestMultimemAllGatherMulticastGuard(CustomTestCase):
    def _run(self, call, *, multicast: bool, multicast_ptr: int = 1):
        """Run ``call`` on CPU with the TP group, the device and the
        rendezvous mocked out; returns (result, create_state mock)."""
        tp_group = SimpleNamespace(
            world_size=_WORLD_SIZE, rank_in_group=0, device_group=MagicMock()
        )
        state = SimpleNamespace(
            symm_mem_hdl=SimpleNamespace(multicast_ptr=multicast_ptr)
        )
        with (
            patch(
                "sglang.srt.distributed.parallel_state.get_tp_group",
                return_value=tp_group,
            ),
            patch.object(
                symm_workspace, "_device_has_multicast", return_value=multicast
            ) as has_multicast,
            patch.object(
                triton_symm_mem_ag, "create_state", return_value=state
            ) as create_state,
            patch.object(
                triton_symm_mem_ag.torch.cuda, "current_device", return_value=0
            ),
        ):
            result = call()
        has_multicast.assert_called_once_with(torch.device("cuda", 0))
        return result, create_state, state

    def test_no_multicast_skips_rendezvous(self):
        gatherer = _gatherer()
        with self.assertLogs(triton_symm_mem_ag.logger, level="WARNING") as logs:
            result, create_state, _ = self._run(
                lambda: gatherer._create_state(hidden_size=_HIDDEN_SIZE),
                multicast=False,
            )
        self.assertIsNone(result)
        create_state.assert_not_called()
        self.assertIn("CUDA multicast not supported", logs.output[0])

    def test_multicast_builds_state(self):
        gatherer = _gatherer()
        result, create_state, state = self._run(
            lambda: gatherer._create_state(hidden_size=_HIDDEN_SIZE),
            multicast=True,
        )
        self.assertIs(result, state)
        create_state.assert_called_once()
        self.assertEqual(
            create_state.call_args.kwargs["hidden_size"], _HIDDEN_SIZE * _WORLD_SIZE
        )

    def test_prebuild_without_multicast_disables_gatherer(self):
        gatherer = _gatherer()
        built, create_state, _ = self._run(
            lambda: gatherer.prebuild(hidden_size=_HIDDEN_SIZE, dtype=torch.bfloat16),
            multicast=False,
        )
        self.assertFalse(built)
        self.assertIsNone(gatherer._state)
        self.assertFalse(gatherer.prebuild_pending)
        create_state.assert_not_called()

    def test_single_rank_never_asks_the_device(self):
        gatherer = _gatherer()
        tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        with (
            patch(
                "sglang.srt.distributed.parallel_state.get_tp_group",
                return_value=tp_group,
            ),
            patch.object(symm_workspace, "_device_has_multicast") as has_multicast,
        ):
            self.assertIsNone(gatherer._create_state(hidden_size=_HIDDEN_SIZE))
        has_multicast.assert_not_called()


if __name__ == "__main__":
    unittest.main()
