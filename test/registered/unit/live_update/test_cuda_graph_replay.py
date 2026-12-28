"""CUDA-free checks for executable selection and the replay fast path."""

import weakref
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from sglang.srt.live_update.cuda_graph import driver, registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    KernelCommunication,
    KernelRef,
    KernelSwap,
)
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater
from sglang.srt.live_update.plan import Level, Plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGraphReplay(CustomTestCase):
    def test_same_abi_swap_and_rng_scope(self):
        reg = Mock()
        reg.unpatchable.return_value = ()
        updater = CudaGraphUpdater(reg)
        swap = KernelSwap(
            old=KernelRef(name="old", func=1),
            new=KernelRef(name="new", func=2),
            launcher_unchanged=True,
            pdl_safe=True,
            canary_verified=True,
            communication=KernelCommunication.LOCAL,
        )
        old = SimpleNamespace(name="old", func=1, node=10, launch=None)
        rng = SimpleNamespace(name="philox", func=3, node=20, launch=None)

        def decide(*templates):
            reg.entries.return_value = [
                registry.GraphEntry(Mock(), t, "decode", 0) for t in templates
            ]
            return updater.plan(plan=Plan(level=Level.MODEL_FORWARD), swaps=[swap])

        with patch.object(driver, "kernel_nodes", side_effect=lambda t: t):
            self.assertEqual(decide([rng]).action, GraphAction.KEEP)
            self.assertEqual(decide([old], [rng]).action, GraphAction.REINSTANTIATE)
            self.assertEqual(decide([old, rng]).action, GraphAction.RECAPTURE)

    def test_replay_tracks_stream_and_generation(self):
        reg = registry.GraphRegistry()
        g = Mock()
        entry = registry.GraphEntry(weakref.ref(g), None, "decode", 1)
        with (
            patch.object(registry, "torch") as torch,
            patch.object(driver, "launch") as launch,
        ):
            torch.cuda.current_device.return_value = 1
            raw = torch._C._cuda_getCurrentRawStream
            raw.side_effect = [101, 102]
            self.assertEqual(reg.install(entry, 10), 0)
            g.replay()
            self.assertEqual(reg.install(entry, 20), 10)
            g.replay()
            self.assertEqual(raw.call_args_list, [call(1), call(1)])
            self.assertEqual(reg.uninstall(entry), 20)
            self.assertNotIn("replay", vars(g))

            del torch._C._cuda_getCurrentRawStream
            torch.cuda.current_device.return_value = 0
            torch.cuda.current_stream.return_value.cuda_stream = 103
            reg.install(entry, 30)
            g.replay()
            torch.cuda.device.assert_called_once_with(1)
            torch.cuda.current_stream.assert_called_once_with(1)
            self.assertEqual(
                launch.call_args_list, [call(10, 101), call(20, 102), call(30, 103)]
            )
