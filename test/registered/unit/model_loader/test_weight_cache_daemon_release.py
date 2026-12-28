"""A daemon must release loading communicators on every rank before serving."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.utils import StatelessProcessGroup
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import daemon
from sglang.srt.weight_cache.coordinator import RankMessage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Group:
    """The parts of a GroupCoordinator the release uses (weak-referenceable:
    the registry holds weak references)."""

    get_available_pynccl_comm = (
        parallel_state.GroupCoordinator.get_available_pynccl_comm
    )

    def __init__(self, name, pynccl_comm=None):
        self.unique_name = name
        self.cpu_group = object()
        self.device_group = object()
        self.ca_comm = object()
        self.pynccl_comm = pynccl_comm
        if pynccl_comm is not None:
            pynccl_comm.test_group = self


def _pynccl(calls, name, available=True, fail=False):
    """A PyNccl whose ncclCommDestroy records the handle it got and the state
    of the communicator and its group at that moment."""
    group = StatelessProcessGroup(rank=0, world_size=1, store=None)
    comm = PyNcclCommunicator(group, device="cpu")
    comm.available = available
    comm.disabled = False
    comm.comm = f"{name}-handle"

    def destroy(handle):
        calls.append(
            {
                "handle": handle,
                "on_group": comm.test_group.pynccl_comm is comm,
                "available": comm.available,
                "disabled": comm.disabled,
                "own_handle": comm.comm,
            }
        )
        if fail:
            raise RuntimeError("NCCL error")

    comm.nccl = SimpleNamespace(ncclCommDestroy=destroy)
    return comm


class TestDestroyNcclCommunicators(CustomTestCase):
    def setUp(self):
        registry = mock.patch.dict(parallel_state._groups, clear=True)
        registry.start()
        self.addCleanup(registry.stop)
        self.calls = []

    def _register(self, *groups):
        for group in groups:
            parallel_state._groups[group.unique_name] = weakref.ref(group)

    def test_destroys_each_in_registration_order_once(self):
        world = _Group("world:0")
        tp = _Group("tp:0", _pynccl(self.calls, "tp"))
        pp = _Group("pp:0", _pynccl(self.calls, "pp"))
        self._register(world, tp, pp)
        # The same group under a second name goes once
        parallel_state._groups["alias"] = weakref.ref(tp)

        destroyed = daemon.destroy_nccl_communicators()

        self.assertEqual([c["handle"] for c in self.calls], ["tp-handle", "pp-handle"])
        self.assertEqual(destroyed, ["tp:0", "pp:0"])

    def test_the_communicator_is_unusable_before_nccl_is_called(self):
        comm = _pynccl(self.calls, "tp")
        tp = _Group("tp:0", comm)
        ca, cpu_group, device_group = tp.ca_comm, tp.cpu_group, tp.device_group
        self._register(tp)

        daemon.destroy_nccl_communicators()

        self.assertEqual(
            self.calls,
            [
                {
                    "handle": "tp-handle",
                    "on_group": False,
                    "available": False,
                    "disabled": True,
                    "own_handle": None,
                }
            ],
        )
        self.assertIsNone(tp.pynccl_comm)
        self.assertIsNone(tp.get_available_pynccl_comm())
        with self.assertRaises(RuntimeError):
            with comm.change_state(enable=True):
                pass
        self.assertIs(tp.ca_comm, ca)
        self.assertIs(tp.cpu_group, cpu_group)
        self.assertIs(tp.device_group, device_group)
        # Nothing left to destroy
        self.assertEqual(daemon.destroy_nccl_communicators(), [])
        self.assertEqual(len(self.calls), 1)

    def test_unavailable_absent_or_gone_are_left_alone(self):
        # Without an NCCL library PyNccl has no communicator; one-rank groups
        # (all of a TP1 x PP1 daemon) have no PyNccl at all
        unavailable = _pynccl(self.calls, "tp", available=False)
        tp = _Group("tp:0", unavailable)
        world = _Group("world:0")
        gone = _Group("gone:0", _pynccl(self.calls, "gone"))
        self._register(tp, world, gone)
        del gone
        gc.collect()  # the fake and its group refer to each other

        self.assertEqual(daemon.destroy_nccl_communicators(), [])
        self.assertEqual(self.calls, [])
        self.assertIs(tp.pynccl_comm, unavailable)
        self.assertEqual(unavailable.comm, "tp-handle")

    def test_an_error_is_raised_with_the_communicator_already_unusable(self):
        # A rank that cannot destroy its communicator must not go on to serve:
        # the error ends the daemon instead of being logged
        comm = _pynccl(self.calls, "tp", fail=True)
        tp = _Group("tp:0", comm)
        pp = _Group("pp:0", _pynccl(self.calls, "pp"))
        self._register(tp, pp)

        with self.assertRaisesRegex(RuntimeError, "NCCL error"):
            daemon.destroy_nccl_communicators()

        self.assertEqual([c["handle"] for c in self.calls], ["tp-handle"])
        self.assertIsNone(tp.pynccl_comm)
        self.assertFalse(comm.available)
        self.assertTrue(comm.disabled)
        self.assertIsNone(comm.comm)


class TestDaemonEntryPoint(CustomTestCase):
    def _run(self, *, world_size=2, peer=None, failure=None):
        self.calls = []

        def release():
            self.calls.append("release")
            if failure:
                raise RuntimeError("release failed")
            return []

        group = SimpleNamespace(
            world_size=world_size,
            ranks=list(range(world_size)),
            cpu_group=object(),
            all_gather_object=lambda message: [message, peer or message],
        )

        def barrier(**kwargs):
            self.assertIs(kwargs["group"], group.cpu_group)
            self.calls.append(("barrier", kwargs["timeout"].total_seconds()))

        with (
            get_context().override_server_args(
                tp_size=world_size,
                weight_cache_timeout=7,
                weight_cache_transport="torch_ipc",
            ) as server_args,
            get_parallel().override(world_group=group),
            mock.patch.object(
                daemon.current_platform, "get_device_uuid", return_value="gpu0"
            ),
            mock.patch.object(
                daemon.WeightCacheDaemon, "_initialize_runtime", return_value=None
            ),
            mock.patch.object(daemon, "destroy_nccl_communicators", release),
            mock.patch.object(
                daemon.WeightCacheDaemon,
                "serve",
                lambda cache: self.calls.append(("serve", cache.publication_id)),
            ),
            mock.patch.object(daemon.dist, "is_initialized", return_value=True),
            mock.patch.object(daemon.dist, "get_world_size", return_value=world_size),
            mock.patch.object(daemon.dist, "get_backend", return_value="gloo"),
            mock.patch.object(daemon.dist, "monitored_barrier", barrier),
            mock.patch.object(daemon.os, "_exit", side_effect=SystemExit),
            mock.patch.object(daemon.logging, "basicConfig"),
            mock.patch("sglang.srt.utils.kill_itself_when_parent_died"),
        ):
            daemon.run_weight_cache_daemon(server_args, gpu_id=0, tp_rank=0, pp_rank=0)

    def test_empty_daemon_releases_between_agreement_and_readiness(self):
        self._run()
        self.assertEqual(
            self.calls,
            [("barrier", 7), "release", ("barrier", 7), ("serve", None)],
        )

    def test_a_one_rank_daemon_goes_straight_to_serving(self):
        self._run(world_size=1)
        self.assertEqual(self.calls, [("serve", None)])

    def test_failed_release_exits_without_waiting_for_peers(self):
        with self.assertRaisesRegex(RuntimeError, "release failed"):
            self._run(failure=True)
        self.assertEqual(self.calls, [("barrier", 7), "release"])

    def test_peer_failure_or_different_eligibility_stops_before_release(self):
        for peer in (RankMessage(error="probe failed"), RankMessage(agree=b"snapshot")):
            with self.subTest(peer=peer), self.assertRaises(SystemExit):
                self._run(peer=peer)
            self.assertEqual(self.calls, [("barrier", 7)])


if __name__ == "__main__":
    unittest.main()
