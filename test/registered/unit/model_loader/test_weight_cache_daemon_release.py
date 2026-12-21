"""
CPU-only unit tests for the weight cache daemon destroying its NCCL
communicators before it serves (destroy_nccl_communicators,
WeightCacheDaemon.release_nccl_communicators and run_weight_cache_daemon in
weight_cache/daemon.py).

A daemon builds the model under the engine's process groups, and a group of
more than one rank creates a PyNccl communicator for the collectives of a
forward pass, which a daemon never runs. These tests check the Python side
with fake PyNccl objects (no CUDA, no NCCL): which communicators are destroyed
and in which order, that each one is off its group, unavailable, disabled and
without its handle by the time NCCL is called, that the group's other members
stay, that an error is raised, the log line, and where the entry point calls it
(between two owner votes, with no release for a one-rank daemon and no
publication after a failed export or release).
"""

import gc
import re
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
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
    comm = object.__new__(PyNcclCommunicator)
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


class TestReleaseNcclCommunicators(CustomTestCase):
    def _daemon(self):
        wc_daemon = object.__new__(daemon.WeightCacheDaemon)
        wc_daemon.gpu_id = 3
        wc_daemon.tp_rank = 1
        return wc_daemon

    def test_logs_what_it_destroyed_and_how_long_it_took(self):
        with (
            mock.patch.object(
                daemon, "destroy_nccl_communicators", lambda: ["tp:0", "pp:0"]
            ),
            self.assertLogs(daemon.logger, level="INFO") as logs,
        ):
            self._daemon().release_nccl_communicators()
        line = "\n".join(logs.output)
        self.assertRegex(
            line,
            re.escape("[WeightCacheDaemon gpu=3 tp_rank=1] Destroyed the NCCL ")
            + re.escape("communicators of ['tp:0', 'pp:0'], which only loading ")
            + r"used, in \d+\.\d\ds",
        )

    def test_logs_nothing_when_there_was_nothing(self):
        with (
            mock.patch.object(daemon, "destroy_nccl_communicators", lambda: []),
            mock.patch.object(daemon.logger, "info") as info,
        ):
            self._daemon().release_nccl_communicators()
        info.assert_not_called()


class TestDaemonEntryPoint(CustomTestCase):
    def _run(self, *, world_size=2, rank=0, peer=None, failure=None):
        self.calls = []
        self.votes = []

        def step(name):
            self.calls.append(name)
            if failure == name:
                raise RuntimeError(f"{name} failed")

        class FakeDaemon(daemon.WeightCacheDaemon):
            def __init__(self, **kwargs):
                self.server_args = kwargs["server_args"]
                self.pp_rank, self.tp_rank = 0, rank
                self.transport_backend = SimpleNamespace(name="torch_ipc")

            def _load_weights(self):
                step("load")
                spec = SimpleNamespace(
                    quant_method="",
                    expert_placement="",
                    digest=lambda include_rank: str(rank) if include_rank else "common",
                )
                return spec, 0, None

            def _export_weights(self, *args):
                step("export")

            def release_nccl_communicators(self):
                step("release")

            def serve(self):
                step("serve")

        def gather(message):
            self.votes.append(message)
            messages = [message, message]
            if peer is not None:
                messages[1 - rank] = peer[len(self.votes) - 1]
            return messages

        group = SimpleNamespace(
            world_size=world_size,
            ranks=list(range(world_size)),
            cpu_group=object(),
            all_gather_object=gather,
        )

        def barrier(**kwargs):
            self.assertIs(kwargs["group"], group.cpu_group)
            self.calls.append(("barrier", kwargs["timeout"].total_seconds()))

        with (
            get_context().override_server_args(
                tp_size=world_size, weight_cache_timeout=7
            ) as server_args,
            get_parallel().override(world_group=group),
            mock.patch.object(
                daemon,
                "WeightCacheDaemon",
                return_value=FakeDaemon(server_args=server_args),
            ) as factory,
            mock.patch.object(daemon.dist, "is_initialized", return_value=True),
            mock.patch.object(daemon.dist, "get_world_size", return_value=world_size),
            mock.patch.object(daemon.dist, "get_backend", return_value="gloo"),
            mock.patch.object(daemon.dist, "monitored_barrier", barrier),
            mock.patch.object(daemon.os, "_exit", side_effect=SystemExit),
            mock.patch.object(daemon.logging, "basicConfig"),
            mock.patch("sglang.srt.utils.kill_itself_when_parent_died"),
        ):
            daemon.run_weight_cache_daemon(
                server_args, gpu_id=2, tp_rank=rank, pp_rank=0
            )
        return factory.return_value.publication_id

    def test_release_between_votes_and_one_publication_id_across_shards(self):
        publication = self._run()
        self.assertTrue(publication)
        self.assertEqual(
            self.calls,
            ["load", "export", ("barrier", 7), "release", ("barrier", 7), "serve"],
        )
        self.assertEqual(self._run(rank=1, peer=self.votes), publication)
        self.assertNotEqual(self._run(), publication)

    def test_a_one_rank_daemon_goes_straight_to_serving(self):
        self.assertTrue(self._run(world_size=1))
        self.assertEqual(self.calls, ["load", "export", "serve"])

    def test_raw_load_failure_never_enters_a_vote(self):
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            self._run(failure="load")
        self.assertEqual(self.calls, ["load"])

    def test_failed_release_exits_without_waiting_for_peers(self):
        with self.assertRaisesRegex(RuntimeError, "release failed"):
            self._run(failure="release")
        self.assertEqual(self.calls[-1], "release")

    def test_export_failure_on_either_owner_stops_both_before_serving(self):
        with self.assertRaises(SystemExit):
            self._run(failure="export")
        self.assertIn("export failed", self.votes[-1].error)
        self.assertNotIn("serve", self.calls)
        with self.assertRaises(SystemExit):
            self._run(rank=1, peer=self.votes)
        self.assertNotIn("release", self.calls)
        self.assertNotIn("serve", self.calls)

    def test_mismatched_publication_stops_before_release(self):
        with self.assertRaises(SystemExit):
            self._run(peer=[RankMessage(agree=b"different")])
        self.assertNotIn("release", self.calls)
        self.assertNotIn("serve", self.calls)


if __name__ == "__main__":
    unittest.main()
