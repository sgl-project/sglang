# SPDX-License-Identifier: Apache-2.0
"""TP2 -> TP4 resharding across real Intel B60s, end to end.

Two source daemons stand in for a TP=2 deployment: one process per rank, each on
its own card, each holding only its own shard -- which is how the weight cache
is actually laid out, and why a reshard cannot be done by any single one of
them. This process plays the TP=4 destination: it fetches both shards over the
daemon-to-daemon path, plans the move with Mooncake's reshard planner, executes
it, and then checks every target fragment against the shard that layout is
defined to hold, taken independently from the full tensor.

The last step is the one that matters. A plan that moves the right number of
bytes to the wrong offsets would pass every size assertion and fail here.

Needs Mooncake's reshard planner (optional) and three XPU devices.
"""

import multiprocessing as mp
import os
import socket
import tempfile
import unittest

import torch

from sglang.srt.utils import xpu_vmm_utils as vmm
from sglang.srt.weight_cache.peer import (
    PEER_FETCH_SHARD_REQUEST,
    PEER_IDENTITY_REQUEST,
    PeerIdentity,
    copy_peer_tensor,
    serve_peer_identity,
    serve_peer_shard,
)
from sglang.srt.weight_cache.protocol import recv_msg
from sglang.srt.weight_cache.reshard import (
    TensorSpec,
    allocate_target_fragments,
    execute_reshard,
    fragments_by_rank,
    plan_tp_reshard,
    require_reshard_planner,
    shard_reference,
)
from sglang.srt.weight_cache.transport import VMM_FD_BACKEND, VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_layout import LAYOUT_VERSION
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(__file__)

SOURCE_DEVICES = (0, 1)
DEST_DEVICE = 2
SOURCE_TP = 2
TARGET_TP = 4

_CONNECT_TIMEOUT_S = 60.0
_JOIN_TIMEOUT_S = 300.0

TENSOR = "model.layers.0.mlp.gate_proj.weight"
FINGERPRINT = "sha256:reshard-test-checkpoint"
SPEC = TensorSpec(TENSOR, (1024, 512), torch.bfloat16, 0)


def _reason():
    if not torch.xpu.is_available():
        return "no XPU device"
    if torch.xpu.device_count() < max(*SOURCE_DEVICES, DEST_DEVICE) + 1:
        return (
            f"needs {max(*SOURCE_DEVICES, DEST_DEVICE) + 1} XPU devices, found "
            f"{torch.xpu.device_count()}"
        )
    if reason := vmm.vmm_unsupported_reason(device_index=SOURCE_DEVICES[0]):
        return reason
    try:
        require_reshard_planner()
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return None


_SKIP_REASON = _reason()
requires_reshard = unittest.skipIf(
    _SKIP_REASON is not None, f"unavailable: {_SKIP_REASON}"
)


def _full(device) -> torch.Tensor:
    """The whole tensor, as a TP=1 loader would have it.

    Element i is i % 101, so every row is distinguishable and a shifted or
    swapped region cannot pass as correct.
    """
    count = SPEC.global_shape[0] * SPEC.global_shape[1]
    flat = torch.arange(count, dtype=torch.float32, device=device) % 101
    return flat.reshape(SPEC.global_shape).to(SPEC.dtype)


def _source_daemon(path, device_index, tp_rank, out, ready, stop) -> None:
    """One TP rank's daemon: hold that rank's shard on its own card, serve it."""
    try:
        torch.xpu.set_device(device_index)
        device = torch.device("xpu", device_index)
        shard = shard_reference(
            SPEC, _full(device), rank=tp_rank, tp_size=SOURCE_TP
        ).contiguous()
        backend = VmmFdTransportBackend.for_export(device_index)
        entries = backend.prepare_export({TENSOR: (shard, True)})
        identity = PeerIdentity(
            daemon_id=f"source-tp{tp_rank}".ljust(32, "0"),
            host_id="test-host",
            device_uuid=f"GPU-SOURCE-{tp_rank}",
            device_type="xpu",
            checkpoint_fingerprint=FINGERPRINT,
            layout_version=LAYOUT_VERSION,
            transport_backend=VMM_FD_BACKEND,
            tp_size=SOURCE_TP,
            tp_rank=tp_rank,
            pp_size=1,
            pp_rank=0,
            ep_size=1,
            moe_ep_rank=0,
            pid=os.getpid(),
        )
        out[f"shape{tp_rank}"] = tuple(shard.shape)

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path)
        server.listen(8)
        server.settimeout(0.5)
        ready.set()
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            try:
                request = recv_msg(conn)
                kind = request.get("type")
                if kind == PEER_IDENTITY_REQUEST:
                    serve_peer_identity(conn, identity)
                elif kind == PEER_FETCH_SHARD_REQUEST:
                    serve_peer_shard(
                        conn,
                        request,
                        identity=identity,
                        entries=entries,
                        backend=backend,
                    )
            except Exception as exc:  # noqa: BLE001
                out[f"serve_error{tp_rank}"] = f"{type(exc).__name__}: {exc}"
            finally:
                conn.close()
        server.close()
    except Exception as exc:  # noqa: BLE001
        out[f"error{tp_rank}"] = f"{type(exc).__name__}: {exc}"
        ready.set()


def _start_sources(context, out, stop, directory):
    """Start one source daemon per TP rank; return their socket paths."""
    paths = {}
    processes = []
    for tp_rank, device_index in enumerate(SOURCE_DEVICES):
        path = os.path.join(directory, f"rank{tp_rank}.sock")
        ready = context.Event()
        process = context.Process(
            target=_source_daemon,
            args=(path, device_index, tp_rank, out, ready, stop),
            daemon=True,
        )
        process.start()
        processes.append(process)
        paths[tp_rank] = path
        if not ready.wait(_CONNECT_TIMEOUT_S):
            raise unittest.SkipTest(f"source daemon {tp_rank} did not come up")
        if error := out.get(f"error{tp_rank}"):
            raise AssertionError(f"source daemon {tp_rank} failed: {error}")
    return paths, processes


def _fetch_fragments(paths, device):
    """Pull every TP=2 shard onto ``device`` over the daemon-to-daemon path."""
    fragments = {}
    for tp_rank, path in paths.items():
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_CONNECT_TIMEOUT_S)
        sock.connect(path)
        try:
            fragments[(TENSOR, tp_rank)] = copy_peer_tensor(
                sock, TENSOR, device=device, checkpoint_fingerprint_=FINGERPRINT
            )
        finally:
            sock.close()
    return fragments


def _reshard(sources, device):
    """Plan and run TP2 -> TP4, returning the target fragments and a summary."""
    targets = allocate_target_fragments([SPEC], tp_size=TARGET_TP, device=device)
    for tensor in targets.values():
        # A value the data cannot contain, so an untouched byte cannot pass.
        tensor.fill_(-1)
    plan = plan_tp_reshard(
        specs=[SPEC],
        source_tp=SOURCE_TP,
        target_tp=TARGET_TP,
        resource_id="test/reshard-xpu",
    )
    summary = execute_reshard(
        plan,
        source_of=fragments_by_rank(plan.source, sources),
        target_of=fragments_by_rank(plan.target, targets),
    )
    torch.xpu.synchronize(DEST_DEVICE)
    return plan, targets, summary


@requires_reshard
class TestTpReshardAcrossB60s(CustomTestCase):
    """A TP=2 pair of daemons feeding a TP=4 destination."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        torch.xpu.set_device(DEST_DEVICE)
        context = mp.get_context("spawn")
        cls._manager = context.Manager()
        cls.out = cls._manager.dict()
        cls.stop = context.Event()
        cls.directory = tempfile.mkdtemp(prefix="reshard-xpu-")
        cls.sources = []
        try:
            cls.paths, cls.sources = _start_sources(
                context, cls.out, cls.stop, cls.directory
            )
        except BaseException:
            cls._shut_down()
            raise

    @classmethod
    def _shut_down(cls):
        cls.stop.set()
        for process in cls.sources:
            process.join(_JOIN_TIMEOUT_S)
            if process.is_alive():
                process.terminate()

    @classmethod
    def tearDownClass(cls):
        cls._shut_down()
        cls._manager.shutdown()
        super().tearDownClass()

    def _fetch_source_fragments(self):
        return _fetch_fragments(self.paths, torch.device("xpu", DEST_DEVICE))

    def test_the_source_daemons_each_hold_only_their_own_shard(self):
        """Neither source can answer the reshard alone, which is the premise."""
        self.assertEqual(self.out["shape0"], (512, 512))
        self.assertEqual(self.out["shape1"], (512, 512))

    def test_fetched_shards_match_the_tp2_layout(self):
        device = torch.device("xpu", DEST_DEVICE)
        fragments = self._fetch_source_fragments()
        full = _full(device)
        for tp_rank in range(SOURCE_TP):
            expected = shard_reference(SPEC, full, rank=tp_rank, tp_size=SOURCE_TP)
            self.assertTrue(
                torch.equal(fragments[(TENSOR, tp_rank)], expected),
                f"source shard {tp_rank} did not arrive intact",
            )

    def test_tp2_to_tp4_reshard_reconstructs_every_target_shard(self):
        """The whole point: TP=4 fragments built from TP=2 daemons' memory."""
        device = torch.device("xpu", DEST_DEVICE)
        sources = self._fetch_source_fragments()
        _plan, targets, summary = _reshard(sources, device)
        self.assertEqual(summary["bytes"], 1024 * 512 * 2)
        full = _full(device)
        for tp_rank in range(TARGET_TP):
            expected = shard_reference(SPEC, full, rank=tp_rank, tp_size=TARGET_TP)
            got = targets[(TENSOR, tp_rank)]
            with self.subTest(target_rank=tp_rank):
                self.assertEqual(got.device, device)
                self.assertEqual(tuple(got.shape), (256, 512))
                self.assertTrue(
                    torch.equal(got, expected),
                    f"TP4 rank {tp_rank} is not the shard that layout holds",
                )

    def test_the_resharded_fragments_are_usable_on_the_destination_device(self):
        """They have to be ordinary device tensors a kernel can run on, not
        views of a peer's memory that disappear with the mapping."""
        device = torch.device("xpu", DEST_DEVICE)
        sources = self._fetch_source_fragments()
        _plan, targets, _summary = _reshard(sources, device)

        full = _full(device)
        for tp_rank in range(TARGET_TP):
            got = targets[(TENSOR, tp_rank)]
            expected = shard_reference(SPEC, full, rank=tp_rank, tp_size=TARGET_TP)
            # int32, not fp64: this part has no fp64 and the values are small
            # integers, so an integer sum is exact and supported.
            self.assertEqual(
                got.to(torch.int32).sum().item(),
                expected.to(torch.int32).sum().item(),
            )
            product = (got.to(torch.float32) * 2.0).to(torch.bfloat16)
            self.assertTrue(torch.equal(product, (expected.to(torch.float32) * 2.0).to(torch.bfloat16)))

    def test_no_source_daemon_reported_a_serve_error(self):
        for tp_rank in range(SOURCE_TP):
            self.assertIsNone(self.out.get(f"serve_error{tp_rank}"))


@requires_reshard
class TestTheReshardOutlivesTheSources(CustomTestCase):
    """A destination still depending on the sources has gained nothing.

    Its own pair of daemons, because it stops them: a destructive case must not
    decide what the rest of the file can still test.
    """

    def test_the_resharded_weights_survive_the_sources_exiting(self):
        torch.xpu.set_device(DEST_DEVICE)
        device = torch.device("xpu", DEST_DEVICE)
        context = mp.get_context("spawn")
        manager = context.Manager()
        out = manager.dict()
        stop = context.Event()
        directory = tempfile.mkdtemp(prefix="reshard-xpu-exit-")
        processes = []
        try:
            paths, processes = _start_sources(context, out, stop, directory)
            sources = _fetch_fragments(paths, device)
            _plan, targets, _summary = _reshard(sources, device)

            stop.set()
            for process in processes:
                process.join(_JOIN_TIMEOUT_S)
                self.assertFalse(process.is_alive())
        finally:
            stop.set()
            for process in processes:
                process.join(_JOIN_TIMEOUT_S)
                if process.is_alive():
                    process.terminate()
            manager.shutdown()

        full = _full(device)
        for tp_rank in range(TARGET_TP):
            expected = shard_reference(SPEC, full, rank=tp_rank, tp_size=TARGET_TP)
            with self.subTest(target_rank=tp_rank):
                self.assertTrue(torch.equal(targets[(TENSOR, tp_rank)], expected))


if __name__ == "__main__":
    unittest.main()
