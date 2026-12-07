# SPDX-License-Identifier: Apache-2.0
"""Resharding across real Intel B60s, end to end, for TP and for TP x EP.

Two source daemons stand in for a deployment at TP=2, EP=2: one process per
rank, each on its own card, each holding only its own shards -- a dense tensor
split by TP and an expert-stacked tensor split by EP, which is how an MoE
deployment at these degrees is actually laid out, and why a reshard cannot be
done by any single one of them. This process plays the destination: it fetches
the shards over the daemon-to-daemon path, plans the move with Mooncake's
reshard planner, executes it, and then checks every target fragment against the
shard that layout is defined to hold, taken independently from the full tensor.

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
    fragment_key,
    fragments_by_rank,
    plan_reshard,
    require_reshard_planner,
    shard_reference,
)
from sglang.srt.weight_cache.transport import VMM_FD_BACKEND, VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_layout import LAYOUT_VERSION
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=90, suite="extra-test-1-gpu-xpu")

SOURCE_DEVICES = (0, 1)
DEST_DEVICE = 2
SOURCE_TP = 2
TARGET_TP = 4

_CONNECT_TIMEOUT_S = 60.0
_JOIN_TIMEOUT_S = 300.0

TENSOR = "model.layers.0.mlp.gate_proj.weight"
FINGERPRINT = "sha256:reshard-test-checkpoint"
SPEC = TensorSpec(TENSOR, (1024, 512), torch.bfloat16, 0)

# The expert-stacked weight the same daemons also hold, split by EP rather than
# TP. 8 experts over EP=2 is 4 each, and over EP=4 is 2 each, so no target
# group's experts are a source group's experts.
EXPERT_TENSOR = "model.layers.0.mlp.experts.w13_weight"
SOURCE_EP = 2
EXPERT_SPEC = TensorSpec(EXPERT_TENSOR, (8, 256, 128), torch.bfloat16, 1, 0)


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


def _whole(spec: TensorSpec, device) -> torch.Tensor:
    """The whole tensor, as a TP=1, EP=1 loader would have it.

    Element i is i % 101, so every row is distinguishable and a shifted or
    swapped region cannot pass as correct.
    """
    count = 1
    for extent in spec.global_shape:
        count *= extent
    flat = torch.arange(count, dtype=torch.float32, device=device) % 101
    return flat.reshape(spec.global_shape).to(spec.dtype)


def _full(device) -> torch.Tensor:
    """The whole dense tensor."""
    return _whole(SPEC, device)


def _source_daemon(path, device_index, tp_rank, out, ready, stop) -> None:
    """One rank's daemon, on its own card, holding only what that rank owns.

    At TP=2, EP=2 that is the dense tensor's TP shard and the expert tensor's
    expert group -- both for the same rank, since EP overlays the TP ranks.
    """
    try:
        torch.xpu.set_device(device_index)
        device = torch.device("xpu", device_index)
        shard = shard_reference(
            SPEC, _full(device), rank=tp_rank, tp_size=SOURCE_TP
        ).contiguous()
        experts = shard_reference(
            EXPERT_SPEC,
            _whole(EXPERT_SPEC, device),
            rank=0,
            tp_size=1,
            ep_rank=tp_rank,
            ep_size=SOURCE_EP,
        ).contiguous()
        backend = VmmFdTransportBackend.for_export(device_index)
        entries = backend.prepare_export(
            {TENSOR: (shard, True), EXPERT_TENSOR: (experts, True)}
        )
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
            ep_size=SOURCE_EP,
            moe_ep_rank=tp_rank,
            pid=os.getpid(),
        )
        out[f"shape{tp_rank}"] = tuple(shard.shape)
        out[f"expert_shape{tp_rank}"] = tuple(experts.shape)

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


def _fetch_fragments(paths, device, *, name=TENSOR, ep_size=1):
    """Pull every source shard of ``name`` onto ``device`` over the peer path.

    Keyed as the planner's source side will ask for it, so the same helper
    serves the TP-only and the EP cases.
    """
    fragments = {}
    for rank, path in paths.items():
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_CONNECT_TIMEOUT_S)
        sock.connect(path)
        try:
            tensor = copy_peer_tensor(
                sock, name, device=device, checkpoint_fingerprint_=FINGERPRINT
            )
        finally:
            sock.close()
        if ep_size > 1:
            # The expert tensor's EP rank is this daemon's rank, and it holds
            # the whole of each expert, so TP rank 0.
            key = fragment_key(name, tp_rank=0, ep_rank=rank, ep_size=ep_size)
        else:
            key = fragment_key(name, tp_rank=rank)
        fragments[key] = tensor
    return fragments


def _reshard(sources, device):
    """Plan and run TP2 -> TP4, returning the target fragments and a summary."""
    targets = allocate_target_fragments([SPEC], tp_size=TARGET_TP, device=device)
    for tensor in targets.values():
        # A value the data cannot contain, so an untouched byte cannot pass.
        tensor.fill_(-1)
    plan = plan_reshard(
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
    """A TP=2, EP=2 pair of daemons feeding destinations at other degrees.

    One pair of daemons for both axes, because that is one pair of processes
    and one pair of loads: the dense tensor exercises TP2 -> TP4, and the
    expert tensor EP2 -> EP4 and EP2 -> TP2xEP1, over the same sockets.
    """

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
            self.assertTrue(
                torch.equal(
                    product, (expected.to(torch.float32) * 2.0).to(torch.bfloat16)
                )
            )

    def test_no_source_daemon_reported_a_serve_error(self):
        for tp_rank in range(SOURCE_TP):
            self.assertIsNone(self.out.get(f"serve_error{tp_rank}"))

    # -- expert parallelism, over the same two daemons ---------------------

    def _fetch_expert_fragments(self):
        return _fetch_fragments(
            self.paths,
            torch.device("xpu", DEST_DEVICE),
            name=EXPERT_TENSOR,
            ep_size=SOURCE_EP,
        )

    def _reshard_experts(self, device, *, target_tp, target_ep):
        sources = self._fetch_expert_fragments()
        targets = allocate_target_fragments(
            [EXPERT_SPEC], tp_size=target_tp, ep_size=target_ep, device=device
        )
        for tensor in targets.values():
            tensor.fill_(-1)
        plan = plan_reshard(
            specs=[EXPERT_SPEC],
            source_tp=1,
            target_tp=target_tp,
            source_ep=SOURCE_EP,
            target_ep=target_ep,
            resource_id="test/reshard-xpu-ep",
        )
        summary = execute_reshard(
            plan,
            source_of=fragments_by_rank(plan.source, sources),
            target_of=fragments_by_rank(plan.target, targets),
        )
        torch.xpu.synchronize(DEST_DEVICE)
        return plan, targets, summary

    def _assert_expert_targets_match(self, targets, device, *, target_tp, target_ep):
        whole = _whole(EXPERT_SPEC, device)
        for ep_rank in range(target_ep):
            for tp_rank in range(target_tp):
                expected = shard_reference(
                    EXPERT_SPEC,
                    whole,
                    rank=tp_rank,
                    tp_size=target_tp,
                    ep_rank=ep_rank,
                    ep_size=target_ep,
                )
                key = fragment_key(
                    EXPERT_TENSOR,
                    tp_rank=tp_rank,
                    ep_rank=ep_rank,
                    ep_size=target_ep,
                )
                with self.subTest(fragment=key):
                    self.assertEqual(targets[key].device, device)
                    self.assertTrue(
                        torch.equal(targets[key], expected),
                        f"{key} is not the expert shard that layout holds",
                    )

    def test_each_source_daemon_holds_only_its_own_expert_group(self):
        """8 experts over EP=2 is 4 each; neither card has the other's."""
        self.assertEqual(self.out["expert_shape0"], (4, 256, 128))
        self.assertEqual(self.out["expert_shape1"], (4, 256, 128))

    def test_fetched_expert_groups_match_the_ep2_layout(self):
        device = torch.device("xpu", DEST_DEVICE)
        fragments = self._fetch_expert_fragments()
        whole = _whole(EXPERT_SPEC, device)
        for ep_rank in range(SOURCE_EP):
            expected = shard_reference(
                EXPERT_SPEC,
                whole,
                rank=0,
                tp_size=1,
                ep_rank=ep_rank,
                ep_size=SOURCE_EP,
            )
            key = fragment_key(
                EXPERT_TENSOR, tp_rank=0, ep_rank=ep_rank, ep_size=SOURCE_EP
            )
            self.assertTrue(
                torch.equal(fragments[key], expected),
                f"expert group {ep_rank} did not arrive intact",
            )

    def test_ep2_to_ep4_reshard_reconstructs_every_expert_group(self):
        """Experts redistributed across twice as many groups, from two cards."""
        device = torch.device("xpu", DEST_DEVICE)
        _plan, targets, summary = self._reshard_experts(
            device, target_tp=1, target_ep=4
        )
        self.assertEqual(summary["bytes"], 8 * 256 * 128 * 2)
        self._assert_expert_targets_match(targets, device, target_tp=1, target_ep=4)
        self.assertEqual(tuple(targets[(EXPERT_TENSOR, 0, 0)].shape), (2, 256, 128))

    def test_ep2_to_ep1_tp2_moves_both_axes_at_once(self):
        """The hard case: the expert axis collapses while TP splits each
        expert's rows, so no source fragment maps onto a target fragment by
        either axis alone."""
        device = torch.device("xpu", DEST_DEVICE)
        plan, targets, summary = self._reshard_experts(device, target_tp=2, target_ep=1)
        self.assertEqual(summary["bytes"], 8 * 256 * 128 * 2)
        self._assert_expert_targets_match(targets, device, target_tp=2, target_ep=1)
        # EP=1 targets lose the rank the layout no longer varies across.
        self.assertEqual(set(targets), {(EXPERT_TENSOR, rank) for rank in range(2)})
        self.assertEqual(tuple(targets[(EXPERT_TENSOR, 0)].shape), (8, 128, 128))
        self.assertIn("TP1xEP2 -> TP2", plan.describe())

    def test_the_resharded_expert_groups_are_usable_on_the_destination(self):
        device = torch.device("xpu", DEST_DEVICE)
        _plan, targets, _summary = self._reshard_experts(
            device, target_tp=1, target_ep=4
        )
        whole = _whole(EXPERT_SPEC, device)
        for ep_rank in range(4):
            got = targets[(EXPERT_TENSOR, ep_rank, 0)]
            expected = shard_reference(
                EXPERT_SPEC, whole, rank=0, tp_size=1, ep_rank=ep_rank, ep_size=4
            )
            # int32, not fp64: this part has no fp64 and the values are small
            # integers, so an integer sum is exact and supported.
            self.assertEqual(
                got.to(torch.int32).sum().item(),
                expected.to(torch.int32).sum().item(),
            )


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
