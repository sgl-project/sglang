# SPDX-License-Identifier: Apache-2.0
"""Daemon-to-daemon weight transfer between two Intel B60s, on hardware.

A source process packs real bfloat16 weights into Level Zero allocations on
xpu:0 and serves them over its socket. This process, running on xpu:1, fetches
them and must end up with the same numbers in memory it owns.

That the destination is a *different* device is the point: a dma-buf exported by
one GPU is not automatically usable by another, so this is the test that says
whether the data plane is a real cross-device path on this part rather than an
accident of both daemons being on one card.

The protocol half, and every refusal, is in
test/registered/unit/model_loader/test_weight_cache_peer.py and needs no device.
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
    PEER_PROTOCOL_VERSION,
    PeerIdentity,
    PeerShardMismatchError,
    PeerShardUnavailableError,
    copy_peer_tensor,
    fetch_peer_identity,
    peer_tensor,
    serve_peer_identity,
    serve_peer_shard,
)
from sglang.srt.weight_cache.protocol import recv_msg
from sglang.srt.weight_cache.transport import VMM_FD_BACKEND, VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_layout import LAYOUT_VERSION
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(__file__)

SOURCE_DEVICE = 0
DEST_DEVICE = 1
_CONNECT_TIMEOUT_S = 60.0
_JOIN_TIMEOUT_S = 300.0
_MAX_ALLOC_BYTES = 2 << 20

GATE = "model.layers.0.mlp.gate_proj.weight"
NORM = "model.layers.0.input_layernorm.weight"
FINGERPRINT = "sha256:peer-test-checkpoint"

_ROWS, _COLS = 256, 128


def _unsupported_reason():
    try:
        return vmm.vmm_unsupported_reason(device_index=SOURCE_DEVICE)
    except Exception as exc:  # the loader itself may be missing
        return str(exc)


_SKIP_REASON = None
if not torch.xpu.is_available():
    _SKIP_REASON = "no XPU device"
elif torch.xpu.device_count() < 2:
    _SKIP_REASON = (
        f"peer transfer needs two XPU devices, found {torch.xpu.device_count()}"
    )
else:
    _SKIP_REASON = _unsupported_reason()

requires_two_devices = unittest.skipIf(
    _SKIP_REASON is not None, f"unavailable: {_SKIP_REASON}"
)


def _weights(device):
    """Exact small integers in bfloat16, so equality needs no tolerance.

    bfloat16 represents every integer up to 256 exactly, and these stay under
    101, so the same values are produced on either device and any difference is
    a transfer bug rather than rounding.
    """
    gate = (
        (torch.arange(_ROWS * _COLS, dtype=torch.float32, device=device) % 101)
        .reshape(_ROWS, _COLS)
        .to(torch.bfloat16)
    )
    norm = (
        torch.arange(_COLS, dtype=torch.float32, device=device) % 7
    ).to(torch.bfloat16)
    return {GATE: (gate, True), NORM: (norm, True)}


def _identity() -> PeerIdentity:
    return PeerIdentity(
        daemon_id="source-daemon-0" + "0" * 17,
        host_id="test-host",
        device_uuid="GPU-SOURCE",
        device_type="xpu",
        checkpoint_fingerprint=FINGERPRINT,
        layout_version=LAYOUT_VERSION,
        transport_backend=VMM_FD_BACKEND,
        tp_size=2,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        ep_size=1,
        moe_ep_rank=0,
        pid=os.getpid(),
    )


def _source_daemon(path, out, ready, stop) -> None:
    """Hold weights on xpu:0 and serve peer fetches until ``stop`` is set."""
    try:
        torch.xpu.set_device(SOURCE_DEVICE)
        device = torch.device("xpu", SOURCE_DEVICE)
        backend = VmmFdTransportBackend.for_export(SOURCE_DEVICE)
        backend._max_alloc_bytes = _MAX_ALLOC_BYTES
        entries = backend.prepare_export(_weights(device))
        identity = _identity()
        out["entries"] = {name: dict(entry) for name, entry in entries.items()}
        out["identity"] = identity.to_dict()
        out["num_allocations"] = backend.num_allocations
        out["pid"] = os.getpid()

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
                out["serve_error"] = f"{type(exc).__name__}: {exc}"
            finally:
                conn.close()
        server.close()
        out["clean_exit"] = True
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        ready.set()


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd")) - 1


@requires_two_devices
class TestPeerTransferAcrossTwoB60s(CustomTestCase):
    """One process holds the weights on xpu:0; this one takes them on xpu:1."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        torch.xpu.set_device(DEST_DEVICE)
        context = mp.get_context("spawn")
        cls._manager = context.Manager()
        cls.out = cls._manager.dict()
        cls.ready = context.Event()
        cls.stop = context.Event()
        cls.directory = tempfile.mkdtemp(prefix="peer-xpu-")
        cls.path = os.path.join(cls.directory, "source.sock")
        cls.source = context.Process(
            target=_source_daemon,
            args=(cls.path, cls.out, cls.ready, cls.stop),
            daemon=True,
        )
        cls.source.start()
        if not cls.ready.wait(_CONNECT_TIMEOUT_S):
            cls.stop.set()
            cls.source.join(_JOIN_TIMEOUT_S)
            raise unittest.SkipTest("the source daemon did not come up")
        if error := cls.out.get("error"):
            cls.stop.set()
            cls.source.join(_JOIN_TIMEOUT_S)
            raise AssertionError(f"the source daemon failed to pack: {error}")

    @classmethod
    def tearDownClass(cls):
        cls.stop.set()
        cls.source.join(_JOIN_TIMEOUT_S)
        if cls.source.is_alive():
            cls.source.terminate()
        cls._manager.shutdown()
        super().tearDownClass()

    def _connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_CONNECT_TIMEOUT_S)
        sock.connect(self.path)
        self.addCleanup(sock.close)
        return sock

    def _expected(self, name):
        return _weights(torch.device("xpu", DEST_DEVICE))[name][0]

    def test_the_source_identifies_itself_and_its_layout(self):
        identity = fetch_peer_identity(self._connect())
        self.assertEqual(identity.device_type, "xpu")
        self.assertEqual(identity.checkpoint_fingerprint, FINGERPRINT)
        self.assertEqual(identity.transport_backend, VMM_FD_BACKEND)
        self.assertEqual(identity.layout_version, LAYOUT_VERSION)
        self.assertEqual(identity.tp_size, 2)
        self.assertEqual(identity.pid, self.out["pid"])

    def test_a_bf16_shard_crosses_to_the_other_b60_byte_for_byte(self):
        """The destination ends up with the source's numbers, on its own device."""
        for name in (GATE, NORM):
            with self.subTest(tensor=name):
                owned = copy_peer_tensor(
                    self._connect(),
                    name,
                    device=torch.device("xpu", DEST_DEVICE),
                    checkpoint_fingerprint_=FINGERPRINT,
                )
                expected = self._expected(name)
                self.assertEqual(owned.device, torch.device("xpu", DEST_DEVICE))
                self.assertEqual(owned.dtype, torch.bfloat16)
                self.assertEqual(tuple(owned.shape), tuple(expected.shape))
                # Exact: every value is a small integer in both paths.
                self.assertTrue(torch.equal(owned, expected))

    def test_the_mapped_view_lands_on_the_destination_device(self):
        """A peer's allocation is mapped into *this* device's address space, so
        a kernel here can read it without the host ever seeing the bytes."""
        with peer_tensor(self._connect(), GATE) as mapped:
            self.assertEqual(mapped.device, torch.device("xpu", DEST_DEVICE))
            total = mapped.to(torch.int32).sum().item()
        expected = self._expected(GATE).to(torch.int32).sum().item()
        self.assertEqual(total, expected)

    def test_the_destination_copy_is_its_own_memory(self):
        """It must not alias the peer, or the source could change it underneath
        and unmapping would leave the destination holding freed memory."""
        with peer_tensor(self._connect(), NORM) as mapped:
            owned = torch.empty_like(mapped, device=torch.device("xpu", DEST_DEVICE))
            owned.copy_(mapped)
            torch.xpu.synchronize(DEST_DEVICE)
            self.assertNotEqual(owned.data_ptr(), mapped.data_ptr())
        self.assertTrue(torch.equal(owned, self._expected(NORM)))

    def test_a_tensor_the_source_does_not_hold_is_refused(self):
        with self.assertRaises(PeerShardUnavailableError):
            copy_peer_tensor(
                self._connect(),
                "model.layers.99.absent.weight",
                device=torch.device("xpu", DEST_DEVICE),
            )

    def test_a_shape_the_source_does_not_hold_is_refused(self):
        with self.assertRaises(PeerShardMismatchError):
            copy_peer_tensor(
                self._connect(),
                GATE,
                device=torch.device("xpu", DEST_DEVICE),
                expect={"shape": [1, 1]},
            )

    def test_another_checkpoint_is_refused_before_anything_is_mapped(self):
        """Serving here would hand over another model's numbers."""
        with self.assertRaises(PeerShardMismatchError):
            copy_peer_tensor(
                self._connect(),
                GATE,
                device=torch.device("xpu", DEST_DEVICE),
                checkpoint_fingerprint_="sha256:a-different-model",
            )

    def test_a_refused_fetch_costs_no_descriptor(self):
        before = _open_fds()
        for _ in range(6):
            with self.assertRaises(PeerShardUnavailableError):
                copy_peer_tensor(
                    self._connect(), "absent", device=torch.device("xpu", DEST_DEVICE)
                )
        self.assertLessEqual(_open_fds(), before + 8)  # the sockets themselves

    def test_a_successful_fetch_releases_its_mapping(self):
        """Repeated fetches must not accumulate mappings or descriptors."""
        before = _open_fds()
        for _ in range(6):
            owned = copy_peer_tensor(
                self._connect(), NORM, device=torch.device("xpu", DEST_DEVICE)
            )
            self.assertTrue(torch.equal(owned, self._expected(NORM)))
        self.assertLessEqual(_open_fds(), before + 8)

    def test_concurrent_fetches_all_get_the_right_bytes(self):
        """Several in-flight requests must not cross-contaminate."""
        socks = [self._connect() for _ in range(4)]
        names = [GATE, NORM, GATE, NORM]
        owned = [
            copy_peer_tensor(
                sock, name, device=torch.device("xpu", DEST_DEVICE)
            )
            for sock, name in zip(socks, names)
        ]
        for name, tensor in zip(names, owned):
            self.assertTrue(torch.equal(tensor, self._expected(name)))

    def test_the_source_reported_no_serve_error(self):
        self.assertIsNone(self.out.get("serve_error"))
        self.assertGreaterEqual(self.out["num_allocations"], 1)


@requires_two_devices
class TestTheCopyOutlivesTheSource(CustomTestCase):
    """A destination daemon must still hold its weights after the source exits.

    This is what makes a peer fetch worth doing: the point is to stop depending
    on the process that had the weights first.
    """

    def test_the_fetched_weights_survive_the_source_exiting(self):
        torch.xpu.set_device(DEST_DEVICE)
        context = mp.get_context("spawn")
        manager = context.Manager()
        out = manager.dict()
        ready = context.Event()
        stop = context.Event()
        directory = tempfile.mkdtemp(prefix="peer-xpu-exit-")
        path = os.path.join(directory, "source.sock")
        source = context.Process(
            target=_source_daemon, args=(path, out, ready, stop), daemon=True
        )
        source.start()
        try:
            if not ready.wait(_CONNECT_TIMEOUT_S):
                raise unittest.SkipTest("the source daemon did not come up")
            self.assertIsNone(out.get("error"))

            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(_CONNECT_TIMEOUT_S)
            sock.connect(path)
            try:
                owned = copy_peer_tensor(
                    sock, GATE, device=torch.device("xpu", DEST_DEVICE)
                )
            finally:
                sock.close()

            stop.set()
            source.join(_JOIN_TIMEOUT_S)
            self.assertFalse(source.is_alive())
        finally:
            stop.set()
            source.join(_JOIN_TIMEOUT_S)
            if source.is_alive():
                source.terminate()
            manager.shutdown()

        # The source is gone. A kernel over the copy still has to work and the
        # numbers still have to be the source's.
        expected = _weights(torch.device("xpu", DEST_DEVICE))[GATE][0]
        self.assertTrue(torch.equal(owned, expected))
        self.assertEqual(
            owned.to(torch.int32).sum().item(),
            expected.to(torch.int32).sum().item(),
        )


if __name__ == "__main__":
    unittest.main()
