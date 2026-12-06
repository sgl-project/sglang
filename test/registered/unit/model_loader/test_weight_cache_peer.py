"""A running engine as a snapshot source (#50943 B5) and the peer transport
(#50943 A3), on the CPU: a seed loads from a checkpoint and publishes; a fork
copies the seed's storages and installs them. load-diff, the validator, the
vote and the registry are the real ones. The checkpoint load is a stand-in, and
so is the TransferEngine: it copies between addresses of this process. So is
an NCCL group: what its rank 0 broadcasts, its other rank receives."""

import ctypes
import queue
import socket
import threading
import time
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import requests
import torch
from torch import nn
from transformers import PretrainedConfig

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.environ import envs
from sglang.srt.model_executor.model_runner_components import load_model_utils
from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.srt.model_loader import remote_instance_weight_loader_utils as ri_utils
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import config as config_mod
from sglang.srt.weight_cache import coordinator as peer_coordinator
from sglang.srt.weight_cache import peer, snapshot_loader
from sglang.srt.weight_cache.load_diff_format import storage_digests
from sglang.srt.weight_cache.peer import (
    NcclLink,
    PeerRegistry,
    PeerSnapshotLoader,
    PeerTransport,
    RegistryClient,
)
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.snapshot_loader import (
    Pending,
    SnapshotSettings,
    WeightsOrigin,
    write_rejection,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_CPU = DeviceConfig("cpu")
_REV = "m@" + "a" * 40
_G, _T, _V = "a" * 64, "d" * 64, "1" * 64


class _Engine:
    """Stands in for Mooncake's TransferEngine inside one process: a read copies
    bytes between two addresses, and only between registered regions."""

    def __init__(self, engines, session):
        self.registered, self.reads, self.fail = {}, 0, False
        self._engines = engines
        engines[session] = self

    def register_memory(self, address, capacity, *args):
        if self.fail:
            return -1
        self.registered[address] = capacity
        return 0

    def unregister_memory(self, address):
        self.registered.pop(address, None)
        return 0

    def _holds(self, address, length):
        return any(
            base <= address and address + length <= base + capacity
            for base, capacity in self.registered.items()
        )

    def batch_transfer_sync_read(self, session, buffers, peers, lengths, *args):
        seed = self._engines[session]
        self.reads += 1
        for buffer, source, length in zip(buffers, peers, lengths):
            if not (self._holds(buffer, length) and seed._holds(source, length)):
                return -1
            ctypes.memmove(buffer, source, length)
        return 0


class _Client(RegistryClient):
    """The registry without HTTP. ``allowed``: what a seed's HTTP server passes
    on for a fork. A registry of None is an engine that has none (404)."""

    def __init__(self, registry, *, allowed=None, protocols=None):
        super().__init__(
            "http://unused",
            method="PUT",
            **({} if protocols is None else {"protocols": protocols}),
        )
        self.registry, self.allowed = registry, allowed

    def _call(self, action, *, absent_ok=False, **fields):
        if self.registry is None:
            if absent_ok:
                return None
            raise RuntimeError(f"snapshot registry {action}: 404")
        assert self.allowed is None or action in self.allowed, action
        return self.registry.handle(action, fields)


class _Wire:
    """Stands in for the NCCL group of a seed's rank and a fork's rank, and for
    the two requests a fork makes of its seed. ``send`` is what the seed does
    when it is asked to send: it runs in the thread of that request, as the
    seed's scheduler runs beside the fork."""

    def __init__(self, test, *, send, tp_rank=0, refuse=None):
        # The group, as each side holds it.
        self.seed = SimpleNamespace(rank=lambda: 0)
        self.fork = SimpleNamespace(rank=lambda: 1)
        self.asked, self.order, self.destroyed, self.clients = [], [], [], []
        self._sent = queue.Queue()
        self._send, self._refuse = send, refuse
        self.link = NcclLink(
            LoadConfig(
                remote_instance_weight_loader_seed_instance_ip="10.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=[41000, 41001],
                tp_rank=tp_rank,
            ),
            gpu_id=0,
        )
        for patcher in (
            mock.patch.object(torch.distributed, "broadcast", self._broadcast),
            mock.patch.object(
                torch.distributed, "destroy_process_group", self.destroyed.append
            ),
            mock.patch.object(
                NcclLink, "_join", lambda link, client, device: self.fork
            ),
            mock.patch.object(
                ri_utils,
                "trigger_init_weights_send_group_for_remote_instance_request",
                self._init,
            ),
            mock.patch.object(
                ri_utils, "trigger_transferring_weights_request", self._transfer
            ),
        ):
            patcher.start()
            test.addCleanup(patcher.stop)

    def _broadcast(self, tensor, src, group):
        assert src == 0
        if group is self.seed:
            self._sent.put(tensor.clone())
        else:
            arrived = self._sent.get(timeout=20)
            assert arrived.numel() == tensor.numel(), (arrived.numel(), tensor.numel())
            self.order.append(tensor.numel())
            tensor.copy_(arrived)

    def _init(self, ip, port, ports, client_id):
        self.asked.append(("init", ip, port, tuple(ports), None))
        self.clients.append(client_id)
        if self._refuse == "init":
            raise RuntimeError("400 Client Error")

    def _transfer(self, ip, port, ports, client_id, snapshot_version=None):
        self.asked.append(("send", ip, port, tuple(ports), snapshot_version))
        self._send(snapshot_version)


class _Ranks:
    """Two ranks of a fork as a vote sees them; the peer casts ``peer``."""

    def __init__(self, *, rank, peer):
        self.rank_in_group, self.world_size = rank, 2
        self.ranks, self.cpu_group = [0, 1], object()
        self._peer = peer

    def barrier(self):
        pass

    def all_gather_object(self, obj):
        gathered = [self._peer]
        gathered.insert(self.rank_in_group, obj)
        return gathered


class TestPeerRegistry(CustomTestCase):
    def test_a_version_is_visible_from_its_commit_to_its_revocation(self):
        registry = PeerRegistry()
        self.assertEqual(registry.lookup(_T, _G), ("miss", None))
        registry.stage(_T, _V, b"manifest")
        self.assertEqual(registry.lookup(_T, _G), ("miss", None))  # staged only
        registry.announce(_G, _V)
        self.assertEqual(registry.lookup(_T, _G), ("found", b"manifest"))
        self.assertEqual(registry.lookup("another rank", _G), ("miss", None))
        registry.announce(_G, _V)  # idempotent
        with self.assertRaisesRegex(RuntimeError, "another version"):
            registry.announce(_G, "2" * 64)
        registry.retract(_G, _V)
        self.assertEqual(registry.lookup(_T, _G), ("miss", None))
        with self.assertRaisesRegex(RuntimeError, "revoked"):
            registry.announce(_G, _V)

    def test_a_fork_waits_only_while_an_owner_is_loading(self):
        registry = PeerRegistry()
        registry.begin()
        self.assertEqual(registry.lookup(_T, _G), ("pending", None))
        registry.settle()
        self.assertEqual(registry.lookup(_T, _G), ("miss", None))
        registry.settle()  # never below none
        registry.begin()
        self.assertEqual(registry.lookup(_T, _G)[0], "pending")

    def test_a_lease_is_given_only_on_a_visible_version_and_lapses(self):
        registry = PeerRegistry()
        self.assertIsNone(registry.lease(_V))
        registry.stage(_T, _V, b"m")
        registry.announce(_G, _V)
        lease = registry.lease(_V)
        self.assertEqual(registry.active_leases(_V), 1)
        registry.retract(_G, _V)
        self.assertIsNone(registry.lease(_V))  # none after the revocation
        self.assertEqual(registry.active_leases(_V), 1)  # the one out stays
        registry.release(lease)
        self.assertEqual(registry.active_leases(_V), 0)
        # A fork that died: its lease lapses.
        registry2 = PeerRegistry()
        registry2.stage(_T, _V, b"m")
        registry2.announce(_G, _V)
        registry2.lease(_V, ttl=0.0)
        self.assertEqual(registry2.active_leases(_V), 0)

    def test_requests_and_the_policy_namespace(self):
        registry = PeerRegistry()
        client = _Client(registry)
        client.stage(_T, _V, b"\x00manifest\xff")
        client.announce(_G, _V)
        self.assertEqual(client.lookup(_T, _G), ("found", b"\x00manifest\xff"))
        # A reader under another snapshot policy finds nothing.
        other = _Client(registry)
        other._policy = "f" * 16
        self.assertEqual(other.lookup(_T, _G), ("miss", None))
        # An engine without the registry, or of another protocol: a miss.
        self.assertEqual(_Client(None).lookup(_T, _G), ("miss", None))
        other_protocol = (
            peer.PEER_PROTOCOL - 1
        )  # a seed that sends no snapshot over NCCL
        with mock.patch.object(peer, "PEER_PROTOCOL", other_protocol):
            answer = registry.handle("lookup", {"tag": "x", "group_tag": "y"})
        self.assertEqual(answer["protocol"], other_protocol)
        with mock.patch.object(
            registry, "handle", return_value={**answer, "status": "found"}
        ):
            self.assertEqual(client.lookup(_T, _G), ("miss", None))
        with self.assertRaisesRegex(ValueError, "not a snapshot registry action"):
            registry.handle("drop", {})
        with self.assertRaisesRegex(RuntimeError, "no longer publishes"):
            client.lease("2" * 64)

    def test_the_registry_over_the_bootstrap_server(self):
        try:
            from sglang.srt.entrypoints.engine_info_bootstrap_server import (
                EngineInfoBootstrapServer,
            )
        except ImportError as e:  # no HTTP stack in this environment
            self.skipTest(str(e))
        import requests

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = EngineInfoBootstrapServer(host="127.0.0.1", port=port)
        self.addCleanup(server.close)
        deadline = time.time() + 20
        while True:
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                    break
            except requests.exceptions.RequestException:
                pass
            self.assertLess(time.time(), deadline, "the bootstrap server did not start")
            time.sleep(0.1)
        client = RegistryClient(f"http://127.0.0.1:{port}/snapshot", method="PUT")
        client.begin()
        self.assertEqual(client.lookup(_T, _G), ("pending", None))
        client.stage(_T, _V, b"\x00manifest\xff")
        client.announce(_G, _V)
        client.settle()
        self.assertEqual(client.lookup(_T, _G), ("found", b"\x00manifest\xff"))
        lease = client.lease(_V)
        self.assertEqual(client.active_leases(_V), 1)
        client.release(lease)
        self.assertEqual(client.active_leases(_V), 0)
        client.retract(_G, _V)
        self.assertEqual(client.lookup(_T, _G), ("miss", None))
        with self.assertRaisesRegex(RuntimeError, "409.*revoked"):
            client.announce(_G, _V)
        client.withdraw(_T, _V)
        # A path this server does not have: an engine without the registry.
        absent = RegistryClient(f"http://127.0.0.1:{port}/absent", method="PUT")
        self.assertEqual(absent.lookup(_T, _G), ("miss", None))


class TestPeerProtocols(CustomTestCase):
    def test_a_fork_requires_exact_peer_protocol(self):
        class SeedOfOtherProtocol(PeerRegistry):
            def handle(self, action, fields):
                answer = super().handle(action, fields)
                if action == "lookup":
                    answer["protocol"] = peer.PEER_PROTOCOL + 1
                return answer

        registry = SeedOfOtherProtocol()
        client = _Client(registry)
        registry.stage(client._tag(_T), _V, b"manifest")
        registry.announce(client._tag(_G), _V)
        self.assertEqual(client.lookup(_T, _G), ("miss", None))

    def test_a_seed_keeps_the_layouts_it_serves_after_a_withdrawal(self):
        registry = PeerRegistry()
        wire = {"role": "target", "dtype": "torch.bfloat16"}
        manifest = SnapshotManifest(
            version=_V,
            spec_digest=_T,
            storages={},
            load_diff=b"",
            policy_digest=b"",
            attestation=b"",
            source={"wire": wire},
        )
        registry.stage(_T, _V, msgspec.msgpack.encode(manifest))
        registry.announce(_G, _V)
        registry.retract(_G, _V)
        registry.withdraw(_T, _V)
        self.assertEqual(registry.lookup(_T, _G), ("miss", None))
        self.assertEqual(registry.serving_wires(), [wire])
        client = _Client(registry, allowed=peer.FORK_ACTIONS)
        self.assertEqual(client.serving_wires(), [wire])


def _digest(tensor):
    return "blake3:" + storage_digests([tensor])[0].hex()


class TestPeerTransport(CustomTestCase):
    def setUp(self):
        self.engines = {}
        self.seed = _Engine(self.engines, "seed:1")
        self.fork = _Engine(self.engines, "fork:1")
        self.registry = PeerRegistry()
        self.storages = {
            "a": torch.arange(5, dtype=torch.uint8),
            "b": torch.arange(16, dtype=torch.uint8) * 3,
            "c": torch.full((3,), 9, dtype=torch.uint8),
            "empty": torch.empty(0, dtype=torch.uint8),
        }
        self.owner = PeerTransport(self.seed, "seed:1", _Client(self.registry))
        self.reader = PeerTransport(
            self.fork, "fork:1", _Client(self.registry, allowed=peer.FORK_ACTIONS)
        )

    def _publish(self, *, digests=True):
        source = self.owner.publish(storages=self.storages)
        self.owner.version = _V
        self.registry.stage(_T, _V, b"")
        self.registry.announce(_G, _V)
        return SnapshotManifest(
            version=_V,
            spec_digest=_T,
            storages={
                name: StorageMeta(
                    nbytes=t.numel(),
                    device="cpu",
                    digest=_digest(t) if digests and t.numel() else None,
                )
                for name, t in self.storages.items()
            },
            load_diff=b"",
            policy_digest=b"",
            attestation=b"",
            source=source,
        )

    def test_a_fork_reads_the_seeds_memory_through_one_buffer(self):
        manifest = self._publish()
        self.assertTrue(self.owner.owner_shares)
        self.assertFalse(self.owner.zero_copy)
        self.assertEqual(len(self.seed.registered), 3)  # not the empty one
        self.assertEqual(manifest.source["regions"]["empty"], 0)
        # What was published stays alive, whatever the engine does with its
        # modules afterwards.
        self.assertEqual(len(self.owner._kept), len(self.storages))
        # A buffer smaller than a storage: it arrives a piece at a time, in
        # several reads, through one registration.
        with mock.patch.object(peer, "_STAGING_BYTES", 8):
            out = self.reader.fetch(manifest=manifest, device=torch.device("cpu"))
        self.assertEqual(set(out), set(self.storages))
        for name, expected in self.storages.items():
            self.assertTrue(torch.equal(out[name], expected), name)
            self.assertEqual(out[name].storage_offset(), 0)
            if expected.numel():  # a storage of its own, not the owner's
                self.assertEqual(out[name].untyped_storage().nbytes(), expected.numel())
                self.assertNotEqual(out[name].data_ptr(), expected.data_ptr())
        self.assertGreater(self.fork.reads, 1)
        self.assertEqual(self.fork.registered, {})  # the buffer is given back
        self.assertEqual(self.registry.active_leases(_V), 0)  # and the lease
        self.owner.close()  # discarded, not withdrawn
        self.assertEqual(self.seed.registered, {})
        self.assertEqual(self.owner._kept, {})
        self.assertFalse(self.owner.holds_memory)
        # More of the source, computed at publish.
        other = PeerTransport(
            self.seed,
            "seed:1",
            _Client(self.registry),
            extra_source=lambda: {"packings": {"layer": "abc"}},
        )
        self.assertEqual(
            other.publish(storages=self.storages)["packings"], {"layer": "abc"}
        )

    def test_what_a_fetch_refuses(self):
        manifest = self._publish()
        cpu = torch.device("cpu")
        # Bytes that are not what the seed exported.
        self.storages["b"][0] += 1
        with self.assertRaisesRegex(
            RuntimeError, r"not what the seed exported: \['b'\]"
        ):
            self.reader.fetch(manifest=manifest, device=cpu)
        self.assertEqual(self.registry.active_leases(_V), 0)
        self.storages["b"][0] -= 1
        # A buffer the engine cannot register, a read it cannot make.
        self.fork.fail = True
        with self.assertRaisesRegex(RuntimeError, "could not register"):
            self.reader.fetch(manifest=manifest, device=cpu)
        self.fork.fail = False
        self.seed.registered.clear()
        with self.assertRaisesRegex(RuntimeError, "could not read"):
            self.reader.fetch(manifest=manifest, device=cpu)
        self.assertEqual(self.fork.registered, {})
        # Another kind of snapshot, or regions that are not the manifest's.
        for source, message in (
            ({**manifest.source, "kind": "store"}, "not a snapshot this peer"),
            ({**manifest.source, "backend": "nccl"}, "not a snapshot this peer"),
            ({**manifest.source, "regions": {"a": 1}}, "regions are not"),
            ({**manifest.source, "session": ""}, "names no TransferEngine"),
            (
                {**manifest.source, "regions": {**manifest.source["regions"], "a": 0}},
                "storage a: no region",
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, message):
                self.reader.fetch(
                    manifest=SnapshotManifest(
                        **{
                            **{
                                f: getattr(manifest, f)
                                for f in manifest.__struct_fields__
                            },
                            "source": source,
                        }
                    ),
                    device=cpu,
                )
        # A version withdrawn after the fork found it.
        self.registry.retract(_G, _V)
        with self.assertRaisesRegex(RuntimeError, "no longer publishes"):
            self.reader.fetch(manifest=manifest, device=cpu)
        # No TransferEngine at all.
        with self.assertRaisesRegex(RuntimeError, "No TransferEngine"):
            PeerTransport(None, "", _Client(self.registry)).fetch(
                manifest=manifest, device=cpu
            )

    def test_a_publication_the_engine_refuses_registers_nothing_for_good(self):
        self.seed.fail = True
        with self.assertRaisesRegex(RuntimeError, "storage a: .*could not register"):
            self.owner.publish(storages=self.storages)
        self.seed.fail = False
        self.owner.publish(storages=self.storages)
        self.owner.close()
        self.owner.close()  # idempotent
        self.assertEqual(self.seed.registered, {})

    def test_an_owner_waits_for_the_fetches_in_flight(self):
        self._publish()
        lease = self.registry.lease(_V)
        self.registry.retract(_G, _V)
        tic = time.monotonic()
        self.assertFalse(self.owner.drain(timeout=0.3))
        self.assertGreaterEqual(time.monotonic() - tic, 0.3)
        self.registry.release(lease)
        self.assertTrue(self.owner.drain(timeout=0.3))
        # Withdrawn: the memory stays registered for forks that read this seed
        # parameter by parameter.
        self.owner.close()
        self.assertEqual(len(self.seed.registered), 3)
        self.assertTrue(self.owner.holds_memory)
        # Nobody reads the published bytes any more: what the model replaced
        # since is not kept alive.
        self.assertEqual(self.owner._kept, {})
        # A transport that published nothing has nobody to wait for.
        self.assertTrue(
            PeerTransport(self.seed, "seed:1", _Client(self.registry)).drain(timeout=0)
        )

    def _over_nccl(self, **wire):
        """A fork's transport whose seed is ``self.owner``, asked over NCCL."""
        cpu = torch.device("cpu")
        wire = _Wire(
            self,
            send=lambda version: self.owner.send(group=wire.seed, device=cpu),
            **wire,
        )
        reader = PeerTransport(
            None,  # no TransferEngine in the fork
            "",
            _Client(self.registry, allowed=peer.FORK_ACTIONS),
            link=wire.link,
        )
        return wire, reader

    def test_a_seed_sends_what_it_published_to_a_fork_over_nccl(self):
        manifest = self._publish()
        wire, reader = self._over_nccl()
        with self.assertLogs(peer.logger, "INFO") as logs:
            out = reader.fetch(manifest=manifest, device=torch.device("cpu"))
        self.assertEqual(set(out), set(self.storages))
        for name, expected in self.storages.items():
            self.assertTrue(torch.equal(out[name], expected), name)
            if expected.numel():  # a storage of its own, not the owner's
                self.assertNotEqual(out[name].data_ptr(), expected.data_ptr())
        # The group carries bytes without names: both sides go by name, and
        # leave out the empty storage.
        self.assertEqual(wire.order, [5, 16, 3])
        # The fork's rank 0 asked the seed to build its side and to send this
        # version; the fork read nothing through a TransferEngine.
        requests_made = [(what, version) for what, *_, version in wire.asked]
        self.assertEqual(requests_made, [("init", None), ("send", _V)])
        self.assertEqual(wire.asked[0][1:4], ("10.0.0.1", 30000, (41000, 41001)))
        self.assertEqual(self.fork.reads, 0)
        self.assertEqual(wire.destroyed, [wire.fork])  # the group is given back
        self.assertEqual(self.registry.active_leases(_V), 0)  # and the lease
        self.assertIn("over nccl", logs.output[-1])
        self.assertFalse(reader.zero_copy)

    def test_only_the_forks_first_rank_asks_the_seed(self):
        manifest = self._publish()
        wire, reader = self._over_nccl(tp_rank=1)
        # Rank 0 of the fork asked for every rank: the seed's rank sends.
        sender = threading.Thread(
            target=lambda: self.owner.send(group=wire.seed, device=torch.device("cpu"))
        )
        sender.start()
        out = reader.fetch(manifest=manifest, device=torch.device("cpu"))
        sender.join()
        self.assertEqual(wire.asked, [])
        self.assertTrue(torch.equal(out["b"], self.storages["b"]))

    def test_no_rank_asks_the_seed_unless_every_rank_of_the_fork_was_admitted(self):
        manifest = self._publish()
        cpu = torch.device("cpu")
        wire, reader = self._over_nccl()
        # The other rank's lease was refused (the seed withdrew in between):
        # this rank, admitted, gives its lease back and nobody asks the seed.
        refused = peer_coordinator._cast(
            peer_coordinator.Ballot(error="RuntimeError('no longer publishes')")
        )
        with self.assertRaisesRegex(peer_coordinator.VoteError, "no longer publishes"):
            reader.admit(
                manifest=manifest, device=cpu, group=_Ranks(rank=0, peer=refused)
            )
        self.assertEqual(self.registry.active_leases(_V), 0)
        self.assertEqual(wire.asked, [])
        # Every rank admitted: each names the transfer as the first rank does.
        first = peer_coordinator._cast(
            peer_coordinator.Ballot(payload=b"rank0-transfer")
        )
        wire, reader = self._over_nccl(tp_rank=1)
        reader.admit(manifest=manifest, device=cpu, group=_Ranks(rank=1, peer=first))
        self.assertEqual(reader._transfer_id, "rank0-transfer")
        self.assertEqual(self.registry.active_leases(_V), 1)  # held until it read
        sender = threading.Thread(
            target=lambda: self.owner.send(group=wire.seed, device=cpu)
        )
        sender.start()
        out = reader.fetch(manifest=manifest, device=cpu)
        sender.join()
        self.assertTrue(torch.equal(out["b"], self.storages["b"]))
        self.assertEqual(self.registry.active_leases(_V), 0)
        # The first rank asks the seed under its own id, a new one per transfer.
        wire, reader = self._over_nccl()
        other = peer_coordinator._cast(
            peer_coordinator.Ballot(payload=b"rank1-transfer")
        )
        reader.admit(manifest=manifest, device=cpu, group=_Ranks(rank=0, peer=other))
        reader.fetch(manifest=manifest, device=cpu)
        self.assertEqual(wire.clients, [reader._transfer_id])
        self.assertNotEqual(reader._transfer_id, "rank1-transfer")

    def test_an_admission_a_rank_does_not_use_gives_its_lease_back(self):
        manifest = self._publish()
        cpu = torch.device("cpu")
        ok = peer_coordinator._cast(peer_coordinator.Ballot(payload=b"id"))
        # A source this rank cannot read is refused at the admission vote,
        # before it holds a lease.
        _, reader = self._over_nccl()
        fields = {f: getattr(manifest, f) for f in manifest.__struct_fields__}
        other = SnapshotManifest(**{**fields, "source": {"kind": "store"}})
        with self.assertRaisesRegex(peer_coordinator.VoteError, "not a snapshot"):
            reader.admit(manifest=other, device=cpu, group=_Ranks(rank=0, peer=ok))
        self.assertEqual(self.registry.active_leases(_V), 0)
        # Admitted, then closed without its transfer (the load stopped).
        _, reader = self._over_nccl()
        reader.admit(manifest=manifest, device=cpu, group=_Ranks(rank=0, peer=ok))
        self.assertEqual(self.registry.active_leases(_V), 1)
        reader.close()
        self.assertEqual(self.registry.active_leases(_V), 0)

    def test_a_failed_join_surfaces_the_seeds_refusal_and_releases_lease(self):
        manifest = self._publish()
        _, reader = self._over_nccl(refuse="init")

        def fail_join(link, client, device):
            time.sleep(0.05)  # let the init request fail first
            raise RuntimeError("timed out")

        with mock.patch.object(NcclLink, "_join", fail_join):
            with self.assertRaisesRegex(
                RuntimeError, "the seed refused this fork's transfer"
            ):
                reader.fetch(manifest=manifest, device=torch.device("cpu"))
        self.assertEqual(self.registry.active_leases(_V), 0)

    def test_what_a_fetch_over_nccl_refuses(self):
        manifest = self._publish()
        cpu = torch.device("cpu")
        # A seed that published through anything is sent from; another kind
        # of snapshot is not this transport's.
        wire, reader = self._over_nccl()
        fields = {f: getattr(manifest, f) for f in manifest.__struct_fields__}
        other = {**manifest.source, "backend": "nccl", "regions": None, "session": ""}
        out = reader.fetch(
            manifest=SnapshotManifest(**{**fields, "source": other}), device=cpu
        )
        self.assertTrue(torch.equal(out["a"], self.storages["a"]))
        with self.assertRaisesRegex(RuntimeError, "not a snapshot this peer"):
            reader.fetch(
                manifest=SnapshotManifest(
                    **{**fields, "source": {**manifest.source, "kind": "store"}}
                ),
                device=cpu,
            )
        # Bytes that are not what the seed exported.
        self.storages["b"][0] += 1
        with self.assertRaisesRegex(
            RuntimeError, r"not what the seed exported: \['b'\]"
        ):
            reader.fetch(manifest=manifest, device=cpu)
        self.storages["b"][0] -= 1
        self.assertEqual(self.registry.active_leases(_V), 0)
        # A request the seed refused, though the storages arrived.
        wire, reader = self._over_nccl(refuse="init")
        with self.assertRaisesRegex(RuntimeError, "the seed refused a request"):
            reader.fetch(manifest=manifest, device=cpu)
        self.assertEqual(wire.destroyed, [wire.fork])
        self.assertEqual(self.registry.active_leases(_V), 0)
        # A version withdrawn after the fork found it: nothing is asked.
        wire, reader = self._over_nccl()
        self.registry.retract(_G, _V)
        with self.assertRaisesRegex(RuntimeError, "no longer publishes"):
            reader.fetch(manifest=manifest, device=cpu)
        self.assertEqual(wire.asked, [])
        # A seed that closed its publication keeps nothing to send.
        self.owner.close()
        with self.assertRaisesRegex(RuntimeError, "no longer keeps"):
            self.owner.send(group=wire.seed, device=cpu)


class _NixlAgent:
    """Stands in for nixl._api.nixl_agent: a READ copies host memory."""

    agents: dict = {}
    fail = None  # "post" or "state"

    def __init__(self, name, config):
        self.name, self.config = name, config
        self.registered, self.deregistered, self.released = [], [], []
        self.remotes, self.reads = {}, []
        _NixlAgent.agents[name] = self

    def register_memory(self, regions, kind):
        descs = (kind, tuple(regions))
        self.registered.append(descs)
        return descs

    def deregister_memory(self, descs):
        self.deregistered.append(descs)

    def get_agent_metadata(self):
        return b"agent:" + self.name.encode()

    def add_remote_agent(self, metadata):
        name = metadata.decode().split(":", 1)[1]
        self.remotes[name] = metadata
        return name

    def remove_remote_agent(self, name):
        self.remotes.pop(name)

    def get_xfer_descs(self, descs, kind):
        return (kind, tuple(descs))

    def initialize_xfer(self, op, local, remote, agent):
        self.reads.append((op, local, remote, agent))
        return len(self.reads)

    def transfer(self, handle):
        if _NixlAgent.fail == "post":
            return "ERR"
        import ctypes

        _, local, remote, _ = self.reads[handle - 1]
        for (dst, n, _), (src, m, _) in zip(local[1], remote[1]):
            assert n == m
            ctypes.memmove(dst, src, n)
        return "PROC"

    def check_xfer_state(self, handle):
        if _NixlAgent.fail == "hang":
            return "PROC"  # still moving bytes
        return "ERR" if _NixlAgent.fail == "state" else "DONE"

    def release_xfer_handle(self, handle):
        self.released.append(handle)


def _install_fake_nixl(test, *, seed_registers=True):
    """Makes nixl._api the stand-in for the rest of ``test``, with no agent yet;
    a seed registers with it if ``seed_registers``."""
    _NixlAgent.agents, _NixlAgent.fail = {}, None
    test.enterContext(envs.SGLANG_WEIGHT_CACHE_PEER_NIXL.override(seed_registers))
    fake = SimpleNamespace(
        nixl_agent=_NixlAgent, nixl_agent_config=lambda **kwargs: kwargs
    )
    for patcher in (
        mock.patch.dict(sys.modules, {"nixl": SimpleNamespace(), "nixl._api": fake}),
        mock.patch.dict(peer._NIXL, clear=True),
    ):
        patcher.start()
        test.addCleanup(patcher.stop)
    return fake


class TestPeerTransportOverNixl(CustomTestCase):
    """#50943 A3: a fork reads its seed's storages over NIXL (one READ)."""

    _publish = TestPeerTransport._publish

    def setUp(self):
        TestPeerTransport.setUp(self)
        self.fake = _install_fake_nixl(self)
        self.reader = PeerTransport(
            None,
            "",
            _Client(self.registry, allowed=peer.FORK_ACTIONS),
            nixl=True,
        )

    def test_a_fork_reads_the_seeds_memory_over_nixl(self):
        manifest = self._publish()
        nixl = manifest.source["nixl"]
        self.assertEqual(set(nixl["regions"]), {"a", "b", "c"})  # not the empty one
        (agent,) = _NixlAgent.agents.values()
        self.assertEqual(len(agent.registered), 1)  # one registration of host memory
        out = self.reader.fetch(manifest=manifest, device=torch.device("cpu"))
        for name, expected in self.storages.items():
            self.assertTrue(torch.equal(out[name], expected), name)
            if expected.numel():
                self.assertNotEqual(out[name].data_ptr(), expected.data_ptr())
        (op, local, remote, seed) = agent.reads[0]
        self.assertEqual(
            (op, seed, local[0], remote[0]), ("READ", agent.name, "DRAM", "DRAM")
        )
        # Everything the read set up is torn down, and the lease is given back.
        self.assertEqual(agent.released, [1])
        self.assertEqual(len(agent.deregistered), 1)
        self.assertEqual(agent.remotes, {})
        self.assertEqual(self.registry.active_leases(_V), 0)
        self.owner.close()
        self.assertEqual(len(agent.deregistered), 2)  # the seed's registration too

    def test_a_failed_nixl_read_stops_and_cleans_up(self):
        manifest = self._publish()
        (agent,) = _NixlAgent.agents.values()
        for fail, message in (("post", "post the read"), ("state", "failed to read")):
            _NixlAgent.fail = fail
            with self.subTest(fail=fail), self.assertRaisesRegex(RuntimeError, message):
                self.reader.fetch(manifest=manifest, device=torch.device("cpu"))
            self.assertEqual(agent.remotes, {})
            self.assertEqual(self.registry.active_leases(_V), 0)

    def test_a_read_that_does_not_settle_keeps_what_it_uses_and_its_lease(self):
        # The network may still write into the fork's storages and read the
        # seed's: nothing is given back, and the seed may not write yet.
        manifest = self._publish()
        (agent,) = _NixlAgent.agents.values()
        _NixlAgent.fail = "hang"
        unsettled = []
        with (
            mock.patch.object(peer, "_NIXL_READ_S", 0.05),
            mock.patch.object(peer, "_NIXL_SETTLE_S", 0.05),
            mock.patch.object(peer, "_NIXL_UNSETTLED", unsettled),
        ):
            with self.assertRaisesRegex(RuntimeError, "did not stop"):
                self.reader.fetch(manifest=manifest, device=torch.device("cpu"))
        self.assertEqual(self.registry.active_leases(_V), 1)
        self.assertEqual((agent.released, agent.deregistered), ([], []))
        self.assertEqual(list(agent.remotes), [agent.name])
        self.assertEqual(len(unsettled), 1)
        # The seed drains and finds the lease: it does not write.
        self.assertFalse(self.owner.drain(timeout=0.05))

    def test_changed_bytes_over_nixl_are_refused(self):
        manifest = self._publish()
        self.storages["b"][0] ^= 0xFF  # the seed's memory changed after publish
        with self.assertRaises(RuntimeError):
            self.reader.fetch(manifest=manifest, device=torch.device("cpu"))

    def test_a_seed_whose_nixl_fails_still_publishes_for_the_transfer_engine(self):
        self.fake.nixl_agent = mock.Mock(side_effect=RuntimeError("no UCX"))
        manifest = self._publish()
        self.assertNotIn("nixl", manifest.source)
        self.assertEqual(len(self.seed.registered), 3)
        # The first failure is kept: NIXL is not started again at each publication.
        with self.assertRaisesRegex(RuntimeError, "no UCX"):
            peer._nixl_agent()
        self.assertEqual(self.fake.nixl_agent.call_count, 1)

    def test_a_seed_that_cannot_finish_with_nixl_gives_back_what_it_registered(self):
        with mock.patch.object(
            _NixlAgent, "get_agent_metadata", side_effect=RuntimeError("no metadata")
        ):
            manifest = self._publish()
        self.assertNotIn("nixl", manifest.source)
        self.assertEqual(len(self.seed.registered), 3)
        (agent,) = _NixlAgent.agents.values()
        self.assertEqual(len(agent.registered), 1)
        self.assertEqual(agent.deregistered, agent.registered)
        self.assertEqual(self.owner._nixl_registered, [])

    def test_a_seed_registers_with_nixl_only_when_told_to(self):
        with envs.SGLANG_WEIGHT_CACHE_PEER_NIXL.override(False):
            manifest = self._publish()
        self.assertNotIn("nixl", manifest.source)
        self.assertEqual(_NixlAgent.agents, {})  # NIXL not even started
        with self.assertRaisesRegex(RuntimeError, "SGLANG_WEIGHT_CACHE_PEER_NIXL=1"):
            self.reader.fetch(manifest=manifest, device=torch.device("cpu"))

    def test_a_seed_without_nixl_is_not_read_over_nixl(self):
        with mock.patch.object(peer, "_nixl_agent", side_effect=ImportError):
            manifest = self._publish()
        self.assertNotIn("nixl", manifest.source)
        with self.assertRaisesRegex(RuntimeError, "published no NIXL regions"):
            self.reader.fetch(manifest=manifest, device=torch.device("cpu"))


class _Model(nn.Module):
    def __init__(self, config, quant_config=None, **kwargs):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.register_buffer("scale", torch.zeros(3))
        self.layout = "as built"

    def post_load_weights(self):
        self.layout = "post-processed"


def _load_checkpoint(loader, *, model_config, device_config):
    """Stands in for a checkpoint load: weights, then post-processing."""
    model = loader_mod._initialize_model(model_config, loader.load_config)
    with torch.no_grad():
        model.proj.weight.copy_(torch.arange(16.0).reshape(4, 4))
        model.scale.fill_(2.5)
    model.post_load_weights()
    return model


def _model_config():
    return SimpleNamespace(
        hf_config=PretrainedConfig(),
        model_path="m",
        revision=None,
        quantization=None,
        dtype=torch.float32,
        is_draft_model=False,
    )


class TestPeerSource(CustomTestCase):
    def setUp(self):
        self.engines = {}
        self.seed_engine = _Engine(self.engines, "seed:1")
        self.fork_engine = _Engine(self.engines, "fork:1")
        self.registry = PeerRegistry()
        self.seed_has_a_registry = True
        self.conflict = None  # a launch setting a snapshot does not take
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        for patcher in (
            mock.patch.object(
                loader_mod, "get_model_architecture", return_value=(_Model, "M")
            ),
            # The stand-in config has no model class: let it stand for a supported one.
            mock.patch.object(
                snapshot_loader, "_SNAPSHOT_MODEL_CLASSES", frozenset({""})
            ),
            mock.patch.object(
                snapshot_loader,
                "get_model_loader",
                side_effect=lambda cfg, _: loader_mod.DefaultModelLoader(cfg),
            ),
            mock.patch.object(
                loader_mod.DefaultModelLoader, "load_model", _load_checkpoint
            ),
            # A seed that publishes no snapshot is read the old way.
            mock.patch.object(
                loader_mod.RemoteInstanceModelLoader, "load_model", _load_checkpoint
            ),
            mock.patch.object(peer, "seed_registry", lambda: _Client(self.registry)),
            mock.patch.object(
                peer,
                "fork_registry",
                lambda load_config: _Client(
                    self.registry if self.seed_has_a_registry else None,
                    allowed=peer.FORK_ACTIONS,
                ),
            ),
            mock.patch.object(
                load_model_utils, "peer_snapshot_conflict", lambda: self.conflict
            ),
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                pp_rank=0,
                moe_dp_rank=0,
                moe_ep_rank=0,
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_moe_cp_size", return_value=1
            ),
        ):
            patcher.__enter__() if hasattr(patcher, "__enter__") else patcher.start()
            self.addCleanup(patcher.__exit__, None, None, None)

    def _seed(self, *, engine="seed"):
        return PeerSnapshotLoader(
            LoadConfig(
                load_format=LoadFormat.AUTO,
                remote_instance_weight_loader_transfer_engine=(
                    self.seed_engine if engine == "seed" else engine
                ),
                remote_instance_weight_loader_transfer_engine_session_id="seed:1",
            ),
            owner=True,
        )

    def _fork(self, backend="transfer_engine"):
        over_nccl = backend == "nccl"
        return PeerSnapshotLoader(
            LoadConfig(
                load_format=LoadFormat.REMOTE_INSTANCE,
                remote_instance_weight_loader_backend=backend,
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=1,
                remote_instance_weight_loader_send_weights_group_ports=(
                    [41000] if over_nccl else None
                ),
                remote_instance_weight_loader_transfer_engine=(
                    None if over_nccl else self.fork_engine
                ),
                remote_instance_weight_loader_transfer_engine_session_id=(
                    None if over_nccl else "fork:1"
                ),
                tp_rank=0,
            )
        )

    def _seed_asked_over_nccl(self, seed, loaded):
        """The seed's scheduler as a fork's request reaches it: its weight
        exporter, which already built its side of the send group."""
        exporter = WeightExporter(
            tp_rank=0,
            tp_size=1,
            gpu_id=0,
            get_model_path=lambda: "m",
            get_model=lambda: loaded,
            get_loader=lambda: seed,
        )
        answers = []

        def send(version):
            exporter._weights_send_group["send_weights_fork_41000_0"] = wire.seed
            answer = exporter.send_weights_to_remote_instance(
                "127.0.0.1", "41000", "send_weights_fork", snapshot_version=version
            )
            answers.append(answer)
            if not answer[0]:
                raise RuntimeError(f"400 Client Error: {answer[1]}")

        wire = _Wire(self, send=send)
        for patcher in (
            mock.patch.object(peer, "NcclLink", lambda *args, **kwargs: wire.link),
            mock.patch.object(
                WeightExporter, "_group_device", lambda self: torch.device("cpu")
            ),
            mock.patch.object(torch.distributed, "is_initialized", lambda: True),
            mock.patch.object(
                torch.distributed.distributed_c10d,
                "destroy_process_group",
                wire.destroyed.append,
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        return wire, exporter, answers

    def _start(self, engine, *, dtype=torch.float32):
        """An engine's load, as load_model_with_memory_saver runs it alone."""
        model_config = _model_config()
        model_config.dtype = dtype
        found = snapshot_loader.pre_load_check(
            loader=engine,
            model_config=model_config,
            checkpoint_id=_REV,
            device_config=_CPU,
            group=None,
            settings=SnapshotSettings(),
        )
        model = engine.load_model(model_config=model_config, device_config=_CPU)
        load_model_utils.publish_raw_load(engine, model, None)
        return found, model

    def test_a_fork_over_nixl_installs_its_seeds_weights(self):
        _install_fake_nixl(self)
        seed = self._seed()
        _, loaded = self._start(seed)
        fork = self._fork("nixl")
        manifest, installed = self._start(fork)
        self.assertIsNotNone(manifest)
        self.assertEqual(manifest.version, seed.published_version)
        self.assertIs(fork.origin, WeightsOrigin.SNAPSHOT)
        torch.testing.assert_close(installed.proj.weight, loaded.proj.weight)
        torch.testing.assert_close(installed.scale, loaded.scale)
        (agent,) = _NixlAgent.agents.values()  # one per process: seed and fork here
        self.assertEqual([read[0] for read in agent.reads], ["READ"])
        self.assertEqual(self.fork_engine.reads, 0)  # nothing over the transfer engine

    def test_a_fork_over_nixl_reads_only_a_snapshot(self):
        _install_fake_nixl(self)
        fork = self._fork("nixl")  # no seed publishes for this load
        with self.assertRaisesRegex(RuntimeError, "reads only a seed's snapshot"):
            self._start(fork)

    def test_a_fork_over_nixl_needs_nixl(self):
        # Said at the lookup, which every rank votes on: a rank alone without
        # NIXL does not stop before its peers' first vote.
        with mock.patch.dict(sys.modules, {"nixl": None, "nixl._api": None}):
            fork = self._fork("nixl")
        with self.assertRaisesRegex(RuntimeError, "needs NIXL"):
            self._start(fork)

    def test_a_fork_with_another_dtype_does_not_read_the_seed_the_old_way(self):
        # Its lookup misses; the old way would copy the seed's float32
        # parameters into its float16 tensors.
        seed = self._seed()
        self._start(seed)
        fork = self._fork()
        with self.assertRaisesRegex(RuntimeError, "with another dtype"):
            self._start(fork, dtype=torch.float16)
        self.assertEqual(self.fork_engine.reads, 0)
        wires = self.registry.serving_wires()
        self.assertEqual([w["dtype"] for w in wires], ["torch.float32"])
        # The seed withdrew, and serves its parameters still: the same refusal,
        # on every path that would read them the old way.
        snapshot_loader.withdraw_before_write(seed, gather=lambda mine: [mine])
        self.assertEqual(self.registry.serving_wires(), wires)
        with self.assertRaisesRegex(RuntimeError, "with another dtype"):
            self._start(self._fork(), dtype=torch.float16)
        float16 = _model_config()
        float16.dtype = torch.float16
        with self.assertRaisesRegex(RuntimeError, "with another dtype"):
            self._fork().load_model(model_config=float16, device_config=_CPU)
        self.assertEqual(self.fork_engine.reads, 0)
        # A fork of the seed's layout reads it the old way.
        fork = self._fork()
        found, _ = self._start(fork)
        self.assertIsNone(found)
        self.assertIs(fork.origin, WeightsOrigin.RAW)

    def test_only_a_layout_that_differs_stops_the_old_way(self):
        spec = config_mod.build_load_spec(
            _model_config(), checkpoint_id=_REV, device=torch.device("cpu")
        )
        mine = peer._wire(spec)
        self.assertIsNone(peer._wire_conflict(spec, []))
        self.assertIsNone(peer._wire_conflict(spec, [mine]))
        # Another load of the seed (its draft) is not this one's.
        draft = {**mine, "role": "draft", "dtype": "torch.float16"}
        self.assertIsNone(peer._wire_conflict(spec, [draft]))
        tp2 = {**mine, "tp_size": 2}
        self.assertIn("tp_size (2, here 1)", peer._wire_conflict(spec, [draft, tp2]))

    def test_the_layout_is_the_load_spec_without_its_identity_and_rank(self):
        spec = config_mod.build_load_spec(
            _model_config(), checkpoint_id=_REV, device=torch.device("cpu")
        )
        mine = peer._wire(spec)
        self.assertNotIn("checkpoint_id", mine)
        self.assertNotIn("tp_rank", mine)
        self.assertNotIn("torch_version", mine)
        # Expert sharding lays out the same bytes otherwise.
        ep2 = {**mine, "ep_size": 2}
        self.assertIn("ep_size (2, here 1)", peer._wire_conflict(spec, [ep2]))

    def test_only_a_request_the_seed_never_got_is_sent_again(self):
        import urllib3

        refused = requests.exceptions.ConnectionError(
            urllib3.exceptions.MaxRetryError(
                None,
                "/",
                urllib3.exceptions.NewConnectionError(None, "Connection refused"),
            )
        )
        lost = requests.exceptions.ConnectionError(
            urllib3.exceptions.ProtocolError("Connection aborted.")
        )
        self.assertTrue(peer._refused_to_connect(refused))
        self.assertFalse(peer._refused_to_connect(lost))
        calls = []

        def answer_lost():
            calls.append(1)
            raise lost

        with self.assertRaises(requests.exceptions.ConnectionError):
            peer._post_while_starting(answer_lost)
        self.assertEqual(calls, [1])

    def test_the_old_way_over_nccl_refuses_pipeline_stages_from_a_draft_too(self):
        # A draft's load runs in a context of one stage; the engine has two.
        seed = self._seed()
        self._start(seed)
        snapshot_loader.withdraw_before_write(seed, gather=lambda mine: [mine])
        with mock.patch(
            "sglang.srt.runtime_context.get_server_args",
            lambda: SimpleNamespace(pp_size=2),
        ):
            with self.assertRaisesRegex(RuntimeError, "--pp-size 1"):
                self._start(self._fork("nccl"))

    def test_a_cache_daemon_client_falls_back_to_remote_instance(self):
        # The cache daemon's client may fall back to --load-format
        # remote_instance: its raw load is the fork's old way, which asks the
        # seed for the groups first.
        import dataclasses

        from sglang.srt.configs.load_config import LoadFormat
        from sglang.srt.weight_cache.daemon_loader import CacheDaemonLoader

        seed = self._seed()
        _, loaded = self._start(seed)
        wire, _, _ = self._seed_asked_over_nccl(seed, loaded)
        snapshot_loader.withdraw_before_write(seed, gather=lambda mine: [mine])
        fork = self._fork("nccl")
        cfg = dataclasses.replace(
            fork.load_config,
            load_format=LoadFormat.IPC_CACHE,
            fallback_load_format=LoadFormat.REMOTE_INSTANCE,
        )
        daemon_client = CacheDaemonLoader(cfg)
        with mock.patch(
            "sglang.srt.model_loader.loader.get_model_loader",
            return_value=fork,
        ):
            model = daemon_client._load_raw(
                model_config=_model_config(), device_config=_CPU
            )
        self.assertEqual(model.layout, "post-processed")
        self.assertEqual([what for what, *_ in wire.asked], ["init"])

    def test_a_seed_refuses_a_fork_of_another_tp_size_and_gives_groups_back(self):
        exporter = WeightExporter(
            tp_rank=0,
            tp_size=2,
            gpu_id=0,
            get_model_path=lambda: "m",
            get_model=lambda: nn.Linear(1, 1),
        )
        destroyed = []
        with (
            mock.patch.object(torch.distributed, "is_initialized", lambda: True),
            mock.patch.object(torch.distributed, "barrier", lambda group=None: None),
            mock.patch.object(
                torch.distributed.distributed_c10d,
                "destroy_process_group",
                destroyed.append,
            ),
            mock.patch(
                "sglang.srt.model_executor.model_runner_components.weight_exporter."
                "init_custom_process_group",
                lambda **kwargs: "new group",
            ),
        ):
            # A fork of TP 1 sends one port: refused, the engine serves on.
            ok, message = exporter.init_weights_send_group_for_remote_instance(
                "127.0.0.1", "41000", 0, 2, "send_weights_x"
            )
            self.assertFalse(ok)
            self.assertIn("Expected 2 ports", message)
            ok, message = exporter.send_weights_to_remote_instance(
                "127.0.0.1", "41000", "send_weights_x"
            )
            self.assertFalse(ok)
            # A group of the same name (its fork retries) and one whose fork
            # never asked for the weights are given back before a new one.
            exporter._weights_send_group.update(
                {"send_weights_x_41000_0": "old", "send_weights_y_41000_0": "stale"}
            )
            exporter._send_group_since.update(
                {
                    "send_weights_x_41000_0": time.monotonic(),
                    "send_weights_y_41000_0": time.monotonic() - 10_000,
                }
            )
            ok, _ = exporter.init_weights_send_group_for_remote_instance(
                "127.0.0.1", "41000,41001", 0, 2, "send_weights_x"
            )
        self.assertTrue(ok)
        self.assertEqual(sorted(destroyed), ["old", "stale"])
        self.assertEqual(
            exporter._weights_send_group, {"send_weights_x_41000_0": "new group"}
        )

    def test_a_seed_publishes_and_a_fork_installs_its_weights(self):
        seed = self._seed()
        found, loaded = self._start(seed)
        self.assertIsNone(found)
        self.assertIs(seed.origin, WeightsOrigin.RAW)
        self.assertIsNotNone(seed.published_version)
        self.assertEqual(self.registry._publishing, 0)  # it said it is done
        # Forks read the seed's own memory: its weights are read-only.
        self.assertTrue(snapshot_loader.shares_weights(seed))
        self.assertIn("publishes", write_rejection(seed, "update", update=True))
        self.assertTrue(self.seed_engine.registered)

        fork = self._fork()
        manifest, installed = self._start(fork)
        self.assertIsNotNone(manifest)
        self.assertEqual(manifest.version, seed.published_version)
        self.assertIs(fork.origin, WeightsOrigin.SNAPSHOT)
        self.assertIsNot(installed, loaded)
        self.assertTrue(torch.equal(installed.proj.weight, loaded.proj.weight))
        self.assertTrue(torch.equal(installed.scale, loaded.scale))
        self.assertNotEqual(
            installed.proj.weight.data_ptr(), loaded.proj.weight.data_ptr()
        )
        # What post-processing left is installed, not run again.
        self.assertEqual(installed.layout, "post-processed")
        # A copy: its own to write in place, but no online update; nothing to publish.
        self.assertFalse(snapshot_loader.shares_weights(fork))
        self.assertIsNotNone(write_rejection(fork, "update", update=True))
        self.assertIsNone(write_rejection(fork, "moving experts", update=False))
        self.assertIsNone(fork.published_version)
        self.assertIsNone(fork.remote_instance_transfer_engine_weight_info)
        self.assertEqual(self.fork_engine.registered, {})
        self.assertEqual(self.registry.active_leases(manifest.version), 0)
        # Every storage carries the digest the fork checked its copy against.
        self.assertTrue(all(m.digest for m in manifest.storages.values()))
        self.assertEqual(manifest.source["session"], "seed:1")

    def test_a_fork_over_nccl_installs_what_its_seed_sends(self):
        seed = self._seed()
        _, loaded = self._start(seed)
        wire, exporter, answers = self._seed_asked_over_nccl(seed, loaded)
        fork = self._fork("nccl")
        with self.assertLogs(peer.logger, "INFO") as logs:
            manifest, installed = self._start(fork)
        self.assertEqual(manifest.version, seed.published_version)
        self.assertIs(fork.origin, WeightsOrigin.SNAPSHOT)
        self.assertTrue(torch.equal(installed.proj.weight, loaded.proj.weight))
        self.assertTrue(torch.equal(installed.scale, loaded.scale))
        self.assertNotEqual(
            installed.proj.weight.data_ptr(), loaded.proj.weight.data_ptr()
        )
        # What post-processing left is installed, not run again.
        self.assertEqual(installed.layout, "post-processed")
        # The seed sent the snapshot's storages, not its parameters, and gave
        # its side of the group back; the fork read nothing through an engine.
        self.assertEqual(len(answers), 1)
        self.assertTrue(answers[0][0], answers[0][1])
        self.assertEqual(wire.asked[-1][0::4], ("send", seed.published_version))
        self.assertEqual(
            sorted(wire.destroyed, key=id), sorted([wire.seed, wire.fork], key=id)
        )
        self.assertEqual(exporter._weights_send_group, {})
        self.assertEqual(self.fork_engine.reads, 0)
        self.assertEqual(self.registry.active_leases(manifest.version), 0)
        said = "\n".join(logs.output)
        self.assertIn(f"of snapshot {manifest.version[:12]} over nccl", said)
        self.assertIn("over nccl in", said)
        # A copy: no online update on the fork, and nothing to publish.
        self.assertIsNotNone(write_rejection(fork, "update", update=True))
        self.assertIsNone(fork.published_version)

    def test_a_seed_sends_only_the_version_it_publishes(self):
        seed = self._seed()
        _, loaded = self._start(seed)
        wire, exporter, _ = self._seed_asked_over_nccl(seed, loaded)
        group = "send_weights_fork_41000_0"
        for version, loader in (("f" * 64, seed), (seed.published_version, None)):
            exporter._weights_send_group[group] = wire.seed
            exporter.get_loader = None if loader is None else (lambda: loader)
            sent, message = exporter.send_weights_to_remote_instance(
                "127.0.0.1", "41000", "send_weights_fork", snapshot_version=version
            )
            self.assertFalse(sent)
            self.assertIn("does not publish snapshot", message)
        # After its withdrawal the seed keeps nothing of that version.
        exporter.get_loader = lambda: seed
        version = seed.published_version
        snapshot_loader.withdraw_before_write(seed, gather=lambda mine: [mine])
        exporter._weights_send_group[group] = wire.seed
        sent, message = exporter.send_weights_to_remote_instance(
            "127.0.0.1", "41000", "send_weights_fork", snapshot_version=version
        )
        self.assertFalse(sent)
        self.assertIn("does not publish snapshot", message)

    def test_a_fork_over_nccl_reads_a_seed_without_a_snapshot_the_old_way(self):
        seed = self._seed()
        _, loaded = self._start(seed)
        wire, _, answers = self._seed_asked_over_nccl(seed, loaded)
        snapshot_loader.withdraw_before_write(seed, gather=lambda mine: [mine])
        fork = self._fork("nccl")
        found, model = self._start(fork)
        self.assertIsNone(found)
        self.assertIs(fork.origin, WeightsOrigin.RAW)
        self.assertEqual(model.layout, "post-processed")  # by the fork itself
        # The fork asked the seed to build its side of the group, as the
        # engine used to at the start of every such load; the old loader asks
        # for the parameters itself.
        self.assertEqual([what for what, *_ in wire.asked], ["init"])
        self.assertEqual(answers, [])
        # A load that looks nothing up (the exported get_model helper) leaves
        # that to its caller, as the old loader always did: one request only.
        other = self._fork("nccl")
        other.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertEqual([what for what, *_ in wire.asked], ["init"])

    def test_a_seed_withdraws_before_it_writes_and_is_then_read_the_old_way(self):
        seed = self._seed()
        _, loaded = self._start(seed)
        version = seed.published_version
        # A fork is reading: the seed revokes, waits, and stays read-only.
        lease = self.registry.lease(version)
        snapshot_loader.withdraw_before_write(
            seed, gather=lambda mine: [mine], timeout=0.3
        )
        self.assertIsNotNone(write_rejection(seed, "update", update=True))
        self.assertTrue(self.seed_engine.registered)  # still readable by that fork
        # No new fork finds the version.
        fork = self._fork()
        found, _ = self._start(fork)
        self.assertIsNone(found)
        self.assertIs(fork.origin, WeightsOrigin.RAW)  # the seed's parameters
        # The fetch is over: the seed's weights are its own again.
        self.registry.release(lease)
        snapshot_loader.withdraw_before_write(seed, gather=lambda mine: [mine])
        self.assertIsNone(seed.published_version)
        self.assertFalse(snapshot_loader.shares_weights(seed))
        self.assertIsNone(write_rejection(seed, "update", update=True))
        # Its memory stays registered: forks go on reading its parameters.
        self.assertTrue(self.seed_engine.registered)
        with torch.no_grad():
            loaded.proj.weight.add_(1)

    def test_a_fork_waits_for_a_seed_that_is_loading(self):
        fork = self._fork()
        self.registry.begin()  # the seed's leader, at its load
        found = fork._find(tag=_T, group_tag=_G, device_config=_CPU)
        self.assertIsInstance(found, Pending)
        self.registry.settle()
        self.assertIsNone(fork._find(tag=_T, group_tag=_G, device_config=_CPU))
        # Started beside its seed: the seed's server does not listen yet.
        with (
            mock.patch.object(
                _Client,
                "lookup",
                side_effect=requests.exceptions.ConnectionError("refused"),
            ),
            self.assertLogs(peer.logger, "INFO") as logs,
        ):
            found = fork._find(tag=_T, group_tag=_G, device_config=_CPU)
            again = fork._find(tag=_T, group_tag=_G, device_config=_CPU)
        self.assertIsInstance(found, Pending)
        self.assertIsInstance(again, Pending)
        self.assertEqual(len(logs.output), 1)  # said once
        self.assertIn("does not answer yet", logs.output[0])

    def test_a_fork_whose_kernels_lay_weights_out_otherwise_stops(self):
        with mock.patch.object(
            peer, "post_load_packings", return_value={"proj": "one packing"}
        ):
            seed = self._seed()
            self._start(seed)
            # The same kernels: installed.
            found, _ = self._start(self._fork())
            self.assertEqual(found.source["packings"], {"proj": "one packing"})
        with (
            mock.patch.object(
                peer, "post_load_packings", return_value={"proj": "another"}
            ),
            self.assertRaisesRegex(Exception, "lay out 1 weight"),
        ):
            self._start(self._fork())
        self.assertEqual(self.registry.active_leases(seed.published_version), 0)

    def test_a_fork_under_settings_a_snapshot_does_not_take_reads_the_old_way(self):
        seed = self._seed()
        self._start(seed)
        self.conflict = "--pp-size"
        fork = self._fork()
        found, model = self._start(fork)
        self.assertIsNone(found)
        self.assertIs(fork.origin, WeightsOrigin.RAW)
        self.assertEqual(model.layout, "post-processed")  # by the fork itself
        self.assertIsNone(write_rejection(fork, "update", update=True))

    def test_a_fork_loaded_without_a_lookup_reads_the_old_way(self):
        # The exported get_model helper: no pre_load_check, no vote.
        seed = self._seed()
        self._start(seed)
        fork = self._fork()
        model = fork.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertIs(fork.origin, WeightsOrigin.RAW)
        self.assertEqual(model.layout, "post-processed")
        self.assertEqual(self.fork_engine.reads, 0)  # not the snapshot's storages

    def test_a_fork_installs_what_was_published_whatever_the_seed_replaced(self):
        seed = self._seed()
        _, loaded = self._start(seed)
        before, address = loaded.scale.detach().clone(), loaded.scale.data_ptr()
        # The seed's model takes a new buffer in place of a published one (a
        # position table that grew): the published storage is still the
        # registered one, and still alive.
        loaded.scale = torch.zeros(64)
        kept = [t.data_ptr() for t in seed._published_through._kept.values()]
        self.assertIn(address, kept)
        _, installed = self._start(self._fork())
        self.assertTrue(torch.equal(installed.scale, before))

    def test_a_seed_without_the_registry_is_read_the_old_way(self):
        self._start(self._seed())
        self.seed_has_a_registry = False  # an older engine: its server says 404
        fork = self._fork()
        found, model = self._start(fork)
        self.assertIsNone(found)
        self.assertIs(fork.origin, WeightsOrigin.RAW)
        self.assertEqual(model.layout, "post-processed")  # by the fork itself
        self.assertIsNone(write_rejection(fork, "update", update=True))

    def test_a_seed_whose_publication_fails_serves_what_it_loaded(self):
        seed = self._seed(engine=None)  # no TransferEngine in this process
        with self.assertLogs(load_model_utils.logger, "WARNING") as logs:
            _, loaded = self._start(seed)
        self.assertIn("No TransferEngine", "\n".join(logs.output))
        self.assertIsNone(seed.published_version)
        self.assertEqual(loaded.layout, "post-processed")
        self.assertEqual(self.registry._publishing, 0)
        found, _ = self._start(self._fork())
        self.assertIsNone(found)
        # Nothing of it is published: its weights are its own.
        self.assertFalse(snapshot_loader.shares_weights(seed))
        self.assertIsNone(write_rejection(seed, "update", update=True))

    def test_a_seed_whose_registry_fails_after_the_ranks_shared_stays_writable(self):
        seed = self._seed()
        with (
            mock.patch.object(_Client, "stage", side_effect=RuntimeError("down")),
            self.assertLogs(load_model_utils.logger, "WARNING"),
        ):
            self._start(seed)
        self.assertIsNone(seed.published_version)
        # The ranks had voted to share; the publication was then discarded, and
        # its memory is registered no more: no fork can read it.
        self.assertEqual(self.seed_engine.registered, {})
        self.assertFalse(snapshot_loader.shares_weights(seed))
        self.assertIsNone(write_rejection(seed, "update", update=True))
        self.assertEqual(self.registry._publishing, 0)

    def test_a_fork_refused_its_lease_stops(self):
        seed = self._seed()
        self._start(seed)
        fork = self._fork()
        model_config = _model_config()
        found = snapshot_loader.pre_load_check(
            loader=fork,
            model_config=model_config,
            checkpoint_id=_REV,
            device_config=_CPU,
            group=None,
            settings=SnapshotSettings(),
        )
        self.assertIsNotNone(found)
        # The seed withdraws between the fork's lookup and its fetch.
        snapshot_loader.withdraw_before_write(seed, gather=lambda mine: [mine])
        with self.assertRaisesRegex(RuntimeError, "no longer publishes"):
            fork.load_model(model_config=model_config, device_config=_CPU)


class TestPeerDispatch(CustomTestCase):
    def test_which_loads_are_a_seeds_and_a_forks(self):
        registry = PeerRegistry()
        with (
            mock.patch.object(peer, "seed_registry", lambda: _Client(registry)),
            mock.patch.object(peer, "fork_registry", lambda cfg: _Client(registry)),
        ):
            seed = loader_mod.get_model_loader(
                LoadConfig(load_format=LoadFormat.SAFETENSORS, publish_to_peers=True)
            )
            self.assertIsInstance(seed, PeerSnapshotLoader)
            self.assertTrue(seed._owner)
            # Its checkpoint load is the one that was asked for, and not a seed's again.
            self.assertEqual(
                seed.load_config.fallback_load_format, LoadFormat.SAFETENSORS
            )
            self.assertFalse(seed.load_config.publish_to_peers)
            # A format a snapshot cannot stand for stays what it was.
            self.assertIs(
                type(
                    loader_mod.get_model_loader(
                        LoadConfig(load_format=LoadFormat.GGUF, publish_to_peers=True)
                    )
                ),
                loader_mod.GGUFModelLoader,
            )

            def fork(backend):
                return loader_mod.get_model_loader(
                    LoadConfig(
                        load_format=LoadFormat.REMOTE_INSTANCE,
                        remote_instance_weight_loader_backend=backend,
                    )
                )

            for backend in ("transfer_engine", "nccl"):
                reader = fork(backend)
                self.assertIsInstance(reader, PeerSnapshotLoader)
                self.assertFalse(reader._owner)
                self.assertEqual(reader._over_nccl, backend == "nccl")
            self.assertIs(
                type(fork("modelexpress")), loader_mod.RemoteInstanceModelLoader
            )

    def test_a_seed_that_published_still_serves_forks_the_old_way(self):
        from sglang.srt.model_executor.model_runner_components import (
            remote_instance_weight_transporter as mod,
        )

        model = nn.Linear(2, 2)
        for published, seed in ((True, True), (False, True), (False, False)):
            with get_parallel().override(tp_rank=0):
                transporter = mod.RemoteInstanceWeightTransporter(
                    get_model=lambda: model, gpu_id=0, engine=mock.Mock()
                )
            with (
                self.subTest(published=published, seed=seed),
                mock.patch.object(
                    mod, "remote_instance_transfer_engine_enabled", lambda: True
                ),
                mock.patch.object(
                    mod,
                    "get_model",
                    lambda: SimpleNamespace(
                        remote_instance_weight_loader_backend="transfer_engine",
                        remote_instance_weight_loader_start_seed_via_transfer_engine=seed,
                    ),
                ),
                mock.patch.object(
                    mod, "register_memory_region", return_value={"registered": 1}
                ) as register,
                mock.patch.object(
                    mod.RemoteInstanceWeightTransporter,
                    "_register_to_engine_info_bootstrap",
                ) as publish,
            ):
                transporter.maybe_register_and_publish_weight_info(
                    snapshot_published=published
                )
                if not seed:
                    # A fork lists nothing: on its seed's node it would replace
                    # the seed's own entry.
                    register.assert_not_called()
                    publish.assert_not_called()
                    self.assertIsNone(transporter.weight_info)
                    continue
                publish.assert_called_once()
                if published:
                    # The snapshot registered the model's storages: not again.
                    register.assert_not_called()
                    self.assertEqual(
                        transporter.weight_info["weight"],
                        (model.weight.data_ptr(), 4, 4),
                    )
                else:
                    register.assert_called_once()
                    self.assertEqual(transporter.weight_info, {"registered": 1})

    def test_a_seed_publishes_only_under_settings_a_snapshot_takes(self):
        def answer(**changed):
            settings = {
                "seed": True,
                "weight_cache_mode": "off",
                "overlap": False,
                "speculative": None,
                "elastic": None,
                "dwdp": 1,
                "pp": 1,
                "dp": 1,
                "cpu_offload_gb": 0,
                "offload_group_size": -1,
                "encoder_only": False,
                **changed,
            }
            model = SimpleNamespace(
                remote_instance_weight_loader_start_seed_via_transfer_engine=settings[
                    "seed"
                ],
                weight_cache_mode=settings["weight_cache_mode"],
                is_startup_weight_load_overlap=settings["overlap"],
            )
            execution = SimpleNamespace(
                moe=SimpleNamespace(elastic_ep_backend=settings["elastic"]),
                offload=SimpleNamespace(
                    cpu_offload_gb=settings["cpu_offload_gb"],
                    offload_group_size=settings["offload_group_size"],
                ),
            )
            with (
                mock.patch.object(load_model_utils, "get_model", lambda: model),
                mock.patch.object(load_model_utils, "get_exec", lambda: execution),
                mock.patch(
                    "sglang.srt.runtime_context.get_spec",
                    lambda: SimpleNamespace(
                        speculative_algorithm=settings["speculative"]
                    ),
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel",
                    lambda: SimpleNamespace(
                        dwdp_size=settings["dwdp"],
                        pp_size=settings["pp"],
                        dp_size=settings["dp"],
                        dp_rank=settings.get("dp_rank", 0),
                    ),
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_disagg",
                    lambda: SimpleNamespace(encoder_only=settings["encoder_only"]),
                ),
            ):
                return (
                    load_model_utils.publishes_to_peers(),
                    load_model_utils.peer_snapshot_conflict(),
                )

        self.assertEqual(answer(), (True, None))
        # PP > 1 and DP > 1 (replica 0) now publish; non-zero DP replicas do not
        # double-publish into the shared PeerRegistry, while forks still read.
        self.assertEqual(answer(pp=2), (True, None))
        self.assertEqual(answer(dp=2, dp_rank=0), (True, None))
        self.assertEqual(answer(dp=2, dp_rank=1), (False, None))
        # Not a seed: nothing to publish, whatever a fork may read.
        self.assertEqual(answer(seed=False), (False, None))
        # Neither a seed's publication nor a fork's read of one.
        for changed, named in (
            ({"weight_cache_mode": "client"}, "--weight-cache-mode"),
            ({"overlap": True}, "overlapped"),
            ({"speculative": "EAGLE"}, "speculative"),
            ({"elastic": "mooncake"}, "elastic"),
            ({"dwdp": 2}, "--dwdp-size"),
            ({"cpu_offload_gb": 4}, "offload"),
            ({"offload_group_size": 2}, "offload"),
            ({"encoder_only": True}, "encoder-only"),
        ):
            with self.subTest(changed=changed):
                publishes, conflict = answer(**changed)
                self.assertFalse(publishes)
                self.assertIn(named, conflict)

    def test_seed_transports_decouple_nccl_and_nixl_from_mooncake(self):
        # NCCL-only seed publishes without requiring a Mooncake TransferEngine.
        nccl_cfg = SimpleNamespace(
            remote_instance_weight_loader_start_seed_via_transfer_engine=False,
            remote_instance_weight_loader_seed_transports=["nccl"],
        )
        self.assertEqual(peer.seed_transports(nccl_cfg), frozenset({"nccl"}))
        self.assertTrue(peer.is_peer_seed(nccl_cfg))

        registry = PeerRegistry()
        transport = PeerTransport(
            None, "", registry, transports=frozenset({"nccl"})
        )
        storage = torch.arange(8, dtype=torch.uint8)
        source = transport.publish(storages={"w": storage})
        self.assertEqual(source["backend"], "nccl")
        self.assertEqual(source["transports"], ["nccl"])
        self.assertNotIn("regions", source)
        self.assertTrue(transport.holds_memory)

        # A fork over transfer_engine refuses an NCCL-only seed snapshot.
        manifest = SnapshotManifest(
            version="v1",
            spec_digest="d",
            storages={"w": StorageMeta(nbytes=8, device="cpu")},
            load_diff=b"",
            policy_digest=b"",
            attestation=b"",
            source=source,
        )
        te_reader = PeerTransport(object(), "fork:1", registry)
        with self.assertRaisesRegex(RuntimeError, "not a snapshot this peer"):
            te_reader._plan(manifest)

    def test_nccl_link_and_weight_exporter_route_pp_gt_1_by_shard_rank(self):
        from sglang.srt.model_executor.model_runner_components.weight_exporter import (
            WeightExporter,
        )

        ports = [29510, 29511, 29512, 29513]
        # PP=2, TP=2 -> 4 shards: (pp=1, tp=1) is shard_rank 3 -> port 29513.
        link_r0 = peer.NcclLink(
            LoadConfig(
                tp_rank=0,
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=ports,
            ),
            gpu_id=0,
            pp_rank=0,
            pp_size=2,
            tp_size=2,
            dp_size=1,
        )
        link_r3 = peer.NcclLink(
            LoadConfig(
                tp_rank=1,
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=ports,
            ),
            gpu_id=3,
            pp_rank=1,
            pp_size=2,
            tp_size=2,
            dp_size=1,
        )
        self.assertEqual(link_r0._shard_rank, 0)
        self.assertEqual(link_r3._shard_rank, 3)

        exporter = WeightExporter(
            tp_rank=1,
            tp_size=2,
            pp_rank=1,
            pp_size=2,
            gpu_id=3,
            get_model_path=lambda: "/m",
            get_model=lambda: nn.Module(),
        )
        self.assertEqual(exporter._ports_of_this_rank("29510,29511,29512,29513"), ("29513", ""))

        # Multi-node PP>1 over NCCL fails fast instead of hanging 300s on rendezvous.
        link_multinode = peer.NcclLink(
            LoadConfig(
                tp_rank=0,
                remote_instance_weight_loader_seed_instance_ip="10.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=[29510, 29511],
            ),
            gpu_id=0,
            pp_rank=1,
            pp_size=2,
            tp_size=1,
            dp_size=1,
            nnodes=2,
        )
        registry = PeerRegistry()
        manifest = SnapshotManifest(
            version="v1",
            spec_digest="d",
            storages={"w": StorageMeta(nbytes=8, device="cpu")},
            load_diff=b"",
            policy_digest=b"",
            attestation=b"",
            source={"kind": "peer", "format": 1, "backend": "nccl", "transports": ["nccl"]},
        )
        nccl_reader = PeerTransport(None, "", registry, link=link_multinode)
        with self.assertRaisesRegex(ValueError, "multi-node --pp-size > 1"):
            nccl_reader._plan(manifest)

        # Single-node fork reading a 2-node PP>1 seed over NCCL also fails fast.
        link_single = peer.NcclLink(
            LoadConfig(
                tp_rank=0,
                remote_instance_weight_loader_seed_instance_ip="10.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=[29510, 29511],
            ),
            gpu_id=0,
            pp_rank=1,
            pp_size=2,
            tp_size=1,
            dp_size=1,
            nnodes=1,
        )
        manifest_2node_seed = SnapshotManifest(
            version="v1",
            spec_digest="d",
            storages={"w": StorageMeta(nbytes=8, device="cpu")},
            load_diff=b"",
            policy_digest=b"",
            attestation=b"",
            source={
                "kind": "peer",
                "format": 1,
                "backend": "nccl",
                "transports": ["nccl"],
                "nnodes": 2,
            },
        )
        nccl_reader_single = PeerTransport(None, "", registry, link=link_single)
        with self.assertRaisesRegex(ValueError, "multi-node --pp-size > 1"):
            nccl_reader_single._plan(manifest_2node_seed)
        self.assertIsNone(exporter._ports_of_this_rank("29510,29511")[0])

        # Replicated DP (dp_size > 1) is rejected for NCCL forks with guidance.
        link_dp = peer.NcclLink(
            LoadConfig(
                tp_rank=0,
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=[29510],
            ),
            gpu_id=0,
            pp_rank=0,
            pp_size=1,
            tp_size=1,
            dp_size=2,
        )
        reader = PeerTransport(None, "", PeerRegistry(), link=link_dp)
        manifest = SnapshotManifest(
            version="v1",
            spec_digest="d",
            storages={"w": StorageMeta(nbytes=8, device="cpu")},
            load_diff=b"",
            policy_digest=b"",
            attestation=b"",
            source={"kind": peer.SOURCE_KIND, "format": peer.SOURCE_FORMAT, "backend": "nccl", "transports": ["nccl"]},
        )
        with self.assertRaisesRegex(ValueError, "replicated --dp-size > 1"):
            reader._plan(manifest)

    def test_an_elastic_ep_joiner_looks_up_alone(self):
        # Its peers are serving: they enter no startup vote.
        seen = []
        for joiner in (True, False):
            with (
                mock.patch.object(
                    load_model_utils,
                    "get_model",
                    lambda: SimpleNamespace(is_startup_weight_load_overlap=False),
                ),
                mock.patch.object(
                    load_model_utils,
                    "get_exec",
                    lambda: SimpleNamespace(moe=SimpleNamespace(is_ep_joiner=joiner)),
                ),
                mock.patch.object(config_mod, "path_checkpoint_id", lambda: _REV),
                mock.patch.object(
                    snapshot_loader,
                    "resolve_load_group",
                    lambda group: ("resolved", group),
                ),
                mock.patch.object(
                    snapshot_loader,
                    "pre_load_check",
                    lambda **given: seen.append(given["group"]),
                ),
            ):
                load_model_utils._prepare_snapshot_load(
                    "loader", SimpleNamespace(load_group="tp"), "model config", _CPU
                )
        self.assertEqual(seen, [None, ("resolved", "tp")])

    def test_a_fork_identifies_the_checkpoint_as_its_seeds_default_load(self):
        seen = []
        model = SimpleNamespace(
            load_format="remote_instance", model_loader_extra_config=""
        )
        with (
            mock.patch.object(config_mod, "get_model", lambda: model),
            mock.patch.object(
                config_mod,
                "weight_files_of",
                lambda path, revision, load_format: seen.append(load_format) or "",
            ),
        ):
            config_mod._weight_files(SimpleNamespace(model_path="m", revision=None))
        self.assertEqual(seen, ["auto"])


if __name__ == "__main__":
    unittest.main()
