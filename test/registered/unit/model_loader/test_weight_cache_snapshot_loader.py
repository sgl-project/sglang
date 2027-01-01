"""CPU tests for the order of snapshot loading (weight_cache/snapshot_loader.py)."""

import contextlib
import ctypes
import os
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import requests
import torch
from torch import nn
from transformers import PretrainedConfig

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.utils as loader_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadConfig, LoadFormat
from sglang.srt.configs.modelopt_config import ModelOptConfig
from sglang.srt.runtime_context import get_context, get_parallel, get_serving
from sglang.srt.weight_cache import (
    config,
    load_diff,
    snapshot_loader,
    validator,
)
from sglang.srt.weight_cache.config import build_load_spec
from sglang.srt.weight_cache.coordinator import RankMessage, decode_payloads, sync_ranks
from sglang.srt.weight_cache.protocol import weight_cache_incompatibility
from sglang.srt.weight_cache.schema import (
    SNAPSHOT_REVISION,
    SnapshotManifest,
    StorageMeta,
)
from sglang.srt.weight_cache.snapshot_loader import (
    LoadStatus,
    LookupStatus,
    PreLoadAgree,
    PublishPlan,
    SelectedVersion,
    SnapshotLookupResult,
)
from sglang.srt.weight_cache.sources import peer as peer_mod
from sglang.srt.weight_cache.transport import WeightTransport
from sglang.srt.weight_cache.transports import mooncake
from sglang.srt.weight_cache.utils import resolve_load_group, shares_weights
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_CPU = DeviceConfig("cpu")
_GROUP = SimpleNamespace(rank_in_group=0, world_size=2)


def _mock_snapshot_install():
    return mock.patch.object(
        load_diff,
        "install",
        side_effect=lambda *, skeleton, manifest, storages, spec, dry_run=False: (
            skeleton
        ),
    )


def _model_config(**overrides):
    return SimpleNamespace(
        hf_config=PretrainedConfig(),
        model_path="m",
        revision=None,
        quantization=None,
        dtype=torch.float32,
        is_draft_model=False,
        is_multimodal=False,
        **overrides,
    )


def _load_config(*, group=_GROUP, **kwargs):
    return LoadConfig(load_group=group, **kwargs)


@contextlib.contextmanager
def _topology(tp_rank=0, tp_size=2):
    with (
        get_parallel().override(
            tp_size=tp_size,
            tp_rank=tp_rank,
            attn_tp_size=tp_size,
            attn_tp_rank=tp_rank,
            moe_tp_size=tp_size,
            moe_tp_rank=tp_rank,
            pp_rank=0,
            moe_dp_rank=0,
            moe_ep_rank=0,
        ),
        mock.patch("sglang.srt.layers.dp_attention.get_moe_cp_size", return_value=1),
    ):
        yield


class _QuantMethod:
    processed = False

    def process_weights_after_loading(self, layer):
        self.processed = True


class _TinyModel(nn.Module):
    def __init__(self, config, quant_config=None, **kwargs):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)
        self.proj.quant_method = _QuantMethod()
        self.post_processed = False

    def post_load_weights(self):
        self.post_processed = True


class _ByteCopyEngine:
    def __init__(self, *, registration_limit=None):
        self.registered = {}
        self.registration_limit = registration_limit

    def register_memory(self, ptr, size):
        if len(self.registered) == self.registration_limit:
            return -1
        self.registered[ptr] = size
        return 0

    def unregister_memory(self, ptr):
        del self.registered[ptr]
        return 0

    def batch_transfer_sync_read(self, session, local, remote, sizes):
        assert session == "seed"
        for dst, src, size in zip(local, remote, sizes, strict=True):
            assert self.registered[dst] == self.registered[src] == size
            ctypes.memmove(dst, src, size)
        return 0


class _MemoryTransport(WeightTransport):
    """Copies bytes in memory; publish consumes its input, as vmm_fd does."""

    zero_copy = False
    owner_shares = False

    def __init__(
        self,
        fetch_error=None,
        *,
        zero_copy=False,
        owner_shares=None,
        preloaded_bytes=None,
    ):
        self.published, self.closed, self.fetch_error = {}, False, fetch_error
        self.published_meta = {}
        self.drained = False
        self.drain_ok = True
        self.fetches = 0
        self.zero_copy = zero_copy
        self.owner_shares = zero_copy if owner_shares is None else owner_shares
        self._preloaded_bytes = preloaded_bytes

    @property
    def preloaded_weights_bytes(self):
        return self._preloaded_bytes

    def publish(self, *, storages, storages_meta):
        self.published = {name: t.clone() for name, t in storages.items()}
        self.published_meta = dict(storages_meta)
        storages.clear()
        return {"kind": "memory"}

    def drain(self):
        self.drained = True
        return self.drain_ok

    def fetch(self, *, manifest, device, storage):
        self.storage = storage
        self.fetches += 1
        if self.fetch_error is not None:
            raise self.fetch_error
        return {name: self.published[name].clone() for name in manifest.storages}

    def close(self):
        self.closed = True


class _MemoryBackend:
    """Publication state shared by every rank using the same in-memory backend."""

    def __init__(self):
        self.staged = {}
        self.commits = {}
        self.previous = {}
        self.revoked = set()
        self.lock = threading.Lock()


class _MemorySource(snapshot_loader.SnapshotSource, snapshot_loader.SnapshotPublisher):
    backend_id = "peer"

    def __init__(
        self,
        found=None,
        *,
        backend=None,
        checkpoint_id="rev1",
        publish_transport=None,
    ):
        self.found = found
        self.backend = _MemoryBackend() if backend is None else backend
        self.revision = checkpoint_id
        self.publish_transport = publish_transport
        self._last_export = None

    @property
    def staged(self):
        return self.backend.staged

    @property
    def commits(self):
        return self.backend.commits

    def checkpoint_id(self, model_config):
        return self.revision

    def get_committed_version(self, *, group_tag):
        if self.found is not None:
            if isinstance(self.found, snapshot_loader.Pending):
                return self.found
            return self.found[0].version
        return self.commits.get(group_tag)

    def lookup(self, *, tag, version, device_config):
        found = (
            self.found if self.found is not None else self.staged.get((tag, version))
        )
        if found is None or isinstance(found, snapshot_loader.Pending):
            return found
        return SnapshotLookupResult(*found)

    def stage(self, *, tag, manifest):
        self.staged[tag, manifest.version] = (manifest, self.publish_transport)

    def commit(self, *, group_tag, version):
        backend = self.backend
        key = (group_tag, version)
        with backend.lock:
            if key in backend.revoked:
                raise RuntimeError("Cannot commit a revoked version")
            if key in backend.previous:
                return
            backend.previous[key] = backend.commits.get(group_tag)
            backend.commits[group_tag] = version

    def discard(self, *, tag, group_tag, version):
        # Any rank can revoke the group marker. Each removes only its own shard.
        backend = self.backend
        with backend.lock:
            backend.revoked.add((group_tag, version))
            if backend.commits.get(group_tag) == version:
                previous = backend.previous.get((group_tag, version))
                while (group_tag, previous) in backend.revoked:
                    previous = backend.previous.get((group_tag, previous))
                if previous is None:
                    backend.commits.pop(group_tag)
                else:
                    backend.commits[group_tag] = previous
            backend.staged.pop((tag, version), None)

    def get_export_transport(self):
        # An injected transport is for one attempt, including failed attempts.
        if (
            self.publish_transport is None
            or self.publish_transport is self._last_export
        ):
            self.publish_transport = _MemoryTransport()
        self._last_export = self.publish_transport
        return self.publish_transport


class _MemoryStore(_MemorySource):
    """Persistent destination, distinct from the preferred peer provider."""

    backend_id = "store"


def _loader(load_config, found=None, owner=False, *, max_pending_wait=300.0, **kwargs):
    source = _MemorySource(found, **kwargs)
    return snapshot_loader.WeightSnapshotLoader(
        load_config,
        sources=[source],
        publisher=source if owner else None,
        max_pending_wait=max_pending_wait,
    )


def _load_tiny_weights(loader, *, model, model_config, device_config):
    model.post_load_weights()  # stands in for loading weights
    return model.eval()


def _load_tiny_model(loader, *, model_config, device_config):
    model = loader_mod._initialize_model(model_config, loader.load_config)
    model.post_load_weights()
    return model.eval()


def _spec(tp_rank=0, tp_size=2, checkpoint_id="rev1"):
    """The LoadSpec that the loader builds on rank ``tp_rank``."""
    with _topology(tp_rank, tp_size):
        return build_load_spec(
            _model_config(), checkpoint_id=checkpoint_id, device=_CPU.device
        )


def _spec_digest(tp_rank=0, tp_size=2, checkpoint_id="rev1"):
    return _spec(tp_rank, tp_size, checkpoint_id=checkpoint_id).digest()


def _manifest(*, tp_rank=0, version="v1", storages=None, spec_digest=None):
    return SnapshotManifest(
        spec_digest=_spec_digest(tp_rank) if spec_digest is None else spec_digest,
        version=version,
        storages={} if storages is None else storages,
        load_diff=b"tables",
        attestation=b"attestation",
        source={},
    )


def _sync_failing_at(failing_call=None, peer_payload=None, *, peer_payload_at=None):
    """Two ranks; raises on an error message, or for a peer at ``failing_call``.
    The peer sends ``peer_payload`` at sync ``peer_payload_at`` (every sync if None)."""
    calls = []

    def sync_ranks(*, group, message):
        calls.append(message)
        if message.error is not None:
            raise RuntimeError(message.error)
        if len(calls) == failing_call:
            raise RuntimeError(f"rank 1 failed at sync {failing_call}")
        if peer_payload is None or peer_payload_at not in (None, len(calls)):
            return [message, message]
        return [message, RankMessage(payload=peer_payload)]

    sync_ranks.calls = calls
    return sync_ranks


class TestWeightSnapshotLoader(CustomTestCase):
    def setUp(self):
        env_patcher = mock.patch.dict(os.environ)
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        os.environ.pop("SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT", None)
        os.environ.pop("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED", None)

        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        patcher = mock.patch.object(
            loader_mod, "get_model_architecture", return_value=(_TinyModel, "Tiny")
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        # The stand-in config has no model class: let it stand for a supported one.
        supported = mock.patch.dict(config.SNAPSHOT_MODELS, {"": "dense"})
        supported.start()
        self.addCleanup(supported.stop)

    @contextlib.contextmanager
    def _owner_parts(self, **fakes):
        parts = {
            "export": lambda *, model, constructed, spec: (
                {"proj": model.proj.weight.data.view(torch.uint8)},
                b"tables",
            ),
            "observe": lambda *, model, spec: mock.Mock(attestation=b"attestation"),
            "sync_ranks": _sync_failing_at(),
            **fakes,
        }
        with (
            mock.patch.multiple(
                load_diff,
                record_construction=lambda m: ("diff", id(m), m.post_processed),
                export=parts["export"],
                check_install=lambda **kwargs: None,
            ),
            mock.patch.multiple(
                validator,
                observe=parts["observe"],
                check_format=lambda **kwargs: None,
            ),
            mock.patch.multiple(
                snapshot_loader,
                get_model_loader=mock.Mock(
                    side_effect=lambda cfg, _: loader_mod.DefaultModelLoader(cfg)
                ),
                sync_ranks=parts["sync_ranks"],
            ),
            mock.patch.object(
                loader_mod.DefaultModelLoader, "load_weights", _load_tiny_weights
            ),
        ):
            yield

    def _publish(self, loader, transport, model_config=None, *, group=_GROUP):
        if model_config is None:
            model_config = _model_config()
        loader.publisher.publish_transport = transport
        # Owner failure cases count publish syncs independently of load_model.
        with (
            _topology(tp_rank=group.rank_in_group),
            mock.patch.object(snapshot_loader, "sync_ranks", _sync_failing_at()),
        ):
            model = loader.load_model(model_config=model_config, device_config=_CPU)
        manifest = loader.publish_snapshot()
        return model, manifest

    def test_loader_requires_a_source_or_publisher(self):
        with self.assertRaisesRegex(ValueError, "source or a publisher"):
            snapshot_loader.WeightSnapshotLoader(_load_config())

    def test_publisher_can_start_from_a_checkpoint_without_a_source(self):
        publisher = _MemoryStore(checkpoint_id="raw")
        loader = snapshot_loader.WeightSnapshotLoader(
            _load_config(), publisher=publisher
        )
        reader = snapshot_loader.WeightSnapshotLoader(
            _load_config(), sources=[publisher]
        )
        with (
            self._owner_parts(),
            _topology(),
            _mock_snapshot_install(),
            mock.patch.object(validator, "validate"),
        ):
            _, manifest = self._publish(loader, _MemoryTransport())
            reader.load_model(model_config=_model_config(), device_config=_CPU)

        self.assertIs(loader.origin, snapshot_loader.WeightsOrigin.RAW)
        self.assertIs(reader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)
        self.assertEqual(manifest.spec_digest, _spec_digest(checkpoint_id="raw"))
        self.assertEqual(list(publisher.commits.values()), [manifest.version])

    def test_inconsistent_checkpoint_ids_abort_before_lookup(self):
        peer = _MemorySource(checkpoint_id="rev1")
        store = _MemoryStore(checkpoint_id="rev2")
        for sources, publisher in (([peer, store], None), ([peer], store)):
            loader = snapshot_loader.WeightSnapshotLoader(
                _load_config(), sources=sources, publisher=publisher
            )
            sync = _sync_failing_at()
            with (
                self.subTest(publisher=publisher),
                _topology(),
                mock.patch.object(snapshot_loader, "sync_ranks", sync),
                mock.patch.object(peer, "get_committed_version") as lookup,
                self.assertRaisesRegex(RuntimeError, "disagree on checkpoint identity"),
            ):
                loader.load_model(model_config=_model_config(), device_config=_CPU)
            lookup.assert_not_called()
            self.assertEqual(len(sync.calls), 1)
            self.assertIn("checkpoint identity", sync.calls[0].error)

    def test_owner_attests_after_loading_before_export(self):
        seen, transport = {}, _MemoryTransport()

        def observe(*, model, spec):
            seen["attest"] = (id(model), model.post_processed)
            return mock.Mock(attestation=b"attestation")

        def export(*, model, constructed, spec):
            seen["export"] = (constructed, "attest" in seen)
            return {"proj": model.proj.weight.data.view(torch.uint8)}, b"tables"

        loader = _loader(
            _load_config(
                fallback_load_format=LoadFormat.SAFETENSORS, draft_model_idx=1
            ),
            owner=True,
        )
        with self._owner_parts(observe=observe, export=export):
            model, manifest = self._publish(loader, transport)
            raw_config = snapshot_loader.get_model_loader.call_args.args[0]

        # The raw load keeps the engine's load config, with only the format changed.
        self.assertEqual(raw_config.load_format, LoadFormat.SAFETENSORS)
        self.assertEqual(raw_config.draft_model_idx, 1)
        # Recorded before weights loaded, for the exact model returned.
        self.assertEqual(seen["export"], (("diff", id(model), False), True))
        self.assertEqual(seen["attest"], (id(model), True))
        self.assertFalse(model.training)
        self.assertTrue(model.post_processed)
        self.assertEqual(transport.published["proj"].numel(), 16)
        self.assertEqual(
            manifest.storages,
            {"proj": StorageMeta(nbytes=16, device="cpu", sharing="shared_ro")},
        )
        self.assertEqual(
            list(loader.publisher.staged.values()), [(manifest, transport)]
        )
        self.assertEqual(list(loader.publisher.commits.values()), [manifest.version])
        # Loaded raw and copied out via a non-zero-copy transport: owner keeps
        # its own private weights writable, and publish received storages_meta.
        self.assertIs(loader.origin, snapshot_loader.WeightsOrigin.RAW)
        self.assertFalse(shares_weights(loader))
        self.assertEqual(loader.preloaded_weights_bytes, 0)
        self.assertEqual(
            transport.published_meta,
            {"proj": StorageMeta(nbytes=16, device="cpu", sharing="shared_ro")},
        )

    def test_owner_can_drop_model_before_publish_snapshot(self):
        import gc
        import weakref

        transport = _MemoryTransport()
        loader = _loader(_load_config(), owner=True, publish_transport=transport)
        with (
            self._owner_parts(
                export=lambda *, model, constructed, spec: (
                    {"proj": model.proj.weight.data.clone().view(torch.uint8)},
                    b"tables",
                )
            ),
            _topology(),
        ):
            model = loader.load_model(model_config=_model_config(), device_config=_CPU)
            ref = weakref.ref(model)
            del model
            gc.collect()
            self.assertIsNone(ref())
            manifest = loader.publish_snapshot()
        self.assertEqual(list(loader.publisher.commits.values()), [manifest.version])

    def test_reader_finds_owner_snapshot_under_the_pre_load_spec(self):
        owner = _loader(_load_config(), owner=True)
        reader = _loader(
            _load_config(),
            backend=owner.publisher.backend,
        )
        transport = _MemoryTransport()
        model_config = _model_config()

        with (
            self._owner_parts(),
            mock.patch.object(
                _TinyModel,
                "post_load_weights",
                side_effect=lambda: setattr(model_config.hf_config, "hidden_size", 128),
            ),
            mock.patch.object(
                snapshot_loader, "build_load_spec", wraps=build_load_spec
            ) as build,
            _mock_snapshot_install(),
            mock.patch.object(validator, "validate"),
        ):
            _, manifest = self._publish(owner, transport, model_config)
            self.assertEqual(model_config.hf_config.hidden_size, 128)
            with _topology():
                reader.load_model(model_config=_model_config(), device_config=_CPU)
            self.assertIs(reader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(list(owner.publisher.commits.values()), [manifest.version])

    def test_owner_hit_returns_loaded_manifest_without_republishing(self):
        manifest = _manifest(storages={"proj": StorageMeta(nbytes=16, device="cpu")})
        transport = _MemoryTransport()
        transport.published = {"proj": torch.zeros(16, dtype=torch.uint8)}
        owner = _loader(_load_config(), found=(manifest, transport), owner=True)
        owner.publisher.get_export_transport = mock.Mock(
            side_effect=AssertionError("must not publish")
        )
        owner.publisher.stage = mock.Mock(side_effect=AssertionError("must not stage"))
        owner.publisher.commit = mock.Mock(
            side_effect=AssertionError("must not commit")
        )
        with (
            _topology(),
            mock.patch.object(snapshot_loader, "sync_ranks", _sync_failing_at()),
            _mock_snapshot_install(),
            mock.patch.multiple(
                validator,
                check_format=lambda **kw: None,
                validate=lambda **kw: None,
            ),
        ):
            owner.load_model(model_config=_model_config(), device_config=_CPU)
            self.assertIs(owner.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)
            self.assertIs(owner.publish_snapshot(), manifest)
            with self.assertRaisesRegex(RuntimeError, "load_model"):
                owner.publish_snapshot()

    def _peer_config(self, engine, session_id):
        return _load_config(
            group=None,
            remote_instance_weight_loader_backend="transfer_engine",
            remote_instance_weight_loader_transfer_engine=engine,
            remote_instance_weight_loader_transfer_engine_session_id=session_id,
            remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
            remote_instance_weight_loader_seed_instance_service_port=30000,
        )

    def _discover_peer(self, engine, spec):
        source = peer_mod.PeerSource(self._peer_config(engine, "reader"), required=True)
        with mock.patch.object(
            peer_mod, "peer_snapshot_support", config.snapshot_support
        ):
            source.discover_publication(
                model_config=_model_config(),
                device_config=_CPU,
                get_spec=lambda: spec,
                collective=False,
            )
        return source

    def test_peer_loopback_credentials_bypass_proxies(self):
        """A proxy must never receive the local seed's bearer token."""

        def send(adapter, request, *, proxies, **kwargs):
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            self.assertFalse(requests.utils.select_proxy(request.url, proxies))
            response = requests.Response()
            response.status_code = 404
            return response

        with (
            get_serving().override(admin_api_key="test-key"),
            mock.patch.dict(
                os.environ, {"HTTP_PROXY": "http://proxy.invalid"}, clear=True
            ),
            mock.patch.object(requests.adapters.HTTPAdapter, "send", send),
        ):
            source = self._discover_peer(_ByteCopyEngine(), _spec(tp_size=1))
            with self.assertRaisesRegex(RuntimeError, "no compatible snapshot"):
                source.validate_fallback(spec=None, device_config=_CPU)

    def test_peer_rejects_incompatible_mooncake_seed(self):
        """Reject a different backend or unsafe remote ranges before transfer."""
        engine = _ByteCopyEngine()
        spec = _spec(tp_size=1)
        tag = spec.digest()
        manifest = _manifest(
            spec_digest=tag, storages={"proj": StorageMeta(nbytes=4, device="cpu")}
        )
        with mock.patch.object(peer_mod, "read_seed_metadata") as read:
            read.return_value = msgspec.msgpack.encode(("nccl", manifest.version))
            with self.assertRaisesRegex(
                ValueError, "Seed uses nccl, requested transfer_engine"
            ):
                self._discover_peer(engine, spec)

            read.return_value = msgspec.msgpack.encode(
                ("transfer_engine", manifest.version)
            )
            source = self._discover_peer(engine, spec)
            for addresses in ({}, {"proj": 0}, {"proj": (1 << 64) - 1}):
                with self.subTest(addresses=addresses):
                    shard = msgspec.structs.replace(
                        manifest, source={"session_id": "seed", "addresses": addresses}
                    )
                    read.return_value = msgspec.msgpack.encode(shard)
                    with self.assertRaisesRegex(ValueError, "Mooncake region"):
                        source.lookup(
                            tag=tag, version=manifest.version, device_config=_CPU
                        )
                    self.assertFalse(engine.registered)

    def test_mooncake_failure_registration_lifetime(self):
        """Only a submitted read can leave DMA targeting registered buffers."""
        manifest = msgspec.structs.replace(
            _manifest(
                spec_digest="rank",
                storages={k: StorageMeta(nbytes=4, device="cpu") for k in ("a", "b")},
            ),
            source={"session_id": "seed", "addresses": {"a": 4096, "b": 8192}},
        )
        engine = _ByteCopyEngine(registration_limit=1)
        reader = mooncake.MooncakeTransport(engine, check_version=lambda: None)
        with contextlib.closing(reader):
            with self.assertRaisesRegex(RuntimeError, "registration failed"):
                reader.fetch(manifest=manifest, device=_CPU.device, storage=None)
            self.assertEqual(len(engine.registered), 1)
        self.assertFalse(engine.registered)

        for failure in (-1, RuntimeError("read failed")):
            engine = _ByteCopyEngine()
            reader = mooncake.MooncakeTransport(engine, check_version=lambda: None)
            with (
                self.subTest(failure=failure),
                mock.patch.object(mooncake, "_FAILED_READS", []) as retained,
                mock.patch.object(
                    engine, "batch_transfer_sync_read", side_effect=[failure]
                ),
            ):
                with contextlib.closing(reader):
                    with self.assertRaisesRegex(RuntimeError, "read failed"):
                        reader.fetch(
                            manifest=manifest, device=_CPU.device, storage=None
                        )
                reader.close()
                self.assertIn(reader, retained)
                self.assertEqual(len(engine.registered), 2)

    def test_peer_registered_snapshot_round_trip(self):
        """Seed warmup must not change private bytes, and stale reads must fail."""
        engine = _ByteCopyEngine()
        publisher = peer_mod.PeerPublisher(self._peer_config(engine, "seed"))
        spec = _spec(tp_size=1)
        tag = spec.digest()
        expected = {"proj": [1, 2, 3, 4], "buf": [10, 20]}
        storages = {k: torch.tensor(v, dtype=torch.uint8) for k, v in expected.items()}
        metadata = {
            "proj": StorageMeta(nbytes=4, device="cpu", sharing="shared_ro"),
            "buf": StorageMeta(nbytes=2, device="cpu"),
        }

        def read(url, tag=None, version=None):
            return registry.lookup(tag=tag, version=version)

        with (
            contextlib.closing(publisher.get_export_transport()) as export,
            mock.patch.object(peer_mod, "read_seed_metadata", read),
        ):
            manifest = _manifest(spec_digest=tag, storages=metadata)
            regions = export.publish(storages=storages, storages_meta=metadata)
            # Address order on the wire need not match manifest storage order.
            regions["addresses"] = dict(reversed(regions["addresses"].items()))
            manifest = msgspec.structs.replace(manifest, source=regions)
            publisher.stage(tag=tag, manifest=manifest)
            publisher.commit(group_tag=tag, version=manifest.version)
            registry = peer_mod.PeerRegistry.from_shards(
                [publisher.startup_shard()], tp_size=1
            )
            seed_regions = engine.registered.copy()
            storages["buf"].zero_()

            source = self._discover_peer(engine, spec)
            version = source.get_committed_version(group_tag=tag)
            self.assertIsNone(
                source.lookup(tag="missing", version=version, device_config=_CPU)
            )
            found, reader = source.lookup(tag=tag, version=version, device_config=_CPU)
            with contextlib.closing(reader):
                copied = reader.fetch(manifest=found, device=_CPU.device, storage=None)
            self.assertEqual(engine.registered, seed_regions)
            self.assertEqual({k: v.tolist() for k, v in copied.items()}, expected)

            found, reader = source.lookup(tag=tag, version=version, device_config=_CPU)

            def restart_during_registration(ptr, size):
                nonlocal registry
                registry = msgspec.structs.replace(registry, version="restarted")
                return _ByteCopyEngine.register_memory(engine, ptr, size)

            with (
                mock.patch.object(
                    engine, "register_memory", restart_during_registration
                ),
                contextlib.closing(reader),
            ):
                with self.assertRaisesRegex(RuntimeError, "snapshot changed"):
                    reader.fetch(manifest=found, device=_CPU.device, storage=None)
            self.assertEqual(engine.registered, seed_regions)
        self.assertFalse(engine.registered)

    def test_peer_hit_can_publish_to_store_and_reload_without_raw_weights(self):
        def install(*, skeleton, storages, **kwargs):
            skeleton.proj.weight = nn.Parameter(
                storages["proj"].view(torch.float32).view(2, 2)
            )
            skeleton.register_buffer("buf", storages["buf"])
            return skeleton

        metadata = {
            "proj": StorageMeta(nbytes=16, device="cpu", sharing="shared_ro"),
            "buf": StorageMeta(nbytes=4, device="cpu"),
        }
        manifest = _manifest(storages=metadata)
        reader = _MemoryTransport(zero_copy=True)
        reader.published = {
            k: torch.arange(m.nbytes, dtype=torch.uint8) for k, m in metadata.items()
        }
        from sglang.srt.weight_cache.sources.local_daemon import LocalDaemonSource

        peer = _MemorySource((manifest, reader))
        store = _MemoryStore()
        config = _load_config(
            weight_cache_mode="client",
            weight_cache_socket="/nonexistent/sglang_weight_cache.sock",
        )
        local = LocalDaemonSource(config)
        loader = snapshot_loader.WeightSnapshotLoader(
            config, sources=[local, peer, store], publisher=store
        )
        with (
            mock.patch.object(
                snapshot_loader, "path_checkpoint_id", return_value="rev1"
            ),
            self._owner_parts(),
            _topology(),
            mock.patch.object(load_diff, "install", install),
            mock.patch.object(validator, "validate"),
            mock.patch.object(
                load_diff, "export", side_effect=AssertionError("re-export")
            ),
            mock.patch.object(loader, "_load_raw", side_effect=AssertionError("raw")),
            mock.patch.object(
                store, "get_committed_version", wraps=store.get_committed_version
            ) as read_store,
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
            read_store.assert_not_called()
            self.assertTrue(reader.closed)
            self.assertFalse(store.commits)
            saved = loader.publish_snapshot()
            # A copy-out cannot revoke the original read-only mapping.
            self.assertTrue(shares_weights(loader))
            self.assertNotEqual(saved.version, manifest.version)
            self.assertEqual(saved.source, {"kind": "memory"})
            self.assertEqual(saved.storages, metadata)
            self.assertEqual(saved.load_diff, manifest.load_diff)
            self.assertEqual(saved.attestation, manifest.attestation)
            for key, data in reader.published.items():
                torch.testing.assert_close(store.publish_transport.published[key], data)

            # On restart the peer is gone. Use the stored version without rewriting it.
            restarted = snapshot_loader.WeightSnapshotLoader(
                _load_config(), sources=[store], publisher=store
            )
            restarted.load_model(model_config=_model_config(), device_config=_CPU)
            read_store.assert_called_once()
            self.assertEqual(store.publish_transport.fetches, 1)
            self.assertIs(restarted.publish_snapshot(), saved)

    def test_failed_write_back_preserves_prior_store_version(self):
        def peer_version(version, data):
            reader = _MemoryTransport()
            reader.published = {"buf": data}
            meta = StorageMeta(nbytes=data.nbytes, device="cpu", sharing="private")
            return _manifest(version=version, storages={"buf": meta}), reader

        original = torch.arange(4, dtype=torch.uint8)
        replacement = original + 10
        for sync in (2, 3):
            with (
                self.subTest(sync=sync),
                self._owner_parts(),
                _topology(),
                _mock_snapshot_install() as install,
                mock.patch.object(validator, "validate"),
            ):
                peer = _MemorySource(peer_version("old", original))
                store = _MemoryStore()
                loader = snapshot_loader.WeightSnapshotLoader(
                    _load_config(), sources=[peer, store], publisher=store
                )
                loader.load_model(model_config=_model_config(), device_config=_CPU)
                old = loader.publish_snapshot()
                old_transport = store.publish_transport
                (group_tag,) = store.commits

                peer.found = peer_version("new", replacement)
                loader.load_model(model_config=_model_config(), device_config=_CPU)
                with (
                    mock.patch.object(
                        snapshot_loader, "sync_ranks", _sync_failing_at(sync)
                    ),
                    mock.patch.object(store, "commit", wraps=store.commit) as commit,
                    self.assertRaisesRegex(RuntimeError, f"sync {sync}"),
                ):
                    loader.publish_snapshot()

                self.assertEqual(commit.call_count, 0 if sync == 2 else 1)
                failed = store.publish_transport
                self.assertIsNot(failed, old_transport)
                torch.testing.assert_close(failed.published["buf"], replacement)
                self.assertTrue(failed.closed)
                self.assertFalse(old_transport.closed)
                self.assertEqual(store.commits, {group_tag: old.version})
                self.assertEqual(list(store.staged.values()), [(old, old_transport)])

                peer.found = None
                loader.load_model(model_config=_model_config(), device_config=_CPU)
                self.assertIs(loader.publish_snapshot(), old)
                self.assertEqual(old_transport.fetches, 1)
                restored = install.call_args.kwargs["storages"]["buf"]
                torch.testing.assert_close(restored, original)

    def test_discard_before_commit_rejects_late_commit(self):
        store = _MemoryStore()
        manifest = _manifest()
        store.get_export_transport()
        store.stage(tag="rank", manifest=manifest)
        for _ in range(2):
            store.discard(tag="rank", group_tag="group", version=manifest.version)
            with self.assertRaisesRegex(RuntimeError, "revoked"):
                store.commit(group_tag="group", version=manifest.version)
            self.assertFalse(store.commits)
            self.assertFalse(store.staged)

    def test_non_leader_discard_before_or_after_leader_commit(self):
        for committed in (False, True):
            with self.subTest(committed=committed):
                backend = _MemoryBackend()
                leader = _MemoryStore(backend=backend)
                follower = _MemoryStore(backend=backend)
                for version in ("v1", "v2"):
                    for rank, store in enumerate((leader, follower)):
                        store.get_export_transport()
                        store.stage(
                            tag=f"rank{rank}",
                            manifest=_manifest(tp_rank=rank, version=version),
                        )
                    if version == "v1" or committed:
                        leader.commit(group_tag="group", version=version)

                # The follower can reach rollback before the leader, even
                # while the leader's commit is still in flight.
                follower.discard(tag="rank1", group_tag="group", version="v2")
                self.assertEqual(leader.get_committed_version(group_tag="group"), "v1")
                self.assertNotIn(("rank1", "v2"), backend.staged)
                self.assertIn(("rank0", "v2"), backend.staged)
                with self.assertRaisesRegex(RuntimeError, "revoked"):
                    leader.commit(group_tag="group", version="v2")

                leader.discard(tag="rank0", group_tag="group", version="v2")
                self.assertEqual(
                    follower.get_committed_version(group_tag="group"), "v1"
                )
                self.assertEqual(
                    set(backend.staged), {("rank0", "v1"), ("rank1", "v1")}
                )

    def test_stale_discard_preserves_newer_commit(self):
        store = _MemoryStore()
        for version in ("old", "stale", "new"):
            store.get_export_transport()
            store.stage(tag="rank", manifest=_manifest(version=version))
            store.commit(group_tag="group", version=version)

        for _ in range(2):
            store.discard(tag="rank", group_tag="group", version="stale")
            self.assertEqual(store.get_committed_version(group_tag="group"), "new")

        # Rolling back the newer commit must not resurrect the discarded one.
        store.discard(tag="rank", group_tag="group", version="new")
        self.assertEqual(store.get_committed_version(group_tag="group"), "old")
        self.assertEqual(list(store.staged), [("rank", "old")])

    def test_ranks_must_agree_on_discovery_before_lookup(self):
        group = mock.Mock(rank_in_group=0, world_size=2, ranks=[4, 5])
        reader = _MemoryTransport()
        loader = _loader(_load_config(group=group), found=(_manifest(), reader))
        source = loader.sources[0]
        source.discover_publication = lambda **kwargs: b"publication-a"

        def gather(message):
            local = msgspec.msgpack.decode(message.agree, type=PreLoadAgree)
            self.assertEqual(local.discovery_key, b"publication-a")
            peer = msgspec.structs.replace(local, discovery_key=b"publication-b")
            return [message, RankMessage(agree=msgspec.msgpack.encode(peer))]

        group.all_gather_object.side_effect = gather
        with (
            _topology(),
            mock.patch.object(torch.distributed, "get_backend", return_value="gloo"),
            mock.patch.object(torch.distributed, "monitored_barrier"),
            mock.patch.object(source, "lookup", wraps=source.lookup) as lookup,
            self.assertRaisesRegex(RuntimeError, r"\[rank 5\].*conflicting agreement"),
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
        lookup.assert_not_called()
        self.assertEqual(reader.fetches, 0)

    def test_peer_rank_miss_releases_hit_before_store_lookup(self):
        reader, disk = _MemoryTransport(), _MemoryTransport()
        peer = _MemorySource((_manifest(), reader))
        store = _MemoryStore((_manifest(version="disk"), disk))
        loader = snapshot_loader.WeightSnapshotLoader(
            _load_config(), sources=[peer, store]
        )
        sync = _sync_failing_at(
            peer_payload=msgspec.msgpack.encode(LookupStatus(found=False)),
            peer_payload_at=2,
        )

        def disk_version(*, group_tag):
            self.assertTrue(reader.closed)
            return "disk"

        with (
            self._owner_parts(sync_ranks=sync),
            _topology(),
            _mock_snapshot_install(),
            mock.patch.object(validator, "validate"),
            mock.patch.object(store, "get_committed_version", disk_version),
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertEqual(reader.fetches, 0)
        self.assertEqual(disk.fetches, 1)
        self.assertEqual(loader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)

    def test_all_sources_miss_before_checkpoint_load(self):
        peer, store = _MemorySource(), _MemoryStore()
        loader = snapshot_loader.WeightSnapshotLoader(
            _load_config(), sources=[peer, store]
        )
        with (
            self._owner_parts(),
            _topology(),
            mock.patch.object(
                store, "get_committed_version", return_value=None
            ) as lookup,
            mock.patch.object(
                snapshot_loader, "build_load_spec", wraps=build_load_spec
            ) as build,
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertEqual(loader.origin, snapshot_loader.WeightsOrigin.RAW)
        build.assert_called_once()
        lookup.assert_called_once()

    def test_veto_or_failed_transfer_never_tries_the_next_source(self):
        for stage in ("veto", "fetch", "validation"):
            reader = _MemoryTransport(
                fetch_error=RuntimeError("fetch") if stage == "fetch" else None
            )
            peer = _MemorySource(None if stage == "veto" else (_manifest(), reader))
            peer.validate_fallback = mock.Mock(side_effect=RuntimeError("veto"))
            store = _MemoryStore()
            loader = snapshot_loader.WeightSnapshotLoader(
                _load_config(), sources=[peer, store], publisher=store
            )
            with (
                self.subTest(stage=stage),
                self._owner_parts(),
                _topology(),
                _mock_snapshot_install(),
                mock.patch.object(
                    validator, "validate", side_effect=RuntimeError("validation")
                ),
                mock.patch.object(store, "get_committed_version") as read_store,
                self.assertRaisesRegex(RuntimeError, stage),
            ):
                loader.load_model(model_config=_model_config(), device_config=_CPU)
            read_store.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "load_model"):
                loader.publish_snapshot()
            self.assertFalse(store.commits)

    def test_source_order_and_publisher_binding_are_part_of_rank_agreement(self):
        peer, store = _MemorySource(), _MemoryStore()
        messages = []
        for sources, publisher in (
            ([peer, store], store),
            ([store, peer], store),
            ([peer, store], peer),
        ):
            loader = snapshot_loader.WeightSnapshotLoader(
                _load_config(), sources=sources, publisher=publisher
            )
            sync = _sync_failing_at(1)
            with (
                _topology(),
                mock.patch.object(snapshot_loader, "sync_ranks", sync),
                self.assertRaisesRegex(RuntimeError, "sync 1"),
            ):
                loader.load_model(model_config=_model_config(), device_config=_CPU)
            messages.append(sync.calls[0].agree)
        self.assertEqual(len(set(messages)), 3)

    def test_publish_snapshot_requires_owner_and_fresh_load(self):
        reader = _loader(_load_config(), owner=False)
        with self.assertRaisesRegex(RuntimeError, "owner"):
            reader.publish_snapshot()
        owner = _loader(_load_config(), owner=True)
        with self.assertRaisesRegex(RuntimeError, "load_model"):
            owner.publish_snapshot()

    def test_every_rank_mints_the_version_from_all_attestations(self):
        def message(attestation_hash, nonce=b""):
            payload = PublishPlan(
                shares_memory=True,
                attestation_sha256=bytes([attestation_hash]) * 32,
                nonce=nonce,
            )
            return RankMessage(payload=msgspec.msgpack.encode(payload))

        gathered = [message(0, bytes(16)), message(1)]
        changed = [message(0, bytes(16)), message(2)]
        versions = []
        for rank, attestation, messages in (
            (0, b"a0", gathered),
            (1, b"a1", gathered),
            (0, b"a0", changed),
        ):
            group = SimpleNamespace(rank_in_group=rank, world_size=2)
            loader = _loader(_load_config(group=group), owner=True)
            with self._owner_parts(
                observe=lambda **kwargs: mock.Mock(attestation=attestation),
                sync_ranks=lambda *, group, message: messages,
            ):
                _, manifest = self._publish(loader, _MemoryTransport(), group=group)
            self.assertEqual(manifest.spec_digest, _spec_digest(rank))
            self.assertEqual(bool(loader.publisher.commits), rank == 0)
            versions.append(manifest.version)
        self.assertEqual(versions[0], versions[1])
        self.assertNotEqual(versions[0], versions[2])

    def test_every_owner_is_read_only_before_the_snapshot_is_visible(self):
        loader, seen = _loader(_load_config(), owner=True), []
        commit = loader.publisher.commit

        def watched_commit(*, group_tag, version):
            seen.append(shares_weights(loader))
            commit(group_tag=group_tag, version=version)

        loader.publisher.commit = watched_commit

        # This rank publishes a private buffer only; its peer shares a storage.
        def private(*, model, constructed, spec):
            return {"buf": torch.zeros(4, dtype=torch.uint8)}, b"tables"

        peer = msgspec.msgpack.encode(
            PublishPlan(shares_memory=True, attestation_sha256=bytes(32))
        )
        with self._owner_parts(export=private, sync_ranks=_sync_failing_at(None, peer)):
            self._publish(loader, _MemoryTransport())
        self.assertEqual(seen, [True])
        self.assertTrue(shares_weights(loader))

    def test_independent_publications_keep_their_own_commit_markers(self):
        backend = _MemoryBackend()
        with (
            self._owner_parts(sync_ranks=sync_ranks),
            _mock_snapshot_install(),
            mock.patch.object(validator, "validate"),
        ):
            for rank in (0, 1):  # two shards that each decide alone
                loader = _loader(
                    _load_config(group=None),
                    owner=True,
                    backend=backend,
                    publish_transport=_MemoryTransport(),
                )
                with _topology(tp_rank=rank):
                    loader.load_model(model_config=_model_config(), device_config=_CPU)
                    loader.publish_snapshot()
            self.assertEqual(len(backend.commits), 2)
            for rank in (0, 1):
                reader = _loader(_load_config(group=None), backend=backend)
                with _topology(tp_rank=rank):
                    reader.load_model(model_config=_model_config(), device_config=_CPU)
                self.assertIs(reader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)

    def test_a_one_rank_load_finds_its_marker_however_it_syncs(self):
        world_of_one = SimpleNamespace(rank_in_group=0, world_size=1, ranks=[0])
        for owner_group, reader_group in ((world_of_one, None), (None, world_of_one)):
            with self.subTest(owner=owner_group, reader=reader_group):
                backend = _MemoryBackend()
                loader = _loader(
                    _load_config(group=owner_group),
                    owner=True,
                    backend=backend,
                    publish_transport=_MemoryTransport(),
                )
                with (
                    self._owner_parts(sync_ranks=sync_ranks),
                    _topology(tp_size=1),
                    _mock_snapshot_install(),
                    mock.patch.object(validator, "validate"),
                ):
                    loader.load_model(model_config=_model_config(), device_config=_CPU)
                    loader.publish_snapshot()
                    reader = _loader(_load_config(group=reader_group), backend=backend)
                    reader.load_model(model_config=_model_config(), device_config=_CPU)
                    self.assertIs(reader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)

    def test_owner_failure_on_any_rank_leaves_nothing_findable(self):
        def export(*, model, constructed, spec):
            raise ValueError("unsupported tensor")

        cases = {
            "own export fails": (dict(export=export), "unsupported tensor", 1, False),
            # After D1 and E1: sorting the storages into shared and private.
            "own export cannot be classified": (
                dict(export=lambda *, model, constructed, spec: ({"proj": None}, b"")),
                "Expected a tensor for snapshot storage proj",
                1,
                False,
            ),
            "peer fails to prepare": (
                dict(sync_ranks=_sync_failing_at(1)),
                "sync 1",
                1,
                True,
            ),
            "peer fails to stage": (
                dict(sync_ranks=_sync_failing_at(2)),
                "sync 2",
                2,
                True,
            ),
            "commit fails": (dict(sync_ranks=_sync_failing_at(3)), "sync 3", 3, True),
        }
        for name, (fakes, message, syncs, transport_created) in cases.items():
            with self.subTest(name):
                loader, transport = (
                    _loader(_load_config(), owner=True),
                    _MemoryTransport(),
                )
                fakes.setdefault("sync_ranks", _sync_failing_at())
                with self._owner_parts(**fakes):
                    with self.assertRaisesRegex(RuntimeError, message):
                        self._publish(loader, transport)
                # Every rank syncs, even one that failed, so no peer waits it out.
                self.assertEqual(len(fakes["sync_ranks"].calls), syncs)
                self.assertEqual(transport.closed, transport_created)
                self.assertFalse(loader.publisher.commits)
                self.assertFalse(loader.publisher.staged)

    def test_placement_change_before_publication_rejects_stale_expert_rows(self):
        loader = _loader(_load_config(), owner=True)
        transport = _MemoryTransport()
        loader.publisher.publish_transport = transport
        with self._owner_parts(), _topology():
            loader.load_model(model_config=_model_config(), device_config=_CPU)
            with (
                mock.patch.object(config, "_expert_placement", return_value="changed"),
                self.assertRaisesRegex(RuntimeError, "Expert placement changed"),
            ):
                loader.publish_snapshot()
        self.assertFalse(transport.published)
        self.assertFalse(loader.publisher.commits)

    def test_peer_stage_error_prevents_even_a_transient_commit(self):
        group = mock.Mock(rank_in_group=0, world_size=2, ranks=[4, 5])
        transport = _MemoryTransport()
        loader = _loader(
            _load_config(group=group), owner=True, publish_transport=transport
        )
        loader.publisher.commit = mock.Mock(wraps=loader.publisher.commit)

        def gather(message):
            peer = (
                RankMessage(error="staging failed")
                if loader.publisher.staged
                else message
            )
            return [message, peer]

        group.all_gather_object.side_effect = gather
        with (
            self._owner_parts(sync_ranks=sync_ranks),
            _topology(),
            mock.patch.object(torch.distributed, "get_backend", return_value="gloo"),
            mock.patch.object(torch.distributed, "monitored_barrier"),
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
            with self.assertRaisesRegex(RuntimeError, r"\[rank 5\].*staging failed"):
                loader.publish_snapshot()
        loader.publisher.commit.assert_not_called()
        self.assertFalse(loader.publisher.staged)
        self.assertTrue(transport.closed)

    def test_owner_exposes_the_snapshot_only_after_the_stage_sync(self):
        loader = _loader(_load_config(), owner=True)
        transport = _MemoryTransport()
        public = []
        staged = []

        def sync_ranks(*, group, message):
            public.append(bool(loader.publisher.commits))
            staged.append(bool(loader.publisher.staged))
            return [message]

        with self._owner_parts(sync_ranks=sync_ranks):
            _, manifest = self._publish(loader, transport)
        self.assertEqual(staged, [False, True, True])
        self.assertEqual(public, [False, False, True])
        self.assertEqual(list(loader.publisher.commits.values()), [manifest.version])

    def test_owner_does_not_publish_a_presharded_load(self):
        loader = _loader(
            _load_config(fallback_load_format=LoadFormat.PRESHARDED), owner=True
        )
        model_config = _model_config()
        sync = _sync_failing_at()
        with (
            self._owner_parts(sync_ranks=sync),
            _topology(),
            mock.patch.object(
                snapshot_loader, "get_model_loader", loader_mod.get_model_loader
            ),
            mock.patch.object(
                loader_mod.PreshardedModelLoader, "load_model", _load_tiny_model
            ),
        ):
            model = loader.load_model(model_config=model_config, device_config=_CPU)
            self.assertTrue(model.post_processed)
            with self.assertRaisesRegex(RuntimeError, "PreshardedModelLoader"):
                loader.publish_snapshot()
        self.assertIsNotNone(sync.calls[-1].error)
        self.assertFalse(loader.publisher.staged)
        self.assertFalse(loader.publisher.commits)

    def test_owner_does_not_publish_a_modelopt_load(self):
        loader = _loader(_load_config(), owner=True)
        model_config = _model_config(modelopt_quant="fp8")
        sync = _sync_failing_at()
        modelopt_model = _TinyModel(model_config.hf_config)
        with (
            self._owner_parts(sync_ranks=sync),
            _topology(),
            mock.patch.object(
                loader_mod.DefaultModelLoader,
                "_load_modelopt_base_model",
                return_value=modelopt_model,
            ) as load_modelopt,
            mock.patch.object(
                loader_mod.DefaultModelLoader,
                "construct_model",
                side_effect=AssertionError("ModelOpt must not use construct_model"),
            ),
        ):
            model = loader.load_model(model_config=model_config, device_config=_CPU)
            self.assertIs(model, modelopt_model)
            load_modelopt.assert_called_once_with(model_config)
            with self.assertRaisesRegex(RuntimeError, "ModelOpt"):
                loader.publish_snapshot()
        self.assertIsNotNone(sync.calls[-1].error)
        self.assertFalse(loader.publisher.staged)
        self.assertFalse(loader.publisher.commits)

    def test_core_loader_has_no_snapshot_hooks(self):
        self.assertFalse(hasattr(loader_mod.BaseModelLoader, "close"))
        self.assertTrue(hasattr(snapshot_loader.WeightSnapshotLoader, "close"))
        self.assertFalse(hasattr(loader_utils, "on_model_constructed"))
        self.assertFalse(hasattr(loader_utils, "notify_model_constructed"))

        called = []

        class ModelWithUnusedHook(_TinyModel):
            def prepare_snapshot_structure(self):
                called.append(True)

        with (
            mock.patch.object(
                loader_mod,
                "get_model_architecture",
                return_value=(ModelWithUnusedHook, "Tiny"),
            ),
            _topology(),
        ):
            loader_mod._initialize_model(_model_config(), LoadConfig())
        self.assertEqual(called, [])

    def test_reader_raw_load_records_nothing(self):
        def record(model):
            raise AssertionError("only an owner records construction")

        with (
            self._owner_parts(),
            mock.patch.object(load_diff, "record_construction", record),
            _topology(),
        ):
            loader = _loader(_load_config())
            model = loader.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertFalse(model.training)
        self.assertIs(loader.origin, snapshot_loader.WeightsOrigin.RAW)
        self.assertEqual(loader.preloaded_weights_bytes, 0)

    def _read(
        self,
        *,
        model_config=None,
        load_config=None,
        check_install_error=None,
        fetch_error=None,
        install_error=None,
        validate_error=None,
        failing_sync=None,
        zero_copy=False,
        peer_maps=False,
        attestation_error=None,
        storages=None,
        device_config=_CPU,
        preloaded_bytes=None,
    ):
        manifest = _manifest(
            storages=(
                {"proj": StorageMeta(nbytes=16, device="cpu")}
                if storages is None
                else storages
            )
        )
        self.transport = _MemoryTransport(
            fetch_error=fetch_error,
            zero_copy=zero_copy,
            preloaded_bytes=preloaded_bytes,
        )
        self.transport.published = {
            name: torch.zeros(meta.nbytes, dtype=torch.uint8)
            for name, meta in manifest.storages.items()
        }
        self.loader = _loader(
            load_config or _load_config(), found=(manifest, self.transport)
        )
        self.sync = _sync_failing_at(
            failing_sync,
            msgspec.msgpack.encode(LoadStatus(maps_shared=True)) if peer_maps else None,
            peer_payload_at=4,  # the load result sync
        )
        model_config = model_config or _model_config()

        def install(*, skeleton, manifest, storages, spec, dry_run=False):
            self.assertTrue(skeleton.proj.weight.is_meta)
            if dry_run:
                # Every rank agreed on the version and the lookup before any
                # builds a skeleton, whose constructor may run collectives.
                self.assertEqual(len(self.sync.calls), 2)
                self.assertEqual(self.transport.fetches, 0)
                self.assertTrue(storages["proj"].is_meta)
                self.assertEqual(
                    storages["proj"].nbytes, manifest.storages["proj"].nbytes
                )
                self.prepared_skeleton = skeleton
                if check_install_error is not None:
                    raise check_install_error
                return skeleton
            self.assertEqual(len(self.sync.calls), 3)  # version, lookup, skeleton
            self.assertFalse(storages["proj"].is_meta)
            skeleton.proj.weight = nn.Parameter(
                storages["proj"].view(torch.float32).reshape(2, 2)
            )
            self.skeleton = skeleton
            if install_error is not None:
                raise install_error
            return skeleton

        def check_format(*, attestation):
            if attestation_error is not None:
                raise attestation_error

        def validate(*, model, storages, attestation, spec):
            if validate_error is not None:
                raise validate_error
            self.assertFalse(model.training)

        with (
            _topology(),
            mock.patch.object(snapshot_loader, "sync_ranks", self.sync),
            mock.patch.multiple(
                validator,
                validate=validate,
                check_format=check_format,
            ),
            mock.patch.object(load_diff, "install", install),
        ):
            return self.loader.load_model(
                model_config=model_config, device_config=device_config
            )

    def test_modelopt_reader_skips_matching_unquantized_snapshot(self):
        for model_config, load_config, raw_loader in (
            (
                _model_config(modelopt_quant="fp8"),
                _load_config(),
                loader_mod.ModelOptModelLoader,
            ),
            (
                _model_config(),
                _load_config(modelopt_config=ModelOptConfig(quant="fp8")),
                loader_mod.DefaultModelLoader,
            ),
        ):
            with (
                self.subTest(raw_loader=raw_loader),
                mock.patch.object(raw_loader, "load_model", _load_tiny_model),
            ):
                model = self._read(model_config=model_config, load_config=load_config)
                agree = msgspec.msgpack.decode(
                    self.sync.calls[0].agree, type=PreLoadAgree
                )
                self.assertFalse(agree.eligible)
                self.assertEqual(self.transport.fetches, 0)
                self.assertIs(self.loader.origin, snapshot_loader.WeightsOrigin.RAW)
                self.assertTrue(model.post_processed)

    def test_reader_installs_without_post_processing(self):
        model = self._read(zero_copy=True)
        self.assertIs(model, self.prepared_skeleton)
        self.assertFalse(model.post_processed)
        self.assertFalse(model.proj.quant_method.processed)
        self.assertEqual(len(self.sync.calls), 4)  # version, lookup, skeleton, load
        self.loader.close()
        self.assertTrue(self.transport.closed)
        self.assertIs(
            snapshot_loader._LOADED_SNAPSHOT_MAPPINGS[-1][0], self.transport.storage
        )
        torch.testing.assert_close(model.proj.weight, torch.zeros(2, 2))

    def test_preloaded_weights_bytes_reported_for_zero_copy_reader(self):
        # Copy-only reader allocates its own weights -> 0 preloaded bytes.
        self._read(zero_copy=False, preloaded_bytes=4096)
        self.assertEqual(self.loader.preloaded_weights_bytes, 0)

        # Explicit transport byte count (e.g. VMM allocation bytes).
        self._read(zero_copy=True, preloaded_bytes=4096)
        self.assertEqual(self.loader.preloaded_weights_bytes, 4096)

        # Fallback estimate from manifest: sums only same-GPU shared_ro storages.
        fake_gpu = SimpleNamespace(device=torch.device("cuda"), gpu_id=0)
        storages = {
            "proj": StorageMeta(
                nbytes=16, device="cuda", device_uuid="GPU-0", sharing="shared_ro"
            ),
            "other_gpu": StorageMeta(
                nbytes=32, device="cuda", device_uuid="GPU-1", sharing="shared_ro"
            ),
            "private_gpu": StorageMeta(
                nbytes=64, device="cuda", device_uuid="GPU-0", sharing="private"
            ),
            "cpu_buf": StorageMeta(nbytes=128, device="cpu", sharing="shared_ro"),
        }
        with (
            mock.patch.object(
                snapshot_loader.current_platform,
                "get_device_uuid",
                return_value="GPU-0",
            ),
            mock.patch.object(torch.cuda, "current_stream") as stream,
        ):
            self._read(zero_copy=True, storages=storages, device_config=fake_gpu)
        stream.return_value.synchronize.assert_called_once()
        self.assertEqual(self.loader.preloaded_weights_bytes, 16)

        # Invalid transport metadata fails the load and leaves 0.
        for bad in (-1, True):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RuntimeError, "preloaded_weights_bytes"):
                    self._read(zero_copy=True, preloaded_bytes=bad)
                self.assertEqual(self.loader.preloaded_weights_bytes, 0)

    def test_copy_only_reader_closes_transport_and_does_not_pin_mappings(self):
        before = len(snapshot_loader._LOADED_SNAPSHOT_MAPPINGS)
        model = self._read(zero_copy=False)
        self.assertEqual(len(snapshot_loader._LOADED_SNAPSHOT_MAPPINGS), before)
        self.assertTrue(self.transport.closed)
        torch.testing.assert_close(model.proj.weight, torch.zeros(2, 2))

        for failure in (
            {"install_error": RuntimeError("install")},
            {"validate_error": RuntimeError("validate")},
        ):
            with self.subTest(failure=failure):
                with self.assertRaises(RuntimeError):
                    self._read(zero_copy=False, **failure)
                self.assertEqual(len(snapshot_loader._LOADED_SNAPSHOT_MAPPINGS), before)
                self.assertTrue(self.transport.closed)

    def test_zero_copy_owner_shares_and_rollback_drains_after_discard(self):
        transport = _MemoryTransport(zero_copy=True)
        loader = _loader(_load_config(), owner=True)
        with self._owner_parts():
            self._publish(loader, transport)
        self.assertTrue(shares_weights(loader))

        order = []
        rb_transport = _MemoryTransport(zero_copy=True)
        rb_transport.drain = lambda: (order.append("drain"), True)[1]
        rb_transport.close = lambda: order.append("close")
        rb_source = _loader(_load_config(), owner=True)
        orig_discard = rb_source.publisher.discard
        rb_source.publisher.discard = lambda **kw: (
            order.append("discard"),
            orig_discard(**kw),
        )
        with (
            self._owner_parts(sync_ranks=_sync_failing_at(3)),
            self.assertRaisesRegex(RuntimeError, "sync 3"),
        ):
            self._publish(rb_source, rb_transport)
        self.assertEqual(order, ["discard", "drain", "close"])

        # When drain() reports active readers (False), rollback retains the
        # transport and skips close().
        stuck_order = []
        stuck_transport = _MemoryTransport(zero_copy=True)
        stuck_transport.drain = lambda: (stuck_order.append("drain"), False)[1]
        stuck_transport.close = lambda: stuck_order.append("close")
        stuck_source = _loader(_load_config(), owner=True)
        orig_d2 = stuck_source.publisher.discard
        stuck_source.publisher.discard = lambda **kw: (
            stuck_order.append("discard"),
            orig_d2(**kw),
        )
        retained_before = len(snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS)
        with (
            self._owner_parts(sync_ranks=_sync_failing_at(3)),
            self.assertRaisesRegex(RuntimeError, "sync 3"),
        ):
            self._publish(stuck_source, stuck_transport)
        self.assertEqual(stuck_order, ["discard", "drain"])
        self.assertEqual(
            len(snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS), retained_before + 1
        )
        self.assertIs(
            snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS[-1], stuck_transport
        )

        # When discard raises after commit, rollback retains transport without
        # calling drain() or close().
        err_transport = _MemoryTransport(zero_copy=True)
        err_transport.drain = mock.Mock(return_value=True)
        err_transport.close = mock.Mock()
        err_source = _loader(_load_config(), owner=True)
        err_source.publisher.discard = mock.Mock(side_effect=OSError("revoke failed"))
        retained_before = len(snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS)
        with (
            self._owner_parts(sync_ranks=_sync_failing_at(3)),
            self.assertRaisesRegex(RuntimeError, "sync 3"),
        ):
            self._publish(err_source, err_transport)
        err_transport.drain.assert_not_called()
        err_transport.close.assert_not_called()
        self.assertEqual(
            len(snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS), retained_before + 1
        )

        # Fail-once copy-only close() retains self._transport so _sync
        # retries close() cleanly instead of leaking the session open.
        close_attempts = [0]

        def _flaky_close():
            close_attempts[0] += 1
            if close_attempts[0] == 1:
                raise RuntimeError("transient close failure")
            self.transport.closed = True

        with self.assertRaisesRegex(RuntimeError, "transient close failure"):
            self.transport = _MemoryTransport(zero_copy=False)
            self.transport.close = _flaky_close
            manifest = _manifest(
                storages={"proj": StorageMeta(nbytes=16, device="cpu")}
            )
            self.transport.published = {"proj": torch.zeros(16, dtype=torch.uint8)}
            self.loader = _loader(_load_config(), found=(manifest, self.transport))
            self.sync = _sync_failing_at()
            with (
                _topology(),
                mock.patch.object(snapshot_loader, "sync_ranks", self.sync),
                mock.patch.multiple(
                    validator,
                    validate=lambda **kw: None,
                    check_format=lambda **kw: None,
                ),
                mock.patch.object(
                    load_diff,
                    "install",
                    lambda *, skeleton, manifest, storages, spec, dry_run=False: (
                        skeleton
                    ),
                ),
            ):
                self.loader.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertEqual(close_attempts[0], 2)
        self.assertTrue(self.transport.closed)

    def test_weights_are_shared_while_any_rank_maps_them(self):
        for name, zero_copy, peer_maps, shared in (
            ("every rank copies", False, False, False),
            ("this rank maps", True, False, True),
            ("a peer maps", False, True, True),
        ):
            with self.subTest(name):
                self._read(zero_copy=zero_copy, peer_maps=peer_maps)
                self.assertIs(
                    self.loader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT
                )
                self.assertEqual(shares_weights(self.loader), shared)
        self.assertFalse(shares_weights(None))

    def test_an_unknown_payload_stops_the_load_and_its_publication(self):
        loader = _loader(_load_config(), owner=True)
        with (
            self._owner_parts(),
            _topology(),
            mock.patch.object(
                snapshot_loader,
                "sync_ranks",
                _sync_failing_at(None, b"\xc1", peer_payload_at=3),  # raw result
            ),
        ):
            with self.assertRaises(msgspec.DecodeError):
                loader.load_model(model_config=_model_config(), device_config=_CPU)
            # The raw model this owner loaded cannot be published.
            with self.assertRaisesRegex(RuntimeError, "load_model"):
                loader.publish_snapshot()
        self.assertFalse(loader.publisher.commits)

    def test_decode_payloads_enforces_typed_msgspec_structs(self):
        for bad in (
            {"maps_shared": 1},  # int is not bool in strict mode
            {"maps_shared": True, "extra": 0},  # unknown field
            {},  # missing required field
            [True],  # wrong container
        ):
            with self.subTest(bad=bad), self.assertRaises(msgspec.ValidationError):
                decode_payloads(
                    [RankMessage(payload=msgspec.msgpack.encode(bad))], LoadStatus
                )
        good = RankMessage(
            payload=msgspec.msgpack.encode(LoadStatus(maps_shared=False))
        )
        self.assertEqual(
            decode_payloads([good], LoadStatus),
            [LoadStatus(maps_shared=False)],
        )

    def test_a_publish_plan_needs_a_full_hash_and_the_leaders_nonce(self):
        for name, payload in (
            (
                "short hash",
                PublishPlan(
                    shares_memory=True, attestation_sha256=b"h", nonce=bytes(16)
                ),
            ),
            (
                "no leader nonce",
                PublishPlan(
                    shares_memory=True, attestation_sha256=bytes(32), nonce=b""
                ),
            ),
        ):
            with self.subTest(name):
                loader = _loader(_load_config(), owner=True)
                peer = msgspec.msgpack.encode(
                    PublishPlan(shares_memory=False, attestation_sha256=bytes(32))
                )
                sync = _sync_failing_at(None, peer)

                def leader_messages(*, group, message, sync=sync, payload=payload):
                    messages = sync(group=group, message=message)
                    if len(sync.calls) == 1:  # the first publish sync
                        return [RankMessage(payload=msgspec.msgpack.encode(payload))]
                    return messages

                with self._owner_parts(sync_ranks=leader_messages):
                    with self.assertRaisesRegex(RuntimeError, "malformed version"):
                        self._publish(loader, _MemoryTransport())
                self.assertFalse(loader.publisher.commits)

    def test_an_unknown_attestation_format_stops_every_rank_before_fetch(self):
        with (
            mock.patch.object(
                snapshot_loader.WeightSnapshotLoader,
                "_build_skeleton",
                autospec=True,
                side_effect=snapshot_loader.WeightSnapshotLoader._build_skeleton,
            ) as build,
            self.assertRaisesRegex(RuntimeError, "attestation format 9"),
        ):
            self._read(attestation_error=ValueError("attestation format 9"))
        build.assert_not_called()  # stopped before the skeleton was built
        self.assertEqual(self.transport.fetches, 0)
        # Attestation format is rejected BEFORE the lookup sync so no peer rank
        # can enter _build_skeleton() and deadlock in a constructor collective.
        self.assertEqual(len(self.sync.calls), 2)
        self.assertIn("attestation format 9", self.sync.calls[1].error)

    def test_reader_check_install_failure_syncs_before_fetch(self):
        for failures, error, syncs in (
            ({"check_install_error": ValueError("bad manifest")}, "bad manifest", 3),
            ({"failing_sync": 2}, "sync 2", 2),
        ):
            with self.subTest(failures=failures):
                with self.assertRaisesRegex(RuntimeError, error):
                    self._read(**failures)
                self.assertEqual(len(self.sync.calls), syncs)
                self.assertEqual(self.transport.fetches, 0)
                self.assertTrue(self.transport.closed)

    def test_reader_skeleton_init_rejects_explicit_cuda_allocation(self):
        class ModelWithCudaAllocation(_TinyModel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.buffer = torch.empty(1, device="cuda")

        with (
            mock.patch.object(
                loader_mod,
                "get_model_architecture",
                return_value=(ModelWithCudaAllocation, "Tiny"),
            ),
            self.assertRaisesRegex(RuntimeError, "allocate accelerator memory"),
        ):
            self._read()
        self.assertEqual(len(self.sync.calls), 3)  # version, lookup, skeleton
        self.assertEqual(self.transport.fetches, 0)
        self.assertTrue(self.transport.closed)

    def test_reader_load_failure_syncs_and_keeps_bound_storage(self):
        for failures, error, mapped in (
            ({"fetch_error": RuntimeError("fetch")}, "fetch", False),
            ({"install_error": RuntimeError("install")}, "install", True),
            ({"validate_error": RuntimeError("validate")}, "validate", True),
            ({"failing_sync": 4}, "sync 4", True),
        ):
            with self.subTest(failures=failures):
                with self.assertRaisesRegex(RuntimeError, error):
                    self._read(zero_copy=True, **failures)
                # version, lookup, skeleton, load
                self.assertEqual(len(self.sync.calls), 4)
                if failures.get("failing_sync") is None:
                    self.assertIn(error, self.sync.calls[-1].error)
                self.loader.close()
                self.assertTrue(self.transport.closed)
                if mapped:
                    self.assertIs(
                        snapshot_loader._LOADED_SNAPSHOT_MAPPINGS[-1][0],
                        self.transport.storage,
                    )
                    torch.testing.assert_close(
                        self.skeleton.proj.weight, torch.zeros(2, 2)
                    )

    def test_reader_rejects_another_ranks_manifest_before_fetch(self):
        transport = _MemoryTransport()
        loader = _loader(_load_config(), found=(_manifest(tp_rank=1), transport))
        sync = _sync_failing_at()
        with (
            _topology(tp_rank=0),
            mock.patch.object(snapshot_loader, "sync_ranks", sync),
            self.assertRaisesRegex(RuntimeError, "published for LoadSpec"),
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertIsNone(sync.calls[0].error)  # the version sync
        self.assertIn("published for LoadSpec", sync.calls[1].error)
        self.assertEqual(transport.fetches, 0)
        self.assertTrue(transport.closed)

    def test_pre_load_sync_agrees_on_group_spec_role_and_eligibility(self):
        messages = []

        def sync_ranks(*, group, message):
            messages.append(message)
            if message.error is not None:
                raise RuntimeError(message.error)
            return [message, message]

        failing = _loader(_load_config())
        failing.sources[0].get_committed_version = mock.Mock(
            side_effect=OSError("daemon refused")
        )
        with self._owner_parts(sync_ranks=sync_ranks):
            for loader, rank, size in (
                (_loader(_load_config()), 0, 2),
                (_loader(_load_config()), 1, 2),
                (_loader(_load_config()), 0, 4),
            ):
                with _topology(rank, size):
                    loader.load_model(model_config=_model_config(), device_config=_CPU)
            with _topology(0, 2), self.assertRaisesRegex(RuntimeError, "refused"):
                failing.load_model(model_config=_model_config(), device_config=_CPU)
        # A miss agrees on the spec, checks fallback, then reports the raw result.
        pre_load_messages = messages[::3]
        self.assertEqual(pre_load_messages[0].agree, pre_load_messages[1].agree)
        self.assertNotEqual(pre_load_messages[2].agree, pre_load_messages[0].agree)
        self.assertIn("daemon refused", pre_load_messages[3].error)
        agreed = msgspec.msgpack.decode(pre_load_messages[0].agree, type=PreLoadAgree)
        self.assertEqual(
            agreed,
            PreLoadAgree(
                group_spec_digest=_spec().digest(include_rank=False),
                eligible=True,
                publisher_id=None,
                fallback_format=("format", "auto"),
                sources=(("peer", False),),
            ),
        )
        # The version rides in the typed payload, None on a miss.
        self.assertEqual(
            decode_payloads(pre_load_messages[:1], SelectedVersion),
            [SelectedVersion(version=None)],
        )

        # Reader vs owner and eligible vs raw-only must disagree on agree.
        role_messages = []
        with (
            self._owner_parts(
                sync_ranks=lambda *, group, message: (
                    role_messages.append(message) or [message, message]
                )
            ),
            _topology(tp_rank=0),
        ):
            _loader(_load_config(), owner=False).load_model(
                model_config=_model_config(), device_config=_CPU
            )
            _loader(_load_config(), owner=True).load_model(
                model_config=_model_config(), device_config=_CPU
            )
            with get_context().override_server_args(elastic_ep_backend="mooncake"):
                _loader(_load_config(), owner=False).load_model(
                    model_config=_model_config(), device_config=_CPU
                )
        self.assertEqual(len({message.agree for message in role_messages[::3]}), 3)

        # When the ranks reject the lookup, a rank that found a snapshot releases it.
        transport = _MemoryTransport()
        rejected = _loader(_load_config(), found=(_manifest(), transport))
        with (
            _topology(tp_rank=0),
            mock.patch.object(validator, "check_format"),
            mock.patch.object(
                snapshot_loader, "sync_ranks", sync := _sync_failing_at(2)
            ),
        ):
            with self.assertRaises(RuntimeError):
                rejected.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertIsNone(sync.calls[1].error)  # rejected by a peer, not locally
        self.assertTrue(transport.closed)

    def _load_as_rank_1(self, loader, *, leader_version="v1", peer_lookup=None):
        """load_model on rank 1, the leader (rank 0) having read ``leader_version``."""
        calls = []

        def sync_ranks(*, group, message):
            calls.append(message)
            if message.error is not None:
                raise RuntimeError(message.error)
            if len(calls) == 1:
                leader = msgspec.msgpack.encode(SelectedVersion(version=leader_version))
                return [RankMessage(agree=message.agree, payload=leader), message]
            if len(calls) == 2 and peer_lookup is not None:
                return [RankMessage(agree=message.agree, payload=peer_lookup), message]
            return [message, message]

        group = SimpleNamespace(rank_in_group=1, world_size=2, ranks=[4, 5])
        loader.load_config = _load_config(group=group)
        with (
            self._owner_parts(sync_ranks=sync_ranks),
            _topology(tp_rank=1),
            _mock_snapshot_install(),
            mock.patch.object(validator, "validate"),
        ):
            return (
                loader.load_model(model_config=_model_config(), device_config=_CPU),
                calls,
            )

    def test_every_rank_looks_up_the_leaders_version(self):
        # Rank 1's own marker already moved on to v2: it still loads the
        # leader's v1, so a commit between the ranks' reads cannot split them.
        v1 = _manifest(tp_rank=1, version="v1")
        v2 = _manifest(tp_rank=1, version="v2")
        tag = _spec_digest(tp_rank=1)
        backend = _MemoryBackend()
        backend.staged[tag, "v1"] = (v1, _MemoryTransport())
        backend.staged[tag, "v2"] = (v2, None)
        backend.commits[_spec(tp_rank=1).digest(include_rank=False)] = "v2"
        loader = _loader(_load_config(), backend=backend)
        loader.sources[0].get_committed_version = mock.Mock(
            wraps=loader.sources[0].get_committed_version
        )
        _, calls = self._load_as_rank_1(loader)
        self.assertIs(loader.origin, snapshot_loader.WeightsOrigin.SNAPSHOT)
        loader.sources[
            0
        ].get_committed_version.assert_not_called()  # only the leader reads it
        self.assertEqual(len(calls), 4)  # version, lookup, skeleton, load
        self.assertEqual(calls[1].agree, b"v1")
        self.assertEqual(msgspec.msgpack.decode(calls[1].payload), {"found": True})

    def test_a_version_gone_before_every_rank_found_it_loads_raw(self):
        tag = _spec_digest(tp_rank=1)
        for name, staged, peer in (
            # The owner discarded v1 after the leader read it.
            ("this rank misses", {}, None),
            (
                "a peer misses",
                None,
                msgspec.msgpack.encode(LookupStatus(found=False)),
            ),
        ):
            with self.subTest(name):
                transport = _MemoryTransport()
                if staged is None:
                    staged = {(tag, "v1"): (_manifest(tp_rank=1), transport)}
                loader = _loader(_load_config())
                loader.sources[0].staged.update(staged)
                model, calls = self._load_as_rank_1(loader, peer_lookup=peer)
                self.assertIs(loader.origin, snapshot_loader.WeightsOrigin.RAW)
                self.assertTrue(model.post_processed)
                # Version, lookup, fallback check, raw result.
                self.assertEqual(len(calls), 4)
                self.assertEqual(transport.closed, bool(staged))

    def test_malformed_lookup_status_closes_local_reader_before_fetch(self):
        transport = _MemoryTransport()
        loader = _loader(_load_config(), found=(_manifest(tp_rank=1), transport))
        with self.assertRaises(msgspec.ValidationError):
            self._load_as_rank_1(
                loader, peer_lookup=msgspec.msgpack.encode({"found": "yes"})
            )
        self.assertTrue(transport.closed)
        self.assertEqual(transport.fetches, 0)

    def test_ambiguous_sources_fail_before_lookup(self):
        sources = [_MemorySource(), _MemorySource()]
        loader = snapshot_loader.WeightSnapshotLoader(_load_config(), sources=sources)
        with (
            self._owner_parts(),
            _topology(),
            self.assertRaisesRegex(RuntimeError, "distinct backend_id"),
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)

    def test_a_source_must_return_the_version_asked_for(self):
        transport = _MemoryTransport()
        loader = _loader(
            _load_config(), found=(_manifest(tp_rank=1, version="v2"), transport)
        )
        with self.assertRaisesRegex(RuntimeError, "version v2, expected v1"):
            self._load_as_rank_1(loader)
        self.assertTrue(transport.closed)

    def test_snapshot_revision_platform_or_code_version_mismatch_is_a_miss(self):
        from sglang.srt.platforms import current_platform

        backend = _MemoryBackend()
        owner = _loader(
            _load_config(),
            owner=True,
            backend=backend,
            publish_transport=_MemoryTransport(),
        )
        with (
            self._owner_parts(),
            mock.patch.object(current_platform, "device_name", "cuda"),
        ):
            self._publish(owner, owner.publisher.publish_transport)

        # A reader with a different platform or snapshot_revision looks up a
        # different digest and cleanly misses (loads raw) instead of failing.
        for name, patch in (
            ("platform", mock.patch.object(current_platform, "device_name", "rocm")),
            (
                "snapshot_revision",
                mock.patch.object(config, "SNAPSHOT_REVISION", SNAPSHOT_REVISION + 1),
            ),
            (
                "code_versions",
                mock.patch.object(
                    config,
                    "compute_env_stamp",
                    return_value={
                        "platform": "cuda",
                        "device_capability": "",
                        "torch_version": str(torch.__version__),
                        "code_versions": "sglang=other",
                    },
                ),
            ),
        ):
            with self.subTest(name):
                reader = _loader(_load_config(), backend=backend)
                with self._owner_parts(), _topology(), patch:
                    model = reader.load_model(
                        model_config=_model_config(), device_config=_CPU
                    )
                self.assertIs(reader.origin, snapshot_loader.WeightsOrigin.RAW)
                self.assertTrue(model.post_processed)

    def test_load_model_syncs_on_build_failure_before_lookup(self):
        loader = _loader(_load_config(), checkpoint_id="")
        sync = _sync_failing_at()
        with (
            _topology(),
            mock.patch.object(loader.sources[0], "lookup") as find,
            mock.patch.object(snapshot_loader, "sync_ranks", sync),
            self.assertRaisesRegex(RuntimeError, "checkpoint"),
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
        find.assert_not_called()
        self.assertEqual(len(sync.calls), 1)
        self.assertIn("checkpoint", sync.calls[0].error)

    def test_only_parameter_storages_are_shared(self):
        def export(*, model, constructed, spec):
            weight = model.proj.weight.data.view(torch.uint8)
            return {
                "proj": weight,
                "scale": torch.zeros(4, dtype=torch.uint8),
                "gpu": torch.empty(4, dtype=torch.uint8, device="meta"),
            }, b""

        with (
            self._owner_parts(export=export),
            mock.patch.object(
                snapshot_loader.current_platform,
                "get_device_uuid",
                return_value="GPU-0",
            ),
        ):
            _, manifest = self._publish(
                _loader(_load_config(), owner=True), _MemoryTransport()
            )
        storages = manifest.storages
        self.assertEqual(storages["proj"].sharing, "shared_ro")
        self.assertEqual(storages["scale"].sharing, "private")
        self.assertIsNone(storages["scale"].device_uuid)  # CPU memory has no GPU
        self.assertEqual(storages["gpu"].device_uuid, "GPU-0")

    def test_parameter_and_disjoint_buffer_keep_one_private_storage(self):
        for nested in (False, True):

            def export(*, model, constructed, spec):
                data = torch.arange(6, dtype=torch.float32)
                model.proj.weight = nn.Parameter(data[:4].view(2, 2))
                tail = data[4:]
                if nested:
                    # A distinct storage object inside the exported byte span.
                    tail = torch.from_numpy(tail.numpy())
                model.register_buffer("scratch", tail, persistent=False)
                return {"mixed": data.view(torch.uint8)}, b"tables"

            with self.subTest(nested=nested), self._owner_parts(export=export):
                transport = _MemoryTransport()
                model, manifest = self._publish(
                    _loader(_load_config(), owner=True), transport
                )
                self.assertEqual(manifest.storages["mixed"].sharing, "private")
                self.assertEqual(manifest.storages["mixed"].nbytes, 24)
                model.scratch.zero_()
                torch.testing.assert_close(
                    transport.published["mixed"].view(torch.float32), torch.arange(6.0)
                )

    def test_write_back_checks_sharing_against_installed_buffers(self):
        def install(*, skeleton, storages, **kwargs):
            data = storages["mixed"].view(torch.float32)
            skeleton.proj.weight = nn.Parameter(data[:4].view(2, 2))
            skeleton.register_buffer("scratch", data[4:], persistent=False)
            skeleton.register_buffer("buf", storages["buf"])
            return skeleton

        # The transport simulates GPU storage with CPU bytes. The buffer-only
        # storage is a host copy even when the other storage is mapped.
        metadata = {
            "mixed": StorageMeta(
                nbytes=24, device="cuda", device_uuid="GPU-0", sharing="shared_ro"
            ),
            "buf": StorageMeta(nbytes=4, device="cpu", sharing="shared_ro"),
        }
        for zero_copy in (False, True):
            reader = _MemoryTransport(zero_copy=zero_copy)
            reader.published = {
                k: torch.zeros(m.nbytes, dtype=torch.uint8) for k, m in metadata.items()
            }
            peer = _MemorySource((_manifest(storages=metadata), reader))
            store = _MemoryStore()
            loader = snapshot_loader.WeightSnapshotLoader(
                _load_config(), sources=[peer], publisher=store
            )
            with (
                self.subTest(zero_copy=zero_copy),
                self._owner_parts(),
                _topology(),
                mock.patch.object(load_diff, "install", install),
                mock.patch.object(validator, "validate"),
            ):
                if zero_copy:
                    with self.assertRaisesRegex(RuntimeError, "backs a buffer"):
                        loader.load_model(
                            model_config=_model_config(), device_config=_CPU
                        )
                    self.assertFalse(store.staged)
                    self.assertTrue(reader.closed)
                    continue
                model = loader.load_model(
                    model_config=_model_config(), device_config=_CPU
                )
                saved = loader.publish_snapshot()
                self.assertEqual(saved.storages["mixed"].sharing, "private")
                self.assertEqual(saved.storages["buf"].sharing, "private")
                self.assertEqual(
                    model.proj.weight.untyped_storage().data_ptr(),
                    model.scratch.untyped_storage().data_ptr(),
                )
                model.scratch.fill_(1)
                self.assertFalse(model.proj.weight.any())

    def test_snapshot_support_reads_spec_and_runtime_context(self):
        spec = _spec()
        self.assertIsNone(config.snapshot_support(spec))
        qwen3 = msgspec.structs.replace(
            spec, model_class="sglang.srt.models.qwen3.Qwen3ForCausalLM"
        )
        self.assertIsNone(config.snapshot_support(qwen3))
        moe = msgspec.structs.replace(
            qwen3,
            model_class="sglang.srt.models.qwen3_moe.Qwen3MoeForCausalLM",
            ep_size=2,
        )
        self.assertIsNone(config.snapshot_support(moe))
        for unverified in (
            msgspec.structs.replace(moe, enable_eplb=True),
            msgspec.structs.replace(qwen3, quant_method="fp8"),
            msgspec.structs.replace(spec, enable_eplb=True),
            msgspec.structs.replace(spec, model_class="models.gemma3n.Gemma3n"),
            msgspec.structs.replace(qwen3, role="draft"),
        ):
            self.assertIsNotNone(config.snapshot_support(unverified))

        # Launch-level and snapshot-only raw-only settings, including LoRA.
        for name, kwargs in (
            ("speculative_algorithm", {"speculative_algorithm": "EAGLE"}),
            ("elastic_ep_backend", {"elastic_ep_backend": "mooncake"}),
            ("enable_eplb", {"enable_eplb": True}),
            ("enable_lora", {"enable_lora": True}),
            ("lora_paths", {"lora_paths": ["adapter"]}),
            ("ple_offload_embedding", {"ple_offload_embedding": True}),
            ("enable_layernorm_sp", {"enable_layernorm_sp": True}),
            ("enable_paged_experts", {"enable_paged_experts": True}),
            ("kt_weight_path", {"kt_weight_path": "/tmp/kt"}),
        ):
            with (
                self.subTest(name),
                get_context().override_server_args(**kwargs),
            ):
                self.assertIsNotNone(config.snapshot_support(spec))

        for env_name in (
            "SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT",
            "SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED",
        ):
            with self.subTest(env_name), mock.patch.dict(os.environ, {env_name: "1"}):
                self.assertIsNotNone(config.snapshot_support(spec))

    def test_launcher_and_snapshot_support_share_one_incompatibility_check(self):
        from sglang.srt.arg_groups.model_path_hook import handle_load_format
        from sglang.srt.server_args import ServerArgs

        for kwargs, pattern in (
            ({"speculative_algorithm": "EAGLE"}, "speculative"),
            ({"elastic_ep_backend": "mooncake"}, "elastic EP"),
            ({"enable_eplb": True}, "--enable-eplb"),
        ):
            with self.subTest(kwargs=kwargs):
                expected = weight_cache_incompatibility(**kwargs)
                self.assertIsNotNone(expected)
                args = ServerArgs(
                    model_path="dummy", weight_cache_mode="client", **kwargs
                )
                with self.assertRaises(ValueError) as ctx:
                    handle_load_format(args)
                self.assertEqual(str(ctx.exception), expected)
                self.assertRegex(expected, pattern)
                with get_context().override_server_args(**kwargs):
                    self.assertEqual(config.snapshot_support(_spec()), expected)

    def test_only_a_direct_checkpoint_load_may_publish(self):
        require = config.require_checkpoint_loader
        for load_format in config._SNAPSHOT_CHECKPOINT_FORMATS:
            with self.subTest(load_format):
                require(
                    loader_mod.DefaultModelLoader(LoadConfig(load_format=load_format)),
                    _model_config(),
                )

        class Subclass(loader_mod.DefaultModelLoader):
            pass

        for loader, model_cfg in (
            (
                loader_mod.DefaultModelLoader(
                    LoadConfig(load_format=LoadFormat.NPCACHE)
                ),
                _model_config(),
            ),
            (Subclass(LoadConfig()), _model_config()),
            (
                loader_mod.DefaultModelLoader(LoadConfig()),
                _model_config(modelopt_quant="fp8"),
            ),
        ):
            with (
                self.subTest(loader=type(loader).__name__, cfg=model_cfg),
                self.assertRaisesRegex(ValueError, "direct checkpoint load"),
            ):
                require(loader, model_cfg)

    def test_a_settings_error_reaches_the_sync(self):
        sync = _sync_failing_at()
        with (
            _topology(),
            mock.patch.object(snapshot_loader, "sync_ranks", sync),
            mock.patch.object(
                snapshot_loader,
                "snapshot_support",
                side_effect=ValueError("bad SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "SWIGLU"):
                _loader(_load_config()).load_model(
                    model_config=_model_config(), device_config=_CPU
                )
        self.assertEqual(len(sync.calls), 1)  # it synced, so no peer waits

    def test_source_can_veto_any_raw_fallback_before_loading(self):
        for refusal, marker in (("unsupported", None), (None, None), (None, "gone")):
            loader = _loader(_load_config())
            loader.sources[0].get_committed_version = mock.Mock(return_value=marker)
            loader.sources[0].validate_fallback = mock.Mock(
                side_effect=RuntimeError("the daemon holds this GPU's weights")
            )
            sync = _sync_failing_at()
            with (
                self.subTest(refusal=refusal, marker=marker),
                _topology(),
                mock.patch.object(
                    snapshot_loader, "snapshot_support", return_value=refusal
                ),
                mock.patch.object(snapshot_loader, "sync_ranks", sync),
                mock.patch.object(loader, "_load_raw") as raw,
                self.assertRaisesRegex(RuntimeError, "holds this GPU"),
            ):
                loader.load_model(model_config=_model_config(), device_config=_CPU)
            self.assertIn("holds this GPU", sync.calls[-1].error)
            raw.assert_not_called()

    def test_raw_loader_failure_exits_without_a_result_sync(self):
        # A peer may still be in a collective inside its raw loader.
        loader = _loader(_load_config())
        sync = _sync_failing_at()
        with (
            _topology(),
            self._owner_parts(sync_ranks=sync),
            mock.patch.object(
                loader_mod.DefaultModelLoader,
                "load_weights",
                side_effect=OSError("bad shard"),
            ),
            self.assertRaisesRegex(OSError, "bad shard"),
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
        self.assertEqual(len(sync.calls), 2)  # version and fallback only
        self.assertIsNone(loader.origin)

    def test_an_unverified_load_is_raw_on_every_rank_and_never_publishes(self):
        loader = _loader(_load_config(), owner=True)
        loader.publisher.get_export_transport = mock.Mock(
            side_effect=AssertionError("must not publish")
        )
        with (
            self._owner_parts(),
            _topology(),
            mock.patch.object(snapshot_loader, "snapshot_support", return_value="awq"),
            mock.patch.object(loader.sources[0], "lookup") as find,
        ):
            loader.load_model(model_config=_model_config(), device_config=_CPU)
            self.assertIs(loader.origin, snapshot_loader.WeightsOrigin.RAW)
            with self.assertRaisesRegex(RuntimeError, "awq"):
                loader.publish_snapshot()
        find.assert_not_called()
        loader.publisher.get_export_transport.assert_not_called()
        self.assertFalse(loader.publisher.staged)

    def test_lookup_waits_for_a_pending_owner(self):
        manifest, transport = _manifest(), _MemoryTransport()
        loader = _loader(_load_config(), max_pending_wait=10)
        loader.sources[0].lookup = mock.Mock(
            side_effect=[
                snapshot_loader.Pending(1.0),
                SnapshotLookupResult(manifest, transport),
            ]
        )
        with (
            mock.patch.object(snapshot_loader.time, "sleep") as sleep,
            mock.patch.object(snapshot_loader, "sync_ranks", _sync_failing_at()),
            mock.patch.object(validator, "check_format"),
        ):
            self.assertIs(
                loader._lookup_manifest(
                    source=loader.sources[0],
                    spec=_spec(),
                    version="v1",
                    device_config=_CPU,
                    group=None,
                ),
                manifest,
            )
        sleep.assert_called_once_with(1.0)
        loader.sources[0].lookup.assert_called_with(
            tag=_spec().digest(), version="v1", device_config=_CPU
        )

    def test_the_leader_waits_for_a_pending_marker(self):
        loader = _loader(_load_config(), max_pending_wait=10)
        loader.sources[0].get_committed_version = mock.Mock(
            side_effect=[snapshot_loader.Pending(1.0), "v1"]
        )
        with mock.patch.object(snapshot_loader.time, "sleep") as sleep:
            self.assertEqual(
                loader._read_committed_version(source=loader.sources[0], spec=_spec()),
                "v1",
            )
        sleep.assert_called_once_with(1.0)

    def test_lookup_waits_on_pending_until_the_deadline(self):
        now = [0.0]
        loader = _loader(
            _load_config(), found=snapshot_loader.Pending(5.0), max_pending_wait=12
        )
        with (
            mock.patch.object(
                loader.sources[0], "lookup", wraps=loader.sources[0].lookup
            ) as lookup,
            mock.patch.object(snapshot_loader.time, "monotonic", lambda: now[0]),
            mock.patch.object(
                snapshot_loader.time,
                "sleep",
                side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds),
            ) as sleep,
            mock.patch.object(snapshot_loader, "sync_ranks", _sync_failing_at()),
            self.assertRaisesRegex(RuntimeError, "did not publish within 12 s"),
        ):
            loader._lookup_manifest(
                source=loader.sources[0],
                spec=_spec(),
                version="v1",
                device_config=_CPU,
                group=None,
            )
        # Attempts at 0, 5 and 10 seconds. No final I/O at the deadline.
        self.assertEqual(lookup.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [5.0, 5.0, 2.0])

    def test_zero_retry_budget_still_allows_one_attempt(self):
        loader = _loader(_load_config(), max_pending_wait=0)
        attempt = mock.Mock(side_effect=["v1", snapshot_loader.Pending(1.0)])
        self.assertEqual(loader._retry_while_pending(attempt), "v1")
        with self.assertRaisesRegex(RuntimeError, "did not publish"):
            loader._retry_while_pending(attempt)
        self.assertEqual(attempt.call_count, 2)

    def test_a_source_that_cannot_serve_stops_every_rank(self):
        oom = RuntimeError("daemon out of memory")
        for failing, at in (("get_committed_version", 0), ("lookup", 1)):
            with self.subTest(failing=failing):
                loader = _loader(_load_config())
                loader.sources[0].get_committed_version = mock.Mock(return_value="v1")
                setattr(loader.sources[0], failing, mock.Mock(side_effect=oom))
                sync = _sync_failing_at()
                with (
                    _topology(),
                    mock.patch.object(snapshot_loader, "sync_ranks", sync),
                    self.assertRaisesRegex(RuntimeError, "out of memory"),
                ):
                    loader.load_model(model_config=_model_config(), device_config=_CPU)
                self.assertEqual(len(sync.calls), at + 1)
                self.assertIn("out of memory", sync.calls[at].error)
                self.assertIsNone(loader.origin)


class TestLoadGroup(CustomTestCase):
    def test_the_default_is_every_rank_of_a_distributed_run(self):
        world, stage = SimpleNamespace(world_size=4), SimpleNamespace(world_size=2)
        parallel = SimpleNamespace(world_group=world)
        with (
            mock.patch(
                "sglang.srt.weight_cache.utils.get_parallel", return_value=parallel
            ),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
        ):
            self.assertIs(resolve_load_group(_DEFAULT_LOAD_GROUP), world)
            # A stage-local load and a single-rank load keep their group.
            self.assertIs(resolve_load_group(stage), stage)
            self.assertIsNone(resolve_load_group(None))
        with mock.patch.object(torch.distributed, "is_initialized", return_value=False):
            self.assertIsNone(resolve_load_group(_DEFAULT_LOAD_GROUP))


if __name__ == "__main__":
    unittest.main()
