"""CPU tests for the order of snapshot loading (weight_cache/snapshot_loader.py)."""

import ast
import contextlib
import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch
from torch import nn
from transformers import PretrainedConfig

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadConfig, LoadFormat
from sglang.srt.model_loader.utils import on_model_constructed
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import (
    config,
    load_diff,
    schema,
    snapshot_loader,
    validator,
)
from sglang.srt.weight_cache.config import build_load_spec
from sglang.srt.weight_cache.coordinator import Ballot, ballot_values
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import WeightTransport
from sglang.srt.weight_cache.utils import resolve_load_group, shares_weights
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_CPU = DeviceConfig("cpu")
_GROUP = SimpleNamespace(rank_in_group=0, world_size=2)


def _model_config():
    return SimpleNamespace(
        hf_config=PretrainedConfig(),
        model_path="m",
        revision=None,
        quantization=None,
        dtype=torch.float32,
        is_draft_model=False,
    )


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


def _pre_load(loader, model_config, *, checkpoint_id="rev1", group=_GROUP):
    return snapshot_loader.pre_load_check(
        loader=loader,
        model_config=model_config,
        checkpoint_id=checkpoint_id,
        device_config=_CPU,
        group=group,
        settings=config.SnapshotSettings(),
    )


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


class _MemoryTransport(WeightTransport):
    """Copies bytes in memory; publish consumes its input, as vmm_fd does."""

    zero_copy = False
    owner_shares = False

    def __init__(self, fetch_error=None, *, zero_copy=False, owner_shares=None):
        self.published, self.closed, self.fetch_error = {}, False, fetch_error
        self.published_meta = {}
        self.drained = False
        self.drain_ok = True
        self.fetches = 0
        self.zero_copy = zero_copy
        self.owner_shares = zero_copy if owner_shares is None else owner_shares

    def publish(self, *, storages, storages_meta):
        self.published = {name: t.clone() for name, t in storages.items()}
        self.published_meta = dict(storages_meta)
        storages.clear()
        return {"kind": "memory"}

    def drain(self):
        self.drained = True
        return self.drain_ok

    def fetch(self, *, manifest, device):
        self.fetches += 1
        if self.fetch_error is not None:
            raise self.fetch_error
        return {name: self.published[name].clone() for name in manifest.storages}

    def close(self):
        self.closed = True


class _Source(snapshot_loader.SnapshotLoader):
    def __init__(
        self,
        load_config,
        found=None,
        owner=False,
        *,
        staged=None,
        commits=None,
        max_pending_wait=300.0,
    ):
        super().__init__(load_config, owner=owner, max_pending_wait=max_pending_wait)
        self.found = found
        self.staged = {} if staged is None else staged
        self.commits = {} if commits is None else commits

    def download_model(self, model_config):
        pass

    def _find_committed(self, *, group_tag):
        if self.found is not None:
            if isinstance(self.found, snapshot_loader.Pending):
                return self.found
            return self.found[0].version
        return self.commits.get(group_tag)

    def _find_once(self, *, tag, version, device_config):
        if self.found is not None:
            return self.found
        return self.staged.get((tag, version))

    def _stage(self, *, tag, manifest):
        self.staged[tag, manifest.version] = (manifest, self.publish_transport)

    def _announce(self, *, tag, version):
        self.commits[tag] = version

    def _withdraw(self, *, tag, manifest):
        self.staged.pop((tag, manifest.version), None)

    def _retract(self, *, tag, version):
        if self.commits.get(tag) == version:
            self.commits.pop(tag)


def _load_tiny_model(loader, *, model_config, device_config):
    loader_mod._initialize_model(model_config, loader.load_config)
    model = loader_mod._initialize_model(model_config, loader.load_config)
    model.post_load_weights()  # stands in for loading weights
    return model


def _spec(tp_rank=0, tp_size=2):
    """The LoadSpec that _pre_load builds on rank ``tp_rank``."""
    with _topology(tp_rank, tp_size):
        return build_load_spec(
            _model_config(), checkpoint_id="rev1", device=_CPU.device
        )


def _spec_digest(tp_rank=0, tp_size=2):
    return _spec(tp_rank, tp_size).digest()


def _manifest(*, tp_rank=0, version="v1", storages=None):
    return SnapshotManifest(
        spec_digest=_spec_digest(tp_rank),
        version=version,
        storages={} if storages is None else storages,
        load_diff=b"tables",
        policy_digest=config.SNAPSHOT_POLICY_DIGEST,
        attestation=b"attestation",
        source={},
    )


def _vote_failing_at(failing_call=None, peer_payload=None, *, peer_payload_at=None):
    """Two ranks; raises on an error ballot, or for a peer at ``failing_call``.
    The peer votes ``peer_payload`` at vote ``peer_payload_at`` (every vote if None)."""
    calls = []

    def vote(*, group, ballot):
        calls.append(ballot)
        if ballot.error is not None:
            raise RuntimeError(ballot.error)
        if len(calls) == failing_call:
            raise RuntimeError(f"rank 1 failed at vote {failing_call}")
        if peer_payload is None or peer_payload_at not in (None, len(calls)):
            return [ballot, ballot]
        return [ballot, Ballot(payload=peer_payload)]

    vote.calls = calls
    return vote


def _imported_names(module) -> set:
    names = set()
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module)
            names |= {f"{node.module}.{alias.name}" for alias in node.names}
    return {name for name in names if name.startswith("sglang")}


class TestSnapshotLoader(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        patcher = mock.patch.object(
            loader_mod, "get_model_architecture", return_value=(_TinyModel, "Tiny")
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        # The stand-in config has no model class: let it stand for a supported one.
        supported = mock.patch.object(
            config, "_SNAPSHOT_MODEL_CLASSES", frozenset({""})
        )
        supported.start()
        self.addCleanup(supported.stop)

    @contextlib.contextmanager
    def _owner_parts(self, **fakes):
        parts = {
            "export": lambda *, model, constructed, spec: (
                {"proj": model.proj.weight.data.view(torch.uint8)},
                b"tables",
            ),
            "attest": lambda *, model, storages, constructed, spec: b"attestation",
            "vote": _vote_failing_at(),
            **fakes,
        }
        with (
            mock.patch.multiple(
                load_diff,
                record_construction=lambda m: ("diff", id(m), m.post_processed),
                export=parts["export"],
                preflight=lambda **kwargs: None,
            ),
            mock.patch.multiple(
                validator,
                record_construction=lambda m: ("check", id(m), m.post_processed),
                attest=parts["attest"],
                preflight=lambda **kwargs: None,
            ),
            mock.patch.multiple(
                snapshot_loader,
                get_model_loader=mock.Mock(
                    side_effect=lambda cfg, _: loader_mod.DefaultModelLoader(cfg)
                ),
                vote=parts["vote"],
            ),
            mock.patch.object(
                loader_mod.DefaultModelLoader, "load_model", _load_tiny_model
            ),
        ):
            yield

    def _publish(self, source, transport, model_config=None, *, group=_GROUP):
        if model_config is None:
            model_config = _model_config()
        # Owner failure cases count publish votes independently of lookup and load.
        with (
            _topology(tp_rank=group.rank_in_group),
            mock.patch.object(snapshot_loader, "vote", _vote_failing_at()),
        ):
            self.assertIsNone(_pre_load(source, model_config, group=group))
            model = source.load_model(model_config=model_config, device_config=_CPU)
        exported = source.export_snapshot(model=model)
        source.publish_transport = transport
        manifest = source.publish_snapshot(
            exported=exported, transport=transport, group=group
        )
        return model, manifest

    def test_owner_records_construction_of_the_model_it_publishes(self):
        seen, transport = {}, _MemoryTransport()

        def attest(*, model, storages, constructed, spec):
            seen["attest"] = (sorted(storages), constructed)
            return b"attestation"

        source = _Source(
            LoadConfig(fallback_load_format=LoadFormat.SAFETENSORS, draft_model_idx=1),
            owner=True,
        )
        with self._owner_parts(attest=attest):
            model, manifest = self._publish(source, transport)
            raw_config = snapshot_loader.get_model_loader.call_args.args[0]

        # The raw load keeps the engine's load config, with only the format changed.
        self.assertEqual(raw_config.load_format, LoadFormat.SAFETENSORS)
        self.assertEqual(raw_config.draft_model_idx, 1)
        # Recorded before the weights loaded, for the returned model, not the throwaway.
        self.assertEqual(seen["attest"], (["proj"], ("check", id(model), False)))
        self.assertFalse(model.training)
        self.assertEqual(transport.published["proj"].numel(), 16)
        self.assertEqual(
            manifest.storages,
            {"proj": StorageMeta(nbytes=16, device="cpu", sharing="shared_ro")},
        )
        self.assertEqual(list(source.staged.values()), [(manifest, transport)])
        self.assertEqual(list(source.commits.values()), [manifest.version])
        # Loaded raw and copied out via a non-zero-copy transport: owner keeps
        # its own private weights writable, and publish received storages_meta.
        self.assertIs(source.origin, snapshot_loader.WeightsOrigin.RAW)
        self.assertFalse(shares_weights(source))
        self.assertEqual(
            transport.published_meta,
            {"proj": StorageMeta(nbytes=16, device="cpu", sharing="shared_ro")},
        )

    def test_reader_finds_owner_snapshot_under_the_pre_load_spec(self):
        owner = _Source(LoadConfig(), owner=True)
        reader = _Source(LoadConfig(), staged=owner.staged, commits=owner.commits)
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
        ):
            _, manifest = self._publish(owner, transport, model_config)
            self.assertEqual(model_config.hf_config.hidden_size, 128)
            with _topology():
                self.assertIs(_pre_load(reader, _model_config()), manifest)
            self.assertEqual(build.call_count, 2)

    def test_owner_rejects_an_export_from_a_previous_lookup(self):
        owner = _Source(LoadConfig(), owner=True)
        model_config = _model_config()
        transport = _MemoryTransport()
        vote = _vote_failing_at()
        with (
            self._owner_parts(vote=vote),
            _topology(),
            mock.patch.object(transport, "publish", wraps=transport.publish) as publish,
        ):
            _pre_load(owner, model_config, checkpoint_id="first")
            model = owner.load_model(model_config=model_config, device_config=_CPU)
            exported = owner.export_snapshot(model=model)
            self.assertIsNone(exported.error)

            _pre_load(owner, model_config, checkpoint_id="second")
            self.assertEqual(len(vote.calls), 3)
            with self.assertRaises(RuntimeError):
                owner.publish_snapshot(
                    exported=exported, transport=transport, group=_GROUP
                )
        self.assertEqual(len(vote.calls), 4)
        self.assertIsNotNone(vote.calls[-1].error)
        publish.assert_not_called()
        self.assertTrue(transport.closed)
        self.assertFalse(owner.staged)
        self.assertFalse(owner.commits)

    def test_owner_rejects_a_different_publish_group(self):
        source = _Source(LoadConfig(), owner=True)
        model_config = _model_config()
        transport = _MemoryTransport()
        other_group = SimpleNamespace(rank_in_group=0, world_size=2)
        groups = []
        gather = _vote_failing_at()

        def vote(*, group, ballot):
            groups.append(group)
            return gather(group=group, ballot=ballot)

        with self._owner_parts(vote=vote), _topology():
            self.assertIsNone(_pre_load(source, model_config))
            model = source.load_model(model_config=model_config, device_config=_CPU)
            exported = source.export_snapshot(model=model)
            with self.assertRaisesRegex(RuntimeError, "group"):
                source.publish_snapshot(
                    exported=exported, transport=transport, group=other_group
                )
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(group is _GROUP for group in groups))
        self.assertFalse(transport.published)
        self.assertTrue(transport.closed)

    def test_every_rank_mints_the_version_from_all_attestations(self):
        def ballot(attestation_hash, nonce=b""):
            payload = (1, True, bytes([attestation_hash]) * 32, nonce)
            return Ballot(payload=msgspec.msgpack.encode(payload))

        gathered = [ballot(0, bytes(16)), ballot(1)]
        changed = [ballot(0, bytes(16)), ballot(2)]
        versions = []
        for rank, attestation, ballots in (
            (0, b"a0", gathered),
            (1, b"a1", gathered),
            (0, b"a0", changed),
        ):
            group = SimpleNamespace(rank_in_group=rank, world_size=2)
            source = _Source(LoadConfig(), owner=True)
            with self._owner_parts(
                attest=lambda **kwargs: attestation,
                vote=lambda *, group, ballot: ballots,
            ):
                _, manifest = self._publish(source, _MemoryTransport(), group=group)
            self.assertEqual(manifest.spec_digest, _spec_digest(rank))
            self.assertEqual(bool(source.commits), rank == 0)
            versions.append(manifest.version)
        self.assertEqual(versions[0], versions[1])
        self.assertNotEqual(versions[0], versions[2])

    def test_every_owner_is_read_only_before_the_snapshot_is_visible(self):
        source, seen = _Source(LoadConfig(), owner=True), []
        announce = source._announce

        def watched_announce(*, tag, version):
            seen.append(shares_weights(source))
            announce(tag=tag, version=version)

        source._announce = watched_announce

        # This rank publishes a private buffer only; its peer shares a storage.
        def private(*, model, constructed, spec):
            return {"buf": torch.zeros(4, dtype=torch.uint8)}, b"tables"

        peer = msgspec.msgpack.encode((1, True, bytes(32), b""))
        with self._owner_parts(export=private, vote=_vote_failing_at(None, peer)):
            self._publish(source, _MemoryTransport())
        self.assertEqual(seen, [True])
        self.assertTrue(shares_weights(source))

    def test_independent_publications_keep_their_own_commit_markers(self):
        staged, commits = {}, {}
        with self._owner_parts():
            for rank in (0, 1):  # two shards that each decide alone
                source = _Source(
                    LoadConfig(), owner=True, staged=staged, commits=commits
                )
                source.publish_transport = transport = _MemoryTransport()
                with _topology(tp_rank=rank):
                    _pre_load(source, _model_config(), group=None)
                    model = source.load_model(
                        model_config=_model_config(), device_config=_CPU
                    )
                    source.publish_snapshot(
                        exported=source.export_snapshot(model=model),
                        transport=transport,
                        group=None,
                    )
            self.assertEqual(len(commits), 2)
            for rank in (0, 1):
                reader = _Source(LoadConfig(), staged=staged, commits=commits)
                with _topology(tp_rank=rank):
                    manifest = _pre_load(reader, _model_config(), group=None)
                self.assertEqual(manifest.spec_digest, _spec_digest(rank))

    def test_a_one_rank_load_finds_its_marker_however_it_votes(self):
        world_of_one = SimpleNamespace(rank_in_group=0, world_size=1)
        for owner_group, reader_group in ((world_of_one, None), (None, world_of_one)):
            with self.subTest(owner=owner_group, reader=reader_group):
                staged, commits = {}, {}
                source = _Source(
                    LoadConfig(), owner=True, staged=staged, commits=commits
                )
                source.publish_transport = transport = _MemoryTransport()
                with self._owner_parts(), _topology(tp_size=1):
                    _pre_load(source, _model_config(), group=owner_group)
                    model = source.load_model(
                        model_config=_model_config(), device_config=_CPU
                    )
                    source.publish_snapshot(
                        exported=source.export_snapshot(model=model),
                        transport=transport,
                        group=owner_group,
                    )
                    reader = _Source(LoadConfig(), staged=staged, commits=commits)
                    self.assertIsNotNone(
                        _pre_load(reader, _model_config(), group=reader_group)
                    )

    def test_an_ordinary_loader_has_no_snapshot(self):
        for group in (None, _GROUP):
            with (
                self.subTest(group=group),
                _topology(),
                mock.patch.object(snapshot_loader, "vote", _vote_failing_at()),
            ):
                loader = loader_mod.DefaultModelLoader(LoadConfig())
                self.assertIsNone(_pre_load(loader, _model_config(), group=group))

    def test_owner_failure_on_any_rank_leaves_nothing_findable(self):
        def export(*, model, constructed, spec):
            raise ValueError("unsupported tensor")

        cases = {
            "own export fails": (dict(export=export), "unsupported tensor", 1),
            # After D1 and E1: sorting the storages into shared and private.
            "own export cannot be classified": (
                dict(export=lambda *, model, constructed, spec: ({"proj": None}, b"")),
                "untyped_storage",
                1,
            ),
            "peer fails to prepare": (dict(vote=_vote_failing_at(1)), "vote 1", 1),
            "peer fails to stage": (dict(vote=_vote_failing_at(2)), "vote 2", 2),
            "commit fails": (dict(vote=_vote_failing_at(3)), "vote 3", 3),
        }
        for name, (fakes, message, votes) in cases.items():
            with self.subTest(name):
                source, transport = (
                    _Source(LoadConfig(), owner=True),
                    _MemoryTransport(),
                )
                fakes.setdefault("vote", _vote_failing_at())
                with self._owner_parts(**fakes):
                    with self.assertRaisesRegex(RuntimeError, message):
                        self._publish(source, transport)
                # Every rank votes, even one that failed, so no peer waits it out.
                self.assertEqual(len(fakes["vote"].calls), votes)
                self.assertTrue(transport.closed)
                self.assertFalse(source.commits)
                self.assertFalse(source.staged)

    def test_owner_exposes_the_snapshot_only_after_the_stage_vote(self):
        source = _Source(LoadConfig(), owner=True)
        transport = _MemoryTransport()
        public = []
        staged = []

        def vote(*, group, ballot):
            public.append(bool(source.commits))
            staged.append(bool(source.staged))
            return [ballot]

        with self._owner_parts(vote=vote):
            _, manifest = self._publish(source, transport)
        self.assertEqual(staged, [False, True, True])
        self.assertEqual(public, [False, False, True])
        self.assertEqual(list(source.commits.values()), [manifest.version])

    def test_owner_does_not_export_a_presharded_load(self):
        source = _Source(
            LoadConfig(fallback_load_format=LoadFormat.PRESHARDED), owner=True
        )
        model_config = _model_config()
        vote = _vote_failing_at()
        with (
            self._owner_parts(vote=vote),
            _topology(),
            mock.patch.object(
                snapshot_loader, "get_model_loader", loader_mod.get_model_loader
            ),
            mock.patch.object(
                loader_mod.PreshardedModelLoader, "load_model", _load_tiny_model
            ),
        ):
            _pre_load(source, model_config)
            model = source.load_model(model_config=model_config, device_config=_CPU)
            self.assertTrue(model.post_processed)
            exported = source.export_snapshot(model=model)
            self.assertIn("PreshardedModelLoader", exported.error)
            self.assertFalse(exported.storages)
            with self.assertRaises(RuntimeError):
                source.publish_snapshot(
                    exported=exported, transport=_MemoryTransport(), group=_GROUP
                )
        self.assertIsNotNone(vote.calls[-1].error)
        self.assertFalse(source.staged)
        self.assertFalse(source.commits)

    def test_a_model_declares_the_structure_its_loading_adds(self):
        class FusingModel(_TinyModel):
            def prepare_snapshot_structure(self):
                self.fused = nn.Linear(2, 2, bias=False)

        recorded = []
        with (
            mock.patch.object(
                loader_mod, "get_model_architecture", return_value=(FusingModel, "Tiny")
            ),
            _topology(),
            on_model_constructed(lambda m: recorded.append(hasattr(m, "fused"))),
        ):
            owner = loader_mod._initialize_model(_model_config(), LoadConfig())
            with torch.device("meta"):
                skeleton = loader_mod._initialize_model(_model_config(), LoadConfig())
        self.assertFalse(owner.fused.weight.is_meta)
        self.assertTrue(skeleton.fused.weight.is_meta)
        self.assertEqual(recorded, [True, True])  # present before both records

    def test_reader_raw_load_records_nothing(self):
        def record(model):
            raise AssertionError("only an owner records construction")

        with (
            self._owner_parts(),
            mock.patch.object(validator, "record_construction", record),
            mock.patch.object(load_diff, "record_construction", record),
            _topology(),
        ):
            source = _Source(LoadConfig())
            model_config = _model_config()
            self.assertIsNone(_pre_load(source, model_config))
            model = source.load_model(model_config=model_config, device_config=_CPU)
        self.assertFalse(model.training)

    def _read(
        self,
        *,
        preflight_error=None,
        fetch_error=None,
        install_error=None,
        validate_error=None,
        failing_vote=None,
        zero_copy=False,
        peer_maps=False,
        attestation_error=None,
    ):
        manifest = _manifest(storages={"proj": StorageMeta(nbytes=16, device="cpu")})
        self.transport = _MemoryTransport(fetch_error=fetch_error)
        self.transport.zero_copy = zero_copy
        self.transport.published = {"proj": torch.zeros(16, dtype=torch.uint8)}
        self.source = _Source(LoadConfig(), found=(manifest, self.transport))
        self.vote = _vote_failing_at(
            failing_vote,
            msgspec.msgpack.encode((1, True)) if peer_maps else None,
            peer_payload_at=4,  # the load
        )
        model_config = _model_config()

        def install(*, skeleton, manifest, storages, spec, dry_run=False):
            self.assertTrue(skeleton.proj.weight.is_meta)
            if dry_run:
                # Every rank agreed on the version and the lookup before any
                # builds a skeleton, whose constructor may run collectives.
                self.assertEqual(len(self.vote.calls), 2)
                self.assertEqual(self.transport.fetches, 0)
                self.assertTrue(storages["proj"].is_meta)
                self.assertEqual(
                    storages["proj"].nbytes, manifest.storages["proj"].nbytes
                )
                self.preflight_skeleton = skeleton
                if preflight_error is not None:
                    raise preflight_error
                return skeleton
            self.assertEqual(len(self.vote.calls), 3)  # version, lookup, preflight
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

        def validate(*, model, storages, attestation, constructed, spec):
            if validate_error is not None:
                raise validate_error
            self.assertEqual(constructed, ("check", True))
            self.assertFalse(model.training)

        with (
            _topology(),
            mock.patch.object(snapshot_loader, "vote", self.vote),
            mock.patch.multiple(
                validator,
                record_construction=lambda m: ("check", m.proj.weight.is_meta),
                validate=validate,
                preflight=check_format,
            ),
            mock.patch.object(load_diff, "install", install),
        ):
            self.assertIs(_pre_load(self.source, model_config), manifest)
            return self.source.load_model(model_config=model_config, device_config=_CPU)

    def test_reader_installs_without_post_processing(self):
        model = self._read(zero_copy=True)
        self.assertIs(model, self.preflight_skeleton)
        self.assertFalse(model.post_processed)
        self.assertFalse(model.proj.quant_method.processed)
        self.assertEqual(len(self.vote.calls), 4)  # version, lookup, preflight, load
        self.source.close()
        self.assertFalse(self.transport.closed)
        torch.testing.assert_close(model.proj.weight, torch.zeros(2, 2))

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

    def test_zero_copy_owner_shares_and_rollback_drains_after_retract(self):
        transport = _MemoryTransport(zero_copy=True)
        source = _Source(LoadConfig(), owner=True)
        with self._owner_parts():
            self._publish(source, transport)
        self.assertTrue(shares_weights(source))

        order = []
        rb_transport = _MemoryTransport(zero_copy=True)
        rb_transport.drain = lambda: (order.append("drain"), True)[1]
        rb_transport.close = lambda: order.append("close")
        rb_source = _Source(LoadConfig(), owner=True)
        orig_retract = rb_source._retract
        orig_withdraw = rb_source._withdraw
        rb_source._retract = lambda **kw: (order.append("retract"), orig_retract(**kw))
        rb_source._withdraw = lambda **kw: (
            order.append("withdraw"),
            orig_withdraw(**kw),
        )
        with (
            self._owner_parts(vote=_vote_failing_at(3)),
            self.assertRaisesRegex(RuntimeError, "vote 3"),
        ):
            self._publish(rb_source, rb_transport)
        self.assertEqual(order, ["retract", "drain", "withdraw", "close"])

        # When drain() reports active readers (False), rollback retains the
        # transport and skips _withdraw() and close().
        stuck_order = []
        stuck_transport = _MemoryTransport(zero_copy=True)
        stuck_transport.drain = lambda: (stuck_order.append("drain"), False)[1]
        stuck_transport.close = lambda: stuck_order.append("close")
        stuck_source = _Source(LoadConfig(), owner=True)
        orig_r2 = stuck_source._retract
        orig_w2 = stuck_source._withdraw
        stuck_source._retract = lambda **kw: (
            stuck_order.append("retract"),
            orig_r2(**kw),
        )
        stuck_source._withdraw = lambda **kw: (
            stuck_order.append("withdraw"),
            orig_w2(**kw),
        )
        retained_before = len(snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS)
        with (
            self._owner_parts(vote=_vote_failing_at(3)),
            self.assertRaisesRegex(RuntimeError, "vote 3"),
        ):
            self._publish(stuck_source, stuck_transport)
        self.assertEqual(stuck_order, ["retract", "drain"])
        self.assertEqual(
            len(snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS), retained_before + 1
        )
        self.assertIs(
            snapshot_loader._RETAINED_PUBLISHED_TRANSPORTS[-1], stuck_transport
        )

        # Fail-once copy-only close() retains self._transport so _vote_or_close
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
            self.source = _Source(LoadConfig(), found=(manifest, self.transport))
            self.vote = _vote_failing_at()
            with (
                _topology(),
                mock.patch.object(snapshot_loader, "vote", self.vote),
                mock.patch.multiple(
                    validator,
                    record_construction=lambda m: ("check", m.proj.weight.is_meta),
                    validate=lambda **kw: None,
                    preflight=lambda **kw: None,
                ),
                mock.patch.object(
                    load_diff,
                    "install",
                    lambda *, skeleton, manifest, storages, spec, dry_run=False: (
                        skeleton
                    ),
                ),
            ):
                _pre_load(self.source, _model_config())
                self.source.load_model(model_config=_model_config(), device_config=_CPU)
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
                    self.source.origin, snapshot_loader.WeightsOrigin.SNAPSHOT
                )
                self.assertEqual(shares_weights(self.source), shared)
        self.assertFalse(shares_weights(None))

    def test_an_unknown_ballot_payload_stops_the_load_and_its_publication(self):
        source, transport = _Source(LoadConfig(), owner=True), _MemoryTransport()
        loaded = []
        with (
            self._owner_parts(),
            _topology(),
            mock.patch.object(snapshot_loader, "vote", _vote_failing_at(None, b"\xc1")),
            mock.patch.object(
                _TinyModel,
                "post_load_weights",
                autospec=True,
                side_effect=loaded.append,
            ),
        ):
            _pre_load(source, _model_config())
            with self.assertRaises(Exception):
                source.load_model(model_config=_model_config(), device_config=_CPU)
            # The raw model this owner loaded cannot be exported or published.
            exported = source.export_snapshot(model=loaded[-1])
            self.assertIsNotNone(exported.error)
            with self.assertRaises(RuntimeError):
                source.publish_snapshot(
                    exported=exported, transport=transport, group=_GROUP
                )
        self.assertFalse(transport.published)
        self.assertFalse(source.commits)

    def test_a_ballot_must_match_its_revision_and_types(self):
        for payload in ((True, True), (1.0, True), (1, 1), (2, True), (1,)):
            with self.subTest(payload), self.assertRaises(RuntimeError):
                ballot_values([Ballot(payload=msgspec.msgpack.encode(payload))], bool)
        good = Ballot(payload=msgspec.msgpack.encode((1, False)))
        self.assertEqual(ballot_values([good], bool), [[False]])

    def test_a_publish_ballot_needs_a_full_hash_and_the_leaders_nonce(self):
        for name, payload in (
            ("short hash", (1, True, b"h", bytes(16))),
            ("no leader nonce", (1, True, bytes(32), b"")),
        ):
            with self.subTest(name):
                source = _Source(LoadConfig(), owner=True)
                peer = msgspec.msgpack.encode((1, False, bytes(32), b""))
                vote = _vote_failing_at(None, peer)

                def leader_ballots(*, group, ballot, vote=vote, payload=payload):
                    ballots = vote(group=group, ballot=ballot)
                    if len(vote.calls) == 1:  # the first publish vote
                        return [Ballot(payload=msgspec.msgpack.encode(payload))]
                    return ballots

                with self._owner_parts(vote=leader_ballots):
                    with self.assertRaisesRegex(RuntimeError, "malformed version"):
                        self._publish(source, _MemoryTransport())
                self.assertFalse(source.commits)

    def test_an_unknown_attestation_format_stops_every_rank_before_fetch(self):
        with (
            mock.patch.object(
                _Source,
                "_build_skeleton",
                autospec=True,
                side_effect=snapshot_loader.SnapshotLoader._build_skeleton,
            ) as build,
            self.assertRaisesRegex(RuntimeError, "attestation format 9"),
        ):
            self._read(attestation_error=ValueError("attestation format 9"))
        build.assert_not_called()  # stopped before the skeleton was built
        self.assertEqual(self.transport.fetches, 0)
        # Attestation format is rejected BEFORE the lookup vote so no peer rank
        # can enter _build_skeleton() and deadlock in a constructor collective.
        self.assertEqual(len(self.vote.calls), 2)
        self.assertIn("attestation format 9", self.vote.calls[1].error)

    def test_reader_preflight_failure_votes_before_fetch(self):
        for failures, error, votes in (
            ({"preflight_error": ValueError("bad manifest")}, "bad manifest", 3),
            ({"failing_vote": 2}, "vote 2", 2),
        ):
            with self.subTest(failures=failures):
                with self.assertRaisesRegex(RuntimeError, error):
                    self._read(**failures)
                # A failed preflight votes after the version's and lookup's votes.
                self.assertEqual(len(self.vote.calls), votes)
                self.assertEqual(self.transport.fetches, 0)
                self.assertTrue(self.transport.closed)
                with self.assertRaisesRegex(RuntimeError, "pre_load_check"):
                    self.source.load_model(
                        model_config=_model_config(), device_config=_CPU
                    )

    def test_reader_preflight_rejects_explicit_cuda_allocation(self):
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
        self.assertEqual(len(self.vote.calls), 3)  # version, lookup, preflight
        self.assertEqual(self.transport.fetches, 0)
        self.assertTrue(self.transport.closed)

    def test_reader_load_failure_votes_and_keeps_bound_storage(self):
        for failures, error, mapped in (
            ({"fetch_error": RuntimeError("fetch")}, "fetch", False),
            ({"install_error": RuntimeError("install")}, "install", True),
            ({"validate_error": RuntimeError("validate")}, "validate", True),
            ({"failing_vote": 4}, "vote 4", True),
        ):
            with self.subTest(failures=failures):
                with self.assertRaisesRegex(RuntimeError, error):
                    self._read(zero_copy=True, **failures)
                # version, lookup, preflight, load
                self.assertEqual(len(self.vote.calls), 4)
                if failures.get("failing_vote") is None:
                    self.assertIn(error, self.vote.calls[-1].error)
                self.source.close()
                self.assertEqual(self.transport.closed, not mapped)
                if mapped:
                    torch.testing.assert_close(
                        self.skeleton.proj.weight, torch.zeros(2, 2)
                    )

    def test_reader_rejects_another_ranks_manifest_before_fetch(self):
        transport = _MemoryTransport()
        source = _Source(LoadConfig(), found=(_manifest(tp_rank=1), transport))
        vote = _vote_failing_at()
        with (
            _topology(tp_rank=0),
            mock.patch.object(snapshot_loader, "vote", vote),
            self.assertRaisesRegex(RuntimeError, "published for LoadSpec"),
        ):
            _pre_load(source, _model_config())
        self.assertIsNone(vote.calls[0].error)  # the version vote
        self.assertIn("published for LoadSpec", vote.calls[1].error)
        self.assertEqual(transport.fetches, 0)
        self.assertTrue(transport.closed)

    def test_pre_load_check_votes_on_every_outcome_but_the_rank(self):
        ballots = []

        def vote(*, group, ballot):
            ballots.append(ballot)
            if ballot.error is not None:
                raise RuntimeError(ballot.error)
            return [ballot, ballot]

        failing = _Source(LoadConfig())
        failing._find_committed = mock.Mock(side_effect=OSError("daemon refused"))
        with mock.patch.object(snapshot_loader, "vote", vote):
            for loader, rank, size in (
                (_Source(LoadConfig()), 0, 2),
                (_Source(LoadConfig()), 1, 2),
                (_Source(LoadConfig()), 0, 4),
            ):
                with _topology(rank, size):
                    self.assertIsNone(_pre_load(loader, _model_config()))
            with _topology(0, 2), self.assertRaisesRegex(RuntimeError, "refused"):
                _pre_load(failing, _model_config())
        # A miss votes once, and every rank but its own shard agrees.
        self.assertEqual(len(ballots), 4)
        self.assertEqual(ballots[0].agree, ballots[1].agree)
        self.assertNotEqual(ballots[2].agree, ballots[0].agree)
        self.assertIn("daemon refused", ballots[3].error)
        group, revision, policy, decision, loader_role = msgspec.msgpack.decode(
            ballots[0].agree
        )
        self.assertEqual(group, _spec().digest(include_rank=False))
        self.assertEqual(
            (revision, policy, decision, loader_role),
            (
                1,
                config.SNAPSHOT_POLICY_DIGEST,
                "eligible",
                ["snapshot", False, ["format", "auto"]],
            ),
        )
        # The version is not agreed on: the leader's rides in its payload.
        self.assertEqual(ballot_values(ballots[:1], str), [[""]])

        # Plain BaseModelLoader, SnapshotLoader(owner=False), and
        # SnapshotLoader(owner=True) must all disagree on lookup agree so ranks
        # never diverge into mismatched load/publish collectives.
        role_ballots = []
        with (
            _topology(tp_rank=0),
            mock.patch.object(
                snapshot_loader,
                "vote",
                side_effect=lambda *, group, ballot: (
                    role_ballots.append(ballot) or [ballot, ballot]
                ),
            ),
        ):
            for ldr in (
                loader_mod.DefaultModelLoader(LoadConfig()),
                _Source(LoadConfig(), owner=False),
                _Source(LoadConfig(), owner=True),
            ):
                _pre_load(ldr, _model_config())
        self.assertEqual(len({b.agree for b in role_ballots}), 3)

        # When the ranks reject the lookup, a rank that found a snapshot releases it.
        transport = _MemoryTransport()
        rejected = _Source(LoadConfig(), found=(_manifest(), transport))
        with (
            _topology(tp_rank=0),
            mock.patch.object(validator, "preflight"),
            mock.patch.object(snapshot_loader, "vote", vote := _vote_failing_at(2)),
        ):
            with self.assertRaises(RuntimeError):
                _pre_load(rejected, _model_config())
        self.assertIsNone(vote.calls[1].error)  # rejected by a peer, not locally
        self.assertTrue(transport.closed)

    def _lookup_as_rank_1(self, source, *, leader_version="v1", peer=None):
        """pre_load_check on rank 1, the leader (rank 0) having read
        ``leader_version``; the leader votes ``peer`` on the lookup."""
        calls = []

        def vote(*, group, ballot):
            calls.append(ballot)
            if ballot.error is not None:
                raise RuntimeError(ballot.error)
            if len(calls) == 1:
                leader = msgspec.msgpack.encode((1, leader_version))
                return [Ballot(agree=ballot.agree, payload=leader), ballot]
            if len(calls) == 2 and peer is not None:
                return [Ballot(agree=ballot.agree, payload=peer), ballot]
            return [ballot, ballot]

        group = SimpleNamespace(rank_in_group=1, world_size=2)
        with (
            _topology(tp_rank=1),
            mock.patch.object(snapshot_loader, "vote", vote),
            mock.patch.object(load_diff, "preflight"),
            mock.patch.object(validator, "preflight"),
            mock.patch.object(validator, "record_construction"),
        ):
            return _pre_load(source, _model_config(), group=group), calls

    def test_every_rank_looks_up_the_leaders_version(self):
        # Rank 1's own marker already moved on to v2: it still loads the
        # leader's v1, so an announce between the ranks' reads cannot split them.
        v1, v2 = _manifest(tp_rank=1, version="v1"), _manifest(tp_rank=1, version="v2")
        tag = _spec_digest(tp_rank=1)
        source = _Source(
            LoadConfig(),
            staged={(tag, "v1"): (v1, _MemoryTransport()), (tag, "v2"): (v2, None)},
            commits={_spec(tp_rank=1).digest(include_rank=False): "v2"},
        )
        source._find_committed = mock.Mock(wraps=source._find_committed)
        manifest, calls = self._lookup_as_rank_1(source)
        self.assertIs(manifest, v1)
        source._find_committed.assert_not_called()  # only the leader reads it
        self.assertEqual(len(calls), 3)  # version, lookup, preflight
        self.assertEqual(msgspec.msgpack.decode(calls[1].agree), ["v1", 1])
        self.assertEqual(ballot_values(calls[1:2], bool, bytes), [[True, b""]])

    def test_a_version_gone_before_every_rank_found_it_loads_raw(self):
        tag = _spec_digest(tp_rank=1)
        for name, staged, peer in (
            # The owner retracted v1 after the leader read it.
            ("this rank misses", {}, None),
            ("a peer misses", None, msgspec.msgpack.encode((1, False, b""))),
        ):
            with self.subTest(name):
                transport = _MemoryTransport()
                if staged is None:
                    staged = {(tag, "v1"): (_manifest(tp_rank=1), transport)}
                source = _Source(LoadConfig(), staged=staged)
                manifest, calls = self._lookup_as_rank_1(source, peer=peer)
                self.assertIsNone(manifest)
                self.assertEqual(len(calls), 2)  # no preflight: every rank is raw
                self.assertTrue(source._ready_for_load)
                self.assertIsNone(source._manifest)
                self.assertEqual(transport.closed, bool(staged))

    def test_ranks_that_find_the_version_through_different_sources_stop(self):
        tag = _spec_digest(tp_rank=1)
        transport = _MemoryTransport()
        source = _Source(
            LoadConfig(), staged={(tag, "v1"): (_manifest(tp_rank=1), transport)}
        )
        source._lookup_agree_extra = lambda *, spec, manifest: b"vmm_fd"
        peer = msgspec.msgpack.encode((1, True, b"torch_ipc"))
        with self.assertRaisesRegex(RuntimeError, "different source details"):
            self._lookup_as_rank_1(source, peer=peer)
        self.assertTrue(transport.closed)

    def test_a_source_must_return_the_version_asked_for(self):
        transport = _MemoryTransport()
        source = _Source(
            LoadConfig(), found=(_manifest(tp_rank=1, version="v2"), transport)
        )
        with self.assertRaisesRegex(RuntimeError, "version v2, expected v1"):
            self._lookup_as_rank_1(source)
        self.assertTrue(transport.closed)

    def test_a_snapshot_spec_records_the_rocm_moe_layout_whatever_the_transport(self):
        from sglang.srt.layers.quantization import unquant
        from sglang.srt.platforms import current_platform
        from sglang.srt.weight_cache.transport import weight_cache_quant_hash

        def quant_hash(**kwargs):
            return weight_cache_quant_hash(
                "", None, transport=None, moe_runner_backend="auto", **kwargs
            )

        with (
            mock.patch.object(current_platform, "is_rocm", return_value=True),
            mock.patch.object(unquant, "_skip_aiter_unquant", False),
        ):
            with mock.patch.object(unquant, "_use_aiter", True):
                shuffled = quant_hash(any_transport=True)
            with mock.patch.object(unquant, "_use_aiter", False):
                row_major = quant_hash(any_transport=True)
                ipc = quant_hash()
        self.assertNotEqual(shuffled, row_major)
        # Without a vmm_fd transport the IPC fingerprint stays as it was.
        self.assertNotIn(ipc, (shuffled, row_major))
        with (
            _topology(),
            mock.patch.object(snapshot_loader, "vote", _vote_failing_at()),
            mock.patch.object(
                snapshot_loader, "build_load_spec", wraps=build_load_spec
            ) as build,
        ):
            _pre_load(_Source(LoadConfig()), _model_config())
        self.assertIs(build.call_args.kwargs["any_transport"], True)

    def test_pre_load_check_votes_on_build_failure_before_lookup(self):
        source = _Source(LoadConfig())
        vote = _vote_failing_at()
        with (
            _topology(),
            mock.patch.object(source, "_find_once") as find,
            mock.patch.object(snapshot_loader, "vote", vote),
            self.assertRaisesRegex(RuntimeError, "checkpoint"),
        ):
            _pre_load(source, _model_config(), checkpoint_id="")
        find.assert_not_called()
        self.assertEqual(len(vote.calls), 1)
        self.assertIn("checkpoint", vote.calls[0].error)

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
                _Source(LoadConfig(), owner=True), _MemoryTransport()
            )
        storages = manifest.storages
        self.assertEqual(storages["proj"].sharing, "shared_ro")
        self.assertEqual(storages["scale"].sharing, "private")
        self.assertIsNone(storages["scale"].device_uuid)  # CPU memory has no GPU
        self.assertEqual(storages["gpu"].device_uuid, "GPU-0")

    def test_snapshot_support_reads_the_spec(self):
        spec, settings = _spec(), config.SnapshotSettings()
        self.assertIsNone(config.snapshot_support(spec, settings=settings))
        for unverified in (
            msgspec.structs.replace(spec, quant_method="fp8"),
            msgspec.structs.replace(spec, enable_eplb=True),
            msgspec.structs.replace(spec, model_class="models.gemma3n.Gemma3n"),
            msgspec.structs.replace(spec, role="draft"),
        ):
            self.assertIsNotNone(config.snapshot_support(unverified, settings=settings))

    def test_snapshot_support_reads_the_settings(self):
        support = config.snapshot_support
        settings = config.SnapshotSettings
        for name in (
            "ple_offload_embedding",
            "elastic_ep",
            "enable_layernorm_sp",
            "enable_paged_experts",
            "kt_cpu_experts",
            "nvfp4_phase_layout",
            "fuse_swiglu_interleaved",
        ):
            with self.subTest(name):
                self.assertIsNotNone(
                    support(_spec(), settings=settings(**{name: True}))
                )

    def test_only_a_direct_checkpoint_load_may_publish(self):
        require = config.require_checkpoint_loader
        for load_format in config._SNAPSHOT_CHECKPOINT_FORMATS:
            with self.subTest(load_format):
                require(
                    loader_mod.DefaultModelLoader(LoadConfig(load_format=load_format))
                )

        class Subclass(loader_mod.DefaultModelLoader):
            pass

        for loader in (
            loader_mod.DefaultModelLoader(LoadConfig(load_format=LoadFormat.NPCACHE)),
            Subclass(LoadConfig()),
        ):
            with (
                self.subTest(type(loader).__name__),
                self.assertRaisesRegex(ValueError, "direct checkpoint load"),
            ):
                require(loader)

    def test_snapshot_settings_read_the_launch(self):
        exec_ = SimpleNamespace(
            offload=SimpleNamespace(ple_offload_embedding=True),
            moe=SimpleNamespace(
                elastic_ep_backend="mooncake",
                enable_paged_experts=False,
                kt_weight_path=None,
            ),
        )
        with (
            mock.patch.object(config, "get_exec", return_value=exec_),
            mock.patch.object(
                config,
                "get_parallel",
                return_value=SimpleNamespace(enable_layernorm_sp=False),
            ),
        ):
            settings = config.snapshot_settings()
        self.assertEqual(
            settings,
            config.SnapshotSettings(
                ple_offload_embedding=True,
                elastic_ep=True,
                nvfp4_phase_layout=settings.nvfp4_phase_layout,  # environment
                fuse_swiglu_interleaved=settings.fuse_swiglu_interleaved,
            ),
        )

    def test_ranks_that_decide_differently_all_stop(self):
        source = _Source(LoadConfig())
        vote = _vote_failing_at()
        with _topology(), mock.patch.object(snapshot_loader, "vote", vote):
            _pre_load(source, _model_config())
            snapshot_loader.pre_load_check(
                loader=_Source(LoadConfig()),
                model_config=_model_config(),
                checkpoint_id="rev1",
                device_config=_CPU,
                group=_GROUP,
                settings=config.SnapshotSettings(elastic_ep=True),
            )
        eligible, refused = (msgspec.msgpack.decode(b.agree) for b in vote.calls)
        self.assertEqual(eligible[:3], refused[:3])
        self.assertEqual((eligible[3], refused[3]), ("eligible", "raw_only"))

    def test_a_settings_error_reaches_the_vote(self):
        vote = _vote_failing_at()
        with (
            _topology(),
            mock.patch.object(snapshot_loader, "vote", vote),
            mock.patch.object(
                snapshot_loader,
                "snapshot_settings",
                side_effect=ValueError("bad SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "SWIGLU"):
                snapshot_loader.pre_load_check(
                    loader=_Source(LoadConfig()),
                    model_config=_model_config(),
                    checkpoint_id="rev1",
                    device_config=_CPU,
                    group=_GROUP,
                )
        self.assertEqual(len(vote.calls), 1)  # it voted, so no peer waits

    def test_a_refused_load_asks_the_source_before_going_raw(self):
        source = _Source(LoadConfig())
        source._check_raw_fallback = mock.Mock(
            side_effect=RuntimeError("the daemon holds this GPU's weights")
        )
        with (
            _topology(),
            mock.patch.object(snapshot_loader, "vote", _vote_failing_at()),
        ):
            with self.assertRaisesRegex(RuntimeError, "holds this GPU"):
                snapshot_loader.pre_load_check(
                    loader=source,
                    model_config=_model_config(),
                    checkpoint_id="rev1",
                    device_config=_CPU,
                    group=_GROUP,
                    settings=config.SnapshotSettings(elastic_ep=True),
                )
        source._check_raw_fallback.assert_called_once()

    def test_a_snapshot_under_another_policy_is_refused(self):
        manifest = msgspec.structs.replace(_manifest(), policy_digest=b"other")
        source = _Source(LoadConfig(), found=(manifest, _MemoryTransport()))
        with (
            _topology(),
            mock.patch.object(snapshot_loader, "vote", _vote_failing_at()),
        ):
            with self.assertRaisesRegex(RuntimeError, "another snapshot policy"):
                _pre_load(source, _model_config())

    def test_an_unverified_load_is_raw_on_every_rank_and_never_publishes(self):
        source, transport = _Source(LoadConfig(), owner=True), _MemoryTransport()
        with (
            self._owner_parts(),
            _topology(),
            mock.patch.object(snapshot_loader, "snapshot_support", return_value="awq"),
            mock.patch.object(source, "_find_once") as find,
        ):
            self.assertIsNone(_pre_load(source, _model_config()))
            model = source.load_model(model_config=_model_config(), device_config=_CPU)
            exported = source.export_snapshot(model=model)
            with self.assertRaisesRegex(RuntimeError, "awq"):
                source.publish_snapshot(
                    exported=exported, transport=transport, group=_GROUP
                )
        find.assert_not_called()
        self.assertFalse(transport.published)
        self.assertFalse(source.staged)

    def test_lookup_waits_for_a_pending_owner(self):
        manifest, transport = _manifest(), _MemoryTransport()
        source = _Source(LoadConfig(), max_pending_wait=10)
        source._find_once = mock.Mock(
            side_effect=[snapshot_loader.Pending(1.0), (manifest, transport)]
        )
        with mock.patch.object(snapshot_loader.time, "sleep") as sleep:
            self.assertIs(
                source.lookup(spec=_spec(), device_config=_CPU, version="v1"),
                manifest,
            )
        sleep.assert_called_once_with(1.0)
        source._find_once.assert_called_with(
            tag=_spec().digest(), version="v1", device_config=_CPU
        )

    def test_the_leader_waits_for_a_pending_marker(self):
        source = _Source(LoadConfig(), max_pending_wait=10)
        source._find_committed = mock.Mock(
            side_effect=[snapshot_loader.Pending(1.0), "v1"]
        )
        with mock.patch.object(snapshot_loader.time, "sleep") as sleep:
            self.assertEqual(source.committed_version(spec=_spec()), "v1")
        sleep.assert_called_once_with(1.0)

    def test_lookup_waits_on_pending_until_the_deadline(self):
        now = [0.0]
        source = _Source(
            LoadConfig(), found=snapshot_loader.Pending(5.0), max_pending_wait=12
        )
        with (
            mock.patch.object(snapshot_loader.time, "monotonic", lambda: now[0]),
            mock.patch.object(
                snapshot_loader.time,
                "sleep",
                side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds),
            ) as sleep,
            self.assertRaisesRegex(RuntimeError, "did not publish within 12 s"),
        ):
            source.lookup(spec=_spec(), device_config=_CPU, version="v1")
        # It uses the time left, and never sleeps past the deadline.
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [5.0, 5.0, 2.0])

    def test_a_source_that_cannot_serve_stops_every_rank(self):
        oom = RuntimeError("daemon out of memory")
        for failing, at in (("_find_committed", 0), ("_find_once", 1)):
            with self.subTest(failing=failing):
                source = _Source(LoadConfig())
                source._find_committed = mock.Mock(return_value="v1")
                setattr(source, failing, mock.Mock(side_effect=oom))
                vote = _vote_failing_at()
                with (
                    _topology(),
                    mock.patch.object(snapshot_loader, "vote", vote),
                    self.assertRaisesRegex(RuntimeError, "out of memory"),
                ):
                    _pre_load(source, _model_config())
                self.assertEqual(len(vote.calls), at + 1)
                self.assertIn("out of memory", vote.calls[at].error)
                # No rank falls back to a raw load.
                with self.assertRaisesRegex(RuntimeError, "pre_load_check"):
                    source.load_model(model_config=_model_config(), device_config=_CPU)

    def test_load_diff_and_validator_share_only_the_schema(self):
        # A validator built on load-diff's logic would only check what load-diff did.
        package = "sglang.srt.weight_cache"
        diff_imports = _imported_names(load_diff)
        check_imports = _imported_names(validator)
        shared = (diff_imports & check_imports) - {package}
        self.assertTrue(all(name.startswith(f"{package}.schema") for name in shared))
        self.assertFalse([n for n in check_imports if "load_diff" in n])
        self.assertFalse([n for n in diff_imports if "validator" in n])
        self.assertFalse(_imported_names(schema))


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
