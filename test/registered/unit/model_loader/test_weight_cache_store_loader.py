"""Tests for StoreSnapshotLoader (--load-format snapshot_store, #50943 B4).

Runs directly on top of the merged SnapshotLoader interface (#51486) with
lightweight stand-ins for load_diff, validator, and coordinator.sync_ranks.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from transformers import PretrainedConfig

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import config as wc_config
from sglang.srt.weight_cache import (
    load_diff,
    snapshot_loader,
    validator,
)
from sglang.srt.weight_cache.snapshot_loader import (
    Pending,
    WeightsOrigin,
)
from sglang.srt.weight_cache.store import (
    FsStore,
    collect_garbage,
    publishing_prefix,
    publishing_until,
)
from sglang.srt.weight_cache.store_loader import STORE_NAMESPACE, StoreSnapshotLoader
from sglang.srt.weight_cache.utils import shares_weights
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_CPU = DeviceConfig("cpu")
_REV1 = '["org/model", "' + "a" * 40 + '"]'
_REV2 = '["org/model", "' + "b" * 40 + '"]'


class _Model(nn.Module):
    def __init__(self, config, quant_config=None, **kwargs):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.register_buffer("scale", torch.zeros(3))
        self.layout = "as built"

    def load_weights(self, weights):
        with torch.no_grad():
            self.proj.weight.copy_(torch.arange(16.0).reshape(4, 4))
            self.scale.fill_(2.5)
        self.layout = "post-processed"


def _model_config():
    return SimpleNamespace(
        hf_config=PretrainedConfig(),
        model_path="m",
        revision=None,
        quantization=None,
        dtype=torch.float32,
        is_draft_model=False,
    )


def _fake_export(*, model, constructed, spec):
    storages = {
        "w": model.proj.weight.detach().contiguous().view(torch.uint8).reshape(-1),
        "s": model.scale.detach().contiguous().view(torch.uint8).reshape(-1),
    }
    return storages, b"load-diff"


def _fake_install(*, skeleton, manifest, storages, spec, dry_run=False):
    if dry_run:
        return skeleton
    w = storages["w"].view(torch.float32).reshape(4, 4).clone()
    s = storages["s"].view(torch.float32).reshape(3).clone()
    skeleton.proj.weight = nn.Parameter(w, requires_grad=False)
    skeleton.scale = s
    skeleton.layout = "post-processed"
    return skeleton


def _fake_sync(*, group, message):
    if message.error is not None:
        raise RuntimeError(message.error)
    return [message]


class _Case(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        for patcher in (
            mock.patch.object(
                loader_mod, "get_model_architecture", return_value=(_Model, "M")
            ),
            mock.patch.object(wc_config, "_SNAPSHOT_MODEL_CLASSES", frozenset({""})),
            mock.patch.object(
                snapshot_loader,
                "get_model_loader",
                side_effect=lambda cfg, _: loader_mod.DefaultModelLoader(cfg),
            ),
            mock.patch.object(
                loader_mod.DefaultModelLoader,
                "_get_weights_iterator",
                lambda self, *a, **kw: iter(()),
            ),
            mock.patch.object(snapshot_loader, "sync_ranks", _fake_sync),
            mock.patch.multiple(
                load_diff,
                record_construction=lambda m: ("diff", id(m)),
                export=_fake_export,
                check_install=lambda **kw: None,
                install=_fake_install,
            ),
            mock.patch.multiple(
                validator,
                record_construction=lambda m: ("val", id(m)),
                attest=lambda **kw: b"att",
                check_format=lambda **kw: None,
                validate=lambda **kw: None,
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

    def _engine(self, **extra):
        return StoreSnapshotLoader(
            LoadConfig(
                load_format=LoadFormat.SNAPSHOT_STORE,
                model_loader_extra_config={"store": self.root, **extra},
            )
        )

    def _start(self, engine, *, checkpoint_id=_REV1):
        model_config = _model_config()
        with mock.patch.object(
            StoreSnapshotLoader, "_checkpoint_id", return_value=checkpoint_id
        ):
            return engine.load_model(model_config=model_config, device_config=_CPU)

    def _store(self):
        return FsStore(os.path.join(self.root, STORE_NAMESPACE))

    def _files(self, kind):
        base = os.path.join(self._store().root, kind)
        if not os.path.exists(base):
            return []
        return [
            os.path.join(folder, name)
            for folder, _, names in os.walk(base)
            for name in names
        ]


class TestStoreSource(_Case):
    def test_a_miss_publishes_and_the_next_engine_installs_it(self):
        owner = self._engine()
        loaded = self._start(owner)
        self.assertIs(owner.origin, WeightsOrigin.RAW)
        self.assertFalse(shares_weights(owner))
        self.assertEqual(len(self._files("versions")), 1)
        self.assertEqual(len(self._files("groups")), 1)

        reader = self._engine(publish=False)
        installed = self._start(reader)
        self.assertIs(reader.origin, WeightsOrigin.SNAPSHOT)
        self.assertFalse(shares_weights(reader))
        self.assertIsNot(installed, loaded)
        self.assertTrue(torch.equal(installed.proj.weight, loaded.proj.weight))
        self.assertTrue(torch.equal(installed.scale, loaded.scale))
        self.assertEqual(installed.layout, "post-processed")

    def test_another_checkpoint_is_a_miss(self):
        self._start(self._engine(), checkpoint_id=_REV1)
        other = self._engine(publish=False)
        self._start(other, checkpoint_id=_REV2)
        self.assertIs(other.origin, WeightsOrigin.RAW)

    def test_changed_bytes_in_the_store_stop_the_load(self):
        self._start(self._engine())
        obj_file = self._files("objects")[0]
        with open(obj_file, "r+b") as f:
            data = bytearray(f.read())
            data[0] ^= 0xFF
            f.seek(0)
            f.write(data)
        with self.assertRaisesRegex(RuntimeError, "bytes are not what their names say"):
            self._start(self._engine(publish=False))

    def test_an_engine_told_not_to_publish_only_reads(self):
        reader = self._engine(publish=False)
        self._start(reader)
        self.assertIs(reader.origin, WeightsOrigin.RAW)
        self.assertEqual(self._files("versions"), [])
        self.assertEqual(self._files("groups"), [])

    def test_a_branch_is_not_served_from_the_store(self):
        engine = self._engine()
        with mock.patch.object(
            engine, "_read_marker", side_effect=AssertionError("must not touch store")
        ):
            self._start(engine, checkpoint_id='["org/model", "main"]')
        self.assertIs(engine.origin, WeightsOrigin.RAW)
        self.assertEqual(self._files("versions"), [])

    def test_a_reader_may_wait_for_an_owner_that_holds_its_place(self):
        reader = self._engine(publish=False, store_wait_s=5.0)
        group_tag = "a" * 64
        self._store().write(f"{publishing_prefix(group_tag)}/owner1", b"9999999999.0")
        marker = reader._read_marker(group_tag=group_tag)
        self.assertIsInstance(marker, Pending)

    def test_an_owner_gives_its_place_up_on_close(self):
        owner = self._engine()
        owner._group_tag = "b" * 64
        owner._hold_place()
        self.assertIsNotNone(publishing_until(self._store(), owner._group_tag))
        owner.close()
        self.assertIsNone(publishing_until(self._store(), owner._group_tag))

    def test_garbage_collection_keeps_what_readers_load(self):
        self._start(self._engine(), checkpoint_id=_REV1)
        # Collect from top-level root (validates 16-hex STORE_NAMESPACE scan).
        collect_garbage(self.root, grace_s=0.0)
        reader = self._engine(publish=False)
        self._start(reader, checkpoint_id=_REV1)
        self.assertIs(reader.origin, WeightsOrigin.SNAPSHOT)

    def test_config_validation_for_store_and_fallback_format(self):
        with self.assertRaisesRegex(ValueError, "store's location"):
            StoreSnapshotLoader(LoadConfig(load_format=LoadFormat.SNAPSHOT_STORE))
        with self.assertRaisesRegex(ValueError, '"publish"'):
            self._engine(publish="false")
        with self.assertRaisesRegex(ValueError, "fallback_load_format"):
            self._engine(fallback_load_format="dummy")

    def test_a_place_that_cannot_be_held_does_not_stop_the_load(self):
        owner = self._engine(publish=False)
        owner._group_tag = "c" * 64
        with mock.patch.object(owner._store, "write", side_effect=OSError("ro")):
            owner._hold_place()
        self.assertIsNone(owner._place)


if __name__ == "__main__":
    unittest.main()
