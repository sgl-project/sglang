"""The snapshot store as a snapshot source (#50943 B4), end to end on the CPU:
an engine loads from a checkpoint and publishes; another engine installs what the
store holds. load-diff, the validator, the vote and the store are the real ones;
only the checkpoint load is a stand-in."""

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
from sglang.srt.model_executor.model_runner_components import load_model_utils
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import snapshot_loader, store_loader
from sglang.srt.weight_cache.snapshot_loader import (
    Pending,
    SnapshotSettings,
    WeightsOrigin,
    write_rejection,
)
from sglang.srt.weight_cache.store import (
    FsStore,
    collect_garbage,
    publishing_prefix,
    publishing_until,
)
from sglang.srt.weight_cache.store_loader import StoreSnapshotLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_CPU = DeviceConfig("cpu")
# A checkpoint named by a repository is pinned to a commit.
_REV1, _REV2 = "m@" + "a" * 40, "m@" + "b" * 40
_G, _T = "a" * 64, "d" * 64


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
        """An engine's load, as load_model_with_memory_saver runs it alone."""
        model_config = _model_config()
        found = snapshot_loader.pre_load_check(
            loader=engine,
            model_config=model_config,
            checkpoint_id=checkpoint_id,
            device_config=_CPU,
            group=None,
            settings=SnapshotSettings(),
        )
        model = engine.load_model(model_config=model_config, device_config=_CPU)
        load_model_utils.publish_raw_load(engine, model, None)
        return found, model

    def _store(self):
        return FsStore(
            os.path.join(self.root, snapshot_loader.SNAPSHOT_POLICY_DIGEST.hex()[:16])
        )

    def _files(self, kind):
        return [
            os.path.join(folder, name)
            for folder, _, names in os.walk(os.path.join(self._store().root, kind))
            for name in names
        ]


class TestStoreSource(_Case):
    def test_a_miss_publishes_and_the_next_engine_installs_it(self):
        owner = self._engine()
        found, loaded = self._start(owner)
        self.assertIsNone(found)
        self.assertIs(owner.origin, WeightsOrigin.RAW)
        # The store holds a copy: the owner's weights stay its own.
        self.assertFalse(snapshot_loader.shares_weights(owner))
        self.assertIsNone(write_rejection(owner, "update", update=True))
        self.assertEqual(len(self._files("versions")), 1)
        self.assertEqual(len(self._files("groups")), 1)  # one commit, no place held

        reader = self._engine(publish=False)
        manifest, installed = self._start(reader)
        self.assertIsNotNone(manifest)
        self.assertIs(reader.origin, WeightsOrigin.SNAPSHOT)
        self.assertIsNot(installed, loaded)
        self.assertTrue(torch.equal(installed.proj.weight, loaded.proj.weight))
        self.assertTrue(torch.equal(installed.scale, loaded.scale))
        self.assertIsNot(
            installed.proj.weight.untyped_storage(),
            loaded.proj.weight.untyped_storage(),
        )
        # What post-processing left is installed, not run again.
        self.assertEqual(installed.layout, "post-processed")
        # A copy from a snapshot: no online update, but in-place writers may run.
        self.assertFalse(snapshot_loader.shares_weights(reader))
        self.assertIsNotNone(write_rejection(reader, "update", update=True))
        self.assertIsNone(write_rejection(reader, "moving experts", update=False))
        # Every storage carries the digest the store named its object by.
        self.assertTrue(all(m.digest for m in manifest.storages.values()))
        self.assertEqual(
            manifest.source["objects"],
            {name: meta.digest for name, meta in manifest.storages.items()},
        )

    def test_an_engine_that_finds_a_snapshot_publishes_nothing(self):
        self._start(self._engine())
        before = sorted(self._files(""))
        second = self._engine()  # it would publish on a miss
        manifest, _ = self._start(second)
        self.assertIsNotNone(manifest)
        self.assertEqual(sorted(self._files("")), before)

    def test_another_checkpoint_or_policy_is_a_miss(self):
        self._start(self._engine())
        found, _ = self._start(self._engine(publish=False), checkpoint_id=_REV2)
        self.assertIsNone(found)
        with mock.patch.object(store_loader, "SNAPSHOT_POLICY_DIGEST", b"\x01" * 32):
            found, _ = self._start(self._engine(publish=False))
        self.assertIsNone(found)

    def test_changed_bytes_in_the_store_stop_the_load(self):
        self._start(self._engine())
        victim = max(self._files("objects"), key=os.path.getsize)
        with open(victim, "r+b") as f:
            f.write(b"\xff\xff\xff\xff")
        with self.assertRaisesRegex(Exception, "not what their names say"):
            self._start(self._engine(publish=False))

    def test_a_publication_that_fails_leaves_the_engine_serving(self):
        owner = self._engine()
        with (
            mock.patch.object(
                FsStore, "write_stream", side_effect=OSError("No space left on device")
            ),
            self.assertLogs(load_model_utils.logger, "WARNING") as logs,
        ):
            found, model = self._start(owner)
        self.assertIsNone(found)
        self.assertIn("was not published", logs.output[0])
        self.assertIn("No space left", logs.output[0])
        self.assertEqual(model.layout, "post-processed")
        self.assertEqual(self._files("versions"), [])
        self.assertEqual(self._files("groups"), [])  # no commit, no place held
        self.assertFalse(snapshot_loader.shares_weights(owner))
        # The next engine finds nothing and loads the checkpoint itself.
        self.assertIsNone(self._start(self._engine(publish=False))[0])

    def test_an_engine_told_not_to_publish_only_reads(self):
        found, _ = self._start(self._engine(publish=False))
        self.assertIsNone(found)
        self.assertEqual(self._files(""), [])

    def test_weights_laid_out_by_other_kernels_are_refused(self):
        self._start(self._engine())
        with (
            mock.patch.object(
                store_loader,
                "post_load_packings",
                return_value={"proj.weight": "tiled"},
            ),
            self.assertRaisesRegex(Exception, "lay out 1 weight"),
        ):
            self._start(self._engine(publish=False))

    def test_a_reader_may_wait_for_an_owner_that_holds_its_place(self):
        store = self._store()
        place = f"{publishing_prefix(_G)}/another-engine"
        store.write(place, b"99999999999")
        waiting = self._engine(publish=False, store_wait_s=30)
        self.assertIsInstance(
            waiting._find(tag=_T, group_tag=_G, device_config=_CPU), Pending
        )
        # By default an engine does not wait: it loads the checkpoint as well.
        self.assertIsNone(
            self._engine(publish=False)._find(tag=_T, group_tag=_G, device_config=_CPU)
        )
        store.delete(place)
        self.assertIsNone(waiting._find(tag=_T, group_tag=_G, device_config=_CPU))

    def test_an_owner_holds_its_place_from_the_vote_to_the_publication(self):
        """Not before the lookup vote, where its own ranks would wait for it."""
        held = []
        owner = self._engine(store_wait_s=30)

        def load(loader, *, model_config, device_config):
            held.append(publishing_until(self._store(), owner._group_tag))
            return _load_checkpoint(
                loader, model_config=model_config, device_config=device_config
            )

        real_find = owner._find

        def find(**kwargs):
            held.append(publishing_until(self._store(), kwargs["group_tag"]))
            return real_find(**kwargs)

        with (
            mock.patch.object(owner, "_find", find),
            mock.patch.object(loader_mod.DefaultModelLoader, "load_model", load),
        ):
            self._start(owner)
        self.assertIsNone(held[0])  # at the lookup
        self.assertIsNotNone(held[1])  # while it loads the checkpoint
        self.assertIsNone(publishing_until(self._store(), owner._group_tag))
        self.assertEqual(self._files(f"groups/{owner._group_tag}/publishing"), [])

    def test_an_engine_that_does_not_publish_after_all_gives_its_place_up(self):
        owner = self._engine(store_wait_s=30)
        with mock.patch.object(
            snapshot_loader,
            "require_checkpoint_loader",
            side_effect=ValueError("not a checkpoint load"),
        ):
            found, _ = self._start(owner)
        self.assertIsNone(found)
        self.assertFalse(owner.publishes_raw_load)
        self.assertEqual(self._files(""), [])

    def test_a_branch_is_not_served_from_the_store(self):
        """A store outlives a branch: a repository that is not pinned to a commit
        loads from the checkpoint and publishes nothing."""
        owner = self._engine()
        found, model = self._start(owner, checkpoint_id="org/model")
        self.assertIsNone(found)
        self.assertEqual(model.layout, "post-processed")
        self.assertEqual(self._files(""), [])
        found, _ = self._start(self._engine(), checkpoint_id="org/model@main")
        self.assertIsNone(found)
        self.assertEqual(self._files(""), [])

    def test_the_checkpoint_format_is_part_of_what_is_looked_up(self):
        """One directory may hold the weights in two formats: a snapshot of one
        must not answer a load of the other."""
        from sglang.srt.weight_cache import config

        with tempfile.TemporaryDirectory() as checkpoint:
            for name in ("model.safetensors", "pytorch_model.bin"):
                with open(os.path.join(checkpoint, name), "wb") as f:
                    f.write(name.encode())
            model_config = _model_config()
            model_config.model_path = checkpoint

            def weight_files(**extra):
                with get_context().override_server_args(
                    model_path=checkpoint,
                    load_format="snapshot_store",
                    model_loader_extra_config=extra,
                ):
                    return config._weight_files(model_config)

            safetensors = weight_files(
                store=self.root, fallback_load_format="safetensors"
            )
            pt = weight_files(store=self.root, fallback_load_format="pt")
            self.assertNotEqual(safetensors, pt)
            # What does not change the load does not change the key.
            self.assertEqual(
                safetensors,
                weight_files(
                    store="/elsewhere",
                    fallback_load_format="safetensors",
                    store_threads=2,
                ),
            )
            with get_context().override_server_args(
                model_path=checkpoint, load_format="safetensors"
            ):
                self.assertEqual(config._weight_files(model_config), safetensors)

    def test_the_ranks_agree_on_who_publishes_before_they_load(self):
        """A rank that publishes takes other votes after the load than one that
        does not: they differ at the vote before it."""
        ballots = []
        real = snapshot_loader.vote

        def vote(*, group, ballot):
            ballots.append(ballot.agree)
            return real(group=group, ballot=ballot)

        with mock.patch.object(snapshot_loader, "vote", vote):
            for extra in ({}, {"publish": False}, {"fallback_load_format": "pt"}):
                snapshot_loader.pre_load_check(
                    loader=self._engine(**extra),
                    model_config=_model_config(),
                    checkpoint_id=_REV1,
                    device_config=_CPU,
                    group=None,
                    settings=SnapshotSettings(),
                )
        self.assertEqual(len(set(ballots)), 3)

    def test_weights_from_a_snapshot_are_released_only_with_a_backup(self):
        from sglang.srt.weight_cache.snapshot_loader import release_rejection

        self._start(self._engine())
        owner = self._engine()
        reader = self._engine(publish=False)
        self._start(reader)
        self.assertIn(
            "--enable-weights-cpu-backup",
            release_rejection(reader, "release_memory_occupation", cpu_backup=False),
        )
        self.assertIsNone(release_rejection(reader, "release", cpu_backup=True))
        self._start(owner, checkpoint_id=_REV2)  # loaded from the checkpoint
        self.assertIsNone(release_rejection(owner, "release", cpu_backup=False))
        self.assertIsNone(release_rejection(None, "release", cpu_backup=False))

    def test_a_refit_from_disk_reads_the_checkpoint_format_of_the_store(self):
        from sglang.srt.model_executor.model_runner_components import weight_updater

        engine = self._engine(fallback_load_format="safetensors")
        seen = []

        def get_model_loader(load_config, model_config):
            seen.append(load_config.load_format)
            raise ValueError("no such checkpoint")

        updater = weight_updater.WeightUpdater.__new__(weight_updater.WeightUpdater)
        runner = SimpleNamespace(loader=engine)
        model_config = _model_config()
        for name, value in (
            ("get_model_runner", lambda: runner),
            ("get_model", lambda: _Model(None)),
            ("device", "cpu"),
            ("gpu_id", 0),
            ("model_config", model_config),
        ):
            object.__setattr__(updater, name, value)
        with (
            mock.patch.object(weight_updater, "get_model_loader", get_model_loader),
            mock.patch.object(
                weight_updater, "get_available_gpu_memory", return_value=0.0
            ),
        ):
            done, message = updater.update_weights_from_disk("/new", "snapshot_store")
        self.assertEqual(seen, [LoadFormat.SAFETENSORS])
        # A failed request is answered, and the live model keeps its path.
        self.assertEqual((done, model_config.model_path), (False, "m"))
        self.assertIn("no such checkpoint", message)

    def test_a_store_directory_that_does_not_exist_yet_is_created(self):
        self.root = os.path.join(self.root, "not", "there", "yet")
        found, _ = self._start(self._engine())
        self.assertIsNone(found)
        found, _ = self._start(self._engine(publish=False))
        self.assertIsNotNone(found)

    def test_a_place_that_cannot_be_held_does_not_stop_the_load(self):
        # The leader holds its place before the load's vote: its peers wait
        # for it there, so nothing that goes wrong with the place may raise.
        engine = self._engine()
        engine._group_tag = _G
        with mock.patch.object(FsStore, "write", side_effect=ValueError("no place")):
            engine._hold_place()
        self.assertIsNone(engine._place)

    def test_the_store_is_named_in_the_extra_config(self):
        with self.assertRaisesRegex(ValueError, '"store"'):
            StoreSnapshotLoader(LoadConfig(load_format=LoadFormat.SNAPSHOT_STORE))
        with self.assertRaisesRegex(ValueError, "true or false"):
            self._engine(publish="false")
        extra = {
            "store": self.root,
            "fallback_load_format": "safetensors",
            "enable_multithread_load": True,
        }
        config = LoadConfig(
            load_format=LoadFormat.SNAPSHOT_STORE, model_loader_extra_config=extra
        )
        for _ in range(2):  # the caller's config can make a loader again
            loader = StoreSnapshotLoader(config)
        self.assertEqual(config.model_loader_extra_config, extra)
        self.assertEqual(
            loader.load_config.fallback_load_format, LoadFormat.SAFETENSORS
        )
        # What the store does not read configures the checkpoint load.
        self.assertEqual(
            loader.load_config.model_loader_extra_config,
            {"enable_multithread_load": True},
        )
        with self.assertRaisesRegex(ValueError, "not a checkpoint format"):
            self._engine(fallback_load_format="presharded")

    def test_admitted_fp8_fp4_quants_and_online_modelopt_guard(self):
        """Per-tensor FP8, ModelOpt FP8/FP4/mixed, and MXFP4 are admitted;
        online ModelOpt quantization (--quantize-and-serve / --modelopt-quant)
        stays raw-only."""
        from sglang.srt.weight_cache.snapshot_loader import (
            snapshot_settings,
            snapshot_support,
        )

        for method in (
            "",
            "fp8",
            "modelopt",
            "modelopt_fp8",
            "modelopt_fp4",
            "modelopt_mixed",
            "mxfp4",
        ):
            spec = SimpleNamespace(
                model_class="", role="target", quant_method=method, enable_eplb=False
            )
            self.assertIsNone(snapshot_support(spec, settings=snapshot_settings()))

        spec_mo = SimpleNamespace(
            model_class="",
            role="target",
            quant_method="modelopt_fp4",
            enable_eplb=False,
        )
        self.assertIn(
            "online ModelOpt",
            snapshot_support(
                spec_mo, settings=SnapshotSettings(online_modelopt_quant=True)
            ),
        )

    def test_garbage_collection_keeps_what_readers_load(self):
        self._start(self._engine())
        self._start(self._engine(), checkpoint_id=_REV2)
        before = len(self._files("objects"))
        self.assertEqual(
            collect_garbage(self.root, grace_s=-1),
            {"manifests": 0, "objects": 0, "publishing": 0, "temporary": 0},
        )
        self.assertEqual(len(self._files("objects")), before)
        self.assertIsNotNone(self._start(self._engine(publish=False))[0])

    def test_unpinned_hf_hub_repo_resolves_cached_commit_and_sidecar(self):
        from sglang.srt.weight_cache import config as wc_config

        sha = "a" * 40
        with tempfile.TemporaryDirectory() as cache_root:
            snap_dir = os.path.join(
                cache_root, "models--org--demo", "snapshots", sha
            )
            os.makedirs(snap_dir)
            cfg_path = os.path.join(snap_dir, "config.json")
            with open(cfg_path, "w") as f:
                f.write("{}")
            with open(os.path.join(snap_dir, "hf_quant_config.json"), "w") as f:
                f.write('{"quant_algo": "FP4"}')

            model_bag = SimpleNamespace(
                model_path="org/demo", revision=None, download_dir=cache_root
            )
            with (
                mock.patch.object(wc_config, "get_model", return_value=model_bag),
                mock.patch(
                    "huggingface_hub.try_to_load_from_cache", return_value=cfg_path
                ),
            ):
                cid = wc_config.path_checkpoint_id()
                self.assertEqual(cid, f"org/demo@{sha}")
                loader = self._engine()
                spec = SimpleNamespace(weight_files="", checkpoint_id=cid)
                self.assertIsNone(loader._source_refusal(spec=spec))
                mc = SimpleNamespace(model_path="org/demo", revision=None)
                qhash = wc_config._quant_files_hash(mc, "modelopt_fp4")
                self.assertTrue(len(qhash) == 64)

            # Uncached branch still stays unpinned and is refused by the store.
            with (
                mock.patch.object(wc_config, "get_model", return_value=model_bag),
                mock.patch("huggingface_hub.try_to_load_from_cache", return_value=None),
            ):
                cid_miss = wc_config.path_checkpoint_id()
                self.assertEqual(cid_miss, "org/demo")
                spec_miss = SimpleNamespace(weight_files="", checkpoint_id=cid_miss)
                self.assertIsNotNone(self._engine()._source_refusal(spec=spec_miss))

    def test_r2_cache_priority_and_modelopt_nvfp4_guards(self):
        from sglang.srt.weight_cache import config as wc_config
        from sglang.srt.weight_cache.snapshot_loader import (
            is_serialized_modelopt_checkpoint,
            snapshot_settings,
            snapshot_support,
        )

        # 1. Default HF cache takes priority over custom download_dir.
        sha_default = "b" * 40
        sha_custom = "c" * 40
        with tempfile.TemporaryDirectory() as root:
            def_cfg = os.path.join(root, "def", "snapshots", sha_default, "config.json")
            cus_cfg = os.path.join(root, "cus", "snapshots", sha_custom, "config.json")
            os.makedirs(os.path.dirname(def_cfg))
            os.makedirs(os.path.dirname(cus_cfg))
            for p in (def_cfg, cus_cfg):
                with open(p, "w") as f:
                    f.write("{}")
            with open(
                os.path.join(os.path.dirname(def_cfg), "hf_quant_config.json"), "w"
            ) as f:
                f.write('{"quant_algo": "FP4"}')

            def _fake_try(repo_id, filename, revision=None, cache_dir=None, **kw):
                return def_cfg if cache_dir is None else cus_cfg

            with mock.patch("huggingface_hub.try_to_load_from_cache", side_effect=_fake_try):
                _, resolved_sha = wc_config.resolve_hf_cached_snapshot(
                    "org/demo", cache_dir="/custom/dir"
                )
                self.assertEqual(resolved_sha, sha_default)
                # 4. Offline pinned sidecar-only ModelOpt checkpoint recognized even when
                # _is_already_quantized() returns False (e.g. missing refs/main).
                mc_pinned = SimpleNamespace(
                    model_path="org/demo",
                    revision=sha_default,
                    quantization="modelopt_fp4",
                    hf_config=SimpleNamespace(quantization_config=None),
                    _is_already_quantized=lambda: False,
                )
                self.assertTrue(is_serialized_modelopt_checkpoint(mc_pinned))

        # 2. Online FP8 -> NVFP4 conversion is NOT serialized ModelOpt.
        mc_fp8_to_fp4 = SimpleNamespace(
            model_path="/local/fp8",
            revision=None,
            quantization="modelopt_fp4",
            hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
            _is_already_quantized=lambda: True,
        )
        self.assertFalse(is_serialized_modelopt_checkpoint(mc_fp8_to_fp4))
        settings_online = snapshot_settings(mc_fp8_to_fp4)
        self.assertTrue(settings_online.online_modelopt_quant)

        # 3. NVFP4 activation / ignored-layers env flags force raw-only for
        # NVFP4/ModelOpt models, but do NOT block unquantized (BF16) models.
        spec_fp4 = SimpleNamespace(
            model_class="",
            role="target",
            quant_method="modelopt_fp4",
            enable_eplb=False,
        )
        spec_bf16 = SimpleNamespace(
            model_class="",
            role="target",
            quant_method="",
            enable_eplb=False,
        )
        for env_key, env_val in (
            ("SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16", "1"),
            ("SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION", "1"),
            ("SGLANG_FP4_IGNORED_LAYERS", "layers.0"),
        ):
            with mock.patch.dict(os.environ, {env_key: env_val}):
                s = snapshot_settings()
                self.assertIsNotNone(snapshot_support(spec_fp4, settings=s))
                self.assertIsNone(snapshot_support(spec_bf16, settings=s))

        # 5. Explicit --speculative-draft-model-quantization modelopt_fp4 on an
        # MTP draft is treated as online conversion so it never collides with
        # an inherited BF16 draft snapshot.
        mc_draft_online = SimpleNamespace(
            model_path="/local/qwen35-nvfp4",
            revision=None,
            quantization="modelopt_fp4",
            is_draft_model=True,
            is_draft_quantization_explicit=True,
            hf_config=SimpleNamespace(quantization_config={"quant_algo": "NVFP4"}),
            _is_already_quantized=lambda: True,
        )
        self.assertFalse(is_serialized_modelopt_checkpoint(mc_draft_online))
        # Standalone serialized NVFP4 draft stays serialized even with explicit flag.
        with mock.patch(
            "sglang.srt.runtime_context.get_spec",
            return_value=SimpleNamespace(
                speculative_algorithm="STANDALONE",
                speculative_draft_model_quantization="modelopt_fp4",
            ),
        ):
            self.assertTrue(is_serialized_modelopt_checkpoint(mc_draft_online))

    def test_compressed_tensors_and_enable_lora_base_sharing(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.weight_cache import config as wc_config
        from sglang.srt.weight_cache.daemon import _prepare_daemon_server_argv
        from sglang.srt.weight_cache.snapshot_loader import (
            snapshot_settings,
            snapshot_support,
        )

        # 1. compressed-tensors / compressed_tensors admitted; scoped guards apply.
        for qm in ("compressed-tensors", "compressed_tensors"):
            spec = SimpleNamespace(
                model_class="", role="target", quant_method=qm, enable_eplb=False
            )
            self.assertIsNone(snapshot_support(spec, settings=snapshot_settings()))
            with mock.patch.dict(os.environ, {"SGLANG_FORCE_FP8_MARLIN": "1"}):
                self.assertIsNotNone(
                    snapshot_support(spec, settings=snapshot_settings())
                )

        # 2. FusedMoE declares workspace as process-local for Marlin MoE schemes.
        self.assertIn("workspace", FusedMoE._process_local_fields)

        # 3. LoadSpec distinguishes enable_lora on target (draft always False).
        mc_target = _model_config()
        mc_draft = _model_config()
        mc_draft.is_draft_model = True
        with mock.patch.object(
            wc_config, "get_lora", return_value=SimpleNamespace(enable_lora=False)
        ):
            spec_off = wc_config.build_load_spec(
                mc_target, checkpoint_id="rev1", device=torch.device("cpu")
            )
        with mock.patch.object(
            wc_config, "get_lora", return_value=SimpleNamespace(enable_lora=True)
        ):
            spec_on = wc_config.build_load_spec(
                mc_target, checkpoint_id="rev1", device=torch.device("cpu")
            )
            spec_draft = wc_config.build_load_spec(
                mc_draft, checkpoint_id="rev1", device=torch.device("cpu")
            )
        self.assertFalse(spec_off.enable_lora)
        self.assertTrue(spec_on.enable_lora)
        self.assertFalse(spec_draft.enable_lora)
        self.assertNotEqual(spec_off.digest(), spec_on.digest())

        # 4. Bare --enable-lora daemon argv fills placeholder rank/targets without
        # touching explicit flags or non-LoRA invocations.
        self.assertEqual(
            _prepare_daemon_server_argv(["--model-path", "/m"]),
            ["--model-path", "/m"],
        )
        self.assertEqual(
            _prepare_daemon_server_argv(["--model-path", "/m", "--enable-lora"]),
            [
                "--model-path",
                "/m",
                "--enable-lora",
                "--max-lora-rank",
                "8",
                "--lora-target-modules",
                "all",
            ],
        )
        self.assertEqual(
            _prepare_daemon_server_argv(
                ["--model-path", "/m", "--enable-lora", "--lora-paths", "a=/p"]
            ),
            ["--model-path", "/m", "--enable-lora", "--lora-paths", "a=/p"],
        )
        # Non-empty --lora-paths without explicit --enable-lora resolves True
        # in build_load_spec, while empty --lora-paths stays False.
        with mock.patch.object(
            wc_config,
            "get_lora",
            return_value=SimpleNamespace(enable_lora=None, lora_paths=["a=/p"]),
        ):
            self.assertTrue(
                wc_config.build_load_spec(
                    mc_target, checkpoint_id="rev1", device=torch.device("cpu")
                ).enable_lora
            )
        with mock.patch.object(
            wc_config,
            "get_lora",
            return_value=SimpleNamespace(enable_lora=None, lora_paths=[]),
        ):
            self.assertFalse(
                wc_config.build_load_spec(
                    mc_target, checkpoint_id="rev1", device=torch.device("cpu")
                ).enable_lora
            )

        # 5. ModelRunner._lora_load_config always uses clean AUTO + empty extra
        # config for snapshot/remote base loaders so adapter loading never sees
        # store/fastsafetensors/IPC_CACHE settings.
        from sglang.srt.model_executor.model_runner import ModelRunner

        for base_cfg in (
            LoadConfig(load_format=LoadFormat.IPC_CACHE),
            LoadConfig(
                load_format=LoadFormat.SNAPSHOT_STORE,
                fallback_load_format=LoadFormat.SAFETENSORS,
                model_loader_extra_config={
                    "store": "/tmp/s",
                    "fallback_load_format": "fastsafetensors",
                    "enable_gds": False,
                },
            ),
            LoadConfig(load_format=LoadFormat.REMOTE_INSTANCE),
        ):
            runner = SimpleNamespace(load_config=base_cfg)
            lora_cfg = ModelRunner._lora_load_config(runner)
            self.assertEqual(lora_cfg.load_format, LoadFormat.AUTO)
            self.assertEqual(lora_cfg.model_loader_extra_config, {})


if __name__ == "__main__":
    unittest.main()
