# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the packed 4 GiB 512B-aligned slab store transport."""

import contextlib
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from transformers import PretrainedConfig

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.utils as loader_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import load_diff, validator
from sglang.srt.weight_cache.pinned_range_upload import (
    plan_range_reads,
    upload_file_ranges,
)
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.slab_store import (
    SLAB_ALIGNMENT,
    SOURCE_FORMAT,
    SOURCE_KIND,
    SlabStore,
    SlabStoreTransport,
    plan_slab_pack,
)
from sglang.srt.weight_cache.snapshot_loader import (
    SnapshotLoader,
    SnapshotLookupResult,
    SnapshotPublisher,
    SnapshotSource,
    WeightsOrigin,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_CPU = torch.device("cpu")
_SPEC = SimpleNamespace(role="target")


class _ToyQuantMethod:
    def __init__(self):
        self.repacked = False
        self.cache = {}


class _ToyModel(nn.Module):
    """Small model exercising parameters, buffers, views, tied weights, and
    non-parameter tensor attributes (e.g. MLA w_kc) through load_diff."""

    def __init__(self, config=None, quant_config=None, **kwargs):
        super().__init__()
        self.embed = nn.Embedding(8, 6)
        self.proj = nn.Linear(6, 6, bias=False)
        self.proj.quant_method = _ToyQuantMethod()
        self.head = nn.Linear(6, 8, bias=False)
        self.kv_b = nn.Parameter(torch.zeros(4, 6), requires_grad=False)
        self.w_kc = None
        self.register_buffer("scale", torch.ones(6), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        h = self.proj(h) * self.scale
        if self.w_kc is not None:
            h = h + (h @ self.w_kc) @ self.kv_b
        return self.head(h)


def _populate_toy_model(model: _ToyModel) -> None:
    torch.manual_seed(42)
    with torch.no_grad():
        model.embed.weight.copy_(torch.randn_like(model.embed.weight))
        model.proj.weight.copy_(torch.randn_like(model.proj.weight))
        model.kv_b.copy_(torch.randn_like(model.kv_b))
        model.scale.copy_(torch.rand_like(model.scale))
    # Derived plain-attribute tensor (like MLA w_kc), tensor flag, tied weight,
    # and mutated Python quant-method state.
    model.w_kc = model.kv_b.t().contiguous()
    model.scale.format_ue8m0 = True
    model.head.weight = model.embed.weight
    model.proj.quant_method.repacked = True
    model.proj.quant_method.cache[("w13", 6)] = torch.arange(6)


class TestPlanRangeReads(CustomTestCase):
    def test_coalesces_adjacent_and_alignment_gap_ranges(self):
        # 100 bytes at 0, 200 bytes at 512 (412-byte alignment pad <= 511),
        # and 64 bytes at 4096 (gap 3384 > 511 -> separate read).
        reads = plan_range_reads(
            [(4096, 64), (0, 100), (512, 200)],
            chunk_bytes=1024,
            max_gap_bytes=SLAB_ALIGNMENT - 1,
        )
        self.assertEqual(
            reads,
            [
                (0, 712, [(1, 0, 0, 100), (2, 0, 512, 200)]),
                (4096, 64, [(0, 0, 0, 64)]),
            ],
        )

    def test_splits_across_chunk_boundary_and_rejects_overlap(self):
        reads = plan_range_reads(
            [(0, 100), (512, 200)],
            chunk_bytes=600,
            max_gap_bytes=SLAB_ALIGNMENT - 1,
        )
        self.assertEqual(
            reads,
            [
                (0, 600, [(0, 0, 0, 100), (1, 0, 512, 88)]),
                (600, 112, [(1, 88, 0, 112)]),
            ],
        )
        with self.assertRaises(ValueError):
            plan_range_reads([(0, 600), (512, 100)], chunk_bytes=1024)
        with self.assertRaises(ValueError):
            plan_range_reads([(0, 10)], chunk_bytes=0)

    def test_upload_file_ranges_cpu_with_alignment_gaps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "slab.bin")
            p0 = bytes(range(100))
            p1 = bytes((i * 7) & 0xFF for i in range(200))
            payload = p0 + bytes(512 - 100) + p1 + bytes(1024 - 712)
            with open(path, "wb") as fh:
                fh.write(payload)

            t0 = torch.empty(len(p0), dtype=torch.uint8)
            t1 = torch.empty(len(p1), dtype=torch.uint8)
            upload_file_ranges(
                [(path, [(512, t1), (0, t0)])],
                device=_CPU,
                num_threads=2,
                max_gap_bytes=SLAB_ALIGNMENT - 1,
            )
            self.assertEqual(bytes(t0.numpy()), p0)
            self.assertEqual(bytes(t1.numpy()), p1)


class TestPlanSlabPack(CustomTestCase):
    def test_alignment_multi_slab_oversized_and_device_separation(self):
        meta = {
            "g0": StorageMeta(nbytes=100, device="cuda"),
            "g1": StorageMeta(nbytes=600, device="cuda"),
            "g_big": StorageMeta(nbytes=3000, device="cuda"),  # > max_slab_bytes
            "g2": StorageMeta(nbytes=500, device="cuda"),
            "c0": StorageMeta(nbytes=120, device="cpu"),
            "empty": StorageMeta(nbytes=0, device="cuda"),
        }
        plan = plan_slab_pack(meta, max_slab_bytes=2048, alignment=SLAB_ALIGNMENT)

        self.assertEqual(plan.empty_names, ("empty",))
        # Slab 0: g0 (0..100 -> 512) + g1 (512..1112 -> 1536), fits in 2048.
        # Slab 1: g_big (3000 -> 3072), oversized gets its own slab.
        # Slab 2: g2 (500 -> 512).
        # Slab 3: c0 (120 -> 512), CPU storages isolated into separate slab.
        self.assertEqual(len(plan.slabs), 4)
        self.assertEqual(
            [(s.device_kind, s.nbytes) for s in plan.slabs],
            [("device", 1536), ("device", 3072), ("device", 512), ("cpu", 512)],
        )
        for slot in plan.slots.values():
            self.assertEqual(slot.offset % SLAB_ALIGNMENT, 0)
        self.assertEqual(plan.slots["g0"].offset, 0)
        self.assertEqual(plan.slots["g1"].offset, 512)
        self.assertEqual(plan.slots["g_big"].slab_index, 1)
        self.assertEqual(plan.slots["c0"].slab_index, 3)


class TestSlabStoreTransport(CustomTestCase):
    def test_store_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SlabStore(tmpdir)
            with self.assertRaises(ValueError):
                store.path("../escape")
            with self.assertRaises(ValueError):
                store.path("")

            real_dir = os.path.join(tmpdir, "real")
            os.makedirs(real_dir)
            os.symlink(real_dir, os.path.join(tmpdir, "link"))
            with self.assertRaises(ValueError):
                store.path("link/file")

    def test_publish_dedup_and_fetch_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SlabStore(tmpdir)
            transport = SlabStoreTransport(store, max_slab_bytes=2048, threads=2)
            self.assertFalse(transport.zero_copy)
            self.assertFalse(transport.owner_shares)
            self.assertTrue(transport.drain())

            storages = {
                "0": torch.arange(100, dtype=torch.uint8),
                "1": torch.arange(200, dtype=torch.uint8).flip(0).contiguous(),
                "2": torch.full((1800,), 0xAB, dtype=torch.uint8),
                "3": torch.empty(0, dtype=torch.uint8),
            }
            storages_meta = {
                name: StorageMeta(nbytes=t.numel(), device="cpu")
                for name, t in storages.items()
            }

            source1 = transport.publish(storages=storages, storages_meta=storages_meta)
            self.assertEqual(source1["kind"], SOURCE_KIND)
            self.assertEqual(source1["format"], SOURCE_FORMAT)
            self.assertEqual(source1["alignment"], SLAB_ALIGNMENT)
            self.assertEqual(len(source1["slabs"]), 2)
            self.assertEqual(len(store.list_slabs()), 2)

            # Repeat publish deduplicates identical content-addressed slabs.
            source2 = transport.publish(storages=storages, storages_meta=storages_meta)
            self.assertEqual(source1, source2)
            self.assertEqual(len(store.list_slabs()), 2)

            # No leftover temporary files under store root.
            for _, _, filenames in os.walk(tmpdir):
                for fname in filenames:
                    self.assertNotIn(".tmp.", fname)

            manifest = SnapshotManifest(
                version="v1",
                spec_digest="0" * 64,
                storages=storages_meta,
                load_diff=b"",
                attestation=b"",
                source=source1,
            )
            fetched = transport.fetch(manifest=manifest, device=_CPU)
            self.assertEqual(set(fetched), set(storages))
            for name, orig in storages.items():
                self.assertTrue(torch.equal(fetched[name], orig))

    def test_fail_closed_validation_before_alloc_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SlabStore(tmpdir)
            transport = SlabStoreTransport(store, max_slab_bytes=2048, threads=2)
            storages = {
                "0": torch.arange(128, dtype=torch.uint8),
                "1": torch.full((256,), 7, dtype=torch.uint8),
            }
            meta = {
                name: StorageMeta(nbytes=t.numel(), device="cpu")
                for name, t in storages.items()
            }
            source = transport.publish(storages=storages, storages_meta=meta)

            def make_manifest(src):
                return SnapshotManifest(
                    version="v1",
                    spec_digest="0" * 64,
                    storages=meta,
                    load_diff=b"",
                    attestation=b"",
                    source=src,
                )

            bad_cases = [
                # Wrong kind
                {**source, "kind": "store"},
                # Unaligned offset
                {
                    **source,
                    "slots": {
                        **source["slots"],
                        "1": {**source["slots"]["1"], "offset": 128},
                    },
                },
                # Out-of-bounds slot
                {
                    **source,
                    "slots": {
                        **source["slots"],
                        "1": {
                            **source["slots"]["1"],
                            "offset": source["slabs"][0]["nbytes"],
                        },
                    },
                },
                # Missing storage
                {**source, "slots": {"0": source["slots"]["0"]}},
                # Overlapping slots
                {
                    **source,
                    "slots": {
                        **source["slots"],
                        "1": {**source["slots"]["1"], "offset": 0},
                    },
                },
            ]
            for bad_src in bad_cases:
                with (
                    mock.patch.object(
                        torch, "empty", side_effect=AssertionError("allocated early")
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    transport.fetch(manifest=make_manifest(bad_src), device=_CPU)

            # Truncated slab file must fail before allocating tensors.
            slab_path = store.path(source["slabs"][0]["key"])
            orig_bytes = open(slab_path, "rb").read()
            with open(slab_path, "wb") as fh:
                fh.write(orig_bytes[:-16])
            with (
                mock.patch.object(
                    torch, "empty", side_effect=AssertionError("allocated early")
                ),
                self.assertRaises(RuntimeError),
            ):
                transport.fetch(manifest=make_manifest(source), device=_CPU)

            # Single-byte corruption (same size) must fail BLAKE3 verification.
            corrupted = bytearray(orig_bytes)
            corrupted[0] ^= 0xFF
            with open(slab_path, "wb") as fh:
                fh.write(corrupted)
            with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
                transport.fetch(manifest=make_manifest(source), device=_CPU)

    def test_load_diff_export_publish_fetch_install_round_trip(self):
        """Full #50943 pipeline: load_diff.export -> SlabStoreTransport.publish
        -> meta skeleton -> check_install -> fetch -> load_diff.install."""
        with tempfile.TemporaryDirectory() as tmpdir:
            owner = _ToyModel()
            constructed = load_diff.record_construction(owner)
            _populate_toy_model(owner)

            storages, diff_bytes = load_diff.export(
                model=owner, constructed=constructed, spec=_SPEC
            )
            storages_meta = {
                name: StorageMeta(nbytes=t.numel(), device=t.device.type)
                for name, t in storages.items()
            }

            # Force multiple 512B-aligned slabs so multi-slab packing is exercised.
            transport = SlabStoreTransport(
                SlabStore(tmpdir), max_slab_bytes=1024, threads=2
            )
            source = transport.publish(storages=storages, storages_meta=storages_meta)
            self.assertGreaterEqual(len(source["slabs"]), 2)

            manifest = SnapshotManifest(
                version="v-roundtrip",
                spec_digest="a" * 64,
                storages=storages_meta,
                load_diff=diff_bytes,
                attestation=b"",
                source=source,
            )

            with torch.device("meta"):
                skeleton = _ToyModel()
            load_diff.check_install(skeleton=skeleton, manifest=manifest, spec=_SPEC)

            fetched = transport.fetch(manifest=manifest, device=_CPU)
            reader = load_diff.install(
                skeleton=skeleton, manifest=manifest, storages=fetched, spec=_SPEC
            ).eval()

            ids = torch.tensor([[0, 3, 5, 7]])
            with torch.no_grad():
                self.assertTrue(torch.equal(reader(ids), owner.eval()(ids)))
            self.assertTrue(getattr(reader.scale, "format_ue8m0", False))
            self.assertIs(reader.head.weight, reader.embed.weight)
            self.assertTrue(reader.proj.quant_method.repacked)
            self.assertTrue(
                torch.equal(reader.proj.quant_method.cache[("w13", 6)], torch.arange(6))
            )

    def test_snapshot_loader_end_to_end_publish_and_hit(self):
        """Verify SlabStoreTransport plugs directly into SnapshotLoader's
        SnapshotSource / SnapshotPublisher miss->publish->hit lifecycle without
        touching DefaultModelLoader."""

        class _LocalSlabSource(SnapshotSource):
            def __init__(self, store, registry):
                self._store = store
                self._registry = registry

            def checkpoint_id(self, model_config):
                return "slab-test-rev1"

            def get_committed_version(self, *, group_tag):
                return self._registry["committed"].get(group_tag)

            def lookup(self, *, tag, version, device_config):
                manifest = self._registry["staged"].get((tag, version))
                if manifest is None:
                    return None
                return SnapshotLookupResult(
                    manifest, SlabStoreTransport(self._store, max_slab_bytes=1024)
                )

        class _LocalSlabPublisher(SnapshotPublisher):
            def __init__(self, store, registry):
                self._store = store
                self._registry = registry

            def checkpoint_id(self, model_config):
                return "slab-test-rev1"

            def stage(self, *, tag, manifest):
                self._registry["staged"][(tag, manifest.version)] = manifest

            def commit(self, *, group_tag, version):
                self._registry["committed"][group_tag] = version

            def discard(self, *, tag, group_tag, version):
                self._registry["staged"].pop((tag, version), None)

            def get_export_transport(self):
                return SlabStoreTransport(self._store, max_slab_bytes=1024)

        class _FakeRawLoader(loader_mod.DefaultModelLoader):
            def construct_model(self, *, model_config, device_config):
                return _ToyModel()

            def load_weights(self, *, model, model_config, device_config):
                _populate_toy_model(model)
                return model.eval()

        @contextlib.contextmanager
        def _env():
            override = get_context().override_server_args()
            override.install()
            try:
                with (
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
                        "sglang.srt.layers.dp_attention.get_moe_cp_size",
                        return_value=1,
                    ),
                    mock.patch(
                        "sglang.srt.weight_cache.snapshot_loader.snapshot_support",
                        return_value=None,
                    ),
                    mock.patch(
                        "sglang.srt.weight_cache.snapshot_loader.require_checkpoint_loader",
                        return_value=None,
                    ),
                    mock.patch(
                        "sglang.srt.weight_cache.snapshot_loader.get_model_loader",
                        side_effect=lambda cfg, mc: _FakeRawLoader(cfg),
                    ),
                    mock.patch(
                        "sglang.srt.weight_cache.snapshot_loader._initialize_model",
                        side_effect=lambda mc, lc, qc: _ToyModel(),
                    ),
                    mock.patch.object(
                        loader_mod,
                        "get_model_architecture",
                        return_value=(_ToyModel, "_ToyModel"),
                    ),
                    mock.patch.object(
                        loader_utils,
                        "get_model_architecture",
                        return_value=(_ToyModel, "_ToyModel"),
                    ),
                    mock.patch(
                        "sglang.srt.weight_cache.config.get_model_architecture",
                        return_value=(_ToyModel, "_ToyModel"),
                    ),
                    mock.patch.object(
                        validator, "record_construction", return_value="constructed"
                    ),
                    mock.patch.object(validator, "attest", return_value=b"attest"),
                    mock.patch.object(validator, "check_format", return_value=None),
                    mock.patch.object(validator, "validate", return_value=None),
                ):
                    yield
            finally:
                override.restore()

        with tempfile.TemporaryDirectory() as tmpdir, _env():
            store = SlabStore(tmpdir)
            registry = {"staged": {}, "committed": {}}
            mc = SimpleNamespace(
                hf_config=PretrainedConfig(),
                model_path="slab-toy-model",
                revision=None,
                quantization=None,
                dtype=torch.float32,
                is_draft_model=False,
                is_multimodal=False,
            )
            lc = LoadConfig(load_format=LoadFormat.AUTO, load_group=None)
            dc = DeviceConfig("cpu")

            # 1. Owner misses, loads raw, and publishes into 512B-aligned slabs.
            source = _LocalSlabSource(store, registry)
            publisher = _LocalSlabPublisher(store, registry)
            owner_loader = SnapshotLoader(lc, sources=[source], publisher=publisher)
            owner_model = owner_loader.load_model(model_config=mc, device_config=dc)
            self.assertEqual(owner_loader.origin, WeightsOrigin.RAW)
            manifest = owner_loader.publish_snapshot()
            self.assertEqual(manifest.source["kind"], SOURCE_KIND)
            self.assertFalse(owner_loader.has_shared_weights)

            # 2. Reader hits the slab store and installs via load_diff.install.
            reader_loader = SnapshotLoader(lc, sources=[source])
            reader_model = reader_loader.load_model(model_config=mc, device_config=dc)
            self.assertEqual(reader_loader.origin, WeightsOrigin.SNAPSHOT)
            self.assertFalse(reader_loader.has_shared_weights)

            ids = torch.tensor([[1, 2, 4, 6]])
            with torch.no_grad():
                self.assertTrue(torch.equal(reader_model(ids), owner_model(ids)))

    def test_write_slab_coalesces_padding_into_aligned_chunks(self):
        # Mix 4-byte, 512B-padded, and multi-chunk slots; every write() before
        # the final slab tail must be an exact chunk_bytes multiple so file
        # offsets never drift off page boundaries.
        sizes = [4096, 4, 1024, 9000, 12, 6000, 500]
        storages = {
            f"s{i}": torch.arange(n, dtype=torch.int64).remainder(251).to(torch.uint8)
            for i, n in enumerate(sizes)
        }
        meta = {
            k: StorageMeta(nbytes=v.numel(), device="cpu") for k, v in storages.items()
        }
        plan = plan_slab_pack(meta, max_slab_bytes=1 << 20, alignment=512)
        self.assertEqual(len(plan.slabs), 1)
        slab = plan.slabs[0]

        chunk_bytes = 4096
        write_sizes: list[int] = []
        real_open = open

        class _RecordingFile:
            def __init__(self, inner):
                self._inner = inner

            def write(self, data):
                write_sizes.append(len(data))
                return self._inner.write(data)

            def flush(self):
                return self._inner.flush()

            def fileno(self):
                return self._inner.fileno()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SlabStore(tmpdir)
            with mock.patch(
                "sglang.srt.weight_cache.slab_store.open",
                side_effect=lambda p, *a, **kw: _RecordingFile(real_open(p, *a, **kw)),
                create=True,
            ):
                key, _, _, written_new = store.write_slab(
                    slab, storages, chunk_bytes=chunk_bytes
                )
            self.assertTrue(written_new)
            self.assertGreater(len(write_sizes), 2)
            self.assertTrue(all(sz == chunk_bytes for sz in write_sizes[:-1]))
            self.assertEqual(sum(write_sizes), slab.nbytes)

            with open(store.path(key), "rb") as fh:
                on_disk = fh.read()
            self.assertEqual(len(on_disk), slab.nbytes)
            cursor = 0
            for slot in slab.slots:
                self.assertEqual(
                    on_disk[cursor : slot.offset], bytes(slot.offset - cursor)
                )
                self.assertEqual(
                    on_disk[slot.offset : slot.offset + slot.nbytes],
                    bytes(storages[slot.name].tolist()),
                )
                cursor = slot.offset + slot.nbytes
            self.assertEqual(on_disk[cursor:], bytes(slab.nbytes - cursor))

    def test_write_all_handles_short_and_zero_writes(self):
        chunks: list[bytes] = []

        class _ShortWriter:
            def write(self, data):
                part = bytes(data[:7])
                chunks.append(part)
                return len(part)

        payload = bytes(range(25))
        SlabStore._write_all(_ShortWriter(), memoryview(payload))
        self.assertEqual(b"".join(chunks), payload)

        class _ZeroWriter:
            def write(self, data):
                return 0

        with self.assertRaises(OSError):
            SlabStore._write_all(_ZeroWriter(), memoryview(payload))


if __name__ == "__main__":
    unittest.main()
