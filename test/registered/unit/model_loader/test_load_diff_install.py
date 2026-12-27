"""load_diff: record_construction, export and install. An owner loads a model,
a reader builds the same model on the meta device and installs what the owner
exported, through a transport that copies the bytes."""

import copy
import sys
import types
import unittest
from collections import OrderedDict, defaultdict
from functools import partial
from typing import Any, NamedTuple, Optional
from unittest import mock

import msgspec
import torch
from torch import nn

from sglang.srt.weight_cache import load_diff
from sglang.srt.weight_cache.load_diff import _verify_install
from sglang.srt.weight_cache.load_diff.format import (
    REBUILDABLE_CLASSES,
    Local,
    Manifest,
    NewModule,
    Registry,
    SnapshotError,
    decode_manifest,
    encode_manifest,
    structure_digest,
)
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CPU = torch.device("cpu")
SETTINGS = types.SimpleNamespace(scale=1, options={"a": 1})
SIBLING = types.SimpleNamespace(x=1)
# The load being published; export reads only its role (a draft never carries the
# target's expert map).
SPEC = types.SimpleNamespace(role="target")


class Method:
    """Like a quant method: a plain object that loading fills."""

    def __init__(self):
        self._cache_permute_indices = {}
        self.flag = False
        self.runner = object()  # process-local, never changed by loading


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.w13 = nn.Parameter(torch.zeros(2, 4, 6), requires_grad=False)
        self.w13.weight_loader = "built"
        self.scale = nn.Parameter(torch.ones(4), requires_grad=False)
        self.quant_method = Method()
        self.slots = [object(), 1]


class Attention(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.kv_b = nn.Parameter(torch.zeros(4, 6), requires_grad=False)
        self.conv = nn.Parameter(torch.zeros(3, 1, 4), requires_grad=False)
        self.conv_weights = self.conv.view(3, 4)
        self.w_kc = None
        self.register_buffer("table", torch.arange(4.0), persistent=False)
        self.register_parameter("bias", None)
        self.settings = SETTINGS
        self.path = path


class Toy(nn.Module):
    def __init__(self, path="/owner/path"):
        super().__init__()
        self.embed = nn.Embedding(8, 6)
        self.attn = Attention(path)
        self.experts = Experts()
        self.head = nn.Linear(6, 8, bias=False)
        self.topk = types.SimpleNamespace(bias=self.experts.scale)

    def forward(self, ids):
        h = self.embed(ids)
        h = h + (h @ self.attn.w_kc) @ self.attn.kv_b
        h = (
            h
            + self.attn.conv_weights.sum()
            + self.experts.w13.sum() * self.topk.bias.sum()
        )
        return self.head(h)


def load(model):
    """Loading and post-processing, as a loader would do them."""
    torch.manual_seed(0)
    with torch.no_grad():
        model.embed.weight.copy_(torch.randn(8, 6))
        model.attn.kv_b.copy_(torch.randn(4, 6))
        model.attn.conv.copy_(torch.randn(3, 1, 4))
        model.experts.scale.copy_(torch.rand(4))
    attn, experts = model.attn, model.experts
    attn.w_kc = attn.kv_b.t().contiguous()  # MLA: a tensor kept as a plain attribute
    experts.w13 = nn.Parameter(
        torch.randn(2, 4, 6).view(2, 2, 2, 6), requires_grad=False
    )
    experts.scale.format_ue8m0 = True  # a flag on a tensor
    experts.quant_method._cache_permute_indices[("w2", torch.Size([4, 6]), 128)] = (
        torch.arange(6)
    )
    experts.quant_method.flag = True
    experts.use_padded_loading = False
    experts.slots.append(2)  # a list grows; its opaque item stays
    model.head.weight = model.embed.weight  # tied by loading
    attn._buffers.pop("table")
    attn.register_buffer("new_buffer", torch.ones(2))


class Exported(NamedTuple):
    manifest: Manifest  # as a reader decodes it; a test may change it
    storages: dict


def export_of(owner, constructed) -> Exported:
    storages, payload = load_diff.export(
        spec=SPEC, model=owner, constructed=constructed
    )
    return Exported(decode_manifest(payload), storages)


def export(owner_change=None):
    owner = Toy()
    constructed = load_diff.record_construction(owner)
    load(owner)
    if owner_change is not None:
        owner_change(owner)
    return owner, export_of(owner, constructed)


def _export_payload():
    owner = Toy()
    constructed = load_diff.record_construction(owner)
    load(owner)
    storages, payload = load_diff.export(
        spec=SPEC, model=owner, constructed=constructed
    )
    return owner, storages, payload


def reader(path="/reader/path"):
    with torch.device("meta"):
        return Toy(path)


def copies_of(storages):
    return {sid: tensor.clone() for sid, tensor in storages.items()}


def install(model, manifest, storages):
    """``manifest`` as the owner published it, installed through the
    interface on copies of ``storages``."""
    payload = encode_manifest(manifest)
    return load_diff.install(
        skeleton=model,
        manifest=snapshot(storages, payload),
        storages=copies_of(storages),
        spec=SPEC,
    )


def _check_manifest(storages, manifest):
    return load_diff.check_install(
        skeleton=reader(),
        manifest=snapshot(storages, encode_manifest(manifest)),
        spec=SPEC,
    )


def installed_tensors(model, out):
    """Install without the self-test, for a test that changes the model
    before running it: the tensors by tensor id."""
    tensors, _ = load_diff._install(model, out.manifest, copies_of(out.storages), CPU)
    return tensors


def snapshot(storages, payload):
    """What a publish makes of an export (schema only)."""
    return SnapshotManifest(
        version="v",
        spec_digest="",
        storages={
            name: StorageMeta(nbytes=t.nbytes, device=t.device.type)
            for name, t in storages.items()
        },
        load_diff=payload,
        attestation=b"",
        source={},
    )


class Scratch(nn.Module):
    """A layer whose kernel writes scratch on every call, declared
    process-local, as CUTLASS MoE and Marlin do."""

    _process_local_fields = frozenset({"workspace", "offsets"})

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2), requires_grad=False)
        self.workspace = torch.empty(8)  # built with the model
        self.alias = [None]

    def forward(self, x):
        self.workspace.fill_(float(x.sum()))
        self.offsets.add_(1)
        return x @ self.weight


class TestProcessLocal(CustomTestCase):
    def export(self):
        owner = Scratch()
        constructed = load_diff.record_construction(owner)
        owner.offsets = torch.zeros(3, dtype=torch.int32)  # made by loading
        owner.alias[0] = owner.workspace  # another reference to it
        owner(torch.ones(1, 2))  # the owner's kernel wrote its scratch
        return owner, export_of(owner, constructed)

    def test_scratch_is_not_sent_and_the_reader_makes_its_own(self):
        owner, out = self.export()
        sent = {t.untyped_storage().data_ptr() for t in out.storages.values()}
        self.assertNotIn(owner.workspace.untyped_storage().data_ptr(), sent)
        self.assertNotIn(owner.offsets.untyped_storage().data_ptr(), sent)
        self.assertEqual(
            sorted((e.dtype, e.shape, len(e.places)) for e in out.manifest.local),
            [("float32", [8], 2), ("int32", [3], 1)],
        )
        with torch.device("meta"):
            model = Scratch()
        install(model, out.manifest, out.storages)
        self.assertEqual(model.workspace.device, CPU)
        self.assertIs(model.alias[0], model.workspace)
        self.assertTrue(bool((model.workspace == 0).all()))
        self.assertTrue(bool((model.offsets == 0).all()))
        model(torch.ones(1, 2))  # the reader's kernel writes its own scratch
        self.assertTrue(bool((owner.offsets == 1).all()))
        self.assertTrue(bool((model.offsets == 1).all()))

    def test_a_sent_tensor_where_scratch_belongs_is_refused(self):
        _, out = self.export()
        with torch.device("meta"):
            model = Scratch()
        tensors = installed_tensors(model, out)
        shared = model.weight.detach()  # a view of a sent storage
        vars(model)["workspace"] = shared
        model.alias[0] = shared
        with self.assertRaises(SnapshotError):
            _verify_install(model, out.manifest, tensors, CPU)

    def test_registered_scratch_is_refused(self):
        owner = Scratch()
        constructed = load_diff.record_construction(owner)
        owner.offsets = torch.zeros(3, dtype=torch.int32)
        owner.register_buffer("kept", owner.offsets)
        with self.assertRaisesRegex(SnapshotError, "registered here"):
            load_diff.export(spec=SPEC, model=owner, constructed=constructed)

    def refused(self, loading, why):
        owner = Scratch()
        constructed = load_diff.record_construction(owner)
        owner.offsets = torch.zeros(3, dtype=torch.int32)
        loading(owner)
        with self.assertRaisesRegex(SnapshotError, why):
            load_diff.export(spec=SPEC, model=owner, constructed=constructed)

    def test_two_names_for_one_scratch_stay_one(self):
        owner = Scratch()
        constructed = load_diff.record_construction(owner)
        owner.offsets = owner.workspace.detach()  # another tensor, the same scratch
        out = export_of(owner, constructed)
        first, second = out.manifest.local
        self.assertEqual((first.same_as, second.same_as), (None, 0))
        with torch.device("meta"):
            model = Scratch()
        install(model, out.manifest, out.storages)
        # One scratch, two tensor objects, as on the owner.
        self.assertIsNot(model.offsets, model.workspace)
        self.assertEqual(
            model.offsets.untyped_storage().data_ptr(),
            model.workspace.untyped_storage().data_ptr(),
        )
        model.workspace.unsqueeze_(0)
        self.assertEqual(list(model.offsets.shape), [8])

    def test_one_scratch_as_two_kinds_is_refused(self):
        def reinterpreted(owner):
            owner.offsets = owner.workspace.view(torch.int32)

        self.refused(reinterpreted, "with another dtype or shape")

    def test_a_view_of_scratch_elsewhere_is_refused(self):
        # Another tensor object on the scratch's storage would still be sent.
        def keep_a_view(owner):
            owner.tail = owner.workspace[2:]

        self.refused(keep_a_view, "shares its storage with the process-local")

    def test_scratch_that_is_part_of_a_storage_is_refused(self):
        # A reader makes it as a new contiguous tensor.
        def strided(owner):
            vars(owner)["workspace"] = torch.empty(16)[::2]

        self.refused(strided, "not the whole of its storage")

    def test_the_address_of_scratch_is_refused(self):
        def keep_its_address(owner):
            owner.where = owner.workspace.data_ptr()

        self.refused(keep_its_address, "address")


class TestRoundTrip(CustomTestCase):
    def test_reader_holds_what_the_owner_loaded(self):
        owner, out = export()
        model = reader()
        install(model, out.manifest, out.storages)

        ids = torch.tensor([1, 2, 3])
        torch.testing.assert_close(model(ids), owner(ids))
        attn, experts = model.attn, model.experts
        self.assertEqual(
            attn.conv_weights.untyped_storage().data_ptr(),
            attn.conv.untyped_storage().data_ptr(),
        )
        self.assertIs(model.head.weight, model.embed.weight)
        self.assertTrue(experts.scale.format_ue8m0)
        self.assertEqual(tuple(experts.w13.shape), (2, 2, 2, 6))
        self.assertFalse(hasattr(experts.w13, "weight_loader"))
        self.assertTrue(experts.quant_method.flag)
        cache = experts.quant_method._cache_permute_indices
        torch.testing.assert_close(
            cache[("w2", torch.Size([4, 6]), 128)], torch.arange(6)
        )
        self.assertIs(model.topk.bias, experts.scale)
        self.assertEqual(
            attn.path, "/reader/path"
        )  # a local value loading did not touch
        self.assertNotIn("table", attn._buffers)
        self.assertIn("new_buffer", attn._buffers)
        self.assertIsNone(attn._parameters["bias"])
        self.assertEqual(experts.slots[2], 2)
        self.assertIsNot(experts.quant_method.runner, owner.experts.quant_method.runner)
        self.assertEqual(SETTINGS.scale, 1)

    def test_identity_of_built_parameters_is_kept(self):
        _, out = export()
        model = reader()
        captured = model.attn.kv_b
        install(model, out.manifest, out.storages)
        self.assertIs(model.attn.kv_b, captured)
        self.assertFalse(captured.is_meta)

    def test_through_the_interface(self):
        owner, storages, payload = _export_payload()
        self.assertIs(type(payload), bytes)
        self.assertTrue(storages and all(type(name) is str for name in storages))
        for tensor in storages.values():
            self.assertEqual((tensor.dtype, tensor.dim()), (torch.uint8, 1))
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.nbytes)
        model = reader()
        installed = load_diff.install(
            skeleton=model,
            manifest=snapshot(storages, payload),
            storages=copies_of(storages),
            spec=SPEC,
        )
        self.assertIs(installed, model)
        ids = torch.tensor([1, 2, 3])
        torch.testing.assert_close(model(ids), owner(ids))

    def test_export_needs_the_record_of_that_model(self):
        owner = Toy()
        constructed = load_diff.record_construction(Toy())
        load(owner)
        with self.assertRaises(SnapshotError):
            load_diff.export(spec=SPEC, model=owner, constructed=constructed)
        with self.assertRaises(SnapshotError):
            load_diff.export(spec=SPEC, model=owner, constructed=None)

    def test_install_takes_exactly_the_manifests_storages(self):
        owner, storages, payload = _export_payload()
        name = next(iter(storages))
        fewer = {k: v for k, v in storages.items() if k != name}
        wrong_size = dict(snapshot(storages, payload).storages)
        wrong_size[name] = StorageMeta(nbytes=wrong_size[name].nbytes + 1, device="cpu")
        cases = {
            "a storage missing": (snapshot(fewer, payload), fewer),
            "a size that is not the export's": (
                SnapshotManifest(
                    version="v", spec_digest="", storages=wrong_size,
                    load_diff=payload, attestation=b"", source={},
                ),
                storages,
            ),
            "fewer tensors than the manifest names": (
                snapshot(storages, payload), fewer
            ),
            "load_diff that is not a manifest": (
                snapshot(storages, b"not msgpack"), storages
            ),
        }  # fmt: skip
        for why, (manifest, given) in cases.items():
            with self.subTest(why=why):
                model = reader()
                with self.assertRaises(SnapshotError):
                    load_diff.install(
                        skeleton=model,
                        manifest=manifest,
                        storages=copies_of(given),
                        spec=SPEC,
                    )

    def test_install_refuses_none_for_a_storage_or_its_meta(self):
        owner, storages, payload = _export_payload()
        name = next(iter(storages))
        good = snapshot(storages, payload)
        no_meta = SnapshotManifest(
            version="v",
            spec_digest="",
            storages={**good.storages, name: None},
            load_diff=payload,
            attestation=b"",
            source={},
        )
        cases = {
            "a meta that is None": (no_meta, copies_of(storages)),
            "a storage that is None": (good, {**copies_of(storages), name: None}),
        }
        for why, (manifest, given) in cases.items():
            with self.subTest(why=why):
                with self.assertRaises(SnapshotError):
                    load_diff.install(
                        skeleton=reader(),
                        manifest=manifest,
                        storages=given,
                        spec=SPEC,
                    )


class TestOwnerRefuses(CustomTestCase):
    def refused(self, change):
        with self.assertRaises(SnapshotError) as caught:
            export(change)
        return "\n".join(caught.exception.problems)

    def test_a_changed_module_level_object_the_model_refers_to(self):
        def change(model):
            SETTINGS.options["a"] = 2

        try:
            why = self.refused(change)
        finally:
            SETTINGS.options["a"] = 1
        self.assertIn("SETTINGS", why)
        self.assertIn("options", why)

    def test_a_changed_module_level_object_the_model_does_not_refer_to_is_fine(self):
        def change(model):
            SIBLING.x = 2

        try:
            export(change)
        finally:
            SIBLING.x = 1

    def test_a_function_made_by_loading(self):
        why = self.refused(lambda model: setattr(model.experts, "fn", lambda: 1))
        self.assertIn("experts.fn", why)

    def test_a_module_added_by_loading(self):
        why = self.refused(
            lambda model: setattr(model.experts, "extra", nn.Linear(2, 2))
        )
        self.assertIn("experts.extra", why)

    def test_a_hook_added_by_loading(self):
        why = self.refused(
            lambda model: model.head.register_forward_hook(lambda *a: None)
        )
        self.assertIn("head", why)

    def test_an_address_in_a_plain_value(self):
        why = self.refused(
            lambda model: setattr(model.attn, "device_ptr", model.attn.kv_b.data_ptr())
        )
        self.assertIn("attn.device_ptr", why)


class TestReaderRefuses(CustomTestCase):
    def test_wrong_bytes(self):
        _, out = export()
        copies = copies_of(out.storages)
        first = next(iter(copies.values()))
        first.view(-1)[0] ^= 1
        model = reader()
        with self.assertRaisesRegex(SnapshotError, "not the one the owner exported"):
            install(model, out.manifest, copies)

    def test_storages_handed_back_in_the_wrong_order(self):
        _, out = export()
        copies = copies_of(out.storages)
        same_size = {}
        for sid, tensor in copies.items():
            same_size.setdefault(tensor.numel(), []).append(sid)
        a, b = next(sids for sids in same_size.values() if len(sids) >= 2)[:2]
        copies[a], copies[b] = copies[b], copies[a]
        model = reader()
        with self.assertRaises(SnapshotError):
            install(model, out.manifest, copies)

    def test_a_view_installed_at_another_offset(self):
        _, out = export()
        model = reader()
        tensors = installed_tensors(model, out)
        model.attn.conv_weights = (
            model.attn.conv.view(-1)[1:].view(1, 11)[:, :4].view(1, 4)
        )
        with self.assertRaises(SnapshotError):
            _verify_install(model, out.manifest, tensors, CPU)

    def test_another_model(self):
        _, out = export()
        model = reader()
        model.attn.register_buffer("extra", torch.empty(1, device="meta"))
        with self.assertRaisesRegex(SnapshotError, "another model"):
            install(model, out.manifest, out.storages)

    def test_an_operation_on_a_missing_path_fails(self):
        _, out = export()
        out.manifest.ops.append(["set", ["attn", [["a", "missing"], ["a", "x"]]], 1])
        model = reader()
        with self.assertRaisesRegex(SnapshotError, "attn.missing.x: KeyError"):
            install(model, out.manifest, out.storages)

    def test_an_operation_may_not_write_module_bookkeeping(self):
        _, out = export()
        out.manifest.ops.append(["set", ["attn", [["a", "_parameters"]]], 1])
        model = reader()
        with self.assertRaisesRegex(SnapshotError, "not a place to write"):
            install(model, out.manifest, out.storages)

    def test_an_operation_may_not_write_under_a_module_level_object(self):
        _, out = export()
        out.manifest.ops.append(
            ["set", ["attn", [["a", "settings"], ["a", "scale"]]], 9]
        )
        model = reader()
        with self.assertRaisesRegex(SnapshotError, "not a place to write"):
            install(model, out.manifest, out.storages)
        self.assertEqual(SETTINGS.scale, 1)

    def test_a_module_level_object_the_manifest_does_not_list_is_not_written(self):
        # The reader's own module-level objects, whatever the owner listed.
        _, out = export()
        out.manifest.boundaries.clear()
        out.manifest.ops.append(
            ["set", ["attn", [["a", "settings"], ["a", "scale"]]], 9]
        )
        model = reader()
        with self.assertRaisesRegex(SnapshotError, "not a place to write"):
            install(model, out.manifest, out.storages)
        self.assertEqual(SETTINGS.scale, 1)


GLOBAL = {"opts": {"inner": {"scale": 1}}}


class TestPreflight(CustomTestCase):
    """A dry run reads no byte and leaves the skeleton as it was built."""

    def preflight(self, model, out, storages=None):
        manifest = snapshot(out.storages, encode_manifest(out.manifest))
        if storages is not None:
            manifest = msgspec.structs.replace(
                manifest, storages=storages(manifest.storages)
            )
        load_diff.check_install(skeleton=model, manifest=manifest, spec=SPEC)

    def test_passes_and_leaves_the_skeleton_as_built(self):
        owner, out = export()
        model = reader()
        built = structure_digest(model)
        self.preflight(model, out)
        self.assertEqual(structure_digest(model), built)
        self.assertTrue(all(p.is_meta for p in model.parameters()))
        self.assertIsNone(model.attn.w_kc)
        self.assertFalse(model.experts.quant_method.flag)
        # The skeleton still installs afterwards
        install(model, out.manifest, out.storages)
        ids = torch.arange(8).view(2, 4)
        self.assertTrue(torch.equal(model(ids), owner(ids)))

    def test_refuses_another_model(self):
        _, out = export()
        model = reader()
        model.attn.register_buffer("extra", torch.empty(1, device="meta"))
        with self.assertRaisesRegex(SnapshotError, "another model"):
            self.preflight(model, out)

    def test_refuses_storages_of_another_size(self):
        _, out = export()

        def one_byte_more(storages):
            name = next(iter(storages))
            grown = StorageMeta(nbytes=storages[name].nbytes + 1, device="cpu")
            return {**storages, name: grown}

        with self.assertRaisesRegex(SnapshotError, "storages are not the manifest's"):
            self.preflight(reader(), out, one_byte_more)

    def test_refuses_an_operation_under_what_the_reader_does_not_have(self):
        # The module exists; what the operation writes into does not.
        _, out = export()
        out.manifest.ops.append(["set", ["attn", [["a", "missing"], ["a", "x"]]], 1])
        with self.assertRaisesRegex(
            SnapshotError, "attn.missing.x: nothing here to set"
        ):
            self.preflight(reader(), out)

    def test_refuses_a_module_the_reader_does_not_have(self):
        _, out = export()
        out.manifest.ops.append(["set", ["missing", [["a", "x"]]], 1])
        with self.assertRaisesRegex(SnapshotError, "missing: no such module here"):
            self.preflight(reader(), out)


class Item:
    def __init__(self):
        self.scale = 0


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(4), requires_grad=False)
        self.lin = nn.Linear(2, 2, bias=False)
        self.items = [Item(), "local"]
        self.d = {"a": 1, "b": 2}
        self.od = OrderedDict(a=1, b=2)
        self.cfg = GLOBAL
        self.extra = None
        self.x = 0
        self.nested = [[1], "local"]
        self.dd = defaultdict(list)
        self.thing = Item()
        self.thing.flag = True
        self.alias = None
        self.w2 = nn.Parameter(torch.zeros(2), requires_grad=False)


def round_trip(change, prepare_reader=lambda m: None):
    """The owner builds Small, loads it and applies ``change``; a reader
    (after ``prepare_reader``) installs the export. Returns (owner, reader)."""
    owner = Small()
    constructed = load_diff.record_construction(owner)
    with torch.no_grad():
        owner.w.copy_(torch.arange(4.0))
    change(owner)
    out = export_of(owner, constructed)
    with torch.device("meta"):
        model = Small()
    prepare_reader(model)
    install(model, out.manifest, out.storages)
    return owner, model


def export_small(change):
    owner = Small()
    constructed = load_diff.record_construction(owner)
    change(owner)
    return export_of(owner, constructed)


class TestLoadingChanges(CustomTestCase):
    def test_an_item_kept_by_a_refill_still_gets_its_changes(self):
        def change(m):
            m.items[0].scale = 1
            m.items.append(3)

        _, model = round_trip(change)
        self.assertEqual(model.items[0].scale, 1)
        self.assertEqual(model.items[1:], ["local", 3])

    def test_a_new_container_at_two_places_stays_one(self):
        def change(m):
            m.a = m.b = {"k": [1]}

        _, model = round_trip(change)
        self.assertIs(model.a, model.b)

    def test_a_new_tensor_keeps_its_attributes(self):
        def change(m):
            m.extra = torch.ones(2)
            m.extra.format_ue8m0 = True

        _, model = round_trip(change)
        self.assertTrue(model.extra.format_ue8m0)

    def test_an_ordered_dict_keeps_its_new_order(self):
        _, model = round_trip(lambda m: m.od.move_to_end("a"))
        self.assertEqual(list(model.od), ["b", "a"])

    def test_a_plain_attribute_that_becomes_a_buffer(self):
        def change(m):
            del m.x
            m.register_buffer("x", torch.ones(1))

        _, model = round_trip(change)
        self.assertIn("x", model._buffers)

    def test_a_deep_change_of_a_module_level_object_is_refused(self):
        def change(m):
            GLOBAL["opts"]["inner"]["scale"] = 2

        try:
            with self.assertRaisesRegex(SnapshotError, "GLOBAL"):
                export_small(change)
        finally:
            GLOBAL["opts"]["inner"]["scale"] = 1

    def test_a_reclassed_module_is_refused(self):
        class Other(nn.Linear):
            pass

        with self.assertRaisesRegex(SnapshotError, "re-classed"):
            export_small(lambda m: setattr(m.lin, "__class__", Other))

    def test_reordered_hooks_are_refused(self):
        owner = Small()
        first = owner.lin.register_forward_hook(lambda *a: None)
        owner.lin.register_forward_hook(lambda *a: None)
        constructed = load_diff.record_construction(owner)
        owner.lin._forward_hooks.move_to_end(first.id)
        with self.assertRaisesRegex(SnapshotError, "reordered"):
            export_of(owner, constructed)

    def test_an_address_as_a_key_or_set_member_is_refused(self):
        for value in (lambda m: {m.w.data_ptr(): 1}, lambda m: {m.w.data_ptr()}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(SnapshotError, "address"):
                    export_small(lambda m: setattr(m, "ptrs", value(m)))

    def test_a_tensor_under_an_address_key_of_an_existing_dict_is_refused(self):
        """cache[w.data_ptr()] = w in a dict the model was built with: a
        reader's addresses differ, so it would not find the tensor there."""
        with self.assertRaisesRegex(SnapshotError, "address"):
            export_small(lambda m: m.d.__setitem__(m.w.data_ptr(), m.w))


class TestMoreLoadingChanges(CustomTestCase):
    def test_a_kept_list_that_grows_inside_a_list_that_grows(self):
        def change(m):
            m.nested[0].append(2)
            m.nested.append(3)

        _, model = round_trip(change)
        self.assertEqual(model.nested, [[1, 2], "local", 3])

    def test_a_refill_keeps_the_readers_own_unchanged_data(self):
        def mine(m):
            m.nested[1] = "mine"

        _, model = round_trip(lambda m: m.nested.append(3), prepare_reader=mine)
        self.assertEqual(model.nested[1], "mine")

    def test_a_container_built_at_two_places_that_loading_fills(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(2), requires_grad=False)
                self.first = self.second = []
                self.ofirst = self.osecond = OrderedDict()

        owner = Shared()
        constructed = load_diff.record_construction(owner)
        owner.first.append(1)
        owner.ofirst["k"] = 2
        out = export_of(owner, constructed)
        with torch.device("meta"):
            model = Shared()
        install(model, out.manifest, out.storages)
        self.assertEqual(model.first, [1])
        self.assertIs(model.first, model.second)
        self.assertEqual(dict(model.ofirst), {"k": 2})
        self.assertIs(model.ofirst, model.osecond)

    def test_an_existing_list_that_loading_aliases(self):
        _, model = round_trip(lambda m: setattr(m, "alias", m.nested))
        self.assertIs(model.alias, model.nested)

    def test_a_tensor_where_an_object_with_the_same_attribute_was(self):
        def change(m):
            m.thing = torch.ones(1)
            m.thing.flag = True

        _, model = round_trip(change)
        self.assertTrue(model.thing.flag)

    def test_an_ordered_dict_with_a_new_first_key(self):
        def change(m):
            m.od["c"] = 3
            m.od.move_to_end("c", last=False)

        _, model = round_trip(change)
        self.assertEqual(list(model.od), ["c", "a", "b"])

    def test_a_defaultdict_factory_change(self):
        _, model = round_trip(lambda m: setattr(m.dd, "default_factory", int))
        self.assertIs(model.dd.default_factory, int)

    def test_an_empty_tuple_is_not_a_module_level_object(self):
        _, model = round_trip(lambda m: setattr(m, "x", ()))
        self.assertEqual(model.x, ())

    def test_a_registered_tensor_keeps_its_home_when_another_points_at_it(self):
        def change(m):
            m.w.peer = m.w2

        owner, model = round_trip(change)
        self.assertIs(model.w.peer, model.w2)
        self.assertIs(model._parameters["w2"], model.w2)


class TestReaderGuards(CustomTestCase):
    def install(self, manifest, storages):
        with torch.device("meta"):
            model = Small()
        install(model, manifest, storages)
        return model

    def test_no_writes_into_hooks_through_a_longer_path(self):
        out = export_small(lambda m: None)
        out.manifest.ops.append(
            ["set", ["lin", [["a", "_forward_hooks"], ["k", 1]]], 1]
        )
        with self.assertRaisesRegex(SnapshotError, "not a place to write"):
            self.install(out.manifest, out.storages)

    def test_no_refill_of_a_module_level_object(self):
        out = export_small(lambda m: None)
        out.manifest.ops.append(["fill", ["", [["a", "cfg"]]], ["dict", []]])
        with self.assertRaisesRegex(SnapshotError, "not a place to write"):
            self.install(out.manifest, out.storages)
        self.assertEqual(GLOBAL["opts"], {"inner": {"scale": 1}})

    def test_the_self_test_sees_geometry_and_split_storages(self):
        _, out = export()
        for tamper in (
            # the same tensor object, dtype, shape and offset, another stride
            lambda w: w.set_(w.untyped_storage(), 0, (3, 4), (1, 3)),
            # the same bytes, but no longer in the storage of the parameter
            lambda w: w.set_(w.clone().untyped_storage(), 0, w.shape, w.stride()),
        ):
            model = reader()
            tensors = installed_tensors(model, out)
            tamper(model.attn.conv_weights)
            with self.assertRaises(SnapshotError):
                _verify_install(model, out.manifest, tensors, CPU)

    def test_ref_alias_cannot_bypass_hook_or_global_write_guards(self):
        _, out = export()
        # Attempt to alias _forward_hooks and write into it
        bad_hooks = copy.deepcopy(out.manifest)
        bad_hooks.ops.append(
            ["set", ["", [["a", "alias"]]], ["ref", ["", [["a", "_forward_hooks"]]]]]
        )
        bad_hooks.ops.append(["set", ["", [["a", "alias"], ["k", 0]]], 57])
        snap = snapshot(out.storages, encode_manifest(bad_hooks))
        with self.assertRaisesRegex(SnapshotError, "forbidden reference source"):
            load_diff.check_install(skeleton=reader(), manifest=snap, spec=SPEC)
        model = reader()
        with self.assertRaisesRegex(SnapshotError, "forbidden reference source"):
            install(model, bad_hooks, out.storages)
        self.assertEqual(model._forward_hooks, {})

    def test_check_install_rejects_unwritable_targets_and_dangling_refs(self):
        _, out = export()
        # 1. Writing into _parameters must be rejected during check_install
        bad_param = copy.deepcopy(out.manifest)
        bad_param.ops.append(["set", ["", [["a", "_parameters"]]], ["dict", []]])
        with self.assertRaisesRegex(SnapshotError, "not a place to write"):
            _check_manifest(out.storages, bad_param)
        # 2. Dangling ref target must be rejected during check_install
        bad_ref = copy.deepcopy(out.manifest)
        bad_ref.ops.append(
            ["set", ["", [["a", "alias"]]], ["ref", ["", [["a", "nonexistent_attr"]]]]]
        )
        with self.assertRaisesRegex(SnapshotError, "does not exist"):
            _check_manifest(out.storages, bad_ref)

    def test_preflight_checks_references_nested_in_container_values(self):
        _, out = export()
        for target, reason in (
            (["module", "missing"], "unknown module"),
            (["ref", ["", [["a", "_forward_hooks"]]]], "forbidden reference source"),
        ):
            with self.subTest(target=target):
                manifest = copy.deepcopy(out.manifest)
                value = ["ddict", "list", [["nested", ["tuple", [target]]]]]
                manifest.ops.append(["set", ["", [["a", "extra"]]], value])
                with self.assertRaisesRegex(SnapshotError, reason):
                    _check_manifest(out.storages, manifest)

    def test_scratch_overlap_tuple_key_pointer_and_pointer_table_refused(self):
        class WithScratch(nn.Module):
            _process_local_fields = frozenset({"ws", "ws2"})

            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(4), requires_grad=False)
                self.ws = torch.zeros(8, dtype=torch.uint8)
                self.ws2 = torch.zeros(4, dtype=torch.uint8)
                self.tail = None
                self.cache = {}
                self.ptrs = None

        # 1. Zero-element view sharing scratch storage
        m1 = WithScratch()
        b1 = load_diff.record_construction(m1)
        m1.tail = m1.ws[:0]
        with self.assertRaisesRegex(SnapshotError, "shares its storage"):
            load_diff.export(model=m1, constructed=b1, spec=SPEC)

        # 2. Sliced storage wrapper overlapping scratch bytes
        m2 = WithScratch()
        b2 = load_diff.record_construction(m2)
        part = m2.ws.untyped_storage()[4:]
        m2.tail = torch.empty(0, dtype=torch.uint8).set_(part)
        with self.assertRaisesRegex(SnapshotError, "shares its storage"):
            load_diff.export(model=m2, constructed=b2, spec=SPEC)

        # 3. Local-to-local distinct storage wrapper overlap
        m3 = WithScratch()
        b3 = load_diff.record_construction(m3)
        part3 = m3.ws.untyped_storage()[4:]
        m3.ws2 = torch.empty(4, dtype=torch.uint8).set_(part3)
        with self.assertRaisesRegex(SnapshotError, "process-local storage overlaps"):
            load_diff.export(model=m3, constructed=b3, spec=SPEC)

        # 4. Tuple dict key holding process-local storage address
        m4 = WithScratch()
        b4 = load_diff.record_construction(m4)
        m4.cache[(m4.ws.data_ptr(), 8)] = m4.ws
        with self.assertRaisesRegex(SnapshotError, "address"):
            load_diff.export(model=m4, constructed=b4, spec=SPEC)

        # 5. 64-bit integer pointer table pointing into model weight storage
        m5 = WithScratch()
        b5 = load_diff.record_construction(m5)
        m5.ptrs = torch.tensor([m5.w.data_ptr()], dtype=torch.int64)
        with self.assertRaisesRegex(SnapshotError, "address inside a storage"):
            load_diff.export(model=m5, constructed=b5, spec=SPEC)

    def test_child_set_to_none_and_sequential_reorder_are_refused(self):
        class SeqModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.seq = nn.Sequential(
                    nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
                )
                self.opt = nn.Linear(2, 2, bias=False)

        # 1. Setting a child module slot to None is refused
        m1 = SeqModel()
        b1 = load_diff.record_construction(m1)
        m1.opt = None
        with self.assertRaisesRegex(SnapshotError, "set to None"):
            load_diff.export(model=m1, constructed=b1, spec=SPEC)

        # 2. Reordering existing child keys in nn.Sequential is refused
        m2 = SeqModel()
        b2 = load_diff.record_construction(m2)
        items = list(m2.seq._modules.items())
        m2.seq._modules.clear()
        for k, v in reversed(items):
            m2.seq._modules[k] = v
        with self.assertRaisesRegex(SnapshotError, "reordered child modules"):
            load_diff.export(model=m2, constructed=b2, spec=SPEC)

    def test_check_install_handles_shared_list_removed_reg_removed_mod_and_forged_reg(
        self,
    ):
        class FlexModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(2), requires_grad=False)
                self.register_parameter("bias", None)
                self.drop = nn.Linear(2, 2, bias=False)
                self.cache = None

        owner = FlexModel()
        built = load_diff.record_construction(owner)
        shared = [1, 2]
        owner.cache = [shared, shared]
        del owner._parameters["bias"]
        owner.bias = 42
        del owner._modules["drop"]
        owner.drop = "gone"
        storages, payload = load_diff.export(model=owner, constructed=built, spec=SPEC)
        snap = snapshot(storages, payload)
        with torch.device("meta"):
            skel = FlexModel()
        load_diff.check_install(skeleton=skel, manifest=snap, spec=SPEC)
        load_diff.install(
            skeleton=skel, manifest=snap, storages=copies_of(storages), spec=SPEC
        )
        self.assertIs(skel.cache[0], skel.cache[1])
        self.assertEqual(skel.bias, 42)
        self.assertEqual(skel.drop, "gone")

        # Forged reserved Registration name rejected by decode_manifest
        from sglang.srt.weight_cache.load_diff.format import Registration

        m_forged = decode_manifest(payload)
        m_forged.registered[0].entries.append(
            Registration("_forward_hooks", "b", None, True)
        )
        with self.assertRaisesRegex(SnapshotError, "_forward_hooks"):
            decode_manifest(encode_manifest(m_forged))

        # Unknown ["module", "nonexistent"] rejected in check_install
        m_bad_mod = decode_manifest(payload)
        m_bad_mod.ops.append(["set", ["", [["a", "mref"]]], ["module", "nonexistent"]])
        with torch.device("meta"):
            skel2 = FlexModel()
        with self.assertRaisesRegex(SnapshotError, "unknown module"):
            load_diff.check_install(
                skeleton=skel2,
                manifest=snapshot(storages, encode_manifest(m_bad_mod)),
                spec=SPEC,
            )

    def test_preserves_plain_dict_and_buffer_registration_iteration_order(self):
        class OrderedModel(nn.Module):
            _process_local_fields = frozenset({"ws"})

            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(2), requires_grad=False)
                self.register_buffer("buf_a", torch.tensor([1.0]), persistent=False)
                self.register_buffer("buf_b", torch.tensor([2.0]), persistent=True)
                self.plain = {"a": 1, "b": 2}
                self.mixed = {}
                self.scratch_map = {}
                self.ws = torch.zeros(4, dtype=torch.uint8)

        owner = OrderedModel()
        built = load_diff.record_construction(owner)
        # 1. Reorder plain dict via pop/re-insert
        owner.plain["a"] = owner.plain.pop("a")
        # 2. Mixed scalar-then-tensor append on plain dict
        owner.mixed["scalar"] = 7
        owner.mixed["tensor"] = owner.w.detach()
        # 3. Normal scratch-only dict append still succeeds without fill
        owner.scratch_map["ws"] = owner.ws
        # 4. Delete and re-register non-persistent buffer at the end
        del owner._buffers["buf_a"]
        owner.register_buffer("buf_a", torch.tensor([3.0]), persistent=False)

        storages, payload = load_diff.export(model=owner, constructed=built, spec=SPEC)
        snap = snapshot(storages, payload)
        with torch.device("meta"):
            skel = OrderedModel()
        load_diff.check_install(skeleton=skel, manifest=snap, spec=SPEC)
        load_diff.install(
            skeleton=skel, manifest=snap, storages=copies_of(storages), spec=SPEC
        )
        self.assertEqual(list(skel.plain.keys()), ["b", "a"])
        self.assertEqual(list(skel.mixed.keys()), ["scalar", "tensor"])
        self.assertEqual(list(skel._buffers.keys()), ["buf_b", "buf_a"])
        self.assertIn("buf_a", skel._non_persistent_buffers_set)
        self.assertNotIn("buf_b", skel._non_persistent_buffers_set)
        self.assertIs(skel.scratch_map["ws"], skel.ws)

        # 5. Reordering a plain dict that holds a process-local tensor fails closed
        bad = OrderedModel()
        bad.scratch_map = {"a": 1, "ws": bad.ws}
        bad_built = load_diff.record_construction(bad)
        bad.scratch_map["a"] = bad.scratch_map.pop("a")
        with self.assertRaises(SnapshotError):
            load_diff.export(model=bad, constructed=bad_built, spec=SPEC)


_NT_HOME = "sglang._test_rebuildable_namedtuple"
_nt_home = types.ModuleType(_NT_HOME)
_nt_listed = set()


def _nt_sglang_class(cls):
    cls.__module__ = _NT_HOME
    setattr(_nt_home, cls.__qualname__, cls)
    return cls


def _nt_rebuildable(cls):
    _nt_listed.add((_NT_HOME, cls.__qualname__))
    return _nt_sglang_class(cls)


@_nt_sglang_class
class _NtCfg(NamedTuple):
    mult: int
    eps: float


@_nt_rebuildable
class _NtHc(NamedTuple):
    """Like DeepSeek-V4.1's HcSubLayer: refers to the layer's parameters."""

    cfg: _NtCfg
    fn: torch.Tensor
    norm: nn.Module
    parts: Optional[Any] = None


@_nt_rebuildable
class _NtDictSubclass(_NtHc):
    """A NamedTuple subclass that forgot ``__slots__ = ()`` and has ``__dict__``."""


class _NtForeign(NamedTuple):
    x: int


class _NtLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fn = nn.Parameter(torch.zeros(2, 4), requires_grad=False)
        self.norm = nn.LayerNorm(4)
        self.cfg = _NtCfg(2, 1e-6)
        self.hc = _NtHc(self.cfg, self.fn, self.norm)
        self.hc_again = None

    def forward(self, x):
        hi, lo = self.hc.parts
        return (self.hc.norm(x) @ (hi + lo).t()).sum() * self.hc.cfg.mult


class _NtToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_NtLayer(), _NtLayer()])

    def forward(self, x):
        return sum(layer(x) for layer in self.layers)


class TestRebuildableNamedTuple(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        imported = mock.patch.dict(sys.modules, {_NT_HOME: _nt_home})
        imported.start()
        cls.addClassCleanup(imported.stop)
        added = _nt_listed - REBUILDABLE_CLASSES
        REBUILDABLE_CLASSES.update(added)
        cls.addClassCleanup(REBUILDABLE_CLASSES.difference_update, added)

    @staticmethod
    def _export(change=None):
        owner = _NtToy()
        constructed = load_diff.record_construction(owner)
        torch.manual_seed(0)
        for layer in owner.layers:
            with torch.no_grad():
                layer.fn.copy_(torch.randn(2, 4))
            hi = layer.fn.data.bfloat16().float()
            layer.hc = _NtHc(layer.cfg, layer.fn, layer.norm, (hi, layer.fn.data - hi))
            layer.hc_again = layer.hc
        if change is not None:
            change(owner.layers[0])
        return owner, export_of(owner, constructed)

    @staticmethod
    def _skeleton():
        with torch.device("meta"):
            return _NtToy()

    def _owner_refused(self, change):
        with self.assertRaises(SnapshotError) as caught:
            self._export(change)
        return "\n".join(caught.exception.problems)

    def _reader_refused(self, edit, *, same_message=True):
        _, out = self._export()
        m = copy.deepcopy(out.manifest)
        edit(m)
        raw = encode_manifest(m)
        snap = snapshot(out.storages, raw)
        with self.assertRaises(SnapshotError) as caught:
            load_diff.install(
                skeleton=self._skeleton(),
                manifest=snap,
                storages=copies_of(out.storages),
                spec=SPEC,
            )
        with self.assertRaises(SnapshotError) as dry:
            load_diff.check_install(skeleton=self._skeleton(), manifest=snap, spec=SPEC)
        if same_message:
            self.assertEqual(dry.exception.problems, caught.exception.problems)
        return "\n".join(dry.exception.problems)

    def test_dry_run_and_round_trip_match_owner(self):
        owner, out = self._export()
        skel = self._skeleton()
        load_diff.check_install(
            skeleton=skel,
            manifest=snapshot(out.storages, encode_manifest(out.manifest)),
            spec=SPEC,
        )
        self.assertIsNone(skel.layers[0].hc.parts)
        self.assertIsNone(skel.layers[0].hc_again)
        self.assertTrue(all(p.is_meta for p in skel.parameters()))

        install(skel, out.manifest, out.storages)
        x = torch.randn(5, 4)
        self.assertTrue(torch.equal(skel(x), owner(x)))
        for layer, theirs in zip(skel.layers, owner.layers):
            hc = layer.hc
            self.assertIs(type(hc), _NtHc)
            self.assertIs(layer.hc_again, hc)
            self.assertIs(hc.cfg, layer.cfg)
            self.assertIs(hc.fn, layer.fn)
            self.assertIs(hc.norm, layer.norm)
            self.assertIs(type(hc.parts), tuple)
            for mine, other in zip(hc.parts, theirs.hc.parts):
                self.assertTrue(torch.equal(mine, other))

    def test_kept_namedtuple_referenced_from_another_place(self):
        _, out = self._export(lambda layer: setattr(layer, "cfg_alias", layer.cfg))
        skel = self._skeleton()
        install(skel, out.manifest, out.storages)
        self.assertIs(skel.layers[0].cfg_alias, skel.layers[0].cfg)

    def test_rebuilt_namedtuple_and_fresh_list_inside_aliased_container(self):
        class AliasedNested(nn.Module):
            def __init__(self):
                super().__init__()
                self.fn = nn.Parameter(torch.zeros(2, 4), requires_grad=False)
                self.norm = nn.LayerNorm(4)
                self.cfg = _NtCfg(2, 1e-6)
                self.alias = None
                self.cache = [None, None]
                self.extra = None

        owner = AliasedNested()
        built = load_diff.record_construction(owner)
        with torch.no_grad():
            owner.fn.copy_(torch.ones(2, 4))
        rebuilt = _NtHc(owner.cfg, owner.fn, owner.norm, (owner.fn.data,))
        owner.cache[0] = rebuilt
        owner.cache[1] = [rebuilt]
        owner.alias = owner.cache
        owner.extra = rebuilt
        out = export_of(owner, built)

        with torch.device("meta"):
            skel = AliasedNested()
        install(skel, out.manifest, out.storages)
        self.assertIs(skel.alias, skel.cache)
        self.assertIs(type(skel.cache[0]), _NtHc)
        self.assertIs(skel.cache[0].norm, skel.norm)
        self.assertIs(skel.cache[0].fn, skel.fn)
        self.assertIsInstance(skel.cache[1], list)
        self.assertIs(skel.cache[1][0], skel.cache[0])
        self.assertIs(skel.extra, skel.cache[0])

    def test_zero_byte_and_grouped_scratch_same_as(self):
        class ScratchDict(nn.Module):
            _process_local_fields = frozenset({"ws", "ws2", "empty", "empty2"})

            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(2), requires_grad=False)
                self.ws = torch.zeros(4, dtype=torch.uint8)
                self.ws2 = None
                self.empty = torch.zeros(0, dtype=torch.uint8)
                self.empty2 = None
                self.items = {}

        # Out-of-order grouped scratch forces _refill() and fails closed.
        bad = ScratchDict()
        bad_built = load_diff.record_construction(bad)
        bad.ws2 = bad.ws.detach()
        bad.empty2 = bad.empty.detach()
        bad.items["second"] = bad.ws2
        bad.items["first"] = bad.ws
        with self.assertRaisesRegex(SnapshotError, "outside the snapshot"):
            load_diff.export(model=bad, constructed=bad_built, spec=SPEC)

        # In-order grouped scratch + zero-byte shared scratch round-trip cleanly.
        good = ScratchDict()
        good_built = load_diff.record_construction(good)
        good.ws2 = good.ws.detach()
        good.empty2 = good.empty.detach()
        good.items["first"] = good.ws
        good.items["second"] = good.ws2
        out = export_of(good, good_built)
        with torch.device("meta"):
            skel = ScratchDict()
        install(skel, out.manifest, out.storages)
        self.assertEqual(list(skel.items.keys()), ["first", "second"])
        self.assertIs(skel.items["first"], skel.ws)
        self.assertIs(skel.items["second"], skel.ws2)
        self.assertIsNot(skel.ws, skel.ws2)
        self.assertEqual(
            skel.ws.untyped_storage().data_ptr(), skel.ws2.untyped_storage().data_ptr()
        )
        self.assertIsNot(skel.empty, skel.empty2)
        self.assertEqual(
            skel.empty.untyped_storage()._cdata, skel.empty2.untyped_storage()._cdata
        )

    def test_owner_refuses_unlisted_foreign_nondata_dict_and_cycle_namedtuples(self):
        self.assertIn(
            "layers.0.hc: loading left a",
            self._owner_refused(
                lambda layer: setattr(
                    layer, "hc", layer.hc._replace(cfg=_NtCfg(3, 1.0))
                )
            ),
        )
        self.assertIn(
            "_NtForeign",
            self._owner_refused(lambda layer: setattr(layer, "hc", _NtForeign(1))),
        )
        self.assertIn(
            "layers.0.hc: loading left a",
            self._owner_refused(
                lambda layer: setattr(layer, "hc", layer.hc._replace(parts=len))
            ),
        )

        def set_dict_nt(layer):
            bad = _NtDictSubclass(layer.cfg, layer.fn, layer.norm, None)
            bad.extra = 1
            layer.hc = bad

        self.assertIn("with __dict__", self._owner_refused(set_dict_nt))

        def make_cycle(layer):
            box = []
            hc = _NtHc(layer.cfg, layer.fn, layer.norm, box)
            box.append(hc)
            layer.hc = hc

        self.assertIn("holds itself", self._owner_refused(make_cycle))

        # A mutation outside the tuple items must be caught even without an
        # alias that would force the encoder to visit the tuple again.
        class StatefulTupleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fn = nn.Parameter(torch.zeros(2, 4), requires_grad=False)
                self.norm = nn.LayerNorm(4)
                self.cfg = _NtCfg(2, 1e-6)
                self.record = _NtDictSubclass(self.cfg, self.fn, self.norm, None)
                self.record.extra = 1
                self.alias = None

        st = StatefulTupleModel()
        st_built = load_diff.record_construction(st)
        st.record.extra = 2
        with self.assertRaisesRegex(SnapshotError, "with __dict__"):
            load_diff.export(model=st, constructed=st_built, spec=SPEC)
        st.alias = st.record
        with self.assertRaisesRegex(SnapshotError, "with __dict__"):
            load_diff.export(model=st, constructed=st_built, spec=SPEC)

        # Unlisted NamedTuple inside an aliased container is refused (not dropped).
        class AliasedUnlisted(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(2), requires_grad=False)
                self.alias = None
                self.cache = [None]

        au = AliasedUnlisted()
        au_built = load_diff.record_construction(au)
        au.cache[0] = _NtCfg(2, 1e-6)
        au.alias = au.cache
        with self.assertRaisesRegex(SnapshotError, "_NtCfg"):
            load_diff.export(model=au, constructed=au_built, spec=SPEC)

    def test_reader_refuses_bad_namedtuple_and_invalid_same_as(self):
        # Even an allowlisted class must store all its state in tuple items.
        def stateful_class(m):
            op = next(op for op in m.ops if op[0] == "set" and op[2][0] == "ntuple")
            op[2][2] = "_NtDictSubclass"

        self.assertIn("with __dict__", self._reader_refused(stateful_class))
        self.assertIn(
            "is not a class a reader makes again",
            self._reader_refused(
                lambda m: m.ops.append(
                    ["set", ["", [["a", "x"]]], ["ntuple", "builtins", "tuple", []]]
                )
            ),
        )
        REBUILDABLE_CLASSES.add((_NT_HOME, "Missing"))
        try:
            self.assertIn(
                "Missing does not exist here",
                self._reader_refused(
                    lambda m: m.ops.append(
                        ["set", ["", [["a", "x"]]], ["ntuple", _NT_HOME, "Missing", []]]
                    )
                ),
            )
        finally:
            REBUILDABLE_CLASSES.discard((_NT_HOME, "Missing"))

        self.assertIn(
            "wrong field count",
            self._reader_refused(
                lambda m: m.ops.append(
                    ["set", ["", [["a", "x"]]], ["ntuple", _NT_HOME, "_NtHc", [1, 2]]]
                )
            ),
        )
        self.assertIn(
            "forbidden reference source",
            self._reader_refused(
                lambda m: m.ops.append(
                    [
                        "set",
                        ["", [["a", "x"]]],
                        [
                            "ntuple",
                            _NT_HOME,
                            "_NtHc",
                            [
                                ["ref", ["layers.0", [["a", "_parameters"]]]],
                                1,
                                2,
                                None,
                            ],
                        ],
                    ]
                )
            ),
        )
        self.assertIn(
            "unknown module",
            self._reader_refused(
                lambda m: m.ops.append(
                    [
                        "set",
                        ["", [["a", "x"]]],
                        [
                            "ntuple",
                            _NT_HOME,
                            "_NtHc",
                            [1, 2, ["module", "no.such.mod"], None],
                        ],
                    ]
                ),
                same_message=False,
            ),
        )
        self.assertIn(
            "same_as",
            self._reader_refused(
                lambda m: m.local.extend(
                    [
                        Local("float32", [2], "cpu", [["", [["a", "l0"]]]], None),
                        Local("float32", [2], "cpu", [["", [["a", "l1"]]]], 0),
                        Local("float32", [2], "cpu", [["", [["a", "l2"]]]], 1),
                    ]
                )
            ),
        )
        self.assertIn(
            "same_as",
            self._reader_refused(
                lambda m: m.local.extend(
                    [
                        Local("float32", [2], "cpu", [["", [["a", "l0"]]]], None),
                        Local("float32", [4], "cpu", [["", [["a", "l1"]]]], 0),
                    ]
                )
            ),
        )


_AM_HOME = "sglang._test_added_modules"
_am_home = types.ModuleType(_AM_HOME)
_am_listed = set()


def _am_sglang_class(cls):
    cls.__module__ = _AM_HOME
    setattr(_am_home, cls.__qualname__, cls)
    return cls


def _am_rebuildable(cls):
    _am_listed.add((_AM_HOME, cls.__qualname__))
    return _am_sglang_class(cls)


class _AmMethod:
    """Like a quant method: built with its layer, moved unchanged into a fused module."""

    def __init__(self):
        self.kernel = nn.functional.linear
        self.use_mxfp8 = False


@_am_rebuildable
class _AmFused(nn.Module):
    """Like MiniMax-M3's fused projection."""

    made = 0

    def __init__(self, method, weight, widths):
        super().__init__()
        type(self).made += 1
        self._qm = method
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight.format_ue8m0 = True
        self.widths = widths

    def forward(self, x):
        return self._qm.kernel(x, self.weight)


@_am_rebuildable
class _AmOp(nn.Module):
    """Like Muse-Spark's finalize op."""

    def __init__(self, topk, eps):
        super().__init__()
        self.topk, self.eps = topk, eps
        self._forward_method = None


@_am_sglang_class
class _AmUnlisted(nn.Module):
    pass


class _AmLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4, 2, bias=False)
        self.idx = nn.Linear(4, 3, bias=False)
        self.q.quant_method, self.idx.quant_method = _AmMethod(), _AmMethod()
        self._fused = None
        self._op = None
        self.norm = nn.LayerNorm(4)

    def forward(self, x):
        return self._fused(self.norm(x)).sum() * self._op.topk


class _AmToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_AmLayer(), _AmLayer()])

    def forward(self, x):
        return sum(layer(x) for layer in self.layers)


class TestAddedModulesAndMovedObjects(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        imported = mock.patch.dict(sys.modules, {_AM_HOME: _am_home})
        imported.start()
        cls.addClassCleanup(imported.stop)
        added = _am_listed - REBUILDABLE_CLASSES
        REBUILDABLE_CLASSES.update(added)
        cls.addClassCleanup(REBUILDABLE_CLASSES.difference_update, added)

    @staticmethod
    def _export(change=None, prepare=None):
        owner = _AmToy()
        if prepare is not None:
            prepare(owner.layers[0])
        constructed = load_diff.record_construction(owner)
        torch.manual_seed(0)
        for layer in owner.layers:
            with torch.no_grad():
                layer.q.weight.copy_(torch.randn(2, 4))
                layer.idx.weight.copy_(torch.randn(3, 4))
            weight = torch.cat(
                [layer.q.weight.data, layer.idx.weight.data]
            ).contiguous()
            fused = _AmFused(layer.q.quant_method, weight, [2, 3])
            layer.add_module("fused", fused)
            layer._fused = fused
            for linear in (layer.q, layer.idx):
                linear.quant_method = None
                linear.weight.data = torch.empty(0)
            layer._op = _AmOp(topk=2, eps=1e-6).eval()
        if change is not None:
            change(owner.layers[0])
        return owner, export_of(owner, constructed)

    @staticmethod
    def _skeleton():
        with torch.device("meta"):
            return _AmToy()

    def _owner_refused(self, change, prepare=None):
        with self.assertRaises(SnapshotError) as caught:
            self._export(change, prepare)
        return "\n".join(caught.exception.problems)

    def _reader_refused(self, edit):
        _, out = self._export()
        m = copy.deepcopy(out.manifest)
        edit(m)
        snap = snapshot(out.storages, encode_manifest(m))
        with self.assertRaises(SnapshotError) as caught:
            load_diff.install(
                skeleton=self._skeleton(),
                manifest=snap,
                storages=copies_of(out.storages),
                spec=SPEC,
            )
        with self.assertRaises(SnapshotError) as dry:
            load_diff.check_install(skeleton=self._skeleton(), manifest=snap, spec=SPEC)
        self.assertEqual(dry.exception.problems, caught.exception.problems)
        return "\n".join(caught.exception.problems)

    def test_dry_run_and_round_trip_without_running_constructors(self):
        owner, out = self._export()
        self.assertEqual(
            [(new.names, new.qualname) for new in out.manifest.new_modules[:2]],
            [
                (["layers.0.fused", "layers.0._fused"], "_AmFused"),
                (["layers.0._op"], "_AmOp"),
            ],
        )
        self.assertEqual(
            out.manifest.built,
            [[f"layers.{i}.q", [["a", "quant_method"]]] for i in range(2)],
        )

        skel = self._skeleton()
        methods = [layer.q.quant_method for layer in skel.layers]
        made = _AmFused.made
        load_diff.check_install(
            skeleton=skel,
            manifest=snapshot(out.storages, encode_manifest(out.manifest)),
            spec=SPEC,
        )
        self.assertEqual(_AmFused.made, made)
        self.assertEqual(
            [name for name, _ in skel.layers[0].named_children()], ["q", "idx", "norm"]
        )
        self.assertIsNone(skel.layers[0]._fused)
        self.assertIsNotNone(skel.layers[0].q.quant_method)
        self.assertTrue(all(p.is_meta for p in skel.parameters()))

        install(skel, out.manifest, out.storages)
        self.assertEqual(_AmFused.made, made)
        x = torch.randn(5, 4)
        self.assertTrue(torch.equal(skel(x), owner(x)))
        for layer, method in zip(skel.layers, methods):
            self.assertIs(type(layer.fused), _AmFused)
            self.assertIs(layer._fused, layer.fused)
            self.assertNotIn("_fused", vars(layer))
            self.assertNotIn("_op", vars(layer))
            self.assertIs(layer.fused._qm, method)
            self.assertIsNone(layer.q.quant_method)
            self.assertEqual(layer.q.weight.numel(), 0)
            self.assertIs(layer.fused.weight.format_ue8m0, True)
            self.assertEqual(layer.fused.widths, [2, 3])
            self.assertIs(layer.fused.training, True)
            self.assertIs(layer._op.training, False)
            self.assertEqual(
                (type(layer._op), layer._op.topk, layer._op.eps), (_AmOp, 2, 1e-6)
            )

    def test_owner_refuses_bad_added_modules_and_changed_moved_objects(self):
        self.assertIn(
            "layers.0.extra: a Linear module that loading added",
            self._owner_refused(lambda layer: setattr(layer, "extra", nn.Linear(2, 2))),
        )
        self.assertIn(
            "layers.0.extra: a _AmUnlisted module that loading added",
            self._owner_refused(lambda layer: setattr(layer, "extra", _AmUnlisted())),
        )
        self.assertIn(
            "layers.0.norm: a LayerNorm module that loading replaced",
            self._owner_refused(lambda layer: setattr(layer, "norm", nn.LayerNorm(4))),
        )
        self.assertIn(
            "put under another name",
            self._owner_refused(lambda layer: setattr(layer, "alias", layer.norm)),
        )
        self.assertIn(
            "layers.0.fused: loading added, removed or reordered hooks",
            self._owner_refused(
                lambda layer: layer.fused.register_forward_hook(lambda *a: None)
            ),
        )
        self.assertIn(
            "layers.0: loading added modules among its children",
            self._owner_refused(lambda layer: layer.add_module("again", layer.fused)),
        )
        self.assertIn(
            "empty child slot",
            self._owner_refused(
                lambda layer: layer.fused.register_module("post", None)
            ),
        )
        self.assertIn(
            "put under",
            self._owner_refused(
                lambda layer: setattr(layer, "later", layer.pending.pop()),
                lambda layer: setattr(layer, "pending", [_AmOp(topk=1, eps=0.0)]),
            ),
        )
        self.assertIn(
            "changed it",
            self._owner_refused(
                lambda layer: setattr(layer.fused._qm, "use_mxfp8", True)
            ),
        )

        # Moved object with changed partial keyword or defaultdict factory
        def prep_call(layer):
            layer.q.quant_method.scale = partial(torch.mul, other=2)
            layer.q.quant_method.cache = defaultdict(int)

        self.assertIn(
            "changed it",
            self._owner_refused(
                lambda layer: layer.fused._qm.scale.keywords.__setitem__("other", 5),
                prep_call,
            ),
        )
        self.assertIn(
            "changed it",
            self._owner_refused(
                lambda layer: setattr(layer.fused._qm.cache, "default_factory", list),
                prep_call,
            ),
        )
        # Moved object's internal list leaked outside
        self.assertIn(
            "layers.0.sizes: loading put here what the moved object",
            self._owner_refused(
                lambda layer: setattr(layer, "sizes", layer.fused._qm.sizes),
                lambda layer: setattr(layer.q.quant_method, "sizes", [2]),
            ),
        )

        # Internal mutable-container aliasing change inside moved object
        class Holder:
            def __init__(self):
                self.left = [1, 2]
                self.right = [1, 2]

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(2), requires_grad=False)
                self.orig = Holder()
                self.moved = None

        owner = M()
        built = load_diff.record_construction(owner)
        owner.orig.right = owner.orig.left
        owner.moved = owner.orig
        owner.orig = None
        with self.assertRaisesRegex(SnapshotError, "changed it"):
            load_diff.export(model=owner, constructed=built, spec=SPEC)

    def test_reader_refuses_bad_new_modules_and_built_refs_and_replays_topo_aliases(
        self,
    ):
        REBUILDABLE_CLASSES.add((_AM_HOME, "Missing"))
        try:
            self.assertIn(
                "Missing does not exist here",
                self._reader_refused(
                    lambda m: m.new_modules.__setitem__(
                        0,
                        NewModule(
                            m.new_modules[0].names,
                            m.new_modules[0].module,
                            "Missing",
                            True,
                        ),
                    )
                ),
            )
        finally:
            REBUILDABLE_CLASSES.discard((_AM_HOME, "Missing"))

        self.assertIn(
            "is not a class a reader makes again",
            self._reader_refused(
                lambda m: m.new_modules.__setitem__(
                    0,
                    NewModule(
                        m.new_modules[0].names,
                        "torch.nn.modules.linear",
                        "Linear",
                        True,
                    ),
                )
            ),
        )
        self.assertIn(
            "layers.0.q.missing",
            self._reader_refused(
                lambda m: m.built.__setitem__(0, ["layers.0.q", [["a", "missing"]]])
            ),
        )
        self.assertIn(
            "ops",
            self._reader_refused(
                lambda m: m.ops.append(["set", ["", [["a", "x"]]], ["built", 99]])
            ),
        )
        self.assertIn(
            "collides with existing module",
            self._reader_refused(
                lambda m: m.new_modules.append(
                    NewModule(
                        ["layers.0"],
                        m.new_modules[0].module,
                        m.new_modules[0].qualname,
                        True,
                    )
                )
            ),
        )
        self.assertIn(
            "cyclic alias",
            self._reader_refused(
                lambda m: m.new_modules.append(
                    NewModule(
                        ["added", "added.loop"],
                        m.new_modules[0].module,
                        m.new_modules[0].qualname,
                        True,
                    )
                )
            ),
        )
        self.assertIn(
            "cyclic added module graph",
            self._reader_refused(
                lambda m: m.new_modules.extend(
                    [
                        NewModule(
                            ["a_cyc", "b_cyc.child"],
                            m.new_modules[0].module,
                            m.new_modules[0].qualname,
                            True,
                        ),
                        NewModule(
                            ["b_cyc", "a_cyc.child"],
                            m.new_modules[0].module,
                            m.new_modules[0].qualname,
                            True,
                        ),
                    ]
                )
            ),
        )

        # Built path resolving to None is refused
        _, out = self._export()
        m_none = copy.deepcopy(out.manifest)
        m_none.built.append(["", [["a", "none_slot"]]])
        r_none = self._skeleton()
        r_none.none_slot = None
        with self.assertRaisesRegex(SnapshotError, "not a construction-time object"):
            load_diff.check_install(
                skeleton=r_none,
                manifest=snapshot(out.storages, encode_manifest(m_none)),
                spec=SPEC,
            )

        # Valid forward-parent alias replays cleanly via two-phase topological attachment
        m_topo = copy.deepcopy(out.manifest)
        mc = m_topo.new_modules[0]
        m_topo.new_modules.extend(
            [
                NewModule(["a_mod", "b_mod.shared"], mc.module, mc.qualname, True),
                NewModule(["b_mod"], mc.module, mc.qualname, True),
            ]
        )
        m_topo.registered.extend([Registry("a_mod", []), Registry("b_mod", [])])
        r_topo = self._skeleton()
        snap_topo = snapshot(out.storages, encode_manifest(m_topo))
        load_diff.check_install(skeleton=r_topo, manifest=snap_topo, spec=SPEC)
        load_diff.install(
            skeleton=r_topo,
            manifest=snap_topo,
            storages=copies_of(out.storages),
            spec=SPEC,
        )
        self.assertIs(r_topo.a_mod, r_topo.b_mod.shared)


if __name__ == "__main__":
    unittest.main()
