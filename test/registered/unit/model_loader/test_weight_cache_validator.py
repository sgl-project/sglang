"""CPU snapshot roundtrip with an owner that exits before the reader starts."""

import subprocess
import sys
import tempfile
import types
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest import mock

import msgspec
import torch
from torch import nn

from sglang.srt.weight_cache import load_diff, validator
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SPEC = types.SimpleNamespace(role="draft")


def _model():
    model = nn.Module()
    model.embed = nn.Embedding(4, 4)
    model.head = nn.Linear(4, 4, bias=False)
    model.view = None
    return model


def _owner(folder):
    model = _model()
    constructed = load_diff.record_construction(model)
    model.embed.weight.detach().fill_(1)
    model.head.weight = model.embed.weight
    model.view = model.embed.weight.detach()[:2]
    model.eval()
    attestation = validator.attest(model=model, spec=SPEC)
    storages, payload = load_diff.export(
        model=model, constructed=constructed, spec=SPEC
    )
    manifest = SnapshotManifest(
        version="test",
        spec_digest="test",
        source={},
        load_diff=payload,
        attestation=attestation,
        storages={
            name: StorageMeta(nbytes=data.numel(), device="cpu")
            for name, data in storages.items()
        },
    )
    (folder / "manifest").write_bytes(msgspec.msgpack.encode(manifest))
    for name, data in storages.items():
        (folder / name).write_bytes(data.numpy().tobytes())


class TestValidatorRoundtrip(CustomTestCase):
    def test_tied_weight_and_view(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, "-B", __file__, "--owner", folder],
                check=True,
                timeout=120,
            )
            path = Path(folder)
            manifest = msgspec.msgpack.decode(
                (path / "manifest").read_bytes(), type=SnapshotManifest
            )
            validator.check_format(attestation=manifest.attestation)
            with torch.device("meta"):
                skeleton = _model()
            load_diff.check_install(skeleton=skeleton, manifest=manifest, spec=SPEC)
            storages = {
                name: torch.frombuffer(
                    bytearray((path / name).read_bytes()), dtype=torch.uint8
                )
                for name in manifest.storages
            }

        model = load_diff.install(
            skeleton=skeleton, manifest=manifest, storages=storages, spec=SPEC
        ).eval()

        def validate():
            validator.validate(
                model=model,
                storages=storages,
                attestation=manifest.attestation,
                spec=SPEC,
            )

        weight = model.embed.weight
        self.assertIs(model.head.weight, weight)
        self.assertEqual(model.view.data_ptr(), weight.data_ptr())
        validate()

        # Keep the values identical while breaking each alias invariant in turn.
        model.head.weight = nn.Parameter(weight.detach())
        with self.assertRaises(validator.ValidationError):
            validate()
        model.head.weight = weight
        model.view = weight.detach()[1:3]
        with self.assertRaises(validator.ValidationError):
            validate()


class _Scratch(nn.Module):
    _process_local_fields = {"workspace"}

    def __init__(self, data):
        super().__init__()
        self.workspace = data
        self.other = [data]


class TestFinalState(CustomTestCase):
    def check(self, owner, reader, *, storages=None):
        attestation = validator.attest(model=owner, spec=SPEC)
        validator.validate(
            model=reader, spec=SPEC, storages=storages or {}, attestation=attestation
        )

    def test_format_and_length(self):
        data = validator.attest(model=nn.Module(), spec=SPEC)
        self.assertEqual(len(data), 100)
        for invalid in (b"", data[:-1], data + b"x", b"SGV\\xff" + data[4:]):
            with self.assertRaises(validator.ValidationError):
                validator.check_format(attestation=invalid)

    def test_constructor_only_flag(self):
        def build():
            m = nn.Module()
            m.flag = torch.empty(0).device.type != "meta"
            return m

        with torch.device("meta"):
            reader = build()
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(build(), reader)

    def test_fields_references_and_cycles(self):
        def build():
            m = nn.Module()
            m.scale = nn.Parameter(torch.ones(1))
            m.scale.format_ue8m0 = True
            m.config = types.SimpleNamespace(flags={"enabled": True})
            m.refs = [m.config.flags, m]
            return m

        a, b = build(), build()
        self.check(a, b)
        b.refs[0] = b.config.flags.copy()
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)
        b = build()
        del b.scale.format_ue8m0
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)

    def test_bound_loader_tracks_receiver(self):
        a, b = _model(), _model()
        b.load_state_dict(a.state_dict())
        a.head.weight.loader = a.head.forward
        b.head.weight.loader = b.head.forward
        self.check(a, b)
        b.head.weight.loader = b.embed.forward
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)

    def test_non_persistent_buffer_and_whole_storage(self):
        m = nn.Module()
        data = torch.zeros(8, dtype=torch.uint8)
        m.register_buffer("table", data[:2], persistent=False)
        expected = validator.attest(model=m, spec=SPEC)
        data[7] = 1
        with self.assertRaisesRegex(validator.ValidationError, "storage bytes"):
            validator.validate(model=m, spec=SPEC, storages={}, attestation=expected)
        data.resize_(16)  # Validation must leave the host storage resizable.

    def test_equal_bytes_wrong_storage_or_stride(self):
        def make():
            m = nn.Module()
            m.a = torch.ones(4, 4)
            m.b = torch.ones_like(m.a)
            m.view = m.a[:2]
            return m

        a, b = make(), make()
        for view in (b.a.T[:2], b.b[:2], b.a.clone()[:2]):
            b.view = view
            with self.assertRaisesRegex(validator.ValidationError, "tensor layout"):
                self.check(a, b)

    def test_contained_wrapper_is_an_offset_view(self):
        raw = bytearray(32)
        a, b = nn.Module(), nn.Module()
        a.base = torch.frombuffer(raw, dtype=torch.float32)
        a.view = torch.frombuffer(raw, dtype=torch.float32, offset=4, count=2)
        b.base = a.base.clone()
        b.view = b.base[1:3]
        self.check(a, b)
        b.view = b.base[2:4]
        with self.assertRaisesRegex(validator.ValidationError, "tensor layout"):
            self.check(a, b)
        a.base = torch.frombuffer(raw, dtype=torch.float32, count=2)
        with self.assertRaisesRegex(validator.ValidationError, "crossing"):
            validator.attest(model=a, spec=SPEC)

    def test_empty_storages_keep_identity(self):
        a, b = nn.Module(), nn.Module()
        for m in (a, b):
            m.a = torch.empty(0)
            m.b = m.a.detach()
        self.check(a, b)
        b.b = b.a.clone()
        with self.assertRaisesRegex(validator.ValidationError, "tensor layout"):
            self.check(a, b)

    def test_scratch_is_private_and_starts_zero(self):
        owner = _Scratch(torch.ones(4))
        reader = _Scratch(torch.zeros(4))
        self.check(owner, reader)
        with self.assertRaisesRegex(validator.ValidationError, "overlaps fetched"):
            self.check(
                owner, reader, storages={"a": reader.workspace.view(torch.uint8)}
            )
        reader.workspace[0] = 1
        with self.assertRaisesRegex(validator.ValidationError, "not zero"):
            self.check(owner, reader)
        owner.weight = owner.workspace.detach()
        with self.assertRaisesRegex(validator.ValidationError, "scratch aliases"):
            validator.attest(model=owner, spec=SPEC)

    def test_target_checks_external_map_and_draft_skips_it(self):
        model = nn.Module()
        target = types.SimpleNamespace(role="target")
        metadata = types.SimpleNamespace(mapping=torch.tensor([0, 1]))
        with mock.patch.object(validator, "_expert_map", return_value=metadata) as get:
            self.check(model, model)
            get.assert_not_called()
            expected = validator.attest(model=model, spec=target)
            metadata.mapping = metadata.mapping.flip(0)
            with self.assertRaisesRegex(validator.ValidationError, "storage bytes"):
                validator.validate(
                    model=model, spec=target, storages={}, attestation=expected
                )

    def test_ordered_dict_cannot_hide_attributes(self):
        m = nn.Module()
        m.options = OrderedDict()
        m.options.flag = True
        with self.assertRaisesRegex(
            validator.ValidationError, "OrderedDict attributes"
        ):
            validator.attest(model=m, spec=SPEC)

    def test_registered_scratch_refused(self):
        m = _Scratch(torch.zeros(2))
        m.register_buffer("table", m.workspace)
        with self.assertRaisesRegex(validator.ValidationError, "Registered tensor"):
            validator.attest(model=m, spec=SPEC)

    def test_unsupported_state_refused(self):
        m = nn.Module()
        for value in (
            object(),
            torch.empty(1, device="meta"),
            lambda: None,
        ):
            m.unknown = value
            with self.assertRaisesRegex(validator.ValidationError, "model.unknown"):
                validator.attest(model=m, spec=SPEC)
        if hasattr(torch.Tensor, "has_names"):
            m.unknown = torch.zeros(2, names=("batch",))
            with self.assertRaisesRegex(validator.ValidationError, "model.unknown"):
                validator.attest(model=m, spec=SPEC)
        del m.unknown
        m.register_forward_hook(lambda *args: None, prepend=True)
        with self.assertRaisesRegex(validator.ValidationError, "active hooks"):
            validator.attest(model=m, spec=SPEC)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--owner"]:
        _owner(Path(sys.argv[2]))
    else:
        unittest.main()
