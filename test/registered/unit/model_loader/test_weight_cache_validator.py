"""CPU snapshot roundtrip with an owner that exits before the reader starts."""

import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from collections import OrderedDict
from pathlib import Path
from unittest import mock

import blake3
import msgspec
import torch
from torch import nn

from sglang.srt.weight_cache import load_diff, validator
from sglang.srt.weight_cache.load_diff.format import (
    decode_manifest,
    encode_manifest,
)
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SPEC = types.SimpleNamespace(role="draft", model_class="torch.nn.modules.module.Module")
QWEN3_SPEC = types.SimpleNamespace(
    role="draft", model_class="sglang.srt.models.qwen3.Qwen3ForCausalLM"
)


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
    storages, manifest = _export(model, constructed)
    (folder / "manifest").write_bytes(msgspec.msgpack.encode(manifest))
    for name, data in storages.items():
        (folder / name).write_bytes(data.numpy().tobytes())


def _export(model, constructed):
    reference = validator.observe(model=model, spec=SPEC)
    storages, payload = load_diff.export(
        model=model, constructed=constructed, spec=SPEC
    )
    reference.check_storages(storages)
    manifest = SnapshotManifest(
        version="test",
        spec_digest="test",
        source={},
        load_diff=payload,
        attestation=reference.attestation,
        storages={
            name: StorageMeta(nbytes=data.numel(), device="cpu")
            for name, data in storages.items()
        },
    )
    return storages, manifest


class TestValidatorRoundtrip(CustomTestCase):
    def test_shared_container_has_two_replay_paths_and_one_identity(self):
        owner = nn.Module()
        owner.left = owner.right = [torch.ones(2)]
        storages, manifest = _export(owner, load_diff.record_construction(owner))

        reader = nn.Module()
        reader.left = [torch.empty(2, device="meta")]
        reader.right = [torch.empty(2, device="meta")]
        load_diff.install(
            skeleton=reader, manifest=manifest, storages=storages, spec=SPEC
        )
        self.assertIs(reader.left[0], reader.right[0])

        # Both tensors were installed, but the constructor split their container.
        def validate():
            validator.validate(
                model=reader,
                storages=storages,
                attestation=manifest.attestation,
                spec=SPEC,
            )

        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            validate()
        reader.right = reader.left
        validate()

    def test_self_consistent_replay_can_disagree_with_owner(self):
        def build():
            m = nn.Module()
            m.register_buffer("table", torch.ones(4))
            m.register_buffer("second", torch.zeros(4))
            m.window = m.table[:2]
            m.scale = 1
            return m

        owner = build()
        constructed = load_diff.record_construction(owner)
        owner.scale = 2
        data, original = _export(owner, constructed)

        # Change replay alone. Each bad plan must pass load_diff's own checks
        # before we ask the independent validator about the original raw load.
        for fault in (
            None,
            "Python state",
            "tensor layout",
            "storage bytes",
            "swapped",
        ):
            with self.subTest(fault=fault):
                plan = decode_manifest(original.load_diff)
                storages = {name: t.clone() for name, t in data.items()}
                if fault == "Python state":
                    self.assertEqual(len(plan.ops), 1)
                    plan.ops.clear()
                elif fault == "tensor layout":
                    # Move the view one element. All visible values stay equal.
                    i = next(i for i, t in enumerate(plan.tensors) if t.shape == [2])
                    plan.tensors[i] = msgspec.structs.replace(
                        plan.tensors[i], offset=owner.table.element_size()
                    )
                elif fault == "storage bytes":
                    storages["0"][0] ^= 1
                elif fault == "swapped":
                    storages["0"], storages["1"] = storages["1"], storages["0"]
                manifest = msgspec.structs.replace(
                    original, load_diff=encode_manifest(plan)
                )
                with torch.device("meta"):
                    reader = build()
                load_diff.check_install(skeleton=reader, manifest=manifest, spec=SPEC)
                model = load_diff.install(
                    skeleton=reader, manifest=manifest, storages=storages, spec=SPEC
                )
                kwargs = dict(
                    model=model,
                    storages=storages,
                    attestation=original.attestation,
                    spec=SPEC,
                )
                if fault is None:
                    validator.validate(**kwargs)
                else:
                    expected = "storage bytes" if fault == "swapped" else fault
                    with self.assertRaisesRegex(
                        validator.ValidationError, f"^Snapshot mismatch in {expected}$"
                    ):
                        validator.validate(**kwargs)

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
    _process_local_fields = {"workspace", "other"}

    def __init__(self, data):
        super().__init__()
        self.workspace = data
        self.other = data


class TestFinalState(CustomTestCase):
    def check(self, owner, reader, *, storages=None):
        attestation = validator.attest(model=owner, spec=SPEC)
        validator.validate(
            model=reader, spec=SPEC, storages=storages or {}, attestation=attestation
        )

    def test_cpu_digest_is_blake3_of_the_bytes(self):
        data = torch.arange(100, dtype=torch.uint8)
        empty = torch.empty(0, dtype=torch.uint8)
        self.assertEqual(
            validator._hash_bytes([data, empty]),
            [blake3.blake3(bytes(range(100))).digest(), blake3.blake3(b"").digest()],
        )

    def test_write_back_requires_distinct_live_weight_ranges(self):
        model = nn.Module()
        model.weight = torch.ones(4, dtype=torch.uint8)
        self.check(model, model, storages={"0": model.weight})
        for extra in (model.weight, model.weight.clone(), model.weight[1:]):
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(
                    validator.ValidationError, "distinct live weight"
                ),
            ):
                self.check(model, model, storages={"0": model.weight, "1": extra})

    def test_format_and_length(self):
        data = validator.attest(model=nn.Module(), spec=SPEC)
        self.assertEqual(len(data), 100)
        for invalid in (
            b"",
            b"SGV\x01" + data[4:],
            b"SGV\x02" + data[4:],
            b"SGV\x03" + data[4:],
            b"SGV\x04" + data[4:],
            data[:-1],
            data + b"x",
            b"SGV\\xff" + data[4:],
        ):
            with self.assertRaises(validator.ValidationError):
                validator.check_format(attestation=invalid)

    @mock.patch.object(nn.Module, "named_modules", side_effect=AssertionError)
    def test_constructor_only_flag(self, named_modules):
        def build():
            m = nn.Module()
            m.child = nn.Module()
            m.child.flag = torch.empty(0).device.type != "meta"
            return m

        with torch.device("meta"):
            reader = build()
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(build(), reader)
        named_modules.assert_not_called()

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

    def test_inference_tensor_has_different_mutation_semantics(self):
        owner, reader = nn.Module(), nn.Module()
        with torch.inference_mode():
            owner.weight = torch.ones(1)
        reader.weight = torch.ones(1)
        with self.assertRaisesRegex(validator.ValidationError, "tensor layout"):
            self.check(owner, reader)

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

    def test_storage_order_follows_first_view(self):
        """A reader can relocate adjacent allocations and see a slice before its base."""

        def build(left, right):
            model = nn.Module()
            model.slice = torch.frombuffer(left, dtype=torch.uint8, offset=2, count=4)
            model.other = torch.frombuffer(right, dtype=torch.uint8)
            model.base = torch.frombuffer(left, dtype=torch.uint8)
            return model

        owner = memoryview(bytearray(range(16)))
        reader = memoryview(bytearray(owner[8:]) + bytearray(owner[:8]))
        self.check(build(owner[:8], owner[8:]), build(reader[8:], reader[:8]))

    def test_scratch_is_private_and_starts_zero(self):
        owner = _Scratch(torch.ones(4))
        reader = _Scratch(torch.zeros(4))
        self.check(owner, reader)
        with self.assertRaisesRegex(validator.ValidationError, "distinct live weight"):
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
        target = types.SimpleNamespace(role="target", model_class=SPEC.model_class)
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

    def test_empty_hook_table_keeps_its_aliases(self):
        owner, reader = nn.Module(), nn.Module()
        owner.table = owner._forward_hooks
        reader.table = reader._forward_hooks
        self.check(owner, reader)
        reader.table = OrderedDict()
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(owner, reader)

    def test_proxy_does_not_inherit_a_previous_targets_handler(self):
        """A config proxy must not let a tensor proxy bypass storage validation."""
        from transformers import PretrainedConfig

        config, weight = PretrainedConfig(), torch.ones(1)
        model = nn.Module()
        model.config = weakref.proxy(config)
        model.weight = weakref.proxy(weight)
        with self.assertRaisesRegex(validator.ValidationError, r"model\.weight"):
            validator.attest(model=model, spec=SPEC)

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

    def test_undeclared_scratch_alias_refused_in_either_order(self):
        for nested in (False, True):
            m = _Scratch(torch.full((1,), 7.0))
            m.scale = [m.workspace] if nested else m.workspace
            if nested:
                m.workspace = vars(m).pop("workspace")
                m.other = vars(m).pop("other")
            with self.assertRaisesRegex(validator.ValidationError, "aliases scratch"):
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


def _affine(scale, x, *, bias):
    return scale * x + bias


class _OrderedOps(nn.Module):
    def __init__(self):
        super().__init__()
        self.op_add = 1
        self.op_mul = 2

    def forward(self, x):
        for name, value in vars(self).items():
            if name == "op_add":
                x += value
            elif name == "op_mul":
                x *= value
        return x


class TestValidatorMembers(CustomTestCase):
    def check(self, owner, reader):
        expected = validator.attest(model=owner, spec=QWEN3_SPEC)
        validator.validate(
            model=reader, spec=QWEN3_SPEC, storages={}, attestation=expected
        )

    def test_qwen3_reader_keeps_its_local_config(self):
        """A valid hit can have a different serving limit and checkpoint path."""
        from transformers import Qwen3Config

        def build(path, limit):
            model = nn.Module()
            model.config = Qwen3Config()
            model.config._name_or_path = path
            model.config.context_len = limit
            # Qwen3 also keeps the same config on the backbone.
            model.backbone = nn.Module()
            model.backbone.config = model.config
            return model

        owner = build("/owner", 8192)
        reader = build("/reader", 4096)
        rope = reader.config.rope_parameters
        reader.config.rope_parameters = dict(reversed(rope.items()))
        fields = vars(reader.config)
        fields["hidden_size"] = fields.pop("hidden_size")
        self.check(owner, reader)
        self.assertEqual(reader.config.context_len, 4096)
        self.assertEqual(reader.config._name_or_path, "/reader")
        reader.config.rope_parameters["rope_theta"] *= 2
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(owner, reader)

        # The exception only applies to the HF config, even for the same key.
        reader = build("/reader", 4096)
        reader.context_len = 4096
        owner.context_len = 8192
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(owner, reader)

    def test_mapping_order_outside_hf_config(self):
        from transformers import Qwen3Config

        owner, reader = nn.Module(), nn.Module()
        owner.config = Qwen3Config()
        reader.config = Qwen3Config()
        owner.options = {"a": 1, "b": 2}
        reader.options = {"b": 2, "a": 1}
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(owner, reader)

    def test_amx_packing_options(self):
        """Untied CPU LM heads retain their packing method after loading."""
        from sglang.srt.layers.amx_utils import PackWeightMethod

        owner, reader = nn.Module(), nn.Module()
        for model in (owner, reader):
            model.quant_method = PackWeightMethod(weight_names=["weight"])
        self.check(owner, reader)
        # A model without a registered handler must still reject this helper.
        with self.assertRaisesRegex(validator.ValidationError, "model.quant_method"):
            validator.attest(model=owner, spec=SPEC)
        reader.quant_method.transpose_dims = [(0, 1)]
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(owner, reader)

    def test_unregistered_packing_helpers_refused(self):
        from sglang.srt.layers.amx_utils import PackWeightMethod

        class Derived(PackWeightMethod):
            pass

        spoof = type(
            "PackWeightMethod", (), {"__module__": PackWeightMethod.__module__}
        )
        model = nn.Module()
        for helper in (spoof(), Derived(weight_names=["weight"])):
            with self.subTest(helper=type(helper)):
                model.quant_method = helper
                with self.assertRaisesRegex(
                    validator.ValidationError, r"model\.quant_method"
                ):
                    validator.attest(model=model, spec=QWEN3_SPEC)

    def test_instance_field_order(self):
        owner, reader = _OrderedOps(), _OrderedOps()
        self.check(owner, reader)
        owner.op_add = vars(owner).pop("op_add")
        self.assertEqual(owner(1), 3)
        self.assertEqual(reader(1), 4)
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(owner, reader)

    def test_enum_members(self):
        from enum import Enum, IntEnum

        class Mode(Enum):
            FIRST = 1
            SECOND = 2

        class Level(IntEnum):
            LOW = 1
            HIGH = 2

        for value, changed in (
            (Mode.FIRST, Mode.SECOND),
            (Level.LOW, Level.HIGH),
            (Level.LOW, 1),
        ):
            with self.subTest(value=value, changed=changed):
                owner, reader = nn.Module(), nn.Module()
                owner.mode = reader.mode = value
                self.check(owner, reader)
                reader.mode = changed
                with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                    self.check(owner, reader)

    def test_range_members(self):
        owner, reader = nn.Module(), nn.Module()
        owner.layers = range(1, 8, 2)
        reader.layers = range(1, 8, 2)
        self.check(owner, reader)
        for changed in (range(0, 8, 2), range(1, 9, 2), range(1, 8, 3)):
            with self.subTest(changed=changed):
                reader.layers = changed
                with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                    self.check(owner, reader)

    def test_partial_arguments(self):
        from functools import partial

        owner, reader = nn.Module(), nn.Module()
        owner.transform = partial(_affine, 2, bias=1)
        reader.transform = partial(_affine, 2, bias=1)
        self.check(owner, reader)
        for scale, bias in ((3, 1), (2, 0)):
            with self.subTest(scale=scale, bias=bias):
                reader.transform = partial(_affine, scale, bias=bias)
                with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                    self.check(owner, reader)

    def test_activation_and_module_class(self):
        from functools import partial

        a, b = nn.Module(), nn.Module()
        for model in (a, b):
            model.activation = partial(torch.nn.functional.gelu, approximate="tanh")
            model.loader_class = nn.Linear
        self.check(a, b)
        b.loader_class = nn.Embedding
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)
        b.loader_class = nn.Linear
        b.activation.keywords["approximate"] = "none"
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)

    def test_closure_captured_scalar(self):
        scale = 2

        def transform(x):
            return scale * x

        model = nn.Module()
        model.transform = transform
        # SGLang uses closures in its stage plans. Capture their state without
        # evaluating the callable. Unknown dynamic functions still fail closed.
        with self.assertRaisesRegex(validator.ValidationError, "model.transform"):
            validator.attest(model=model, spec=SPEC)
        transform.__module__ = "sglang.srt.example"
        expected = validator.attest(model=model, spec=SPEC)
        validator.validate(model=model, spec=SPEC, storages={}, attestation=expected)
        scale = 3
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            validator.validate(
                model=model, spec=SPEC, storages={}, attestation=expected
            )

    def test_unknown_native_member_refused(self):
        from io import BytesIO

        model = nn.Module()
        # The stream contents are invisible to vars().
        model.stream = BytesIO(b"hidden state")
        with self.assertRaisesRegex(validator.ValidationError, "model.stream"):
            validator.attest(model=model, spec=SPEC)

    def test_struct_and_set_fields(self):
        from enum import Enum

        class Axis(Enum):
            TP = 1
            DP = 2

        class Layout(msgspec.Struct, frozen=True):
            axes: frozenset
            name: str

        a, b = nn.Module(), nn.Module()
        a.plan = Layout(frozenset([Axis.TP, Axis.DP]), "layer")
        b.plan = Layout(frozenset([Axis.DP, Axis.TP]), "layer")
        self.check(a, b)
        b.plan = Layout(frozenset([Axis.TP]), "layer")
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)

    def test_group_logical_identity(self):
        from sglang.srt.distributed import parallel_state

        def group(ranks):
            return parallel_state.init_world_group(
                ranks=ranks, local_rank=0, backend="gloo"
            )

        a, b = nn.Module(), nn.Module()
        with (
            mock.patch.object(torch.distributed, "get_rank", return_value=1),
            mock.patch.object(torch.distributed, "new_group", return_value=object()),
            mock.patch.dict(parallel_state._groups),
            mock.patch.dict(parallel_state._group_name_counter),
        ):
            a.group = group([1, 3])
            b.group = group([1, 3])
            other_ranks = group([1, 2])
        self.assertNotEqual(a.group.unique_name, b.group.unique_name)
        self.check(a, b)
        b.group.unique_name = "pp:5"
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)
        b.group = other_ranks
        with self.assertRaisesRegex(validator.ValidationError, "Python state"):
            self.check(a, b)

    def test_logprob_process_group(self):
        from sglang.srt.layers.logprob_processor import InputLogprobProcessor

        def build(rank):
            model = nn.Module()
            group = torch.distributed.ProcessGroup(rank, 2)
            model.processor = InputLogprobProcessor(vocab_size=16, chunking_group=group)
            return model

        owner, reader = build(0), build(0)
        with (
            mock.patch.object(
                torch.distributed, "get_backend", return_value="gloo"
            ) as backend,
            mock.patch.object(
                torch.distributed, "get_process_group_ranks", return_value=[1, 3]
            ) as ranks,
        ):
            self.check(owner, reader)
            backend.side_effect = ["gloo", "nccl"]
            with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                self.check(owner, reader)
            backend.side_effect = None
            with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                self.check(owner, build(1))
            ranks.side_effect = [[1, 3], [1, 2]]
            with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                self.check(owner, reader)

    def test_multimem_gatherer_uninitialized_vs_disabled(self):
        from sglang.srt.distributed import parallel_state
        from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
            MultimemAllGatherer,
        )
        from sglang.srt.runtime_context import override_platform

        a, b = nn.Module(), nn.Module()
        tp_group = types.SimpleNamespace(world_size=1)
        with (
            override_platform(is_cuda=True),
            mock.patch.object(parallel_state, "get_tp_group", return_value=tp_group),
        ):
            a.gatherer = MultimemAllGatherer(max_tokens=1)
            b.gatherer = MultimemAllGatherer(max_tokens=32)
            self.check(a, b)
            b.gatherer = MultimemAllGatherer(max_tokens=32, enabled=False)
            with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                self.check(a, b)
            a.gatherer = MultimemAllGatherer(max_tokens=1, enabled=False)
            self.check(a, b)
            b.gatherer = MultimemAllGatherer(
                max_tokens=1, enabled=False, skip_entry_sync=True
            )
            with self.assertRaisesRegex(validator.ValidationError, "Python state"):
                self.check(a, b)

    def test_lock_must_be_quiescent(self):
        import threading

        a, b = nn.Module(), nn.Module()
        a.guard, b.guard = threading.Lock(), threading.Lock()
        self.check(a, b)
        with b.guard, self.assertRaisesRegex(validator.ValidationError, "lock held"):
            self.check(a, b)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--owner"]:
        _owner(Path(sys.argv[2]))
    else:
        unittest.main()
