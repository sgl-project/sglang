"""Resolution writes are recorded, not just applied.

The projection that replaces field materialization reads the declaration stash,
so a resolution write that bypasses the stash is invisible to it. These tests
compare the raw input, resolved record, declaration result, and published bags
across representative configurations. A field that moves without a declaration
or is projected into the wrong namespace therefore fails on observed state.
"""

import copy
import json
import logging
import os
import shutil
import tempfile
import unittest
import unittest.mock

import msgspec
import msgspec.structs

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


# Every field of the record: resolution has no bare-assignment writer left, so
# the scan states that as a whole rather than a converted-so-far list.

# Shapes the agreement check runs on. Each needs a real config.json:
# `model_path="dummy"` takes the pipeline's early return.
_MINI_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
}

_SHAPES = (
    {"tp_size": 2, "dwdp_size": 2},
    {"random_seed": None},
    {"enable_deterministic_inference": True},
    {"enable_return_hidden_states": True},
    {
        "speculative_algorithm": "EAGLE",
        "speculative_num_steps": 3,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 4,
    },
    {"attn_dp_size": 2, "tp_size": 2},
    {"enable_hierarchical_cache": True},
    {"disaggregation_mode": "prefill"},
    {"enable_lora": True, "max_lora_rank": 16},
    {"kv_cache_dtype": "fp8_e4m3", "page_size": 64},
    # A pass and a handler both decide this one: waterfill forces `deepep`
    # and the ascend handler wants `none`. Without this shape nothing in
    # the set reaches a field two writers disagree about.
    {"enable_waterfill": True, "moe_a2a_backend": "none"},
)

# Which converted fields the shapes above reach; the rest need a device or an
# architecture no CPU fixture has, and the source scan covers those. Pinned so
# a shape that stops reaching a field fails here. Add to it when adding a shape.


def shape_key(shape):
    """A shape rendered short enough for a failure message."""
    return ",".join(f"{k}={v}" for k, v in sorted(shape.items())) or "defaults"


def _stash_overlay(server_args):
    """What the declarations say, last writer wins -- the projection's input."""
    overlay = {}
    for _source, declared in getattr(server_args, "_resolved_overrides", None) or ():
        overlay.update(declared)
    return overlay


def _resolve_mini_config(test_case, extra):
    """A fully-resolved config: a real config.json, so the pipeline runs past
    its dummy-model early return."""
    path = tempfile.mkdtemp(prefix="declarations_")
    test_case.addCleanup(shutil.rmtree, path, ignore_errors=True)
    with open(os.path.join(path, "config.json"), "w") as handle:
        json.dump(_MINI_CONFIG, handle)
    fields = {"random_seed": 42}
    fields.update(extra)
    server_args = ServerArgs(model_path=path, device="cuda", **fields)
    server_args.resolve_once()
    return server_args


def _live_topology_leaves():
    """Return runtime-only parallel fields, identified by declarations without ``fn``."""
    from sglang.srt.runtime_context import _derived_widths

    return frozenset(n for n, d in _derived_widths().items() if not d.fn)


class TestResolutionDeclarations(CustomTestCase):
    def setUp(self):
        # Resolution writes environment variables, and those outlive the
        # record that set them.
        super().setUp()
        environment = dict(os.environ)

        def restore():
            os.environ.clear()
            os.environ.update(environment)

        self.addCleanup(restore)

    def _resolve(self, extra):
        return _resolve_mini_config(self, extra)

    def test_the_stash_accounts_for_every_change_resolution_made(self):
        """The other direction: a field resolution moved is in the stash.

        The source scan states that no *assignment* escapes, which leaves the
        spellings a source scan cannot see -- a computed name, a write through
        a helper the scan does not recognize as holding the record. This
        compares the resolved value against what the caller supplied (or the
        field's default) and asks the stash to explain every difference, which
        is what the projection has to be able to do.
        """
        unexplained = []
        for shape in _SHAPES:
            supplied = {"random_seed": 42, **shape}
            server_args = self._resolve(shape)
            overlay = _stash_overlay(server_args)
            for field in msgspec.structs.fields(server_args):
                if field.name in ("model_path", "device") or field.name in overlay:
                    continue
                if field.name in supplied:
                    before = supplied[field.name]
                elif field.default is not msgspec.NODEFAULT:
                    before = field.default
                elif field.default_factory is not msgspec.NODEFAULT:
                    before = field.default_factory()
                else:
                    continue
                after = getattr(server_args, field.name, None)
                if after != before:
                    unexplained.append(
                        f"{shape} -> {field.name}: {before!r} -> {after!r}"
                    )
        self.assertEqual(
            unexplained,
            [],
            "resolution moved these fields without declaring them, so the "
            "projection would answer with the unresolved value:\n  "
            + "\n  ".join(unexplained),
        )

    def test_a_declaration_only_resolver_leaves_the_field_alone(self):
        """The direction of travel: resolution decides, the record does not move.

        A resolver that only declares -- a model-specific override, a registry
        entry -- writes nothing onto the record. The projection carries its
        answer and the field still holds what the caller passed.
        """
        from sglang.srt.arg_groups.arg_utils import namespace_of
        from sglang.srt.arg_groups.overrides import resolution_result

        found = []
        for shape in _SHAPES:
            server_args = self._resolve(shape)
            raw = getattr(server_args, "_raw_input", None) or {}
            for field in namespace_of(type(server_args)):
                if field not in raw:
                    continue
                decided = resolution_result(server_args, field)
                on_record = getattr(server_args, field)
                if decided == on_record:
                    continue
                # It moved away from the record's value, so the record must
                # still hold exactly what the caller passed.
                self.assertEqual(
                    on_record,
                    raw[field],
                    f"{shape} -> {field}: the record holds {on_record!r}, which "
                    f"is neither the raw input {raw[field]!r} nor what "
                    f"resolution decided ({decided!r})",
                )
                found.append((shape_key(shape), field))
        self.assertNotEqual(
            found,
            [],
            "no field is resolved by declaration alone any more, so this check "
            "no longer covers anything -- either the shapes stopped reaching "
            "one or the declarations are writing the fields again",
        )

    def test_every_published_leaf_is_what_resolution_decided(self):
        """One hop further than the check above: the leaf a reader reads.

        The projection's *input* agreeing with the record says nothing about
        the last hop: whether the leaf is reachable through the path the
        metadata declares, and whether it carries the resolved value once it
        is. Both sides here come from that metadata, so this cannot tell that
        a field is assigned to the *wrong* group.
        """
        import sglang.srt.runtime_context as runtime_context
        from sglang.srt.arg_groups.arg_utils import namespace_of
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.runtime_context import publish, reset_context

        mapping = namespace_of(ServerArgs)
        self.assertEqual(
            set(mapping), {field.name for field in msgspec.structs.fields(ServerArgs)}
        )

        self.assertEqual(
            set(),
            _live_topology_leaves() & set(mapping),
            "a parallel leaf gained a live member of the same name, so the "
            "comparison below reads the group rather than the published leaf",
        )

        compared = 0
        unreachable, mismatched = [], []
        for shape in _SHAPES:
            self.addCleanup(reset_context)
            server_args = self._resolve(shape)
            publish(server_args, role="scheduler")
            for field, path in mapping.items():
                groups = path.split(".")
                accessor = getattr(runtime_context, f"get_{groups[0]}", None)
                if accessor is None:
                    unreachable.append(f"no get_{groups[0]}() for {path}.{field}")
                    continue
                node = accessor()
                try:
                    for group in groups[1:]:
                        node = getattr(node, group)
                    leaf = getattr(node, field)
                except Exception as exc:
                    unreachable.append(f"{path}.{field}: {type(exc).__name__}: {exc}")
                    continue
                decided = resolution_result(server_args, field)
                compared += 1
                if leaf is not decided and leaf != decided:
                    mismatched.append(
                        f"{shape} -> {path}.{field}: bag={leaf!r} resolution={decided!r}"
                    )
            reset_context()
        self.assertEqual(
            unreachable,
            [],
            "these leaves are mapped to a namespace that cannot serve them, so "
            "a reader following the mapping raises:\n  " + "\n  ".join(unreachable),
        )
        self.assertEqual(
            mismatched,
            [],
            "the published leaf and the resolution result disagree:\n  "
            + "\n  ".join(mismatched),
        )
        self.assertGreater(
            compared, 2000, f"only {compared} leaves were compared; the walk broke"
        )

    def test_a_child_that_received_the_record_publishes_the_same_bags(self):
        """A forked worker gets the record by pickle, and re-projects from it.

        Every process publishes, so a child's bags are only right if the
        declarations travelled with the object -- and the gate has to hold on
        the far side, or the child re-runs handlers over their own output. The
        parent's bags are the reference: this is the multi-process half of the
        projection, and nothing else exercises it.
        """
        import pickle

        import sglang.srt.runtime_context as runtime_context
        from sglang.srt.arg_groups.arg_utils import namespace_of
        from sglang.srt.runtime_context import publish, reset_context

        mapping = namespace_of(ServerArgs)

        def leaves():
            out = {}
            for field, path in mapping.items():
                groups = path.split(".")
                accessor = getattr(runtime_context, f"get_{groups[0]}", None)
                if accessor is None:
                    continue
                node = accessor()
                try:
                    for group in groups[1:]:
                        node = getattr(node, group)
                    out[f"{path}.{field}"] = repr(getattr(node, field))
                except Exception:
                    continue
            return out

        for shape in _SHAPES:
            self.addCleanup(reset_context)
            parent = self._resolve(shape)
            publish(parent, role="scheduler")
            expected = leaves()

            blob = pickle.dumps(parent)
            reset_context()
            child = pickle.loads(blob)
            entered = []
            from sglang.srt.arg_groups import pipeline as pipeline_module

            original = pipeline_module.run_resolution_pipeline

            def counted(server_args, _original=original):
                entered.append(1)
                return _original(server_args)

            with unittest.mock.patch.object(
                pipeline_module, "run_resolution_pipeline", counted
            ):
                publish(child, role="scheduler")
            self.assertEqual(
                entered,
                [],
                f"{shape}: the child resolved again, so its handlers ran over "
                "the parent's output",
            )
            differences = {
                key: (expected[key], value)
                for key, value in leaves().items()
                if expected.get(key) != value
            }
            self.assertEqual(
                differences,
                {},
                f"{shape}: the child published different values than the "
                f"parent: {differences}",
            )
            reset_context()

    def test_late_resolution_reaches_the_projection(self):
        """Resolution staged after `__post_init__` is still resolution.

        The parser detection and the LoRA normalization run at launcher stage --
        they need a tokenizer, a chat template, an adapter directory -- and they
        declare through `declare_resolution`. The declaration is the only
        home for what they decide: the record keeps `--reasoning-parser auto`,
        and the bags a process publishes carry the detected parser.

        A real model path, not the dummy one: a dummy record never materializes,
        so its `resolve_once` re-runs and re-snapshots the raw input from
        already-late-resolved fields, which hides exactly this.
        """
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.runtime_context import get_serving, publish, reset_context

        server_args = self._resolve({"reasoning_parser": "auto"})
        self.addCleanup(reset_context)
        declare_resolution(server_args, "template-detection", reasoning_parser="qwen3")
        self.assertEqual(
            resolution_result(server_args, "reasoning_parser"),
            "qwen3",
            "the projection still reports what the caller asked for, so the "
            "bags would publish an unresolved parser",
        )
        publish(server_args, role="tokenizer")
        self.assertEqual(get_serving().reasoning_parser, "qwen3")
        self.assertEqual(
            server_args.reasoning_parser,
            "auto",
            "the record is the operator's input; late resolution declares, it "
            "does not write back",
        )

    def test_pre_engine_late_resolution_reaches_the_projection(self):
        """A launcher declaration survives the engine's first resolution pass."""
        from sglang.srt.arg_groups.overrides import declare_resolution

        server_args = ServerArgs(model_path="dummy")
        declare_resolution(
            server_args,
            "launcher",
            enable_forward_pass_metrics=True,
        )

        server_args.resolve_once()

        self.assertTrue(resolution_result(server_args, "enable_forward_pass_metrics"))
        self.assertFalse(server_args.enable_forward_pass_metrics)

    def test_validation_can_still_resolve_before_the_record_is_published(self):
        """The LoRA checks resolve, so they must precede publish.

        `check_server_args` is not read-only: it infers `enable_lora`, parses
        adapter paths and normalizes target modules through late resolution,
        which a published record refuses. The launcher order is what keeps this
        legal, and this is the assertion that notices if it moves. What those
        declarations decide reaches the bags; the record keeps the raw form the
        operator passed.
        """
        from sglang.srt.runtime_context import get_lora, publish, reset_context

        server_args = self._resolve(
            {
                "enable_lora": True,
                "max_lora_rank": 16,
                "lora_target_modules": ["q_proj"],
            }
        )
        self.addCleanup(reset_context)
        server_args.check_server_args()
        publish(server_args, role="tokenizer")
        self.assertEqual(
            get_lora().enable_lora, resolution_result(server_args, "enable_lora")
        )
        self.assertEqual(
            get_lora().lora_target_modules,
            resolution_result(server_args, "lora_target_modules"),
        )
        self.assertEqual(
            server_args.lora_target_modules,
            ["q_proj"],
            "normalization is a declaration; the record keeps what was passed",
        )

    def test_an_undeclared_field_still_holds_the_raw_input(self):
        """Nothing writes a field behind the stash's back.

        Comparing the stash against `resolution_result` would agree by
        construction -- both are the same last-writer-wins walk over
        `_resolved_overrides`, spelled forwards and backwards. The independent
        source is the record's own `_raw_input` snapshot: a field with no
        declaration has to still equal what the caller passed, because the only
        sanctioned way to move one is to declare it.
        """
        moved = []
        for shape in _SHAPES:
            server_args = self._resolve(shape)
            overlay = _stash_overlay(server_args)
            raw_input = getattr(server_args, "_raw_input", None)
            self.assertTrue(raw_input, f"{shape}: the record kept no raw snapshot")
            for field in msgspec.structs.fields(server_args):
                name = field.name
                if name in overlay or name not in raw_input:
                    continue
                current = getattr(server_args, name, None)
                if current != raw_input[name]:
                    moved.append(
                        f"{shape} -> {name}: raw={raw_input[name]!r} field={current!r}"
                    )
        self.assertEqual(
            moved,
            [],
            "these fields moved without a declaration, so the bags publish one "
            "value while the record shows another:\n  " + "\n  ".join(moved),
        )

    def test_a_nested_resolution_decision_reaches_the_bags(self):
        """Resolution also decides *inside* a declared object.

        The graph sizing writes `cuda_graph_config.decode.max_bs` through the
        object the parse step declared -- no field is assigned, so nothing
        records it. It reaches the bags because the stash holds that same
        object; a copy taken when it was declared would publish the `None` the
        parse step declared while the process runs with a real batch size.
        """
        from sglang.srt.runtime_context import get_exec, publish, reset_context

        server_args = self._resolve({"disaggregation_mode": "prefill"})
        self.addCleanup(reset_context)
        # Snapshot before publishing: the bag serves the very object the record
        # holds, so comparing them after the fact compares an object with
        # itself and passes however the projection behaves.
        expected = copy.deepcopy(resolution_result(server_args, "cuda_graph_config"))
        publish(server_args, role="scheduler")
        published = get_exec().graph.cuda_graph_config
        resolved = expected
        self.assertIsNotNone(
            published.decode.max_bs,
            "the published graph config carries the batch size the parse step "
            "declared, not the one the sizing handler decided",
        )
        self.assertEqual(
            (
                published.decode.max_bs,
                published.decode.backend,
                published.prefill.max_bs,
                published.prefill.backend,
            ),
            (
                resolved.decode.max_bs,
                resolved.decode.backend,
                resolved.prefill.max_bs,
                resolved.prefill.backend,
            ),
            "the bags and the record disagree about the graph configuration, "
            "so a decision made inside the declared object was dropped",
        )

    def test_a_platform_plugin_default_reaches_the_projection(self):
        """An out-of-tree platform writes the fields; the diff declares them.

        The plugin interface is not ours to convert -- implementations live in
        other distributions -- so its writes are captured rather than declared.
        Without the capture the projection falls through to the raw snapshot,
        which was taken before the plugin ran, and publishes the value the
        plugin overrode.
        """

        # The pipeline asks the platform other questions on the way through
        # (whether it is out of tree, whether it supports piecewise capture),
        # and which of those it reaches depends on the host.
        from sglang.srt.platforms import current_platform

        class _Plugin(type(current_platform)):
            device_name = "oot"

            def apply_server_args_defaults(self, server_args):
                server_args.attention_backend = "triton"
                server_args.schedule_conservativeness = 0.5

        from sglang.srt import platforms as platforms_module

        # `handle_platform_defaults` imports `current_platform` when it runs, so
        # the platform module is the namespace to install the plugin in.
        with unittest.mock.patch.object(
            platforms_module, "current_platform", _Plugin()
        ):
            server_args = self._resolve({})
        self.assertEqual(
            (
                resolution_result(server_args, "attention_backend"),
                resolution_result(server_args, "schedule_conservativeness"),
            ),
            ("triton", 0.5),
            "the platform plugin's defaults did not reach the resolution "
            "result, so the projection publishes what the operator passed "
            "instead of what the platform decided",
        )


class TestDeclaredValuesAreNotEditedLater(CustomTestCase):
    """A declaration records a value, not a handle on one.

    The stash keeps whatever object the declaring handler passed, so a handler
    that declares a mutable and then edits it in place rewrites an entry that
    already went into the log. The projection still answers with the end state,
    which is why nothing else notices: what is lost is *which* handler decided
    what, and `validate_declarations` never sees the later change at all.
    """

    def setUp(self):
        super().setUp()
        environment = dict(os.environ)

        def restore():
            os.environ.clear()
            os.environ.update(environment)

        self.addCleanup(restore)

    def _resolve_recording_each_entry(self, **supplied):
        """Resolve, deep-copying every stash entry the moment it is appended.

        The property is about the stash, so the seam is the stash: a list that
        snapshots on append. Every declaration path -- `declare_resolution`,
        `declare_resolution`, `record_foreign_defaults` and the passes --
        reaches it through `.append`, whatever it was imported as.
        """
        recorded = []

        class _SnapshotOnAppend(list):
            def append(self, entry):
                super().append(entry)
                recorded.append((len(self) - 1, copy.deepcopy(entry)))

        class _WatchedArgs(ServerArgs):
            """Whatever list the pipeline installs, snapshot what lands in it.

            The pipeline resets the stash at the start of a resolution, so the
            seam has to survive that assignment rather than precede it.
            """

            def __setattr__(self, name, value):
                if name == "_resolved_overrides" and not isinstance(
                    value, _SnapshotOnAppend
                ):
                    value = _SnapshotOnAppend(value)
                super().__setattr__(name, value)

        path = tempfile.mkdtemp(prefix="declared_values_")
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        with open(os.path.join(path, "config.json"), "w") as handle:
            json.dump(_MINI_CONFIG, handle)
        server_args = _WatchedArgs(
            model_path=path, device="cuda", random_seed=42, **supplied
        )
        server_args.resolve_once()
        return server_args, recorded

    def test_no_entry_changes_after_it_is_recorded(self):
        # One shape per family of handlers that decides a graph setting.
        for label, supplied in (
            ("plain", {}),
            ("cuda_graph_knobs", {"cuda_graph_max_bs_decode": 16}),
            ("chunked_prefill", {"chunked_prefill_size": 1024}),
            ("explicit_json", {"cuda_graph_config": {"decode": {"max_bs": 12}}}),
            ("disaggregation", {"disaggregation_mode": "prefill"}),
            ("deterministic", {"enable_deterministic_inference": True}),
            ("speculative", {"speculative_algorithm": "EAGLE"}),
            ("dp_attention", {"tp_size": 2, "attn_dp_size": 2}),
        ):
            with self.subTest(shape=label):
                server_args, recorded = self._resolve_recording_each_entry(**supplied)
                stash = server_args._resolved_overrides
                self.assertGreater(
                    len(recorded),
                    0,
                    "nothing was recorded, so this case is not watching the "
                    "declaration paths it thinks it is",
                )
                drifted = [
                    (index, was, stash[index])
                    for index, was in recorded
                    if stash[index] != was
                ]
                self.assertEqual(
                    [],
                    drifted,
                    "these entries changed after they were declared, so the log "
                    f"credits the wrong handler for the end state: {drifted}",
                )


class _ReplacementWarnings(logging.Handler):
    """Collect the warnings about a platform replacing an explicit input."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        message = record.getMessage()
        if "replacing the explicitly set" in message:
            self.messages.append(message)


class TestPlatformModelServerArgs(CustomTestCase):
    """A platform's values for the served model beat the model's own, and its
    final check sees what resolution finally decided.

    Each case resolves the real pipeline with a stand-in platform and a model
    override registered for the mini config's architecture.
    """

    def setUp(self):
        super().setUp()
        environment = dict(os.environ)

        def restore():
            os.environ.clear()
            os.environ.update(environment)

        self.addCleanup(restore)

    def _resolve(self, inputs, *, model=None, platform=None, validate=None):
        """Resolve ``inputs`` with ``model`` declared by a model override,
        ``platform`` assigned by the platform's model hook, and ``validate``
        as its final check; return the record and the replacement warnings."""
        from sglang.srt import platforms as platforms_module
        from sglang.srt.arg_groups import model_override_base, platform_hook
        from sglang.srt.platforms import current_platform

        def _override(server_args, hf_config):
            return dict(model or {})

        class _Plugin(type(current_platform)):
            device_name = "oot"

            def apply_model_server_args_defaults(self, server_args, model_config):
                # Keyed on the architecture, so a hook handed the wrong model
                # config assigns nothing and the case fails.
                if model_config.hf_config.architectures == ["LlamaForCausalLM"]:
                    for name, value in (platform or {}).items():
                        setattr(server_args, name, value)

            def validate_model_server_args(self, server_args, model_config):
                if validate is not None:
                    validate(server_args)

        replaced = _ReplacementWarnings()
        platform_hook.logger.addHandler(replaced)
        try:
            with (
                unittest.mock.patch.object(
                    platforms_module, "current_platform", _Plugin()
                ),
                unittest.mock.patch.dict(
                    model_override_base._MODEL_OVERRIDE_FNS,
                    {"LlamaForCausalLM": [_override]},
                ),
            ):
                server_args = _resolve_mini_config(self, inputs)
        finally:
            platform_hook.logger.removeHandler(replaced)
        return server_args, replaced.messages

    def test_the_platform_value_replaces_the_model_value(self):
        server_args, replaced = self._resolve(
            {}, model={"page_size": 64}, platform={"page_size": 128}
        )
        self.assertEqual(
            resolution_result(server_args, "page_size"),
            128,
            "the model's value won, so the platform step no longer runs after "
            "the model overrides",
        )
        self.assertEqual(
            replaced, [], "replacing a model-derived value is not a conflict"
        )

    def test_replacing_an_explicit_input_warns_and_keeps_the_platform_value(self):
        for label, inputs, model, platform, named in (
            (
                "input the model also replaced",
                {"page_size": 256},
                {"page_size": 64},
                {"page_size": 128},
                ("256", "64"),
            ),
            (
                "chunk above the platform limit",
                {"chunked_prefill_size": 16384},
                {},
                {"chunked_prefill_size": 8192},
                ("16384",),
            ),
        ):
            with self.subTest(label):
                server_args, replaced = self._resolve(
                    inputs, model=model, platform=platform
                )
                ((name, value),) = platform.items()
                self.assertEqual(resolution_result(server_args, name), value)
                self.assertEqual(len(replaced), 1, replaced)
                for text in named:
                    self.assertIn(text, replaced[0])

    def test_a_platform_value_matching_the_input_does_not_warn(self):
        """The platform's value agrees with the operator when it matches either
        the resolved value or the input. Comparing with only the input warns
        about a normalized alias; comparing with only the resolved value warns
        about an input that a model override replaced and the platform restores.
        """
        for label, inputs, model, platform in (
            (
                "normalized alias",
                {"kv_cache_dtype": "bf16"},
                {"kv_cache_dtype": "bfloat16"},
                {"kv_cache_dtype": "bfloat16"},
            ),
            (
                "input a model override replaced",
                {"page_size": 128},
                {"page_size": 64},
                {"page_size": 128},
            ),
        ):
            with self.subTest(label):
                server_args, replaced = self._resolve(
                    inputs, model=model, platform=platform
                )
                ((name, value),) = platform.items()
                self.assertEqual(resolution_result(server_args, name), value)
                self.assertEqual(replaced, [])

    def test_the_validator_sees_the_final_prefill_budget(self):
        """The prefill budget is raised to the chunk size at the very end of
        resolution; a check placed before that approves the stale 16384."""
        seen = {}

        def _record(view):
            seen.update(
                chunked_prefill_size=view.chunked_prefill_size,
                max_prefill_tokens=view.max_prefill_tokens,
            )

        server_args, _ = self._resolve(
            {"chunked_prefill_size": 32768}, validate=_record
        )
        self.assertEqual(
            seen,
            {
                "chunked_prefill_size": 32768,
                "max_prefill_tokens": resolution_result(
                    server_args, "max_prefill_tokens"
                ),
            },
        )
        self.assertEqual(seen["max_prefill_tokens"], 32768)

    def test_the_validator_cannot_write(self):
        def _write(view):
            view.page_size = 1

        with self.assertRaises(AttributeError):
            self._resolve({}, validate=_write)

    def test_an_instance_connector_skips_both_steps(self):
        """An instance connector has no HF config, so building a model config
        for the platform fails resolution."""
        from sglang.srt import platforms as platforms_module
        from sglang.srt.arg_groups.platform_hook import (
            handle_platform_model_defaults,
            validate_platform_model_server_args,
        )
        from sglang.srt.platforms import current_platform

        class _Refusing(type(current_platform)):
            def apply_model_server_args_defaults(self, server_args, model_config):
                raise AssertionError("called without a model config to pass")

            def validate_model_server_args(self, server_args, model_config):
                raise AssertionError("called without a model config to pass")

        server_args = ServerArgs(model_path="instance://worker/model", device="cuda")
        with unittest.mock.patch.object(
            platforms_module, "current_platform", _Refusing()
        ):
            for step in (
                handle_platform_model_defaults,
                validate_platform_model_server_args,
            ):
                with self.subTest(step.__name__):
                    step(server_args)


if __name__ == "__main__":
    unittest.main()
