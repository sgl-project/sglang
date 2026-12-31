"""Unit tests for the out-of-tree resolution-hook registry: whitelist
enforcement, wrap-vs-replace semantics, multi-registrant composition, and the
end-to-end proof that an override reaches a real `resolve_once()`."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from sglang.srt.arg_groups import resolution_hooks as hooks_module
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.resolution_hooks import (
    register_resolution_hook,
    run_hook,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


def _unregister(name, fn):
    """Remove a wrapper and release its metadata for this step."""
    registered = hooks_module._HOOKS.get(name, [])
    if fn not in registered:
        return False
    registered[:] = [entry for entry in registered if entry is not fn]
    if not registered:
        hooks_module._HOOKS.pop(name, None)
    hooks_module._HOOK_METADATA.pop((name, fn), None)
    return True


# `model_path="dummy"` short-circuits the pipeline before this step ever
# runs (the fixture the rest of this file uses on purpose, since it does not
# need the step to have run). The end-to-end proof below needs the real
# pipeline, so it needs a real, tiny HF config on disk instead.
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


class _IsolatedRegistry(CustomTestCase):
    """Run each test against an empty registry (it is process-global)."""

    def setUp(self):
        super().setUp()
        self._patch = patch.dict(hooks_module._HOOKS, clear=True)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        self._metadata_patch = patch.dict(hooks_module._HOOK_METADATA, clear=True)
        self._metadata_patch.start()
        self.addCleanup(self._metadata_patch.stop)


class TestWhitelist(_IsolatedRegistry):
    def test_an_unlisted_name_is_refused_at_registration(self):
        with self.assertRaisesRegex(ValueError, "not an overridable resolution hook"):

            @register_resolution_hook("handle_something_nobody_whitelisted")
            def _fn(server_args, previous):
                pass


class TestRunHook(_IsolatedRegistry):
    """``run_hook`` reads the name off the function it is handed
    (``builtin.__name__``), so every ``builtin`` stand-in below that needs to
    line up with a registration is a real named function called
    ``handle_cuda_graph_config`` -- a lambda's ``__name__`` is ``'<lambda>'``
    and would silently miss the registry entirely."""

    def test_nothing_registered_runs_the_builtin_directly(self):
        calls = []
        run_hook(calls.append, "sa")
        self.assertEqual(calls, ["sa"])

    def test_speculative_role_switch_requires_its_own_validated_capability(self):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        args = ServerArgs(
            model_path="dummy",
            disaggregation_mode="prefill",
            disaggregation_decode_first_token_stream="first_decode",
            enable_pd_role_switch=True,
            speculative_algorithm="DSPARK",
        )

        def wrapper(args, previous):
            return previous(args)

        # A fixed-EP capability must not also waive the speculative-state guard.
        register_resolution_hook(
            "handle_pd_disaggregation",
            provider="sglang-role-switch",
            capabilities={"fixed_ep_role_switch": lambda args: True},
        )(wrapper)
        with self.assertRaisesRegex(ValueError, "speculative decoding"):
            handle_pd_disaggregation(args)
        _unregister("handle_pd_disaggregation", wrapper)
        for supported in (False, True):
            with self.subTest(supported=supported):
                register_resolution_hook(
                    "handle_pd_disaggregation",
                    provider="sglang-role-switch",
                    capabilities={"speculative_role_switch": lambda args: supported},
                )(wrapper)
                if supported:
                    handle_pd_disaggregation(args)
                else:
                    with self.assertRaisesRegex(ValueError, "speculative decoding"):
                        handle_pd_disaggregation(args)
                _unregister("handle_pd_disaggregation", wrapper)

    def test_declared_capabilities_waive_their_guards(self):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        def declare(provider):
            @register_resolution_hook(
                "handle_pd_disaggregation",
                provider=provider,
                capabilities={
                    "local_role_switch": lambda args: True,
                    "fixed_ep_role_switch": lambda args: True,
                    "speculative_role_switch": lambda args: True,
                },
            )
            def wrapper(args, previous):
                previous(args)

            return wrapper

        # Core validation pins the provider identity, so only the in-tree
        # role-switch provider takes responsibility for the guarded feature.
        for provider, waived in (("sglang-role-switch", True), ("any-provider", False)):
            with self.subTest(provider=provider):
                wrapper = declare(provider)
                for extra in ({"ep_size": 4}, {"speculative_algorithm": "EAGLE"}):
                    with self.subTest(extra=extra):
                        args = ServerArgs(
                            model_path="dummy",
                            disaggregation_mode="prefill",
                            disaggregation_decode_first_token_stream="first_decode",
                            enable_pd_role_switch=True,
                            **extra,
                        )
                        if waived:
                            handle_pd_disaggregation(args)
                        else:
                            with self.assertRaises(ValueError):
                                handle_pd_disaggregation(args)
                _unregister("handle_pd_disaggregation", wrapper)

    def test_provider_filter_releases_metadata(self):
        names = ("handle_pd_disaggregation", "handle_cuda_graph_config")

        def wrapper(args, previous):
            previous(args)

        for name in names:
            register_resolution_hook(
                name, provider="owner", capabilities={"example": lambda args: True}
            )(wrapper)
        self.assertTrue(
            hooks_module.resolution_hook_supports(
                names[0], "example", None, provider="owner"
            )
        )
        self.assertFalse(
            hooks_module.resolution_hook_supports(
                names[0], "example", None, provider="other"
            )
        )
        self.assertTrue(_unregister(names[0], wrapper))
        self.assertNotIn((names[0], wrapper), hooks_module._HOOK_METADATA)
        self.assertIn((names[1], wrapper), hooks_module._HOOK_METADATA)
        self.assertTrue(_unregister(names[1], wrapper))
        self.assertNotIn((names[1], wrapper), hooks_module._HOOK_METADATA)
        self.assertFalse(_unregister(names[1], wrapper))

    def test_local_mode_gate_is_a_declared_capability(self):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        @register_resolution_hook(
            "handle_pd_disaggregation",
            provider="unrelated",
            capabilities={"local_role_switch": lambda args: True},
        )
        def wrapper(args, previous):
            previous(args)

        args = ServerArgs(model_path="dummy", pd_role_switch_local=True)
        # Another provider cannot claim the gate: the identity is pinned.
        with self.assertRaisesRegex(ValueError, "require a resolution provider"):
            handle_pd_disaggregation(args)
        _unregister("handle_pd_disaggregation", wrapper)

        @register_resolution_hook(
            "handle_pd_disaggregation",
            provider="sglang-role-switch",
            capabilities={"local_role_switch": lambda args: True},
        )
        def declaring(args, previous):
            previous(args)

        handle_pd_disaggregation(args)

    def test_capability_checks_config_and_disappears_with_wrapper(self):
        from sglang.srt.arg_groups.resolution_hooks import (
            has_resolution_hook,
            resolution_hook_supports,
        )

        name = "handle_pd_disaggregation"

        @register_resolution_hook(
            name,
            provider="provider",
            capabilities={"fixed_ep_role_switch": lambda args: args.ep_size == 4},
        )
        def wrapper(args, previous):
            previous(args)

        self.assertTrue(has_resolution_hook(name, wrapper, provider="provider"))
        self.assertFalse(has_resolution_hook(name, wrapper, provider="other"))
        self.assertTrue(
            resolution_hook_supports(
                name, "fixed_ep_role_switch", ServerArgs(model_path="dummy", ep_size=4)
            )
        )
        self.assertFalse(
            resolution_hook_supports(
                name, "fixed_ep_role_switch", ServerArgs(model_path="dummy", ep_size=2)
            )
        )
        self.assertFalse(resolution_hook_supports(name, "unknown", object()))
        with patch.dict(hooks_module._HOOKS, clear=True):
            self.assertFalse(has_resolution_hook(name, provider="provider"))
            self.assertFalse(
                resolution_hook_supports(name, "fixed_ep_role_switch", object())
            )

    def test_an_override_that_calls_previous_wraps_the_builtin(self):
        order = []

        @register_resolution_hook("handle_cuda_graph_config")
        def _wraps(server_args, previous):
            order.append(("before", server_args))
            previous(server_args)
            order.append(("after", server_args))

        def handle_cuda_graph_config(server_args):
            order.append(("builtin", server_args))

        run_hook(handle_cuda_graph_config, "sa")
        self.assertEqual(
            order,
            [("before", "sa"), ("builtin", "sa"), ("after", "sa")],
        )

    def test_an_override_that_never_calls_previous_replaces_the_builtin(self):
        builtin_ran = []

        @register_resolution_hook("handle_cuda_graph_config")
        def _replaces(server_args, previous):
            pass  # deliberately does not call `previous`

        def handle_cuda_graph_config(server_args):
            builtin_ran.append(server_args)

        run_hook(handle_cuda_graph_config, "sa")
        self.assertEqual(builtin_ran, [], "the replaced builtin must not have run")

    def test_two_registrants_compose_last_registered_outermost(self):
        order = []

        @register_resolution_hook("handle_cuda_graph_config")
        def _first(server_args, previous):
            order.append("first-before")
            previous(server_args)
            order.append("first-after")

        @register_resolution_hook("handle_cuda_graph_config")
        def _second(server_args, previous):
            order.append("second-before")
            previous(server_args)
            order.append("second-after")

        def handle_cuda_graph_config(server_args):
            order.append("builtin")

        run_hook(handle_cuda_graph_config, "sa")
        self.assertEqual(
            order,
            [
                "second-before",  # last registered runs first (outermost)
                "first-before",
                "builtin",
                "first-after",
                "second-after",
            ],
        )


class TestEndToEnd(_IsolatedRegistry):
    """The proof that matters: a real `resolve_once()` picks up the override,
    at the same position the built-in occupied, without disturbing the
    neighboring steps documented at that call site."""

    def setUp(self):
        super().setUp()
        self._config_dir = tempfile.mkdtemp(prefix="resolution_hook_registry_")
        self.addCleanup(shutil.rmtree, self._config_dir, ignore_errors=True)
        with open(os.path.join(self._config_dir, "config.json"), "w") as handle:
            json.dump(_MINI_CONFIG, handle)

    def test_an_override_reaches_resolution_result(self):
        @register_resolution_hook("handle_cuda_graph_config")
        def _mark_it(server_args, previous):
            previous(server_args)
            from sglang.srt.arg_groups.overrides import declare_resolution

            declare_resolution(server_args, "test_plugin", random_seed=999)
            server_args._test_plugin_ran = True

        sa = ServerArgs(model_path=self._config_dir, device="cuda")
        sa.resolve_once()
        self.assertTrue(getattr(sa, "_test_plugin_ran", False))
        self.assertEqual(resolution_result(sa, "random_seed"), 999)
        # And the later steps still ran and still saw a real config to chunk.
        self.assertIsNotNone(
            resolution_result(sa, "chunked_prefill_size"),
            "steps after handle_cuda_graph_config did not run",
        )

    def test_with_nothing_registered_resolution_is_unchanged(self):
        baseline = ServerArgs(model_path=self._config_dir, device="cuda")
        baseline.resolve_once()
        sa = ServerArgs(model_path=self._config_dir, device="cuda")
        sa.resolve_once()
        self.assertEqual(
            resolution_result(sa, "chunked_prefill_size"),
            resolution_result(baseline, "chunked_prefill_size"),
        )
        self.assertEqual(
            resolution_result(sa, "cuda_graph_config"),
            resolution_result(baseline, "cuda_graph_config"),
        )


if __name__ == "__main__":
    unittest.main()
