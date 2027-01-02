"""Unit tests for the speculative algorithm plugin registry."""

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.arg_groups.overrides import (
    max_speculative_num_draft_tokens,
    resolution_result,
)
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    adaptive_unsupported_reason,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import (
    _REGISTRY,
    CustomSpecAlgo,
    _assert_custom_spec_algo_conforms,
    _reserved_names,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _RegistryIsolated(CustomTestCase):
    """Snapshot and restore the global registry so tests don't leak."""

    def setUp(self):
        self._snapshot = _REGISTRY.copy()
        _REGISTRY.clear()

    def tearDown(self):
        _REGISTRY.clear()
        _REGISTRY.update(self._snapshot)


class TestFromString(_RegistryIsolated):
    def test_unknown_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown speculative algorithm"):
            SpeculativeAlgorithm.from_string("NOT_REGISTERED")

    def test_registered_plugin_returns_custom_spec(self):
        @SpeculativeAlgorithm.register("MY_FOO")
        def _factory(server_args):
            return MagicMock

        algo = SpeculativeAlgorithm.from_string("MY_FOO")
        self.assertIsInstance(algo, CustomSpecAlgo)
        self.assertEqual(algo.name, "MY_FOO")


class TestRegister(_RegistryIsolated):
    def test_duplicate_name_raises(self):
        @SpeculativeAlgorithm.register("MY_FOO")
        def _factory(server_args):
            return MagicMock

        with self.assertRaisesRegex(ValueError, "already registered"):

            @SpeculativeAlgorithm.register("MY_FOO")
            def _factory2(server_args):
                return MagicMock

    def test_reserved_name_raises(self):
        for reserved in _reserved_names():
            with self.assertRaisesRegex(ValueError, "reserved"):
                SpeculativeAlgorithm.register(reserved)

    def test_reserved_names_cover_all_enum_members(self):
        # Reserved names are derived from the enum, so every builtin (including
        # FROZEN_KV_MTP, which a hand-maintained list had omitted) is reserved.
        for member in SpeculativeAlgorithm:
            self.assertIn(member.name, _reserved_names())
        self.assertIn("NEXTN", _reserved_names())  # CLI alias


class TestCustomSpecAlgoInterface(_RegistryIsolated):
    """CustomSpecAlgo must duck-type SpeculativeAlgorithm enum values."""

    def setUp(self):
        super().setUp()

        @SpeculativeAlgorithm.register("MY_FOO", supports_overlap=False)
        def _factory(server_args):
            return MagicMock

        self.algo = SpeculativeAlgorithm.from_string("MY_FOO")

    def test_create_worker_raises_on_overlap_mismatch(self):
        server_args = MagicMock()
        server_args.disable_overlap_schedule = False
        with self.assertRaisesRegex(ValueError, "does not support overlap"):
            self.algo.create_worker(server_args)


class TestServerArgsHook(_RegistryIsolated):
    def test_handle_speculative_decoding_invokes_custom_handle_server_args(self):
        class CustomHandleServerArgs(CustomSpecAlgo):
            def handle_server_args(self, server_args):
                server_args.custom_spec_handle_seen = self.name
                server_args.speculative_num_draft_tokens = 7

        @SpeculativeAlgorithm.register(
            "MY_HANDLE_ARGS", supports_overlap=True, spec_class=CustomHandleServerArgs
        )
        def _factory(server_args):
            return MagicMock

        server_args = SimpleNamespace(
            device="cuda",
            disaggregation_mode="null",
            disaggregation_decode_enable_radix_cache=False,
            speculative_draft_model_path=None,
            speculative_draft_model_revision=None,
            speculative_moe_runner_backend=None,
            moe_runner_backend="auto",
            _moe_runner_backend_explicitly_set=False,
            _speculative_moe_runner_backend_explicitly_set=None,
            speculative_algorithm="my_handle_args",
            speculative_use_block_verification=False,
            speculative_use_rejection_sampling=False,
            decrypted_draft_config_file=None,
            trust_remote_code=False,
            speculative_draft_window_size=None,
            speculative_draft_sink_size=None,
            speculative_adaptive=False,
        )

        handle_speculative_decoding(server_args)

        self.assertEqual(
            resolution_result(server_args, "speculative_algorithm"), "MY_HANDLE_ARGS"
        )
        self.assertEqual(server_args.custom_spec_handle_seen, "MY_HANDLE_ARGS")
        self.assertEqual(server_args.speculative_num_draft_tokens, 7)


class TestDecodeRadixCacheOptIn(_RegistryIsolated):
    """A registered algorithm reaches the PD decode radix cache only by declaring
    supports_decode_radix_cache(); builtins keep their allowlist."""

    def _decode_radix_args(self, algorithm):
        return SimpleNamespace(
            device="cuda",
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            speculative_draft_model_path=None,
            speculative_draft_model_revision=None,
            speculative_moe_runner_backend=None,
            moe_runner_backend="auto",
            _moe_runner_backend_explicitly_set=False,
            _speculative_moe_runner_backend_explicitly_set=None,
            speculative_algorithm=algorithm,
            speculative_use_block_verification=False,
            speculative_use_rejection_sampling=False,
            decrypted_draft_config_file=None,
            trust_remote_code=False,
            speculative_draft_window_size=None,
            speculative_draft_sink_size=None,
            speculative_adaptive=False,
        )

    def test_a_registered_algorithm_opts_in(self):
        class DecodeRadixSafe(CustomSpecAlgo):
            def supports_decode_radix_cache(self):
                return True

        @SpeculativeAlgorithm.register(
            "MY_RADIX_SAFE", supports_overlap=True, spec_class=DecodeRadixSafe
        )
        def _factory(server_args):
            return MagicMock

        handle_speculative_decoding(self._decode_radix_args("my_radix_safe"))

    def test_a_registered_algorithm_is_refused_by_default(self):
        @SpeculativeAlgorithm.register("MY_RADIX_UNSAFE", supports_overlap=True)
        def _factory(server_args):
            return MagicMock

        with self.assertRaisesRegex(ValueError, "incompatible with speculative"):
            handle_speculative_decoding(self._decode_radix_args("my_radix_unsafe"))

    def test_builtins_keep_their_allowlist(self):
        allowed = {
            algo.name
            for algo in SpeculativeAlgorithm
            if algo.supports_decode_radix_cache()
        }
        self.assertEqual(allowed, {"DFLASH", "DSPARK", "EAGLE", "EAGLE3"})


class TestAdaptiveOptIn(_RegistryIsolated):
    def setUp(self):
        super().setUp()

        class AdaptiveAlgo(CustomSpecAlgo):
            def supports_adaptive(self):
                return True

        @SpeculativeAlgorithm.register(
            "MY_ADAPTIVE", supports_overlap=True, spec_class=AdaptiveAlgo
        )
        def _factory(server_args):
            return MagicMock

        config = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tiers.json"
        config.write_text(
            json.dumps(
                {"1": {"candidate_steps": [127]}, "2": {"candidate_steps": [16]}}
            )
        )
        self.args = ServerArgs(
            model_path="dummy",
            speculative_algorithm="MY_ADAPTIVE",
            speculative_adaptive=True,
            speculative_adaptive_config=str(config),
            speculative_num_steps=16,
            speculative_num_draft_tokens=17,
        )

    def test_adaptive_plugin_reserves_widest_tier(self):
        handle_speculative_decoding(self.args)
        self.assertEqual(
            resolution_result(self.args, "speculative_num_draft_tokens"), 17
        )
        self.assertEqual(max_speculative_num_draft_tokens(self.args), 128)

    def test_adaptive_plugin_uses_per_batch_widths(self):
        handle_speculative_decoding(self.args)
        self.assertTrue(resolution_result(self.args, "speculative_adaptive"))
        policy = AdaptiveSpeculativeParams(
            initial_steps=resolution_result(self.args, "speculative_num_steps"),
            cfg_path=self.args.speculative_adaptive_config,
        )
        self.assertEqual(
            [policy.get_steps_for_batch(bs) + 1 for bs in (1, 2, 8)], [128, 17, 17]
        )

    def test_plugin_capacity_never_shrinks_below_startup_width(self):
        self.args.speculative_num_draft_tokens = 160
        self.assertEqual(max_speculative_num_draft_tokens(self.args), 160)

    def test_plugin_is_static_by_default(self):
        @SpeculativeAlgorithm.register("MY_STATIC", supports_overlap=True)
        def _factory(server_args):
            return MagicMock

        self.args.speculative_algorithm = "MY_STATIC"
        handle_speculative_decoding(self.args)
        self.assertFalse(resolution_result(self.args, "speculative_adaptive"))
        self.assertEqual(max_speculative_num_draft_tokens(self.args), 17)

    def test_disabled_adaptive_does_not_read_config(self):
        self.args.speculative_adaptive = False
        self.args.speculative_adaptive_config = "missing.json"
        self.assertEqual(max_speculative_num_draft_tokens(self.args), 17)

    def test_plugin_still_obeys_adaptive_guards(self):
        self.args.enable_two_batch_overlap = True
        self.assertIn(
            "enable_two_batch_overlap", adaptive_unsupported_reason(self.args)
        )

    def test_plugin_topk_override_disables_adaptive(self):
        class TreeAlgo(CustomSpecAlgo):
            def supports_adaptive(self):
                return True

            def handle_server_args(self, server_args):
                server_args.speculative_eagle_topk = 2
                server_args.speculative_num_draft_tokens = 33

        @SpeculativeAlgorithm.register(
            "MY_TREE", supports_overlap=True, spec_class=TreeAlgo
        )
        def _factory(server_args):
            return MagicMock

        self.args.speculative_algorithm = "MY_TREE"
        handle_speculative_decoding(self.args)
        self.assertFalse(resolution_result(self.args, "speculative_adaptive"))
        self.assertEqual(max_speculative_num_draft_tokens(self.args), 33)

    def test_invalid_startup_step_is_rejected(self):
        self.args.speculative_num_steps = 3
        with self.assertRaisesRegex(ValueError, "candidate_steps"):
            handle_speculative_decoding(self.args)

    def test_builtin_support_is_unchanged(self):
        for algo in SpeculativeAlgorithm:
            self.assertEqual(algo.supports_adaptive(), algo.name in ("EAGLE", "EAGLE3"))


class TestConformanceGuard(_RegistryIsolated):
    """register_algorithm rejects spec classes that drift from the enum's
    is_*() / supports_*() duck-typing interface."""

    def test_base_custom_spec_algo_conforms(self):
        # The shipped base class must satisfy its own contract.
        _assert_custom_spec_algo_conforms(CustomSpecAlgo)

    def test_conforming_subclass_passes(self):
        class Good(CustomSpecAlgo):
            def is_eagle(self) -> bool:
                return True

        _assert_custom_spec_algo_conforms(Good)  # does not raise

    @staticmethod
    def _spec_class_missing(method: str) -> type:
        # Build a class exposing the full enum interface except `method`. A real
        # subclass can't be "missing" an inherited method, so the failure mode
        # the guard catches is the base class itself dropping one — simulated
        # here with a standalone class.
        interface = {
            name
            for name in vars(SpeculativeAlgorithm)
            if name.startswith(("is_", "supports_"))
        }
        body = {m: (lambda self: False) for m in interface if m != method}
        return type("Broken", (), body)

    def test_missing_predicate_raises(self):
        Broken = self._spec_class_missing("is_some")
        with self.assertRaisesRegex(TypeError, "is_some"):
            _assert_custom_spec_algo_conforms(Broken)

    def test_register_rejects_nonconforming_spec_class(self):
        Broken = self._spec_class_missing("is_some")
        with self.assertRaisesRegex(TypeError, "missing duck-typed methods"):

            @SpeculativeAlgorithm.register("MY_BROKEN", spec_class=Broken)
            def _factory(server_args):
                return MagicMock

    def test_enum_interface_subset_of_custom_spec_algo(self):
        # Every public instance method on the enum exists on CustomSpecAlgo.
        # vars() (not dir()) because EnumMeta.__dir__ hides instance methods.
        interface = {
            name
            for name, member in vars(SpeculativeAlgorithm).items()
            if inspect.isfunction(member) and not name.startswith("_")
        }
        self.assertIn("create_future_map", interface)
        self.assertNotIn("from_string", interface)
        self.assertEqual(interface - set(dir(CustomSpecAlgo)), set())

    def test_missing_non_predicate_method_raises(self):
        # A standalone copy of CustomSpecAlgo that lost one non-predicate method.
        body = {
            name: member
            for name, member in vars(CustomSpecAlgo).items()
            if inspect.isfunction(member) and name != "create_future_map"
        }
        with self.assertRaisesRegex(TypeError, r"\['create_future_map'\]"):
            _assert_custom_spec_algo_conforms(type("Broken", (), body))


class TestPluginAlgoRelay(_RegistryIsolated):
    def test_plugin_algo_builds_and_stashes_a_future_map(self):
        """A plugin-registered algorithm must serve the relay the scheduler
        builds for every algorithm: constructing the FutureMap and stashing a
        decode payload must not depend on builtin-only methods."""

        @SpeculativeAlgorithm.register("MY_FOO")
        def _factory(server_args):
            return MagicMock

        algo = SpeculativeAlgorithm.from_string("MY_FOO")
        future_map = algo.create_future_map(
            torch.device("cpu"),
            SimpleNamespace(req_to_token=torch.zeros(4, 4)),
            needs_cpu_seq_lens=False,
        )
        self.assertIsInstance(future_map, FutureMap)
        self.assertIs(future_map.spec_algo, algo)

        with get_context().override_server_args(speculative_algorithm="MY_FOO"):
            future_map.stash(
                torch.tensor([1, 2]),
                RelayPayload(
                    bonus_tokens=torch.tensor([7, 8]),
                    topk_p=torch.ones(2, 1),
                    topk_index=torch.zeros(2, 1, dtype=torch.int64),
                ),
            )
        self.assertEqual(future_map.output_tokens_buf[1:3].tolist(), [7, 8])
        # A plugin algorithm does not relay top-k unless its class says so.
        self.assertFalse(future_map.need_topk)
        self.assertFalse(algo.carries_draft_hidden_states())


if __name__ == "__main__":
    unittest.main(verbosity=3)
