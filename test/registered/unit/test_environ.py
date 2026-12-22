"""Unit tests for sglang.srt.environ: EnvField semantics and the deprecated-env registry."""

import importlib.machinery
import os
import re
import tempfile
import unittest
import warnings
from unittest.mock import patch

import sglang.srt.environ as environ_module
from sglang.srt.environ import (
    _DEPRECATED_ENVS,
    EnvField,
    _DeprecatedEnv,
    envs,
    freeze_env_reads,
    validate_env_values,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


NV_MEGA_RUNTIME_CHILDREN = (
    "SGLANG_OPT_DSV41_DSPARK_POST_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS",
    "SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_LEAN",
    "SGLANG_OPT_DSV41_BLOCKWISE_REJECTION",
    "SGLANG_OPT_MXFP4_DEFERRED_FINALIZED_SHAPE",
    "SGLANG_OPT_CUTEDSL_EP_DEFERRED_FINALIZE",
    "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH",
    "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE",
    "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
    "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW",
    "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH",
    "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH",
    "SGLANG_OPT_SPEC_RELAY_IN_PLACE",
    "SGLANG_OPT_FREEZE_ENV_READS",
    "SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED",
    "SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS",
    "SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD",
    "SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY",
    "SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING",
    "SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST",
    "SGLANG_OPT_SCHEDULER_SHM_SYNC",
    "SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST",
    "SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP",
    "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND",
    "SGLANG_OPT_DFLASH_SPARSE_VERIFY",
)


DSPARK_MOVED_ENVS = (
    "SGLANG_DSPARK_FUSED_ACCEPT_TAIL",
    "SGLANG_DSPARK_ACCEPT_TAIL_MIN_BS",
    "SGLANG_DSPARK_ACCEPT_TAIL_MAX_BS",
    "SGLANG_DSPARK_DEFER_CONTEXT_KV",
    "SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK",
    "SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD",
    "SGLANG_OPT_DSV41_DSPARK_ONE_LAUNCH_COMMIT_STAGE",
    "SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE",
    "SGLANG_OPT_DSV41_TARGET_METADATA_EARLY",
    "SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH",
)


class TestEnvField(unittest.TestCase):
    def setUp(self):
        self.env_fields = {
            name: field
            for name, field in vars(type(envs)).items()
            if isinstance(field, EnvField)
        }
        envs.SGLANG_TEST_RETRACT.clear()
        self.addCleanup(envs.SGLANG_TEST_RETRACT.clear)

    def test_set_get_clear_is_set(self):
        self.assertFalse(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), False)

        envs.SGLANG_TEST_RETRACT.set(True)
        self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), True)

        envs.SGLANG_TEST_RETRACT.clear()
        self.assertFalse(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), False)

    def test_set_to_none_is_distinct_from_clear(self):
        envs.SGLANG_TEST_RETRACT.set(None)
        self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIsNone(envs.SGLANG_TEST_RETRACT.get())

        envs.SGLANG_TEST_RETRACT.clear()
        self.assertFalse(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), False)

    def test_launch_defaults_respect_explicit_values(self):
        field = envs.SGLANG_TEST_RETRACT
        with field.override(""):
            self.assertTrue(field.set_if_unset(True))
            self.assertIs(field.get(), True)
        for value in (False, None):
            with self.subTest(value=value), field.override(value):
                self.assertFalse(field.set_if_unset(True))
                self.assertIs(field.get(), value)
        sync = envs.SGLANG_SPEC_TP_SYNC
        with sync.override(""):
            self.assertFalse(sync.set_if_unset("rng"))
            self.assertEqual(sync.get(), "")

    def test_lora_overrides_only_apply_behind_the_experimental_gate(self):
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        with patch.dict(
            os.environ, SGLANG_OPT_LORA_CUBLAS="yes", SGLANG_TWO_STREAM_MAX_TOKENS="17"
        ):
            with envs.SGLANG_EXPERIMENTAL_LORA_OPTI.override(False):
                self.assertFalse(lora_envs.SGLANG_OPT_LORA_CUBLAS.get())
                self.assertEqual(lora_envs.SGLANG_TWO_STREAM_MAX_TOKENS.get(), 256)
            with envs.SGLANG_EXPERIMENTAL_LORA_OPTI.override(True):
                self.assertTrue(lora_envs.SGLANG_OPT_LORA_CUBLAS.get())
                self.assertEqual(lora_envs.SGLANG_TWO_STREAM_MAX_TOKENS.get(), 17)

    def test_override_restores_previous_state(self):
        envs.SGLANG_TEST_RETRACT.set(True)
        with envs.SGLANG_TEST_RETRACT.override(None):
            self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
            self.assertIsNone(envs.SGLANG_TEST_RETRACT.get())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), True)

        envs.SGLANG_TEST_RETRACT.set(None)
        with envs.SGLANG_TEST_RETRACT.override(True):
            self.assertIs(envs.SGLANG_TEST_RETRACT.get(), True)
        self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIsNone(envs.SGLANG_TEST_RETRACT.get())

    def test_remaining_nv_mega_children_follow_master(self):
        with patch.dict(os.environ, {name: "" for name in NV_MEGA_RUNTIME_CHILDREN}):
            for enabled in (False, True):
                with envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(enabled):
                    for name in NV_MEGA_RUNTIME_CHILDREN:
                        with self.subTest(master=enabled, child=name):
                            self.assertIs(self.env_fields[name].get(), enabled)

    def test_implicit_bool_raises(self):
        message = re.escape(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )

        with self.assertRaisesRegex(RuntimeError, message):
            if envs.SGLANG_TEST_RETRACT:
                pass

        with self.assertRaisesRegex(RuntimeError, message):
            if (1 != 1) or envs.SGLANG_TEST_RETRACT:
                pass

        with self.assertRaisesRegex(RuntimeError, message):
            if envs.SGLANG_TEST_RETRACT or (1 == 1):
                pass

    def test_mm_queue_full_shed_is_opt_in(self):
        field = envs.SGLANG_MM_QUEUE_FULL_SHED
        self.assertIs(field.default, False)
        for value, enabled in (("", False), ("0", False), ("1", True)):
            with self.subTest(value=value), field.override(value):
                self.assertIs(field.get(), enabled)
        with field.override("invalid"), self.assertRaisesRegex(ValueError, field.name):
            field.get()

    def test_invalid_value_raises_naming_variable_and_type(self):
        for field, value, kind in (
            (envs.SGLANG_TEST_RETRACT, "not-a-bool", "boolean"),
            (envs.SGLANG_PORT, "not-a-port", "integer"),
            (envs.SGLANG_WARMUP_TIMEOUT, "not-a-float", "float"),
            (envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG, "{invalid-json", "JSON"),
        ):
            with self.subTest(name=field.name), field.override(value):
                with self.assertRaisesRegex(
                    ValueError, f"Invalid value for {field.name}: .*{kind}"
                ):
                    field.get()

    def test_empty_value_reads_as_unset_except_for_strings(self):
        for field in (
            envs.SGLANG_TEST_RETRACT,
            envs.SGLANG_PORT,
            envs.SGLANG_WARMUP_TIMEOUT,
            envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG,
        ):
            with self.subTest(name=field.name), field.override(""):
                self.assertFalse(field.is_set())
                self.assertEqual(field.get(), field.default)
                validate_env_values()

        for field in (envs.SGLANG_ROLE_NAMESPACES, envs.SGLANG_DISABLED_MODEL_ARCHS):
            with self.subTest(name=field.name), field.override(""):
                self.assertTrue(field.is_set())

    def test_validation_order_does_not_depend_on_environment_order_or_size(self):
        for count in (0, 1024):
            unrelated = {f"OTHER_{i}": "1" for i in range(count)}
            with (
                self.subTest(count=count),
                patch.dict(os.environ, unrelated, clear=True),
                envs.SGLANG_PORT.override("bad-port"),
                envs.SGLANG_WARMUP_TIMEOUT.override("bad-timeout"),
            ):
                with self.assertRaisesRegex(ValueError, "SGLANG_WARMUP_TIMEOUT"):
                    validate_env_values()
                with envs.SGLANG_WARMUP_TIMEOUT.override(""):
                    with self.assertRaisesRegex(ValueError, "SGLANG_PORT"):
                        validate_env_values()


class TestKernelSelection(unittest.TestCase):
    def test_legacy_launch_with_warnings_as_errors(self):
        name = "SGLANG_DISABLE_GFX115_KERNELS"
        with (
            patch.dict(os.environ, {name: "1"}, clear=True),
            warnings.catch_warnings(),
            self.assertLogs(environ_module.__name__, level="WARNING") as logs,
        ):
            warnings.simplefilter("error", UserWarning)
            environ_module._handle_deprecated_envs()
            self.assertEqual(os.environ, {name: "1"})
        self.assertIn(name, logs.output[0])
        self.assertIn("SGLANG_KERNEL_OVERRIDES", logs.output[0])
        self.assertIn("gfx115_kernels", logs.output[0])
        self.assertIn("1 becomes 0", logs.output[0])

    def test_default_and_inverted_switches(self):
        with (
            envs.SGLANG_KERNEL_OVERRIDES.override(""),
            envs.SGLANG_DISABLE_GFX115_KERNELS.override(""),
            envs.SGLANG_USE_TLX_GEMM.override(""),
        ):
            self.assertTrue(envs.kernel_enabled("gfx115_kernels"))
            self.assertFalse(envs.kernel_enabled("tlx_gemm"))
            with envs.SGLANG_DISABLE_GFX115_KERNELS.override("yes"):
                self.assertFalse(envs.kernel_enabled("gfx115_kernels"))
            with envs.SGLANG_USE_TLX_GEMM.override("on"):
                self.assertTrue(envs.kernel_enabled("tlx_gemm"))

    def test_overrides_are_per_kernel_and_scoped(self):
        with (
            envs.SGLANG_AITER_UNIFIED_DRAFT_EXTEND.override(True),
            envs.SGLANG_DISABLE_GFX115_KERNELS.override(True),
            envs.SGLANG_USE_TLX_GEMM.override(False),
            envs.SGLANG_KERNEL_OVERRIDES.override(
                "aiter_unified_draft_extend=0, tlx_gemm=1"
            ),
        ):
            self.assertFalse(envs.kernel_enabled("aiter_unified_draft_extend"))
            self.assertFalse(envs.kernel_enabled("gfx115_kernels"))
            self.assertTrue(envs.kernel_enabled("tlx_gemm"))
            with envs.override_kernel("tlx_gemm", False):
                self.assertFalse(envs.kernel_enabled("tlx_gemm"))
                self.assertFalse(envs.kernel_enabled("aiter_unified_draft_extend"))
            self.assertTrue(envs.kernel_enabled("tlx_gemm"))

    def test_invalid_override_restores_previous_selection(self):
        with envs.override_kernel("gfx115_kernels", False):
            for invalid in ("typo=1", "tlx_gemm=2", "tlx_gemm=0,tlx_gemm=1"):
                with self.assertRaisesRegex(ValueError, "SGLANG_KERNEL_OVERRIDES"):
                    with envs.SGLANG_KERNEL_OVERRIDES.override(invalid):
                        validate_env_values()
                self.assertFalse(envs.kernel_enabled("gfx115_kernels"))

    def test_legacy_switches_still_validate_and_export(self):
        name = "SGLANG_DISABLE_GFX115_KERNELS"
        self.assertNotIn(name, vars(type(envs)))
        with envs.SGLANG_DISABLE_GFX115_KERNELS.override("bad"):
            with self.assertRaisesRegex(ValueError, name):
                validate_env_values()
        with envs.SGLANG_DISABLE_GFX115_KERNELS.override("yes"):
            self.assertEqual(environ_module.exportable_env_vars()[name], "yes")

    def test_unrelated_legacy_reads_do_not_recompile_dispatch(self):
        import torch

        @torch.compile(backend="eager", fullgraph=True)
        def run(x):
            return x + 1 if envs.kernel_enabled("tlx_gemm") else x - 1

        with (
            patch.object(environ_module, "_frozen_reads", None),
            patch.object(environ_module, "_legacy_switches", {}),
            envs.SGLANG_KERNEL_OVERRIDES.override(""),
        ):
            x = torch.ones(1)
            expected = run(x)
            envs.SGLANG_DISABLE_GFX115_KERNELS.get()
            with torch.compiler.set_stance("fail_on_recompile"):
                torch.testing.assert_close(run(x), expected)

    def test_raw_write_cannot_replace_a_typed_none(self):
        field = envs.SGLANG_USE_TLX_GEMM
        for frozen in (None, {}):
            with (
                patch.object(environ_module, "_frozen_reads", frozen),
                envs.SGLANG_KERNEL_OVERRIDES.override(""),
                field.override(None),
            ):
                os.environ[field.name] = "1"
                with self.assertRaises(AssertionError):
                    field.get()
                with self.assertRaises(AssertionError):
                    envs.kernel_enabled("tlx_gemm")

    def test_legacy_and_dispatch_reads_share_freeze_and_invalidation(self):
        with (
            patch.object(environ_module, "_frozen_reads", {}),
            envs.SGLANG_KERNEL_OVERRIDES.override(""),
            envs.SGLANG_DISABLE_GFX115_KERNELS.override(""),
        ):
            self.assertTrue(envs.kernel_enabled("gfx115_kernels"))
            os.environ["SGLANG_DISABLE_GFX115_KERNELS"] = "1"
            self.assertFalse(envs.SGLANG_DISABLE_GFX115_KERNELS.get())
            self.assertTrue(envs.kernel_enabled("gfx115_kernels"))
            with envs.SGLANG_DISABLE_GFX115_KERNELS.override(None):
                self.assertIsNone(envs.SGLANG_DISABLE_GFX115_KERNELS.get())
                self.assertTrue(envs.kernel_enabled("gfx115_kernels"))
            self.assertFalse(envs.kernel_enabled("gfx115_kernels"))
            with envs.override_kernel("gfx115_kernels", True):
                self.assertTrue(envs.kernel_enabled("gfx115_kernels"))
            self.assertFalse(envs.kernel_enabled("gfx115_kernels"))


class TestDeprecatedEnvRegistry(unittest.TestCase):
    def _apply(self, old_name, deprecation):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            deprecation.apply(old_name)
        return caught

    def test_removed_env_warns_without_forwarding(self):
        old_name = "SGLANG_TEST_REMOVED_ENV"
        os.environ[old_name] = "1"
        self.addCleanup(os.environ.pop, old_name, None)

        caught = self._apply(old_name, _DeprecatedEnv())
        self.assertIn(f"{old_name} is deprecated", str(caught[0].message))

    def test_moved_dspark_envs_warn_without_forwarding(self):
        for name in DSPARK_MOVED_ENVS:
            for value in ("0", "1"):
                with self.subTest(name=name, value=value):
                    self.assertNotIn(name, vars(type(envs)))
                    deprecation = _DEPRECATED_ENVS[name]
                    self.assertIsNone(deprecation.replacement)
                    with patch.dict(os.environ, {name: value}):
                        caught = self._apply(name, deprecation)
                    self.assertEqual(len(caught), 1)
                    self.assertIn(name, str(caught[0].message))
                    self.assertIn(
                        "Only the NVIDIA megakernel plugin runs this path now; the "
                        "variable has no effect.",
                        str(caught[0].message),
                    )

    def test_renamed_env_forwards_value(self):
        old_name, new_name = "SGLANG_TEST_OLD_ENV", "SGLANG_TEST_NEW_ENV"
        os.environ[old_name] = "abc"
        self.addCleanup(os.environ.pop, old_name, None)
        self.addCleanup(os.environ.pop, new_name, None)

        caught = self._apply(old_name, _DeprecatedEnv(replacement=new_name))
        self.assertIn(new_name, str(caught[0].message))
        self.assertEqual(os.environ[new_name], "abc")

    def test_renamed_env_applies_transform(self):
        old_name, new_name = "SGLANG_TEST_OLD_ENV", "SGLANG_TEST_NEW_ENV"
        os.environ[old_name] = "abc"
        self.addCleanup(os.environ.pop, old_name, None)
        self.addCleanup(os.environ.pop, new_name, None)

        self._apply(old_name, _DeprecatedEnv(replacement=new_name, transform=str.upper))
        self.assertEqual(os.environ[new_name], "ABC")


class TestKeepTritonBlackwellPtxas(unittest.TestCase):
    def test_bundled_assembler_wins_only_over_older_path_release(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PATH=tmp):
            bundled = Path(tmp) / "backends/nvidia/bin/ptxas-blackwell"
            bundled.parent.mkdir(parents=True)

            def install(path, version):
                path.write_text(f"#!/bin/sh\necho 'release {version}' >&2\n")
                path.chmod(0o755)

            install(bundled, "13.3")
            spec = importlib.machinery.ModuleSpec(
                "triton", None, origin=str(Path(tmp) / "__init__.py")
            )
            key = "TRITON_PTXAS_BLACKWELL_PATH"
            with patch.object(importlib.util, "find_spec", return_value=spec):
                for version, expected in [
                    ("13.0", str(bundled)),
                    ("13.4", None),
                    ("unknown", None),
                ]:
                    os.environ.pop(key, None)
                    install(Path(tmp) / "ptxas", version)
                    environ_module.keep_triton_blackwell_ptxas()
                    self.assertEqual(os.environ.get(key), expected)
                os.environ[key] = "custom"
                install(Path(tmp) / "ptxas", "13.0")
                environ_module.keep_triton_blackwell_ptxas()
                self.assertEqual(os.environ[key], "custom")


class TestFreezeEnvReads(unittest.TestCase):
    def test_field_writes_drop_the_memo(self):
        self.addCleanup(setattr, environ_module, "_frozen_reads", None)
        field = envs.SGLANG_TEST_RETRACT
        with envs.SGLANG_OPT_FREEZE_ENV_READS.override(True), field.override(False):
            freeze_env_reads()
            self.assertIs(field.get(), False)
            # Every EnvField write drops the memo (a raw os.environ write would not).
            with field.override(True):
                self.assertIs(field.get(), True)
            self.assertIs(field.get(), False)
            field.set(True)
            self.assertIs(field.get(), True)
            field.clear()
            self.assertIs(field.get(), field.default)


if __name__ == "__main__":
    unittest.main()
