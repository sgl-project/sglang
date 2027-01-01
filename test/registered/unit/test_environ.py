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
    "SGLANG_ENABLE_DISAGG_DECODE_ASYNC_SEND_METADATA",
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

    def test_k31_dflash_runtime_presets(self):
        for hip in (False, True):
            for gb, mi in ((False, False), (False, True), (True, False), (True, True)):
                with (
                    self.subTest(hip=hip, gb=gb, mi=mi),
                    patch.object(environ_module, "_default_hip", return_value=hip),
                    envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.override(gb),
                    envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION.override(mi),
                ):
                    self.assertEqual(
                        environ_module.k31_dflash_runtime_enabled(), gb or (mi and hip)
                    )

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

    def test_validation_order_and_export_with_unrelated_names(self):
        # Populate in reverse declaration order, with both small and large
        # process environments. Validation still reports the first field.
        for count in (0, len(vars(type(envs)))):
            values = {f"UNRELATED_{i}": "1" for i in range(count)}
            values.update(
                SGLANG_PORT="bad",
                SGLANG_ADMIN_API_KEY="secret",
                SGLANG_WARMUP_TIMEOUT="bad",
            )
            with self.subTest(count=count), patch.dict(os.environ, values, clear=True):
                with self.assertRaisesRegex(ValueError, "SGLANG_WARMUP_TIMEOUT"):
                    validate_env_values()
                os.environ["SGLANG_WARMUP_TIMEOUT"] = ""
                with self.assertRaisesRegex(ValueError, "SGLANG_PORT"):
                    validate_env_values()
                self.assertEqual(
                    environ_module.exportable_env_vars(),
                    {"SGLANG_PORT": "bad", "SGLANG_WARMUP_TIMEOUT": ""},
                )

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

    def test_warning_only_envs_are_not_settings(self):
        for name, deprecation in _DEPRECATED_ENVS.items():
            if deprecation.replacement is not None:
                continue
            with self.subTest(name=name), patch.dict(os.environ, {name: "invalid"}):
                self.assertNotIn(name, vars(type(envs)))
                self.assertNotIn(name, environ_module.exportable_env_vars())
                before = dict(os.environ)
                caught = self._apply(name, deprecation)
                self.assertEqual(os.environ, before)
                self.assertEqual(len(caught), 1)
                self.assertIn(name, str(caught[0].message))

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


class TestDeprecatedEnvFallback(unittest.TestCase):
    """Deprecated alias descriptors must participate consistently in is_set,
    validation, export, clear, override, and frozen reads."""

    def _get_with_warnings(self, field):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = field.get()
        return value, caught

    def test_alias_is_set_set_if_unset_precedence_and_empty_values(self):
        int_field = envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL
        bool_field = envs.SGLANG_OPT_USE_EARLY_PDL_MHC_POST
        str_field = envs.SGLANG_CUSTOM_MEM_POOL

        with patch.dict(os.environ, {int_field.deprecated_name: "64"}, clear=True):
            self.assertTrue(int_field.is_set())
            self.assertFalse(int_field.set_if_unset(128))
            val, caught = self._get_with_warnings(int_field)
            self.assertEqual(val, 64)
            self.assertEqual(len(caught), 1)
            self.assertIs(caught[0].category, FutureWarning)
            val2, caught2 = self._get_with_warnings(int_field)
            self.assertEqual(val2, 64)
            self.assertEqual(caught2, [])

        with patch.dict(
            os.environ,
            {int_field.name: "32", int_field.deprecated_name: "64"},
            clear=True,
        ):
            val, caught = self._get_with_warnings(int_field)
            self.assertEqual(val, 32)
            self.assertEqual(caught, [])

        # Empty canonical value is unset for non-string types, so fallback applies.
        with patch.dict(
            os.environ,
            {int_field.name: "", int_field.deprecated_name: "64"},
            clear=True,
        ):
            val, caught = self._get_with_warnings(int_field)
            self.assertEqual(val, 64)
            self.assertEqual(len(caught), 1)

        # Empty deprecated value is unset for non-string types: no warning, no write.
        for field in (int_field, bool_field):
            with (
                self.subTest(name=field.name),
                patch.dict(os.environ, {field.deprecated_name: ""}, clear=True),
            ):
                self.assertFalse(field.is_set())
                for _ in range(2):
                    val, caught = self._get_with_warnings(field)
                    self.assertEqual(val, field.default)
                    self.assertEqual(caught, [])
                self.assertNotIn(field.name, os.environ)

        # Empty string is a real value for EnvStrWithAlias.
        with patch.dict(os.environ, {str_field.deprecated_name: ""}, clear=True):
            self.assertTrue(str_field.is_set())
            self.assertFalse(str_field.set_if_unset("NVLINK"))
            val, caught = self._get_with_warnings(str_field)
            self.assertEqual(val, "")
            self.assertEqual(len(caught), 1)
            val2, caught2 = self._get_with_warnings(str_field)
            self.assertEqual(val2, "")
            self.assertEqual(caught2, [])

        with patch.dict(
            os.environ,
            {str_field.name: "", str_field.deprecated_name: "NVLINK"},
            clear=True,
        ):
            val, caught = self._get_with_warnings(str_field)
            self.assertEqual(val, "")
            self.assertEqual(caught, [])

    def test_validate_and_export_deprecated_aliases(self):
        int_field = envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL
        bool_field = envs.SGLANG_OPT_USE_EARLY_PDL_MHC_POST
        str_field = envs.SGLANG_CUSTOM_MEM_POOL

        with patch.dict(
            os.environ, {int_field.deprecated_name: "not-an-int"}, clear=True
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                with self.assertRaisesRegex(ValueError, int_field.name):
                    validate_env_values()

        with patch.dict(os.environ, {bool_field.deprecated_name: ""}, clear=True):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                validate_env_values()
            self.assertEqual(caught, [])

        with patch.dict(os.environ, {str_field.deprecated_name: "NVLINK"}, clear=True):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                exported = environ_module.exportable_env_vars()
            self.assertEqual(exported, {str_field.deprecated_name: "NVLINK"})
            self.assertEqual(caught, [])
            self.assertNotIn(str_field.name, os.environ)

    def test_clear_override_and_frozen_reads_with_deprecated_alias(self):
        self.addCleanup(setattr, environ_module, "_frozen_reads", None)
        field = envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL

        with patch.dict(os.environ, {field.deprecated_name: "64"}, clear=True):
            field.clear()
            self.assertFalse(field.is_set())
            self.assertEqual(field.get(), field.default)

        with patch.dict(os.environ, {field.deprecated_name: "64"}, clear=True):
            with field.override(128):
                val, caught = self._get_with_warnings(field)
                self.assertEqual(val, 128)
                self.assertEqual(caught, [])
                with field.override(256):
                    self.assertEqual(field.get(), 256)
                self.assertEqual(field.get(), 128)
            self.assertNotIn(field.name, os.environ)
            self.assertEqual(os.environ.get(field.deprecated_name), "64")

            with field.override(""):
                self.assertFalse(field.is_set())
                val, caught = self._get_with_warnings(field)
                self.assertEqual(val, field.default)
                self.assertEqual(caught, [])
            self.assertEqual(os.environ.get(field.deprecated_name), "64")

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with field.override(128):
                    field.clear()
                    raise RuntimeError("boom")
            self.assertNotIn(field.name, os.environ)
            self.assertEqual(os.environ.get(field.deprecated_name), "64")

        with (
            patch.dict(os.environ, {field.deprecated_name: "64"}, clear=True),
            envs.SGLANG_OPT_FREEZE_ENV_READS.override(True),
        ):
            freeze_env_reads()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                self.assertEqual(field.get(), 64)
            with field.override(128):
                self.assertEqual(field.get(), 128)
            self.assertEqual(field.get(), 64)
            field.clear()
            self.assertEqual(field.get(), field.default)


if __name__ == "__main__":
    unittest.main()
