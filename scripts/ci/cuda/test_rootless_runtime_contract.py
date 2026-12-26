"""CPU-only private-cache, hardware-preflight and installer-isolation checks."""

import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    "rootless_contract", ROOT / "rootless_runtime_contract.py"
)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


class TestSharedHubPrivateGeneratedCaches(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name).resolve()
        self.private = tempfile.TemporaryDirectory(
            prefix="sglang-rootless.", dir="/tmp"
        )
        self.work = Path(self.private.name).resolve()
        self.hub = self.base / "shared/hub"
        self.repo = self.hub / "models--Qwen--Qwen3-8B"
        self.revision = "a" * 40
        self.snapshot = self.repo / "snapshots" / self.revision
        self.snapshot.mkdir(parents=True)
        (self.repo / "refs").mkdir()
        (self.repo / "refs/main").write_text(self.revision)
        files = {
            name: b"fixture"
            for name in (
                "config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "vocab.json",
                "merges.txt",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            )
        }
        files["model.safetensors.index.json"] = json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        ).encode()
        blobs = self.repo / "blobs"
        blobs.mkdir()
        for name, data in files.items():
            target = blobs / name
            target.write_bytes(data)
            (self.snapshot / name).symlink_to(target)
        self.toolchain_paths = {
            name: str(self.base / "image-tools" / name)
            for name in contract.IMAGE_TOOLCHAIN_PATHS
        }
        for path in self.toolchain_paths.values():
            Path(path).mkdir(parents=True)
        self.toolchain_patch = patch.object(
            contract, "IMAGE_TOOLCHAIN_PATHS", self.toolchain_paths
        )
        self.toolchain_patch.start()
        self.github_env = self.base / "github-env"
        self.github_path = self.base / "github-path"
        self.github_env.touch()
        self.github_path.touch()
        self.env = {
            "GITHUB_ENV": str(self.github_env),
            "GITHUB_PATH": str(self.github_path),
            "RUNNER_TEMP": str(self.base),
            "HF_HOME": str(self.hub.parent),
            "HF_HUB_CACHE": str(self.hub),
            "HOME": "/unchanged/home",
        }
        original_stat = Path.stat

        def owned_stat(path, **kwargs):
            values = list(original_stat(path, **kwargs))
            values[4] = 1001
            return os.stat_result(values)

        original_statvfs = os.statvfs

        def readonly_shared(path):
            if Path(path).resolve().is_relative_to(self.hub):
                return SimpleNamespace(f_flag=os.ST_RDONLY)
            return original_statvfs(path)

        self.uid_patch = patch.object(contract.os, "getuid", return_value=1001)
        self.owner_patch = patch.object(Path, "stat", owned_stat)
        self.ro_patch = patch.object(
            contract.os, "statvfs", side_effect=readonly_shared
        )
        self.uid_patch.start()
        self.owner_patch.start()
        self.ro_patch.start()
        self.native_paths = {
            name: self.base / path.name
            for name, path in contract.NATIVE_TMP_PATHS.items()
        }
        self.path_patch = patch.object(contract, "NATIVE_TMP_PATHS", self.native_paths)
        self.path_patch.start()

    def tearDown(self):
        self.toolchain_patch.stop()
        self.path_patch.stop()
        self.ro_patch.stop()
        self.owner_patch.stop()
        self.uid_patch.stop()
        self.private.cleanup()
        self.temp.cleanup()

    def prepare(self, **overrides):
        contract.prepare(str(self.work), self.env | overrides)
        values = dict(
            line.split("=", 1) for line in self.github_env.read_text().splitlines()
        )
        return self.env | values

    def cache_fingerprint(self):
        return {
            str(p.relative_to(self.hub)): (
                p.lstat().st_mode,
                p.lstat().st_size,
                (
                    os.readlink(p)
                    if p.is_symlink()
                    else (
                        hashlib.sha256(p.read_bytes()).hexdigest()
                        if p.is_file()
                        else None
                    )
                ),
            )
            for p in self.hub.rglob("*")
        }

    def test_prepare_splits_source_and_generated_paths_without_changing_source_or_home(
        self,
    ):
        before = self.cache_fingerprint()
        env = self.prepare(DEFAULT_MODEL_CACHE_DIR="/old", HF_DATASETS_OFFLINE="1")
        contract.validate_environment(env)
        self.assertEqual(env["HOME"], "/unchanged/home")
        self.assertFalse(
            any(
                line.startswith("HOME=")
                for line in self.github_env.read_text().splitlines()
            )
        )
        for name, relative in contract.PRIVATE_PATHS.items():
            self.assertEqual(env[name], str(self.work / relative))
        for name in contract.SHARED_HUB_VARIABLES:
            self.assertEqual(env[name], str(self.hub))
        for name, value in contract.REQUIRED_FLAGS.items():
            self.assertEqual(env[name], value)
        self.assertEqual(env["DEFAULT_MODEL_CACHE_DIR"], "")
        self.assertEqual(env["HF_DATASETS_OFFLINE"], "")
        self.assertEqual(before, self.cache_fingerprint())

    def test_image_toolchains_survive_preparation_and_generated_files_stay_private(
        self,
    ):
        sentinels = []
        for directory in self.toolchain_paths.values():
            sentinel = Path(directory) / "installed-toolchain"
            sentinel.write_text("preinstalled")
            sentinels.append(sentinel)
        env = self.prepare(CARGO_HOME="/old", RUSTUP_HOME="/old")
        self.assertEqual(env["USE_VENV"], "0")
        for name, expected in self.toolchain_paths.items():
            self.assertEqual(env[name], expected)
        self.assertTrue(all(p.read_text() == "preinstalled" for p in sentinels))
        with self.assertRaisesRegex(ValueError, "CARGO_HOME"):
            contract.validate_environment(env | {"CARGO_HOME": str(self.work)})
        with self.assertRaisesRegex(ValueError, "USE_VENV=0"):
            contract.validate_environment(env | {"USE_VENV": "1"})

    def test_managed_python_executable_links_are_private_and_persisted(self):
        inherited = self.base / "outside-python-bin"
        inherited.mkdir()
        sentinel = inherited / "keep"
        sentinel.write_text("unchanged")
        env = {
            "UV_PYTHON_BIN_DIR": str(inherited),
            **self.prepare(UV_PYTHON_BIN_DIR=str(inherited)),
        }
        expected = self.work / "python-bin"
        self.assertEqual(env["UV_PYTHON_BIN_DIR"], str(expected))
        self.assertTrue(expected.is_dir())
        self.assertIn(f"UV_PYTHON_BIN_DIR={expected}\n", self.github_env.read_text())
        result = subprocess.run(
            [
                "/bin/bash",
                "-euo",
                "pipefail",
                "-c",
                'source "$WORK_ROOT/env.sh"; test "$UV_PYTHON_BIN_DIR" = "$WORK_ROOT/python-bin"; test "$HOME" = /unchanged/home',
            ],
            env=dict(
                os.environ,
                **self.env,
                WORK_ROOT=str(self.work),
                UV_PYTHON_BIN_DIR=str(inherited),
                BASH_ENV="",
            ),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.assertRaisesRegex(ValueError, "UV_PYTHON_BIN_DIR"):
            contract.validate_environment(env | {"UV_PYTHON_BIN_DIR": str(inherited)})
        self.assertEqual(sentinel.read_text(), "unchanged")
        self.assertEqual(list(inherited.iterdir()), [sentinel])

    def test_tvm_build_cache_overrides_inherited_path_in_shell_and_actions(self):
        # TVM-FFI uses its own cache variable, not XDG_CACHE_HOME. A stale
        # image value must not direct compiler outputs outside the job root.
        inherited = self.base / "outside-tvm-cache"
        inherited.mkdir()
        sentinel = inherited / "keep"
        sentinel.write_text("unchanged")
        before = self.cache_fingerprint()
        env = self.prepare(TVM_FFI_CACHE_DIR=str(inherited))
        result = subprocess.run(
            [
                "/bin/bash",
                "-euo",
                "pipefail",
                "-c",
                'source "$WORK_ROOT/env.sh"; printf compiled > "$TVM_FFI_CACHE_DIR/build-output"',
            ],
            env=dict(
                os.environ,
                **self.env,
                WORK_ROOT=str(self.work),
                TVM_FFI_CACHE_DIR=str(inherited),
                BASH_ENV="",
            ),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = Path(env["TVM_FFI_CACHE_DIR"]) / "build-output"
        self.assertTrue(output.is_relative_to(self.work))
        self.assertEqual(output.read_text(), "compiled")
        self.assertEqual(list(inherited.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_text(), "unchanged")
        self.assertEqual(before, self.cache_fingerprint())
        self.assertEqual(env["HOME"], self.env["HOME"])
        with self.assertRaisesRegex(ValueError, "TVM_FFI_CACHE_DIR"):
            contract.validate_environment(env | {"TVM_FFI_CACHE_DIR": str(inherited)})

    def test_shell_and_actions_environments_keep_shared_source_and_offline_flags(self):
        self.prepare()
        result = subprocess.run(
            [
                "/bin/bash",
                "-euo",
                "pipefail",
                "-c",
                'source "$WORK_ROOT/env.sh"; test -z "${DEFAULT_MODEL_CACHE_DIR+x}"; test "$HF_HUB_OFFLINE" = 1; test "$HF_HUB_CACHE" = "$SHARED"; test "$TMPDIR" = "$WORK_ROOT/tmp"; test "$HOME" = /unchanged/home',
            ],
            env=dict(
                os.environ,
                **self.env,
                WORK_ROOT=str(self.work),
                SHARED=str(self.hub),
                DEFAULT_MODEL_CACHE_DIR="/old",
                BASH_ENV="",
            ),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_absent_or_writable_hub_fails_before_private_mkdir(self):
        for overrides in (
            {"HF_HOME": "", "HF_HUB_CACHE": ""},
            {"HF_HUB_CACHE": str(self.base / "missing")},
        ):
            with (
                self.subTest(overrides=overrides),
                self.assertRaises((ValueError, FileNotFoundError)),
            ):
                self.prepare(**overrides)
            self.assertEqual(list(self.work.iterdir()), [])
        with patch.object(
            contract.os, "statvfs", return_value=SimpleNamespace(f_flag=0)
        ):
            with self.assertRaisesRegex(ValueError, "read-only"):
                self.prepare()
        self.assertEqual(list(self.work.iterdir()), [])

    def test_hf_home_only_discovery_preserves_existing_hub(self):
        env = self.prepare(HF_HUB_CACHE="")
        self.assertEqual(env["HF_HUB_CACHE"], str(self.hub))

    def test_canonical_hub_wins_then_aligns_legacy_aliases(self):
        env = self.prepare(
            HUGGINGFACE_HUB_CACHE=str(self.base / "irrelevant"),
            HF_HOME=str(self.base / "old-home"),
            TRANSFORMERS_CACHE="/old",
        )
        for name in contract.SHARED_HUB_VARIABLES:
            self.assertEqual(env[name], str(self.hub))

    def test_legacy_hub_precedes_hf_home_when_canonical_unset(self):
        env = self.prepare(
            HF_HUB_CACHE="", HUGGINGFACE_HUB_CACHE=str(self.hub), HF_HOME="/irrelevant"
        )
        self.assertEqual(env["HF_HUB_CACHE"], str(self.hub))

    def test_fast_tokenizer_does_not_require_optional_vocab_and_merges(self):
        for name in ("vocab.json", "merges.txt"):
            (self.snapshot / name).unlink()
        contract.validate_environment(self.prepare())

    def test_invalid_root_fails_before_mkdir(self):
        invalid = self.base / "invalid"
        invalid.mkdir()
        with self.assertRaisesRegex(ValueError, "/tmp/sglang-rootless"):
            contract.prepare(str(invalid), self.env)
        self.assertEqual(list(invalid.iterdir()), [])

    def test_missing_ref_or_shard_fails_without_alternate_snapshot(self):
        for path in (
            self.repo / "refs/main",
            self.snapshot / "model-00001-of-00002.safetensors",
        ):
            target = path.with_name(path.name + ".saved")
            path.rename(target)
            with self.subTest(path=path), self.assertRaises(FileNotFoundError):
                self.prepare()
            target.rename(path)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_escaped_or_writable_resolved_target_is_rejected(self):
        target = self.snapshot / "config.json"
        target.unlink()
        outside = self.base / "outside"
        outside.write_text("do not use")
        target.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.prepare()
        self.assertEqual(outside.read_text(), "do not use")
        target.unlink()
        target.symlink_to(self.repo / "blobs/config.json")
        original = contract.os.statvfs.side_effect
        with patch.object(
            contract.os,
            "statvfs",
            side_effect=lambda p: (
                SimpleNamespace(f_flag=0)
                if Path(p).name == "config.json"
                else original(p)
            ),
        ):
            with self.assertRaisesRegex(ValueError, "read-only"):
                self.prepare()

    def test_environment_rejects_private_hub_alias_or_disabled_guard(self):
        env = self.prepare()
        for override in (
            {"HF_HUB_CACHE": str(self.work)},
            {"SGLANG_HF_CACHE_READ_ONLY": "0"},
            {"HF_HUB_OFFLINE": "0"},
            {"RUNNER_TEMP": str(self.hub)},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                contract.validate_environment(env | override)

    def test_cross_repository_asset_and_snapshot_directory_symlink_are_rejected(self):
        other = self.hub / "models--Other--model"
        other.mkdir()
        (other / "config.json").write_text("other model")
        config = self.snapshot / "config.json"
        config.unlink()
        config.symlink_to(other / "config.json")
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.prepare()
        config.unlink()
        config.symlink_to(self.repo / "blobs/config.json")
        saved = self.snapshot.with_name("saved")
        self.snapshot.rename(saved)
        self.snapshot.symlink_to(saved)
        with self.assertRaisesRegex(ValueError, "snapshot must not be a symlink"):
            self.prepare()

    def test_shard_inspection_is_bounded(self):
        index = self.repo / "blobs/model.safetensors.index.json"
        index.write_text(
            json.dumps(
                {"weight_map": {str(i): f"shard-{i}.safetensors" for i in range(1025)}}
            )
        )
        with self.assertRaisesRegex(ValueError, "shard count"):
            self.prepare()

    def test_observer_reports_current_default_ref_without_loaded_revision_claim(self):
        env = self.prepare()
        observed = contract.observe_cache(env)
        self.assertEqual(
            observed["source_observed"]["revision_observed"], self.revision
        )
        self.assertIsNone(observed["source_observed"]["requested_revision"])
        self.assertFalse(observed["default_ref_changed"])
        self.assertIn("not proof", observed["interpretation"])
        new = "b" * 40
        new_snapshot = self.repo / "snapshots" / new
        new_snapshot.mkdir()
        for path in self.snapshot.iterdir():
            (new_snapshot / path.name).symlink_to(path.resolve())
        (self.repo / "refs/main").write_text(new)
        self.assertTrue(contract.observe_cache(env)["default_ref_changed"])

    def test_existing_native_dataset_or_report_fails_without_modification(self):
        env = self.prepare()
        for path in self.native_paths.values():
            path.write_text("do not reuse")
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(ValueError, "refusing reuse/overwrite"),
            ):
                contract.before_suite(env)
            self.assertEqual(path.read_text(), "do not reuse")
            path.unlink()
        self.assertNotIn("SGLANG_CI_NATIVE_TMP_CHECKED=1", self.github_env.read_text())

    def test_native_dataset_provenance_requires_absence_gate(self):
        env = self.prepare()
        self.assertFalse(contract.observe_cache(env)["native_tmp"]["observed"])
        self.assertTrue(contract.before_suite(env)["native_tmp_paths_absent"])
        # Sourcing private paths for the test must not reset the successful
        # absence-check marker persisted by the preceding Actions step.
        sourced = subprocess.run(
            [
                "/bin/bash",
                "-euo",
                "pipefail",
                "-c",
                'source "$WORK_ROOT/env.sh"; test "$SGLANG_CI_NATIVE_TMP_CHECKED" = 1',
            ],
            env=dict(
                os.environ,
                BASH_ENV="",
                WORK_ROOT=str(self.work),
                SGLANG_CI_NATIVE_TMP_CHECKED="1",
            ),
            capture_output=True,
            text=True,
        )
        self.assertEqual(sourced.returncode, 0, sourced.stderr)
        data = b'{"question":"fixture","answer":"1"}\n'
        self.native_paths["dataset"].write_bytes(data)
        observed = contract.observe_cache(env | {"SGLANG_CI_NATIVE_TMP_CHECKED": "1"})
        self.assertEqual(
            observed["native_tmp"]["dataset"]["sha256"],
            hashlib.sha256(data).hexdigest(),
        )


class TestRootlessInstallerIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "ci_install_dependency.sh").read_text()

    def function(self, name):
        return re.search(rf"^{name}\(\) \{{\n.*?^\}}", self.source, re.M | re.S)[0]

    def shell(self, source, mode="1"):
        env = dict(os.environ, BASH_ENV="", SGLANG_CI_ROOTLESS=mode)
        return subprocess.run(
            ["/bin/bash", "-euo", "pipefail", "-c", source],
            env=env,
            text=True,
            capture_output=True,
        )

    def test_rootless_missing_gdrcopy_never_installs_system_packages(self):
        mocks = r"""
mark_step_done() { :; }
nvidia-smi() { printf 'GPU\nGPU\nGPU\nGPU\n'; }
ldconfig() { return 1; }
apt-get() { echo FORBIDDEN_APT; return 98; }
"""
        result = self.shell(
            self.function("query_nvidia_smi")
            + "\n"
            + self.function("install_gdrcopy")
            + mocks
            + "install_gdrcopy\n"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must provide libgdrapi", result.stdout)
        self.assertNotIn("FORBIDDEN_APT", result.stdout)

    def test_model_cleanup_only_remains_on_host_path(self):
        mocks = "\nmark_step_done() { :; }\nbash() { echo HOST_CACHE_CLEANUP; }\nSCRIPT_DIR=/fixture\n"
        for mode in ("0", "1"):
            result = self.shell(
                self.function("prepare_runner") + mocks + "prepare_runner\n", mode
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual("HOST_CACHE_CLEANUP" in result.stdout, mode == "0")

    def test_rootless_main_skips_host_process_shm_and_driver_cleanup(self):
        function = self.function("main")
        names = re.findall(r"^    (\w+)(?: |$)", function, re.M)
        names += [
            "kill_existing_processes",
            "cleanup_stale_shm",
            "repair_stale_nvidia_dkms",
        ]
        mocks = "\nSCRIPT_DIR=/fixture\nUV_VENV_COMPLETE_MARKER=\npython3() { echo CONTRACT_CHECK; }\n"
        mocks += "\n".join(
            f"{name}() {{ echo {name}; }}"
            for name in set(names)
            if name not in ("if", "fi")
        )
        for mode in ("0", "1"):
            result = self.shell(function + mocks + "\nmain\n", mode)
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in (
                "kill_existing_processes",
                "cleanup_stale_shm",
                "repair_stale_nvidia_dkms",
            ):
                self.assertEqual(name in result.stdout, mode == "0")
            self.assertEqual("CONTRACT_CHECK" in result.stdout, mode == "1")
            self.assertIn("install_msa", result.stdout)
            self.assertIn("verify_imports", result.stdout)

    def test_missing_rootless_environment_fails_before_install(self):
        mocks = "\nSCRIPT_DIR=/fixture\npython3() { echo INVALID_CONTRACT; return 99; }\nconfigure_environment() { echo FORBIDDEN_INSTALL; }\n"
        result = self.shell(self.function("main") + mocks + "\nmain\n")
        self.assertEqual(result.returncode, 99)
        self.assertNotIn("FORBIDDEN_INSTALL", result.stdout)

    def test_child_fallback_flags_reach_verifier_and_later_shells(self):
        wrapper = (ROOT / "ci_install_dependency_rootless.sh").read_text()
        block = re.search(
            r"^for name in SGLANG_BUILD_RUST_EXTS .*?^done", wrapper, re.M | re.S
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            github_env = root / "github-env"
            github_env.write_text(
                "SGLANG_BUILD_RUST_EXTS=none\nSGLANG_RUST_BUILD_MODE=never\nSGLANG_BUILD_RUST_EXTS=\nSGLANG_RUST_BUILD_MODE=auto\nRUSTUP_TOOLCHAIN=1.92\n"
            )
            venv = root / "venv"
            venv.mkdir()
            (venv / "env.sh").touch()
            env = dict(
                os.environ,
                BASH_ENV="",
                GITHUB_ENV=str(github_env),
                SGLANG_CI_VENV_PATH=str(venv),
                SGLANG_BUILD_RUST_EXTS="none",
                SGLANG_RUST_BUILD_MODE="never",
            )
            body = (
                block
                + '\nprintf "mode=%s;exts=%s;toolchain=%s\\n" "$SGLANG_RUST_BUILD_MODE" "$SGLANG_BUILD_RUST_EXTS" "$RUSTUP_TOOLCHAIN"\n'
            )
            result = subprocess.run(
                ["/bin/bash", "-euo", "pipefail", "-c", body],
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mode=auto;exts=;toolchain=1.92", result.stdout)
            self.assertIn(
                "export SGLANG_RUST_BUILD_MODE=auto", (venv / "env.sh").read_text()
            )


class TestDeliveredRustArtifactProvenance(unittest.TestCase):
    def test_imported_modules_must_match_delivered_checkout_paths_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            suffix = sysconfig.get_config_var("EXT_SUFFIX")
            for name in contract.NATIVE_RUST_MODULES:
                path = root / "python" / (name.replace(".", "/") + suffix)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"artifact fixture: " + name.encode())
                paths[name] = str(path)
            delivered = contract.snapshot_rust_artifacts(root)
            self.assertEqual(
                contract.verify_imported_rust_artifacts(delivered, paths), delivered
            )
            name = contract.NATIVE_RUST_MODULES[0]
            path = Path(paths[name])
            replacement = root / "other-source.so"
            replacement.write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "differs"):
                contract.verify_imported_rust_artifacts(
                    delivered, paths | {name: str(replacement)}
                )
            path.write_bytes(b"silently rebuilt replacement")
            with self.assertRaisesRegex(ValueError, "differs"):
                contract.verify_imported_rust_artifacts(delivered, paths)


class TestRootlessCleanup(unittest.TestCase):
    def run_cleanup(self, work, image):
        script = (ROOT / "ci_cleanup_rootless.sh").read_text()
        body = script.split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON", 1)[0]
        original_stat = Path.stat

        def owned_stat(path, **kwargs):
            values = list(original_stat(path, **kwargs))
            values[4] = 1001
            return os.stat_result(values)

        with (
            patch.dict(
                os.environ,
                SGLANG_CI_ROOTLESS_WORK_ROOT=str(work),
                SGLANG_CI_VENV_PATH=str(image),
            ),
            patch("os.getuid", return_value=1001),
            patch.object(Path, "stat", owned_stat),
            redirect_stdout(io.StringIO()),
        ):
            exec(compile(body, "ci_cleanup_rootless.sh", "exec"), {})

    def test_cleanup_removes_only_private_work_root_and_retains_image_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "image-venv"
            image.mkdir()
            sentinel = image / "installed-package"
            sentinel.write_text("preserved")
            work = Path(tempfile.mkdtemp(prefix="sglang-rootless.", dir="/tmp"))
            (work / "generated").write_text("temporary")
            self.run_cleanup(work, image)
            self.assertFalse(work.exists())
            self.assertEqual(sentinel.read_text(), "preserved")

    def test_cleanup_rejects_path_outside_job_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            sentinel = work / "do-not-delete"
            sentinel.write_text("preserved")
            with self.assertRaisesRegex(SystemExit, "Refusing cleanup"):
                self.run_cleanup(work, "/opt/sglang-ci-py3.12")
            self.assertEqual(sentinel.read_text(), "preserved")


class TestTopologyPrerequisites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        probe_spec = importlib.util.spec_from_file_location(
            "gb300_probe", ROOT / "probe_gb300_capabilities.py"
        )
        cls.probe = importlib.util.module_from_spec(probe_spec)
        probe_spec.loader.exec_module(cls.probe)

    def run_probe(self, count, name="NVIDIA GB300", numactl=True):
        fake = SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetCount=lambda: count,
            nvmlDeviceGetHandleByIndex=lambda index: index,
            nvmlDeviceGetName=lambda handle: name,
        )
        output = io.StringIO()
        with (
            patch.dict(sys.modules, pynvml=fake),
            patch.object(self.probe.ctypes, "CDLL"),
            patch.object(
                self.probe.shutil,
                "which",
                return_value="/usr/bin/numactl" if numactl else None,
            ),
            patch.object(
                self.probe.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="NUMA hardware fixture"),
            ),
            patch.object(self.probe.Path, "glob", return_value=[]),
            redirect_stdout(output),
        ):
            self.probe.check_topology()
        return json.loads(output.getvalue())

    def test_four_nvml_gb300_devices_report_prerequisites_only(self):
        result = self.run_probe(4)
        self.assertEqual(result["nvml_gpu_count"], 4)
        self.assertIn("native VMM", result["interpretation"])

    def test_missing_optional_numactl_is_recorded_without_claiming_numa_binding(self):
        result = self.run_probe(4, numactl=False)
        self.assertIn("numactl absent", result["numactl_hardware"])
        self.assertIn("native", result["interpretation"])

    def test_rack_visible_nvml_or_wrong_pool_fails_before_unexpected_skip(self):
        for count, name in ((8, "NVIDIA GB300"), (4, "NVIDIA B200")):
            with (
                self.subTest(count=count, name=name),
                self.assertRaises(AssertionError),
            ):
                self.run_probe(count, name)


if __name__ == "__main__":
    unittest.main()
