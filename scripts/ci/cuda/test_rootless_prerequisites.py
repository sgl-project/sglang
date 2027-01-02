"""Exercise rootless system-write boundaries without installing packages or GPUs."""

import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from pathlib import Path

INSTALLER = Path(__file__).with_name("ci_install_dependency.sh")


class TestRootlessSystemPrerequisites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = INSTALLER.read_text()
        cls.functions = "\n".join(
            re.search(rf"^{name}\(\) \{{\n.*?^\}}", source, re.M | re.S)[0]
            for name in ("is_apt_package_installed", "install_apt_packages")
        )

    def install(self, *, rootless, missing="", optional="", apt_status=0):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "calls"
            log.touch()
            env = dict(
                os.environ,
                BASH_ENV="",
                TEST_LOG=str(log),
                MISSING=missing,
                OPTIONAL_DEPS=optional,
                APT_STATUS=str(apt_status),
            )
            env.pop("SGLANG_CI_ROOTLESS", None)
            if rootless is not None:
                env["SGLANG_CI_ROOTLESS"] = rootless
            stubs = r"""
mark_step_done() { :; }
apt-get() { printf '%s\n' "$*" >> "$TEST_LOG"; return "$APT_STATUS"; }
dpkg() {
    case " $MISSING " in *" $2 "*) return 1 ;; esac
    case "$2" in *t64) return 1 ;; esac
    printf 'ii %s installed\n' "$2"
}
"""
            result = subprocess.run(
                [
                    "/bin/bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    self.functions + stubs + "install_apt_packages",
                ],
                env=env,
                text=True,
                capture_output=True,
            )
            return result, log.read_text()

    def test_every_required_package_is_enforced_without_system_installation(self):
        # In particular, the former generic image's seven exceptions are gone.
        for package in (
            "python3-pip",
            "python3-venv",
            "ibverbs-utils",
            "libavcodec-dev",
            "libavformat-dev",
            "libavutil-dev",
            "libswscale-dev",
            "libssl-dev",
        ):
            with self.subTest(package=package):
                result, calls = self.install(rootless="1", missing=package)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(package, result.stdout)
                self.assertEqual(calls, "")

    def test_complete_image_never_invokes_package_manager(self):
        for rootless in (None, "0", "1"):
            with self.subTest(rootless=rootless):
                result, calls = self.install(rootless=rootless)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(calls, "")

    def test_default_callers_retain_missing_package_installation_and_failure(self):
        for rootless in (None, "0"):
            for status in (0, 1):
                with self.subTest(rootless=rootless, status=status):
                    result, calls = self.install(
                        rootless=rootless, missing="libssl-dev", apt_status=status
                    )
                    self.assertEqual(result.returncode == 0, status == 0)
                    self.assertIn("update\n", calls)
                    self.assertIn(
                        "install -y --no-install-recommends libssl-dev", calls
                    )

    def test_diffusion_still_requires_its_additional_numactl_package(self):
        result, calls = self.install(
            rootless="1", optional="diffusion", missing="numactl"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("numactl", result.stdout)
        self.assertEqual(calls, "")


class TestNativeRustArtifactQualification(unittest.TestCase):
    """ABI fixtures prove selection/fallback policy, not loadable GPU extensions."""

    MODULES = (
        "rust_extensions/_server",
        "rust_extensions/_multimodal",
        "rust_extensions/_scheduler",
        "mem_cache/rust_tree_core/mem_cache",
        "mem_cache/rust_tree_core/mem_cache_inspection",
    )

    def qualify(self, *, rootless, missing=None, wrong_abi=False, build_exts="none"):
        source = INSTALLER.read_text()
        function = re.search(
            r"^require_prebuilt_rust_exts\(\) \{\n.*?^\}", source, re.M | re.S
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suffix = (
                ".incompatible.so"
                if wrong_abi
                else sysconfig.get_config_var("EXT_SUFFIX")
            )
            for module in self.MODULES:
                if module == missing:
                    continue
                path = root / "python/sglang/srt" / (module + suffix)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"ABI fixture; not an executable module")
            env_file = root / "github-env"
            env_file.touch()
            env = dict(
                os.environ,
                BASH_ENV="",
                OPTIONAL_DEPS="",
                GITHUB_ENV=str(env_file),
                REAL_PYTHON=sys.executable,
                SGLANG_BUILD_RUST_EXTS=build_exts,
                SGLANG_RUST_BUILD_MODE="never",
            )
            env.pop("SGLANG_CI_ROOTLESS", None)
            if rootless is not None:
                env["SGLANG_CI_ROOTLESS"] = rootless
            stubs = '\nmark_step_done() { :; }\npython3() { "$REAL_PYTHON" "$@"; }\n'
            body = (
                function
                + stubs
                + 'require_prebuilt_rust_exts\nprintf "exts=%s;mode=%s\\n" "$SGLANG_BUILD_RUST_EXTS" "$SGLANG_RUST_BUILD_MODE"\n'
            )
            result = subprocess.run(
                ["/bin/bash", "-euo", "pipefail", "-c", body],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
            )
            return result, env_file.read_text()

    def test_rootless_missing_or_wrong_abi_artifacts_fail_without_source_fallback(self):
        cases = [{"missing": name} for name in self.MODULES] + [{"wrong_abi": True}]
        for case in cases:
            with self.subTest(case=case):
                result, exported = self.qualify(rootless="1", **case)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("source-build fallback is disabled", result.stdout)
                self.assertNotIn("SGLANG_RUST_BUILD_MODE=auto", exported)

    def test_default_callers_retain_source_fallback_for_missing_artifacts(self):
        for rootless in (None, "0"):
            with self.subTest(rootless=rootless):
                result, exported = self.qualify(
                    rootless=rootless, missing=self.MODULES[0]
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("exts=;mode=auto", result.stdout)
                self.assertIn("SGLANG_RUST_BUILD_MODE=auto", exported)

    def test_complete_native_artifact_set_keeps_compilation_disabled(self):
        result, exported = self.qualify(rootless="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exts=none;mode=never", result.stdout)
        self.assertEqual(exported, "")

    def test_rootless_missing_artifact_selection_flags_fail(self):
        result, _ = self.qualify(rootless="1", build_exts="")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires downloaded Rust artifacts", result.stdout)


if __name__ == "__main__":
    unittest.main()
