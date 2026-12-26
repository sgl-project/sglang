"""JIT kernels compile against the installed FlashInfer headers, so the dependency
lookup checks the FlashInfer version itself: the startup check only covers the
FlashInfer attention and top-k backends."""

import pathlib
import tempfile
import unittest
from unittest.mock import patch

from sglang.kernels.jit.utils import deps
from sglang.srt.utils import common
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestJitFlashinferHeaderVersion(CustomTestCase):
    def _lookup(self, installed: str):
        with tempfile.TemporaryDirectory() as root:
            data = pathlib.Path(root) / "data"
            for sub in (
                "include",
                "csrc",
                "cutlass/include",
                "cutlass/tools/util/include",
                "spdlog/include",
            ):
                (data / sub).mkdir(parents=True)
            with (
                patch.object(
                    deps, "_find_package_root", return_value=pathlib.Path(root)
                ),
                patch.object(common, "version", return_value=installed),
            ):
                return deps.get_flashinfer_include_paths()

    def test_old_flashinfer_is_refused_with_both_versions_named(self):
        with patch.object(
            common, "_should_skip_kernel_pkg_version_check", return_value=False
        ):
            with self.assertRaises(Exception) as ctx:
                self._lookup("0.6.15")
        message = str(ctx.exception)
        self.assertIn("0.6.15", message)
        self.assertIn(deps.FLASHINFER_MIN_VERSION, message)
        self.assertIn("JIT", message)

    def test_minimum_and_newer_pass(self):
        with patch.object(
            common, "_should_skip_kernel_pkg_version_check", return_value=False
        ):
            for installed in (deps.FLASHINFER_MIN_VERSION, "99.0.0"):
                self.assertEqual(len(self._lookup(installed)), 5)

    def test_skip_flag_is_honoured(self):
        with patch.object(
            common, "_should_skip_kernel_pkg_version_check", return_value=True
        ):
            self.assertEqual(len(self._lookup("0.6.15")), 5)


if __name__ == "__main__":
    unittest.main()
