import os
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "scripts/ci/cuda/ci_install_dependency.sh").read_text()


def function(name):
    return re.search(rf"^{name}\(\) \{{\n.*?^\}}", SOURCE, re.M | re.S)[0] + "\n"


# Run the installer's real functions against a fake nvidia-smi on PATH. Every
# fake reports fewer than 4 GPUs, so install_gdrcopy stops before installing.
SCRIPT = (
    function("query_nvidia_smi")
    + function("detect_host")
    + function("install_gdrcopy")
    + """
mark_step_done() { :; }
detect_host
install_gdrcopy
"""
)


class TestNvidiaSmiTimeout(unittest.TestCase):
    def run_installer(self, fake_nvidia_smi):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        bin_dir = Path(tmp.name)
        if fake_nvidia_smi is not None:
            fake = bin_dir / "nvidia-smi"
            fake.write_text("#!/bin/bash\n" + fake_nvidia_smi)
            fake.chmod(0o755)
        env = dict(
            os.environ,
            BASH_ENV="",
            PATH=f"{bin_dir}:/usr/bin:/bin",
            NVIDIA_SMI_TIMEOUT_S="2",
            RUNNER_NAME="5090-test-runner-0",
        )
        for name in ("IS_BLACKWELL", "INSTALL_GDRCOPY", "USE_UV"):
            env.pop(name, None)
        start = time.monotonic()
        result = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", SCRIPT + "echo DONE\n"],
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        return result, time.monotonic() - start

    def test_hung_nvidia_smi_fails_fast_with_clear_error(self):
        result, elapsed = self.run_installer("exec sleep 300\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(elapsed, 30)
        self.assertIn("::error::Unhealthy runner 5090-test-runner-0", result.stderr)
        self.assertIn("--query-gpu=compute_cap", result.stderr)
        self.assertNotIn("IS_BLACKWELL=", result.stdout)

    def test_healthy_nvidia_smi_detects_blackwell_and_gpu_count(self):
        script = (
            'case "$1" in\n'
            "  --query-gpu=compute_cap) printf '12.0\\n12.0\\n' ;;\n"
            "  --query-gpu=name) printf 'GPU\\nGPU\\n' ;;\n"
            "esac\n"
        )
        result, _ = self.run_installer(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IS_BLACKWELL=1 (auto-detected", result.stdout)
        self.assertIn("2-GPU runner", result.stdout)
        self.assertIn("Skipping GDRCopy install", result.stdout)

    def test_failing_nvidia_smi_is_treated_as_no_gpu(self):
        result, _ = self.run_installer("echo boom >&2\nexit 9\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IS_BLACKWELL=0 (auto-detected", result.stdout)
        self.assertIn("0-GPU runner", result.stdout)

    @unittest.skipIf(
        any(Path(d, "nvidia-smi").exists() for d in ("/usr/bin", "/bin")),
        "host has a system nvidia-smi",
    )
    def test_missing_nvidia_smi_is_treated_as_no_gpu(self):
        result, _ = self.run_installer(None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IS_BLACKWELL=0 (auto-detected", result.stdout)
        self.assertIn("0-GPU runner", result.stdout)


if __name__ == "__main__":
    unittest.main()
