import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class TestDiffusionRustGate(unittest.TestCase):
    def test_build_gate(self):
        jobs = yaml.safe_load((ROOT / ".github/workflows/pr-test.yml").read_text())[
            "jobs"
        ]
        build_jobs = (
            "rust-ext-build",
            "rust-ext-build-aarch64",
            "sgl-router-build",
            "sgl-router-build-aarch64",
        )
        for name in build_jobs:
            for event in ("pull_request_target", "schedule", "workflow_dispatch"):
                for main, jit, kernel, diffusion, vlm in (
                    (False, False, False, True, False),
                    (True, False, False, True, False),
                    (False, True, False, True, False),
                    (False, False, True, True, False),
                    (False, False, False, True, True),
                    (False, False, False, False, True),
                    (False, False, False, False, False),
                ):
                    with self.subTest(
                        job=name, event=event, flags=(main, jit, kernel, diffusion, vlm)
                    ):
                        expression = jobs[name]["if"]
                        values = {
                            "github.event_name": event,
                            "needs.check-changes.result": "success",
                            "needs.call-gate.result": "success",
                            "needs.call-gate.outputs.opted-in": "true",
                            "needs.check-changes.outputs.main_package": str(
                                main
                            ).lower(),
                            "needs.check-changes.outputs.jit_kernel": str(jit).lower(),
                            "needs.check-changes.outputs.sgl_kernel": str(
                                kernel
                            ).lower(),
                            "needs.check-changes.outputs.multimodal_gen": str(
                                diffusion
                            ).lower(),
                            "needs.check-changes.outputs.vlm": str(vlm).lower(),
                        }
                        for key, value in values.items():
                            expression = expression.replace(key, repr(value))
                        expression = expression.replace("!cancelled()", "True")
                        expression = expression.replace("&&", " and ").replace(
                            "||", " or "
                        )
                        actual = eval(
                            " ".join(expression.split()), {"__builtins__": {}}
                        )
                        if name == "rust-ext-build":
                            expected = (
                                event != "pull_request_target"
                                or not diffusion
                                or main
                                or jit
                                or kernel
                                or vlm
                            )
                        else:
                            expected = event != "pull_request_target" or main or kernel
                        self.assertEqual(actual, expected)

        caller = jobs["call-multimodal-gen-tests"]
        self.assertNotIn("rust-ext-build", caller["needs"])
        self.assertNotIn("rust_ext_artifact", caller["with"])
        for workflow in ("pr-test-multimodal-gen.yml", "_diffusion-pr-test-stage.yml"):
            with self.subTest(workflow=workflow):
                callee = (ROOT / ".github/workflows" / workflow).read_text()
                self.assertNotIn("download-rust-ext", callee)
                self.assertNotIn("rust_ext_artifact", callee)

    def test_installer_preserves_srt_fallback(self):
        source = (ROOT / "scripts/ci/cuda/ci_install_dependency.sh").read_text()
        # exercise the actual installer functions, replacing only package-manager I/O
        functions = "\n".join(
            re.search(rf"^{name}\(\) \{{\n.*?^\}}", source, re.M | re.S)[0]
            for name in (
                "bootstrap_uv",
                "configure_environment",
                "require_prebuilt_rust_exts",
                "setup_cargo_cache",
            )
        )
        for extra, expected in (("diffusion", "none:never"), ("", ":auto")):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                script = (
                    functions
                    + """
mark_step_done() { :; }
# python3 must be a file, not a function, so the venv's copy wins on PATH.
mkdir bin
printf '#!/bin/sh\\nif [ "$1" = "-c" ]; then echo .test.so; fi\\n' > bin/python3
chmod +x bin/python3
PATH="$PWD/bin:$PATH"
uv() {
    if [ "$1" = venv ]; then
        mkdir -p "$2/bin"
        cp bin/python3 "$2/bin/python3"
        printf 'VIRTUAL_ENV=%s\\nPATH=%s/bin:$PATH\\n' "$2" "$2" > "$2/bin/activate"
    fi
}
pip() { :; }
configure_environment "$1"
require_prebuilt_rust_exts
if [ "$1" = diffusion ]; then setup_cargo_cache; fi
printf 'RESULT=%s:%s\n' "$SGLANG_BUILD_RUST_EXTS" "$SGLANG_RUST_BUILD_MODE"
rm -rf "$UV_VENV"
"""
                )
                env = dict(
                    os.environ,
                    GITHUB_EVENT_NAME="pull_request_target",
                    GITHUB_ENV=f"{tmp}/env",
                    GITHUB_PATH=f"{tmp}/path",
                    RUNNER_TEMP=tmp,
                    # Never let a failing test touch the runner's real /opt venv.
                    USE_VENV="1",
                    SGLANG_BUILD_RUST_EXTS="none",
                    SGLANG_RUST_BUILD_MODE="never",
                )
                # exercise the installer default independently of the host's CUDA setting
                env.pop("CU_VERSION", None)
                result = subprocess.run(
                    ["bash", "-eu", "-c", script, "test", extra],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn(f"RESULT={expected}", result.stdout)
                job_env = dict(
                    line.split("=", 1)
                    for line in Path(env["GITHUB_ENV"]).read_text().splitlines()
                )
                self.assertEqual(job_env["CU_VERSION"], "cu134")
                self.assertEqual(job_env["USE_VENV"], "1")
                self.assertRegex(job_env["VIRTUAL_ENV"], r"^/tmp/sglang-ci-[^/]+$")
                self.assertEqual(job_env["SGLANG_CI_VENV_PATH"], job_env["VIRTUAL_ENV"])
                if extra == "diffusion":
                    self.assertEqual(job_env["SGLANG_BUILD_RUST_EXTS"], "none")
                    self.assertEqual(job_env["SGLANG_RUST_BUILD_MODE"], "never")
                else:
                    self.assertEqual(job_env["SGLANG_RUST_BUILD_MODE"], "auto")


if __name__ == "__main__":
    unittest.main()
