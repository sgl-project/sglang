import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.ci.ppu import detect_ppu_test_changes as detect

REPO = Path(__file__).resolve().parents[3]
SUITE = "extra-test-1-gpu-ppu"


class TestDetectPPUTestChanges(unittest.TestCase):
    def test_only_live_per_commit_ppu_tests_trigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                "ppu.py": f'register_ppu_ci(est_time=1, suite="{SUITE}")',
                "cuda.py": 'register_cuda_ci(1, stage="base-b", runner_config="1-gpu-small")',
                "nightly.py": 'register_ppu_ci(1, suite="nightly-test-1-gpu-ppu", nightly=True)',
                "notes.md": "not Python",
            }
            for name, source in files.items():
                (root / name).write_text(source)
            hits = detect.ppu_per_commit_files([*files, "deleted.py"], root)
            self.assertEqual(hits, ["ppu.py"])

    def test_unparsable_files_warn_and_trigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for source in ("def broken(:", "register_ppu_ci(1, suite=computed_suite)"):
                with self.subTest(source=source), redirect_stderr(io.StringIO()) as err:
                    (root / "broken.py").write_text(source)
                    hits = detect.ppu_per_commit_files(["broken.py"], root)
                    self.assertEqual(hits, ["broken.py"])
                    self.assertIn("::warning::broken.py:", err.getvalue())

    def test_cli_takes_json_from_paths_filter_or_argv(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = "ppu with spaces.py"
            (Path(tmp) / name).write_text(f'register_ppu_ci(1, suite="{SUITE}")')
            env = dict(os.environ, CHANGED_FILES=json.dumps([name]), PPU_TESTS_ROOT=tmp)
            cli = [sys.executable, "-S", detect.__file__]
            for args, expected in (([], "true"), (["[]"], "false")):
                with self.subTest(args=args):
                    result = subprocess.run(
                        cli + args, env=env, capture_output=True, text=True, check=True
                    )
                    self.assertEqual(result.stdout, expected + "\n")
                    if expected == "true":
                        self.assertIn(name, result.stderr)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPPUCISuite(unittest.TestCase):
    def test_required_sanity_files_are_enabled(self):
        registry = load_module(
            "ci_register", REPO / "python/sglang/test/ci/ci_register.py"
        )
        # Exercise the real discovery and suite validation, not the GPU test executor.
        with patch.dict(
            sys.modules,
            {
                "sglang.test.ci.ci_register": registry,
                "sglang.test.ci.ci_utils": Mock(),
                "tabulate": Mock(),
            },
        ):
            runner = load_module("ppu_suite_runner", REPO / "test/run_suite.py")
        ppu = registry.HWBackend.PPU
        files = registry.registered_test_files(str(REPO))
        registrations = registry.collect_tests(files)
        runner.validate_all_suites([r for r in registrations if r.backend == ppu])
        self.assertIn(SUITE, runner.PER_COMMIT_SUITES[ppu])
        enabled, _ = runner.filter_tests(registrations, ppu, [SUITE])
        paths = {
            Path(r.filename).relative_to(REPO / "test/registered").as_posix()
            for r in enabled
        }
        self.assertLessEqual(
            {
                "core/test_basic_sanity.py",
                "core/test_basic_sanity_eagle3.py",
                "core/test_basic_sanity_dflash.py",
                "ppu/test_sail_attention_backends.py",
            },
            paths,
        )

    def test_nightly_suite_registers_moe_without_leaking_to_pr(self):
        registry = load_module(
            "ci_register", REPO / "python/sglang/test/ci/ci_register.py"
        )
        with patch.dict(
            sys.modules,
            {
                "sglang.test.ci.ci_register": registry,
                "sglang.test.ci.ci_utils": Mock(),
                "tabulate": Mock(),
            },
        ):
            runner = load_module("ppu_suite_runner", REPO / "test/run_suite.py")
        ppu = registry.HWBackend.PPU
        registrations = registry.collect_tests(
            registry.registered_test_files(str(REPO))
        )
        self.assertEqual(runner.NIGHTLY_SUITES[ppu], ["nightly-test-1-gpu-ppu"])
        moe_files = {
            "ppu/test_sail_qwen3_30b_a3b_bf16.py",
            "ppu/test_sail_qwen3_30b_a3b_fp8.py",
        }
        pr_enabled, _ = runner.filter_tests(registrations, ppu, [SUITE])
        nightly_enabled, _ = runner.filter_tests(
            registrations, ppu, ["nightly-test-1-gpu-ppu"]
        )

        def rel(items):
            return {
                Path(r.filename).relative_to(REPO / "test/registered").as_posix()
                for r in items
            }

        self.assertEqual(rel(pr_enabled) & moe_files, set())
        self.assertLessEqual(moe_files, rel(nightly_enabled))


class TestPPUShellScripts(unittest.TestCase):
    def test_bash_syntax(self):
        for script in ("build_and_test.sh", "run_test.sh"):
            with self.subTest(script=script):
                subprocess.run(
                    ["bash", "-n", Path(__file__).with_name(script)], check=True
                )

    def test_detector_step_does_not_swallow_exit_status(self):
        workflow = (REPO / ".github/workflows/pr-test-ppu.yml").read_text()
        self.assertIn(
            "changed=$(python3 scripts/ci/ppu/detect_ppu_test_changes.py)", workflow
        )
        self.assertIn('[[ "$changed" == "true" || "$changed" == "false" ]]', workflow)

    def test_jit_cache_key_and_ownership_recovery_before_unlock(self):
        script = Path(__file__).with_name("run_test.sh").read_text()
        key = "${img_hash:0:12}-${PPU_CI_SOURCE_SHA:0:12}"
        self.assertIn(f'jit_dir="$PPU_CI_JIT_CACHE_ROOT/{key}"', script)
        cleanup = script.split("cleanup() {", 1)[1]
        chown = cleanup.index("--entrypoint chown")
        self.assertLess(cleanup.index("docker container inspect"), chown)
        self.assertLess(chown, cleanup.index("exec 9>&-"))

    def test_platform_regex(self):
        source = Path(__file__).with_name("build_and_test.sh").read_text()
        match = re.search(r"^PLATFORM_REGEX='([^']+)'$", source, re.MULTILINE)
        self.assertIsNotNone(match)
        pattern = re.compile(match.group(1), re.IGNORECASE)
        for pin in (
            "torch==2.13.0+ppu",
            "flashinfer-for-sail==0.1",
            "nvidia-cublas-cu13==13.0",
            "cuda-python==13.0.0",
            "cuda-bindings==13.0.0",
        ):
            self.assertRegex(pin, pattern)
        self.assertNotRegex("sgl-eval==0.1.2", pattern)

    def test_hf_hub_mounts_at_host_path_for_relative_symlinks(self):
        run_script = Path(__file__).with_name("run_test.sh").read_text()
        build_script = Path(__file__).with_name("build_and_test.sh").read_text()
        self.assertIn(
            '--mount "type=bind,source=$hf_hub,target=$hf_hub,readonly"', run_script
        )
        self.assertIn('--env "PPU_CI_HF_HUB_DIR=$hf_hub"', run_script)
        self.assertIn(
            'export HF_HUB_CACHE="${PPU_CI_HF_HUB_DIR:-/hf-hub}"', build_script
        )
        self.assertIn("--no-deps --no-build-isolation", build_script)
        self.assertIn(
            'python3 -m pip install --no-index --no-deps --force-reinstall "${wheels[@]}"',
            build_script,
        )


if __name__ == "__main__":
    unittest.main()
