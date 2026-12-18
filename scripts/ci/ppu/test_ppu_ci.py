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
                "nightly_flag.py": f'register_ppu_ci(1, suite="{SUITE}", nightly=True)',
                "nightly_stage.py": 'register_ppu_ci(1, stage="nightly", runner_config="1-gpu-ppu")',
                "mixed.py": 'register_ppu_ci(1, suite="nightly-test-1-gpu-ppu")\n'
                f'register_ppu_ci(1, suite="{SUITE}")',
                "notes.md": "not Python",
            }
            for name, source in files.items():
                (root / name).write_text(source)
            hits = detect.ppu_per_commit_files([*files, "deleted.py"], root)
            self.assertEqual(hits, ["ppu.py", "mixed.py"])

    def test_real_moe_changes_only_trigger_when_mixed_with_per_commit(self):
        nightly = [
            f"test/registered/ppu/test_sail_qwen3_30b_a3b_{dtype}.py"
            for dtype in ("bf16", "fp8")
        ]
        live = "test/registered/ppu/test_sail_attention_backends.py"
        self.assertEqual(detect.ppu_per_commit_files(nightly), [])
        self.assertEqual(detect.ppu_per_commit_files([*nightly, live]), [live])

    def test_paths_cannot_escape_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside.py"
            outside.write_text(f'register_ppu_ci(1, suite="{SUITE}")')
            root = Path(tmp) / "pr-head"
            root.mkdir()
            (root / "linked.py").symlink_to(outside)
            (root / "linked-dir").symlink_to(outside.parent, target_is_directory=True)
            paths = [
                "linked.py",
                "linked-dir/outside.py",
                "../outside.py",
                str(outside),
            ]
            with patch.object(detect, "ut_parse_one_file") as parse:
                self.assertEqual(detect.ppu_per_commit_files(paths, root), [])
                parse.assert_not_called()

    def test_unparsable_files_warn_and_trigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for source in ("def broken(:", "register_ppu_ci(1, suite=computed_suite)"):
                with self.subTest(source=source), redirect_stderr(io.StringIO()) as err:
                    (root / "broken.py").write_text(source)
                    hits = detect.ppu_per_commit_files(["broken.py"], root)
                    self.assertEqual(hits, ["broken.py"])
                    self.assertIn("::warning::'broken.py':", err.getvalue())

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

    def test_cli_diagnostics_quote_untrusted_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = "test_%0A\r\n::notice::unexpected##[warning].py"
            (Path(tmp) / name).write_text("def broken(:")
            result = subprocess.run(
                [sys.executable, "-S", detect.__file__, json.dumps([name])],
                env=dict(os.environ, PPU_TESTS_ROOT=tmp),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout, "true\n")
            warning, hit = result.stderr.splitlines()
            self.assertTrue(warning.startswith("::warning::"))
            self.assertTrue(hit.startswith("PPU per-commit test changed: "))
            for marker in ("::notice::", "##[", "%0A"):
                self.assertNotIn(marker, result.stderr)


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


class TestPPURunnerGuard(unittest.TestCase):
    def run_guard(self, event="pull_request_target", workflow="pr-test-ppu.yml", **env):
        repo = "sgl-project/sglang"
        ref = "refs/heads/main"
        return subprocess.run(
            [Path(__file__).with_name("runner_job_started_guard.sh")],
            env={
                "GITHUB_REPOSITORY": repo,
                "GITHUB_EVENT_NAME": event,
                "GITHUB_REF": ref,
                "GITHUB_BASE_REF": "main" if event == "pull_request_target" else "",
                "GITHUB_WORKFLOW_REF": f"{repo}/.github/workflows/{workflow}@{ref}",
                **env,
            },
            capture_output=True,
            text=True,
        )

    def test_accepts_base_workflow_callers(self):
        for event, workflow in (
            ("pull_request_target", "pr-test-ppu.yml"),
            ("schedule", "nightly-test-ppu.yml"),
            ("workflow_dispatch", "nightly-test-ppu.yml"),
            ("workflow_dispatch", "pr-test-ppu.yml"),
            ("workflow_dispatch", "release-branch-cut.yml"),
        ):
            with self.subTest(event=event, workflow=workflow):
                result = self.run_guard(event, workflow)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_untrusted_or_missing_context(self):
        prefix = "sgl-project/sglang/.github/workflows"
        for key, *invalid in (
            ("GITHUB_EVENT_NAME", "pull_request", "push"),
            ("GITHUB_REPOSITORY", "fork/sglang"),
            ("GITHUB_REF", "refs/heads/topic", "refs/tags/main"),
            ("GITHUB_BASE_REF", "release/v1"),
            (
                "GITHUB_WORKFLOW_REF",
                f"{prefix}/other.yml@refs/heads/main",
                f"{prefix}/pr-test-ppu.yml@refs/pull/1/merge",
                "fork/sglang/.github/workflows/pr-test-ppu.yml@refs/heads/main",
            ),
        ):
            for value in ("", *invalid):
                with self.subTest(key=key, value=value):
                    result = self.run_guard(**{key: value})
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("Refusing this job", result.stderr)


class TestPPUWorkflowApproval(unittest.TestCase):
    def setUp(self):
        self.workflows = REPO / ".github/workflows"
        self.workflow = (self.workflows / "pr-test-ppu.yml").read_text()

    def test_check_changes_only_uses_pr_checkout_as_detector_data(self):
        trigger, jobs = self.workflow.split("\njobs:\n", 1)
        self.assertNotIn("\n  pull_request:\n", trigger)
        for snippet in (
            "pull_request_target:\n    branches: [ main ]",
            "types: [opened, synchronize, reopened, ready_for_review]",
            "format('pr-{0}', github.event.pull_request.number)",
        ):
            self.assertIn(snippet, trigger)

        check = jobs.split("\n  pr-gate:\n", 1)[0]
        for snippet in (
            "ref: ${{ github.event_name == 'pull_request_target' && github.sha || inputs.ref || github.sha }}",
            "PR_HEAD_SHA: ${{ github.event.pull_request.head.sha }}",
            'sha="$PR_HEAD_SHA"',
            "Missing or invalid source SHA",
            "ref: ${{ steps.source.outputs.sha }}\n"
            "          path: pr-head\n"
            "          sparse-checkout: test/registered\n"
            "          allow-unsafe-pr-checkout: true\n"
            "          persist-credentials: false",
            "PPU_TESTS_ROOT: ${{ github.event_name == 'pull_request_target' && 'pr-head'",
            '"test/registered/ppu/**/!(test_*.py)"',
        ):
            self.assertIn(snippet, check)
        self.assertNotIn('"test/registered/ppu/**"', check)
        self.assertNotIn("-m unittest", check)

    def test_gate_and_execution_jobs_are_bound_to_approval(self):
        _, gate, build, sanity, _ = re.split(
            r"^  (?:pr-gate|ppu-build|ppu-sanity|pr-test-ppu-finish):\n",
            self.workflow,
            flags=re.MULTILINE,
        )
        self.assertIn("uses: ./.github/workflows/pr-gate.yml", gate)
        self.assertIn(
            "require-label: run-ci-ppu-extra\n      approval-mode: commit", gate
        )
        self.assertNotIn("secrets: inherit", self.workflow)
        for job in (build, sanity):
            self.assertIn("needs: [check-changes, pr-gate", job)
            self.assertIn("needs.pr-gate.outputs.opted-in == 'true'", job)
            self.assertIn(
                "ref: ${{ needs.check-changes.outputs.source-sha }}\n"
                "          allow-unsafe-pr-checkout: true\n"
                "          persist-credentials: false",
                job,
            )
        self.assertLess(
            build.index("uses: actions/checkout@v4"), build.index("-m unittest")
        )
        self.assertIn(
            "PPU_CI_CONTINUE_ON_ERROR: ${{ inputs.continue_on_error && '1' || '0' }}",
            sanity,
        )
        self.assertRegex(
            self.workflow,
            r"continue_on_error:\n(?:        .*\n)+        default: false",
        )

    def test_only_old_release_refs_use_the_legacy_harness(self):
        source = self.workflow.split("        id: source\n", 1)[1]
        script = source.split("        run: |\n", 1)[1].split("\n      - name:", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            ppu = Path(tmp) / "scripts/ci/ppu"
            ppu.mkdir(parents=True)
            for name in ("run_selftests.sh", "prepare_runtime.py"):
                (ppu / name).touch()
            output = Path(tmp) / "output"
            for event, ref, legacy in (
                ("pull_request_target", "", False),
                ("workflow_dispatch", "", False),
                ("workflow_dispatch", "release/old", True),
                ("workflow_dispatch", "release/new", False),
            ):
                if ref == "release/new":
                    (ppu / "test_ppu_ci.py").touch()
                output.write_text("")
                subprocess.run(
                    ["bash", "-ec", 'git() { echo "$PR_HEAD_SHA"; }\n' + script],
                    cwd=tmp,
                    env=dict(
                        os.environ,
                        EVENT_NAME=event,
                        CALLER_REF=ref,
                        PR_HEAD_SHA="a" * 40,
                        GITHUB_OUTPUT=str(output),
                    ),
                    check=True,
                )
                self.assertEqual("legacy_release=true" in output.read_text(), legacy)

    def test_nightly_and_release_callers_grant_read_only_permissions(self):
        nightly = (self.workflows / "nightly-test-ppu.yml").read_text()
        release = (
            (self.workflows / "release-branch-cut.yml")
            .read_text()
            .split("\n  run-pr-tests-ppu:\n", 1)[1]
            .split("\n\n", 1)[0]
        )
        for workflow in (self.workflow, nightly, release):
            for scope in ("actions", "contents", "issues", "pull-requests", "statuses"):
                self.assertIn(f"{scope}: read", workflow)
            self.assertNotIn("secrets: inherit", workflow)
        self.assertIn("continue_on_error: true", nightly)
        self.assertIn("extra-test-1-gpu-ppu,nightly-test-1-gpu-ppu", nightly)
        self.assertNotIn("continue_on_error:", release)


class TestPPUShellScripts(unittest.TestCase):
    def test_bash_syntax(self):
        self.assertFalse(Path(__file__).with_name("run_test.sh").exists())
        subprocess.run(
            ["bash", "-n", Path(__file__).with_name("build_and_test.sh")], check=True
        )

    def test_detector_step_does_not_swallow_exit_status(self):
        workflow = (REPO / ".github/workflows/pr-test-ppu.yml").read_text()
        self.assertIn(
            "changed=$(python3 scripts/ci/ppu/detect_ppu_test_changes.py)", workflow
        )
        self.assertIn('[[ "$changed" == "true" || "$changed" == "false" ]]', workflow)

    def test_broker_workflow_contract(self):
        workflow = (REPO / ".github/workflows/pr-test-ppu.yml").read_text()
        for snippet in (
            "group: ppu-ci-runners",
            "labels: ppu-linux-cluster",
            "log_dir: ${{ steps.runtime.outputs.log_dir }}",
            "PPU_CI_ARTIFACT_DIR=$(mktemp -d)",
            "board: [ZW-M890P, OAM-810E]",
            "namespace: ppu-sglang",
            "node_selector: board-type=${{ matrix.board }}",
            "artifact_paths: ${{ runner.temp }}/ppu-wheels",
            "::add-mask::",
        ):
            self.assertIn(snippet, workflow)
        self.assertRegex(
            workflow,
            r"uses:\s+t-head/ci-infra/cluster-run@[0-9a-f]{40}\b",
        )
        self.assertRegex(
            workflow, r"ghcr.io/actions/actions-runner@sha256:[0-9a-f]{64}\b"
        )
        self.assertNotIn("PPU_CI_JIT_CACHE_CONTAINER_DIR", workflow)
        self.assertNotIn("/wl_nas/", workflow)
        self.assertIn(
            "printf '::add-mask::%s\\n' \"$PPU_CI_PRIVATE_RESULTS_ROOT\"", workflow
        )
        self.assertNotRegex(workflow, r"PPU_CI_PRIVATE_RESULTS_ROOT=.*GITHUB_ENV")

    def test_collect_public_summary_and_private_log_archival(self):
        workflow = (REPO / ".github/workflows/pr-test-ppu.yml").read_text()
        step = workflow.split("      - name: Collect public test summary\n", 1)[1]
        script = step.split("        run: |\n", 1)[1].split("\n      - name:", 1)[0]
        sha = "b" * 40

        def run_step(base: Path, extra_env: dict[str, str], setup_fn=None):
            runner_temp = base / "runner-temp"
            workspace = base / "workspace"
            log_dir = runner_temp / "ppu-cluster.123456"
            job_dir = log_dir / "ppu-job-1"
            setup_dir = log_dir / "_setup"
            for d in (workspace, job_dir, setup_dir):
                d.mkdir(parents=True)
            (setup_dir / "setup-123-1.log").write_text("private-setup-token\n")
            (job_dir / "stage.log").write_text("private-stage-path\n")
            (job_dir / "monitor.log").write_text(
                "private-worker-ip-10.0.0.1\n[worker-0] Test Summary: 15/15 passed\n"
            )
            outside_secret = base / "outside-secret.log"
            outside_secret.write_text("must-not-copy\n")
            (job_dir / "linked.log").symlink_to(outside_secret)
            if setup_fn is not None:
                setup_fn(base, runner_temp, workspace, log_dir)
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "RUNNER_TEMP": str(runner_temp),
                "GITHUB_WORKSPACE": str(workspace),
                "GITHUB_RUN_ID": "123",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_SOURCE_SHA": sha,
                "PPU_CI_BOARD": "ZW-M890P",
                "LOG_DIR": str(log_dir),
                **extra_env,
            }
            res = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            pub_dir = runner_temp / "ppu-artifacts"
            self.assertEqual(
                sorted(p.name for p in pub_dir.iterdir()),
                ["source-sha.txt", "summary-counts.txt"],
            )
            self.assertEqual((pub_dir / "source-sha.txt").read_text(), sha + "\n")
            self.assertEqual((pub_dir / "summary-counts.txt").read_text(), "15/15\n")
            return res

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Unset private root: clean quiet success, public summary only.
            res = run_step(Path(tmp) / "unset", {})
            self.assertEqual(res.stdout, "15/15\n")
            self.assertEqual(res.stderr, "")

            # 2) Valid private root (with pre-existing 0755 shared prefix): masks path,
            # archives logs with strict 0700/0600 on run/board/job dirs, skips symlinks.
            valid_base = Path(tmp) / "valid"
            private_root = valid_base / "private-results"
            shared_logs = private_root / "sglang/logs"
            shared_logs.mkdir(parents=True)
            private_root.chmod(0o755)
            (private_root / "sglang").chmod(0o755)
            shared_logs.chmod(0o755)
            res = run_step(
                valid_base, {"PPU_CI_PRIVATE_RESULTS_ROOT": str(private_root)}
            )
            self.assertIn(f"::add-mask::{private_root}\n", res.stdout)
            unmasked = res.stdout.replace(f"::add-mask::{private_root}\n", "")
            self.assertEqual(unmasked, "15/15\n")
            self.assertEqual(res.stderr, "")
            for secret in (str(private_root), "private-worker-ip", "private-setup"):
                self.assertNotIn(secret, unmasked + res.stderr)
            archived = private_root / "sglang/logs/sglang/123-1/ZW-M890P"
            self.assertEqual((archived / "source-sha.txt").read_text(), sha + "\n")
            self.assertEqual((archived / "summary-counts.txt").read_text(), "15/15\n")
            self.assertIn(
                "private-worker-ip-10.0.0.1",
                (archived / "ppu-job-1/monitor.log").read_text(),
            )
            self.assertIn(
                "private-setup-token",
                (archived / "_setup/setup-123-1.log").read_text(),
            )
            self.assertFalse((archived / "ppu-job-1/linked.log").exists())
            self.assertEqual(archived.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual(archived.stat().st_mode & 0o777, 0o700)
            self.assertEqual((archived / "ppu-job-1").stat().st_mode & 0o777, 0o700)
            self.assertEqual(
                (archived / "ppu-job-1/monitor.log").stat().st_mode & 0o777, 0o600
            )

            # 3) Adversarial / invalid roots and permissive existing dirs warn generically.
            for case in (
                "relative",
                "dotdot",
                "symlink_root",
                "symlink_root_trailing_slash",
                "control_char",
                "inside_runner_temp",
                "inside_workspace",
                "symlink_subdir",
                "bad_board_dotdot",
                "world_writable_root",
                "group_writable_shared_base",
                "permissive_run_dir",
                "permissive_job_dir",
            ):
                with self.subTest(case=case):
                    cbase = Path(tmp) / f"bad-{case}"
                    target = cbase / "escape-target"
                    target.mkdir(parents=True)
                    extra_case_env = {}
                    check_empty = target
                    if case == "relative":
                        bad_root = "relative/results"
                    elif case == "dotdot":
                        bad_root = str(cbase / "a/../escape-target")
                    elif case in ("symlink_root", "symlink_root_trailing_slash"):
                        link = cbase / "linked-root"
                        link.symlink_to(target, target_is_directory=True)
                        bad_root = (
                            f"{link}/"
                            if case == "symlink_root_trailing_slash"
                            else str(link)
                        )
                    elif case == "control_char":
                        bad_root = f"{target}\n::error::injected"
                    elif case == "inside_runner_temp":
                        bad_root = str(cbase / "runner-temp/nested")
                    elif case == "inside_workspace":
                        bad_root = str(cbase / "workspace/nested")
                    elif case == "bad_board_dotdot":
                        real_root = cbase / "real-root"
                        real_root.mkdir(parents=True)
                        real_root.chmod(0o700)
                        bad_root = str(real_root)
                        extra_case_env["PPU_CI_BOARD"] = ".."
                    elif case == "world_writable_root":
                        real_root = cbase / "real-root"
                        real_root.mkdir(parents=True)
                        real_root.chmod(0o777)
                        bad_root = str(real_root)
                        check_empty = real_root
                    elif case == "group_writable_shared_base":
                        real_root = cbase / "real-root"
                        shared = real_root / "sglang/logs/sglang"
                        shared.mkdir(parents=True)
                        real_root.chmod(0o755)
                        (real_root / "sglang").chmod(0o755)
                        (real_root / "sglang/logs").chmod(0o755)
                        shared.chmod(0o775)
                        bad_root = str(real_root)
                        check_empty = shared
                    elif case == "permissive_run_dir":
                        real_root = cbase / "real-root"
                        run_dir = real_root / "sglang/logs/sglang/123-1"
                        run_dir.mkdir(parents=True)
                        real_root.chmod(0o755)
                        (real_root / "sglang").chmod(0o755)
                        (real_root / "sglang/logs").chmod(0o755)
                        (real_root / "sglang/logs/sglang").chmod(0o755)
                        run_dir.chmod(0o755)
                        bad_root = str(real_root)
                        check_empty = run_dir
                    elif case == "permissive_job_dir":
                        real_root = cbase / "real-root"
                        job_dst = (
                            real_root / "sglang/logs/sglang/123-1/ZW-M890P/ppu-job-1"
                        )
                        job_dst.mkdir(parents=True)
                        real_root.chmod(0o755)
                        for p in (
                            real_root / "sglang",
                            real_root / "sglang/logs",
                            real_root / "sglang/logs/sglang",
                        ):
                            p.chmod(0o755)
                        for p in (
                            real_root / "sglang/logs/sglang/123-1",
                            real_root / "sglang/logs/sglang/123-1/ZW-M890P",
                        ):
                            p.chmod(0o700)
                        job_dst.chmod(0o755)
                        bad_root = str(real_root)
                        check_empty = job_dst
                    else:
                        real_root = cbase / "real-root"
                        real_root.mkdir(parents=True)
                        real_root.chmod(0o700)
                        (real_root / "sglang").symlink_to(
                            target, target_is_directory=True
                        )
                        bad_root = str(real_root)

                    def prep(_b, rt, ws, _ld, _case=case):
                        if _case == "inside_runner_temp":
                            (rt / "nested").mkdir(parents=True)
                        elif _case == "inside_workspace":
                            (ws / "nested").mkdir(parents=True)

                    res = run_step(
                        cbase,
                        {"PPU_CI_PRIVATE_RESULTS_ROOT": bad_root, **extra_case_env},
                        setup_fn=prep,
                    )
                    unmasked = res.stdout.replace(f"::add-mask::{bad_root}\n", "")
                    self.assertIn(
                        "::warning::Private cluster log archival skipped or failed",
                        unmasked,
                    )
                    self.assertNotIn(bad_root, unmasked + res.stderr)
                    self.assertNotIn("::error::injected", res.stdout + res.stderr)
                    self.assertEqual(list(check_empty.iterdir()), [])

            # 4) Mid-loop and last-file copy/chmod failures must abort the archival subshell
            # and emit the generic warning (proving set -e is active inside the subshell).
            for fail_tool, fail_match in (
                ("cp", "monitor.log"),
                ("chmod", "stage.log"),
            ):
                with self.subTest(fail_tool=fail_tool, fail_match=fail_match):
                    fbase = Path(tmp) / f"fail-{fail_tool}"
                    private_root = fbase / "private-results"
                    private_root.mkdir(parents=True)
                    private_root.chmod(0o700)
                    shim_dir = fbase / "shims"
                    shim_dir.mkdir(parents=True)
                    real_bin = subprocess.check_output(
                        ["which", fail_tool], text=True
                    ).strip()
                    shim = shim_dir / fail_tool
                    shim.write_text(
                        "#!/usr/bin/env bash\n"
                        f'for arg in "$@"; do [[ "$arg" == *{fail_match}* ]] && exit 1; done\n'
                        f'exec "{real_bin}" "$@"\n'
                    )
                    shim.chmod(0o755)
                    res = run_step(
                        fbase,
                        {
                            "PPU_CI_PRIVATE_RESULTS_ROOT": str(private_root),
                            "PATH": f"{shim_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                        },
                    )
                    unmasked = res.stdout.replace(f"::add-mask::{private_root}\n", "")
                    self.assertIn(
                        "::warning::Private cluster log archival skipped or failed",
                        unmasked,
                    )
                    self.assertNotIn(str(private_root), unmasked + res.stderr)
                    if fail_tool == "cp":
                        # monitor.log sorts before stage.log; aborting on monitor.log skips stage.log.
                        self.assertFalse(
                            (
                                private_root
                                / "sglang/logs/sglang/123-1/ZW-M890P/ppu-job-1/stage.log"
                            ).exists()
                        )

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

    def test_offline_wheel_and_proxy_isolation(self):
        build_script = Path(__file__).with_name("build_and_test.sh").read_text()
        for snippet in (
            "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY",
            ': "${PPU_CI_HF_HUB_DIR:?}" "${PPU_CI_EVAL_CACHE:?}"',
            'export HF_HUB_CACHE="$PPU_CI_HF_HUB_DIR"',
            "--no-deps --no-build-isolation",
            "'meteorjson>=3.13.0,<4'",
            '--wheel-dir "$wheel_dir" pytest',
            'python3 -m pip install --no-index --no-deps --force-reinstall "${wheels[@]}"',
            '"$artifacts/pip-freeze-after.txt"',
            'cat "$artifacts/platform-pins-after.txt"',
            "import meteorjson",
            "from sglang.srt.utils import is_sail",
            "import pytest",
        ):
            self.assertIn(snippet, build_script)


if __name__ == "__main__":
    unittest.main()
