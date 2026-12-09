"""Keep this module importable on Python 3.6 to run TestPPUHostPythonCompat alone."""

import ast
import fnmatch
import hashlib
import importlib.util
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import prepare_runtime as prepare

RUNNER = Path(__file__).resolve().parents[3] / "test/run_suite.py"
SUITE = "extra-test-1-gpu-ppu"
REQUIRED_CORE_SMOKE = {
    "core/test_basic_sanity.py",
    "core/test_basic_sanity_eagle3.py",
    "core/test_basic_sanity_dflash.py",
    "ppu/test_sail_attention_backends.py",
}


class GitFixture:
    """Build real, local revision pairs without hooks or user Git state."""

    def __init__(self, repo):
        self.repo = repo
        self.env = dict(
            os.environ,
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_AUTHOR_NAME="Fixture",
            GIT_AUTHOR_EMAIL="fixture@example.invalid",
            GIT_COMMITTER_NAME="Fixture",
            GIT_COMMITTER_EMAIL="fixture@example.invalid",
        )
        self.git("init", "-q")
        self.head = None

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.repo), *args], env=self.env, text=True
        ).strip()

    def snapshot(self):
        self.git("add", "-A")
        parent = ["-p", self.head] if self.head else []
        self.head = self.git(
            "commit-tree", self.git("write-tree"), *parent, "-m", "fixture"
        )
        self.git("update-ref", "HEAD", self.head)
        return self.head


class TestPPUHostPythonCompat(unittest.TestCase):
    def assert_python36_source_compatible(self, source, label):
        # The 810E host runs these scripts before the container's Python is available.
        grammar = {"feature_version": (3, 6)} if sys.version_info >= (3, 8) else {}
        builtin_generics = {"list", "dict", "set", "tuple"}
        forbidden_nodes = tuple(
            node_cls
            for node_cls in (
                getattr(ast, "NamedExpr", None),
                getattr(ast, "Match", None),
                getattr(ast, "TryStar", None),
            )
            if node_cls is not None
        )
        try:
            tree = ast.parse(source, filename=label, **grammar)
        except SyntaxError as error:
            self.fail(f"{label}: Python 3.6 incompatible syntax: {error}")

        for node in ast.walk(tree):
            where = f"{label}:{getattr(node, 'lineno', 1)}"
            if forbidden_nodes and isinstance(node, forbidden_nodes):
                self.fail(
                    f"{where}: Python 3.8+ syntax ({type(node).__name__}) breaks Python 3.6"
                )
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            ) and getattr(node.args, "posonlyargs", ()):
                self.fail(f"{where}: positional-only parameters break Python 3.6")
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                names = [alias.name for alias in node.names]
                self.assertNotIn("annotations", names, where)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, {"is_relative_to", "readlink"}, where)
            elif isinstance(node, ast.Call):
                self.assert_compatible_call(node, where)

            # A union or builtin generic parses but fails at annotation time.
            annotation = getattr(node, "annotation", getattr(node, "returns", None))
            if annotation is None:
                continue
            for part in ast.walk(annotation):
                self.assertNotIsInstance(part, ast.BitOr, where)
                if isinstance(part, ast.Subscript):
                    base = getattr(part.value, "id", None)
                    self.assertNotIn(base, builtin_generics, where)

    def test_host_scripts_support_python36(self):
        for script in ("prepare_runtime.py", "host_runtime.py"):
            with self.subTest(script=script):
                path = Path(__file__).with_name(script)
                self.assert_python36_source_compatible(path.read_text(), script)

    def test_host_python36_gate_rejects_unsupported_syntax(self):
        # Negative controls: Python 3.9's ast.parse(feature_version=(3, 6))
        # still parses `:=` as NamedExpr, so the AST walk must reject it.
        samples = (
            ("walrus", "if (x := 1):\n    pass\n"),
            ("posonly", "def f(x, /):\n    return x\n"),
            ("future_annotations", "from __future__ import annotations\n"),
            ("is_relative_to", "def f(p, q):\n    return p.is_relative_to(q)\n"),
            ("readlink", "def f(p):\n    return p.readlink()\n"),
            ("builtin_generic", "def f(x: list[str]):\n    return x\n"),
            ("pep604_union", "def f(x: str | None = None):\n    return x\n"),
        )
        for name, snippet in samples:
            with self.subTest(sample=name):
                with self.assertRaises(AssertionError):
                    self.assert_python36_source_compatible(snippet, f"{name}.py")

    def assert_compatible_call(self, call, where):
        if not isinstance(call.func, ast.Attribute):
            return
        module = getattr(call.func.value, "id", None)
        if module == "subprocess":
            for keyword in call.keywords:
                self.assertNotIn(keyword.arg, {"capture_output", "text"}, where)
        if module == "shutil" and call.func.attr == "rmtree":
            index, keyword = 0, "path"
        elif module == "tempfile" and call.func.attr in {"mkdtemp", "mkstemp"}:
            index, keyword = 2, "dir"
        else:
            return
        # Require explicit string conversion for non-literal paths at these boundaries.
        paths = call.args[index : index + 1] + [
            k.value for k in call.keywords if k.arg == keyword
        ]
        for path in paths:
            if isinstance(path, ast.Call) and getattr(path.func, "id", None) == "str":
                continue
            try:
                literal = ast.literal_eval(path)
            except (ValueError, SyntaxError):
                self.fail(f"{where}: pass {keyword} as a string, not a Path")
            if literal is not None or keyword != "dir":
                self.assertIsInstance(literal, (str, bytes), where)

    def test_is_relative_to(self):
        root = Path("a")
        self.assertTrue(prepare.is_relative_to(root, root))
        self.assertTrue(prepare.is_relative_to(root / "child", root))
        self.assertTrue(prepare.is_relative_to(root / ".." / "ab", root))  # Lexical.
        self.assertFalse(prepare.is_relative_to(root.parent, root))
        self.assertFalse(prepare.is_relative_to(Path("ab"), root))

    def test_read_link_preserves_relative_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "link"
            target = Path("..") / "target"
            link.symlink_to(target)
            self.assertEqual(prepare.read_link(link), target)


class TestPPUCISuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = prepare.load_ci_register()

    def load_runner(self, path=RUNNER):
        spec = importlib.util.spec_from_file_location("runner", path)
        runner = importlib.util.module_from_spec(spec)
        modules = {
            "tabulate": SimpleNamespace(),
            "sglang.test.ci.ci_register": self.registry,
            "sglang.test.ci.ci_utils": SimpleNamespace(
                run_unittest_files=Mock(return_value=0)
            ),
        }
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(runner)
        return runner

    def test_manual_checks_are_not_ci_registered(self):
        files = list(Path(__file__).parent.glob("test_ppu_ci_*.py"))
        self.assertCountEqual(
            [path.name for path in files],
            [
                "test_ppu_ci_dependencies.py",
                "test_ppu_ci_docker.py",
                "test_ppu_ci_suite.py",
            ],
        )
        for path in files:
            with self.subTest(path=path.name):
                self.assertEqual(self.registry.ut_parse_one_file(str(path)), ([], True))
        self.assertEqual(
            list((RUNNER.parent / "registered").rglob("test_ppu_ci_*.py")), []
        )

    def assert_core_smoke(self, repo):
        registry = self.registry
        files = registry.registered_test_files(str(repo))
        registrations = registry.collect_tests(files)
        runner = self.load_runner()
        ppu = registry.HWBackend.PPU
        runner.validate_all_suites([r for r in registrations if r.backend == ppu])
        self.assertIn(SUITE, runner.PER_COMMIT_SUITES[ppu])
        enabled, _ = runner.filter_tests(registrations, ppu, [SUITE])
        paths = {
            Path(test.filename).relative_to(repo / "test/registered").as_posix()
            for test in enabled
        }
        self.assertFalse(REQUIRED_CORE_SMOKE - paths, "Required PPU core smoke missing")

    def test_ppu_suite_has_runnable_registrations(self):
        self.assert_core_smoke(RUNNER.parent.parent)

    def test_core_smoke_deregistration_or_filtering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for name in REQUIRED_CORE_SMOKE:
                path = repo / "test/registered" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(RUNNER.parent / "registered" / name, path)
            self.assert_core_smoke(repo)
            for name in REQUIRED_CORE_SMOKE:
                path = repo / "test/registered" / name
                source = path.read_text()
                reg = next(
                    line
                    for line in source.splitlines()
                    if line.startswith("register_ppu_ci(")
                )
                for replacement in (
                    reg.replace("ppu_ci", "cpu_ci"),
                    reg[:-1] + ', disabled="fixture")',
                    reg[:-1] + ", nightly=True)",
                ):
                    with self.subTest(name=name, replacement=replacement):
                        path.write_text(source.replace(reg, replacement))
                        with self.assertRaisesRegex(AssertionError, "core smoke"):
                            self.assert_core_smoke(repo)
                path.write_text(source)

    def test_new_ppu_registration_is_discovered_without_a_file_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner_file = Path(tmp) / "test/run_suite.py"
            directory = runner_file.parent / "registered/nested"
            directory.mkdir(parents=True)
            shutil.copyfile(RUNNER, runner_file)
            runner = self.load_runner(runner_file)
            expected = set()
            for name in ("existing", "new_kernel"):
                path = directory / f"test_{name}.py"
                path.write_text(
                    f'register_ppu_ci(est_time=1, suite="{SUITE}")\n'
                    'raise AssertionError("must not import")\n'
                    'if __name__ == "__main__":\n    unittest.main()\n'
                )
                expected.add(str(path))
                args = [str(runner_file), "--hw", "ppu", "--suite", SUITE]
                quiet = patch.object(runner, "pretty_print_tests")
                argv = patch.object(sys, "argv", args)
                with quiet, argv, self.assertRaises(SystemExit) as result:
                    runner.main()
                self.assertEqual(result.exception.code, 0)
                executed = runner.run_unittest_files.call_args.args[0]
                self.assertEqual({t.filename for t in executed}, expected)

    def test_suite_arguments_and_invalid_partitions(self):
        source = Path(__file__).with_name("build_and_test.sh").read_text()
        marker = 'cd "$artifacts"\n'
        script = "set -euo pipefail\n" + marker + source.split(marker, 1)[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test").mkdir()
            (root / "test/run_suite.py").write_text(
                "import json, sys\nfrom pathlib import Path\n"
                "Path('args').write_text(json.dumps(sys.argv[1:]))\n"
                "print('Test Summary: 1/1 passed')\n"
            )

            def run(**opts):
                env = {
                    k: v for k, v in os.environ.items() if not k.startswith("PPU_CI_")
                }
                env.update({"PPU_CI_" + k: v for k, v in opts.items()})
                return subprocess.run(
                    ["bash", "-c", script],
                    env=dict(env, repo=tmp, artifacts=tmp),
                    capture_output=True,
                ).returncode

            for options in (
                {"PARTITION_SIZE": "2"},
                {"PARTITION_ID": "0"},
                {"PARTITION_ID": "1", "PARTITION_SIZE": "1"},
                {"PARTITION_ID": "0", "PARTITION_SIZE": "0"},
                {"TIMEOUT_PER_FILE": "0"},
                {"TIMEOUT_PER_FILE": "x"},
                {"CONTINUE_ON_ERROR": "9"},
                {"NIGHTLY": "true"},
            ):
                self.assertEqual(run(**options), 2, options)
            self.assertEqual(run(PARTITION_ID="0", PARTITION_SIZE="1"), 0)
            args = root / "args"
            self.assertNotIn("--auto-partition-id", json.loads(args.read_text()))
            status = run(
                SUITE="fixture",
                TIMEOUT_PER_FILE="22",
                PARTITION_ID="1",
                PARTITION_SIZE="2",
                NIGHTLY="1",
                CONTINUE_ON_ERROR="1",
            )
            self.assertEqual(status, 0)
            expected = (
                "--hw ppu --suite fixture --timeout-per-file 22 "
                "--auto-partition-id 1 --auto-partition-size 2 "
                "--nightly --continue-on-error"
            )
            self.assertEqual(json.loads(args.read_text()), expected.split())

    def test_runtime_requires_every_sanity_file_to_pass(self):
        source = Path(__file__).with_name("build_and_test.sh").read_text()
        marker = 'cd "$artifacts"\n'
        self.assertIn(marker, source)
        script = (
            "\n".join(source.splitlines()[:2])
            + "\n"
            + marker
            + source.split(marker, 1)[1]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo with spaces"
            (root / "test").mkdir(parents=True)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            (root / "test/run_suite.py").write_text(
                "import os, sys\n"
                "sys.stderr.buffer.write(b'\\xff\\n'); sys.stderr.flush()\n"
                "print(os.environ['FIXTURE_SUMMARY'], file=sys.stderr)\n"
                "sys.exit(int(os.environ['FIXTURE_EXIT']))\n"
            )
            for summary, exit_code, expected in (
                ("Test Summary: 5/5 passed", 0, 0),
                ("Test Summary: 0/0 passed", 0, 1),
                # The suite size may vary, but it must be nonempty and fully pass.
                ("Test Summary: 1/1 passed", 0, 0),
                ("Test Summary: 1/2 passed", 0, 1),
                ("Test Summary: 6/6 passed", 0, 0),
                ("Test Summary: 13/13 passed", 0, 0),
                ("Test Summary: 13/14 passed", 0, 1),
                ("Test Summary: 5/5 passed", 7, 7),
                ("Test Summary: 5/5 passed (incomplete)", 0, 1),
                ("Test Summary: 5/5 passed\nTest Summary: 5/5 passed", 0, 1),
                ("Test Summary: 1/2 passed", 255, 255),
                ("", 0, 1),
            ):
                with self.subTest(summary=summary, exit_code=exit_code):
                    counts = artifacts / "summary-counts.txt"
                    counts.unlink(missing_ok=True)
                    result = subprocess.run(
                        ["bash", "-c", script],
                        env=dict(
                            os.environ,
                            repo=str(root),
                            artifacts=str(artifacts),
                            FIXTURE_SUMMARY=summary,
                            FIXTURE_EXIT=str(exit_code),
                        ),
                        capture_output=True,
                        timeout=10,
                    )
                    self.assertEqual(
                        result.returncode, expected, result.stdout + result.stderr
                    )
                    if expected == 0:
                        self.assertEqual(counts.read_text(), summary.split()[2] + "\n")
                    else:
                        self.assertFalse(counts.exists())

    def test_jit_cache_environment_redirects_sail_and_third_party_caches(self):
        python_bin = next(
            filter(None, map(shutil.which, ("python3.12", "python3.11", "python3.10"))),
            sys.executable if sys.version_info >= (3, 10) else None,
        )
        if not python_bin:
            self.skipTest("sglang.srt.environ requires Python 3.10+")
        source = Path(__file__).with_name("build_and_test.sh").read_text()
        start = 'if [[ -n "${PPU_CI_JIT_CACHE_CONTAINER_DIR:-}" ]]; then'
        end = "\nfi\n"
        self.assertIn(start, source)
        snippet = source.split(start, 1)[1].split(end, 1)[0]
        script = f"set -euo pipefail\n{start}\n{snippet}{end}"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            home = root / "ephemeral-home"
            jit_dir = root / "jit-cache"
            home.mkdir()
            jit_dir.mkdir()
            repo_root = RUNNER.parents[1]
            probe = (
                "import importlib.util, json, os, sys; from pathlib import Path\n"
                "from types import SimpleNamespace\n"
                "class _Struct:\n"
                "    def __init_subclass__(cls, **kwargs):\n"
                "        pass\n"
                "env_spec = importlib.util.spec_from_file_location('environ', sys.argv[1])\n"
                "environ = importlib.util.module_from_spec(env_spec)\n"
                "env_spec.loader.exec_module(environ)\n"
                "sys.modules['sglang'] = SimpleNamespace()\n"
                "sys.modules['sglang.srt'] = SimpleNamespace()\n"
                "sys.modules['sglang.srt.environ'] = environ\n"
                "sys.modules['sglang.kernels'] = SimpleNamespace()\n"
                "sys.modules['sglang.kernels.jit'] = SimpleNamespace()\n"
                "sys.modules['sglang.kernels.jit.utils'] = SimpleNamespace()\n"
                "sys.modules['sglang.kernels.jit.utils.arch'] = SimpleNamespace(CompileArch=object, get_compile_arch=lambda *a, **k: None)\n"
                "sys.modules['sglang.kernels.jit.utils.common'] = SimpleNamespace(cache_once=lambda f: f, is_hip_runtime=lambda: False, is_musa_runtime=lambda: False, is_sail_runtime=lambda: True)\n"
                "compile_pkg = SimpleNamespace(toolchain=SimpleNamespace())\n"
                "sys.modules['sglang.kernels.jit.utils.compile'] = compile_pkg\n"
                "sys.modules['sglang.kernels.jit.utils.compile.toolchain'] = compile_pkg.toolchain\n"
                "sys.modules['sglang.kernels.jit.utils.compile.paths'] = SimpleNamespace(KERNEL_PATH=Path('.'))\n"
                "sys.modules['sglang.kernels.jit.utils.compile.spec'] = SimpleNamespace(BuildSpec=object)\n"
                "sys.modules['msgspec'] = SimpleNamespace(Struct=_Struct, json=SimpleNamespace(decode=lambda *a, **k: []))\n"
                "c_spec = importlib.util.spec_from_file_location('cache', sys.argv[2])\n"
                "cache = importlib.util.module_from_spec(c_spec)\n"
                "c_spec.loader.exec_module(cache)\n"
                "s_spec = importlib.util.spec_from_file_location('sailify', sys.argv[3])\n"
                "sailify = importlib.util.module_from_spec(s_spec)\n"
                "s_spec.loader.exec_module(sailify)\n"
                "print(json.dumps({\n"
                "  'cache_root': str(cache.cache_root().resolve()),\n"
                "  'sailify_root': str(sailify._sailify_root().resolve()),\n"
                "  'third_party': {k: str(Path(v).resolve()) for k, v in environ.third_party_cache_defaults().items()},\n"
                "  'env': {k: os.environ[k] for k in ('SGLANG_CACHE_DIR', 'SGLANG_JIT_CACHE_DIR', 'SGLANG_DG_CACHE_DIR', 'DG_JIT_CACHE_DIR', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'FLASHINFER_WORKSPACE_BASE')},\n"
                "}))\n"
            )
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'{script}\n"{python_bin}" - "$1" "$2" "$3" <<\'PY\'\n{probe}PY',
                    "probe",
                    str(repo_root / "python/sglang/srt/environ.py"),
                    str(repo_root / "python/sglang/kernels/jit/utils/compile/cache.py"),
                    str(
                        repo_root / "python/sglang/kernels/jit/utils/compile/sailify.py"
                    ),
                ],
                env={
                    **{
                        k: v
                        for k, v in os.environ.items()
                        if not k.startswith(
                            (
                                "SGLANG_",
                                "DG_",
                                "TRITON_",
                                "TORCHINDUCTOR_",
                                "FLASHINFER_",
                            )
                        )
                    },
                    "HOME": str(home),
                    "PPU_CI_JIT_CACHE_CONTAINER_DIR": str(jit_dir),
                },
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            data = json.loads(result.stdout)
            for label, value in (
                ("cache_root", data["cache_root"]),
                ("sailify_root", data["sailify_root"]),
                *data["third_party"].items(),
                *data["env"].items(),
            ):
                with self.subTest(key=label):
                    resolved = Path(value).resolve()
                    self.assertTrue(resolved.is_relative_to(jit_dir), value)
                    self.assertFalse(resolved.is_relative_to(home), value)


class TestPPUCIWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml

        path = RUNNER.parent.parent / ".github/workflows/pr-test-ppu.yml"
        cls.jobs = yaml.safe_load(path.read_text())["jobs"]

    def test_runtime_image_is_only_configured_by_runner_environment(self):
        import yaml

        path = RUNNER.parent.parent / ".github/workflows/pr-test-ppu.yml"
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        self.assertNotIn("push", workflow["on"])
        for event in ("workflow_dispatch", "workflow_call"):
            self.assertNotIn("runtime_image", workflow["on"][event]["inputs"])
        text = path.read_text()
        for key in (
            "PPU_CI_RUNTIME_IMAGE",
            "PPU_CI_HF_HUB_DIR",
            "PPU_CI_JIT_CACHE_ROOT",
            "PPU_CI_DEVICES",
        ):
            self.assertNotIn(key, text)

    def test_shared_ci_changes_do_not_require_ppu_labels(self):
        """Shared CI edits must not opt unrelated PRs into the PPU label gate."""
        import yaml

        step = next(
            step
            for step in self.jobs["check-changes"]["steps"]
            if step.get("id") == "filter"
        )
        patterns = yaml.safe_load(step["with"]["filters"])["ppu"]
        for path, expected in (
            ("python/sglang/test/ci/ci_register.py", False),
            ("python/sglang/test/ci/ci_utils.py", False),
            ("test/run_suite.py", False),
            (".github/workflows/pr-test-ppu.yml", True),
            ("scripts/ci/ppu/run_test.sh", True),
            ("python/sglang/srt/platforms/sail.py", True),
            ("scripts/ci/ppu/test_ppu_ci_suite.py", True),
            ("test/registered/core/test_basic_sanity_eagle3.py", False),
            ("python/sglang/kernels/ops/quantization/per_token_quant_fp8.py", True),
            ("python/sglang/kernels/ops/activation/silu_mul_quant.py", True),
            ("python/sglang/kernels/jit/csrc/kimi_k3/situ_and_mul.cuh", True),
            (
                "python/sglang/kernels/jit/csrc/attention/sparse_mla_q8kv8_prefill_sm90.cuh",
                False,
            ),
            *(
                (str(p.relative_to(RUNNER.parents[1])), True)
                for p in (RUNNER.parents[1] / "python/sglang").rglob("*sail*")
                if p.is_file() and "__pycache__" not in p.parts
            ),
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns),
                    expected,
                )

        self.assertIn(
            "steps.ppu-tests.outputs.ppu == 'true'",
            self.jobs["check-changes"]["outputs"]["ppu"],
        )

    def test_detects_ppu_registrations_in_either_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git = GitFixture(repo)
            base = git.snapshot()
            path = repo / "test/registered/e2e/moe/test_sail_deepgemm_fused_moe.py"
            path.parent.mkdir(parents=True)
            ppu = f'register_ppu_ci(est_time=1, suite="{SUITE}")\n'
            cuda = 'register_cuda_ci(est_time=1, suite="base-b-test-1-gpu-small")\n'
            for content, expected in (
                (ppu, True),
                (ppu + "# changed", True),
                (cuda, True),
                (cuda + "# changed", False),
                (ppu, True),
                (None, True),
            ):
                with self.subTest(content=content):
                    if content is None:
                        path.unlink()
                    else:
                        path.write_text(content)
                    self.assertEqual(
                        prepare.detect_ppu_test_changes(repo, base, "WORKTREE"),
                        expected,
                    )
                    head = git.snapshot()
                    self.assertEqual(
                        prepare.detect_ppu_test_changes(repo, base, head), expected
                    )
                    base = head

    def test_detects_operator_changes_for_registered_ppu_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git = GitFixture(repo)
            ppu_test = repo / "test/registered/kernels/ops/test_situ_and_mul.py"
            cuda_test = repo / "test/registered/kernels/ops/test_cuda_only.py"
            kernels = repo / "python/sglang/kernels"
            activation = kernels / "ops/activation/__init__.py"
            ppu_op = activation.with_name("kimi_k3_situ_and_mul.py")
            fp8_op = kernels / "ops/quantization/per_token_quant_fp8.py"
            cuda_op = kernels / "ops/custom/cuda_op.py"
            csrc = kernels / "jit/csrc"
            situ = csrc / "kimi_k3/situ_and_mul.cuh"
            helper = kernels / "jit/include/sgl_kernel/situ_helper.cuh"
            sail = csrc / "sail/entry.cu"
            sail_helper = csrc / "shared/sail_helper.h"
            cuda_header = csrc / "attention/sparse_mla_q8kv8_prefill_sm90.cuh"
            shared_ci = repo / "python/sglang/test/ci/ci_register.py"
            files = {
                ppu_test: "from sglang.kernels.ops.activation import situ_and_mul\n"
                f'register_ppu_ci(est_time=1, suite="{SUITE}")\n',
                cuda_test: "from sglang.kernels.ops.custom.cuda_op import run\n"
                'register_cuda_ci(est_time=1, suite="base-b-test-1-gpu-small")\n',
                activation: "from .kimi_k3_situ_and_mul import situ_and_mul\n",
                ppu_op: 'def situ_and_mul():\n    return load_jit("situ", cuda_files=["kimi_k3/situ_and_mul.cuh"])\n',
                situ: "#include <sgl_kernel/situ_helper.cuh>\n",
                helper: "#pragma once\n",
                sail: '#include "../shared/sail_helper.h"\n',
                sail_helper: "#pragma once\n",
                fp8_op: "def quant():\n    if is_sail_runtime():\n        return 1\n",
                cuda_op: f'def run():\n    return load_jit("cuda", cuda_files=["attention/{cuda_header.name}"])\n',
                cuda_header: "#pragma once\n",
                shared_ci: "# ci\n",
            }
            for p, content in files.items():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            base = git.snapshot()

            for path, expected in (
                (activation, True),
                (ppu_op, True),
                (situ, True),
                (helper, True),
                (sail, True),
                (sail_helper, True),
                (fp8_op, True),
                (cuda_op, False),
                (cuda_header, False),
                (shared_ci, False),
            ):
                path.write_text(files[path] + "\n")
                with self.subTest(path=path.name, rev="WORKTREE"):
                    self.assertEqual(
                        prepare.detect_ppu_test_changes(repo, base, "WORKTREE"),
                        expected,
                    )
                head = git.snapshot()
                with self.subTest(path=path.name, rev="commit"):
                    self.assertEqual(
                        prepare.detect_ppu_test_changes(repo, base, head), expected
                    )
                base = head

            # Exercise each revision independently: only one contains the header.
            helper.unlink()
            missing = git.snapshot()
            self.assertTrue(prepare.detect_ppu_test_changes(repo, base, missing))
            helper.write_text(files[helper])
            self.assertTrue(prepare.detect_ppu_test_changes(repo, missing, "WORKTREE"))
            restored = git.snapshot()
            helper.unlink()  # The committed comparison must not read the checkout.
            self.assertTrue(prepare.detect_ppu_test_changes(repo, missing, restored))

    def test_detect_ppu_tests_cli_sanitizes_errors(self):
        script = RUNNER.parent.parent / "scripts/ci/ppu/prepare_runtime.py"
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            git = GitFixture(repo)
            base = git.snapshot()
            bad = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "detect-ppu-tests",
                    "--repo",
                    str(repo),
                    "--base",
                    "not-a-valid-sha",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn("PPU CI:", bad.stderr)
            self.assertNotIn(str(repo), bad.stdout + bad.stderr)
            self.assertNotIn(tmp, bad.stdout + bad.stderr)

            non_literal = repo / "test/registered/ppu/test_non_literal.py"
            non_literal.parent.mkdir(parents=True, exist_ok=True)
            non_literal.write_text(
                f'EST = 1\nregister_ppu_ci(est_time=EST, suite="{SUITE}")\n'
            )
            res = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "detect-ppu-tests",
                    "--repo",
                    str(repo),
                    "--base",
                    base,
                    "--head",
                    "WORKTREE",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), "ppu=true")
            self.assertEqual(res.stderr, "")
            non_literal.write_text("def broken(:\n")
            broken = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "detect-ppu-tests",
                    "--repo",
                    str(repo),
                    "--base",
                    base,
                    "--head",
                    "WORKTREE",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(broken.returncode, 0, broken.stderr)
            self.assertEqual(broken.stdout.strip(), "ppu=false")
            self.assertEqual(broken.stderr, "")

    def test_device_jobs_require_build_but_not_manual_checks(self):
        self.assertEqual(
            self.jobs["check-changes"]["if"],
            "github.repository == 'sgl-project/sglang'",
        )
        self.assertNotIn("ppu-ci-selftest", self.jobs)
        self.assertCountEqual(
            self.jobs["ppu-build"]["needs"], ["check-changes", "pr-gate"]
        )
        self.assertCountEqual(
            self.jobs["ppu-sanity"]["needs"], ["check-changes", "pr-gate", "ppu-build"]
        )
        self.assertCountEqual(
            self.jobs["pr-test-ppu-finish"]["needs"],
            ["pr-gate", "check-changes", "ppu-build", "ppu-sanity"],
        )
        self.assertEqual(
            self.jobs["ppu-sanity"]["if"],
            "needs.check-changes.outputs.ppu == 'true' "
            "&& needs.pr-gate.outputs.opted-in != 'false'",
        )
        self.assertEqual(
            self.jobs["pr-test-ppu-finish"]["if"],
            "always() && needs.check-changes.result != 'skipped' "
            "&& needs.pr-gate.outputs.opted-in != 'false'",
        )
        runtime = RUNNER.parent.parent / "scripts/ci/ppu/build_and_test.sh"
        self.assertNotIn("--hw cpu", runtime.read_text())

    def test_jobs_check_out_the_triggering_ref_and_verify_the_pinned_sha(self):
        # Device jobs check out the triggering ref like the other PR test
        # workflows; the scripts' HEAD == PPU_CI_SOURCE_SHA checks are covered by
        # test_build_rejects_wrong_revision_and_uncommitted_inputs below and by
        # test_source_identity_includes_untracked_and_ignored_inputs in
        # test_ppu_ci_docker.py.
        expected = self.jobs["check-changes"]["steps"][0]["with"]["ref"]
        self.assertEqual(expected, "${{ inputs.ref || github.sha }}")
        for name in ("ppu-build", "ppu-sanity"):
            with self.subTest(job=name):
                job = self.jobs[name]
                checkout = next(
                    step
                    for step in job["steps"]
                    if step.get("uses", "").startswith("actions/checkout@")
                )
                self.assertEqual(checkout["with"]["ref"], expected)
                self.assertEqual(
                    job["env"]["PPU_CI_SOURCE_SHA"],
                    "${{ needs.check-changes.outputs.source-sha }}",
                )

    def test_sanity_runs_on_every_ppu_generation_with_distinct_artifacts(self):
        sanity = self.jobs["ppu-sanity"]
        self.assertEqual(sanity["runs-on"], "${{ matrix.runner }}")
        self.assertIs(sanity["strategy"]["fail-fast"], False)
        self.assertEqual(
            sanity["strategy"]["matrix"]["runner"], ["8-ppu-m890p", "16-ppu-zw810e"]
        )
        self.assertIn("matrix.runner", sanity["name"])
        upload = next(
            step
            for step in sanity["steps"]
            if step.get("name") == "Upload runtime diagnostics"
        )
        self.assertIn("${{ matrix.runner }}", upload["with"]["name"])

    def test_finish_requires_successful_build_and_sanity_when_in_scope(self):
        finish = self.jobs["pr-test-ppu-finish"]["steps"][0]
        statuses = ("success", "failure", "cancelled", "skipped")
        for build, sanity, in_scope in itertools.product(
            statuses, statuses, (True, False)
        ):
            with self.subTest(build=build, sanity=sanity, in_scope=in_scope):
                needs = {
                    name: {"result": "success"}
                    for name in self.jobs["pr-test-ppu-finish"]["needs"]
                }
                needs["ppu-build"] = {"result": build}
                needs["ppu-sanity"] = {"result": sanity}
                result = subprocess.run(
                    ["bash", "-e", "-o", "pipefail", "-c", finish["run"]],
                    env=dict(
                        os.environ,
                        NEEDS_JSON=json.dumps(needs),
                        PPU_IN_SCOPE=str(in_scope).lower(),
                        BUILD_RESULT=build,
                        SANITY_RESULT=sanity,
                    ),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                allowed = {"success"} if in_scope else {"success", "skipped"}
                self.assertEqual(
                    result.returncode == 0,
                    build in allowed and sanity in allowed,
                    result.stdout + result.stderr,
                )
        for variable, job in (
            ("BUILD_RESULT", "ppu-build"),
            ("SANITY_RESULT", "ppu-sanity"),
        ):
            self.assertEqual(finish["env"][variable], "${{ needs." + job + ".result }}")


@unittest.skipUnless(
    sys.platform == "linux" and shutil.which("flock"), "Linux and flock required"
)
class TestPPUManualSelftests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / "repo with spaces"
        directory = self.repo / "scripts/ci/ppu"
        directory.mkdir(parents=True)
        self.script = directory / "run_selftests.sh"
        source = Path(__file__).with_name("run_selftests.sh")
        self.assertTrue(source.is_file(), "Manual selftest entry point is missing")
        self.script.write_bytes(source.read_bytes())
        self.files = [
            "test_ppu_ci_dependencies.py",
            "test_ppu_ci_docker.py",
            "test_ppu_ci_suite.py",
        ]
        self.result_path = self.root / "executed.jsonl"
        self.env = dict(
            os.environ,
            FIXTURE_RESULTS=str(self.result_path),
            FIXTURE_FAILURE="",
            SGLANG_IS_IN_CI="1",
            SGLANG_TEST_MAX_RETRY="9",
            PYTHONDONTWRITEBYTECODE="0",
            HF_HUB_OFFLINE="0",
            PYTHONPATH=str(self.root / "installed"),
        )
        for folder, value in (
            (self.repo / "python", "source"),
            (self.root / "installed", "installed"),
        ):
            folder.mkdir()
            (folder / "selftest_fixture.py").write_text(f"ORIGIN = {value!r}\n")
        for name in self.files:
            (directory / name).write_text(
                "import json, os, unittest\n"
                "from pathlib import Path\n"
                "from selftest_fixture import ORIGIN\n"
                "class Check(unittest.TestCase):\n"
                "    def test_environment(self):\n"
                "        with open(os.environ['FIXTURE_RESULTS'], 'a') as output:\n"
                "            output.write(json.dumps(Path(__file__).name) + '\\n')\n"
                "        self.assertEqual(ORIGIN, 'source')\n"
                "        for key, value in {'SGLANG_IS_IN_CI': '0', 'SGLANG_TEST_MAX_RETRY': '0',\n"
                "                           'HF_HUB_OFFLINE': '1',\n"
                "                           'PYTHONDONTWRITEBYTECODE': '1'}.items():\n"
                "            self.assertEqual(os.environ[key], value)\n"
                "        self.assertNotEqual(Path(__file__).name, os.environ['FIXTURE_FAILURE'])\n"
                "unittest.main()\n"
            )

    def run_entry(self, env=None):
        return subprocess.run(
            [shutil.which("bash"), str(self.script)],
            cwd=self.root,
            env=self.env if env is None else env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_runs_all_files_from_unrelated_working_directory(self):
        result = self.run_entry()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            [json.loads(line) for line in self.result_path.read_text().splitlines()],
            self.files,
        )
        self.assertEqual(result.stderr.count("Ran 1 test"), 3)
        self.assertEqual(list(self.repo.rglob("__pycache__")), [])

    def test_stops_and_propagates_test_failure_or_missing_file(self):
        target = self.script.parent / self.files[1]
        original = target.read_bytes()
        for failure, code in (("assertion", 1), ("exit", 7), ("missing", 2)):
            with self.subTest(failure=failure):
                target.write_bytes(original)
                self.result_path.write_text("")
                self.env["FIXTURE_FAILURE"] = target.name
                if failure == "exit":
                    target.write_text("import sys\nsys.exit(7)\n")
                elif failure == "missing":
                    target.unlink()
                result = self.run_entry()
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                executed = self.result_path.read_text()
                self.assertIn(self.files[0], executed)
                self.assertNotIn(self.files[2], executed)

    def test_missing_prerequisites_fail_before_running_tests(self):
        tools = self.root / "tools"
        tools.mkdir()
        uname = tools / "uname"
        uname.write_text("#!/bin/sh\nprintf '%s\\n' Linux\n")
        uname.chmod(0o755)
        commands = ("flock", "git", "jq", "python3")
        for name in commands:
            (tools / name).symlink_to(shutil.which(name))
        for missing in ("Linux", *commands):
            with self.subTest(missing=missing):
                if missing == "Linux":
                    uname.write_text("#!/bin/sh\nprintf '%s\\n' Darwin\n")
                else:
                    (tools / missing).unlink()
                result = self.run_entry(dict(self.env, PATH=str(tools)))
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(missing, result.stderr)
                self.assertFalse(self.result_path.exists())
                if missing == "Linux":
                    uname.write_text("#!/bin/sh\nprintf '%s\\n' Linux\n")
                else:
                    (tools / missing).symlink_to(shutil.which(missing))


class TestPPURuntimeCache(unittest.TestCase):
    prepare = prepare

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        env = patch.dict(
            os.environ,
            {
                "PPU_CI_HF_HUB_DIR": "",
                "PPU_CI_EXTRA_HF_MODELS": "",
                "PPU_CI_SOURCE_SHA": "a" * 40,
            },
        )
        env.start()
        self.addCleanup(env.stop)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        for name in ("WHEEL_DIR", "ARTIFACT_DIR", "EVAL_CACHE"):
            path = self.root / name
            path.mkdir()
            os.environ["PPU_CI_" + name] = str(path)
        wheels = self.root / "WHEEL_DIR"
        (wheels / "runtime-deps").mkdir()
        names = ["source-sha.txt", "./main.whl", "./runtime-deps/dep.whl"]
        for name in names:
            (wheels / name).write_text("a" * 40 + "\n")
        (wheels / "SHA256SUMS").write_text(
            "".join(f"{prepare.sha256(wheels / name)}  {name}\n" for name in names)
        )
        mmlu = self.root / "EVAL_CACHE/mmlu"
        mmlu.mkdir()
        for name in ("test.jsonl", "test.jsonl.sha256"):
            (mmlu / name).touch()

    def assert_offline(self, plan, configs):
        from huggingface_hub import hf_hub_download

        # Materialize an isolated container root strictly from selected mounts so
        # sibling snapshots and unreferenced blobs cannot resolve through host paths.
        container_root = self.root / "container-view"
        if container_root.exists():
            shutil.rmtree(container_root)
        container_root.mkdir()
        for mount in plan["mounts"]:
            src = Path(mount["source"])
            dst = container_root / mount["target"].lstrip("/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, symlinks=True)
            else:
                shutil.copyfile(src, dst, follow_symlinks=True)

        checkpoints = {}
        for model, checkpoint in plan["model_map"].items():
            checkpoints[model] = container_root / checkpoint.lstrip("/")
        hub = self.root / "offline-hub"
        if hub.exists():
            shutil.rmtree(hub)
        prepare.prepare_model_cache(hub, checkpoints)
        self.assertEqual(configs.keys(), checkpoints.keys())
        for model, config in configs.items():
            resolved = hf_hub_download(
                model, "config.json", cache_dir=hub, local_files_only=True
            )
            self.assertEqual(Path(resolved).read_text(), model)
            self.assertEqual(config.read_text(), model)
            self.assertEqual(
                plan["provenance"][model]["config_sha256"],
                hashlib.sha256(model.encode()).hexdigest(),
            )
        return container_root

    def test_legacy_mounts_prepare_every_model(self):
        configs = {}
        for model, key in prepare.LEGACY_MODEL_PATH_ENVS.items():
            path = self.root / key
            path.mkdir()
            configs[model] = path / "config.json"
            configs[model].write_text(model)
            os.environ[key] = str(path)
        plan = prepare.resolve_host_mounts(self.repo)
        self.assertEqual(
            plan["model_map"]["deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"],
            "/models/mla",
        )
        self.assertEqual(len(plan["mounts"]), 5)
        self.assert_offline(plan, configs)
        os.environ["PPU_CI_EXTRA_HF_MODELS"] = "test/extra"
        with self.assertRaisesRegex(ValueError, "PPU_CI_HF_HUB_DIR"):
            prepare.resolve_host_mounts(self.repo)

    def test_container_prepares_and_checks_every_config_in_both_modes(self):
        from huggingface_hub import hf_hub_download

        def load_eval(name, splits, sample_seed):
            self.assertEqual((name, splits, sample_seed), ("mmlu", ("test",), 0))
            return lambda n: list(range(n))

        modules = {
            "sgl_eval.evals._loader": SimpleNamespace(load_via_prepare=load_eval),
            "sgl_eval.registry": SimpleNamespace(
                get=lambda name: SimpleNamespace(name=name)
            ),
        }
        mmlu = self.root / "EVAL_CACHE/mmlu"
        digest = prepare.sha256(mmlu / "test.jsonl")
        (mmlu / "test.jsonl.sha256").write_text(digest + "\n")
        models = {}
        for model, key in prepare.LEGACY_MODEL_PATH_ENVS.items():
            path = self.root / key
            path.mkdir()
            (path / "config.json").write_text("{}")
            os.environ[key] = models[model] = str(path)
        for mode in ("legacy", "json"):
            home = self.root / mode
            hub = home / "hub"
            if mode == "json":
                models["test/extra"] = next(iter(models.values()))
                for key in prepare.LEGACY_MODEL_PATH_ENVS.values():
                    del os.environ[key]
            os.environ.update(
                HOME=str(home),
                HF_HUB_CACHE=str(hub),
                PPU_CI_MODEL_MAP_JSON=json.dumps(models) if mode == "json" else "",
            )
            checksum = patch.object(prepare, "MMLU_SHA256", digest)
            hub_download = patch(
                "huggingface_hub.hf_hub_download", wraps=hf_hub_download
            )
            with patch.dict(sys.modules, modules), checksum, hub_download as download:
                prepare.main()
            self.assertEqual(
                [call.args for call in download.call_args_list],
                [(m, "config.json") for m in models],
            )
            for call in download.call_args_list:
                self.assertEqual(
                    call.kwargs, dict(cache_dir=hub, local_files_only=True)
                )

    def test_external_checkpoints_and_internal_blobs(self):
        hub = self.root / "hub"
        os.environ.update(
            PPU_CI_HF_HUB_DIR=str(hub), PPU_CI_EXTRA_HF_MODELS="test/extra"
        )
        configs = {}
        expected = []
        internal_snapshots = []
        external_roots = []
        for i, model in enumerate((*prepare.PUBLIC_HF_MODELS, "test/extra")):
            slug = model.replace("/", "--")
            repo = hub / ("models--" + slug)
            (repo / "refs").mkdir(parents=True)
            (repo / "refs/main").write_text("revision\n")
            snapshot = repo / "snapshots/revision"
            snapshot.parent.mkdir()
            if i % 2:
                snapshot.mkdir()
                (repo / "blobs").mkdir()
                config = repo / "blobs/config"
                (snapshot / "config.json").symlink_to("../../blobs/config")
                # Sibling snapshot and unreferenced blob must stay excluded.
                sibling_snap = repo / "snapshots/unselected"
                sibling_snap.mkdir()
                secret_blob = repo / "blobs/unreferenced-secret"
                secret_blob.write_text("secret-sibling")
                (sibling_snap / "config.json").symlink_to(
                    "../../blobs/unreferenced-secret"
                )
                expected.extend([snapshot, config])
                internal_snapshots.append(snapshot)
            else:
                external = self.root / "checkpoints" / slug
                external.mkdir(parents=True)
                snapshot.symlink_to(os.path.relpath(external, snapshot.parent))
                config = external / "config.json"
                expected.append(external)
                external_roots.append(external)
            config.write_text(model)
            configs[model] = config
        plan = prepare.resolve_host_mounts(self.repo)
        mount_sources = [Path(m["source"]) for m in plan["mounts"]]
        self.assertEqual(mount_sources, expected)
        self.assertNotIn("unselected", " ".join(str(p) for p in mount_sources))
        self.assertNotIn("unreferenced-secret", " ".join(str(p) for p in mount_sources))
        self.assertTrue(
            all(p["ref"] == "revision" for p in plan["provenance"].values())
        )
        container_root = self.assert_offline(plan, configs)
        self.assertEqual(list(container_root.rglob("unselected")), [])
        self.assertEqual(list(container_root.rglob("unreferenced-secret")), [])
        for target in (
            self.root,
            "..",
            "../unselected/config.json",
            "../../refs/main",
            "dangling",
        ):
            with self.subTest(layout="internal-snapshot", target=str(target)):
                bad = internal_snapshots[0] / "bad"
                bad.unlink(missing_ok=True)
                bad.symlink_to(target)
                try:
                    with self.assertRaisesRegex(prepare.InvalidInput, "symlink") as ctx:
                        prepare.resolve_host_mounts(self.repo)
                    self.assertNotIn(str(self.root), str(ctx.exception))
                finally:
                    bad.unlink(missing_ok=True)
        for target in (self.root, "..", "dangling"):
            with self.subTest(layout="external", target=str(target)):
                bad = external_roots[0] / "bad"
                bad.unlink(missing_ok=True)
                bad.symlink_to(target)
                try:
                    with self.assertRaisesRegex(prepare.InvalidInput, "symlink") as ctx:
                        prepare.resolve_host_mounts(self.repo)
                    self.assertNotIn(str(self.root), str(ctx.exception))
                finally:
                    bad.unlink(missing_ok=True)

    def test_invalid_extra_ids(self):
        os.environ["PPU_CI_HF_HUB_DIR"] = "configured"
        for invalid in (
            "a/b,a/b",
            prepare.PUBLIC_HF_MODELS[0],
            "a/../b",
            "a/.",
            "../b",
            "a/b,",
            "a/b b",
        ):
            env = patch.dict(os.environ, {"PPU_CI_EXTRA_HF_MODELS": invalid})
            with self.subTest(invalid=invalid), env:
                with self.assertRaisesRegex(ValueError, "PPU_CI_EXTRA_HF_MODELS"):
                    prepare.requested_models()

    def test_hub_ref_resolves_offline_without_writing_checkpoint(self):
        """A newline in refs/main makes offline hub lookups miss the snapshot."""
        from huggingface_hub import hf_hub_download

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text('{"model_type": "llama"}')
            hub = root / "hub"
            self.prepare.prepare_model_cache(hub, {"test/model": checkpoint})
            resolved = hf_hub_download(
                "test/model", "config.json", cache_dir=hub, local_files_only=True
            )
            self.assertEqual(Path(resolved).resolve(), checkpoint / "config.json")
            self.assertEqual(list(checkpoint.iterdir()), [checkpoint / "config.json"])

    def test_eval_cache_copy_is_independent_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            (source / "mmlu").mkdir(parents=True)
            data = source / "mmlu/test.jsonl"
            marker = source / "mmlu/test.jsonl.sha256"
            content = b'{"question": "fixture"}\n'
            digest = hashlib.sha256(content).hexdigest()
            data.write_bytes(content)
            marker.write_text(digest + "\n")
            with patch.object(self.prepare, "MMLU_SHA256", digest):
                destination = root / "private"
                self.prepare.prepare_mmlu_cache(source, destination)
                copied = destination / "mmlu/test.jsonl"
                self.assertFalse(copied.is_symlink())
                self.assertFalse(copied.samefile(data))
                self.assertEqual(copied.read_bytes(), content)
                copied.write_text("private cache update")
                self.assertEqual(data.read_bytes(), content)
                for corrupt in (data, marker):
                    with self.subTest(corrupt=corrupt.name):
                        original = corrupt.read_bytes()
                        corrupt.write_text("corrupted")
                        with self.assertRaisesRegex(ValueError, "MMLU"):
                            self.prepare.prepare_mmlu_cache(source, root / "rejected")
                        self.assertFalse((root / "rejected").exists())
                        corrupt.write_bytes(original)
                marker.unlink()
                with self.assertRaises(FileNotFoundError):
                    self.prepare.prepare_mmlu_cache(source, root / "missing")


class TestPPUBuildProvenance(unittest.TestCase):
    @staticmethod
    def fixture_script(repo):
        source = RUNNER.parent.parent / "scripts/ci/ppu/build_and_test.sh"
        script = repo / "scripts/ci/ppu/build_and_test.sh"
        script.parent.mkdir(parents=True)
        text = source.read_text()
        if sys.platform == "darwin":
            # These negative tests capture stdout/stderr directly. Sandboxed
            # macOS bash cannot open /dev/fd for the container's tee logger.
            # Keep the actual build, inventory and revision checks unchanged.
            text = text.replace(
                'exec > >(tee "$artifacts/$phase.log") 2>&1', "exec 2>&1"
            )
        script.write_text(text)
        return script

    def test_build_rejects_wrong_revision_and_uncommitted_inputs(self):
        """HEAD alone cannot identify a build that also consumes uncommitted files."""
        for state in ("revision", "tracked", "untracked", "ignored"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                repo = root / "repo"
                script = self.fixture_script(repo)
                (repo / ".gitignore").write_text("ignored\n")
                (repo / "tracked").write_text("committed")
                wheels = root / "wheels"
                wheels.mkdir()
                env = dict(
                    os.environ,
                    GIT_CONFIG_GLOBAL=os.devnull,
                    GIT_CONFIG_NOSYSTEM="1",
                    PPU_CI_ARTIFACT_DIR=str(root / "artifacts"),
                    PPU_CI_WHEEL_DIR=str(wheels),
                    PPU_SDK=str(root / "missing-sdk"),
                )
                sha = GitFixture(repo).snapshot()
                env["PPU_CI_SOURCE_SHA"] = "0" * 40 if state == "revision" else sha
                if state != "revision":
                    (repo / state).write_text("uncommitted")
                result = subprocess.run(
                    ["bash", str(script), "build"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Source checkout", result.stdout + result.stderr)

    def test_runtime_rejects_unlisted_wheel_before_installation(self):
        """A valid manifest must not leave additional installable wheels unchecked."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = self.fixture_script(root / "repo")
            wheels = root / "wheels"
            (wheels / "runtime-deps").mkdir(parents=True)
            files = ("source-sha.txt", "./sglang.whl", "./runtime-deps/sailify.whl")
            manifest = []
            for name in files:
                content = b"fixture"
                (wheels / name).write_bytes(content)
                manifest.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
            (wheels / "SHA256SUMS").write_text("".join(manifest))
            (wheels / "unchecked.whl").write_text("not covered by the manifest")
            result = subprocess.run(
                ["bash", str(script), "test"],
                env=dict(
                    os.environ,
                    PPU_CI_SOURCE_SHA="fixture",
                    PPU_CI_ARTIFACT_DIR=str(root / "artifacts"),
                    PPU_CI_WHEEL_DIR=str(wheels),
                ),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Wheel manifest", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
