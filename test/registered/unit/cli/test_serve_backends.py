# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import json
import shlex
import sys
import tempfile
import unittest
from importlib import resources
from pathlib import Path
from unittest.mock import MagicMock, patch

from sglang.cli import catalog, interactive
from sglang.cli.interactive import (
    EDITOR_HEADER,
    command_argv,
    edit_flags,
    format_command,
    recipes_for_this_machine,
    run_guide,
)
from sglang.cli.main import main
from sglang.cli.serve import serve
from sglang.cli.serve_backends import (
    SERVE_BACKEND_API_VERSION,
    ServeBackend,
    ServeBackendDetection,
    ServeBackendRegistry,
    ServeRequest,
)
from sglang.srt.server_args import compute_world_size, prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _make_entry_point(name, factory, distribution=None):
    entry_point = MagicMock()
    entry_point.name = name
    entry_point.value = f"fake_{name}:create_backend"
    entry_point.load.return_value = factory
    if distribution is None:
        entry_point.dist = None
    else:
        entry_point.dist = MagicMock()
        entry_point.dist.name = distribution
    return entry_point


def _backend(*, detector=None, requires_model_path=True, api_version=None):
    if api_version is None:
        api_version = SERVE_BACKEND_API_VERSION
    return ServeBackend(
        api_version=api_version,
        run=MagicMock(),
        detect=detector,
        requires_model_path=requires_model_path,
    )


class TestServeBackendRegistry(unittest.TestCase):
    @patch("sglang.cli.serve_backends.entry_points")
    def test_listing_does_not_import_out_of_tree_backends(self, mock_entry_points):
        factory = MagicMock(return_value=_backend())
        entry_point = _make_entry_point("omni", factory)
        mock_entry_points.return_value = [entry_point]

        registry = ServeBackendRegistry({"llm": _backend()})

        self.assertEqual(registry.available_names, ("llm", "omni"))
        entry_point.load.assert_not_called()
        factory.assert_not_called()

    @patch("sglang.cli.serve_backends.entry_points")
    def test_explicit_selection_only_loads_selected_backend(self, mock_entry_points):
        omni_entry_point = _make_entry_point(
            "omni", MagicMock(return_value=_backend()), "sglang-omni"
        )
        other_entry_point = _make_entry_point(
            "other", MagicMock(return_value=_backend()), "other-project"
        )
        mock_entry_points.return_value = [omni_entry_point, other_entry_point]

        registry = ServeBackendRegistry({"llm": _backend()})
        registered = registry.get("omni")

        self.assertEqual(registered.name, "omni")
        self.assertEqual(registered.distribution, "sglang-omni")
        omni_entry_point.load.assert_called_once_with()
        other_entry_point.load.assert_not_called()

    @patch("sglang.cli.serve_backends.entry_points")
    def test_auto_detection_selects_one_unique_match(self, mock_entry_points):
        matching = _backend(
            detector=MagicMock(return_value=ServeBackendDetection.MATCH)
        )
        non_matching = _backend(
            detector=MagicMock(return_value=ServeBackendDetection.NO_MATCH)
        )
        mock_entry_points.return_value = [
            _make_entry_point("omni", lambda: matching),
            _make_entry_point("speech", lambda: non_matching),
        ]
        registry = ServeBackendRegistry({"llm": _backend()})
        request = ServeRequest(argv=("--model-path", "model"), model_path="model")

        self.assertEqual(registry.auto_detect(request).name, "omni")

    @patch("sglang.cli.serve_backends.entry_points")
    def test_auto_detection_rejects_ambiguous_matches(self, mock_entry_points):
        mock_entry_points.return_value = [
            _make_entry_point(
                "omni",
                lambda: _backend(
                    detector=MagicMock(return_value=ServeBackendDetection.MATCH)
                ),
            ),
            _make_entry_point(
                "speech",
                lambda: _backend(
                    detector=MagicMock(return_value=ServeBackendDetection.MATCH)
                ),
            ),
        ]
        registry = ServeBackendRegistry({"llm": _backend()})
        request = ServeRequest(argv=("--model-path", "model"), model_path="model")

        with self.assertRaisesRegex(RuntimeError, "Multiple serve backends matched"):
            registry.auto_detect(request)

    @patch("sglang.cli.serve_backends.entry_points")
    def test_broken_optional_detector_does_not_block_llm_fallback(
        self, mock_entry_points
    ):
        broken_entry_point = _make_entry_point("broken", MagicMock())
        broken_entry_point.load.side_effect = ImportError("optional dependency missing")
        mock_entry_points.return_value = [broken_entry_point]
        llm = _backend()
        registry = ServeBackendRegistry({"llm": llm})
        request = ServeRequest(argv=("--model-path", "model"), model_path="model")

        with self.assertLogs("sglang.cli.serve_backends", level="WARNING"):
            selected = registry.auto_detect(request)

        self.assertIs(selected.backend, llm)
        with self.assertRaisesRegex(RuntimeError, "Failed to load serve backend"):
            registry.get("broken")

    @patch("sglang.cli.serve_backends.entry_points")
    def test_duplicate_provider_names_are_rejected_when_selected(
        self, mock_entry_points
    ):
        mock_entry_points.return_value = [
            _make_entry_point("omni", lambda: _backend(), "provider-a"),
            _make_entry_point("omni", lambda: _backend(), "provider-b"),
        ]
        registry = ServeBackendRegistry({"llm": _backend()})

        with self.assertRaisesRegex(RuntimeError, "provider-a, provider-b"):
            registry.get("omni")

    @patch("sglang.cli.serve_backends.entry_points")
    def test_out_of_tree_backend_cannot_replace_builtin(self, mock_entry_points):
        mock_entry_points.return_value = [
            _make_entry_point("llm", lambda: _backend(), "bad-provider")
        ]

        with self.assertRaisesRegex(RuntimeError, "cannot replace"):
            ServeBackendRegistry({"llm": _backend()})

    @patch("sglang.cli.serve_backends.entry_points")
    def test_backend_api_version_is_validated(self, mock_entry_points):
        mock_entry_points.return_value = [
            _make_entry_point(
                "future",
                lambda: _backend(api_version=SERVE_BACKEND_API_VERSION + 1),
            )
        ]
        registry = ServeBackendRegistry({"llm": _backend()})

        with self.assertRaisesRegex(RuntimeError, "uses API version"):
            registry.get("future")


DIFFUSION_MODELS = {"black-forest-labs/FLUX.1-dev", "Qwen-Image"}


DEEPSEEK_V4_H200 = r"""
sglang serve \
  --trust-remote-code \
  --model-path deepseek-ai/DeepSeek-V4-Pro-0813 \
  --tp 8 \
  --moe-runner-backend flashinfer_mxfp4 \
  --speculative-algorithm DSPARK \
  --mem-fraction-static 0.90 \
  --host 0.0.0.0 \
  --port 30000
"""

QWEN38_GB300_MULTI_NODE = r"""
SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK=2048 \
EP_DISABLE_GIN=1 \
sglang serve \
  --trust-remote-code \
  --model-path Qwen/Qwen3.8-2.4T-A95B-FP8 \
  --tp-size 16 \
  --attn-dp-size 4 \
  --nnodes 4 \
  --node-rank <node-rank> \
  --dist-init-addr <node0-ip>:20000 \
  --ep-size 16 \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --cuda-graph-bs-decode 1 2 4 8 16 32 \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 \
  --port 30000
"""

KIMI_K3_B200 = r"""
sglang serve \
  --trust-remote-code \
  --model-path moonshotai/Kimi-K3 \
  --tp-size 16 \
  --mem-fraction-static 0.85 \
  --model-loader-extra-config '{"enable_multithread_load": true}' \
  --host 0.0.0.0 \
  --port 30000
"""

DIRECT_LAUNCH_CASES = {
    "docs quickstart, positional model": (
        ["Qwen/Qwen3-0.6B", "--host", "127.0.0.1", "--port", "30000"],
        "llm",
        ["--model-path", "Qwen/Qwen3-0.6B", "--host", "127.0.0.1", "--port", "30000"],
    ),
    "CI popen_launch_server": (
        ["--model-path", "meta-llama/Llama-3.1-8B-Instruct"]
        + ["--host", "127.0.0.1", "--port", "21000"],
        "llm",
        None,
    ),
    "--model-path=value": (
        ["--model-path=Qwen/Qwen3-8B", "--tp-size", "2"],
        "llm",
        None,
    ),
    "--model alias": (["--model", "Qwen/Qwen3-8B", "--tp", "2"], "llm", None),
    "explicit llm backend": (
        ["Qwen/Qwen3-8B", "--model-type", "llm", "--tp-size", "2"],
        "llm",
        ["--model-path", "Qwen/Qwen3-8B", "--tp-size", "2"],
    ),
    "explicit backend, = form": (
        ["--model-type=llm", "--model-path", "Qwen/Qwen3-8B"],
        "llm",
        ["--model-path", "Qwen/Qwen3-8B"],
    ),
    "diffusion model detected": (
        ["black-forest-labs/FLUX.1-dev", "--port", "30000"],
        "diffusion",
        ["--model-path", "black-forest-labs/FLUX.1-dev", "--port", "30000"],
    ),
    "bare model without a Cookbook command": (
        ["Qwen/Qwen3-8B"],
        "llm",
        ["--model-path", "Qwen/Qwen3-8B"],
    ),
    "bare diffusion model": (
        ["black-forest-labs/FLUX.1-dev"],
        "diffusion",
        ["--model-path", "black-forest-labs/FLUX.1-dev"],
    ),
    "explicit diffusion backend": (
        ["black-forest-labs/flux-3-action-droid", "--model-type", "diffusion"],
        "diffusion",
        ["--model-path", "black-forest-labs/flux-3-action-droid"],
    ),
    "cookbook DeepSeek-V4 on H200": (command_argv(DEEPSEEK_V4_H200), "llm", None),
    "cookbook Qwen3.8 on GB300, multi-node": (
        command_argv(QWEN38_GB300_MULTI_NODE),
        "llm",
        None,
    ),
    "cookbook Kimi-K3 on B200, JSON flag": (command_argv(KIMI_K3_B200), "llm", None),
}

QWEN = "Qwen/Qwen3.8-Flash-Next"
QWEN_NVFP4 = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
H200 = "NVIDIA H200"

GUIDE_CASES = {
    "bare model": ([QWEN], (QWEN, False)),
    "--dry-run after the model": ([QWEN, "--dry-run"], (QWEN, True)),
    "--dry-run before the model": (["--dry-run", QWEN], (QWEN, True)),
    "short name": (["qwen3.8-flash-next:fp8"], ("Qwen/Qwen3.8-Flash-Next-FP8", False)),
    "short name with --dry-run": (
        ["qwen3.8-flash-next:fp8", "--dry-run"],
        ("Qwen/Qwen3.8-Flash-Next-FP8", True),
    ),
}


class TestServeDirectLaunch(CustomTestCase):
    def _run(self, argv, gpus=(H200, 4)):
        ran = []

        def capture(name):
            return lambda request: ran.append((name, request.argv))

        def guide(model, recipes, dry_run):
            ran.append(("guide", (model, dry_run)))

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(interactive, "_detect_gpus", return_value=gpus)
            )
            stack.enter_context(patch("sglang.cli.serve.run_guide", guide))
            stack.enter_context(patch("sglang.cli.serve._run_llm", capture("llm")))
            stack.enter_context(
                patch("sglang.cli.serve._run_diffusion", capture("diffusion"))
            )
            stack.enter_context(
                patch(
                    "sglang.cli.serve.get_is_diffusion_model",
                    lambda path: path in DIFFUSION_MODELS,
                )
            )
            stack.enter_context(
                patch("sglang.cli.serve_backends.entry_points", return_value=[])
            )
            stack.enter_context(patch("sglang.srt.plugins.load_plugins"))
            stack.enter_context(patch("sglang.cli.serve.kill_process_tree"))
            serve(None, list(argv))
        return ran

    def _serve(self, argv):
        ran = self._run(argv)
        self.assertEqual(len(ran), 1)
        return ran[0]

    def _assert_cases(self, cases):
        for name, (argv, backend, received) in cases.items():
            with self.subTest(name):
                expected = tuple(argv if received is None else received)
                self.assertEqual(self._serve(argv), (backend, expected))

    def test_bare_model_opens_guide(self):
        for name, (argv, expected) in GUIDE_CASES.items():
            with self.subTest(name):
                self.assertEqual(self._serve(argv), ("guide", expected))

    def test_diffusion_short_name_reaches_diffusion_backend(self):
        self.assertEqual(
            self._serve(["Qwen-Image"]),
            ("diffusion", ("--model-path", "Qwen-Image")),
        )

    def test_local_defaults_directory_launches_without_reading_metadata(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            Path("_defaults").mkdir()
            self.assertEqual(
                self._serve(["_defaults"]),
                ("llm", ("--model-path", "_defaults")),
            )

    def test_missing_short_name_loads_catalog_once(self):
        stderr = io.StringIO()
        with (
            patch.object(
                catalog, "load_models", wraps=catalog.load_models
            ) as load_models,
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as ctx,
        ):
            self._run(["qwen5"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertEqual(load_models.call_count, 1)

    def test_dry_run_with_explicit_args_prints_without_launching(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            ran = self._run(["--model-path", "Qwen/Qwen3-8B", "--tp", "2", "--dry-run"])
        self.assertEqual(ran, [])
        self.assertEqual(
            stdout.getvalue(), "sglang serve --model-path Qwen/Qwen3-8B --tp 2\n"
        )

    def test_model_without_a_command_for_this_machine_launches_directly(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            ran = self._run([QWEN], gpus=(H200, 8))
        self.assertEqual(ran, [("llm", ("--model-path", QWEN))])
        self.assertIn("on 8x NVIDIA H200 (it has", stderr.getvalue())
        self.assertIn("launching it with the default flags", stderr.getvalue())

    def test_missing_model_is_rejected(self):
        for argv in ([], ["--dry-run"]):
            with self.subTest(argv):
                with self.assertRaisesRegex(Exception, "--model-path is required"):
                    self._run(argv)


def _exported():
    return {
        path.name.removesuffix(".json").replace("--", "/"): json.loads(path.read_text())
        for path in (resources.files("sglang.cli") / "_commands").iterdir()
        if path.name.endswith(".json") and not path.name.startswith("_")
    }


def _recipe(model, hw, mode):
    return next(e for e in _exported()[model] if e["hw"] == hw and e["mode"] == mode)


def _launch_argv(argv):
    return [sys.executable, "-m", "sglang.cli.main", "serve", *argv]


# Recipes with CLI options only available on a model-support branch. A model
# may have both parseable and branch-only recipes; parsing does not prove it runs.
BRANCH_ONLY_CLI_MODES = {}


def _requires_branch_cli(model, entry):
    modes = BRANCH_ONLY_CLI_MODES.get(model, ())
    return modes is None or entry["mode"] in modes


def _main_cli_recipes():
    """(model, entry) for commands expected to parse on main."""
    return [
        (model, entry)
        for model, entries in _exported().items()
        for entry in entries
        if not _requires_branch_cli(model, entry)
    ]


class TestExportedCookbookCommands(CustomTestCase):
    def test_every_hardware_is_detected(self):
        """A Cookbook hardware id the Guide cannot detect ships commands it never
        picks; add its device name to _HARDWARE or skip it in export_commands.mjs."""
        detected = {hw for _, hardware in interactive._HARDWARE for hw in hardware}
        exported = {e["hw"] for entries in _exported().values() for e in entries}
        self.assertLessEqual(exported, detected)

    def test_guide_sees_one_command_per_pick(self):
        """Two spellings of one GPU must not give the Guide
        two commands for one pick, of which it would silently run the first."""
        device = {
            hw: name for name, hardware in interactive._HARDWARE for hw in hardware
        }
        for model, entries in _exported().items():
            picks = [(device[e["hw"]], e["gpus"], e["mode"]) for e in entries]
            with self.subTest(model):
                self.assertEqual(len(picks), len(set(picks)))

    def test_branch_only_commands_still_fail_to_parse(self):
        """Drop an exception once the branch-specific CLI options land in main."""
        exported = _exported()
        for model in BRANCH_ONLY_CLI_MODES:
            entries = [
                entry for entry in exported[model] if _requires_branch_cli(model, entry)
            ]
            self.assertTrue(entries, model)
            for entry in entries:
                with (
                    self.subTest(entry["url"]),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    prepare_server_args(command_argv(entry["command"]))

    def test_every_command_parses_as_server_args(self):
        recipes = _main_cli_recipes()
        self.assertTrue(recipes)
        for model, entry in recipes:
            with self.subTest(entry["url"]):
                server_args = prepare_server_args(command_argv(entry["command"]))
                self.assertEqual(server_args.model_path, model)
                gpus = compute_world_size(
                    dp_size=server_args.dp_size,
                    tp_size=server_args.tp_size,
                    pp_size=server_args.pp_size,
                )
                self.assertEqual(entry["gpus"], gpus)
                prefix = entry["command"].split("sglang serve")[0]
                env_lines = [
                    line.rstrip(" \\")
                    for line in prefix.splitlines()
                    if line.strip() and not line.startswith("#")
                ]
                self.assertEqual(
                    env_lines,
                    [f"{key}={value}" for key, value in entry["env"].items()],
                )


class _PipedStdout(io.StringIO):
    """A piped stdout across exec: only what was flushed before it survives."""

    def __init__(self):
        super().__init__()
        self.flushed = ""

    def flush(self):
        super().flush()
        self.flushed = self.getvalue()


class TestCliGuide(CustomTestCase):
    def _guide(self, model, *, device, gpus, answers=None, dry_run=False):
        """Run the Guide on a fake machine; passing answers makes it a terminal."""
        stdout, stderr = _PipedStdout(), io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(interactive, "_detect_gpus", return_value=(device, gpus))
            )
            stack.enter_context(
                patch.object(
                    interactive, "_is_terminal", return_value=answers is not None
                )
            )
            stack.enter_context(patch("builtins.input", side_effect=answers or []))
            execvpe = stack.enter_context(patch.object(interactive.os, "execvpe"))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            try:
                recipes = recipes_for_this_machine(model)
                if recipes:
                    run_guide(model=model, recipes=recipes, dry_run=dry_run)
            except SystemExit as e:
                return execvpe, stdout.getvalue(), stderr.getvalue(), e
        printed = stdout.flushed if execvpe.called else stdout.getvalue()
        return execvpe, printed, stderr.getvalue(), None

    def test_launches_the_printed_cookbook_command(self):
        """A piped stdout (an agent) gets the command; exec drops unflushed output."""
        recipe = _recipe(QWEN, "h200", "low-latency")
        execvpe, stdout, stderr, exit = self._guide(QWEN, device=H200, gpus=4)

        self.assertIsNone(exit)
        self.assertEqual(stdout, recipe["command"] + "\n")
        self.assertIn("Mode: low-latency (default", stderr)
        self.assertIn(f'run "sglang serve {QWEN} --dry-run"', stderr)
        execvpe.assert_called_once()
        file, argv, _env = execvpe.call_args.args
        self.assertEqual(file, sys.executable)
        self.assertEqual(argv, _launch_argv(command_argv(recipe["command"])))

    def test_recipe_follows_visible_gpu_count(self):
        recipe = _recipe(QWEN_NVFP4, "b200", "low-latency")
        execvpe, _, _, _ = self._guide(QWEN_NVFP4, device="NVIDIA B200", gpus=1)
        self.assertEqual(
            execvpe.call_args.args[1], _launch_argv(command_argv(recipe["command"]))
        )

        execvpe, _, stderr, exit = self._guide(QWEN, device=H200, gpus=8)
        self.assertIsNone(exit)
        execvpe.assert_not_called()
        self.assertIn("on 8x NVIDIA H200", stderr)
        self.assertIn("4x h200", stderr)
        self.assertIn("CUDA_VISIBLE_DEVICES", stderr)

    def test_recipe_env_reaches_the_server_unless_exported(self):
        recipe = _recipe(QWEN_NVFP4, "rtxpro6000", "low-latency")
        with patch.dict(interactive.os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "mine"}):
            execvpe, stdout, stderr, _ = self._guide(
                QWEN_NVFP4,
                device="NVIDIA RTX PRO 6000 Blackwell Server Edition",
                gpus=1,
            )
        self.assertTrue(stdout.startswith("PYTORCH_CUDA_ALLOC_CONF="))
        self.assertIn("Using your exported PYTORCH_CUDA_ALLOC_CONF", stderr)
        env = execvpe.call_args.args[2]
        self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "mine")
        self.assertEqual(
            env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"],
            recipe["env"]["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"],
        )

    def test_no_command_for_this_machine_falls_back(self):
        for name, device, gpus, message in (
            ("unknown GPU", "NVIDIA A100-SXM4-80GB", 4, "4x NVIDIA A100"),
            ("no GPU", None, 0, "this machine (no GPU)"),
        ):
            with self.subTest(name):
                execvpe, _, stderr, exit = self._guide(QWEN, device=device, gpus=gpus)
                self.assertIsNone(exit)
                execvpe.assert_not_called()
                self.assertIn(message, stderr)
                self.assertIn("launching it with the default flags", stderr)

    def test_a100_80gb_detection_excludes_40gb_mig_and_a1000(self):
        for device, expected in (
            ("NVIDIA A100-SXM4-80GB", ("a100",)),
            ("NVIDIA A100 80GB PCIe", ("a100",)),
            ("NVIDIA A100-SXM4-40GB", ()),
            ("NVIDIA A100 80GB PCIe MIG 1g.10gb", ()),
            ("NVIDIA RTX A1000 80GB", ()),
        ):
            with self.subTest(device=device):
                self.assertEqual(interactive._hardware_ids(device), expected)
        model = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
        for device, hw in (
            ("NVIDIA A100-SXM4-80GB", "a100"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "rtxpro6000"),
        ):
            with self.subTest(hw=hw):
                recipe = _recipe(model, hw, "balanced")
                execvpe, _, _, exit = self._guide(model, device=device, gpus=1)
                self.assertIsNone(exit)
                self.assertEqual(
                    execvpe.call_args.args[1],
                    _launch_argv(command_argv(recipe["command"])),
                )

    def test_dry_run_prints_without_launching(self):
        recipe = _recipe(QWEN, "h200", "low-latency")
        for answers in (None, []):
            with self.subTest(terminal=answers is not None):
                execvpe, stdout, stderr, exit = self._guide(
                    QWEN, device=H200, gpus=4, answers=answers, dry_run=True
                )
                self.assertIsNone(exit)
                execvpe.assert_not_called()
                self.assertEqual(stdout, recipe["command"] + "\n")
                self.assertNotIn("--dry-run", stderr)

    def test_terminal_asks_flag_edits_of_the_default_mode(self):
        """The Guide never asks for a mode: every answer here is a flag edit."""
        recipe = _recipe(QWEN, "h200", "low-latency")
        expected = command_argv(recipe["command"])
        expected[expected.index("--port") + 1] = "8000"
        i = expected.index("--reasoning-parser")
        del expected[i : i + 2]

        execvpe, stdout, stderr, _ = self._guide(
            QWEN,
            device=H200,
            gpus=4,
            answers=["--port 8000", "!--reasoning-parser", ""],
        )

        self.assertIn(
            "Mode: low-latency (default; available: low-latency, high-throughput)",
            stderr,
        )
        self.assertEqual(execvpe.call_args.args[1], _launch_argv(expected))
        self.assertTrue(stdout.startswith(recipe["command"] + "\n"))
        self.assertTrue(
            stdout.endswith(format_command(env=recipe["env"], argv=expected) + "\n")
        )

    def test_terminal_edits_the_whole_command_in_an_editor(self):
        """What the user saves in $VISUAL launches, env lines included."""
        recipe = _recipe(QWEN_NVFP4, "rtxpro6000", "low-latency")
        argv = edit_flags(
            argv=command_argv(recipe["command"]),
            edits="--port 8000 !--reasoning-parser",
        )
        opened = []

        def editor(args):
            path = Path(args[-1])
            opened.append((args[:-1], path.read_text()))
            path.write_text(
                "# Rewritten on one line, one env var dropped.\n"
                f"PYTORCH_CUDA_ALLOC_CONF='a b' sglang serve {shlex.join(argv)}\n"
            )
            return 0

        with (
            patch.dict(interactive.os.environ, {"VISUAL": "code --wait"}),
            patch.object(interactive.subprocess, "call", side_effect=editor),
        ):
            execvpe, stdout, _, _ = self._guide(
                QWEN_NVFP4,
                device="NVIDIA RTX PRO 6000 Blackwell Server Edition",
                gpus=1,
                answers=["e", ""],
            )

        original = format_command(
            env=recipe["env"], argv=command_argv(recipe["command"])
        )
        self.assertEqual(
            opened, [(["code", "--wait"], EDITOR_HEADER + original + "\n")]
        )
        _, launched, env = execvpe.call_args.args
        self.assertEqual(launched, _launch_argv(argv))
        self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "a b")
        self.assertNotIn("SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK", env)
        edited = {"PYTORCH_CUDA_ALLOC_CONF": "a b"}
        self.assertTrue(stdout.endswith(format_command(env=edited, argv=argv) + "\n"))

    def test_eof_or_ctrl_c_cancels_without_launching(self):
        for error in (EOFError, KeyboardInterrupt):
            for answers in ([error()], ["--port 8000", error()]):
                with self.subTest(error=error.__name__, turn=len(answers)):
                    execvpe, _, stderr, exit = self._guide(
                        QWEN, device=H200, gpus=4, answers=answers
                    )
                    execvpe.assert_not_called()
                    self.assertEqual(exit.code, 130)
                    self.assertIn("Cancelled", stderr)
        with (
            self.subTest("Ctrl-C in the editor"),
            patch.object(interactive.subprocess, "call", side_effect=KeyboardInterrupt),
        ):
            execvpe, _, stderr, exit = self._guide(
                QWEN, device=H200, gpus=4, answers=["e"]
            )
            execvpe.assert_not_called()
            self.assertEqual(exit.code, 130)
            self.assertIn("Cancelled", stderr)


class TestShortNames(CustomTestCase):
    def _resolve(self, name, *, device=None, gpus=0):
        stderr = io.StringIO()
        with (
            patch.object(interactive, "_detect_gpus", return_value=(device, gpus)),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                return interactive.resolve_model(name), stderr.getvalue()
            except SystemExit as e:
                return e.code, stderr.getvalue()

    def test_find_and_catalog_integrity(self):
        models = catalog.load_models()
        for model in models:
            with self.subTest(model.path):
                named, _, _ = catalog.find(name=model.series, models=models)
                self.assertIn(model, named)

        named, quant, _ = catalog.find(name="Hy4-FP8", models=models)
        self.assertEqual(([m.path for m in named], quant), (["tencent/Hy4-FP8"], None))
        named, quant, _ = catalog.find(name="hy4:fp8", models=models)
        self.assertEqual(quant, "fp8")
        self.assertGreater(len(named), 1)
        for missing in ("qwen3", "deepseek-v3"):
            named, quant, _ = catalog.find(name=missing, models=models)
            self.assertEqual((named, quant), ([], None))
        named, _, _ = catalog.find(name="deepseek-v4", models=models)
        self.assertTrue(all("V4.1" not in m.path for m in named))

    def test_resolve_short_names(self):
        cases = (
            ("Qwen/Qwen4-35B-A3B", H200, 1, "Qwen/Qwen4-35B-A3B"),
            ("qwen4", H200, 1, "Qwen/Qwen4-35B-A3B"),
            ("qwen4", "NVIDIA GeForce RTX 5090", 1, "RadixArk/Qwen4-35B-A3B-NVFP4"),
            ("qwen4:nvfp4", "NVIDIA B200", 1, "RadixArk/Qwen4-35B-A3B-NVFP4"),
            ("qwen3.8:fp8", H200, 1, "Qwen/Qwen3.8-27B-FP8"),
            ("qwen3.8:fp8", H200, 4, "Qwen/Qwen3.8-Flash-Next-FP8"),
            ("qwen3.8:bf16", H200, 1, "Qwen/Qwen3.8-27B"),
            ("qwen3.8-27b", None, 0, "Qwen/Qwen3.8-27B-FP8"),
            (
                "qwen3.8-27b:nvfp4",
                "NVIDIA GB300",
                1,
                "RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead",
            ),
            ("qwen3.8-27b:bf16", "NVIDIA GeForce RTX 5090", 1, "Qwen/Qwen3.8-27B"),
            ("Jais-3-7B", "NVIDIA H100", 1, "IFM/Jais-3-7B"),
            ("Jais_3_7B", "NVIDIA H100", 1, "IFM/Jais-3-7B"),
            ("Jais-3-7B:bf16", "NVIDIA H100", 1, "IFM/Jais-3-7B"),
            ("DeepSeek-V4-Flash", H200, 4, "deepseek-ai/DeepSeek-V4-Flash"),
            ("Ling-3.0-flash:fp8", H200, 2, "inclusionAI/Ling-3.0-flash-fp8"),
            ("Inkling-Small", "NVIDIA B300", 4, "thinkingmachines/Inkling-Small-NVFP4"),
            ("Hy4-preview:mxfp8", "NVIDIA B300", 4, "tencent/Hy4-preview-FP8"),
            ("Hy4_preview_FP8", "NVIDIA B300", 4, "tencent/Hy4-preview-FP8"),
            ("hy4", H200, 8, "tencent/Hy4-FP8"),
            ("beam-1.0", "NVIDIA B300", 4, "reflection/Beam-1.0-501B-A23B-NVFP4"),
            ("beam-1.0", H200, 8, "reflection/Beam-1.0-501B-A23B-FP8"),
            ("paddleocr-vl", H200, 1, "PaddlePaddle/PaddleOCR-VL-1.6"),
            (
                "MiniMax-M3.1-Flash:mxfp4",
                "AMD Instinct MI355X",
                4,
                "amd/MiniMax-M3.1-Flash-Quark-MXFP4",
            ),
            (
                "Muse-Spark-Open-816B-A42B:mxfp4",
                "AMD Instinct MI355X",
                4,
                "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4",
            ),
            ("Muse-Glimmer-30B:nvfp4", "NVIDIA B300", 1, "RadixArk/Muse-Glimmer-NVFP4"),
        )
        for name, device, gpus, expected in cases:
            with self.subTest(name=name, device=device, gpus=gpus):
                result, _ = self._resolve(name, device=device, gpus=gpus)
                self.assertEqual(result, expected)

        _, stderr = self._resolve("qwen4", device=H200, gpus=1)
        self.assertIn('"sglang serve Qwen/Qwen4-35B-A3B-FP8"', stderr)
        self.assertIn(
            "Auto-selected Cookbook default quantization: bf16 for 1x NVIDIA H200 "
            '(also available: fp8; e.g. "sglang serve qwen4:fp8", '
            'or "sglang list qwen4" to view all).',
            stderr,
        )
        _, stderr = self._resolve("qwen3.8:27b", device=H200, gpus=1)
        self.assertIn('"sglang serve qwen3.8-27b:bf16"', stderr)
        self.assertIn('"sglang list qwen3.8-27b"', stderr)
        _, stderr = self._resolve("qwen3.8:bf16", device=H200, gpus=1)
        self.assertNotIn("Auto-selected Cookbook default quantization", stderr)

    def test_errors_and_local_path(self):
        bad_quants = (
            (
                "qwen4:int4 ",
                H200,
                1,
                '(available: bf16, fp8, nvfp4; e.g. "sglang serve qwen4:bf16")',
            ),
            ("Hy4-preview:fp8", "NVIDIA B300", 4, "available: bf16, mxfp8"),
            ("Ling-3.0-flash:fp4", H200, 2, "available: bf16, fp8, int4, mxfp4"),
            ("Inkling-Small:mxfp8", "NVIDIA B200", 8, "available: bf16, nvfp4"),
        )
        for name, device, gpus, expected_msg in bad_quants:
            with self.subTest(name=name):
                result, stderr = self._resolve(name, device=device, gpus=gpus)
                self.assertEqual(result, 1)
                self.assertIn(expected_msg, stderr)

        for bad in (
            "",
            "   ",
            ":",
            "___",
            ":fp8",
            "fp8",
            "qwen4:",
            "qwen3.8:27b:fp8",
            "qwen4:bf16:",
        ):
            with self.subTest(bad=bad):
                result, stderr = self._resolve(bad, device=H200, gpus=1)
                self.assertEqual(result, 1)
                if not bad.strip():
                    self.assertIn('named "".', stderr)

        result, stderr = self._resolve("qwen5", device=H200, gpus=1)
        self.assertEqual(result, 1)
        self.assertIn('Did you mean "sglang serve qwen4-35b-a3b"', stderr)
        self.assertIn('"sglang serve --model-path MODEL"', stderr)

        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            Path("qwen5").mkdir()
            self.assertEqual(self._resolve("qwen5"), ("qwen5", ""))

    def test_list_subcommand(self):
        for argv, expected, absent in (
            (["sglang", "list"], "Qwen/Qwen3.8-27B-FP8", None),
            (["sglang", "list", "qwen3.8-27b"], "Qwen/Qwen3.8-27B-FP8", "Flash-Next"),
            (["sglang", "list", "zzzzz"], "No Cookbook model matches zzzzz.", None),
            (["sglang", "list", "???"], "No Cookbook model matches ???.", None),
        ):
            with self.subTest(argv=argv):
                stdout = io.StringIO()
                with (
                    patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(stdout),
                ):
                    main()
                self.assertIn(expected, stdout.getvalue())
                if absent:
                    self.assertNotIn(absent, stdout.getvalue())

        for bad_argv in (
            ["sglang", "list", "--typo"],
            ["sglang", "list", "qwen4", "nope"],
        ):
            with (
                self.subTest(argv=bad_argv),
                patch.object(sys, "argv", bad_argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as ctx,
            ):
                main()
            self.assertEqual(ctx.exception.code, 2)


class TestFlagEdits(unittest.TestCase):
    ARGV = ["--model-path", "Qwen/Qwen3-8B", "--tp", "4", "--enable-metrics"]

    def test_set_add_and_remove(self):
        self.assertEqual(
            edit_flags(argv=self.ARGV, edits="--tp=2 --port 8000 !--enable-metrics"),
            ["--model-path", "Qwen/Qwen3-8B", "--tp", "2", "--port", "8000"],
        )

    def test_bad_edits_are_rejected(self):
        for edits in ("8000", "!--port", "!--tp 2", "--port '8000"):
            with self.subTest(edits):
                with self.assertRaises(ValueError):
                    edit_flags(argv=self.ARGV, edits=edits)

    def test_format_matches_every_cookbook_command(self):
        for _, entry in _main_cli_recipes():
            with self.subTest(entry["url"]):
                lines = entry["command"].splitlines()
                command = "\n".join(l for l in lines if not l.startswith("#"))
                formatted = format_command(
                    env=entry["env"], argv=command_argv(entry["command"])
                )
                self.assertEqual(formatted, command)


if __name__ == "__main__":
    unittest.main()
