# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import json
import shlex
import sys
import unittest
from importlib import resources
from pathlib import Path
from unittest.mock import patch

from sglang.cli import guide
from sglang.cli.guide import (
    EDITOR_HEADER,
    command_argv,
    edit_flags,
    format_command,
    recipes_for_this_machine,
    run_guide,
)
from sglang.srt.server_args import compute_world_size, prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

QWEN = "Qwen/Qwen3.8-Flash-Next"
QWEN_NVFP4 = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
H200 = "NVIDIA H200"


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
        detected = {hw for _, hardware in guide._HARDWARE for hw in hardware}
        exported = {e["hw"] for entries in _exported().values() for e in entries}
        self.assertLessEqual(exported, detected)

    def test_guide_sees_one_command_per_pick(self):
        """Two spellings of one GPU must not give the Guide
        two commands for one pick, of which it would silently run the first."""
        device = {hw: name for name, hardware in guide._HARDWARE for hw in hardware}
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
                patch.object(guide, "_detect_gpus", return_value=(device, gpus))
            )
            stack.enter_context(
                patch.object(guide, "_is_terminal", return_value=answers is not None)
            )
            stack.enter_context(patch("builtins.input", side_effect=answers or []))
            execvpe = stack.enter_context(patch.object(guide.os, "execvpe"))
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
        with patch.dict(guide.os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "mine"}):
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

    def test_h20_detection_preserves_more_specific_names(self):
        """The H20 recipe must not match other devices whose names contain H20."""
        for device, expected in (
            ("NVIDIA H20", ("h20",)),
            ("NVIDIA H20-3E", ("h20-3e",)),
            (H200, ("h200",)),
            ("NVIDIA GH200", ()),
        ):
            with self.subTest(device=device):
                self.assertEqual(guide._hardware_ids(device), expected)

    def test_a100_80gb_detection_excludes_40gb_mig_and_a1000(self):
        for device, expected in (
            ("NVIDIA A100-SXM4-80GB", ("a100",)),
            ("NVIDIA A100 80GB PCIe", ("a100",)),
            ("NVIDIA A100-SXM4-40GB", ()),
            ("NVIDIA A100 80GB PCIe MIG 1g.10gb", ()),
            ("NVIDIA RTX A1000 80GB", ()),
            ("NVIDIA GeForce RTX 4090", ("rtx4090",)),
        ):
            with self.subTest(device=device):
                self.assertEqual(guide._hardware_ids(device), expected)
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
            patch.dict(guide.os.environ, {"VISUAL": "code --wait"}),
            patch.object(guide.subprocess, "call", side_effect=editor),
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
            patch.object(guide.subprocess, "call", side_effect=KeyboardInterrupt),
        ):
            execvpe, _, stderr, exit = self._guide(
                QWEN, device=H200, gpus=4, answers=["e"]
            )
            execvpe.assert_not_called()
            self.assertEqual(exit.code, 130)
            self.assertIn("Cancelled", stderr)


class TestFlagEdits(CustomTestCase):
    ARGV = ("--model-path", "Qwen/Qwen3-8B", "--tp", "4", "--enable-metrics")

    def test_set_add_and_remove(self):
        self.assertEqual(
            edit_flags(argv=self.ARGV, edits="--tp=2 --port 8000 !--enable-metrics"),
            ["--model-path", "Qwen/Qwen3-8B", "--tp", "2", "--port", "8000"],
        )

    def test_bad_edits_are_rejected(self):
        for edits in ("8000", "!--port", "!--tp 2", "--port '8000"):
            with self.subTest(edits), self.assertRaises(ValueError):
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
