"""The GLM-5.3 cookbook's MI355X MXFP4 AgentX commands must parse as ServerArgs
and say what the section's prose and table say."""

import argparse
import contextlib
import io
import re
import shlex
import unittest
from pathlib import Path

from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_DOC_PATH = (
    Path(__file__).resolve().parents[4]
    / "docs"
    / "cookbook"
    / "autoregressive"
    / "GLM"
    / "GLM-5.3.mdx"
)
_HEADING = "### MI355X MXFP4 deployment with the AgentX engine changes"
_MODEL = "amd/GLM-5.3-Quark-MXFP4-AttnFP8"
_LAUNCH = "python -m sglang.launch_server"


def _section() -> str:
    text = _DOC_PATH.read_text(encoding="utf-8")
    start = text.find(_HEADING + "\n")
    if start < 0:
        raise AssertionError(f"{_DOC_PATH.name} has no section {_HEADING!r}")
    end = text.find("\n### ", start + len(_HEADING))
    return text[start : end if end >= 0 else len(text)]


def _commands(section: str) -> dict[str, tuple[dict[str, str], list[str]]]:
    """Block title -> (environment, server argv) for every bash block."""
    out = {}
    for title, body in re.findall(r"```bash ([^\n]*)\n(.*?)```", section, re.S):
        env_part, _, args_part = body.replace("\\\n", " ").partition(_LAUNCH)
        env = dict(word.split("=", 1) for word in shlex.split(env_part))
        out[title] = (env, shlex.split(args_part))
    return out


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(parser)
    with contextlib.redirect_stderr(io.StringIO()) as err:
        try:
            return parser.parse_args(argv)
        except SystemExit:
            raise AssertionError(err.getvalue()) from None


class TestGLM53CookbookMI355XMXFP4AgentX(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.section = _section()
        cls.commands = _commands(cls.section)

    def _command(self, prefix):
        found = [v for k, v in self.commands.items() if k.startswith(prefix)]
        self.assertEqual(len(found), 1, f"one bash block titled {prefix!r}")
        env, argv = found[0]
        return env, _parse(argv)

    def _assert_engine_env(self, env):
        # the switches of the engine PRs the prose cites (#52629, #54456)
        self.assertEqual(env["SGLANG_USE_GLUON_DSA_PREFILL_LOGITS"], "1")
        self.assertEqual(env["SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS"], "64")
        for pr in ("#52629", "#54456"):
            self.assertIn(pr, self.section)

    def test_tp4_hicache_command(self):
        env, args = self._command("TP4·EP4")
        self.assertEqual(args.model_path, _MODEL)
        self.assertEqual((args.tp_size, args.ep_size), (4, 4))
        # concurrency 10: 4 steps / 5 draft tokens, batch limits twice the concurrency
        self.assertEqual(
            (args.speculative_num_steps, args.speculative_num_draft_tokens), (4, 5)
        )
        self.assertEqual(
            (args.max_running_requests, args.cuda_graph_max_bs_decode), (20, 20)
        )
        self.assertTrue(args.enable_hierarchical_cache)
        self.assertEqual(
            (args.hicache_size, args.hicache_write_policy), (180, "write_back")
        )
        self.assertFalse(args.enable_amd_monokernel)
        self.assertEqual(env["ROCM_QUICK_REDUCE_QUANTIZATION"], "INT4")
        self.assertEqual(env["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"], "python")
        self._assert_engine_env(env)

    def test_tp8_monokernel_command(self):
        env, args = self._command("TP8·EP1")
        self.assertEqual(args.model_path, _MODEL)
        self.assertEqual((args.tp_size, args.ep_size), (8, 1))
        # concurrency 4: 5 steps / 6 draft tokens, batch limits twice the concurrency
        self.assertEqual(
            (args.speculative_num_steps, args.speculative_num_draft_tokens), (5, 6)
        )
        self.assertEqual(
            (args.max_running_requests, args.cuda_graph_max_bs_decode), (8, 8)
        )
        self.assertTrue(args.enable_amd_monokernel)
        self.assertFalse(args.enable_hierarchical_cache)
        self.assertEqual(env["ROCM_QUICK_REDUCE_QUANTIZATION"], "INT4")
        self._assert_engine_env(env)

    def test_no_benchmark_only_settings(self):
        self.assertEqual(len(self.commands), 2)
        for title, (env, argv) in self.commands.items():
            with self.subTest(title):
                self.assertFalse(
                    [k for k in env if k.startswith("SGLANG_SIMULATE_ACC")]
                )
                self.assertFalse(
                    {"--enable-metrics", "--served-model-name"} & set(argv)
                )

    def test_no_placeholders(self):
        """Every pull request the section cites is named, not a placeholder."""
        self.assertNotRegex(self.section, r"#K\d|XXXX|pull/[^0-9]")

    def test_table_steps_match_the_prose(self):
        """5 steps / 6 draft tokens at concurrency 1-8, 4 / 5 at 10-20."""
        rows = re.findall(r"^\| (\d+) \| ([^|]+) \| (\d) / (\d) \|", self.section, re.M)
        self.assertEqual([int(r[0]) for r in rows], [1, 2, 4, 8, 10, 12, 16, 20])
        for conc, layout, steps, drafts in rows:
            with self.subTest(concurrency=conc):
                tp8 = int(conc) <= 4
                self.assertEqual(layout.startswith("TP8"), tp8)
                self.assertEqual(
                    (int(steps), int(drafts)), (5, 6) if int(conc) <= 8 else (4, 5)
                )


if __name__ == "__main__":
    unittest.main()
