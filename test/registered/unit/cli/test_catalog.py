# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.cli import catalog, guide
from sglang.cli.main import main
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H200 = "NVIDIA H200"


class TestShortNames(CustomTestCase):
    def _resolve(self, name, *, device=None, gpus=0):
        stderr = io.StringIO()
        with (
            patch.object(guide, "_detect_gpus", return_value=(device, gpus)),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                return guide.resolve_model(name), stderr.getvalue()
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
            (
                "Muse-Glimmer-30B:nvfp4",
                "NVIDIA B300",
                1,
                "RadixArk/Muse-Glimmer-NVFP4",
            ),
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
        """List must accept the short names suggested by the serve guide."""
        for argv, expected, absent in (
            (["sglang", "list"], "Qwen/Qwen3.8-27B-FP8", None),
            (["sglang", "list", "qwen3.8-27b"], "Qwen/Qwen3.8-27B-FP8", "Flash-Next"),
            (["sglang", "list", "qwen4-a3b"], "Qwen/Qwen4-35B-A3B", None),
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


if __name__ == "__main__":
    unittest.main()
