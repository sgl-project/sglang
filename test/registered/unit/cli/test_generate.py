# SPDX-License-Identifier: Apache-2.0

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.cli.generate import generate
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestGenerateConfig(unittest.TestCase):
    def test_config_model_path_reaches_diffusion_dispatch(self):
        def add_args(parser):
            parser.add_argument("--config")
            parser.add_argument("--model-path", "--model")

        handler = Mock()
        runtime = SimpleNamespace(
            add_multimodal_gen_generate_args=add_args, generate_cmd=handler
        )
        module_name = "sglang.multimodal_gen.runtime.entrypoints.cli.generate"
        for suffix, contents in (
            ("json", '{"model_path": "org/config-model"}'),
            ("yaml", "model_path: org/config-model\n"),
        ):
            for override in ([], ["--model=org/cli-model"]):
                with (
                    self.subTest(suffix=suffix, override=override),
                    tempfile.TemporaryDirectory() as directory,
                    patch.dict(sys.modules, {module_name: runtime}),
                    patch(
                        "sglang.cli.generate.get_is_diffusion_model", return_value=True
                    ) as detect,
                ):
                    config = Path(directory) / f"generate.{suffix}"
                    config.write_text(contents, encoding="utf-8")
                    handler.reset_mock()
                    generate(argparse.Namespace(), [f"--config={config}", *override])
                    detect.assert_called_once_with(
                        "org/cli-model" if override else "org/config-model"
                    )
                    handler.assert_called_once()
                    self.assertEqual(handler.call_args.args[0].config, str(config))
