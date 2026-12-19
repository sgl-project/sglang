# SPDX-License-Identifier: Apache-2.0
"""`sglang generate` through DiffGenerator.generate with a request-validating model.

Parsing, sampling params and request preparation are real; model loading and
the worker are stubbed.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.minimax_h3_image import (
    MiniMaxH3ImageSamplingParams,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.entrypoints import diffusion_generator as dg
from sglang.multimodal_gen.runtime.entrypoints.cli import generate as cli_generate
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    MINIMAX_H3_RESOLVED_PLAN_EXTRA_KEY as PLAN,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser


class _H3ImagePipelineConfig(PipelineConfig):
    supported_task_types = (ModelTaskType.T2I, ModelTaskType.I2I)
    min_generation_area = None

    def release_pdd_steps(self):
        return 6


@pytest.fixture
def run_generate(monkeypatch, tmp_path):
    import sglang.multimodal_gen.registry as registry

    server = SimpleNamespace(
        model_path="MiniMaxAI/MiniMax-H3-Image",
        pipeline_class_name="H3ImageCliTestOnly",
        pipeline_config=_H3ImagePipelineConfig(task_type=ModelTaskType.T2I),
        backend="sglang",
        model_id=None,
        output_path=str(tmp_path),
        comfyui_mode=False,
        attention_backend_config=None,
        enable_trace=False,
        batching_max_size=1,
        prompt_file_path=None,
        warmup_mode="off",
    )
    monkeypatch.setattr(
        registry,
        "get_pipeline_config_classes",
        lambda name: (_H3ImagePipelineConfig, MiniMaxH3ImageSamplingParams),
    )
    monkeypatch.setattr(
        ServerArgs, "from_cli_args", staticmethod(lambda *args, **kwargs: server)
    )
    generator = object.__new__(dg.DiffGenerator)
    generator.server_args = server
    generator.local_scheduler_process = None
    generator.owns_scheduler_client = False
    generator._runtime_error = None
    monkeypatch.setattr(
        dg.DiffGenerator,
        "from_pretrained",
        classmethod(lambda cls, **kwargs: generator),
    )
    sent = []

    def forward(batch, **kwargs):
        sent.extend(batch)
        return OutputBatch(output_file_paths=[req.output_file_path() for req in batch])

    monkeypatch.setattr(
        dg, "sync_scheduler_client", SimpleNamespace(forward=forward, close=None)
    )

    def run(*argv):
        argv = [
            "--model-path",
            server.model_path,
            "--width",
            "1344",
            "--height",
            "768",
            "--num-inference-steps",
            "6",
            *argv,
        ]
        monkeypatch.setattr(sys, "argv", ["sglang", "generate", *argv])
        parser = cli_generate.add_multimodal_gen_generate_args(FlexibleArgumentParser())
        args, unknown_args = parser.parse_known_args(argv)
        assert not unknown_args
        cli_generate.generate_cmd(args, unknown_args)
        return sent

    return run


def test_single_cli_prompt_reaches_the_request_as_a_string(run_generate, tmp_path):
    out = tmp_path / "out.png"
    sent = run_generate(
        "--prompt",
        "A rainy London street at night",
        "--seed",
        "42",
        "--output-file-path",
        str(out),
    )
    assert len(sent) == 1
    req = sent[0]
    assert req.prompt == "A rainy London street at night"
    assert (req.width, req.height, req.num_inference_steps) == (1344, 768, 6)
    assert req.output_file_path() == str(out)
    plan = req.extra[PLAN]
    assert (plan.task, plan.seed) == ("t2i", 42)
    assert (plan.shape["width"], plan.shape["height"]) == (1344, 768)


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], "images/result.png"),
        (["--output-path", "other"], "other/result.png"),
        (["--output-file-name", "new.png"], "images/new.png"),
        (["--output-file-path", "other/new.png"], "other/new.png"),
    ],
)
def test_output_file_path_from_config(
    run_generate, tmp_path, monkeypatch, flags, expected
):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"prompt": "a cat", "output_file_path": "images/result.png"})
    )
    [req] = run_generate("--config", str(config), *flags)
    assert Path(req.output_file_path()) == Path(expected)


def test_output_file_name_uses_server_output_path(run_generate, tmp_path):
    [req] = run_generate("--prompt", "a cat", "--output-file-name", "result.png")
    assert Path(req.output_file_path()) == tmp_path / "result.png"


def test_blank_cli_prompt_is_still_rejected(run_generate):
    with pytest.raises(ValueError, match="prompt must be a non-empty string"):
        run_generate("--prompt", "  ")
