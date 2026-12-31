# SPDX-License-Identifier: Apache-2.0
"""Shared test helpers for multimodal_gen unit tests."""

import functools
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.openai import utils as openai_utils


def _server_args(pipeline_config, *, model_path: str):
    return SimpleNamespace(
        model_path=model_path,
        model_id=None,
        backend="sglang",
        performance_mode="manual",
        pipeline_class_name=None,
        pipeline_config=pipeline_config,
        output_path=None,
        comfyui_mode=True,
        enable_cfg_parallel=False,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        enable_trace=False,
        attention_backend_config={},
        num_gpus=1,
        warmup_steps=1,
        warmup_num_frames=None,
    )


def _build_video_sampling(server_args, sampling_cls, fields):
    with (
        patch.object(openai_utils, "get_global_server_args", return_value=server_args),
        patch.object(SamplingParams, "from_pretrained", return_value=sampling_cls()),
    ):
        return openai_utils.build_sampling_params(
            "size",
            prompt="a cat",
            request_data_type=DataType.VIDEO,
            num_frames=17,
            **fields,
        )


def _fails_if_hung(test):
    @functools.wraps(test)
    def bounded(self):
        outcome = Future()

        def run():
            try:
                outcome.set_result(test(self))
            except BaseException as exc:
                outcome.set_exception(exc)

        threading.Thread(target=run, daemon=True).start()
        outcome.result(timeout=60)

    return bounded
