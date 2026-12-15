"""Task-type inference for unregistered diffusers pipelines from _class_name."""

import sys

import pytest

from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.registry import _diffusers_class_name_to_task_type
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    ("class_name", "expected"),
    [
        ("CogVideoXPipeline", ModelTaskType.T2V),
        ("WanPipeline", ModelTaskType.T2V),
        ("HunyuanVideoPipeline", ModelTaskType.T2V),
        ("AnimateDiffPipeline", ModelTaskType.T2V),
        ("StableVideoDiffusionPipeline", ModelTaskType.I2V),
        ("CogVideoXImageToVideoPipeline", ModelTaskType.I2V),
        ("WanImageToVideoPipeline", ModelTaskType.I2V),
        ("I2VGenXLPipeline", ModelTaskType.I2V),
        ("MotifVideoImage2VideoPipeline", ModelTaskType.I2V),
        ("StableDiffusionImg2ImgPipeline", ModelTaskType.I2I),
        ("HunyuanDiTPipeline", None),
        ("HunyuanImagePipeline", None),
        ("StableDiffusionXLPipeline", None),
        ("", None),
    ],
)
def test_diffusers_class_name_to_task_type(class_name, expected):
    assert _diffusers_class_name_to_task_type(class_name) == expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
