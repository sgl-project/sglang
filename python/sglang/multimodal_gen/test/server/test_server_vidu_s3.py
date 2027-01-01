# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 Mini (Avatar and Editing) through the HTTP server on one GPU.

The inputs are the official Vidu S3 examples, pinned to a commit of
shengshu-ai/Vidu-S3. Goldens are keyed by case id; generate them with
SGLANG_GEN_GT=1 like the other server cases.
"""

import tempfile

import pytest
import torch

from sglang.multimodal_gen.test.server.test_server_common import (  # noqa: F401
    DiffusionServerBase,
    diffusion_server,
)
from sglang.multimodal_gen.test.server.test_server_utils import _urlopen_with_retry
from sglang.multimodal_gen.test.server.testcase_configs import (
    DiffusionSamplingParams,
    DiffusionServerArgs,
    DiffusionTestCase,
)
from sglang.multimodal_gen.test.test_utils import get_video_frame_count

MODEL = "GensPI/Vidu-S3"
ASSETS = (
    "https://raw.githubusercontent.com/shengshu-ai/Vidu-S3/"
    "8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets"
)
# Two seconds each: Avatar adds the portrait frame to 12 frames per half second.
NUM_FRAMES = {"avatar": 49, "editing": 48}

# The Vidu S3 Triton kernels use CUDA-only intrinsics.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Vidu S3 requires NVIDIA CUDA",
)


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    out = tmp_path_factory.mktemp("vidu_s3_media")
    for name in (
        "avatar_example_image.png",
        "avatar_example_audio.wav",
        "avatar_example_prompt.json",
        "editing_example_source.mp4",
        "editing_example_subject.webp",
        "editing_example_background.png",
        "editing_example_prompt.txt",
    ):
        (out / name).write_bytes(_urlopen_with_retry(f"{ASSETS}/{name}", timeout=60))
    return out


@pytest.fixture(params=["avatar", "editing"])
def case(request, media):
    task = request.param
    if task == "avatar":
        prompt = (media / "avatar_example_prompt.json").read_text()
        inputs = {
            "input_reference": str(media / "avatar_example_image.png"),
            "audio_path": str(media / "avatar_example_audio.wav"),
        }
    else:
        prompt = (media / "editing_example_prompt.txt").read_text()
        inputs = {
            "video_path": str(media / "editing_example_source.mp4"),
            # <Image1> is the subject and <Image2> the scene in the prompt.
            "reference_images": [
                str(media / "editing_example_subject.webp"),
                str(media / "editing_example_background.png"),
            ],
        }
    return DiffusionTestCase(
        f"vidu_s3_{task}_mini",
        DiffusionServerArgs(
            model_path=MODEL,
            modality="video",
            num_gpus=1,
            extras=["--model-variant", f"{task}-mini"],
        ),
        DiffusionSamplingParams(
            prompt=prompt,
            output_format="mp4",
            # Avatar muxes the driving audio into its MP4.
            expect_audio_output=task == "avatar",
            extras={**inputs, "num_frames": NUM_FRAMES[task], "seed": 42},
        ),
        # The first request compiles the Triton kernels; time the second.
        perf_warmup_requests=1,
        run_perf_check=False,
        run_component_accuracy_check=False,
        run_t2v_input_reference_check=False,
        # The test resolves the class default task (V2V); Avatar serves S2V.
        run_models_api_check=task == "editing",
    )


class TestViduS3Server(DiffusionServerBase):
    def run_and_collect(self, ctx, case_id, generate_fn, collect_perf=True):
        record, content = super().run_and_collect(
            ctx, case_id, generate_fn, collect_perf
        )
        task = case_id.split("_")[2]
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(content)
            f.flush()
            assert get_video_frame_count(f.name) == NUM_FRAMES[task]
        return record, content
