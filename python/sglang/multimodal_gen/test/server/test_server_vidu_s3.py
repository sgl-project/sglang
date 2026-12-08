# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 Mini (Avatar and Editing) through the HTTP server on one GPU.

The inputs are the synthetic clips from the Vidu S3 cookbook, so the test
needs FFmpeg but no media downloads. Goldens are keyed by case id; generate
them with SGLANG_GEN_GT=1 like the other server cases.
"""

import shutil
import subprocess
import tempfile

import pytest

from sglang.multimodal_gen.test.server.test_server_common import (  # noqa: F401
    DiffusionServerBase,
    diffusion_server,
)
from sglang.multimodal_gen.test.server.testcase_configs import (
    DiffusionSamplingParams,
    DiffusionServerArgs,
    DiffusionTestCase,
)
from sglang.multimodal_gen.test.test_utils import get_video_frame_count

MODEL = "GensPI/Vidu-S3"
# Avatar renders the portrait frame plus twelve frames per half second of audio.
NUM_FRAMES = {"avatar": 49, "editing": 48}


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        try:
            import imageio_ffmpeg
        except ImportError:
            pytest.skip("Vidu S3 test media needs FFmpeg")
        path = imageio_ffmpeg.get_ffmpeg_exe()
    return path


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    out = tmp_path_factory.mktemp("vidu_s3_media")
    subprocess.run(
        [
            _ffmpeg(),
            *("-v", "error", "-f", "lavfi"),
            *("-i", "testsrc2=size=128x192:rate=24:duration=2", "-f", "lavfi"),
            "-i",
            "aevalsrc=0.2*sin(2*PI*(220*t+110*t*t))|"
            "0.2*sin(2*PI*(660*t-80*t*t)):s=48000:d=2",
            *("-map", "0:v", str(out / "source.mp4")),
            *("-map", "0:v", "-frames:v", "1", str(out / "reference.png")),
            *("-map", "0:v", "-vf", "scale=90:160", "-frames:v", "1"),
            str(out / "portrait.png"),
            *("-map", "1:a", str(out / "speech.wav")),
        ],
        check=True,
    )
    return out


@pytest.fixture(params=["avatar", "editing"])
def case(request, media):
    task = request.param
    if task == "avatar":
        prompt = '[[0, 2, "The subject speaks and moves."]]'
        inputs = {
            "input_reference": str(media / "portrait.png"),
            "audio_path": str(media / "speech.wav"),
        }
    else:
        prompt = "Change the colors of the moving shapes."
        inputs = {
            "video_path": str(media / "source.mp4"),
            "reference_images": [str(media / "reference.png")],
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
