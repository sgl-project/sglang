# SPDX-License-Identifier: Apache-2.0

import base64
import io
import sys

import numpy as np
import pytest
from openai import OpenAI
from PIL import Image

from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.test.server.test_server_utils import ServerManager
from sglang.multimodal_gen.test.server.testcase_configs import IDEOGRAM4_CI_PROMPT
from sglang.multimodal_gen.test.test_utils import get_dynamic_server_port

MODEL = "ideogram-ai/ideogram-4-nf4"
REVISION = "f664347839e0a87bc495f5c9483cc0014b8e344e"


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA bitsandbytes NF4")
def test_nf4_presets_and_seed_replay():
    manager = ServerManager(
        model=MODEL,
        port=get_dynamic_server_port(),
        extra_args=f"--revision {REVISION} --num-gpus 1",
    )
    server = manager.start()
    try:
        with OpenAI(
            api_key="EMPTY", base_url=f"http://127.0.0.1:{server.port}/v1"
        ) as client:
            images = []
            for preset in ("V4_TURBO_12", "V4_DEFAULT_20", "V4_TURBO_12"):
                result = client.images.generate(
                    model=MODEL,
                    prompt=IDEOGRAM4_CI_PROMPT,
                    size="512x512",
                    response_format="b64_json",
                    extra_body={"preset": preset, "seed": 42, "output_format": "png"},
                )
                with Image.open(
                    io.BytesIO(base64.b64decode(result.data[0].b64_json))
                ) as image:
                    assert image.format == "PNG" and image.size == (512, 512)
                    pixels = np.asarray(image.convert("RGB"))
                    assert pixels.std() > 5
                    images.append(pixels)
            np.testing.assert_array_equal(images[0], images[2])
            assert not np.array_equal(images[0], images[1])
    finally:
        server.cleanup()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
