"""Full-checkpoint HTTP coverage for the native Kandinsky ImageSR model."""

import base64
from collections.abc import Iterator
from io import BytesIO

import pytest
import requests
import torch
from PIL import Image, ImageDraw

from sglang.multimodal_gen.test.server.test_server_utils import (
    ServerContext,
    ServerManager,
)
from sglang.multimodal_gen.test.test_utils import find_free_port
from sglang.test.test_utils import terminate_and_kill_process_tree


@pytest.fixture
def server() -> Iterator[ServerContext]:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("Kandinsky ImageSR full-checkpoint HTTP test requires NVIDIA CUDA")
    manager = ServerManager(
        model="kandinskylab/Kandinsky-ImageSR-2.0",
        port=find_free_port(),
        extra_args=(
            "--host 127.0.0.1 --num-gpus 1 --performance-mode speed "
            "--attention-backend torch_sdpa --warmup-mode off "
            "--input-save-path '' --output-path ''"
        ),
        env_vars={"PYTHONHASHSEED": "8888"},
    )
    context = manager.start()
    try:
        yield context
    finally:
        if context.process.poll() is None:
            terminate_and_kill_process_tree(context.process)


def test_image_edit_upscales_across_two_tiles(server: ServerContext) -> None:
    image = Image.new("RGB", (513, 95), "#d6604d")
    pattern = ImageDraw.Draw(image)
    pattern.rectangle((4, 5, 61, 89), fill="#2166ac")
    source = BytesIO()
    image.save(source, format="PNG")

    response = requests.post(
        f"http://127.0.0.1:{server.port}/v1/images/edits",
        data={
            "prompt": "Restore and upscale the image",
            "upscale_factor": "2",
            "creativity": "3",
            "seed": "8888",
            "output_format": "png",
        },
        files={"image": ("pattern.png", source.getvalue(), "image/png")},
        timeout=180,
    )
    assert response.status_code == 200, response.text
    [item] = response.json()["data"]
    png = base64.b64decode(item["b64_json"], validate=True)
    with Image.open(BytesIO(png)) as image:
        assert (image.format, image.mode) == ("PNG", "RGB")
        assert image.size == (1026, 190)
        assert any(high - low > 1 for low, high in image.getextrema())
