"""Images of the VLM startup warmup request."""

import base64
import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from sglang.srt.entrypoints import http_server
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_PREFIX = "data:image/png;base64,"


def _image(url: str) -> Image.Image:
    assert url.startswith(_PREFIX)
    return Image.open(io.BytesIO(base64.b64decode(url[len(_PREFIX) :]))).convert("RGB")


@pytest.mark.parametrize(
    "architecture",
    ["Qwen3VLForConditionalGeneration", "KimiK3ForConditionalGeneration"],
)
@pytest.mark.parametrize(
    "dp_encoder, attn_tp_size, image_limit, expected",
    [
        (False, 4, None, 1),
        (True, 1, None, 1),
        (True, 4, None, 4),
        # A request over the server's image limit would fail the startup.
        (True, 4, {"image": 2}, 2),
        (True, 4, {"video": 1}, 4),
    ],
)
def test_a_data_parallel_encoder_warms_every_rank_with_a_distinct_image(
    architecture, dp_encoder, attn_tp_size, image_limit, expected
):
    """A data-parallel vision encoder spreads a request's images over its ranks
    and encodes identical images once: a single warmup image left every other
    rank to set up its vision tower on the first live request that reached it."""
    model_info = {"architectures": [architecture]}
    with (
        patch.object(
            http_server,
            "get_mm",
            return_value=SimpleNamespace(
                mm_enable_dp_encoder=dp_encoder,
                limit_mm_data_per_request=image_limit,
            ),
        ),
        patch.object(
            http_server,
            "get_parallel",
            return_value=SimpleNamespace(attn_tp_size=attn_tp_size),
        ),
    ):
        urls = http_server._vlm_warmup_image_urls(model_info)

    base = http_server._get_vlm_warmup_image_base64(model_info)
    assert urls[0] == _PREFIX + base
    images = [_image(url) for url in urls]
    assert len(images) == expected
    assert {image.size for image in images} == {images[0].size}
    assert len({image.tobytes() for image in images}) == expected


@pytest.mark.parametrize(
    "num_dp_ranks, attn_dp_enabled, expected",
    [
        (1, False, [None]),
        (2, False, [0, 1]),
        # Lockstep ranks would run their warmups one after another.
        (2, True, [None]),
    ],
)
def test_vlm_warmup_is_pinned_to_every_dp_replica_but_not_to_attention_dp_ranks(
    num_dp_ranks, attn_dp_enabled, expected
):
    """Each DP replica encodes only its own requests' images, so a single warmup
    left the others cold; attention-DP ranks would serialize one warmup per rank."""
    with patch.object(
        http_server,
        "get_parallel",
        return_value=SimpleNamespace(
            num_dp_ranks=num_dp_ranks, attn_dp_enabled=attn_dp_enabled
        ),
    ):
        assert http_server._vlm_warmup_dp_ranks() == expected
