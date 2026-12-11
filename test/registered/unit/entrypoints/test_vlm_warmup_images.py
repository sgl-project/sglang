"""Images of the VLM startup warmup request."""

import base64
import io
import sys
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
    "encoder_data_parallel, attn_tp_size, image_limit, expected",
    [
        (False, 4, None, 1),
        (True, 1, None, 1),
        (True, 4, None, 4),
        # A request over the server's image limit would fail the startup.
        (True, 4, {"image": 2}, 2),
        (True, 4, {"video": 1}, 4),
    ],
)
def test_a_data_parallel_encoder_is_warmed_with_one_image_per_rank(
    encoder_data_parallel, attn_tp_size, image_limit, expected
):
    """A data-parallel vision encoder spreads a request's images over its ranks:
    a single warmup image left every other rank to set up its vision tower on the
    first live request that reached it. The width follows the model's encoder,
    which Kimi K3 runs data-parallel without the flag."""
    with (
        patch.object(
            http_server,
            "_global_state",
            SimpleNamespace(
                scheduler_info={"mm_encoder_data_parallel": encoder_data_parallel}
            ),
        ),
        patch.object(
            http_server,
            "get_mm",
            return_value=SimpleNamespace(limit_mm_data_per_request=image_limit),
        ),
        patch.object(
            http_server,
            "get_parallel",
            return_value=SimpleNamespace(attn_tp_size=attn_tp_size),
        ),
    ):
        assert http_server._vlm_warmup_image_count() == expected


@pytest.mark.parametrize(
    "architecture",
    ["Qwen3VLForConditionalGeneration", "KimiK3ForConditionalGeneration"],
)
def test_warmup_images_are_distinct_at_the_model_warmup_size(architecture):
    """The encoder encodes identical images once, on one rank."""
    model_info = {"architectures": [architecture]}
    urls = http_server._vlm_warmup_image_urls(model_info, image_count=4)

    base = http_server._get_vlm_warmup_image_base64(model_info)
    assert urls[0] == _PREFIX + base
    images = [_image(url) for url in urls]
    assert {image.size for image in images} == {images[0].size}
    assert len({image.tobytes() for image in images}) == 4


@pytest.mark.parametrize(
    "image_count, status_codes, expected",
    [
        # Too long for the context, or more images than the model's mode takes.
        (4, [200, 400], True),
        # The one-image warmup fails the startup as before.
        (1, [400], False),
        (4, [500], False),
    ],
)
def test_only_a_rejected_multi_image_warmup_is_retried_with_one_image(
    image_count, status_codes, expected
):
    """A server that accepts the one-image warmup must start."""
    vlm_warmup = {"image_data": ["data:image/png;base64,"] * image_count}
    assert (
        http_server._narrows_rejected_vlm_warmup(vlm_warmup, status_codes) is expected
    )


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
