"""Images of the VLM startup warmup request."""

import base64
import io
import logging
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jinja2
import pytest
import requests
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
def test_coverage_images_are_new_and_distinct_at_the_startup_warmup_size(
    architecture,
):
    """The prefix cache serves an image the startup warmup sent, and identical
    images are encoded once: either leaves an encoder rank cold."""
    model_info = {"architectures": [architecture]}
    (startup_url,) = http_server._vlm_startup_warmup_image_urls(model_info)
    urls = http_server._vlm_coverage_warmup_image_urls(model_info, image_count=4)

    assert startup_url == _PREFIX + http_server._get_vlm_warmup_image_base64(model_info)
    images = [_image(url) for url in [startup_url, *urls]]
    assert {image.size for image in images} == {images[0].size}
    assert len({image.tobytes() for image in images}) == 5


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


class _ServingChat:
    max_images = None

    def __init__(self, tokenizer_manager, template_manager):
        pass

    def _convert_to_internal_request(self, request):
        images = [part for part in request.messages[0].content if part.type != "text"]
        if self.max_images is not None and len(images) > self.max_images:
            raise jinja2.TemplateError("This model takes one image per message.")
        return SimpleNamespace(text="<image>Describe the image.", input_ids=None), None


class _OneImageServingChat(_ServingChat):
    max_images = 1


def _coverage_patches(
    stack,
    *,
    attn_tp_size,
    image_limit,
    num_dp_ranks,
    post,
    serving_chat_class=_ServingChat,
):
    for name, value in {
        "_global_state": SimpleNamespace(
            scheduler_info={"mm_encoder_data_parallel": True},
            tokenizer_manager=SimpleNamespace(
                serving_chat_class=serving_chat_class, served_model_name="warmup"
            ),
            template_manager=None,
        ),
        "get_mm": lambda: SimpleNamespace(limit_mm_data_per_request=image_limit),
        "get_parallel": lambda: SimpleNamespace(
            attn_tp_size=attn_tp_size, num_dp_ranks=num_dp_ranks, attn_dp_enabled=False
        ),
        "get_disagg": lambda: SimpleNamespace(disaggregation_mode="null"),
        "get_serving": lambda: SimpleNamespace(tokenizer_worker_num=1),
    }.items():
        stack.enter_context(patch.object(http_server, name, value))
    stack.enter_context(patch.object(http_server.requests, "post", post))


def _send_coverage_warmup():
    http_server._send_vlm_coverage_warmup(
        model_info={"architectures": ["Qwen3VLForConditionalGeneration"]},
        url="http://127.0.0.1:30000",
        headers={},
        ssl_verify=True,
        timeout=600,
    )


def _queue_full(url, json, **kwargs):
    return SimpleNamespace(status_code=503, text="The request queue is full.")


def _unreachable(url, json, **kwargs):
    raise requests.exceptions.ConnectionError("Connection refused")


@pytest.mark.parametrize(
    "serving_chat_class, post, failure",
    [
        # Two images through a template that takes one: nothing is sent.
        (_OneImageServingChat, None, "takes one image"),
        # A full request queue (--max-queued-requests).
        (_ServingChat, _queue_full, "HTTP 503"),
        (_ServingChat, _unreachable, "Connection refused"),
    ],
)
def test_a_failed_coverage_warmup_only_warns(serving_chat_class, post, failure, caplog):
    """Every server that starts with the one-image warmup must start: the warmup of
    the remaining encoder ranks logs its failure and returns."""
    with ExitStack() as stack:
        _coverage_patches(
            stack,
            attn_tp_size=2,
            image_limit=None,
            num_dp_ranks=1,
            post=post,
            serving_chat_class=serving_chat_class,
        )
        with caplog.at_level(logging.WARNING, logger=http_server.logger.name):
            _send_coverage_warmup()
    assert failure in caplog.text


@pytest.mark.parametrize(
    "attn_tp_size, image_limit, num_dp_ranks, expected",
    [
        (2, None, 1, [(None, 2)]),
        # The one-image warmup already reached the only encoder rank it can use.
        (2, {"image": 1}, 1, []),
        (1, None, 1, []),
        (1, None, 2, [(0, 1), (1, 1)]),
    ],
)
def test_the_coverage_warmup_reaches_only_the_ranks_the_one_image_warmup_missed(
    attn_tp_size, image_limit, num_dp_ranks, expected
):
    """One image per data-parallel encoder rank, on each DP replica."""
    posted = []

    def post(url, json, **kwargs):
        posted.append((json.get("routed_dp_rank"), len(json["image_data"])))
        return SimpleNamespace(status_code=200, text="")

    with ExitStack() as stack:
        _coverage_patches(
            stack,
            attn_tp_size=attn_tp_size,
            image_limit=image_limit,
            num_dp_ranks=num_dp_ranks,
            post=post,
        )
        _send_coverage_warmup()
    assert sorted(posted, key=str) == expected


@pytest.mark.parametrize("fail_coverage", [False, True])
def test_coverage_waits_for_all_workers_and_releases_peers(tmp_path, fail_coverage):
    started = threading.Event()
    release = threading.Event()

    def worker():
        with http_server._vlm_coverage_turn(timeout=5) as send:
            if send:
                started.set()
                assert release.wait(5)
                if fail_coverage:
                    raise RuntimeError("coverage failed")
            return send

    with (
        patch.object(
            http_server,
            "get_serving",
            return_value=SimpleNamespace(tokenizer_worker_num=2),
        ),
        patch.object(
            http_server, "_global_state", SimpleNamespace(vlm_warmup_dir=str(tmp_path))
        ),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(worker)
        try:
            deadline = time.monotonic() + 5
            while not (tmp_path / "claimed").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert not started.is_set()
            second = pool.submit(worker)
            assert started.wait(5)
            assert not second.done()
        finally:
            release.set()
        if fail_coverage:
            with pytest.raises(RuntimeError, match="coverage failed"):
                first.result(timeout=5)
        else:
            assert first.result(timeout=5)
        assert not second.result(timeout=5)


def test_abandoned_claim_skips_duplicate_coverage(tmp_path):
    (tmp_path / "claimed").touch()
    with (
        patch.object(
            http_server,
            "get_serving",
            return_value=SimpleNamespace(tokenizer_worker_num=2),
        ),
        patch.object(
            http_server, "_global_state", SimpleNamespace(vlm_warmup_dir=str(tmp_path))
        ),
        http_server._vlm_coverage_turn(timeout=0) as send,
    ):
        assert not send
    assert (tmp_path / "done").exists()


def test_failed_mandatory_warmup_releases_waiting_sender(tmp_path):
    def sender():
        with http_server._vlm_coverage_turn(timeout=5) as send:
            return send

    with (
        patch.object(
            http_server,
            "get_serving",
            return_value=SimpleNamespace(tokenizer_worker_num=2),
        ),
        patch.object(
            http_server, "_global_state", SimpleNamespace(vlm_warmup_dir=str(tmp_path))
        ),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        waiting = pool.submit(sender)
        deadline = time.monotonic() + 5
        while not (tmp_path / "claimed").exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        http_server._skip_vlm_coverage_warmup()
        assert not waiting.result(timeout=2)


def test_missing_worker_skips_coverage_even_for_late_arrivals(tmp_path):
    with (
        patch.object(
            http_server,
            "get_serving",
            return_value=SimpleNamespace(tokenizer_worker_num=2),
        ),
        patch.object(
            http_server, "_global_state", SimpleNamespace(vlm_warmup_dir=str(tmp_path))
        ),
    ):
        with pytest.raises(TimeoutError, match="mandatory"):
            with http_server._vlm_coverage_turn(timeout=0):
                pytest.fail("coverage ran before mandatory warmup")
        with http_server._vlm_coverage_turn(timeout=0) as send:
            assert not send


def test_every_data_parallel_encoder_model_sets_use_data_parallel():
    """The warmup reads a model's ``use_data_parallel``: a model that kept the flag
    under another name was warmed with one image and left its other ranks cold."""
    models = Path(http_server.__file__).parents[1] / "models"
    readers = [
        path
        for path in sorted(models.glob("*.py"))
        if "mm_enable_dp_encoder" in path.read_text()
    ]
    assert readers
    switch = re.compile(r"self\.use_data_parallel = get_mm\(\)\.mm_enable_dp_encoder\b")
    assert [path.name for path in readers if not switch.search(path.read_text())] == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
