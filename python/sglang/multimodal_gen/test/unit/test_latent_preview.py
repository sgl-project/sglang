# SPDX-License-Identifier: Apache-2.0
"""Latent previews: the denoised estimate, scheduling, encoding, transport and
the video job store."""

import asyncio
import io
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.models.vaes.light_decoder import LightDecoder
from sglang.multimodal_gen.runtime.models.vaes.tiny_autoencoder import (
    TinyImageDecoder,
    TinyVideoDecoder,
)
from sglang.multimodal_gen.runtime.pipelines_core.preview import (
    LatentPreviewer,
    encode_preview,
    flow_denoised_estimate,
)


def test_flow_denoised_estimate_matches_the_euler_step():
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    scheduler = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(4)
    x0, noise = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    sigma = scheduler.sigmas[0]
    sample = (1 - sigma) * x0 + sigma * noise
    velocity = noise - x0
    scheduler.step(velocity, scheduler.timesteps[0], sample)
    torch.testing.assert_close(
        flow_denoised_estimate(scheduler, sample, velocity), x0, rtol=1e-5, atol=1e-5
    )


def test_flow_denoised_estimate_skips_other_schedulers():
    scheduler = SimpleNamespace(sigmas=torch.ones(3), step_index=1, config=None)
    assert flow_denoised_estimate(scheduler, torch.ones(1), torch.ones(1)) is None


class _Reporter:
    def __init__(self):
        self.sent = []

    def preview(self, **kwargs):
        self.sent.append(kwargs)


def _previewer(decoder, request_ids, reporter, interval=2, num_steps=5):
    return LatentPreviewer(
        decoder,
        interval=interval,
        num_steps=num_steps,
        request_ids=request_ids,
        fps=8,
        reporter=reporter,
    )


def test_due_skips_the_last_step():
    decoder = LightDecoder("taesd", TinyImageDecoder(4))
    previewer = _previewer(decoder, ["r"], _Reporter(), interval=2, num_steps=6)
    assert [s for s in range(6) if previewer.due(s)] == [1, 3]


def test_image_preview_is_sent_per_output():
    decoder = LightDecoder("taesd", TinyImageDecoder(4)).eval()
    reporter = _Reporter()
    previewer = _previewer(decoder, ["job"], reporter)
    previewer.submit(1, torch.randn(2, 4, 4, 4))
    previewer._inflight.result()
    assert [(m["request_id"], m["output_index"], m["step"]) for m in reporter.sent] == [
        ("job", 0, 2),
        ("job", 1, 2),
    ]
    from PIL import Image

    image = Image.open(io.BytesIO(reporter.sent[0]["payload"]))
    assert reporter.sent[0]["mime"] == "image/jpeg" and image.size == (32, 32)


def test_preview_decode_oom_drops_only_the_current_preview(monkeypatch):
    decoder = LightDecoder("taesd", TinyImageDecoder(4)).eval()
    reporter = _Reporter()
    previewer = _previewer(decoder, ["job"], reporter)
    latents = torch.randn(1, 4, 4, 4)

    def fail_decode(*args, **kwargs):
        raise torch.OutOfMemoryError("preview allocation")

    with monkeypatch.context() as patch:
        patch.setattr(decoder, "decode", fail_decode)
        previewer.submit(1, latents)
    assert previewer._inflight is None
    assert not reporter.sent

    previewer.submit(3, latents)
    previewer._inflight.result()
    assert [message["step"] for message in reporter.sent] == [4]


def test_merged_requests_get_their_own_sample():
    decoder = LightDecoder("taesd", TinyImageDecoder(4)).eval()
    reporter = _Reporter()
    previewer = _previewer(decoder, ["a", "b"], reporter)
    previewer.submit(1, torch.randn(2, 4, 4, 4))
    previewer._inflight.result()
    assert [(m["request_id"], m["output_index"]) for m in reporter.sent] == [
        ("a", 0),
        ("b", 0),
    ]


def test_rank_without_reporter_and_busy_previewer_skip():
    decoder = LightDecoder("taesd", TinyImageDecoder(4)).eval()
    previewer = _previewer(decoder, ["r"], None)
    previewer.submit(1, torch.randn(1, 4, 4, 4))
    assert previewer._inflight is None
    from concurrent.futures import Future

    previewer = _previewer(decoder, ["r"], _Reporter())
    previewer._inflight = Future()  # still running
    previewer.submit(3, torch.randn(1, 4, 4, 4))
    assert not previewer.reporter.sent


def test_previews_decode_at_most_512_pixels_wide():
    from sglang.multimodal_gen.runtime.pipelines_core.preview import _shrink

    wan = LightDecoder("taew2_1", TinyVideoDecoder(16))
    assert _shrink(torch.ones(1, 16, 3, 60, 104), wan).shape == (1, 16, 3, 30, 52)
    h3 = LightDecoder("taeh3", TinyVideoDecoder(24))
    assert _shrink(torch.ones(1, 24, 2, 48, 84), h3).shape == (1, 24, 2, 16, 28)
    flux = LightDecoder("taef1", TinyImageDecoder(16))
    assert _shrink(torch.ones(1, 16, 64, 64), flux).shape == (1, 16, 64, 64)


def test_video_preview_is_an_mp4():
    pytest.importorskip("imageio_ffmpeg")
    pixels = torch.randint(0, 255, (3, 5, 32, 48), dtype=torch.uint8)
    payload, mime = encode_preview(pixels, fps=8)
    assert mime == "video/mp4" and payload[4:8] == b"ftyp"


def test_for_request_needs_interval_and_light_decoder(monkeypatch):
    from sglang.multimodal_gen.runtime.models.vaes import light_decoder as ld

    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(preview_interval=3),
        is_warmup=False,
        report_progress=True,
        fps=24,
        client_request_ids=lambda: ["r"],
    )
    assert LatentPreviewer.for_request(batch, num_steps=10) is None
    ld.register_light_decoder("vae", LightDecoder("taew2_1", TinyVideoDecoder(16)))
    try:
        previewer = LatentPreviewer.for_request(batch, num_steps=10)
        assert previewer is not None and previewer.interval == 3
        batch.is_warmup = True
        assert LatentPreviewer.for_request(batch, num_steps=10) is None
    finally:
        ld.register_light_decoder("vae", None)


def test_progress_tracker_locates_outputs():
    from sglang.multimodal_gen.runtime.entrypoints.openai.video_progress import (
        VideoProgressTracker,
    )

    tracker = VideoProgressTracker()
    tracker.register("job", 2)
    assert tracker.locate_output("job", 1) == ("job", 1)
    assert tracker.locate_output("job:1", 0) == ("job", 1)
    assert tracker.locate_output("job:1", 1) is None
    assert tracker.locate_output("other", 0) is None


def test_video_store_keeps_the_latest_preview_while_running():
    from sglang.multimodal_gen.runtime.entrypoints.openai.stores import VideoJobStore

    async def scenario():
        store = VideoJobStore()
        await store.upsert("job", {"id": "job", "status": "queued", "progress": 0})
        record = store.record_scheduler_preview
        await record("job", 0, step=10, total=50, mime="video/mp4", payload=b"a")
        await record("job", 0, step=5, total=50, mime="video/mp4", payload=b"old")
        assert await store.get_preview("job", 0) == ("video/mp4", b"a")
        job = await store.get("job")
        assert job["preview"] == {
            "step": 10,
            "total_steps": 50,
            "mime_type": "video/mp4",
            "outputs": [0],
        }
        await store.update_fields("job", {"status": "completed"})
        assert await store.get_preview("job", 0) is None
        assert "preview" not in await store.get("job")
        await record("job", 0, step=20, total=50, mime="video/mp4", payload=b"late")
        assert await store.get_preview("job", 0) is None

    asyncio.run(scenario())


def test_preview_content_variant():
    from sglang.multimodal_gen.runtime.entrypoints.openai.video_api import (
        _preview_output_index,
    )

    assert _preview_output_index("preview") == 0
    assert _preview_output_index("preview_2") == 2
    assert _preview_output_index("1") is None
    assert _preview_output_index(None) is None
    assert _preview_output_index("preview_²") is None


def test_sampling_params_preview_interval():
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

    with pytest.raises(ValueError, match="preview_interval"):
        SamplingParams(preview_interval=-1)._validate()
    params = SamplingParams(preview_interval=5)
    config = SimpleNamespace(light_decoder_path=None, default_vae_decoder="full")
    with pytest.raises(ValueError, match="--light-decoder-path"):
        params._adjust_vae_decoder(config)
