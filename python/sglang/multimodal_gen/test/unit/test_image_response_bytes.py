"""Image responses carry the bytes encoded on the output rank instead of reading a file back."""

import asyncio
import base64
import copy
import os
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import imageio
import numpy as np
import pytest
import torch
import zmq
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.disaggregation.transport.codec import unpack_tensors
from sglang.multimodal_gen.runtime.entrypoints.openai import image_api
from sglang.multimodal_gen.runtime.entrypoints.openai import utils as openai_utils
from sglang.multimodal_gen.runtime.entrypoints.openai import video_progress
from sglang.multimodal_gen.runtime.entrypoints.openai.media_privacy import (
    MediaGatewayMiddleware,
    validate_gateway_payload,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import GenerationJobStore
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    async_scheduler_client,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import (
    MaterializedOutput,
    save_materialized_output,
    save_outputs,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutTrajectoryData,
)


def _frame(channels: int) -> np.ndarray:
    shape = (17, 23) if channels == 0 else (17, 23, channels)
    return np.random.default_rng(channels).integers(0, 256, shape, dtype=np.uint8)


def _decode(data: bytes) -> np.ndarray:
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image)


def _uint8_hwc(output: torch.Tensor) -> np.ndarray:
    return (output * 255).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()


def _encode(frame: np.ndarray, path: str, **kwargs) -> bytes:
    return save_materialized_output(
        MaterializedOutput(sample=None, frames=[frame]),
        DataType.IMAGE,
        path,
        return_image_bytes=True,
        **kwargs,
    )


# channels 0 is a 2-D grayscale frame, 1 a single-channel HWC frame
@pytest.mark.parametrize("channels", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("output_compression", [None, 75, 100])
def test_returned_png_holds_the_source_pixels_and_writes_nothing(
    tmp_path, channels, output_compression
):
    frame = _frame(channels)

    data = _encode(
        frame,
        str(tmp_path / "out.png"),
        save_output=False,
        output_compression=output_compression,
    )

    np.testing.assert_array_equal(_decode(data), frame.reshape(17, 23, -1).squeeze())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("extension", ["png", "jpg", "webp"])
def test_saved_file_holds_the_returned_bytes(tmp_path, extension):
    path = tmp_path / f"out.{extension}"

    data = _encode(_frame(3), str(path))

    assert path.read_bytes() == data


@pytest.mark.parametrize("extension", ["jpg", "webp"])
@pytest.mark.parametrize("output_compression", [None, 90])
def test_lossy_formats_keep_the_file_writer_bytes(
    tmp_path, extension, output_compression
):
    frame = _frame(3)
    reference = tmp_path / f"reference.{extension}"
    imageio.imwrite(
        reference,
        frame,
        quality=75 if output_compression is None else output_compression,
    )

    data = _encode(
        frame,
        str(tmp_path / f"out.{extension}"),
        save_output=False,
        output_compression=output_compression,
    )

    assert data == reference.read_bytes()


def test_save_outputs_returns_one_image_per_output(tmp_path):
    outputs = [torch.rand(3, 8, 8), torch.rand(3, 8, 8)]
    image_bytes = []

    paths = save_outputs(
        outputs,
        DataType.IMAGE,
        1,
        False,
        lambda idx: str(tmp_path / f"out_{idx}.png"),
        image_bytes_out=image_bytes,
    )

    assert paths == [str(tmp_path / "out_0.png"), str(tmp_path / "out_1.png")]
    for output, data in zip(outputs, image_bytes, strict=True):
        np.testing.assert_array_equal(_decode(data), _uint8_hwc(output))
    assert list(tmp_path.iterdir()) == []


def _image_req(tmp_path, *, save_output: bool, return_image_bytes: bool) -> Req:
    return Req(
        sampling_params=SamplingParams(
            data_type=DataType.IMAGE,
            save_output=save_output,
            return_image_bytes=return_image_bytes,
            output_path=str(tmp_path),
            output_file_name="out.png",
        )
    )


@pytest.mark.parametrize(
    ("save_output", "return_image_bytes", "encodes"),
    [
        (True, False, True),
        (False, True, True),
        (True, True, True),
        (False, False, False),
    ],
)
def test_output_rank_encodes_when_saving_or_returning_bytes(
    tmp_path, save_output, return_image_bytes, encodes
):
    req = _image_req(
        tmp_path, save_output=save_output, return_image_bytes=return_image_bytes
    )

    assert GPUWorker._encodes_on_output_rank(req) is encodes


@pytest.mark.parametrize("save_output", [False, True])
def test_worker_returns_image_bytes_and_writes_only_when_saving(tmp_path, save_output):
    req = _image_req(tmp_path, save_output=save_output, return_image_bytes=True)
    output = torch.rand(3, 8, 8)
    batch = OutputBatch(output=[output])

    GPUWorker._save_output_paths(SimpleNamespace(is_output_rank=True), req, batch)

    path = tmp_path / "out.png"
    assert batch.output_file_paths == [str(path)]
    (data,) = batch.output_image_bytes
    np.testing.assert_array_equal(_decode(data), _uint8_hwc(output))
    assert path.exists() == save_output
    if save_output:
        assert path.read_bytes() == data


def test_worker_without_image_bytes_request_returns_none(tmp_path):
    req = _image_req(tmp_path, save_output=True, return_image_bytes=False)
    batch = OutputBatch(output=[torch.rand(3, 8, 8)])

    GPUWorker._save_output_paths(SimpleNamespace(is_output_rank=True), req, batch)

    assert batch.output_image_bytes is None
    assert (tmp_path / "out.png").exists()


def test_dynamic_batch_split_keeps_each_requests_image_bytes():
    scheduler = object.__new__(Scheduler)
    reqs = [Req(sampling_params=SamplingParams()) for _ in range(2)]

    outputs = scheduler._split_batched_output(
        OutputBatch(
            output_file_paths=["a.png", "b.png"], output_image_bytes=[b"a", b"b"]
        ),
        reqs,
    )

    assert [output.output_image_bytes for output in outputs] == [[b"a"], [b"b"]]


def test_dynamic_batch_split_keeps_each_requests_rollout_trajectory():
    """A batched rollout response must carry each request's own log-probs and
    conditioning, not drop the trajectory (regression for a batching merge that
    omitted ``rollout_trajectory_data`` from the per-request split)."""
    scheduler = object.__new__(Scheduler)
    reqs = [Req(sampling_params=SamplingParams()) for _ in range(2)]
    batched_data = RolloutTrajectoryData(
        rollout_log_probs=torch.tensor([[1.0, 1.0], [2.0, 2.0]]),
    )

    outputs = scheduler._split_batched_output(
        OutputBatch(
            output_file_paths=["a.png", "b.png"],
            rollout_trajectory_data=batched_data,
        ),
        reqs,
    )

    assert [output.rollout_trajectory_data is not None for output in outputs] == [
        True,
        True,
    ]
    assert [
        output.rollout_trajectory_data.rollout_log_probs.flatten().tolist()
        for output in outputs
    ] == [[1.0, 1.0], [2.0, 2.0]]


@pytest.mark.parametrize(
    ("role", "count", "sequential"),
    [("glm", 1, False), ("glm", 2, False), ("glm", 2, True), ("decoder", 1, False)],
)
def test_disaggregated_image_result_keeps_pixels_for_the_head(
    tmp_path, role, count, sequential
):
    req = _image_req(tmp_path, save_output=True, return_image_bytes=True)
    req.num_outputs_per_prompt = count
    req.prior_token_id = torch.arange(count * 4).reshape(count, 4)
    expected = req.prior_token_id.float().reshape(count, 1, 2, 2).expand(-1, 3, -1, -1)
    worker = object.__new__(GPUWorker)
    worker.is_output_rank = True

    def forward(requests):
        (request,) = requests
        pixels = (
            request.prior_token_id.float().reshape(-1, 1, 2, 2).expand(-1, 3, -1, -1)
        )
        output = OutputBatch(output=pixels)
        # Exercise real output finalization, not just the request flag.
        worker._materialize_output_transport(
            output, request, lambda batch: worker._save_output_paths(request, batch)
        )
        return output

    worker.execute_forward = forward
    worker.execute_forward_sequentially = lambda requests: (
        forward([r]) for r in requests
    )
    scheduler = object.__new__(Scheduler)
    scheduler.worker = worker
    scheduler.server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            supports_sequential_multi_output_inference=lambda: sequential
        )
    )
    scheduler._disagg_trace_dispatch = lambda _: nullcontext()
    scheduler._disagg_metrics = None

    with zmq.Context() as context:
        with context.socket(zmq.PUSH) as sender, context.socket(zmq.PULL) as receiver:
            sender.bind("inproc://image-result")
            receiver.connect("inproc://image-result")
            receiver.rcvtimeo = 1000
            scheduler._pool_result_push = sender
            if role == "glm":
                scheduler._execute_glm_distributed_denoiser_request(req, "test")
            else:
                scheduler._disagg_decoder_compute(req, "test")
            tensors, metadata = unpack_tensors(receiver.recv_multipart(), device="cpu")
    torch.testing.assert_close(tensors["output"], expected, rtol=0, atol=0)
    assert metadata["request_id"] == "test"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("output_count", [1, 2])
@pytest.mark.parametrize("persistent", [False, True])
def test_disagg_returns_pixels_for_head_encoding(
    monkeypatch, tmp_path, sequential, output_count, persistent
):
    req = _image_req(tmp_path, save_output=persistent, return_image_bytes=True)
    req.num_outputs_per_prompt = output_count
    req.prior_token_id = torch.arange(output_count).reshape(-1, 1)
    head_req = copy.deepcopy(req)
    pixels = torch.rand(output_count, 3, 8, 8)
    worker = object.__new__(GPUWorker)
    worker.is_output_rank = True

    def compute(reqs):
        (request,) = reqs
        output = OutputBatch(output=pixels[request.prior_token_id.flatten()])
        worker._materialize_output_transport(
            output, request, lambda batch: worker._save_output_paths(request, batch)
        )
        return output

    # Stub only the model computation, not materialization or the wire format.
    monkeypatch.setattr(worker, "execute_forward", compute)
    monkeypatch.setattr(
        worker,
        "execute_forward_sequentially",
        lambda reqs: (compute([r]) for r in reqs),
    )
    scheduler = object.__new__(Scheduler)
    scheduler.worker = worker
    scheduler._disagg_metrics = None
    scheduler.server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            supports_sequential_multi_output_inference=lambda: sequential
        )
    )
    with zmq.Context() as context:
        with context.socket(zmq.PAIR) as sender, context.socket(zmq.PAIR) as receiver:
            sender.bind("inproc://image-result")
            receiver.connect("inproc://image-result")
            receiver.setsockopt(zmq.RCVTIMEO, 1000)
            scheduler._pool_result_push = sender
            scheduler._execute_glm_distributed_denoiser_request(req, "image-request")
            tensors, scalars = unpack_tensors(receiver.recv_multipart(), device="cpu")

    assert scalars["request_id"] == "image-request"
    assert "error" not in scalars
    torch.testing.assert_close(tensors["output"], pixels, rtol=0, atol=0)
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(
        openai_utils,
        "get_global_server_args",
        lambda: SimpleNamespace(batching_max_size=1),
    )
    client = SimpleNamespace(forward=AsyncMock(return_value=OutputBatch(**tensors)))
    paths, result = asyncio.run(openai_utils.process_generation_batch(client, head_req))
    assert len(paths) == len(result.output_image_bytes) == output_count
    for path, data, output in zip(
        paths, result.output_image_bytes, pixels, strict=True
    ):
        np.testing.assert_array_equal(_decode(data), _uint8_hwc(output))
        assert os.path.exists(path) == persistent
        if persistent:
            with open(path, "rb") as file:
                assert file.read() == data


@pytest.mark.parametrize("endpoint", ["generations", "edits"])
@pytest.mark.parametrize(
    ("response_format", "persistent", "sampling_cls"),
    [
        ("b64_json", False, SamplingParams),
        ("b64_json", True, SamplingParams),
        ("url", True, SamplingParams),
        ("url", True, image_api.GlmImageSamplingParams),
    ],
)
@pytest.mark.parametrize("error", [None, "output save failed"])
def test_image_response_publishes_only_successful_outputs(
    monkeypatch, tmp_path, endpoint, response_format, persistent, sampling_cls, error
):
    output_path = str(tmp_path / "outputs") if persistent else None
    monkeypatch.setattr(
        image_api,
        "get_global_server_args",
        lambda: SimpleNamespace(output_path=output_path, input_save_path=None),
    )
    monkeypatch.setattr(
        image_api, "resolve_sampling_params_cls", lambda _: sampling_cls
    )
    monkeypatch.setattr(image_api, "maybe_enhance_prompt", AsyncMock(return_value="p"))
    monkeypatch.setattr(image_api.cloud_storage, "is_enabled", lambda: False)
    captured = {}

    def build(request_id, **kwargs):
        captured.update(kwargs)
        if endpoint == "edits":
            assert os.path.isfile(kwargs["image_path"][0])
        return sampling_cls()

    monkeypatch.setattr(image_api, "_build_request_sampling_params", build)
    monkeypatch.setattr(
        image_api, "prepare_request", lambda **_: Req(sampling_params=SamplingParams())
    )
    monkeypatch.setattr(
        openai_utils,
        "get_global_server_args",
        lambda: SimpleNamespace(batching_max_size=1),
    )
    png = BytesIO()
    Image.fromarray(_frame(3)).save(png, format="PNG")
    png = png.getvalue()

    async def generate(_batches):
        # no file exists at the returned path; the response must not need one
        path = os.path.join(captured["output_path"], captured["output_file_name"])
        return OutputBatch(
            output_file_paths=[path],
            output_image_bytes=[png] if captured["return_image_bytes"] else None,
            error=error,
        )

    monkeypatch.setattr(async_scheduler_client, "forward", generate)
    app = FastAPI()
    app.include_router(image_api.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        if endpoint == "generations":
            response = client.post(
                "/v1/images/generations",
                json={"prompt": "p", "response_format": response_format},
            )
        else:
            response = client.post(
                "/v1/images/edits",
                data={"prompt": "p", "response_format": response_format},
                files={"image": ("reference.png", png, "image/png")},
            )

    if not persistent:
        assert not os.path.exists(captured["output_path"])
    if endpoint == "edits":
        assert not os.path.exists(captured["image_path"][0])
    if error:
        assert response.status_code == 500, response.text
        assert "b64_json" not in response.text
        return
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/json"
    assert "status" not in response.json()
    assert "progress" not in response.json()
    image_api.ImageResponse.model_validate_json(response.content)
    (item,) = response.json()["data"]
    if response_format == "b64_json":
        assert base64.b64decode(item["b64_json"]) == png
    else:
        assert item["url"].endswith("/content")
        assert not item.get("b64_json")
    if sampling_cls is image_api.GlmImageSamplingParams:
        assert item["resize"] == "23x17"
    assert captured["return_image_bytes"] is (
        response_format == "b64_json"
        or sampling_cls is image_api.GlmImageSamplingParams
    )
    assert captured["save_output"] is persistent


@pytest.mark.parametrize(
    ("endpoint", "response_format", "persistent", "outcome"),
    [
        ("generations", "b64_json", False, "completed"),
        ("edits", "url", True, "completed"),
        ("edits", "b64_json", False, "failed"),
        ("edits", "b64_json", False, "cancelled"),
    ],
)
def test_async_image_job_progress_and_result(
    monkeypatch, tmp_path, endpoint, response_format, persistent, outcome
):
    """A submitted job owns its uploads until completion and reports aggregate
    progress without publishing partial or cross-tenant results."""
    output_path = str(tmp_path / "outputs") if persistent else None
    monkeypatch.setattr(
        image_api,
        "get_global_server_args",
        lambda: SimpleNamespace(output_path=output_path, input_save_path=None),
    )
    monkeypatch.setattr(
        image_api, "resolve_sampling_params_cls", lambda _: SamplingParams
    )
    monkeypatch.setattr(image_api, "maybe_enhance_prompt", AsyncMock(return_value="p"))
    monkeypatch.setattr(image_api.cloud_storage, "is_enabled", lambda: False)
    monkeypatch.setattr(
        openai_utils,
        "get_global_server_args",
        lambda: SimpleNamespace(batching_max_size=1),
    )
    store = GenerationJobStore()
    tracker = video_progress.JobProgressTracker()
    monkeypatch.setattr(image_api, "IMAGE_STORE", store)
    monkeypatch.setattr(video_progress, "IMAGE_STORE", store)
    monkeypatch.setattr(image_api, "IMAGE_PROGRESS", tracker)
    monkeypatch.setattr(video_progress, "IMAGE_PROGRESS", tracker)

    def build(request_id, **kwargs):
        return SamplingParams(
            request_id=request_id,
            prompt=kwargs["prompt"],
            data_type=DataType.IMAGE,
            num_outputs_per_prompt=kwargs["num_outputs_per_prompt"],
            output_path=kwargs["output_path"],
            output_file_name=kwargs["output_file_name"],
            save_output=kwargs["save_output"],
            return_image_bytes=kwargs["return_image_bytes"],
            image_path=kwargs.get("image_path"),
        )

    monkeypatch.setattr(image_api, "_build_request_sampling_params", build)
    monkeypatch.setattr(
        image_api,
        "prepare_request",
        lambda sampling_params, **_: Req(sampling_params=sampling_params),
    )
    png = BytesIO()
    Image.fromarray(_frame(3)).save(png, format="PNG")
    png = png.getvalue()
    app = FastAPI()
    app.include_router(
        image_api.router, dependencies=[Depends(validate_gateway_payload)]
    )
    gateway_key = "a" * 64
    app.add_middleware(MediaGatewayMiddleware, key=gateway_key.encode())
    owner = {"X-SGLang-Gateway-Key": gateway_key, "X-SGLang-Tenant": "owner"}
    other = {**owner, "X-SGLang-Tenant": "other"}

    async def run():
        submitted = asyncio.Event()
        release = asyncio.Event()
        dispatched = []

        async def generate(batches):
            (batch,) = batches
            dispatched.append(batch)
            submitted.set()
            await release.wait()
            if endpoint == "edits":
                assert os.path.isfile(batch.image_path[0])
            paths = [str(batch.output_file_path(2, index)) for index in range(2)]
            if batch.save_output:
                os.makedirs(batch.output_path, exist_ok=True)
                for path in paths:
                    with open(path, "wb") as file:
                        file.write(png)
            return OutputBatch(
                output_file_paths=paths,
                output_image_bytes=[png, png] if batch.return_image_bytes else None,
                error="private backend error" if outcome == "failed" else None,
            )

        monkeypatch.setattr(async_scheduler_client, "forward", generate)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            try:
                fields = {
                    "prompt": "p",
                    "n": 2,
                    "response_format": response_format,
                    "async_mode": True,
                }
                if endpoint == "generations":
                    response = await client.post(
                        "/v1/images/generations", json=fields, headers=owner
                    )
                else:
                    response = await client.post(
                        "/v1/images/edits",
                        data={**fields, "async_mode": "true"},
                        files={"image": ("reference.png", png, "image/png")},
                        headers=owner,
                    )
                assert response.status_code == 202, response.text
                job = response.json()
                assert (job["status"], job["progress"], job["data"]) == (
                    "queued",
                    0,
                    [],
                )
                request_id = job["id"]
                route = f"/v1/images/{request_id}"
                await asyncio.wait_for(submitted.wait(), timeout=5)
                (batch,) = dispatched
                assert batch.report_progress and batch.num_outputs_per_prompt == 2
                assert batch.request_id == request_id
                assert (await client.get(route, headers=other)).status_code == 404
                assert (await client.delete(route, headers=other)).status_code == 404
                assert (await client.delete(route, headers=owner)).status_code == 409
                assert (
                    await client.get(f"{route}/content", headers=owner)
                ).status_code == 404
                if endpoint == "edits":
                    assert os.path.isfile(batch.image_path[0])

                # Sequential outputs report child IDs. The listener averages
                # their work and must never report 100 before the result exists.
                await video_progress.apply_scheduler_progress(f"{request_id}:0", 2, 4)
                status = (await client.get(route, headers=owner)).json()
                assert (status["status"], status["progress"]) == ("in_progress", 25)
                await video_progress.apply_scheduler_progress(f"{request_id}:1", 4, 4)
                await video_progress.apply_scheduler_progress(f"{request_id}:0", 1, 4)
                assert (await client.get(route, headers=owner)).json()["progress"] == 75
                await video_progress.apply_scheduler_progress(f"{request_id}:0", 4, 4)
                assert (await client.get(route, headers=owner)).json()["progress"] == 99

                task = image_api._IMAGE_JOBS.tasks[request_id]
                if outcome == "cancelled":
                    await asyncio.wait_for(image_api.shutdown_image_jobs(), timeout=5)
                    assert task.cancelled()
                else:
                    release.set()
                    await asyncio.wait_for(task, timeout=5)
                status = (await client.get(route, headers=owner)).json()
                assert tracker.update(request_id, 1, 2) is None
                if outcome != "completed":
                    assert status["status"] == "failed"
                    message = (
                        "Image generation interrupted"
                        if outcome == "cancelled"
                        else "Image generation failed"
                    )
                    assert status["error"] == {"message": message}
                    assert status["data"] == []
                    assert (
                        await client.get(f"{route}/content", headers=owner)
                    ).status_code == 404
                else:
                    assert (status["status"], status["progress"]) == ("completed", 100)
                    assert len(status["data"]) == 2
                    for index, item in enumerate(status["data"]):
                        if response_format == "b64_json":
                            assert base64.b64decode(item["b64_json"]) == png
                        else:
                            assert item["url"] == f"{route}/content?variant={index}"
                            download = await client.get(item["url"], headers=owner)
                            assert download.content == png
                    assert (await client.get(route, headers=other)).status_code == 404
                await video_progress.apply_scheduler_progress(request_id, 1, 2)
                assert (await client.get(route, headers=owner)).json() == status
                assert (await client.delete(route, headers=other)).status_code == 404
                assert (await client.delete(route, headers=owner)).status_code == 204
                assert (await client.get(route, headers=owner)).status_code == 404
                assert (await client.delete(route, headers=owner)).status_code == 404
                if persistent:
                    assert all(
                        os.path.exists(batch.output_file_path(2, index))
                        for index in range(2)
                    )
                if endpoint == "edits":
                    assert not os.path.exists(batch.image_path[0])
                if not persistent:
                    assert not os.path.exists(batch.output_path)
            finally:
                release.set()
                await image_api.shutdown_image_jobs()

    asyncio.run(run())
