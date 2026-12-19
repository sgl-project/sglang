# SPDX-License-Identifier: Apache-2.0
"""Pi0.5 RTC guidance through the action API: request parsing, the action
stage in front of the real ``Pi05PolicyModel.sample_actions``, and the paths
that must refuse guidance instead of dropping it."""

from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.cosmos3 import Cosmos3SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.action import api, protocol
from sglang.multimodal_gen.runtime.models.vlas import pi05_policy
from sglang.multimodal_gen.runtime.models.vlas.pi05_policy import Pi05PolicyModel
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages import vla
from sglang.multimodal_gen.runtime.vla.pi05_rtc import Pi05RTCGuidance

H = 8  # action horizon of the toy policy and of the test server
STEPS = 10


def server_args(output_dim=32):
    config = Pi05PipelineConfig(action_horizon=H, output_action_dim=output_dim)
    return SimpleNamespace(
        model_id=None,
        model_path="lerobot/pi05_base",
        served_model_name="pi05",
        output_path=None,
        comfyui_mode=False,
        num_gpus=1,
        tp_size=1,
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        kv_gather_degree=1,
        pipeline_config=config,
    )


def request(rtc=None, **runtime):
    payload = {
        "request_id": "r",
        "input": {"task": "pick", "observation": {"state": [0.0] * 8}},
    }
    if rtc is not None:
        payload["parameters"] = {"rtc_guidance": rtc}
    if runtime:
        payload["runtime"] = runtime
    return payload


def rows(n, width, seed=0):
    return np.random.default_rng(seed).standard_normal((n, width)).astype(np.float32)


# --- request -> sampling params ------------------------------------------------------


@pytest.mark.parametrize("width", [32, 7], ids=["pi05_base", "pi05_libero"])
def test_request_carries_guidance_to_the_vla_request(width):
    old = rows(5, width)
    params = protocol.build_action_sampling_params(
        request({"actions": old.tolist(), "inference_delay": 2}), server_args(width)
    )
    rtc = params.build_request_extra()["vla"]["rtc_guidance"]
    assert rtc["actions"].dtype == np.float32 and rtc["actions"].shape == (5, width)
    assert np.array_equal(rtc["actions"], old) and rtc["inference_delay"] == 2
    # Guidance runs only on the single-request action path.
    assert params.allow_dynamic_batching is False


def test_msgpack_numpy_rows_are_accepted():
    old = rows(3, 32)
    payload = protocol.unpack_msgpack(
        protocol.pack_msgpack(request({"actions": old, "inference_delay": 0}))
    )
    params = protocol.build_action_sampling_params(payload, server_args())
    assert np.array_equal(params.rtc_guidance["actions"], old)


def test_request_without_guidance_is_unchanged():
    params = protocol.build_action_sampling_params(request(), server_args())
    assert params.rtc_guidance is None and params.allow_dynamic_batching is None
    assert "rtc_guidance" not in params.build_request_extra()["vla"]


@pytest.mark.parametrize(
    "rtc",
    [
        [[0.0] * 32],
        {"actions": [[0.0] * 32]},
        {"actions": [[0.0] * 32], "inference_delay": 0, "weight": 1.0},
        {"actions": "rows", "inference_delay": 0},
        {"actions": [["a"] * 32], "inference_delay": 0},
        {"actions": [[0.0] * 7], "inference_delay": 0},  # wrong width
        {"actions": [[[0.0] * 32]], "inference_delay": 0},  # not a matrix
        {"actions": [], "inference_delay": 0},
        {"actions": [[0.0] * 32] * (H + 1), "inference_delay": 0},  # > horizon
        {"actions": [[float("nan")] * 32], "inference_delay": 0},
        {"actions": [[0.0] * 32], "inference_delay": 2},  # > rows
        {"actions": [[0.0] * 32], "inference_delay": -1},
        {"actions": [[0.0] * 32], "inference_delay": True},
        {"actions": [[0.0] * 32], "inference_delay": 1.0},
    ],
)
def test_malformed_guidance_is_rejected(rtc):
    with pytest.raises(ValueError, match="rtc_guidance"):
        protocol.build_action_sampling_params(request(rtc), server_args())


def test_guidance_cannot_be_dynamically_batched():
    rtc = {"actions": [[0.0] * 32], "inference_delay": 0}
    with pytest.raises(ValueError, match="allow_dynamic_batching"):
        protocol.build_action_sampling_params(
            request(rtc, allow_dynamic_batching=True), server_args()
        )


@pytest.mark.parametrize("cls", [ActionSamplingParams, Cosmos3SamplingParams])
def test_policy_without_guidance_refuses_it(monkeypatch, cls):
    monkeypatch.setattr(protocol, "_resolve_action_sampling_params_cls", lambda _: cls)
    rtc = {"actions": [[0.0] * 32], "inference_delay": 0}
    with pytest.raises(ValueError, match="does not support rtc_guidance"):
        protocol.build_action_sampling_params(request(rtc), server_args())


@pytest.fixture
def http(monkeypatch):
    app = FastAPI()
    app.include_router(api.router)
    app.state.server_args = server_args(7)
    app.state.server_args.attention_backend_config = {}
    app.state.server_args.enable_trace = False
    seen = []

    async def forward(req):
        seen.append(req)
        output = {"request_id": req.request_id, "actions": np.zeros((H, 7), np.float32)}
        return OutputBatch(output=[output])

    monkeypatch.setattr(protocol.async_scheduler_client, "forward", forward)
    with TestClient(app) as client:
        yield client, seen


def test_segmented_server_rejects_guidance_before_dispatch():
    args = server_args(7)
    args.pipeline_config.enable_segmented_actions = True
    payload = request({"actions": rows(3, 7), "inference_delay": 1})
    with pytest.raises(ValueError, match="segmented actions"):
        protocol.build_action_sampling_params(payload, args)


def test_http_and_websocket_deliver_guidance(http):
    client, seen = http
    old = rows(4, 7)
    payload = request({"actions": old.tolist(), "inference_delay": 1})
    assert client.post("/v1/actions/generations", json=payload).status_code == 200
    with client.websocket_connect("/v1/actions/realtime") as ws:
        ws.receive_bytes()  # metadata
        ws.send_bytes(msgpack.packb(payload))
        assert "error" not in msgpack.unpackb(ws.receive_bytes())
    for req in seen:
        rtc = req.extra["vla"]["rtc_guidance"]
        assert np.array_equal(rtc["actions"], old) and rtc["inference_delay"] == 1
        assert req.sampling_params.allow_dynamic_batching is False


def test_http_rejects_invalid_guidance_before_scheduling(http):
    client, seen = http
    payload = request({"actions": [[0.0] * 32], "inference_delay": 0})  # width 7
    reply = client.post("/v1/actions/generations", json=payload)
    assert reply.status_code == 400 and "rtc_guidance" in reply.json()["detail"]
    assert seen == []


# --- the action stage in front of the real sample_actions -----------------------------


def toy_velocity(x, t):
    return 0.7 * torch.tanh(1.3 * x) - 0.2 * x.roll(1, dims=1) + 0.1 * t


class ToyPolicy:
    """Runs the real Pi05PolicyModel.sample_actions over a toy denoiser."""

    device = torch.device("cpu")

    def __init__(self, width):
        self.config = SimpleNamespace(action_horizon=H, action_dim=width)
        self.graph_runner = SimpleNamespace(enabled=True)
        self.loop_graph_runner = SimpleNamespace(enabled=False)
        self.core_model = SimpleNamespace(prepare_denoise_layout=lambda *a, **k: None)
        self.kwargs = []

    _compact_action_prefix = Pi05PolicyModel._compact_action_prefix

    def _offload_action_expert_between_requests(self):
        return False

    def _can_use_action_sequence_parallel(self, prefix_context, horizon):
        return False

    def should_run_action_denoise(self, prefix_context):
        return True

    def action_parallel_info(self, prefix_context):
        return {}

    def denoise_step(self, prefix_context, x_t, timestep, **kwargs):
        return toy_velocity(x_t, timestep[:, None, None])

    def sample_actions(self, *args, **kwargs):
        self.kwargs.append(kwargs)
        return Pi05PolicyModel.sample_actions(self, *args, **kwargs)


PREFIX_CONTEXT = SimpleNamespace(
    layout={}, past_key_values=None, prefix_pad_masks=torch.ones(1, 4, dtype=bool)
)


@pytest.fixture
def no_split(monkeypatch):
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: None)
    monkeypatch.setattr(pi05_policy, "get_vla_split_group", lambda: None)


def stage_request(noise, actions=None, delay=0):
    state = {
        "observation_batch": SimpleNamespace(batch_size=1, noise=noise),
        "prefix_context": PREFIX_CONTEXT,
        "options": {},
    }
    if actions is not None:
        state["rtc_guidance"] = {"actions": actions, "inference_delay": delay}
    return SimpleNamespace(
        is_warmup=False,
        num_inference_steps=STEPS,
        generator=None,
        extra={"vla": state},
    )


def direct(width, noise, guide=None):
    kwargs = {} if guide is None else {"rtc_guidance": guide}
    return Pi05PolicyModel.sample_actions(
        ToyPolicy(width),
        SimpleNamespace(batch_size=1),
        PREFIX_CONTEXT,
        noise=noise,
        num_steps=STEPS,
        **kwargs,
    )


@pytest.mark.parametrize("output_width", [32, 7], ids=["pi05_base", "pi05_libero"])
def test_stage_output_equals_direct_guided_call(no_split, output_width):
    noise = torch.randn(1, H, 32, generator=torch.Generator().manual_seed(1))
    old = rows(6, output_width)
    policy = ToyPolicy(32)
    req = stage_request(noise, old, delay=2)
    vla.VLAActionDenoisingStage(policy).forward(req, None)

    guide = policy.kwargs[0]["rtc_guidance"]
    assert (guide.inference_delay, guide.execution_horizon) == (2, 6)
    assert guide.actions.shape == (1, 6, output_width)
    expected = direct(32, noise, Pi05RTCGuidance(torch.from_numpy(old)[None], 2))
    got = req.extra["vla"]["actions"]
    assert torch.equal(got, expected)
    # Guidance changes the result, toward the previous chunk.
    unguided = direct(32, noise)
    target = torch.from_numpy(old)
    assert (got[0, :6, :output_width] - target).abs().mean() < (
        unguided[0, :6, :output_width] - target
    ).abs().mean()


def test_stage_without_guidance_is_the_unchanged_call(no_split):
    noise = torch.randn(1, H, 32, generator=torch.Generator().manual_seed(2))
    policy = ToyPolicy(32)
    req = stage_request(noise)
    vla.VLAActionDenoisingStage(policy).forward(req, None)
    assert "rtc_guidance" not in policy.kwargs[0]
    assert torch.equal(req.extra["vla"]["actions"], direct(32, noise))


def test_warmup_never_builds_guidance():
    req = stage_request(None, rows(2, 32), delay=1)
    req.is_warmup = True
    assert vla.rtc_guidance(req) is None


def test_stage_refuses_split_before_any_broadcast(monkeypatch):
    policy = ToyPolicy(32)
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: object())
    with pytest.raises(ValueError, match="split"):
        vla.VLAActionDenoisingStage(policy).forward(
            stage_request(torch.zeros(1, H, 32), rows(2, 32), 1), None
        )
    assert policy.kwargs == []


def test_stage_refuses_segmented_requests(no_split):
    policy = ToyPolicy(32)
    req = stage_request(torch.zeros(1, H, 32), rows(2, 32), 1)
    req.extra["vla"]["pi05_segment_length"] = 2
    with pytest.raises(ValueError, match="segmented"):
        vla.VLAActionDenoisingStage(policy).forward(req, None)
    assert policy.kwargs == []


def test_stage_refuses_guidance_in_a_grouped_denoise(no_split):
    policy = ToyPolicy(32)
    shared = object()
    reqs = [stage_request(torch.zeros(1, H, 32)) for _ in range(2)]
    reqs[1].extra["vla"]["rtc_guidance"] = {
        "actions": rows(2, 32),
        "inference_delay": 1,
    }
    for req in reqs:
        req.extra["vla"]["prefix_context_group"] = shared
    with pytest.raises(ValueError, match="grouped"):
        vla.VLAActionDenoisingStage(policy).run_grouped_requests(reqs, None)
    assert policy.kwargs == []
