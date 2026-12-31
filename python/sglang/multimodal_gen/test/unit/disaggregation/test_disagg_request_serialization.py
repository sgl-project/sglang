# SPDX-License-Identifier: Apache-2.0
"""Each diffusion request hop accepts its data contract, not arbitrary Python globals."""

import importlib
import pickle
import pkgutil
from dataclasses import dataclass
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest
import torch
from PIL import Image

from sglang.multimodal_gen.configs import sample
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
    SchedulerDisaggMixin,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_message,
    decode_single,
    encode_message,
    local_types,
    request_types,
)
from sglang.multimodal_gen.runtime.ipc.cuda import CudaIpcRef
from sglang.multimodal_gen.runtime.observability.perf_logger import RequestMetrics
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.srt.observability.trace import TraceReqContext


def _sampling_classes():
    # A newly added model must not silently break this shared transport.
    for info in pkgutil.iter_modules(sample.__path__, sample.__name__ + "."):
        module = importlib.import_module(info.name)
        for cls in vars(module).values():
            if (
                isinstance(cls, type)
                and cls.__module__ == module.__name__
                and issubclass(cls, (SamplingParams, ActionSamplingParams))
            ):
                yield cls


@pytest.mark.parametrize(
    "params_cls", list(_sampling_classes()), ids=lambda c: c.__name__
)
def test_model_request_roundtrip(params_cls):
    params = params_cls()
    req = Req(sampling_params=params, request_id="roundtrip", prompt="test")
    payload = encode_message([req])
    restored = decode_single(payload, request_types(params_cls))
    assert type(restored.sampling_params) is params_cls
    assert restored.request_id == req.request_id
    assert vars(restored.sampling_params) == vars(params)
    assert type(restored.trace_ctx) is type(req.trace_ctx)


@dataclass
class _NestedParams:
    value: int = 7


@dataclass
class _PluginSamplingParams(SamplingParams):
    nested: _NestedParams | None = None


def test_server_owned_plugin_contract():
    req = Req(sampling_params=_PluginSamplingParams(nested=_NestedParams()))
    payload = encode_message([req])
    restored = decode_message(payload, request_types(_PluginSamplingParams))[0]
    assert restored.sampling_params.nested == _NestedParams()
    with pytest.raises(ValueError, match="Unexpected media record"):
        decode_message(payload, request_types(SamplingParams))


@pytest.mark.parametrize("as_list", [False, True])
def test_encoder_drops_invalid_work_then_runs_valid_request(as_list):
    encoder = SchedulerDisaggMixin()
    encoder._request_types = request_types(SamplingParams)
    encoder.worker = Mock()
    encoder._pool_result_push = Mock()
    encoder._disagg_metrics = Mock()

    req = Req(request_id="unit", sampling_params=SamplingParams())
    other = Req(request_id="unit", sampling_params=_PluginSamplingParams())
    payload = encode_message(req)
    for frames in (
        [payload],
        [b"extra", b"unit", payload],
        [b"unit", b"invalid"],
        [b"unit", encode_message({})],
        [b"unit", encode_message([])],
        [b"unit", encode_message([req, req])],
        [b"unit", encode_message(other)],
        [b"wrong", payload],
        [b"", encode_message(Req(request_id=""))],
    ):
        encoder._disagg_encoder_step(frames)
    encoder.worker.execute_forward.assert_not_called()
    encoder._disagg_metrics.record_request_start.assert_not_called()
    encoder._pool_result_push.send_multipart.assert_not_called()

    encoder._pool_result_push = None
    encoder._disagg_encoder_step([b"unit", encode_message([req] if as_list else req)])
    encoder.worker.execute_forward.assert_called_once()
    (requests,) = encoder.worker.execute_forward.call_args.args
    assert [r.request_id for r in requests] == ["unit"]
    encoder._disagg_metrics.record_request_start.assert_called_once_with("unit")


def test_request_media_and_metadata():
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    image = Image.new("RGB", (4, 3), "red")
    ipc = CudaIpcRef(
        "float32",
        (3, 4),
        (4, 1),
        0,
        0,
        b"handle",
        48,
        0,
        b"counter",
        0,
        b"event",
        False,
    )
    req = Req(
        request_id="media",
        prompt_embeds=[tensor],
        condition_image=image,
        condition_inputs={"array": array, "scalar": np.float32(1), "ipc": ipc},
        generator=torch.Generator().manual_seed(42),
        metrics=RequestMetrics(request_id="media"),
        trace_ctx=TraceReqContext("media", trace_level=0),
    )
    restored = decode_message(encode_message([req]), local_types())[0]
    torch.testing.assert_close(restored.prompt_embeds[0], tensor)
    np.testing.assert_array_equal(restored.condition_inputs["array"], array)
    assert restored.condition_inputs["scalar"] == np.float32(1)
    assert restored.condition_inputs["ipc"] == ipc
    assert restored.condition_image.tobytes() == image.tobytes()
    assert restored.generator.initial_seed() == 42
    assert restored.metrics.request_id == "media"
    assert not restored.trace_ctx.tracing_enable


@pytest.mark.parametrize("protocol", [4, 5])
def test_rejects_legacy_request_without_fallback(protocol):
    with pytest.raises(ValueError):
        decode_message(
            pickle.dumps([Req(prompt="example")], protocol=protocol), request_types()
        )


def test_request_defaults_are_local_and_independent():
    req = Req(request_id="r", seed=42, prompt="cat")
    data = encode_message(req)
    first = decode_message(data, request_types())
    second = decode_message(data, request_types())
    first.extra["changed"] = True
    first.image_embeds.append(torch.zeros(2))
    first.metrics.steps.append(0.25)
    assert (
        second.extra == {} and second.image_embeds == [] and second.metrics.steps == []
    )
    assert second.seed == 42 and second.prompt == "cat"
    restored = decode_message(encode_message(first), request_types())
    assert restored.extra["changed"] and restored.metrics.steps == [0.25]
    assert torch.equal(restored.image_embeds[0], torch.zeros(2))
    decoded = msgspec.msgpack.decode(data)
    decoded["value"][2] = b"mismatch"
    with pytest.raises(ValueError, match="Incompatible request defaults"):
        decode_message(msgspec.msgpack.encode(decoded), request_types())


@pytest.mark.parametrize(
    "field",
    [
        ["tensor", "torch.float32", [2], b"bad"],
        ["array", "|O", [1], bytes(8), False],
        ["record", "unknown", {}],
        ["ref", 9],
    ],
)
def test_invalid_media_fields(field):
    wire = msgspec.msgpack.encode({"version": 1, "value": field})
    with pytest.raises(ValueError):
        decode_message(wire, request_types())


def test_reject_file_references_inside_diffusion_package():
    from sglang.multimodal_gen.runtime.ipc.array import NumpyArrayFileRef

    with pytest.raises(ValueError, match="Unexpected media record"):
        decode_message(encode_message(NumpyArrayFileRef("test")), request_types())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))


@pytest.mark.parametrize("image_path", [None, ["file:///a.png", "file:///b.png"]])
def test_minimax_h3_request_plan_round_trip(image_path):
    from sglang.multimodal_gen.configs.sample.minimax_h3_image import (
        MiniMaxH3ImageSamplingParams,
    )

    params = MiniMaxH3ImageSamplingParams(
        prompt="a lake", image_path=image_path, width=1024, height=768
    )
    req = Req(sampling_params=params)
    params.apply_request_extra(req)
    plan = req.extra["minimax_h3_resolved_plan"]
    restored = decode_message(encode_message([req]), local_types(type(params)))[0]
    assert restored.extra["minimax_h3_resolved_plan"] == plan
    with pytest.raises(ValueError, match="Unexpected media record"):
        decode_message(encode_message(plan), local_types(SamplingParams))


def test_action_sampling_params_and_model_extra_records():
    from sglang.multimodal_gen.configs.sample.cosmos_dreams import (
        CosmosDreamsSamplingParams,
    )
    from sglang.multimodal_gen.configs.sample.nomas import NomasSamplingParams
    from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.dreams import (
        CosmosDreamsGeometry,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.request_validation import (
        NomasSegment,
    )

    action = Pi05SamplingParams(prompt="pick up cup", num_inference_steps=5)
    action._explicit_fields = {"num_inference_steps"}
    restored = decode_single(
        encode_message([Req(sampling_params=action, request_id="pi05")]),
        request_types(Pi05SamplingParams),
    )
    assert type(restored.sampling_params) is Pi05SamplingParams
    assert restored.sampling_params._explicit_fields == {"num_inference_steps"}

    geom = CosmosDreamsGeometry(480, 832, 60, 104, 30, 52)
    dreams = decode_single(
        encode_message(
            [Req(sampling_params=CosmosDreamsSamplingParams(), extra={"g": geom})]
        ),
        local_types(CosmosDreamsSamplingParams),
    )
    assert dreams.extra["g"] == geom
    with pytest.raises(ValueError, match="Unexpected media record"):
        decode_message(encode_message(geom), local_types(SamplingParams))

    seg = NomasSegment(0, 10, "pan left")
    nomas = decode_single(
        encode_message(
            [Req(sampling_params=NomasSamplingParams(), extra={"s": [seg]})]
        ),
        local_types(NomasSamplingParams),
    )
    assert nomas.extra["s"] == [seg]


def test_pa_palette_image_and_validation():
    img = Image.new("PA", (4, 3))
    palette = [i % 256 for i in range(768)]
    img.putpalette(palette)
    restored = decode_message(encode_message(img), request_types())
    assert restored.mode == "PA" and restored.size == (4, 3)
    assert restored.getpalette() == palette and restored.tobytes() == img.tobytes()
    for bad in (
        ["image", "RGB", [2, 2], "not-bytes", None],
        ["image", "P", [2, 2], bytes(4), [0, 999, 0]],
        ["image", "RGB", [2], bytes(12), None],
    ):
        with pytest.raises(ValueError):
            decode_message(
                msgspec.msgpack.encode({"version": 1, "value": bad}), request_types()
            )


def test_rollout_generate_reply_round_trip():
    from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
        decode_local_reply,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
    from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
        RolloutDebugTensors,
        RolloutDenoisingEnv,
        RolloutDitTrajectory,
        RolloutTrajectoryData,
    )

    trajectory = RolloutTrajectoryData(
        rollout_log_probs=torch.tensor([[-0.25, -0.5]], dtype=torch.float32),
        rollout_debug_tensors=RolloutDebugTensors(
            rollout_variance_noises=torch.randn(1, 2, 4),
            rollout_prev_sample_means=torch.randn(1, 2, 4),
            rollout_noise_std_devs=torch.tensor([[0.1, 0.2]]),
            rollout_model_outputs=torch.randn(1, 2, 4),
        ),
        denoising_env=RolloutDenoisingEnv(
            image_kwargs={"img_shapes": [(1, 2, 2)]},
            pos_cond_kwargs={
                "encoder_hidden_states": torch.randn(1, 4, 8),
                "freqs_cis": (torch.ones(4, 2), torch.zeros(4, 2)),
                "txt_seq_lens": [4],
            },
            neg_cond_kwargs={"encoder_hidden_states": torch.zeros(1, 4, 8)},
            guidance=torch.tensor([3.5]),
        ),
        dit_trajectory=RolloutDitTrajectory(
            latents=torch.randn(1, 3, 4),
            timesteps=torch.tensor([1000.0, 500.0]),
            sigmas=torch.tensor([1.0, 0.5, 0.0]),
        ),
    )
    reply = OutputBatch(
        output=torch.ones(1, 3, 4, 4),
        rollout_trajectory_data=trajectory,
        metrics=RequestMetrics(request_id="rollout-1"),
        peak_memory_mb=512.0,
    )

    restored = decode_local_reply(encode_message(reply))
    assert isinstance(restored, OutputBatch)
    rtd = restored.rollout_trajectory_data
    assert isinstance(rtd, RolloutTrajectoryData)
    assert isinstance(rtd.rollout_debug_tensors, RolloutDebugTensors)
    assert isinstance(rtd.denoising_env, RolloutDenoisingEnv)
    assert isinstance(rtd.dit_trajectory, RolloutDitTrajectory)
    torch.testing.assert_close(rtd.rollout_log_probs, trajectory.rollout_log_probs)
    torch.testing.assert_close(
        rtd.rollout_debug_tensors.rollout_model_outputs,
        trajectory.rollout_debug_tensors.rollout_model_outputs,
    )
    torch.testing.assert_close(
        rtd.denoising_env.pos_cond_kwargs["encoder_hidden_states"],
        trajectory.denoising_env.pos_cond_kwargs["encoder_hidden_states"],
    )
    torch.testing.assert_close(
        rtd.denoising_env.guidance, trajectory.denoising_env.guidance
    )
    torch.testing.assert_close(
        rtd.dit_trajectory.latents, trajectory.dit_trajectory.latents
    )
    torch.testing.assert_close(
        rtd.dit_trajectory.sigmas, trajectory.dit_trajectory.sigmas
    )
    assert rtd.denoising_env.pos_cond_kwargs["txt_seq_lens"] == [4]
