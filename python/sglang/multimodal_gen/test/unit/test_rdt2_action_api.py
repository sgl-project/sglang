# SPDX-License-Identifier: Apache-2.0
import json
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines.rdt2 import RDT2ActionStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.rdt2_preprocess import (
    RDT2Processor,
    load_action_normalizer,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAObservationPreprocessStage,
)

CAMERAS = ("left_stereo", "right_stereo")


class RecordingQwenProcessor:
    """Stands in for the Qwen2.5-VL processor; records what it was asked to encode."""

    def __init__(self, length=6):
        self.length = length
        self.calls = []

    def apply_chat_template(self, messages, add_generation_prompt):
        assert add_generation_prompt is False
        (message,) = messages
        return f"<chat {message['content'][1]['text']}>"

    def __call__(self, *, text, images, padding, return_tensors):
        self.calls.append((text, images))
        return {
            "input_ids": torch.arange(self.length)[None],
            "attention_mask": torch.ones(1, self.length, dtype=torch.long),
            "pixel_values": torch.zeros(4, 1176),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }


def make_processor(normalizer=None, length=6, cameras=CAMERAS):
    return RDT2Processor(
        RecordingQwenProcessor(length),
        image_keys=cameras,
        state_dim=20,
        action_dim=20,
        normalizer=normalizer,
    )


def test_prompt_and_camera_order_follow_the_inferencer():
    processor = make_processor()
    left = np.zeros((4, 4, 3), np.uint8)
    right = np.full((4, 4, 3), 200, np.uint8)
    # Mapping order must not matter; the configured camera order does.
    batch = processor.prepare(
        {"right_stereo": right, "left_stereo": left}, np.zeros(20), "pick it"
    )
    (text,), ((image,),) = processor.qwen.calls[0]
    # models/rdt_inferencer.py appends the action prefix to the chat template.
    assert text == "<chat pick it><|im_start|>assistant\n<|quad_start|>"
    pixels = np.asarray(image)
    assert pixels.shape == (4, 8, 3)
    assert (pixels[:, :4] == 0).all() and (pixels[:, 4:] == 200).all()
    assert batch["state"].shape == (1, 20) and batch["state"].dtype == torch.float32


def normalizer_source(tmp_path, monkeypatch, model_path, normalizer_path, dim=20):
    from sglang.multimodal_gen.configs.pipeline_configs import RDT2PipelineConfig
    from sglang.multimodal_gen.runtime.pipelines import rdt2

    downloads = []

    def download(repo, filename, *, revision):
        downloads.append((repo, filename, revision))
        return str(tmp_path / "hub" / filename)

    monkeypatch.setattr(rdt2, "hf_hub_download", download)
    monkeypatch.chdir(tmp_path)
    pipeline = rdt2.RDT2Pipeline.__new__(rdt2.RDT2Pipeline)
    pipeline.model_path = model_path
    config = RDT2PipelineConfig(normalizer_path=normalizer_path)
    config.action_dim = dim
    path = pipeline._normalizer_file(SimpleNamespace(revision="v2"), config)
    return path, downloads


def test_normalizer_sources(tmp_path, monkeypatch):
    from sglang.multimodal_gen.configs.pipeline_configs.rdt2 import (
        UMI_NORMALIZER_FILE,
        UMI_NORMALIZER_REPO,
        UMI_NORMALIZER_REVISION,
    )

    # 20-d experts default to the UMI normalizer, at a pinned Hub revision.
    assert len(UMI_NORMALIZER_REVISION) == 40
    path, downloads = normalizer_source(tmp_path, monkeypatch, "org/expert", None)
    assert downloads == [
        (UMI_NORMALIZER_REPO, UMI_NORMALIZER_FILE, UMI_NORMALIZER_REVISION)
    ]
    with pytest.raises(ValueError, match="normalizer_path"):
        normalizer_source(tmp_path, monkeypatch, "org/expert", None, dim=14)
    # A relative path is a file of the checkpoint, fetched at its revision...
    path, downloads = normalizer_source(tmp_path, monkeypatch, "org/ft", "n.pt")
    assert downloads == [("org/ft", "n.pt", "v2")]
    # ...or under a local root, never the working directory.
    (tmp_path / "n.pt").touch()
    (tmp_path / "local").mkdir()
    path, downloads = normalizer_source(
        tmp_path, monkeypatch, str(tmp_path / "local"), "n.pt"
    )
    assert (path, downloads) == (tmp_path / "local" / "n.pt", [])


def test_normalizer_files_load_without_executing_pickles(tmp_path):
    scale, offset = torch.linspace(1, 2, 20), torch.linspace(-1, 1, 20)
    as_json = tmp_path / "stats.json"
    as_json.write_text(
        json.dumps({"action": {"scale": scale.tolist(), "offset": offset.tolist()}})
    )
    release = tmp_path / "normalizer.pt"
    params = torch.nn.ParameterDict(
        {
            "action": torch.nn.ParameterDict(
                {"scale": scale, "offset": offset, "input_stats": {}}
            )
        }
    )
    # LinearNormalizer.save pickles its ParameterDict.
    torch.save(params, release)
    for path in (as_json, release):
        loaded_scale, loaded_offset = load_action_normalizer(path, 20)
        torch.testing.assert_close(loaded_scale, scale)
        torch.testing.assert_close(loaded_offset, offset)

    class Payload:
        def __reduce__(self):
            return (print, ("executed",))

    hostile = tmp_path / "hostile.pt"
    torch.save({"action": Payload()}, hostile)
    with pytest.raises(pickle.UnpicklingError):
        load_action_normalizer(hostile, 20)
    with pytest.raises(ValueError, match="shape"):
        load_action_normalizer(as_json, 14)


def request(index, *, fmt="list", noise=None, enable_cuda_graph=True):
    return SimpleNamespace(
        extra={
            "vla": {
                "observation": {
                    "images": {k: np.full((4, 4, 3), index, np.uint8) for k in CAMERAS},
                    "state": np.full(20, index, np.float32),
                    "prompt": "pick",
                    "noise": noise,
                },
                "options": {
                    "output_format": fmt,
                    "return_timing": False,
                    "enable_cuda_graph": enable_cuda_graph,
                },
            }
        },
        prompt="pick",
        request_id=str(index),
        seed=index,
        num_inference_steps=5,
        metrics=None,
        is_warmup=False,
        perf_dump_path=None,
    )


class EchoPolicy:
    """Returns each row's state as its action so outputs identify their request."""

    def __init__(self):
        self.calls = []

    def make_noise(self, noise, seed):
        return torch.full((24, 20), float(seed)) if noise is None else noise

    def predict(self, observation, noise, *, num_steps, enable_cuda_graph):
        self.calls.append((observation["input_ids"].shape, noise[:, 0, 0].tolist()))
        return observation["state"][:, None].expand(-1, 24, -1).float()


def test_grouped_requests_share_a_pass_only_with_equal_prompt_length():
    lengths = {0: 6, 1: 7, 2: 6}
    policy = EchoPolicy()
    stage = RDT2ActionStage(policy, make_processor())
    batches = []
    for i, fmt in enumerate(("list", "numpy", "list")):
        req = request(i, fmt=fmt)
        VLAObservationPreprocessStage(make_processor(length=lengths[i])).forward(
            req, None
        )
        batches.append(req)
    results = stage.run_grouped_requests(batches, None)
    assert policy.calls == [((2, 6), [0.0, 2.0]), ((1, 7), [1.0])]
    for i, output in enumerate(results):
        row = output.output[0]
        assert row["request_id"] == str(i)
        assert isinstance(row["actions"], np.ndarray if i == 1 else list)
        np.testing.assert_array_equal(np.asarray(row["actions"]), np.full((24, 20), i))


def test_single_request_uses_client_noise_and_graph_option():
    model = Mock()
    model.make_noise.side_effect = lambda noise, seed: torch.as_tensor(noise)
    model.predict.return_value = torch.ones(1, 24, 20)
    processor = make_processor((torch.full((20,), 2.0), torch.full((20,), 1.0)))
    noise = np.full((24, 20), 3.0, np.float32)
    req = request(0, fmt="numpy", noise=noise, enable_cuda_graph=False)
    VLAObservationPreprocessStage(processor).forward(req, None)
    row = RDT2ActionStage(model, processor).forward(req, None).output[0]
    model.make_noise.assert_called_once_with(noise, 0)
    _, kwargs = model.predict.call_args
    assert kwargs == {"num_steps": 5, "enable_cuda_graph": False}
    np.testing.assert_array_equal(model.predict.call_args.args[1][0], noise)
    np.testing.assert_allclose(row["actions"], processor.decode(torch.ones(24, 20)))
