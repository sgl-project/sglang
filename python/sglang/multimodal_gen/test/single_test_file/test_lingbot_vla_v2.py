# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import requests
import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.test.server.test_server_utils import ServerManager
from sglang.multimodal_gen.test.test_utils import get_dynamic_server_port


def _observation(seed, cameras, state_dim):
    rng = np.random.default_rng(seed)
    return {
        "images": {
            name: rng.integers(0, 256, (64, 64, 3), dtype=np.uint8).tolist()
            for name in cameras
        },
        "state": rng.uniform(-0.5, 0.5, state_dim).tolist(),
        "noise": rng.standard_normal((50, 55), dtype=np.float32).tolist(),
    }


@pytest.mark.parametrize(
    ("variant", "tp_size"),
    [
        pytest.param("base", 1, id="base"),
        pytest.param("robotwin", 1, id="robotwin"),
        pytest.param("base", 2, id="base-tp2"),
        pytest.param("robotwin", 2, id="robotwin-tp2"),
    ],
)
def test_lingbot_vla_v2_http(variant, tp_size, monkeypatch):
    """Both the cached graph and eager path must use the latest observation."""
    if tp_size > 1 and torch.cuda.device_count() < tp_size:
        pytest.skip("requires two GPUs")
    # The action graph captures ten steps; the CI fast path would test eager twice.
    monkeypatch.delenv("SGLANG_TEST_NUM_INFERENCE_STEPS", raising=False)
    model_id = "robbyant/lingbot-vla-v2-6b"
    if variant == "robotwin":
        model_id += "-robotwin"
        cameras = ("cam_high", "cam_left_wrist", "cam_right_wrist")
        output_dim = 14
    else:
        cameras = ("camera_top", "camera_wrist_left", "camera_wrist_right")
        output_dim = 55
    manager = ServerManager(
        model=model_id,
        port=get_dynamic_server_port(),
        extra_args=f"--model-type diffusion --num-gpus {tp_size} --tp-size {tp_size} --strict-ports",
    )
    ctx = manager.start()
    try:
        url = f"http://localhost:{ctx.port}/v1"
        models = requests.get(f"{url}/models", timeout=60)
        models.raise_for_status()
        assert model_id in [model["id"] for model in models.json()["data"]]

        def predict(observation, **overrides):
            payload = {
                "model": model_id,
                "input": {"task": "Stack the two blocks.", "observation": observation},
                **overrides,
            }
            response = requests.post(
                f"{url}/actions/generations", json=payload, timeout=600
            )
            response.raise_for_status()
            result = response.json()
            # CI may force a shorter step count on every request.
            expected_steps = envs.SGLANG_TEST_NUM_INFERENCE_STEPS or 10
            assert result["usage"]["denoise_steps"] == expected_steps
            action = result["data"][0]["action"]
            assert action["shape"] == [50, output_dim]
            values = np.asarray(action["values"])
            assert values.shape == (50, output_dim)
            assert np.isfinite(values).all()
            return values

        first_observation = _observation(0, cameras, output_dim)
        first = predict(first_observation)
        second_observation = _observation(1, cameras, output_dim)
        # A new noise tensor alone could hide dropped camera/state updates.
        second_observation["noise"] = first_observation["noise"]
        image_only = predict(
            {**first_observation, "images": second_observation["images"]}
        )
        second = predict(second_observation)
        eager = predict(second_observation, runtime={"cuda_graph": False})
        assert not np.array_equal(first, image_only), "camera update was ignored"
        assert not np.array_equal(image_only, second), "state update was ignored"
        np.testing.assert_array_equal(second, eager)
        np.testing.assert_array_equal(predict(first_observation), first)
        if tp_size > 1:
            metadata = requests.get(f"{url}/actions/metadata", timeout=60)
            metadata.raise_for_status()
            available = metadata.json()["capabilities"]["cuda_graph"]
            if variant == "robotwin":
                assert available
            if available:
                log = ctx.stdout_file.read_text(encoding="utf-8", errors="replace")
                assert "Captured VLA LingBot action CUDA graph" in log
                assert "VLA LingBot action CUDA graph disabled" not in log
    finally:
        ctx.cleanup()
