# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import requests

from sglang.multimodal_gen.test.server.test_server_utils import ServerManager
from sglang.multimodal_gen.test.test_utils import get_dynamic_server_port


@pytest.mark.parametrize(
    ("model_id", "cameras", "output_dim"),
    [
        pytest.param(
            "robbyant/lingbot-vla-v2-6b",
            ("camera_top", "camera_wrist_left", "camera_wrist_right"),
            55,
            id="base",
        ),
        pytest.param(
            "robbyant/lingbot-vla-v2-6b-robotwin",
            ("cam_high", "cam_left_wrist", "cam_right_wrist"),
            14,
            id="robotwin",
        ),
    ],
)
def test_lingbot_vla_v2_http(model_id, cameras, output_dim):
    """Both policies take 55-D noise and return actions in their own state space."""
    manager = ServerManager(
        model=model_id,
        port=get_dynamic_server_port(),
        extra_args="--model-type diffusion --num-gpus 1 --strict-ports",
    )
    ctx = manager.start()
    try:
        url = f"http://localhost:{ctx.port}/v1"
        models = requests.get(f"{url}/models", timeout=60)
        models.raise_for_status()
        assert model_id in [model["id"] for model in models.json()["data"]]

        rng = np.random.default_rng(0)
        response = requests.post(
            f"{url}/actions/generations",
            json={
                "model": model_id,
                "input": {
                    "task": "Stack the two blocks.",
                    "observation": {
                        "images": {
                            name: rng.integers(
                                0, 256, (64, 64, 3), dtype=np.uint8
                            ).tolist()
                            for name in cameras
                        },
                        "state": np.linspace(-0.5, 0.5, output_dim).tolist(),
                        "noise": rng.standard_normal(
                            (50, 55), dtype=np.float32
                        ).tolist(),
                    },
                },
                "parameters": {
                    "action_dim": 55,
                    "action_horizon": 50,
                    "num_inference_steps": 2,
                },
                "runtime": {"cuda_graph": False},
            },
            timeout=600,
        )
        response.raise_for_status()
        action = response.json()["data"][0]["action"]
        assert action["shape"] == [50, output_dim]
        values = np.asarray(action["values"])
        assert values.shape == (50, output_dim)
        assert np.isfinite(values).all()
    finally:
        ctx.cleanup()
