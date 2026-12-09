# SPDX-License-Identifier: Apache-2.0

import numpy as np
import requests
import torch

from sglang.multimodal_gen.test.server.test_server_utils import ServerManager
from sglang.multimodal_gen.test.test_utils import get_dynamic_server_port

MODEL_ID = "robotics-diffusion-transformer/RDT2-FM"
CAMERAS = ("left_stereo", "right_stereo")


# Official RDT2 inferencer (thu-ml/RDT2 0797b4c, BF16, eager, SDPA), rows 0 and
# 23 of the chunk for _reference_observation(), from
# test/manual/multimodal_gen/check_rdt2_reference.py record.
REFERENCE_ROWS = {
    0: [-0.0005, -0.0022, -0.0029, 1.0, 0.001, 0.0, -0.001, 1.0, 0.0088, 0.0506,
        -0.0002, -0.0006, 0.0019, 0.9961, -0.0059, 0.0024, 0.0029, 1.0, -0.0039,
        0.0773],
    23: [-0.0029, 0.0039, -0.0016, 1.0, 0.0244, -0.043, -0.0222, 1.0, 0.0537,
         0.0547, -0.0082, -0.001, -0.0042, 0.9961, -0.0317, -0.0278, 0.0371,
         0.9961, 0.0117, 0.0832],
}  # fmt: skip
# SGLang BF16 was within 0.0041 of these on an RTX PRO 6000; allow GPU variation.
REFERENCE_ATOL = 0.02


def _reference_observation():
    frames = np.random.default_rng(0).integers(0, 255, (2, 384, 384, 3), np.uint8)
    noise = torch.randn((24, 20), generator=torch.Generator().manual_seed(1000))
    return {
        "images": dict(zip(CAMERAS, (frame.tolist() for frame in frames))),
        "state": [0.0] * 20,
        "noise": noise.tolist(),
    }


def _observation(seed):
    rng = np.random.default_rng(seed)
    return {
        "images": {
            name: rng.integers(0, 256, (384, 384, 3), dtype=np.uint8).tolist()
            for name in CAMERAS
        },
        "state": rng.uniform(-0.5, 0.5, 20).tolist(),
        "noise": rng.standard_normal((24, 20), dtype=np.float32).tolist(),
    }


def test_rdt2_http():
    """Both the cached graph and eager path must use the latest observation."""
    manager = ServerManager(
        model=MODEL_ID,
        port=get_dynamic_server_port(),
        extra_args="--model-type diffusion --num-gpus 1 --strict-ports",
    )
    ctx = manager.start()
    try:
        url = f"http://localhost:{ctx.port}/v1"
        models = requests.get(f"{url}/models", timeout=60)
        models.raise_for_status()
        assert MODEL_ID in [model["id"] for model in models.json()["data"]]
        metadata = requests.get(f"{url}/actions/metadata", timeout=60).json()
        assert metadata["input"]["image_keys"] == list(CAMERAS)
        assert metadata["output"]["normalized"] is False

        def predict(observation, **overrides):
            payload = {
                "model": MODEL_ID,
                "input": {"task": "Pick up the apple.", "observation": observation},
                **overrides,
            }
            response = requests.post(
                f"{url}/actions/generations", json=payload, timeout=600
            )
            response.raise_for_status()
            result = response.json()
            assert result["usage"]["denoise_steps"] == 5
            action = result["data"][0]["action"]
            assert action["shape"] == [24, 20]
            values = np.asarray(action["values"])
            assert np.isfinite(values).all()
            return values

        reference = predict(_reference_observation())
        for row, values in REFERENCE_ROWS.items():
            np.testing.assert_allclose(
                reference[row], values, rtol=0, atol=REFERENCE_ATOL
            )

        first_observation = _observation(0)
        first = predict(first_observation)
        second_observation = _observation(1)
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
        # The UMI normalizer maps the gripper's [-1, 1] to [0, 0.088] m widths.
        assert (first[:, [9, 19]] > -0.02).all() and (first[:, [9, 19]] < 0.11).all()
    finally:
        ctx.cleanup()
