# SPDX-License-Identifier: Apache-2.0
"""Exercise FineART-VLA on synthetic inputs without connecting to a robot."""

import argparse
import base64
import io

import numpy as np
import requests
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    args = parser.parse_args()
    root = args.base_url.rstrip("/") + "/v1/actions/"
    response = requests.get(root + "metadata", timeout=10)
    response.raise_for_status()
    meta = response.json()
    rng = np.random.default_rng(123)
    images = {}
    for name in meta["input"]["image_keys"]:
        buf = io.BytesIO()
        pixels = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(buf, "PNG")
        images[name] = {"b64_json": base64.b64encode(buf.getvalue()).decode()}
    output = meta["output"]
    horizon = output["action_horizon"]
    noise = rng.standard_normal((horizon, output["padded_action_dim"])).tolist()

    def request(task, mode):
        obs = {"images": images, "subtask_mode": mode, "noise": noise}
        if mode != "joint":
            obs["state"] = [0.0] * meta["input"]["state_dim"]
        result = requests.post(
            root + "generations",
            json={"input": {"task": task, "observation": obs}},
            timeout=120,
        )
        result.raise_for_status()
        body = result.json()
        actions = np.asarray(body["data"][0]["action"]["values"])
        assert actions.shape == (horizon, output["action_dim"])
        assert np.isfinite(actions).all()
        assert body["cache"]["joint_prefix"] == (mode == "joint")
        print(mode, actions.shape, body.get("extras"), body["timings"])
        return actions, body.get("extras", {})

    task = "Put the cup on the tray."
    predicted, extras = request(task, "predict")
    replay, _ = request(extras["subtask"], "action")
    np.testing.assert_allclose(predicted, replay, atol=1e-5, rtol=1e-5)
    _, joint = request(task, "joint")
    assert joint["subtask_tokens"] == extras["subtask_tokens"]


if __name__ == "__main__":
    main()
