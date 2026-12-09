# Serve RDT2-FM

SGLang serves the RDT2-FM action expert and the first 14 decoder layers of its RDT2-VQ backbone in process on a single CUDA GPU. The default precision is BF16, as in the official inferencer; pass `--dit-precision fp32` for FP32.

Install SGLang with the diffusion extra from the root of this checkout.

```bash
python -m pip install -e 'python[diffusion]'
sglang serve robotics-diffusion-transformer/RDT2-FM --num-gpus 1 --port 30000
```

`--model-path` names the expert. On first start the server downloads the RDT2-VQ backbone shards it needs, the `Qwen/Qwen2.5-VL-7B-Instruct` processor files, and the UMI action normalizer, each at a pinned revision. On an RTX PRO 6000 Blackwell, the resident weights occupy 9.0 GiB in BF16 and 17.9 GiB in FP32.

| Input | Shape | Notes |
| --- | --- | --- |
| `images.left_stereo`, `images.right_stereo` | `384 × 384 × 3`, `uint8` | Concatenated left to right; other sizes are rejected |
| `state` | `20` | Unnormalized; the official deployment sends zeros |
| `noise` (optional) | `24 × 20` | Initial flow-matching sample for fixed-noise comparisons |

The response holds a `24 × 20` chunk of UMI relative end-effector actions, right arm first: position (m), 6D rotation, and gripper width (m) for each arm.

```python
import numpy as np
import requests

url = "http://127.0.0.1:30000/v1/actions"
metadata = requests.get(f"{url}/metadata", timeout=10).json()
inputs = metadata["input"]
height, width = inputs["image_size"]
frame = np.zeros((height, width, 3), dtype=np.uint8).tolist()
payload = {
    "input": {
        "task": "Pick up the apple.",
        "observation": {
            "images": {name: frame for name in inputs["image_keys"]},
            "state": [0.0] * inputs["state_dim"],
        },
    },
    "parameters": {"seed": 42},
}
response = requests.post(f"{url}/generations", json=payload, timeout=180)
response.raise_for_status()
action = response.json()["data"][0]["action"]
assert action["shape"] == [24, metadata["output"]["action_dim"]]
```

OpenPI clients connect to `/openpi/policy` with `observation.images.left_stereo`, `observation.images.right_stereo`, `observation.state`, and `prompt`. `WS /v1/actions/realtime` accepts the HTTP request body as MessagePack.
