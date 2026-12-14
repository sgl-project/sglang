# Serve LingBot-VLA-2.0

SGLang serves the original Robbyant checkpoints on one GPU or with tensor parallelism across multiple GPUs. The default model precision is BF16. Select FP32 to compare with the official RoboTwin release validation.

Install SGLang with the diffusion extra from the root of this checkout.

```bash
python -m pip install -e 'python[diffusion]'
sglang serve robbyant/lingbot-vla-v2-6b-robotwin --num-gpus 1 --port 30000
```

For the Base checkpoint, use `sglang serve robbyant/lingbot-vla-v2-6b --num-gpus 1`. Either command accepts `--dit-precision fp32`. On one GPU, the resident inference parameters occupy 11.65 GiB in BF16 or 23.30 GiB in FP32. GPU activations, KV tensors and CUDA workspaces use additional memory.

For tensor parallelism on two GPUs, start the server with the following command. To use four GPUs, set both GPU counts to `4`. The HTTP and WebSocket clients use the same request format for all three configurations.

```bash
sglang serve robbyant/lingbot-vla-v2-6b-robotwin --num-gpus 2 --tp-size 2 --port 30000
```

For comparisons with the original release, the SM90 FP32 runs used `--dit-precision fp32 --allow-cudnn-tf32 false` and FlashAttention 2.8.3 built for the installed PyTorch and CUDA versions. The release uses BF16 for its CUDA vision attention in both modes. The native pipeline uses `flash_attn_varlen_func` when available, with PyTorch Flash SDPA as a fallback. In FP32 mode the loader reproduces the release's initial BF16 rounding of language-backbone weights, action attention weights and the final action normalization weight.

Transformers fetches the Qwen3-VL-4B-Instruct configuration, tokenizer, chat template, and processor settings on demand. All model weights come from the LingBot checkpoint. Base stores its index and six weight shards at the root. RoboTwin stores its training recipe at the root and the corresponding weights under `checkpoints/global_step_50000/hf_ckpt/`. You can also pass that nested directory with its original parent layout.

| Model | RGB camera names | State | Returned action chunk |
| --- | --- | --- | --- |
| RoboTwin | `cam_high`, `cam_left_wrist`, `cam_right_wrist` (all three) | 14 positions in RoboTwin units | 50 × 14, in RoboTwin units |
| Base | `camera_top`, `camera_wrist_left`, `camera_wrist_right` (at least one) | 55 normalized canonical coordinates | 50 × 55, normalized canonical actions |

Read the model's contract from `GET /v1/actions/metadata`. The following smoke request uses synthetic frames and state. For robot or simulation inference, substitute the actual RGB frames, state, and task instruction.

```python
import numpy as np
import requests

url = "http://127.0.0.1:30000/v1/actions"
metadata = requests.get(f"{url}/metadata", timeout=10).json()
inputs = metadata["input"]
frame = np.zeros((64, 64, 3), dtype=np.uint8).tolist()
payload = {
    "input": {
        "task": "Stack the two blocks.",
        "observation": {
            "images": {name: frame for name in inputs["image_keys"]},
            "state": [0.0] * inputs["state_dim"],
        },
    },
    "parameters": {"num_inference_steps": 10, "seed": 42},
}
response = requests.post(f"{url}/generations", json=payload, timeout=180)
response.raise_for_status()
action = response.json()["data"][0]["action"]
assert action["shape"] == [50, metadata["output"]["action_dim"]]
```

For fixed-noise comparisons, pass a 50 × 55 float tensor in `input.observation.noise` for either checkpoint. Both policies return FP32 action values on the wire. Standard OpenPI clients connect to `/openpi/policy`. The RoboTwin checkpoint also accepts the official simulation client's NumPy MessagePack protocol at `/`, including episode reset, `observation.images.*`, `observation.state`, `task`, and the `action` / `server_timing` response.

For offline inference, stop the server first if it uses the same GPU. Pass the same observation (including noise when comparing) directly to the generator:

```python
from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator

generator = DiffGenerator.from_pretrained(
    model_path="robbyant/lingbot-vla-v2-6b-robotwin", num_gpus=1, dit_precision="fp32"
)
try:
    request = payload["input"]
    actions = generator.generate_action({
        **request["observation"], "prompt": request["task"], "seed": 42,
        "num_inference_steps": 10,
    })["actions"]
finally:
    generator.shutdown()
```
