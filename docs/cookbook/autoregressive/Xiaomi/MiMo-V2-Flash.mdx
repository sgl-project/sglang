---
title: MiMo-V2-Flash
metatags:
    description: "Deploy MiMo-V2-Flash 309B MoE model with SGLang - hybrid attention, multi-token prediction, and 256K context for efficient inference."
modalities: [text]
capabilities: [moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Introduction

XiaomiMiMo/MiMo-V2-Flash, with 309B total parameters and 15B activated parameters, is a new inference-centric model designed to maximize decoding efficiency created by XiaomiMiMo Team explicitly co-designed for real-world serving workloads, enabling flexible tradeoffs between throughput and latency on different hardware.

This model creates a new balance between long-context modeling capability and inference efficiency. Key features include:
- **Hybrid Attention Architecture**: Interleaves Sliding Window Attention (SWA) and Global Attention (GA) with a 5:1 ratio and an aggressive 128-token window. This reduces KV-cache storage by nearly 6x while maintaining long-context performance via learnable attention sink bias.
- **Multi-Token Prediction (MTP)**: Equipped with a lightweight MTP module (0.33B params/block) using dense FFNs. This triples output speed during inference and will be good to accelerates rollout in RL training.
- **Efficient Pre-Training**: Trained on 27T tokens using FP8 mixed precision and native 32k seq length. The context window supports up to 256k length.
- **Agentic Capabilities**: Post-training utilizes Multi-Teacher On-Policy Distillation (MOPD) and large-scale agentic RL, achieving superior performance on SWE-Bench and complex reasoning tasks.


## Installation

MiMo-V2-Flash is currently available in SGLang via Docker image and pip install.

### Docker

```bash Command
# Pull the docker image
docker pull lmsysorg/sglang:latest

# Launch the container
docker run -it --gpus all \
  --shm-size=32g \
  --ipc=host \
  --network=host \
  lmsysorg/sglang:latest bash
```

### Pip Installation

```bash Command
# On a machine with SGLang dependencies installed or inside a SGLang nightly container
# Start an SGLang nightly container
docker run -it --gpus all \
  --shm-size=32g \
  --ipc=host \
  --network=host \
  lmsysorg/sglang:latest bash

# If you already have SGLang installed, uninstall the current SGLang version
pip uninstall sglang -y

# Install the PyPI Package
pip install sglang==0.5.6.post2.dev8005+pr.15207.g39d5bd57a \
  --extra-index-url https://sgl-project.github.io/whl/pr/
```

### Ascend NPU

On Ascend A3 Series, SGLang is deployed with the Ascend CANN software stack. Follow the [Ascend NPU installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation) for the component version mapping (CANN, TorchNPU, Triton, SGLang NPU kernel, MemFabric) — all components must come from the same version set, do not mix versions across sets. The quick path is the prebuilt image listed in [Ascend NPU quickstart](/docs/hardware-platforms/ascend-npus/getting-started/quick_start).

The NPU recipe uses the W8A8 INT8 weights [MiMo-V2-Flash-W8A8](https://www.modelscope.cn/models/iridiumine/MiMo-V2-Flash-W8A8) (ModelScope, 311.5 GB). Download them to a directory readable from all nodes and set it as `MODEL_PATH`.

## Model Deployment

Use the configuration selector below to automatically generate the appropriate deployment command.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config } from "/src/snippets/configs/XiaomiMiMo/mimo-v2-flash.jsx";

<Deployment config={config} />

MI355X (ROCm) is validated in the selector above with `--tp-size 4`, Triton attention, and `--disable-custom-all-reduce`. `--tp-size 8` hit a QKV sharding error during validation. EAGLE speculative decoding is still WIP on MI355X.

Ascend A3 is validated in the selector above with the 2-node PD-disaggregated recipe (1 prefill node + 1 decode node + router).

### Ascend NPU deployment (A3 Series)

The `A3` option in the configuration selector emits the validated 2-node PD-disaggregated recipe: a prefill node (TP8 / DP2, NPU graph off) and a decode node (TP16, EAGLE speculative decoding), bridged by the SGLang router. Each A3 card exposes 2 dies, so `--tp-size` counts dies, not cards; the recipe fills both 8-card nodes — prefill runs TP8 with DP2 (16 dies) and decode runs TP16 (16 dies), 16 cards (32 dies) in total.

<Note>
The commands in this section were validated with the pinned `quay.io/ascend/sglang:v0.5.18-cann9.0.0-a3` image (CANN 9.0.0, Ascend A3).
</Note>

#### PD disaggregation notes

- Cross-node KV transfer uses the Ascend transfer backend (`--disaggregation-transfer-backend ascend`), which needs the `memfabric_hybrid` package on both nodes. It is part of the reference component set from the installation guide.
- `ASCEND_MF_STORE_URL` points at the prefill node and must be reachable from the decode node.
- Source the CANN environment (`set_env.sh`) in every shell that starts a server or the router.
- Send client requests to the router endpoint (default `http://<router-host>:6688`), not to the role servers.

For the full set of tuned configurations and benchmark data, see the [MiMo-V2-Flash Ascend best practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_flash).

## Testing the deployment

Once the server is running, test it with a chat completion request in another terminal:

```bash Command
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "XiaomiMiMo/MiMo-V2-Flash",
    "messages": [
      {"role": "user", "content": "Hello! What can you help me with?"}
    ],
    "temperature": 0.7,
    "max_tokens": 100
  }'
```

**Expected response:**

```json Config
{
  "id": "...",
  "object": "chat.completion",
  "model": "XiaomiMiMo/MiMo-V2-Flash",
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "Hello! I can help you with..."
    }
  }]
}
```

## Troubleshooting

**DeepGEMM Timeout Error**

Occasionally DeepGEMM timeout errors occur during first launch. Simply rerun the server command in the same container - the compiled kernels are cached and subsequent launches will be fast.

**ROCm MI355X Attention Backend**

If you see an error such as `AiterAttnBackend.forward_decode() got an unexpected keyword argument 'sinks'` on MI355X, use the `MI355X` + `Performance Optimizations` command from the selector above, which switches to Triton attention and keeps `--disable-custom-all-reduce`.
