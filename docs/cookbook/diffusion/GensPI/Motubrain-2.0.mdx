---
title: Motubrain 2.0
description: Deploy GensPI Motubrain 2.0 world action policies over HTTP and OpenPI WebSockets with SGLang Diffusion.
tag: WAM
modalities: [action]
use_cases: [robotics]
highlights: ["robot policy", "HTTP + OpenPI WebSocket", "single GPU"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#action">Action</a><a href="/cookbook/browse/by-modality?tag=wam">WAM</a><span>robot policy</span><span>HTTP + OpenPI WebSocket</span><span>single GPU</span></div>

import { Deployment } from "/src/snippets/_deployment.jsx"
import { config } from "/src/snippets/configs/GensPI/motubrain2.jsx"

## 1. Quick start

Follow the [SGLang Diffusion installation guide](/docs/sglang-diffusion/installation), install `motubrain2` into the same Python environment, write `sglang.json`, and choose your checkpoint and server options below.

<Accordion title="Installation and prerequisites">

Install SGLang with the diffusion extra from source:

```bash Command
git clone https://github.com/sgl-project/sglang.git
cd sglang
pip install -e "python[diffusion]"
```

Install `motubrain2` from [`shengshu-ai/Motubrain-2.0`](https://github.com/shengshu-ai/Motubrain-2.0) into the same environment once you have repository read access (`motubrain2` is unpublished on PyPI). Include the `geometry` extra for checkpoints whose `config.json` declares `feature_layers` (all three published checkpoints), and arrange access for T5Gemma as noted on the [Distill model card](https://huggingface.co/GensPI/Motubrain2.0-Distill/tree/main).

The three BF16 checkpoints are public on Hugging Face (`config.json`, `model.safetensors`, and `sampling.json`). Robot profiles (`profile.json`), PT3 normalization stats, and standalone MXFP8 bundles are pending upload to each `GensPI` repository.

To add an optional explicit `--model-type motubrain2` CLI alias alongside default `sglang serve` auto-detection:

```bash Command
pip install -e examples/runtime/multimodal/motubrain2_backend
```

</Accordion>

Create `sglang.json` pointing at your frozen encoders and robot profile (add `"action_stats"` when normalization stats sit outside the profile directory, and `"wan_config"` / `"da3_config"` for standalone `.pth` files):

```json Config
{
  "wan": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
  "text_encoder": "/path/to/t5gemma",
  "da3": "/path/to/da3",
  "profile": "/path/to/profile.json"
}
```

<Deployment config={config} />

## 2. Model capabilities

[Motubrain 2.0](https://github.com/shengshu-ai/Motubrain-2.0) is a world action model from GensPI that jointly denoises future video latents and continuous robot actions from camera clips, proprioceptive state, and a language instruction. SGLang serves the V2A action-only path through the native `motubrain2` package with Wan 2.2 VAE, T5Gemma text encoding, and optional DA3 geometry features, returning controller-space action chunks without video decoding.

Pick `Motubrain2.0-Distill` for lower-step Astribot control (`24x25`), `Motubrain2.0-Base` for the base Astribot policy, or `Motubrain2.0-Base-AgileX-Piper` for AgileX PiPER (`24x14` on the published model card, with active wire width loaded from `profile.json`). Serving runs on a single GPU (`TP=SP=DP=1`) with monolithic execution and no multi-GPU parallelism, classifier-free guidance, `--webui`, or CUDA graphs.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "28%"}}>Component</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "72%"}}>Implementation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}>Policy DiT</td>
      <td style={{padding: "9px 12px"}}>Joint video-action transformer (<code>model.safetensors</code> BF16 or standalone <code>model-mxfp8.safetensors</code>), V2A action-only readout with no video decode.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Visual encoder (<code>wan</code>)</td>
      <td style={{padding: "9px 12px"}}>Frozen Wan 2.2 VAE (<code>Wan-AI/Wan2.2-TI2V-5B-Diffusers</code> or standalone <code>.pth</code> with <code>wan_config</code>).</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Text encoder (<code>text_encoder</code>)</td>
      <td style={{padding: "9px 12px"}}>Frozen T5Gemma (<code>text_dim</code> 3584, up to 109 tokens, LRU-cached up to 64 instructions).</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Geometry encoder (<code>da3</code>)</td>
      <td style={{padding: "9px 12px"}}>Optional frozen DA3 encoder, required when checkpoint <code>config.json</code> declares <code>feature_layers</code> (all three published checkpoints).</td>
    </tr>
  </tbody>
</table>

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "46%"}}>Model ID</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "26%"}}>Embodiment</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "28%"}}>Published action chunk</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/GensPI/Motubrain2.0-Distill/tree/main"><code>GensPI/Motubrain2.0-Distill</code></a></td>
      <td style={{padding: "9px 12px"}}>Astribot (distilled)</td>
      <td style={{padding: "9px 12px"}}><code>24 x 25</code></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/GensPI/Motubrain2.0-Base/tree/main"><code>GensPI/Motubrain2.0-Base</code></a></td>
      <td style={{padding: "9px 12px"}}>Astribot (base)</td>
      <td style={{padding: "9px 12px"}}><code>24 x 25</code></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/tree/main"><code>GensPI/Motubrain2.0-Base-AgileX-Piper</code></a></td>
      <td style={{padding: "9px 12px"}}>AgileX PiPER</td>
      <td style={{padding: "9px 12px"}}><code>24 x 14</code> (14-dim state, profile-driven)</td>
    </tr>
  </tbody>
</table>

The matching `-serving` IDs and `GensPI/motubrain2-serving` are also registered. Active camera keys, observation frame counts, state width, and action shape always load from `profile.json` and `config.json` at startup and are exposed at `GET /v1/actions/metadata`.

References: [Motubrain 2.0 repo](https://github.com/shengshu-ai/Motubrain-2.0), [Action Models](/cookbook/browse/by-modality#action), [Robotics & Physical AI](/cookbook/browse/by-use-case#robotics), and [Action generation API](/docs/sglang-diffusion/api/openai_api#action-generation-sglang-extension).

## 3. API usage

Query `GET /v1/actions/metadata` once at startup (or read the initial `action.metadata` frame on WebSocket connect), then send observations over HTTP or OpenPI WebSockets. `/v1/actions/realtime` accepts the same enveloped payload as HTTP over WebSockets, while `/openpi/policy` accepts flat OpenPI payloads and preserves per-connection RNG and RTC state.

<Tabs>
  <Tab title="HTTP (MessagePack)">

```python Example
import numpy as np
import requests
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import pack_msgpack, unpack_msgpack

BASE = "http://127.0.0.1:30000"
meta_resp = requests.get(f"{BASE}/v1/actions/metadata", timeout=30)
meta_resp.raise_for_status()
inp = meta_resp.json()["input"]
clip = np.zeros((inp["observation_frames"], 256, 256, 3), dtype=np.uint8)
obs = {"images": {c: clip for c in inp["image_keys"]}, "session_id": "episode-0", "reset": True}
if inp["state_required"]:
    obs["state"] = np.zeros(inp["state_dim"], dtype=np.float32)
if inp["camera_extrinsic_required"]:
    obs["camera_extrinsic"] = np.eye(4, dtype=np.float32)
if inp["history_frames"] is not None:
    obs["history_cameras"] = {c: np.zeros((inp["history_frames"], 256, 256, 3), dtype=np.uint8) for c in inp["image_keys"]}

body = {"input": {"task": "pick up the cup and place it on the tray", "observation": obs}, "parameters": {"seed": 42}, "runtime": {"output_format": "numpy"}}
hdrs = {"Content-Type": "application/msgpack", "Accept": "application/msgpack"}
resp = requests.post(f"{BASE}/v1/actions/generations", data=pack_msgpack(body), headers=hdrs, timeout=60)
resp.raise_for_status()
res = unpack_msgpack(resp.content)
print(res["data"][0]["action"]["values"].shape, res.get("timings"))
```

  </Tab>
  <Tab title="WebSocket (/openpi/policy)">

```python Example
import asyncio
import numpy as np
import websockets
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import pack_msgpack, unpack_msgpack

async def main():
    async with websockets.connect("ws://127.0.0.1:30000/openpi/policy", max_size=None) as ws:
        inp = unpack_msgpack(await ws.recv())["input"]
        clip = np.zeros((inp["observation_frames"], 256, 256, 3), dtype=np.uint8)
        obs = {"prompt": "pick up the cup and place it on the tray", "images": {c: clip for c in inp["image_keys"]}, "reset": True}
        if inp["state_required"]:
            obs["state"] = np.zeros(inp["state_dim"], dtype=np.float32)
        if inp["camera_extrinsic_required"]:
            obs["camera_extrinsic"] = np.eye(4, dtype=np.float32)
        if inp["history_frames"] is not None:
            obs["history_cameras"] = {c: np.zeros((inp["history_frames"], 256, 256, 3), dtype=np.uint8) for c in inp["image_keys"]}
        await ws.send(pack_msgpack(obs))
        reply = unpack_msgpack(await ws.recv())
        print(reply["actions"].shape, reply["server_timing"])

asyncio.run(main())
```

  </Tab>
</Tabs>

<AccordionGroup>
  <Accordion title="Return all four native tensors (safetensors)">

Set `parameters.return_native_outputs: true` on HTTP (or top-level `return_native_outputs: true` on `/openpi/policy`) to retrieve `video`, `action`, `decoded_action`, and `decoded_valid` from one forward pass:

```python Example
import base64
from safetensors.torch import load

archive = res["extras"]["native_outputs"]
tensors = load(base64.b64decode(archive["data"], validate=True))
decoded_action, decoded_valid = tensors["decoded_action"], tensors["decoded_valid"]
```

  </Accordion>
  <Accordion title="Action request schema">

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "30%"}}>Field</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "18%"}}>Type</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "52%"}}>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}><code>input.task</code></td>
      <td style={{padding: "9px 12px"}}>string</td>
      <td style={{padding: "9px 12px"}}>Nonempty language instruction (also <code>prompt</code> or <code>instruction</code> on <code>/openpi/policy</code>).</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>input.observation.images</code></td>
      <td style={{padding: "9px 12px"}}>object</td>
      <td style={{padding: "9px 12px"}}>Map from each key in <code>image_keys</code> (or alias) to an RGB image or clip matching <code>observation_frames</code> (uint8/float arrays, base64, or multipart).</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>input.observation.state</code></td>
      <td style={{padding: "9px 12px"}}>array</td>
      <td style={{padding: "9px 12px"}}>Proprioceptive state vector of length <code>state_dim</code>. Required when <code>state_required</code> is true unless an anchored <code>rtc</code> constraint supplies the pose.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>input.observation.camera_extrinsic</code></td>
      <td style={{padding: "9px 12px"}}>array, optional</td>
      <td style={{padding: "9px 12px"}}>Calibrated 4x4 base-from-camera matrix, required when <code>camera_extrinsic_required</code> is true.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>input.observation.history_cameras</code></td>
      <td style={{padding: "9px 12px"}}>object, optional</td>
      <td style={{padding: "9px 12px"}}>Per-camera RGB clips with <code>history_frames</code> frames when sparse history is enabled.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>input.observation.session_id</code> / <code>reset</code></td>
      <td style={{padding: "9px 12px"}}>string / bool</td>
      <td style={{padding: "9px 12px"}}>Episode ID for per-session RNG and server-side RTC state (required when <code>rtc_enabled</code> is true, LRU-bounded by <code>max_sessions</code>, default 64). Set <code>reset: true</code> to clear an active episode.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>input.observation.rtc</code></td>
      <td style={{padding: "9px 12px"}}>object, optional</td>
      <td style={{padding: "9px 12px"}}>Explicit controller-space RTC constraint with <code>future</code> (<code>[N, action_dim]</code>), nonnegative <code>delay</code>, and optional <code>anchor</code> (<code>[action_dim]</code>). Works even when <code>rtc_enabled</code> is false.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>parameters.num_inference_steps</code> / <code>seed</code></td>
      <td style={{padding: "9px 12px"}}>int, optional</td>
      <td style={{padding: "9px 12px"}}>Overrides default denoising steps from <code>sampling.json</code>. One-shot <code>seed</code> in <code>[0, 2^64 - 1]</code> preserves session RNG state.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>parameters.return_native_outputs</code></td>
      <td style={{padding: "9px 12px"}}>bool, optional</td>
      <td style={{padding: "9px 12px"}}>Attaches a base64 safetensors archive under <code>extras.native_outputs</code> with <code>video</code>, <code>action</code>, <code>decoded_action</code>, and <code>decoded_valid</code>.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>runtime.prefix_cache</code></td>
      <td style={{padding: "9px 12px"}}>bool, optional</td>
      <td style={{padding: "9px 12px"}}>Controls exact observation and text conditioning reuse per request (default <code>true</code>).</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>runtime.output_format</code> / <code>response_format</code></td>
      <td style={{padding: "9px 12px"}}>string, optional</td>
      <td style={{padding: "9px 12px"}}><code>output_format</code> defaults to <code>{"\"list\""}</code> for JSON and <code>{"\"numpy\""}</code> for MessagePack and WebSockets. HTTP <code>response_format</code> selects <code>{"\"envelope\""}</code> (default) or <code>{"\"raw\""}</code>.</td>
    </tr>
  </tbody>
</table>

  </Accordion>
</AccordionGroup>

## 4. Limitations

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "34%"}}>Feature</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "66%"}}>Support or constraint</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}>Single-GPU serving (BF16 / MXFP8)</td>
      <td style={{padding: "9px 12px"}}>Supported on 1 GPU (<code>TP=SP=DP=1</code>). BF16 is the default. Standalone MXFP8 (<code>{"--mxfp8"}</code> or <code>{"\"mxfp8\": true"}</code> in <code>sglang.json</code>, overridden by <code>{"--mxfp8 false"}</code>) requires Blackwell (B200), <code>motubrain2[mxfp8]</code>, a complete local bundle (<code>manifest.json</code>, <code>config.json</code>, <code>sampling.json</code>, <code>model-mxfp8.safetensors</code>), <code>{"materialize_dtype: \"bf16\""}</code>, and <code>compile: false</code>.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Multi-GPU, CFG parallel, disaggregation</td>
      <td style={{padding: "9px 12px"}}>Rejected at startup. Motubrain 2.0 runs monolithically on a single rank.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>torch.compile</code> and CUDA graphs</td>
      <td style={{padding: "9px 12px"}}>Generic <code>{"--enable-torch-compile"}</code> and per-request <code>runtime.cuda_graph: true</code> are rejected. Set <code>{"\"compile\": true"}</code> in <code>sglang.json</code> for BF16 compilation, or <code>{"\"deterministic\": true"}</code> for process-wide deterministic PyTorch execution.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Conditioning cache and DiT cache</td>
      <td style={{padding: "9px 12px"}}>Exact encoder and text caching default to enabled (bounded by <code>{"--conditioning-cache-max-size-mb"}</code>, <code>prefix_cache_max_entries</code> default <code>8</code>, <code>text_cache_size</code> default <code>64</code>, disabled with <code>{"--disable-conditioning-cache"}</code>). Approximate <code>dit_cache_enabled</code> defaults to <code>false</code>.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Real-Time Chunking (RTC)</td>
      <td style={{padding: "9px 12px"}}>Server-side RTC (<code>rtc_enabled: true</code>, <code>rtc_execute_prefix</code> default <code>1</code> below <code>action_horizon</code>, <code>rtc_delay</code> default <code>1</code>) requires a nonempty <code>session_id</code> on every HTTP call. Explicit per-request <code>input.observation.rtc</code> works even when <code>rtc_enabled</code> is false.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><code>{"--webui"}</code>, generic quantization, ComfyUI</td>
      <td style={{padding: "9px 12px"}}>Unsupported. Passing <code>{"--webui"}</code>, <code>{"--quantization"}</code>, <code>{"--component-precisions"}</code>, generic weight overrides, or legacy <code>video_mxfp8</code> keys fails startup.</td>
    </tr>
  </tbody>
</table>

### Silent defaults and runtime notes

- Local policy directories lacking a Diffusers `model_index.json` with `_diffusers_version` skip automatic pipeline detection. Pass `--pipeline-class-name Motubrain2Pipeline` (or select Local directory in the Server tab above).
- `POST /v1/actions/generations` accepts MessagePack, JSON, and `multipart/form-data`. `runtime.output_format` silently defaults to `"list"` for JSON and `"numpy"` for MessagePack and WebSockets. Floating-point camera clips are scaled by `255` and rounded to `uint8` only when every floating-point frame in the clip has maximum value `<= 1.0`. If any floating-point frame in the clip exceeds `1.0`, every frame in that clip is rounded and clipped directly to `[0, 255]`.
- Named HTTP sessions sit in an LRU table bounded by `max_sessions` (default `64`). Passing `parameters.seed` runs a one-shot seeded call without advancing session RNG state, while omitting it draws from the session generator (`inference_seed`, default `0`). Under `rtc_enabled: true`, omitting `session_id` raises `observation.session_id must be a nonempty string for RTC`. An absent or LRU-evicted session already starts with empty episode state (use `reset: true` to clear a live session, and note that per-request `input.observation.rtc` supplies an explicit RTC prefix without restoring evicted RNG state).
- Enabling approximate `dit_cache_enabled: true` (`dit_cache_skip_steps` default `4`, `dit_cache_skip_steps_2` default `2`, `dit_cache_damping` default `0.25`, requiring `DiTCacheConfig.for_recipe`) can shift predicted video latents and action chunks, so compare `return_native_outputs: true` against cache-off on fixed seeds before robot deployment.
- Startup pipeline config validation rejects non-`1.0` guidance with `Motubrain2 supports guidance scales of None or 1 only`, and rejects `"compile": true` or `"materialize_dtype": "fp32"` alongside `--mxfp8` with `mxfp8 requires eager execution with compile=False` or `mxfp8 requires materialize_dtype=bf16`. At request time, passing caller `noise`, `runtime.cuda_graph: true`, or a `guidance_scale` / `guidance_scale_action` value other than `1.0` returns HTTP 400 or WS 1008 (`Motubrain2 accepts a seed to generate joint video and action noise`, `Motubrain2 does not implement CUDA graphs`, or a field-specific unsupported-CFG error). Inspect active `runtime.mxfp8` and `runtime.weight_precision` at `GET /v1/actions/metadata`.

### Validation boundaries

In the initial integration PR, author-reported single-GPU NVIDIA B200 live HTTP parity replays matched native `motubrain2` inference byte for byte (regular actions and all four native outputs at seed 42) across local bundles of Distill (`24x25`), Base (`24x25`), and Base-AgileX-Piper (tested with a `24x16` robot profile) in both BF16 and standalone MXFP8 (`motubrain2[mxfp8]`), including Base-AgileX-Piper BF16 with `dit_cache_enabled` both `false` and `true`. Generated picker commands stay marked unverified pending public release of `motubrain2`, robot profiles, and PT3 stats, and H200/H100 serving, BF16 `torch.compile`, steady-state latency, and peak VRAM remain unmeasured.

## 5. Run in ComfyUI

import { ComfyUISupport } from "/src/snippets/diffusion/comfyui-support.jsx";

<ComfyUISupport model="action" />
