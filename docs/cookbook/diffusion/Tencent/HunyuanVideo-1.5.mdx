---
title: HunyuanVideo-1.5
description: "Deploy HunyuanVideo-1.5 text-to-video and image-to-video with SGLang Diffusion."
metatags:
    description: "Serve HunyuanVideo-1.5 480p and 720p text-to-video and image-to-video checkpoints with native SGLang Diffusion components."
modalities: [video]
use_cases: [video-generation]
capabilities: [t2v, i2v]
highlights: ["8.3B DiT", "480p / 720p", "in-video text rendering"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#video">Video</a><a href="/cookbook/browse/by-modality?tag=t2v">T2V</a><a href="/cookbook/browse/by-modality?tag=i2v">I2V</a><span>8.3B DiT</span><span>480p / 720p</span><span>in-video text rendering</span></div>

import { Deployment } from '/src/snippets/_deployment.jsx';
import { config } from '/src/snippets/configs/tencent/hunyuanvideo-1.5.jsx';

## 1. Quick start

Use Linux with NVIDIA CUDA. This model is not yet in a released package; install
a checkout containing this implementation from the repo root:

```bash
uv pip install -e "python[diffusion]" --prerelease=allow
```

Start with the 480p checkpoint and resident weights on one H200. See the
[installation guide](/docs/sglang-diffusion/installation) for platform setup.

<Deployment config={config} />

The request returns a video job ID. Poll `GET /v1/videos/{id}` until `status` is
`completed`, then download `GET /v1/videos/{id}/content`. Pass `num_frames: 121`
explicitly: without it the HTTP API derives the length from its 4-second default
(93 frames at 24 fps), not from the model's 121-frame default.

## 2. Model capabilities

[HunyuanVideo-1.5](https://huggingface.co/tencent/HunyuanVideo-1.5) generates
5-second, 24 fps clips from a text prompt or from a first frame plus a prompt. Its
8.3B DiT reads Qwen2.5-VL-7B text features, so it follows long descriptive prompts
closely, and a ByT5 glyph encoder renders text placed in double quotes, such as a
sign reading "OPEN", legibly into the video. Image-to-video adds SigLIP features of
the first frame.

Text-to-video and image-to-video, and each resolution, are separate checkpoints;
choose the one that matches the request. The CFG-distilled checkpoints skip the
unconditional pass, halving DiT work at the same 50 steps; the step-distilled
image-to-video checkpoint also needs only 12 steps. Image-to-video outputs follow
the first frame's aspect ratio, resized to the checkpoint's resolution bucket.

| Checkpoint (`hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-…`) | Mode | Steps | Guidance | Default output |
| --- | --- | ---: | ---: | --- |
| `480p_t2v` | Text to video | 50 | 6.0 | 848 x 480, 121 frames |
| `720p_t2v` | Text to video | 50 | 6.0 | 1280 x 720, 121 frames |
| `480p_t2v_distilled` | Text to video | 50 | 1.0 | 848 x 480, 121 frames |
| `480p_i2v`, `720p_i2v` | Image to video | 50 | 6.0 | first-frame aspect, 121 frames |
| `480p_i2v_distilled`, `720p_i2v_distilled` | Image to video | 50 | 1.0 | first-frame aspect, 121 frames |
| `480p_i2v_step_distilled` | Image to video | 12 | 1.0 | first-frame aspect, 121 frames |

Every component is native: the DiT reuses HunyuanVideo's double-stream blocks,
and the VAE, Qwen2.5-VL, ByT5, and SigLIP encoders run on SGLang layers. The
checkpoint stores the DiT in FP32; it runs in BF16 with the text encoder and VAE in
FP16, matching the official inference precision.

## 3. Recipes by GPU memory

Measured on H200 with PyTorch 2.14.1, batch 1, 121 frames, model-default steps and
guidance, FlashAttention, through `sglang serve` and `/v1/videos`. End-to-end time
is a warm request including MP4 saving, excluding model loading; peak is PyTorch
peak reserved memory on the output GPU.

| GPU memory | Flags | 480p text-to-video E2E (s) | Peak reserved / allocated (GB) |
| --- | --- | ---: | ---: |
| 141 GB (H200) | none | 206.1 | 79.5 / 56.4 |
| 80 GB | none | 210.5 | 76.0 / 56.4 |
| 48 GB | `--dit-layerwise-offload true --text-encoder-cpu-offload true` | 221.7 | 40.9 / 27.1 |
| 32 GB | `--layerwise-offload-components all` | 217.2 | 30.4 / 27.3 |
| 16–24 GB | `--layerwise-offload-components all --vae-config.tile-sample-min-height 128 --vae-config.tile-sample-min-width 128 --vae-config.tile-sample-stride-height 96 --vae-config.tile-sample-stride-width 96` | 211.5 | 14.9 / 9.1 |
| 12 GB | `--layerwise-offload-components all --vae-config.use-temporal-tiling true` (approximate) | 213.8 | 8.8 / 6.4 |

Other checkpoints on one H200, same method:

| Checkpoint | E2E (s) | Peak reserved (GB) |
| --- | ---: | ---: |
| `720p_t2v` | 907.2 | 78.0 |
| `480p_t2v_distilled` | 105.9 | 79.5 |
| `480p_i2v` | 214.2 | 81.0 |
| `720p_i2v` | 900.2 | 77.8 |
| `480p_i2v_step_distilled` (12 steps) | 30.8 | 81.0 |

The 80 GB through 12 GB rows ran offline (`sglang generate`, pipeline time without
MP4 saving) on H200 with PyTorch's allocator capped at 79, 44, 31, 15, and 11 GiB;
they have not been run on those cards. Reserved memory
includes allocator cache that PyTorch frees before reporting out of memory, so
allocated memory is the closer bound. Layerwise offload streams each DiT block
from pinned host memory while the previous one computes; at 121 frames the
transfers hide behind compute. Without a cap, DiT and all-components offload
reproduce the resident video bit for bit; a tight cap can make the VAE pick
different convolution algorithms, which changes the output only at the
floating-point level. Budget about 40 GB of free host RAM for the
all-components rows.

The default decode runs each 256-pixel tile over all frames at once, which needs
about 27 GB with everything else offloaded. On GPUs with 21 GB or less, the
official pipeline switches to 128-pixel tiles with a 0.25 overlap; the 16–24 GB
row sets the same tiles. That video differs from the 256-pixel decode by
38.7 dB PSNR (SSIM 0.969), the same change the official pipeline makes on such
cards. For 12 GB, `--vae-config.use-temporal-tiling true` decodes overlapping
frame windows instead, which the reference never does: 35.4 dB PSNR (SSIM 0.959)
against the 256-pixel decode, so use it only when memory requires it.

## 4. Parallelism and memory

Two H200 GPUs, same workload and timing method as section 3:

| Checkpoint | One GPU (s) | Ulysses 2 (s) | CFG parallel (s) |
| --- | ---: | ---: | ---: |
| `480p_t2v` | 206.1 | 112.3 | 107.8 |
| `480p_i2v` | 214.2 | 117.9 | 111.3 |
| `720p_t2v` | 907.2 | 475.4 | 468.4 |
| `480p_i2v_step_distilled` | 30.8 | 18.1 | — |

- **Ulysses** (`--num-gpus 2 --ulysses-degree 2`) splits the joint video and text
  token sequence evenly across GPUs and decodes the VAE tiles in parallel. The
  output is bit-for-bit the single-GPU video. It is the only multi-GPU split for
  the distilled checkpoints, which run without CFG.
- **CFG parallel** (`--num-gpus 2 --enable-cfg-parallel`) runs the conditional and
  unconditional passes on separate GPUs and combines them with the single-GPU
  arithmetic, so it also reproduces the single-GPU video exactly. It is the faster
  choice for CFG checkpoints on two GPUs, but each GPU holds the full activations.
- **TP and Ring** run, but change reductions; their outputs drift from the
  single-GPU video over 50 steps. Prefer Ulysses or CFG parallel.
- **Offload** combines with either split; see section 3 for the flags.

Recipes for more than two GPUs (for example CFG parallel × Ulysses 2 on four GPUs)
have not been measured.

## 5. Request examples

Text to video at 480p:

```bash
curl -sS --fail-with-body http://localhost:30000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "A neon sign reading \"OPEN\" flickers above a rainy street at night", "size": "848x480", "num_frames": 121, "seed": 42}'
```

Image to video sends the first frame as `input_reference`:

```bash
curl -sS --fail-with-body http://localhost:30000/v1/videos \
  --form-string 'prompt=The cat runs toward the camera through the grass' \
  --form-string 'num_frames=121' \
  --form-string 'seed=42' \
  -F "input_reference=@first_frame.png;type=image/png"
```

Poll and save the result:

```python
import time
from pathlib import Path

import requests

base_url = "http://localhost:30000"
video_id = "<id returned by the POST>"
while True:
    job = requests.get(f"{base_url}/v1/videos/{video_id}", timeout=30).json()
    if job["status"] == "completed":
        break
    if job["status"] == "failed":
        raise RuntimeError(job.get("error") or "Video generation failed")
    time.sleep(1)
video = requests.get(f"{base_url}/v1/videos/{video_id}/content", timeout=600)
video.raise_for_status()
Path("hunyuanvideo15.mp4").write_bytes(video.content)
```

Offline generation takes the same parameters:

```bash
sglang generate \
  --model-path hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v \
  --prompt 'A neon sign reading "OPEN" flickers above a rainy street at night' \
  --seed 42 --save-output
```

Add `--image-path first_frame.png` with an image-to-video checkpoint.

## 6. Feature details

- **Glyph text**: quoted spans (`"…"` or `“…”`) go to the ByT5 glyph encoder. A
  prompt without quotes contributes no glyph tokens.
- **Attention backends**: FlashAttention is the default on Hopper and Blackwell.
  `--attention-backend torch_sdpa` also works, at lower speed.
- **Breakable CUDA graphs**: `--enable-breakable-cuda-graph` replays bitwise
  identically to eager execution. Captures are keyed on the prompt's token count,
  so a request whose prompt length was not captured runs eager; the recipes above
  keep eager execution.
- **VAE**: decoding uses the official 256-pixel spatial tiles with a 0.125
  overlap, across all frames at once (section 3 covers the smaller tiles the
  official pipeline uses on GPUs of 21 GB or less); image-to-video encodes only
  the first frame.
- **torch.compile**: `--enable-torch-compile` fails at graph capture for this
  model's DiT blocks today; serve it eagerly.
