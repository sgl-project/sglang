---
title: Vidu S3
description: Generate offline Avatar and Editing videos with the Vidu S3 backbone and high-resolution refiner.
tag: NEW
modalities: [video, audio]
use_cases: [video-generation]
capabilities: [avatar, video-editing, moe]
highlights: ["24 fps"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#video">Video</a><a href="/cookbook/browse/by-modality#audio">Audio</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=avatar">Avatar</a><a href="/cookbook/browse/by-modality?tag=video-editing">Video Editing</a><span>24 fps</span></div>

import { Deployment } from '/src/snippets/_deployment.jsx';
import { config } from '/src/snippets/configs/GensPI/vidu-s3.jsx';

## 1. Quick start

Install the [diffusion dependencies](/docs/sglang-diffusion/installation) and set `ASSETS` to the directory that holds the request media on the server. Use an authorized local snapshot, or sign in to Hugging Face with access to Vidu S3 and Google T5Gemma. The builder shows a server command and a matching request; to write an MP4 directly, use the [offline commands](#3-generate-offline).

```bash Install and select the example assets
uv pip install -e "python[diffusion]" --prerelease=allow
export ASSETS="$PWD/vidu-example"
# For a local checkpoint, set MODEL_PATH to its root directory.
# export MODEL_PATH=/path/to/Vidu-S3
```

<Accordion title="Create example media with FFmpeg">

```bash
mkdir -p "$ASSETS"
ffmpeg -v error -f lavfi -i 'testsrc2=size=128x192:rate=24:duration=2' \
  -f lavfi -i 'aevalsrc=0.2*sin(2*PI*(220*t+110*t*t))|0.2*sin(2*PI*(660*t-80*t*t)):s=48000:d=2' \
  -map 0:v "$ASSETS/editing_example_source.mp4" \
  -map 0:v -frames:v 1 "$ASSETS/editing_example_ref_img.png" \
  -map 0:v -vf scale=90:160 -frames:v 1 "$ASSETS/avatar_example_image.png" \
  -map 1:a "$ASSETS/avatar_example_audio.wav"
ffmpeg -v error -i "$ASSETS/editing_example_ref_img.png" -vf hflip -frames:v 1 "$ASSETS/editing_example_background.png"
echo 'Change the colors of the moving shapes.' > "$ASSETS/editing_example_prompt.txt"
echo '[[0, 2, "The subject speaks and moves."]]' > "$ASSETS/avatar_example_prompt.json"
```

</Accordion>

<Deployment config={config} />

<Accordion title="Download the completed video">

Copy the `id` from the request response and paste it at the prompt. If the server uses a different address, set `SGLANG_BASE_URL` to its origin. The script saves the MP4 in the current directory.

```bash
(
  set -eu
  read -r -p 'Video job id: ' video_id
  origin="${SGLANG_BASE_URL:-http://127.0.0.1:30000}"
  base="${origin%/}/v1/videos/$video_id"
  while true; do
    job=$(curl -fsS "$base")
    case "$(jq -er '.status' <<< "$job")" in
      completed) break ;;
      queued|in_progress) sleep 1 ;;
      *) jq '{status, error}' <<< "$job" >&2; exit 1 ;;
    esac
  done
  curl -fS "$base/content" -o "$video_id.mp4"
)
```

</Accordion>

## 2. Model capabilities

Avatar animates a portrait from a driving soundtrack and a caption, which can change over time. The MP4 includes the input audio.

Editing transforms a source video according to a prompt and up to two ordered reference images; without references it uses the first frame of the source. Both generate low-resolution latents chunk by chunk, refine them at twice the resolution, and export 24 fps video with a visible AI-generated mark.

| Variant | Backbone | GPUs |
| --- | --- | --- |
| `editing-mini`, `avatar-mini` | INT8 | 1, 2 or 4 |
| `editing-pro`, `avatar-pro` | W4A8 mixture of experts | 1, 2 or 4 (Editing Pro needs about 85 GB, Avatar Pro about 100 GB in total) |

The Vidu S3 Community Model License Agreement governs the backbone and refiner weights, including when you use them through SGLang. Review the license in the [Vidu S3 model card](https://huggingface.co/GensPI/Vidu-S3) before using them.

## 3. Generate offline

<Tabs>
  <Tab title="Editing">
```bash Editing Mini on one GPU
sglang generate --model-path "${MODEL_PATH:-GensPI/Vidu-S3}" \
  --model-variant editing-mini \
  --video-path "$ASSETS/editing_example_source.mp4" \
  --image-path "$ASSETS/editing_example_ref_img.png" \
  --prompt "$(cat "$ASSETS/editing_example_prompt.txt")" \
  --num-frames 48 --seed 42 --output-file-path editing.mp4
```

To edit with just a prompt and the source video, omit `--image-path`.
  </Tab>
  <Tab title="Avatar">
```bash Avatar Mini on one GPU
sglang generate --model-path "${MODEL_PATH:-GensPI/Vidu-S3}" \
  --model-variant avatar-mini \
  --image-path "$ASSETS/avatar_example_image.png" \
  --audio-path "$ASSETS/avatar_example_audio.wav" \
  --prompt "$(cat "$ASSETS/avatar_example_prompt.json")" \
  --num-frames 49 --seed 42 --output-file-path avatar.mp4
```
  </Tab>
</Tabs>

For Pro, select `editing-pro` or `avatar-pro` and add `--num-gpus 4` (or 1 or 2 when the GPUs hold its weights). On B300, the default quality uses FlashAttention 4 for the backbone and refiner. Leave the attention backend unset to allow `quality="exact"` requests to use the original PyTorch SDPA path. To force FA4 at every quality, pass `--attention-backend fa4`. On H200, use `--attention-backend fa` (FlashAttention 3).

- **Model path.** Use the root directory containing `model_index.json`; the variant selects the backbone and matching refiner. A fully offline snapshot also needs `local/text_encoder/`, `local/video_vae/Wan2.2_VAE.pth` and, for Avatar, `local/wav2vec/`, following the [model instructions](https://huggingface.co/GensPI/Vidu-S3).
- **Avatar length.** Without `--num-frames`, Avatar renders the whole driving audio in half-second steps (at least one second); two seconds of audio give 49 frames, including the portrait.
- **Editing length.** Editing reads the source at 24 fps. Omit `--num-frames` to edit the full clip, or set a frame count up to its length.
- **Editing prompts.** Write the prompt in the six-section format of the official [Editing prompt-writing guide](https://github.com/shengshu-ai/Vidu-S3/blob/main/.agents/skills/s3-editing-prompt-writing/SKILL.md), labeling the source `<Video1>` and the references `<Image1>`, `<Image2>` in order. A one-sentence instruction can return the source almost unchanged.
- **Avatar timelines.** Pass `[[start, end, caption], ...]` as the prompt. The active caption is chosen every half second; a segment includes its start and excludes its end:

```json
[[0, 1, "Look at the camera."], [1, 2, "Wave at the camera."]]
```

- **Avatar references.** Pass up to three identity images with `--reference-images`, or switch them over time with `--reference-timeline` (`[{"start": 0, "images": ["a.png"]}, {"start": 4, "images": ["a.png", "b.png"]}]`, inline or as a file). `--i0-renoise-t` (0 to 1) renoises the portrait key/value once the rolling window fills; it is off by default.

Leave `--enable-frame-interpolation` and `--enable-upscaling` off; each variant includes its own refiner.

### Quality and speed options

- **Quality levels.** Requests take `"quality": "exact"` (bit-identical to the reference implementation), `"lossless"` (default; fused kernels with reordered rounding) or `"high"` (additionally runs the refiner attention with SageAttention2 on SM120 when the `sageattention` package is installed).
- **CUDA graphs.** Editing Mini accepts `--enable-breakable-cuda-graph`, which replays each backbone step once the rolling KV window is full. Outputs are unchanged.
- **BF16 weights on H200.** For the lowest Mini latency, add `--component-precisions.transformer bf16 --component-precisions.transformer_2 bf16`. This dequantizes the INT8 weights at load time and uses about 11–20 GB more memory per GPU; outputs differ slightly from the INT8 path.
- **RTX 5090.** One RTX 5090 (32 GB) runs Editing Mini with `--text-encoder-cpu-offload true`. On four RTX 5090 GPUs, Pro needs `--dit-cpu-offload true`.

### Performance

Warm HTTP latency at the default quality, including MP4 download:

| Variant | GPUs | Input | Latency |
| --- | --- | --- | ---: |
| Editing Mini | 1 × RTX PRO 6000 | 832×1248, 48 frames | 5.57 s |
| Editing Mini | 1 × B300 | 832×1248, 48 frames | 3.71 s |
| Editing Mini | 4 × H200 | 30 s source | 29.0 s |
| Avatar Mini | 1 × RTX PRO 6000 | 768×1376, 49 frames | 5.26 s |
| Avatar Mini | 1 × B300 | 768×1376, 49 frames | 3.23 s |
| Avatar Mini | 4 × H200 | 10 s | 7.1 s |
| Editing Pro | 4 × B300 | 832×1248, 48 frames | 3.68 s |
| Editing Pro | 4 × H200 | 30 s source | 47.5 s |
| Avatar Pro | 4 × B300 | 768×1376, 49 frames | 2.63 s |
| Avatar Pro | 4 × H200 | 10 s | 10.4 s |

The B300 rows use FA4 and report the median of three warm requests per variant at seed 42. RTX PRO 6000 used PyTorch SDPA and H200 used FlashAttention 3. On B300, switching the same server back to `exact` reproduced the SDPA reference MP4 for all four examples.

## 4. Stream Avatar in real time

An Avatar server also streams over `ws://HOST:PORT/v1/realtime_video/generate`. Messages are msgpack maps. The first message starts the session with the portrait and caption; the client then sends driving speech as 24 kHz mono little-endian int16 PCM. Every 0.5 s of audio becomes one chunk of 12 frames, and the first chunk adds the portrait frame. A `prompt` event replaces the caption from the next chunk, and `end` renders any partial audio and closes the session. Frames return as `frame_batch` messages; the client plays its own audio against them.

```python Stream Avatar Mini
import asyncio, msgspec, websockets

async def stream(portrait: bytes, caption: str, pcm: bytes):
    async with websockets.connect("ws://127.0.0.1:30000/v1/realtime_video/generate",
                                  max_size=1 << 30) as ws:
        await ws.send(msgspec.msgpack.encode({"type": "init", "prompt": caption,
                                              "first_frame": portrait, "seed": 42,
                                              "realtime_output_format": "raw"}))
        for i in range(0, len(pcm), 24000):  # 0.5 s per message
            await ws.send(msgspec.msgpack.encode({"type": "event", "kind": "audio",
                                                  "payload": {"pcm": pcm[i:i + 24000]}}))
        await ws.send(msgspec.msgpack.encode({"type": "event", "kind": "end"}))
        async for message in ws:
            ...  # frame_batch headers and RGB payloads, one chunk at a time
```

Add `--async-output-save` to the serve command for streaming, so frames are sent on a background thread while the next chunk runs. On four H200s with FlashAttention 3, Avatar Mini produced 2.65 chunks per second (real time needs 2.0), and with speech sent at its own pace each chunk arrived about 0.5 s after its audio. Avatar Pro produced 1.85 chunks per second. Streaming follows the reference live engine, which sees only the previous 0.5 s of speech per chunk, so its frames differ from an offline request on the same inputs.

## 5. Run in ComfyUI

Install the `ComfyUI_SGLDiffusion` custom nodes from the same SGLang checkout as the server and start the server with the variant you want. In ComfyUI, open `vidu_s3_avatar.json` or `vidu_s3_editing.json` from the plugin's `workflows/` directory and set **SGLDiffusion Server Model → base_url** to the server address (for example, `http://127.0.0.1:30000/v1`). Avatar takes a portrait (**Load Image**) and a soundtrack (**Load Audio**); Editing takes a source video (**Load Video**) and up to two ordered reference images. Click **Run**; the video appears under `ComfyUI/output/video/`.
