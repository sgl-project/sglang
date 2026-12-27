---
title: "Inference Batching"
description: "Batch compatible native SGLang-Diffusion requests during serving."
tag: "preserve"
mode: wide
---
Dynamic batching is an opt-in SGLang-Diffusion serving mode that merges compatible queued requests into one native pipeline batch. It is separate from LLM continuous batching and tokenizer batching.

Use it for concurrent requests with compatible inputs and sampling settings. Keep batch size one for latency-sensitive or highly mixed traffic.

## Enable

Dynamic batching is disabled by default with `--batching-max-size 1`.

```bash Command
sglang serve \
  --model-path black-forest-labs/FLUX.1-dev \
  --port 30010 \
  --batching-mode dynamic \
  --batching-max-size 8 \
  --batching-delay-ms 5 \
  --enable-batching-metrics
```

For request formats, see the [OpenAI-Compatible API](./api/openai_api).

Use `--batching-config /path/to/batching_config.json` to load JSON rules when a model or resolution needs a lower cap than `--batching-max-size`:

```json Config
{
  "schema_version": 1,
  "rules": [
    {
      "model_contains": "Qwen-Image",
      "resolution": "1024x1024",
      "max_batch_size": 1
    }
  ]
}
```

## Per-request control

To serve interactive and offline traffic on the same endpoint, start the server
with `--batching-mode opt-in --batching-max-size 4`. Interactive clients need
no changes. Offline clients can opt in on each request:

```python
client.images.generate(
    model="black-forest-labs/FLUX.1-dev",
    prompt="A studio portrait",
    extra_body={"allow_dynamic_batching": True},
)
```

| Image/video request | `dynamic` (default) | `opt-in` |
| --- | --- | --- |
| Field omitted | Eligible to batch | Run alone |
| `allow_dynamic_batching: true` | Eligible to batch | Eligible to batch |
| `allow_dynamic_batching: false` | Run alone | Run alone |

Only compatible, eligible requests can merge. Neither mode overrides
`--batching-max-size 1` or adds batching support to a pipeline. A request that
runs alone does not wait for a batch partner once it reaches the head of the
queue; it does not get higher priority or change its number of outputs (`n`).
For the action API, set `runtime.allow_dynamic_batching`.

## Compatibility

Batching depends on the pipeline **and the request**, not just the checkpoint.
For example, a model may batch text prompts but run edits one at a time.
The following examples cover known paths, not every registered model.
For other checkpoints, check the [Diffusion Cookbook](/cookbook/diffusion/intro)
and confirm that `--enable-batching-metrics` reports multiple requests per dispatch.

### Image

| Pipeline | What can batch across requests |
| --- | --- |
| FLUX.1-dev, Z-Image-Turbo, Qwen-Image, Qwen-Image-2512, SANA 1.5 (1.6B and 4.8B) | Text-to-image. |
| FLUX.2-dev, FLUX.2-Klein-4B, [Qwen-Image 2.1](/cookbook/diffusion/Qwen-Image/Qwen-Image-2.1#batching) | Text-to-image only. Image edits run separately. |
| `Qwen/Qwen-Image-Edit` | No cross-request batching. |
| [FLUX.3](/cookbook/diffusion/FLUX/FLUX.3#8-dynamic-batching) | Compatible prompts and reference-image requests. |
| [GLM-Image](/docs/sglang-diffusion/models_with_ar) | Only the external AR server batches text-to-image requests. The DiT and VAE run separately per request. |
| [HunyuanImage-3.0](/cookbook/diffusion/Tencent/HunyuanImage3) | Compatible requests share the AR stage, not the DiT. This differs from encoding several reference images within one request. |

### Video

| Pipeline | What can batch across requests |
| --- | --- |
| Wan2.1 T2V (1.3B and 14B), Wan2.2 T2V A14B | Text-to-video. |
| FastWan2.1 T2V 1.3B, TurboWan2.1 T2V (1.3B, 14B and 14B 720P) | Text-to-video. |
| FastWan2.2 TI2V 5B Full Attn, Wan2.2 TI2V 5B, Wan2.2 I2V A14B, HunyuanVideo, FastHunyuan | Keep batch size one. |

### Action

[Pi0.5](/cookbook/diffusion/OpenPI/Pi0.5) and
[LingBot-VLA-2.0](/cookbook/diffusion/LingBot-VLA/LingBot-VLA-2.0)
can batch compatible observations from independent clients. For a single robot,
start with batch size one to avoid waiting for other clients.

## Notes

- Requests batch only when model inputs, sampling parameters, output handling, and any configured rules are compatible.
- There is no startup probing, runtime learning, OOM retry, or automatic fallback to singletons. If a merged batch fails or cannot be split, every request in that batch receives an error.
- Batch shape can change kernels, so singleton and dynamic outputs are not expected to be bit-exact.
- Use `--enable-batching-metrics` to inspect realized batches:

```text
Dynamic batch dispatch: requests=2, outputs=2/8, user_max_outputs=8, queue_wait=5.12ms, stop_reason=delay
Dynamic batch dispatch: requests=1, outputs=1/1, user_max_outputs=8, queue_wait=0.04ms, stop_reason=config_cap:1
Dynamic batch stats (last 5 dispatches): avg_requests=2.80, avg_outputs=2.80, merged_rate=60.0%, full_rate=20.0%, utilization=35.0%, wait_avg=3.21ms, wait_p95=5.12ms, top_rejects=none
```
