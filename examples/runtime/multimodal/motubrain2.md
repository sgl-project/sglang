# Motubrain 2.0 action inference

Install the Motubrain2 inference package in the GPU server's Python environment. You will need the robot profile, policy weights and the encoders used by the checkpoint. Astribot uses the DA3 DinoV2 geometry encoder. [Motubrain runtime and assets](https://github.com/shengshu-ai/Motubrain-2.0)

Install SGLang Diffusion from the same checkout. The following commands assume that checkout is at `/opt/sglang`. Substitute the absolute paths to your checkout, model and pipeline configuration on the GPU server.

```bash
python -m pip install -e '/opt/sglang/python[diffusion]'
```

Start the policy on a compute node. Standard `sglang serve` auto-detects registered Hugging Face Motubrain 2.0 model IDs and local Diffusers directories carrying `model_index.json` with `_diffusers_version`. For local model directories without a Diffusers `model_index.json` (such as a renamed Distill folder or class-only index), pass `--pipeline-class-name Motubrain2Pipeline` so `sglang serve` selects the diffusion backend and mounts the HTTP and WebSocket action endpoints directly. To register an optional explicit `--model-type motubrain2` alias, install `/opt/sglang/examples/runtime/multimodal/motubrain2_backend` as well. For an existing robot deployment, keep the model path expected by the bridge and reuse its configured server address and port. The example uses the Astribot S1 Distill deployment.

```bash
sglang serve /opt/motubrain-s1/models/Distill \
  --pipeline-class-name Motubrain2Pipeline --num-gpus 1 \
  --pipeline-config-path /opt/motubrain-s1/config/sglang.json --warmup-mode off \
  --host 127.0.0.1 --port 30000
```

The same command accepts Base weights. The action stage runs the Motubrain observation encoder and native policy. It can reuse encoded inputs when the instruction, camera frames, robot state, camera transform and history are identical, bounded by the worker's conditioning cache switch and byte budget (`--disable-conditioning-cache` and `--conditioning-cache-max-size-mb`).

The JSON fields `wan`, `text_encoder` and `profile` identify the Wan VAE, T5Gemma encoder and robot profile. Diffusers Wan repositories such as `Wan-AI/Wan2.2-TI2V-5B-Diffusers` store their VAE config under `vae`, which SGLang resolves automatically when `wan_subfolder` is omitted. Set `wan_subfolder` explicitly to override that layout. For Astribot, also provide `da3` and, for standalone weight files, `wan_config` and `da3_config`. Keep the profile's normalization assets beside the profile, or use its native `action_stats` override. The model directory may contain the released policy weights directly or a serving bundle with a `policy` directory and profile. The checkpoint supplies the sampler, diffusion shifts and default step count.

Read model metadata at `GET /v1/actions/metadata` for the required cameras, frame counts, state width and output shape. Send `POST /v1/actions/generations` with the instruction at `input.task` and the observed cameras, state and extrinsic at `input.observation`. The `images` dictionary accepts an RGB image or ordered RGB clip per camera. MessagePack can carry uint8 arrays directly. The response contains decoded controller actions at `data[0].action.values`.

WebSocket clients use `/v1/actions/realtime` for the action envelope and `/openpi/policy` for raw observations and actions. Each named HTTP session and each WebSocket connection has its own random number generator. Omit `parameters.seed` to advance that generator from its configured starting seed (default 0). An explicit seed applies to a single request and preserves the session's generator state. Set `input.observation.reset` to restart the episode, including its generator and action prefix. Named HTTP sessions are stored in an LRU table bounded by `max_sessions` (default 64). When capacity is exceeded, the least recently used session is evicted, restarting its generator from the starting seed and dropping its stored RTC action prefix. Clients resuming an evicted HTTP session should treat it as a fresh episode or pass an explicit `rtc` constraint.

Enable realtime chunking in server configuration with `rtc_enabled`, `rtc_execute_prefix` and `rtc_delay`. HTTP clients must then send a distinct `input.observation.session_id` per episode. With RTC disabled, an HTTP request that omits the session ID starts from the configured seed each time. Set `parameters.num_inference_steps` to override the checkpoint step count.

To supply controller-space waypoints directly, send `input.observation.rtc` with `future` shaped `[N, action_dim]`, an integer `delay >= 0`, and an optional `anchor` shaped `[action_dim]`. In flat OpenPI requests use `rtc` at the top level. An explicit RTC constraint overrides the stored action prefix and also works with automatic RTC disabled. The policy uses the anchor as the controller pose and locks up to `min(delay, N, action_horizon)` future waypoints. A zero delay preserves the supplied pose while locking zero waypoints.

## Precision and determinism

The default BF16 policy loads `model.safetensors` and is the supported configuration for SGLang's pinned FlashInfer 0.7.4 environment. Pass `--mxfp8` (or `--mxfp8 true`) on the serve command or set `"mxfp8": true` in the pipeline JSON to load `model-mxfp8.safetensors` from the same bundle, or pass `--mxfp8 false` to override a JSON file setting. Standalone MXFP8 bundles must include the matching `manifest.json`, `config.json` and `sampling.json`, require `materialize_dtype: "bf16"` and `compile: false`, and require a compatible `motubrain2[mxfp8]` package together with FlashInfer 0.7.5 in an environment whose SGLang and Motubrain2 FlashInfer requirements align. The HTTP and WebSocket request formats are identical for both precisions, and `GET /v1/actions/metadata` exposes the active `runtime.mxfp8` and `runtime.weight_precision` values. Setting `deterministic: true` enables process-wide PyTorch deterministic algorithms and disables cuDNN benchmark mode across the worker process.

## Optional DiT cache

The native policy can reuse velocity predictions across denoising steps within a single request. `dit_cache_enabled` defaults to `false` (omitted or `null` maps to `false`) for all checkpoints so caching is opt-in and never enabled by a checkpoint preset.

Set `dit_cache_enabled` to `true` in the pipeline JSON to enable caching explicitly. Enabling the cache without explicit thresholds selects the native package's default thresholds. To use a single threshold, supply only `dit_cache_threshold`. Use a Motubrain2 package with `DiTCacheConfig.for_recipe` when enabling the cache. This example specifies explicit opt-in cache settings.

```json
{
  "dit_cache_enabled": true,
  "dit_cache_threshold": 0.95,
  "dit_cache_threshold_2": 0.93,
  "dit_cache_skip_steps": 4,
  "dit_cache_skip_steps_2": 2,
  "dit_cache_damping": 0.25
}
```

The primary threshold takes precedence. The two skip intervals default to 4 and 2, and the extrapolation damping defaults to 0.25. Reusing velocities can change the video and action predictions. Compare the four native outputs and timing on the same recorded observation and seed before selecting settings for a robot.

## Return all four native tensors

Set the boolean `parameters.return_native_outputs` to `true` on an HTTP request. On a flat OpenPI request, put `return_native_outputs` alongside the observation fields. The same forward pass produces `video` (packed video latents), `action` (model coordinates), `decoded_action` (controller coordinates) and `decoded_valid` (boolean validity mask). Both JSON and MessagePack expose the archive at `extras.native_outputs` along with the per-coordinate boolean mask at `extras.decoded_valid`. The safetensors header preserves shapes and dtypes.

```python
import base64
from safetensors.torch import load

archive = response["extras"]["native_outputs"]
assert archive["format"] == "safetensors" and archive["encoding"] == "base64"
outputs = load(base64.b64decode(archive["data"], validate=True))
actions = outputs["decoded_action"]
```
