# SGLang render service for llm-d

This Rust service gives llm-d's Endpoint Picker (EPP) the prompt token IDs it can use for prefix-cache scoring and forwarding. Run it with the same checkpoint, served model name, template, and parser settings as the workers.

```sh
cargo run --locked --release --manifest-path rust/Cargo.toml -p sglang-llmd-render -- \
  --model-dir /models/chat --model-name chat
```

`GET /health` returns `200 ok`. To render a request, send the original chat body with the served model name. A successful response contains a single `token_ids` array.

```sh
curl -sS http://127.0.0.1:8090/v1/chat/completions/render \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Hello"}]}'
```

| CLI option | Meaning |
| --- | --- |
| `--model-dir`, `--model-name` | Required checkpoint directory or locally cached HF model ID, and exact request model name |
| `--revision` | HF cache revision. Pin it to the worker's revision. |
| `--chat-template` | Worker template override (built-in name or file) |
| `--tool-call-parser`, `--reasoning-parser` | Worker parser selections. Explicit names can affect prompt rendering. |
| `--hf-chat-template-name` | A nonblank named HF template makes the deployment decline rendering. |
| `--multimodal` | Apply the multimodal worker's text-ID reuse check. Checkpoint metadata can also enable it. |
| `--default-chat-template-kwargs` | JSON object of worker defaults, initially `{}`. Request kwargs may override defaults. |
| `--host`, `--port` | Listen address and port, default `127.0.0.1` and `8090` |
| `--max-body-bytes` | Maximum render request size, default 8 MiB |

## EPP and worker configuration

For a renderer alongside the EPP, set the token producer's base URL in the EndpointPickerConfig. The producer appends the render path. For a separate deployment, use its reachable service address.

```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: chat
      vllm:
        url: http://127.0.0.1:8090
        prefillOnly: true
        omitMMKwargs: true
```

With a worker version that supports `--accept-forwarded-prompt-token-ids`, enable the flag only behind a trusted EPP using `forward-prompt-token-ids`. Keep `trustCallerTokenIDs: false` and restrict direct worker access. Forwarded IDs in `kv_transfer_params.prompt_token_ids` determine what the model reads. Keep every routed worker's tokenizer and rendering settings aligned with this service.

For DeepSeek-V4 and V4.1, match the workers' `SGLANG_DEFAULT_THINKING`, `SGLANG_DSV4_REASONING_EFFORT`, and `SGLANG_DSV41_REASONING_EFFORT` settings.

## Render scope

The endpoint supports single-choice chats with system, user, and assistant messages containing strings or text parts. Media, tool use, caller-supplied IDs, and requests for prompt echo or non-text `response_format` receive HTTP 400. A multimodal deployment can render text-only chats when its formatter and tokenizer pass the worker's reuse check.

Checkpoints that rely on unverified custom `auto_map.AutoTokenizer` Python code are outside the supported scope.

Unsupported deployments also return 400, including automatic parser selection, worker-only chat encodings, lossy tokenizers, and unreadable checkpoint metadata. Health stays available, and startup logs give the decline reason. A different model receives 404. Oversized bodies receive 413. A decline lets the EPP forward the original chat for worker-side rendering. This service only serves health and chat rendering.
