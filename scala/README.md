# SCALA

SCALA streams inference context state between host memory and reusable GPU
layer buffers within SGLang. This reduces the GPU memory needed for context
state at the cost of pinned host memory and transfers on each forward pass.
Model weights remain on the GPU. SCALA is off by default.

**For developers:** See the [engineering guide](../python/sglang/srt/scala/AGENTS.md)
for architecture, implementation details, performance tuning and testing.

## Serving

Use an NVIDIA CUDA environment with a CUDA compiler for the JIT transfer
kernels and sufficient host memory for all streamed layers. For example,
with a local dense Qwen3 checkpoint on one GPU:

```sh
python -m sglang.launch_server --model-path "$MODEL_PATH" \
  --enable-scala --page-size 64 --chunked-prefill-size 4096 \
  --max-running-requests 4 --cuda-graph-backend-prefill breakable \
  --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 3 4 \
  --disable-cuda-graph-padding
```

Capture every decode batch size through the concurrency limit. Increasing
`--max-total-tokens` increases host storage and may increase GPU layer buffer
sizes. SCALA requires paged KV, a single pipeline stage and no speculative
decoding. Use TP1 for dense Qwen3 and [Qwen3.8-27B](QWEN38.md).
Hybrid prefix caching requires `--mamba-radix-cache-strategy extra_buffer`.
Kimi Linear 48B and Kimi K3 can also keep [selected layers](RESIDENT_LAYERS.md)
in HBM. For split prefill and decode, see [NIXL serving](PD_DISAGGREGATION.md).

See [attribution and dependencies](THIRD_PARTY_NOTICES.md) for license details.

## License

SCALA's contributions to SGLang use the repository's existing
[Apache License, Version 2.0](../LICENSE). Existing SGLang and third-party
copyright and license notices remain applicable. This does not license model
weights, datasets, separately installed libraries, or container base images.

## External Materials

SGLang can retrieve model and tokenizer files and model-provided code.
These materials are not included in the SCALA source contribution.

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.**
