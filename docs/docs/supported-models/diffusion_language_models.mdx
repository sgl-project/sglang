---
title: Diffusion language models
---
Diffusion language models have shown promise for non-autoregressive text generation with parallel decoding capabilities. Unlike auto-regressive language models, different diffusion language models require different decoding strategies.

## Example Launch Command

SGLang supports different DLLM algorithms such as `LowConfidence` and `JointThreshold`.

```bash Command
python3 -m sglang.launch_server \
  --model-path inclusionAI/LLaDA2.0-mini \ # example HF/local path
  --dllm-algorithm LowConfidence \
  --dllm-algorithm-config ./config.yaml \ # Optional. Uses the algorithm's default if not set.
  --host 0.0.0.0 \
  --port 30000
```

## First-Done-First-Out (FDFO) Scheduling

FDFO scheduling is **enabled by default**: each request leaves the batch as soon as its block is resolved, instead of advancing in lockstep where fast-converging requests must wait for slow long-tail requests before leaving the batch (head-of-line blocking). This improves throughput and is orthogonal to `--dllm-algorithm`, so it works with any dLLM algorithm. For algorithms that support synchronous scheduling, pass `--no-dllm-fdfo` to use lockstep scheduling:

```bash Command
python3 -m sglang.launch_server \
  --model-path inclusionAI/LLaDA2.0-mini \
  --dllm-algorithm LowConfidence \
  --no-dllm-fdfo \
  --host 0.0.0.0 \
  --port 30000
```

## Nemotron Labs Diffusion

You can serve [nvidia/Nemotron-Labs-Diffusion-8B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) on NVIDIA CUDA GPUs in autoregressive or block-diffusion mode.

For autoregressive generation, launch the model without a dLLM algorithm:

```bash
python3 -m sglang.launch_server \
  --model-path nvidia/Nemotron-Labs-Diffusion-8B
```

For block diffusion, select `NemotronFastDiffuser`:

```bash
python3 -m sglang.launch_server \
  --model-path nvidia/Nemotron-Labs-Diffusion-8B \
  --dllm-algorithm NemotronFastDiffuser
```

Block diffusion uses FlashInfer by default on CUDA GPUs, with BF16 weights and the default FDFO scheduler. Use `--attention-backend fa4` on Hopper or newer GPUs to select FA4. Both modes preserve the configured CUDA graph settings. Causal context encoding can use prefill graphs, while denoising uses decode graphs. It encodes committed context causally and fills each new block bidirectionally, starting with a causal next-token prediction. Block size and mask ID come from the checkpoint. The confidence threshold defaults to `0.9`, and you can set `threshold` in a YAML file passed with `--dllm-algorithm-config`.

Use greedy sampling for block diffusion:

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/Nemotron-Labs-Diffusion-8B",
    "messages": [{"role": "user", "content": "What is 15% of 240?"}],
    "temperature": 0,
    "max_tokens": 256
  }'
```

The block-diffusion implementation requires FDFO and disables prefix caching and chunked prefill. It does not support quantized loading, LoRA, pipeline/context parallelism, attention data parallelism, penalties, constrained decoding (including strict thinking), streaming sessions, logprob, prompt readout (`token_indices_to_pool` and `multi_item_delimiter_indices`), or hidden-state requests. LinearSpec is not implemented.

## Example Configuration File

Depending on the algorithm selected, the configuration parameters vary.

LowConfidence Config:

```yaml Config
# Confidence threshold for accepting predicted tokens
# - Higher values: More conservative, better quality but slower
# - Lower values: More aggressive, faster but potentially lower quality
# Range: 0.0 - 1.0
threshold: 0.95

# Default: 32, for LLaDA2MoeModelLM
block_size: 32
```

JointThreshold Config:

```yaml Config
# Decoding threshold for Mask-to-Token (M2T) phase
# - Higher values: More conservative, better quality but slower
# - Lower values: More aggressive, faster but potentially lower quality
# Range: 0.0 - 1.0
threshold: 0.5
# Decoding threshold for Token-to-Token (T2T) phase
# Range: 0.0 - 1.0
# Setting to 0.0 allows full editing (recommended for most cases).
edit_threshold: 0.0
# Max extra T2T steps after all masks are removed. Prevents infinite loops.
max_post_edit_steps: 16
# 2-gram repetition penalty (default 0).
# An empirical value of 3 is often sufficient to mitigate most repetitions.
penalty_lambda: 0
```

## Example Client Code Snippet

Just like other supported models, diffusion language models can be used via the REST API or Python client.

Python client example for making a generation request to the launched server:

```python Example
import sglang as sgl

def main():
    llm = sgl.Engine(model_path="inclusionAI/LLaDA2.0-mini",
                     dllm_algorithm="LowConfidence",
                     max_running_requests=1,
                     trust_remote_code=True)

    prompts = [
        "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role> Write a brief introduction of the great wall <|role_end|><role>ASSISTANT</role>"
    ]

    sampling_params = {
        "temperature": 0,
        "max_new_tokens": 1024,
    }

    outputs = llm.generate(prompts, sampling_params)
    print(outputs)

if __name__ == '__main__':
    main()
```

Curl example for making a generation request to the launched server:

```bash Command
curl -X POST "http://127.0.0.1:30000/generate" \
     -H "Content-Type: application/json" \
     -d '{
        "text": [
            "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role> Write the number from 1 to 128 <|role_end|><role>ASSISTANT</role>",
            "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role> Write a brief introduction of the great wall <|role_end|><role>ASSISTANT</role>"
        ],
        "stream": true,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 1024
        }
    }'
```

## Supported Models

Below the supported models are summarized in a table.

<table>
  <thead>
    <tr>
      <th>Model Family</th>
      <th>Example Model</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>LLaDA2.0 (mini, flash)</strong></td>
      <td><code>inclusionAI/LLaDA2.0-flash</code></td>
      <td>LLaDA2.0-flash is a diffusion language model featuring a 100B Mixture-of-Experts (MoE) architecture.</td>
    </tr>
    <tr>
      <td><strong>SDAR (JetLM)</strong></td>
      <td><code>JetLM/SDAR-8B-Chat</code></td>
      <td>SDAR series diffusion language model (Chat), dense architecture.</td>
    </tr>
    <tr>
      <td><strong>SDAR (JetLM)</strong></td>
      <td><code>JetLM/SDAR-30B-A3B-Chat</code></td>
      <td>SDAR series diffusion language model (Chat), MoE architecture.</td>
    </tr>
    <tr>
      <td><strong>DiffusionGemma</strong></td>
      <td><code>google/diffusiongemma-26B-A4B-it</code></td>
      <td>Uniform-state (renoising) block-diffusion multimodal (text + image) MoE, 25.2B total / 3.8B active, served with the <code>Gemma4Renoise</code> sampler.</td>
    </tr>
    <tr>
      <td><strong>Nemotron Labs Diffusion</strong></td>
      <td><code>nvidia/Nemotron-Labs-Diffusion-8B</code></td>
      <td>Autoregressive generation or block diffusion with <code>NemotronFastDiffuser</code>.</td>
    </tr>
  </tbody>
</table>
