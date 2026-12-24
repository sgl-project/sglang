---
title: "CLI Guide"
description: "Launch a model with its Cookbook command by running sglang serve with only the model name."
---

One command starts a server for a model, with the flags its [Cookbook](/cookbook/intro) page recommends for your GPUs:

```bash
sglang serve MODEL_PATH
```

Serving a model well takes a long command. The memory settings, the parsers, and the speculative decoding settings all depend on the model and on your GPUs. Without the CLI Guide, you find the model's Cookbook page, select your hardware, and copy the command. The CLI Guide detects your GPUs and does this for you.

## Start a server

Install SGLang first (see [Installation](/docs/get-started/install)). Then run `sglang serve` with a Hugging Face model ID and no other arguments.

For example, on a host with one NVIDIA GB300 GPU:

```bash
sglang serve RadixArk/DaisyRose-27B
```

The Guide prints the Cookbook command for this model on this GPU and waits:

```text
Mode: low-latency (default; available: low-latency, high-throughput)
Cookbook recipe: https://docs.sglang.io/cookbook/autoregressive/RadixArk/DaisyRose-27B#hw=gb300&variant=default&quant=bf16&nodes=single&spec=dspark&tier=low-latency&ssmDtype=float32
sglang serve \
  --trust-remote-code \
  --model-path RadixArk/DaisyRose-27B \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 2048 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --host 0.0.0.0 \
  --port 30000 \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark \
  --speculative-draft-attention-backend flashinfer \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-ssm-dtype float32
Change a flag ("--port 8000"), remove one ("!--port"), edit the whole command in your editor ("e"), or press Enter to launch:
```

The output has four parts:

- `Mode` is the Cookbook mode of the command. The Guide uses the default one.
- `Cookbook recipe` links to the Cookbook page with your hardware selected, so you can see where the command comes from.
- The command is what the server starts with.
- The last line is a prompt. The Guide waits for you here.

Press Enter, and the server starts with the printed command. When it logs `The server is fired up and ready to roll!`, it serves the OpenAI-compatible API on the printed port. See [Sending a request](/docs/basic_usage/send_request).

To quit without launching, press `Ctrl+C` at the prompt.

## Change flags

The printed command is a starting point. Before you press Enter, you can change it in two ways:

- **At the prompt.** Type a flag with its new value, and the Guide sets it, or adds it when the command does not have it. Type `!` before a flag to remove it. Any server argument works, and you can put several changes on one line. For example, `--port 8000 --max-running-requests 32 !--host` changes the port, adds `--max-running-requests`, and removes `--host`.
- **In your editor.** Type `e` to open the whole command in your editor (`$EDITOR`). Save and quit to return to the prompt.

After each change, the Guide prints the updated command and asks again. Press Enter when the command is what you want.

## Preview the command

Add `--dry-run` to print the command without starting a server:

```bash
sglang serve RadixArk/DaisyRose-27B --dry-run
```

On the same host, this prints the command and exits:

```text
Mode: low-latency (default; available: low-latency, high-throughput)
Cookbook recipe: https://docs.sglang.io/cookbook/autoregressive/RadixArk/DaisyRose-27B#hw=gb300&variant=default&quant=bf16&nodes=single&spec=dspark&tier=low-latency&ssmDtype=float32
sglang serve \
  --trust-remote-code \
  --model-path RadixArk/DaisyRose-27B \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 2048 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --host 0.0.0.0 \
  --port 30000 \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark \
  --speculative-draft-attention-backend flashinfer \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-ssm-dtype float32
```

## When the Cookbook has no command

If the Cookbook has no command for the model, or none for your GPU model and count, the Guide says so, lists the GPU setups that do have a command, and starts the server with the default flags.

The Cookbook commands ship inside the SGLang package. A model added to the Cookbook after your version was released needs a newer SGLang.
