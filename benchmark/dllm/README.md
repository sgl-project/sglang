# dLLM serving measurements

## FDFO overlap

First-done-first-out (FDFO) decoding returns to the scheduler after each denoising step. As in [AR decoding](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/), the CPU can queue N+1 before reading result N. Here the GPU carries a whole block of tokens and any per-block algorithm state.

1. **Choose requests.** In `[A, B]`, A might finish. B has a mutable mask in its input to N. Even if N fills it, another forward must write KV for the new token. The CPU can queue `[B, C]` while A waits.
2. **Assemble the next inputs.** B moves from the second row to the first. [`DllmBlock`](../../python/sglang/srt/dllm/overlap.py) keeps B’s tokens and state with its request. The forward stream runs N’s update before gathering B and initializing C in fresh buffers. The copy stream can still read N’s buffers.
3. **Process N in its original order.** The [CPU result handler](../../python/sglang/srt/dllm/mixin/scheduler.py) waits for `copy_done` and checks each block’s identity. It ignores stale results and retains unfinished blocks’ KV reservations.

LowConfidence and JointThreshold use one `block_size` for both prompt and denoising rows. [Gemma4Renoise](../../python/sglang/srt/dllm/algorithm/gemma4_renoise.py) encodes variable-length context separately and denoises a fixed-width canvas. All three allow batch membership to change.

### Check scheduling on CPU

Run from the repository root with SGLang installed.

```sh
PYTHONPATH=python python -m pytest -q test/registered/unit/dllm/test_fdfo_overlap.py test/registered/unit/dllm/test_gemma4_renoise.py
```

### Benchmark overlap

Run [bench_fdfo_overlap.py](bench_fdfo_overlap.py) from the repository root on an idle CUDA GPU. Set `SHAREGPT_JSON` to a local ShareGPT dataset. Omit `--run` to preview the first repetition without launching a server. The server loads trusted model code.

```sh
# Run LowConfidence once with overlap enabled.
python benchmark/dllm/bench_fdfo_overlap.py --run --dataset "$SHAREGPT_JSON" \
  --dllm-algorithm LowConfidence --overlap on

# Compare two pairs with the default vectorized JointThreshold configuration.
python benchmark/dllm/bench_fdfo_overlap.py --run --dataset "$SHAREGPT_JSON" \
  --overlap both --repeats 2 --concurrency 32 --prompts 50 --length 512
```

| `--overlap` | Default repetitions | `summary.json` |
|---|---:|---|
| `on` or `off` | 1 | Per-run metrics and median output tokens/s |
| `both` (default) | 6 pairs | Paired rates, median throughput change and text differences |

`--repeats` controls repetitions in any mode. Each launch uses a fresh server and a distinct loopback port starting at `--port`. Paired runs alternate the order. The benchmark verifies the algorithm and effective overlap setting via `/server_info` before sending traffic.

Pass `--dllm-algorithm-config path/to/config.yaml` to use your own settings. By default, JointThreshold uses [joint_threshold.yaml](joint_threshold.yaml) to keep vectorized decoding enabled in both modes. Other algorithms use their server defaults. All runs use CUDA FDFO, full decode graphs and no radix cache. The benchmark selects Triton attention for Gemma4Renoise and FlashInfer otherwise. Set `--tp-size` to change tensor parallelism (default 1).

For a paired DiffusionGemma run on four GPUs, set the algorithm seed too. Otherwise Gemma4Renoise derives its random stream from each request ID.

```sh
config=$(mktemp)
printf 'seed: 42\n' > "$config"
python benchmark/dllm/bench_fdfo_overlap.py --run --dataset "$SHAREGPT_JSON" \
  --model google/diffusiongemma-26B-A4B-it --dllm-algorithm Gemma4Renoise \
  --dllm-algorithm-config "$config" --tp-size 4 \
  --concurrency 32 --length 256 --repeats 1
```

The default fixes output length. Use `--respect-eos` for normal stopping. This ShareGPT workload measures serving performance and does not grade answers.

### Algorithm interface

For masked blocks, implement [`DeviceStepAlgorithm`](../../python/sglang/srt/dllm/algorithm/base.py) once for synchronous and overlapped execution. The runtime handles row reordering, stream synchronization and KV lifetime.

- `step_device` updates tokens on the GPU and returns a boolean per row. Report completion only after a forward has written KV for the final tokens.
- `init_device_state` optionally returns tensors with a leading batch dimension. [LowConfidence](../../python/sglang/srt/dllm/algorithm/low_confidence.py) needs only token IDs. [JointThreshold](../../python/sglang/srt/dllm/algorithm/joint_threshold.py) also keeps the original prompt mask, edit count and completion flag.
- `can_lookahead` defaults to false. Use `while_masked` only when a mutable mask guarantees another forward.

Algorithms that encode context separately can opt in by implementing [`run_overlap(model_runner, forward_batch, batch)`](../../python/sglang/srt/dllm/algorithm/gemma4_renoise.py). Gemma4Renoise keeps the noisy canvas, sampling generator and history with each request. Only fresh rows initialize new state.

Gemma4Renoise can queue the next step immediately if the step budget permits it and the current history is too short to stop. Otherwise, the copy stream publishes stop bits before copying the argmax IDs. If no row stops, the scheduler can admit the next step while the forward stream prepares the noisy canvas and self-conditioning. If any row stops, the scheduler processes the batch in its original order before admitting more work. Only completed rows commit argmax IDs. The next causal pass encodes those IDs into context KV.

## DiffusionGemma serving measurements

`bench_diffusion_gemma.py` exercises a running server through its completions API using pretokenized chat prompts. For completed cases it records trial timings, returned text, prompt hashes, and usage counts. It rejects empty responses and unexpected token counts.

Start the server with the checkpoint and supported serving defaults:

```sh
python -m sglang.launch_server --model-path "$MODEL" \
  --dllm-algorithm Gemma4Renoise
```

Point the client at that server and the same tokenizer:

```sh
python benchmark/dllm/bench_diffusion_gemma.py \
  --url http://127.0.0.1:30000 --tokenizer "$MODEL" \
  --input-lengths 128 2048 --concurrencies 1 4 8 --output-length 256 \
  --run-id serving-check --result result.json
```

### Interpretation

The client disables EOS stopping to request a fixed output length. Canvas positions after EOS count toward the reported token rate, which is not useful-text throughput. `--denoising-steps` records metadata and does not configure or verify the server's convergence settings. Its default is unset. Set it only when the actual server work has been verified. If a run fails, keep both server and client logs, since the result file contains only completed cases.

For comparisons, freeze the protocol before collecting results. Match checkpoint identity, physical hardware, precision, prompts, resource limits, generation settings, and stopping policy. Use the same run ID to generate identical prompts. Give each runtime equivalent access to its normal compilation and graph features, preserve every trial and failed request, and disclose dependency and implementation differences. Validate normal text, images, mixed requests, and multi-block generation separately.

Performance for the merged revision remains unmeasured. Earlier measurements and test counts do not validate this revision. A fixed-work experiment does not establish adaptive-generation performance, model accuracy, or a serving performance lead.
