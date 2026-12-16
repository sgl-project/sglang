# dLLM serving measurements

## FDFO overlap

First-done-first-out (FDFO) decoding schedules one denoising step per forward. With overlap enabled, the CPU can submit step N+1 before reading result N. The GPU still runs the two steps in order.

![Request B carries its tokens and state from row 1 to row 0 while the CPU reads the previous batch.](fdfo-overlap.svg)

1. **Decide which rows can advance.** A may finish, so it waits for its completion bit. B has a mutable mask. Even if step N fills it, another forward must write the final KV.
2. **Build the next batch.** [`run_overlap`](../../python/sglang/srt/dllm/overlap.py) keeps B’s updated tokens and state on its `DllmBlock`. On the forward stream, `resolve_dllm_inputs` and [`gather_device_state`](../../python/sglang/srt/dllm/algorithm/base.py) assemble B and C in fresh storage. The copy stream can still read A and B.
3. **Commit the result.** [`process_batch_result_dllm`](../../python/sglang/srt/dllm/mixin/scheduler.py) checks the block identity captured at launch and ignores stale results. An unfinished block retains its KV reservation.

### Check scheduling on CPU

Run from the repository root with SGLang installed.

```sh
PYTHONPATH=python python -m pytest -q test/registered/unit/dllm/test_fdfo_overlap.py
PYTHONPATH=python:test/registered/unit/dllm python benchmark/dllm/check_dllm_dependency.py
```

The dependency replay uses synthetic logits. It can expose extra launches when rows finish at different times.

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

Pass `--dllm-algorithm-config path/to/config.yaml` to use your own settings. By default, JointThreshold uses [joint_threshold.yaml](joint_threshold.yaml) to keep vectorized decoding enabled in both modes. Other algorithms use their server defaults. All runs use FDFO, FlashInfer, full decode graphs and no radix cache.

The default fixes output length. Use `--respect-eos` for normal stopping. This ShareGPT workload measures serving performance and does not grade answers.

### Algorithm interface

For fixed-width CUDA FDFO, [`DeviceStepAlgorithm`](../../python/sglang/srt/dllm/algorithm/base.py) shares the denoising step across synchronous and overlapped execution.

- `step_device` updates tokens on the GPU and returns a boolean per row. Report completion only after a forward has written KV for the final tokens.
- `init_device_state` is optional. [LowConfidence](../../python/sglang/srt/dllm/algorithm/low_confidence.py) needs only token IDs. [JointThreshold](../../python/sglang/srt/dllm/algorithm/joint_threshold.py) also keeps the original prompt mask, edit count and completion flag.
- `can_lookahead` defaults to false. Use `while_masked` only when a mutable mask guarantees another forward.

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
