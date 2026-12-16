# dLLM serving measurements

## FDFO overlap

With first-done-first-out (FDFO) scheduling each forward advances a block by one denoising step. On CUDA, eligible LowConfidence and JointThreshold requests can use one-step overlap. The scheduler can submit a successor before the host reads the previous result when a mutable mask guarantees another forward. Otherwise that row waits and independent rows may still run.

![B moves from row 1 to row 0. Its block carries updated tokens and state into fresh storage while the host reads result N and checks completion.](fdfo-overlap.svg)

In the example, the CPU knows B needs another forward but does not yet know which token will replace its mask. [`run_overlap`](../../python/sglang/srt/dllm/overlap.py) saves device views on B’s current block. On the forward stream, `resolve_dllm_inputs` stacks the latest token rows and [`gather_device_state`](../../python/sglang/srt/dllm/algorithm/base.py) assembles state in the same order. B now reads token 9 in row 0. Fresh storage keeps the previous result safe during its host copy.

[`process_batch_result_dllm`](../../python/sglang/srt/dllm/mixin/scheduler.py) pairs the original requests with their saved block identities. A late result cannot commit a replacement block. B reuses its KV reservation across denoising steps and can commit only after a forward has written the final tokens.

For a CPU check of row ordering, completion and final KV refresh, run these commands from the repository root with SGLang installed.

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

### Add an algorithm

For fixed-width CUDA FDFO, implement `DeviceStepAlgorithm` and export your class as `Algorithm`. SGLang discovers the class by name. The same device step works with overlap on or off. This path requires a model that supports the algorithm, without separate context encoding, speculative decoding or attention data parallelism.

Save this example as `python/sglang/srt/dllm/algorithm/fill_masks.py`. It fills every mutable mask on the first forward and refreshes KV on the next.

```python
import torch

from sglang.srt.dllm.algorithm.base import DeviceStepAlgorithm, while_masked


class FillMasks(DeviceStepAlgorithm):
    can_lookahead = staticmethod(while_masked)

    def init_device_state(self, batch):
        return {"prompt": self._prompt_mask(batch)}

    def step_device(self, batch, full_logits, state):
        ids = batch.input_ids.view(batch.batch_size, self.block_size)
        masked = (ids == self.mask_id) & ~state["prompt"]
        done = ~masked.any(dim=1)  # KV covers the input to this forward.

        # Pick the best non-mask token, preserving prompt and committed IDs.
        best, alt = full_logits.topk(2, dim=-1).indices.unbind(-1)
        picks = torch.where(best == self.mask_id, alt, best)
        ids.copy_(torch.where(masked, picks.view_as(ids), ids))
        return done


Algorithm = FillMasks
```

- **Required** — `step_device` updates the input IDs and returns one GPU boolean per row. Compute `done` from the input here because a forward that changes tokens still owes a KV refresh. Avoid `.item()`, `.tolist()` and Python branches on GPU tensors.
- **Optional state** — `init_device_state` returns tensors with the batch dimension first. The scheduler keeps them with each block across batch reordering. Omit this method for stateless algorithms such as [LowConfidence](../../python/sglang/srt/dllm/algorithm/low_confidence.py). [JointThreshold](../../python/sglang/srt/dllm/algorithm/joint_threshold.py) also carries its edit counter and completion flag.
- **Optional lookahead** — Use `while_masked` only when a mutable mask in the input guarantees this step cannot finish the block. Otherwise omit `can_lookahead` and the scheduler will wait for this row's result while independent rows can proceed.

After saving the example, run a small check on a compatible model.

```sh
python benchmark/dllm/bench_fdfo_overlap.py --run --dllm-algorithm FillMasks \
  --overlap on --dataset "$SHAREGPT_JSON" --concurrency 2 --prompts 4 --length 64
```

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
