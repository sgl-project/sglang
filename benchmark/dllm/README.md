# dLLM serving measurements

## FDFO overlap

With first-done-first-out (FDFO) scheduling each forward advances a block by one denoising step. On CUDA, eligible LowConfidence and JointThreshold requests can use one-step overlap. The scheduler can submit a successor before the host reads the previous result when a mutable mask guarantees another forward. Otherwise that row waits and independent rows may still run.

![CPU and GPU timelines showing when an FDFO row can advance before the CPU processes its previous result](fdfo-overlap.svg)

For a CPU check of row ordering, completion and final KV refresh, run these commands from the repository root with SGLang installed.

```sh
PYTHONPATH=python python -m pytest -q test/registered/unit/dllm/test_fdfo_overlap.py
PYTHONPATH=python:test/registered/unit/dllm python benchmark/dllm/check_dllm_dependency.py
```

The dependency replay uses synthetic logits. It can expose extra launches when rows finish at different times. Measure throughput separately on an idle GPU.

```sh
CUDA_VISIBLE_DEVICES=0 python benchmark/dllm/ab_dllm_overlap.py --run \
  --model inclusionAI/LLaDA2.1-mini --dataset "$SHAREGPT_JSON" \
  --concurrency 32 --prompts 50 --length 512 --pairs 2 --port 30343
```

The harness starts a fresh server for each arm and alternates the order across pairs. Reserve two consecutive loopback ports per pair starting at `--port`. Omit `--run` to inspect the first pair of commands. The server loads trusted model code. Both arms use vectorized JointThreshold with block size 32, FDFO, FlashInfer, full decode graphs and no radix cache. Only the baseline passes `--disable-overlap-schedule`.

The default fixes output length. Use `--respect-eos` for normal stopping. Compare the paired output rates in `summary.json` and inspect text differences separately. The ShareGPT benchmark does not grade answers.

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
