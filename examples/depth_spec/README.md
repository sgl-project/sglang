# Speculative Loop: depth-axis self-speculation (draft)

DEPTH uses the target's shared recurrent block stack at a fixed shallow depth
to draft tokens, then recomputes the chain at the full target depth to verify it.
It does not load a second checkpoint or reuse partial hidden states for verification.
The model adapters cover Ouro, Huginn and Parcae.

This integration follows the full-recomputation procedure in
[Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers](https://arxiv.org/abs/2612.00989).
The paper evaluates vLLM and a PyTorch harness; its reported speedups are not
SGLang measurements. Continuation/state reuse and dynamic depth/window selection
are outside this integration.

## Launch

Use a Linux NVIDIA CUDA environment with this checkout's SGLang dependencies
installed and a compatible checkpoint available locally. Set `MODEL_PATH` to the
same checkpoint for both commands. Initial GPU checks cover Ouro-1.4B and a
prepared HF-compatible Parcae-1.3B checkpoint on A10; Huginn is not yet validated.

Ordinary autoregressive baseline, one GPU:

```bash
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" --trust-remote-code \
  --tp-size 1 --dtype bfloat16 --port 30000 \
  --attention-backend flashinfer --enable-deterministic-inference
```

Stop the baseline worker before starting DEPTH on the same GPU:

```bash
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" --trust-remote-code \
  --tp-size 1 --dtype bfloat16 --port 30000 \
  --attention-backend flashinfer --enable-deterministic-inference \
  --speculative-algorithm DEPTH \
  --speculative-draft-depth 1 --speculative-num-steps 4
```

`--speculative-draft-depth` counts recurrence iterations, not transformer layers.
It must be positive and smaller than the model's full recurrence depth.
`--speculative-num-steps` is the number of draft tokens (`k`); verification
contains `k + 1` nodes, including the previously sampled anchor token.
The resolver forces eager execution, disables overlap scheduling and mixed
chunking, and sets the chain's top-k to one. These restrictions also apply when
comparing performance with the default baseline; disclose them in the report.

Use the same deterministic setting for both arms when comparing token IDs.
On A10, ordinary FlashInfer decoding and DEPTH produced different Parcae tokens;
the deterministic configuration passed the initial comparison. This does not
qualify other attention backends, sampling settings or parallelism layouts.

Send the same greedy request to each fresh worker:

```bash
curl --fail-with-body http://localhost:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Explain why the sky is blue.","sampling_params":{"temperature":0,"max_new_tokens":64},"stream":false}'
```

## Validation before marking the PR ready

Initial SGLang GPU checks use TP1, BF16, greedy sampling, FlashInfer and
deterministic inference. These finite checks do not qualify arbitrary checkpoints,
non-greedy sampling or other backends. Results from the vLLM implementation are
separate and cannot qualify this implementation.

The 2026-12-04 A10 comparison covered Ouro-1.4B (`t=1, k=4`) and the prepared
Parcae-1.3B checkpoint (`t=1, k=8`), with 16 requests per fresh worker at client
concurrency limits 1, 4 and 16. Ordinary decoding, eager/non-overlap decoding and
DEPTH produced identical token IDs, text, finish reasons and completion counts.
Concurrency limits do not imply constant decode batch sizes. This finite workload
does not establish a speedup across models or batch sizes; retain regressions and
startup costs in the accompanying report.

- Compare full generated token IDs, text, finish reasons and completion counts
  with ordinary decoding, using identical model/tokenizer revisions and inputs.
- Cover batch/concurrency 1, 4 and 16, mixed prompt/output lengths, EOS,
  rejection, multiple decode rounds and request completion within a batch.
- Check the recurrence bound returns to full depth after a failed shallow forward.
- Exercise model loading and recurrent KV addressing for each supported model.
- Validate sampling separately before claiming distribution-preserving sampling.
  Greedy token equality alone does not establish sampling correctness.
- Validate TP2 separately; the initial draft does not claim multi-GPU qualification.
- Measure ordinary decoding versus fixed-depth DEPTH with fresh workers and
  identical declared cache state and warmup for every arm. Include both default
  baseline settings and an eager/non-overlap baseline to explain overhead.
- Report batch/concurrency, actual active batch distribution, draft depth, `k`,
  accepted drafts, generated tokens, latency, throughput and startup-inclusive
  elapsed time. Keep workload and generated work comparable across arms.
- Pin source, runner, checkpoint, interpreter and native dependency versions,
  hardware, arguments, worker lifetimes, cache reset and timing boundaries.

Attach the resulting reproducible test report when promoting this draft to a
formal PR. Dynamic draft-length calibration is outside this change.
