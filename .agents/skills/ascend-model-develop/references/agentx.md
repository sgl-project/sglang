# Replay AgentX against an Ascend deployment

Use the model's Ascend launch recipe and a separate replay client. The
[in-tree AgentX test](../../../../python/sglang/test/agentx_common.py) binds
an AMD matrix, router and image. The [server_traffic registry](../../../../python/sglang/benchmark/datasets/__init__.py)
has a different `agentic-trace` format. Preserve the requested harness, session
tree, timing and per-turn output budgets.

## Check the serving path

1. Use the worker's [resolved configuration](environment-and-support.md) to
   check `max_req_input_len` and `max_req_len` against rendered prompt length
   and prompt plus output respectively. The [scheduler limits](../../../../python/sglang/srt/managers/utils.py)
   depend on effective KV capacity. Smaller prefill chunks cannot increase
   the context window. Report filtered sessions or truncations as a changed
   workload. A short [smoke test](model-bringup.md) leaves long context untested.
2. Send the same long prefix twice through the actual streaming chat endpoint
   with `stream_options.include_usage=true`, `ignore_eos=true` and a small
   `max_tokens`. Check the terminal frame, completion count and second
   request's `usage.prompt_tokens_details.cached_tokens`. If absent, check
   `--enable-cache-report` and the proxy before inferring zero hits.
3. With multiple attention DP ranks, compare normal routing with a diagnostic
   request pair pinned to one rank using [X-Data-Parallel-Rank](../../../../python/sglang/srt/entrypoints/openai/serving_base.py).
   If only pinned requests reuse the prefix, verify session affinity and
   worker selection. Restore the target routing policy for the measured run.

## Example with the standalone harness

For the [InferenceX pin](https://github.com/SemiAnalysisAI/InferenceX/blob/32da29d820e322e142c192a939f5c26b949e2888/inferencex-e2e/docs/agentx-standalone.md)
use `agentx-harness==1.0.14` in a separate client environment with the
matching tokenizer and dataset available. This example uses the 256k variant
and one concurrent session tree. Budget **one hour plus preparation, warmup
and drain** per point. Set `URL` to the server origin without `/v1`.

```bash
agentx profile --url "${URL:?set URL}" --endpoint /v1/chat/completions \
  --model "${SERVED_MODEL:?set the served alias}" --tokenizer "${TOKENIZER:?set TOKENIZER}" \
  --public-dataset semianalysis_cc_traces_weka_062126_256k --concurrency 1 \
  --output-artifact-dir "${OUT:?set OUT to a fresh directory}"
```

Use a fresh dedicated service and output directory for each comparable
point. Preserve warmed state during replay. Check invalidation reasons,
failures, completed turns, token counts and context overflow before comparing
TTFT, ITL, output tok/s and cache hits. Distinguish total throughput from
per-card results and record logical device counts. Replay measures serving
behavior. Evaluate coding accuracy separately with a task grader.
