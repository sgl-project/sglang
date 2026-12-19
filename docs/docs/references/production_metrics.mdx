---
title: "Production Metrics"
metatags:
    description: "SGLang Prometheus metrics: TTFT, TPOT, throughput, cache hit rate. Grafana dashboard setup guide."
---
SGLang exposes the following metrics via Prometheus. You can enable it by adding `--enable-metrics` when you launch the server.

An example of the monitoring dashboard is available in [examples/monitoring/grafana.json](https://github.com/sgl-project/sglang/blob/main/examples/monitoring/grafana/dashboards/json/sglang-dashboard.json).

## Language model metrics

`sglang:time_to_first_token_seconds` measures the time from request creation in the API server to the first token. For streaming requests it ends when the first output arrives after detokenization, which may contain no printable text. Non-streaming clients only see the final response, so for them it ends when the scheduler produced the first token. On a PD decode given `x-override-pd-prefill-received-ts` (the prefill's receipt, epoch seconds), it starts there instead, never later than the decode's own request creation.

Here is an example of the metrics, taken from a server after 49 chat requests (24 of them streaming). It shows a subset; `/metrics` on a running server lists all of them. The scheduler gauges carry the labels `model_name`, `engine_type`, `tp_rank`, `pp_rank`, and `moe_ep_rank`; the token counters and the latency histograms carry `model_name`, `engine_type`, and `is_streaming`.

```text Output
$ curl http://localhost:30000/metrics
# HELP sglang:prompt_tokens_total Number of prefill tokens processed.
# TYPE sglang:prompt_tokens_total counter
sglang:prompt_tokens_total{engine_type="unified",is_streaming="false",model_name="qwen/qwen2.5-0.5b-instruct"} 961.0
sglang:prompt_tokens_total{engine_type="unified",is_streaming="true",model_name="qwen/qwen2.5-0.5b-instruct"} 955.0
# HELP sglang:generation_tokens_total Number of generation tokens processed.
# TYPE sglang:generation_tokens_total counter
sglang:generation_tokens_total{engine_type="unified",is_streaming="false",model_name="qwen/qwen2.5-0.5b-instruct"} 2029.0
sglang:generation_tokens_total{engine_type="unified",is_streaming="true",model_name="qwen/qwen2.5-0.5b-instruct"} 1858.0
# HELP sglang:token_usage The token usage.
# TYPE sglang:token_usage gauge
sglang:token_usage{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.0
# HELP sglang:cache_hit_rate The prefix cache hit rate.
# TYPE sglang:cache_hit_rate gauge
sglang:cache_hit_rate{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.825
# HELP sglang:time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE sglang:time_to_first_token_seconds histogram
sglang:time_to_first_token_seconds_sum{engine_type="unified",is_streaming="false",model_name="qwen/qwen2.5-0.5b-instruct"} 28.40379523485899
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="0.1",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="0.2",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="0.4",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="0.6",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="0.8",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="1.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="2.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="4.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="6.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="8.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="10.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="20.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="40.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="60.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="80.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="100.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="200.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="400.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="+Inf",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_count{engine_type="unified",is_streaming="false",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:time_to_first_token_seconds_sum{engine_type="unified",is_streaming="true",model_name="qwen/qwen2.5-0.5b-instruct"} 28.401901273056865
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="0.1",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="0.2",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="0.4",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="0.6",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="0.8",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="1.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="2.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="4.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="6.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="8.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="10.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="20.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="40.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="60.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="80.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="100.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="200.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="400.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="+Inf",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:time_to_first_token_seconds_count{engine_type="unified",is_streaming="true",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
# HELP sglang:e2e_request_latency_seconds Histogram of End-to-end request latency in seconds
# TYPE sglang:e2e_request_latency_seconds histogram
sglang:e2e_request_latency_seconds_sum{engine_type="unified",is_streaming="false",model_name="qwen/qwen2.5-0.5b-instruct"} 34.10988730657846
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="0.1",model_name="qwen/qwen2.5-0.5b-instruct"} 1.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="0.2",model_name="qwen/qwen2.5-0.5b-instruct"} 5.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="0.4",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="0.6",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="0.8",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="1.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="2.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="4.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="6.0",model_name="qwen/qwen2.5-0.5b-instruct"} 21.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="8.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="10.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="20.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="40.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="60.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="80.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="100.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="200.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="400.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="600.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="1200.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="1800.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="2400.0",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="+Inf",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_count{engine_type="unified",is_streaming="false",model_name="qwen/qwen2.5-0.5b-instruct"} 25.0
sglang:e2e_request_latency_seconds_sum{engine_type="unified",is_streaming="true",model_name="qwen/qwen2.5-0.5b-instruct"} 33.57769929803908
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="0.1",model_name="qwen/qwen2.5-0.5b-instruct"} 0.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="0.2",model_name="qwen/qwen2.5-0.5b-instruct"} 7.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="0.4",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="0.6",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="0.8",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="1.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="2.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="4.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="6.0",model_name="qwen/qwen2.5-0.5b-instruct"} 20.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="8.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="10.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="20.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="40.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="60.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="80.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="100.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="200.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="400.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="600.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="1200.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="1800.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="2400.0",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="true",le="+Inf",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
sglang:e2e_request_latency_seconds_count{engine_type="unified",is_streaming="true",model_name="qwen/qwen2.5-0.5b-instruct"} 24.0
# HELP sglang:num_running_reqs The number of running requests.
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.0
# HELP sglang:num_used_tokens The number of used tokens.
# TYPE sglang:num_used_tokens gauge
sglang:num_used_tokens{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.0
# HELP sglang:gen_throughput The generation throughput (token/s).
# TYPE sglang:gen_throughput gauge
sglang:gen_throughput{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.0
# HELP sglang:num_queue_reqs The number of requests in the waiting queue.
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.0
# HELP sglang:spec_num_steps Currently active speculative_num_steps.
# TYPE sglang:spec_num_steps gauge
sglang:spec_num_steps{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.0
# HELP sglang:spec_num_draft_tokens Currently active speculative_num_draft_tokens (decouples from steps under topk>1).
# TYPE sglang:spec_num_draft_tokens gauge
sglang:spec_num_draft_tokens{engine_type="unified",model_name="qwen/qwen2.5-0.5b-instruct",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.0
```

## Request-level time per output token (TPOT)

`sglang:request_time_per_output_token_seconds` records TPOT once per successfully finished request:

```text
TPOT = (finished_time - first_token_time) / (completion_tokens - 1)
     = 1 / meta_info["decode_throughput"]
```

The first token is excluded because its latency belongs to TTFT. Requests with fewer than two output tokens, streaming requests that finish in their first output, aborted requests, and PD prefill workers do not contribute. The histogram is split by `is_streaming` and reuses the `--bucket-inter-token-latency` buckets.

Unlike the token-weighted `sglang:inter_token_latency_seconds`, this metric gives every qualifying request equal weight.

p95 TPOT per model:

```promql
histogram_quantile(
  0.95,
  sum by (model_name, is_streaming, le) (
    rate(sglang:request_time_per_output_token_seconds_bucket[5m])
  )
)
```

Mean TPOT is `rate(..._sum[5m]) / rate(..._count[5m])`. Per-request decode tokens/s is its reciprocal, so p5 TPS is `1 / p95 TPOT`; the reciprocal of mean TPOT is not mean TPS.

## Rust frontend metrics

The Rust frontend (`sglang-server`) exports the frontend metrics above under the same names, plus these families of its own. They carry the same labels as the request metrics (`model_name`, `engine_type`, ...), plus the one listed.

| Metric | Type | Label | Meaning |
|---|---|---|---|
| `sglang:frontend_queue_depth` | gauge | `stage` | Requests waiting in a frontend stage queue, read at each scrape: `intake` (the request loop's inbox), `tokenizer` and `mm` (the tokenizer and multimodal worker pools), `scheduler` (the scheduler's request queue). |
| `sglang:frontend_queue_full_total` | counter | `stage` | Generations refused because a stage queue was full: HTTP 503 by default, or the same code in a stream or batch error item. `SGLANG_MM_QUEUE_FULL_SHED=1` changes only `mm` refusals (including exhausted offload permits) to 429. `stage` is the full queue: `tokenizer`, `mm` or `scheduler`, as in `sglang:frontend_queue_depth` (intake waits for room instead of refusing). `stage="mm_family"` counts the multimodal generations that family admission (`SGLANG_MM_FAMILY_ADMISSION_HIGH_WATER`) turned away above the `mm` queue's high-water mark: a 429, or a 429 error item. |
| `sglang:frontend_media_fetch_slot_wait_seconds` | histogram | | Time a media fetch waited for one of the process's concurrent fetch slots. |

The gauge is summed over processes.

## Diffusion metrics

SGLang Diffusion exposes request, queue, stage and LoRA metrics with
`--enable-metrics`. See [Diffusion production metrics](/docs/sglang-diffusion/production_metrics)
for the metric reference, counting semantics and disaggregated scraping setup.

## Setup Guide

This section describes how to set up the monitoring stack (Prometheus + Grafana) provided in the `examples/monitoring` directory.

### Prerequisites

- Docker and Docker Compose installed
- SGLang server running with metrics enabled

### Usage

1.  **Start your SGLang server with metrics enabled:**

    ```bash Command
    python -m sglang.launch_server \
      --model-path <your_model_path> \
      --port 30000 \
      --enable-metrics \
      --enable-mfu-metrics
    ```
    Replace `<your_model_path>` with the actual path to your model (e.g., `meta-llama/Meta-Llama-3.1-8B-Instruct`). The example stack uses host networking, so the default `--host 127.0.0.1` is reachable from it. If you bind SGLang to `0.0.0.0` instead, also set `--api-key` (see [Server Arguments](../advanced_features/server_arguments#http-server)). By default, the metrics endpoint will be available at `http://<sglang_server_host>:30000/metrics`.

2.  **Navigate to the monitoring example directory:**
    ```bash Command
    cd examples/monitoring
    ```

3.  **Start the monitoring stack, choosing a Grafana admin password:**
    ```bash Command
    (umask 077; echo "GRAFANA_ADMIN_PASSWORD='<a strong password>'" > .env)
    docker compose up -d
    ```
    This starts Prometheus and Grafana in the background. Docker Compose reads the password from `.env` (excluded by the repository's `.gitignore`) for every later command too, such as `docker compose ps` or `docker compose down`; exporting `GRAFANA_ADMIN_PASSWORD` in your shell works as well. Every `docker compose` command for this stack fails while the variable is unset.

    Grafana applies the password only when it first creates its database. To change it later, change it in Grafana under your profile, or run `docker compose exec grafana grafana cli admin reset-admin-password '<new password>'`, then update `.env`. Do not use `docker compose down` and a restart to change it: the example does not persist Grafana's database or Prometheus's data, so that discards dashboards, users and alert rules created in Grafana and Prometheus's metric history.

4.  **Access the monitoring interfaces:**
    *   **Grafana:** Open your web browser and go to [http://localhost:3000](http://localhost:3000).
    *   **Prometheus:** Open your web browser and go to [http://localhost:9090](http://localhost:9090).

5.  **Log in to Grafana:** as `admin`, with the password you set. Grafana and Prometheus listen on `127.0.0.1` only; to view them from another machine, use an SSH tunnel (`ssh -L 3000:127.0.0.1:3000 <host>`) instead of exposing the ports.

6.  **View the Dashboard:**
    The SGLang dashboard is pre-configured and should be available automatically. Navigate to `Dashboards` -> `Browse` -> `SGLang Monitoring` folder -> `SGLang Dashboard`.

### Troubleshooting

*   **Port Conflicts:** If you encounter errors like "port is already allocated," check if other services (including previous instances of Prometheus/Grafana) are using ports `9090` or `3000`. Use `docker ps` to find running containers and `docker stop <container_id>` to stop them, or use `lsof -i :<port>` to find other processes using the ports. You might need to adjust the ports in the `docker-compose.yaml` file if they permanently conflict with other essential services on your system.

    To move Grafana to another port (like 3090), append `GF_SERVER_HTTP_PORT` to the existing `environment` list of the `grafana` service. Both services use host networking, so a `ports:` mapping has no effect.

    ```yaml
      grafana:
        environment:
          # ...keep the existing entries...
          - GF_SERVER_HTTP_PORT=3090  # <-- Add this line
    ```
*   **Connection Issues:**
    *   Ensure both Prometheus and Grafana containers are running (`docker ps`).
    *   Verify the Prometheus data source configuration in Grafana (usually auto-configured via `grafana/datasources/datasource.yaml`). Go to `Connections` -> `Data sources` -> `Prometheus`. The URL should point to the Prometheus service (e.g., `http://prometheus:9090`).
    *   Confirm that your SGLang server is running and the metrics endpoint (`http://<sglang_server_host>:30000/metrics`) is accessible *from the Prometheus container*. If SGLang is running on your host machine and Prometheus is in Docker, use `host.docker.internal` (on Docker Desktop) or your machine's network IP instead of `localhost` in the `prometheus.yaml` scrape configuration.
*   **No Data on Dashboard:**
    *   Generate some traffic to your SGLang server to produce metrics. For example, run a benchmark:
        ```bash Command
        python3 -m sglang.benchmark.server_traffic --backend sglang --dataset-name random --num-prompts 100 --random-input 128 --random-output 128
        ```
    *   Check the Prometheus UI (`http://localhost:9090`) under `Status` -> `Targets` to see if the SGLang endpoint is being scraped successfully.
    *   Verify the `model_name` and `instance` labels in your Prometheus metrics match the variables used in the Grafana dashboard. You might need to adjust the Grafana dashboard variables or the labels in your Prometheus configuration.

### Configuration Files

The monitoring setup is defined by the following files within the `examples/monitoring` directory:

*   `docker-compose.yaml`: Defines the Prometheus and Grafana services.
*   `prometheus.yaml`: Prometheus configuration, including scrape targets.
*   `grafana/datasources/datasource.yaml`: Configures the Prometheus data source for Grafana.
*   `grafana/dashboards/config/dashboard.yaml`: Tells Grafana to load dashboards from the specified path.
*   `grafana/dashboards/json/sglang-dashboard.json`: The actual Grafana dashboard definition in JSON format.

You can customize the setup by modifying these files. For instance, you might need to update the `static_configs` target in `prometheus.yaml` if your SGLang server runs on a different host or port.

#### Check if the metrics are being collected

Run:
```text Output
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --dataset-name random \
  --num-prompts 3000 \
  --random-input 1024 \
  --random-output 1024 \
  --random-range-ratio 0.5
```

to generate some requests.

Then you should be able to see the metrics in the Grafana dashboard.

## Estimated Performance Metrics (MFU-related)

SGLang exports the following estimated per-GPU counters that can be used to derive
Model FLOPs Utilization (MFU)-related signals:

- `sglang:estimated_flops_per_gpu_total`: Estimated floating-point operations.
- `sglang:estimated_read_bytes_per_gpu_total`: Estimated bytes read from memory.
- `sglang:estimated_write_bytes_per_gpu_total`: Estimated bytes written to memory.

These metrics are available when both `--enable-metrics` and
`--enable-mfu-metrics` are enabled.

These are cumulative counters. Use Prometheus `rate(...)` to get per-second values.

### PromQL examples

Average TFLOPS per GPU:

```promql
rate(sglang:estimated_flops_per_gpu_total[1m]) / 1e12
```

Average estimated memory bandwidth in GB/s:

```promql
(rate(sglang:estimated_read_bytes_per_gpu_total[1m]) +
 rate(sglang:estimated_write_bytes_per_gpu_total[1m])) / 1e9
```

### Notes

- These metrics are estimates intended for observability and trend analysis.
- Estimated memory bytes reflect modeled traffic and are not a direct hardware
  counter from GPU profilers.
