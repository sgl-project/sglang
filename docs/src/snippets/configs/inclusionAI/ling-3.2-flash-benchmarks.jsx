// sglang_version names the published image. Every entry was measured on the release checkpoint from
// a source install of an earlier commit of the pull request the image is built from: H200 entries at
// ebb8d102f5983349b8107be861d0d11db54dfbd5, GB300 entries at 1f42b57f4bfe87cb54b1ef38da6ba4f3d9e62c2d,
// each with the chat-template detection from pull request #55910. Speed rows are random prompts with
// fixed lengths, 32 requests per row, seed 42, temperature 0, after one warm-up request.
// tokens_per_sec_per_gpu is total (input + output) tok/s per GPU. GSM8K is the full 1319-question
// set with thinking enabled; each recipe ran it twice on one server and the card shows the second run.
export const benchmarks = [
  {
    match: { hw: "h200", spec: "off" },
    sglang_version: "lmsysorg/sglang:ling-3.2-flash",
    latencyPercentile: "P50",
    notes: "8× H200, TP8, standard decoding, Triton MoE with A2A off, 131,072-token context. Output throughput: 149.27 tok/s (2048/512, c1), 145.71 tok/s (8192/1024, c1), 862.70 tok/s (8192/1024, c16). GSM8K: two full runs, 97.27% (1283 correct) and 96.97% (1279), each 1319 stop / 0 length / 0 error; the card shows the second. The speed rows ran on a second launch of the same recipe.",
    speed: [
      { workload: { dataset: "random", isl: 2048, osl: 512, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 97.32, tpot_ms: 6.52, tokens_per_sec_per_gpu: 93.29 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 308.43, tpot_ms: 6.57, tokens_per_sec_per_gpu: 163.92 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 16, num_prompts: 32 },
        ttft_ms: 2446.96, tpot_ms: 16.16, tokens_per_sec_per_gpu: 970.54 },
    ],
    accuracy: { gsm8k_pct: 96.97, stop_rate_pct: 100.0 },
  },
  {
    match: { hw: "h200", spec: "nextn" },
    sglang_version: "lmsysorg/sglang:ling-3.2-flash",
    latencyPercentile: "P50",
    notes: "8× H200, TP8, MTP (NEXTN: 3 steps, top-k 1, 4 draft tokens), memory fraction 0.8, 131,072-token context. Output throughput: 310.42 tok/s (2048/512, c1), 299.15 tok/s (8192/1024, c1), 1203.56 tok/s (8192/1024, c16); accept length 3.01 to 3.04 on these random prompts. GSM8K: two full runs, 96.82% (1277 correct, 1317 stop / 2 length / 0 error) and 96.74% (1276, 1319 / 0 / 0), accept length 2.68; the card shows the second. With speculative decoding SGLang admitted 48 concurrent requests.",
    speed: [
      { workload: { dataset: "random", isl: 2048, osl: 512, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 105.10, tpot_ms: 3.00, tokens_per_sec_per_gpu: 194.01 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 318.18, tpot_ms: 2.96, tokens_per_sec_per_gpu: 336.54 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 16, num_prompts: 32 },
        ttft_ms: 619.93, tpot_ms: 10.90, tokens_per_sec_per_gpu: 1354.01 },
    ],
    accuracy: { gsm8k_pct: 96.74, stop_rate_pct: 100.0 },
  },
  {
    match: { hw: "h200", spec: "dspark" },
    sglang_version: "lmsysorg/sglang:ling-3.2-flash",
    latencyPercentile: "P50",
    notes: "8× H200, TP8, DSpark with the separate draft checkpoint, memory fraction 0.8, 131,072-token context, measured after the FlashInfer top-k kernel was compiled ahead of time. Output throughput: 429.03 tok/s (2048/512, c1), 443.88 tok/s (8192/1024, c1), 1364.26 tok/s (8192/1024, c16); accept length 4.69 to 5.17 on these random prompts and 2.70 to 2.71 on natural text. GSM8K: two full runs, 96.82% (1277 correct) and 96.66% (1275), each 1319 stop / 0 length / 0 error, accept length 3.94 to 3.97; the card shows the second.",
    speed: [
      { workload: { dataset: "random", isl: 2048, osl: 512, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 102.55, tpot_ms: 1.86, tokens_per_sec_per_gpu: 268.14 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 309.10, tpot_ms: 1.77, tokens_per_sec_per_gpu: 499.37 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 16, num_prompts: 32 },
        ttft_ms: 890.74, tpot_ms: 7.91, tokens_per_sec_per_gpu: 1534.79 },
    ],
    accuracy: { gsm8k_pct: 96.66, stop_rate_pct: 100.0 },
  },
  {
    match: { hw: "gb300", spec: "off" },
    sglang_version: "lmsysorg/sglang:ling-3.2-flash",
    latencyPercentile: "P50",
    notes: "4× GB300, TP4, standard decoding, Triton MoE with A2A off, PyTorch BF16 GEMM, 131,072-token context. Output throughput: 142.81 tok/s (2048/512, c1), 93.19 tok/s (8192/1024, c1), 690.95 tok/s (8192/1024, c16). The 8192/1024 c1 row includes one unexplained TTFT outlier (P99 79.7 s) that lowers its throughput; no sample was removed. GSM8K: two full runs, 96.51% (1273 correct) and 96.66% (1275), each 1319 stop / 0 length / 0 error; the card shows the second.",
    speed: [
      { workload: { dataset: "random", isl: 2048, osl: 512, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 113.39, tpot_ms: 6.79, tokens_per_sec_per_gpu: 178.52 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 324.22, tpot_ms: 6.91, tokens_per_sec_per_gpu: 209.68 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 16, num_prompts: 32 },
        ttft_ms: 4908.25, tpot_ms: 17.23, tokens_per_sec_per_gpu: 1554.64 },
    ],
    accuracy: { gsm8k_pct: 96.66, stop_rate_pct: 100.0 },
  },
  {
    match: { hw: "gb300", spec: "nextn" },
    sglang_version: "lmsysorg/sglang:ling-3.2-flash",
    latencyPercentile: "P50",
    notes: "4× GB300, TP4, MTP (NEXTN: 3 steps, top-k 1, 4 draft tokens; trtllm_mla draft backend, page size 64), memory fraction 0.8, 131,072-token context. Output throughput: 237.50 tok/s (2048/512, c1), 231.06 tok/s (8192/1024, c1), 1013.34 tok/s (8192/1024, c16); accept length 2.96 to 3.02 on these random prompts. GSM8K: two full runs, both 96.74% (1276 correct), 1319 stop / 0 length / 0 error, accept length 2.66. With speculative decoding SGLang admitted 48 concurrent requests.",
    speed: [
      { workload: { dataset: "random", isl: 2048, osl: 512, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 124.30, tpot_ms: 3.93, tokens_per_sec_per_gpu: 296.87 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 333.87, tpot_ms: 3.81, tokens_per_sec_per_gpu: 519.88 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 16, num_prompts: 32 },
        ttft_ms: 1095.35, tpot_ms: 12.50, tokens_per_sec_per_gpu: 2280.02 },
    ],
    accuracy: { gsm8k_pct: 96.74, stop_rate_pct: 100.0 },
  },
  {
    match: { hw: "gb300", spec: "dspark" },
    sglang_version: "lmsysorg/sglang:ling-3.2-flash",
    latencyPercentile: "P50",
    notes: "4× GB300, TP4, DSpark with the separate draft checkpoint, memory fraction 0.8, 131,072-token context, measured after the FlashInfer top-k kernel was compiled ahead of time. Output throughput: 342.14 tok/s (2048/512, c1), 354.82 tok/s (8192/1024, c1), 1271.60 tok/s (8192/1024, c16); accept length 4.88 to 5.32 on these random prompts and 2.81 to 2.83 on natural text. GSM8K: two full runs, 96.74% (1276 correct) and 96.59% (1274), each 1319 stop / 0 length / 0 error, accept length 3.95; the card shows the second.",
    speed: [
      { workload: { dataset: "random", isl: 2048, osl: 512, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 121.45, tpot_ms: 2.41, tokens_per_sec_per_gpu: 427.67 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1, num_prompts: 32 },
        ttft_ms: 318.08, tpot_ms: 2.35, tokens_per_sec_per_gpu: 798.35 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 16, num_prompts: 32 },
        ttft_ms: 1150.25, tpot_ms: 8.67, tokens_per_sec_per_gpu: 2861.11 },
    ],
    accuracy: { gsm8k_pct: 96.59, stop_rate_pct: 100.0 },
  },
];
