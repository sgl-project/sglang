export const benchmarks = [
  {
    match: { hw: "h200", quant: "fp8", strategy: "low-latency" },
    sglang_version: "dd8756f1189c",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1 },
        ttft_ms: 847.39, tpot_ms: 5.775, tokens_per_sec_per_gpu: 175.74 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 64 },
        ttft_ms: 66691.85, tpot_ms: 30.582, tokens_per_sec_per_gpu: 708.27 },
    ],
    accuracy: { gsm8k_pct: 95.53 },
  },
  {
    match: { hw: "h200", quant: "fp8", strategy: "high-throughput" },
    sglang_version: "979064cc7598",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1 },
        ttft_ms: 814.21, tpot_ms: 11.35, tokens_per_sec_per_gpu: 92.74 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 64 },
        ttft_ms: 104493.54, tpot_ms: 37.95, tokens_per_sec_per_gpu: 494.00 },
    ],
    accuracy: { gsm8k_pct: 95.68 },
    notes: "The 512-request cap leaves a 199,296-token KV pool on 8× H200 (130,944 at the default limit of 2,048), about 21 concurrent 8k/1k requests; the rest of a C64 load queues. These values were measured with automatic memory sizing on the final hy4 image and public FP8 checkpoint.",
  },
  {
    match: { hw: "gb300", quant: "fp8", strategy: "low-latency" },
    sglang_version: "dd8756f1189c",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1 },
        ttft_ms: 621.862, tpot_ms: 5.966, tokens_per_sec_per_gpu: 355.239 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 64 },
        ttft_ms: 16671.795, tpot_ms: 37.873, tokens_per_sec_per_gpu: 2298.573 },
    ],
    accuracy: { gsm8k_pct: 95.60 },
  },
  {
    match: { hw: "gb300", quant: "fp8", strategy: "high-throughput" },
    sglang_version: "979064cc7598",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1 },
        ttft_ms: 572.99, tpot_ms: 12.84, tokens_per_sec_per_gpu: 168.10 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 64 },
        ttft_ms: 18339.16, tpot_ms: 64.09, tokens_per_sec_per_gpu: 1757.045 },
    ],
    accuracy: { gsm8k_pct: 96.36 },
    notes: "The 512-request cap leaves a 590,848-token KV pool on 4× GB300 (522,048 at the default limit of 2,048). These values were measured with automatic memory sizing on the final hy4 image and public FP8 checkpoint.",
  },
  { match: { hw: "b300", quant: "fp8", strategy: "low-latency" } },
  { match: { hw: "b300", quant: "fp8", strategy: "high-throughput" } },
  { match: { hw: "b200", quant: "fp8", strategy: "low-latency" } },
  { match: { hw: "b200", quant: "fp8", strategy: "high-throughput" } },
];
