// Clover-35B-A3B-Preview per-cell benchmark numbers on NVIDIA H200 (141 GB, BF16).
// Speed: cache-cold server_traffic (--flush-cache), random ISL=1024 / OSL=256, P50 TTFT/TPOT,
// tokens_per_sec_per_gpu = total (in + out) tok/s / GPUs.

export const benchmarks = [
  {
    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "low-latency", nodes: "single" },
    sglang_version: "PR #46927 (5a43f740)",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 36.4, tpot_ms: 0.71, tokens_per_sec_per_gpu: 1738.9 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 66.9, tpot_ms: 2.37, tokens_per_sec_per_gpu: 2880.2 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 689.5, tpot_ms: 2.60, tokens_per_sec_per_gpu: 3771.8 },
    ],
  },
  {
    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "balanced", nodes: "single" },
    sglang_version: "PR #46927 (5a43f740)",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 36.4, tpot_ms: 0.92, tokens_per_sec_per_gpu: 2821.6 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 112.5, tpot_ms: 2.64, tokens_per_sec_per_gpu: 4951.1 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 745.5, tpot_ms: 2.75, tokens_per_sec_per_gpu: 7213.1 },
    ],
  },
  {
    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "high-throughput", nodes: "single" },
    sglang_version: "PR #46927 (5a43f740)",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 4 },
        ttft_ms: 37.8, tpot_ms: 0.84, tokens_per_sec_per_gpu: 2539.7 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16, num_prompts: 32 },
        ttft_ms: 54.4, tpot_ms: 1.57, tokens_per_sec_per_gpu: 3660.0 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 32 },
        ttft_ms: 131.6, tpot_ms: 2.06, tokens_per_sec_per_gpu: 5068.7 },
    ],
  },
];
