// Mistral 5 per-cell benchmark numbers, keyed by the same `match` tuple as
// mistral-5.jsx cells. Speed convention: TTFT/TPOT are medians (P50);
// tokens_per_sec_per_gpu is total (input+output) tok/s/GPU = output_tok_s / gpus * (isl + osl) / osl.
// Measured on single-node 4x NVIDIA GB300 (zero-flag default fp8_e4m3 KV) & 8x NVIDIA B300 (SM103a) with flashinfer 0.7.7 and zero custom env vars.
export const benchmarks = [
  {
    match: { hw: "gb300", variant: "nano", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 41.5, tpot_ms: 2.03, tokens_per_sec_per_gpu: 572.0 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 84.9, tpot_ms: 2.14, tokens_per_sec_per_gpu: 4050.3 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 152.2, tpot_ms: 2.40, tokens_per_sec_per_gpu: 6822.4 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 307.5, tpot_ms: 3.88, tokens_per_sec_per_gpu: 15605.5 },
    ],
  },
  {
    match: { hw: "gb300", variant: "nano", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    // Measured MTP (depth=3) mean acceptance length on this workload: 2.08 tokens / 4-token verify step.
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 52.4, tpot_ms: 2.20, tokens_per_sec_per_gpu: 487.4 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 103.0, tpot_ms: 3.11, tokens_per_sec_per_gpu: 2602.5 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 116.8, tpot_ms: 3.98, tokens_per_sec_per_gpu: 3933.0 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 327.1, tpot_ms: 4.63, tokens_per_sec_per_gpu: 11434.1 },
    ],
  },
  {
    match: { hw: "gb300", variant: "flash", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 44.9, tpot_ms: 3.06, tokens_per_sec_per_gpu: 384.8 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 130.5, tpot_ms: 4.02, tokens_per_sec_per_gpu: 2209.9 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 185.2, tpot_ms: 4.85, tokens_per_sec_per_gpu: 3620.6 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 490.2, tpot_ms: 7.64, tokens_per_sec_per_gpu: 8050.4 },
    ],
  },
  {
    match: { hw: "gb300", variant: "flash", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    // Measured MTP (depth=3) mean acceptance length on this workload: 2.38 tokens / 4-token verify step.
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 44.9, tpot_ms: 2.42, tokens_per_sec_per_gpu: 498.5 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 93.8, tpot_ms: 3.92, tokens_per_sec_per_gpu: 2081.1 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 108.5, tpot_ms: 5.65, tokens_per_sec_per_gpu: 2945.6 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 530.0, tpot_ms: 8.11, tokens_per_sec_per_gpu: 7351.1 },
    ],
  },
  {
    match: { hw: "b300", variant: "nano", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 36.3, tpot_ms: 2.20, tokens_per_sec_per_gpu: 473.0 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 83.4, tpot_ms: 2.36, tokens_per_sec_per_gpu: 3745.1 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 179.3, tpot_ms: 2.47, tokens_per_sec_per_gpu: 6606.3 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 297.2, tpot_ms: 3.41, tokens_per_sec_per_gpu: 17415.3 },
    ],
  },
  {
    match: { hw: "b300", variant: "nano", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    // Measured MTP (depth=3) mean acceptance length on this workload: 2.12 tokens / 4-token verify step.
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 43.3, tpot_ms: 2.30, tokens_per_sec_per_gpu: 492.0 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 89.7, tpot_ms: 2.94, tokens_per_sec_per_gpu: 2681.6 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 186.7, tpot_ms: 3.62, tokens_per_sec_per_gpu: 4274.8 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 322.6, tpot_ms: 4.66, tokens_per_sec_per_gpu: 11019.8 },
    ],
  },
  {
    match: { hw: "b300", variant: "flash", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 41.7, tpot_ms: 2.69, tokens_per_sec_per_gpu: 221.0 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 112.6, tpot_ms: 3.33, tokens_per_sec_per_gpu: 1325.4 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 165.4, tpot_ms: 3.85, tokens_per_sec_per_gpu: 2171.4 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 413.1, tpot_ms: 6.14, tokens_per_sec_per_gpu: 5150.6 },
    ],
  },
  {
    match: { hw: "b300", variant: "flash", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
    sglang_version: "lmsysorg/sglang:mistral5",
    // Measured MTP (depth=3) mean acceptance length on this workload: 4.00 tokens / 4-token verify step.
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1 },
        ttft_ms: 56.7, tpot_ms: 1.88, tokens_per_sec_per_gpu: 308.2 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 8 },
        ttft_ms: 130.2, tpot_ms: 3.18, tokens_per_sec_per_gpu: 1290.2 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 16 },
        ttft_ms: 256.2, tpot_ms: 4.03, tokens_per_sec_per_gpu: 2011.6 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64 },
        ttft_ms: 414.4, tpot_ms: 5.98, tokens_per_sec_per_gpu: 4764.4 },
    ],
  },
];
