// FP8 on GB300 used four rounds of uncached, fixed-length streaming requests. Each speed row gives
// the prompt count per round and the geometric mean of burst-level measurements.
// Throughput includes both prompt and generated tokens, divided by four GPUs.
export const benchmarks = [
  {
    match: { hw: "gb300", quant: "fp8", spec: "off" },
    sglang_version: "lmsysorg/sglang:ling-3.3-flash",
    latencyPercentile: "Mean",
    notes: "4× GB300, TP4. Standard decoding. GSM8K ended with 1,315 stops and 4 length cutoffs. Measurements used a source build with 8,192-token prefill chunks, 32 running requests and a 0.90 static memory fraction. See [benchmark settings](#benchmarks-on-4×-gb300-at-tp4) for the workload and commands.",
    speed: [
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 1, num_prompts: 3 },
        ttft_ms: 193.2, tpot_ms: 7.642, tokens_per_sec_per_gpu: 93.675 },
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 8, num_prompts: 8 },
        ttft_ms: 425.9, tpot_ms: 10.155, tokens_per_sec_per_gpu: 546.825 },
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 16, num_prompts: 16 },
        ttft_ms: 659.4, tpot_ms: 12.480, tokens_per_sec_per_gpu: 872.55 },
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 32, num_prompts: 32 },
        ttft_ms: 973.2, tpot_ms: 16.134, tokens_per_sec_per_gpu: 1332.0 },
      { workload: { dataset: "Travel prompts", isl: 8192, osl: 512, max_concurrency: 1, num_prompts: 3 },
        ttft_ms: 264.7, tpot_ms: 7.687, tokens_per_sec_per_gpu: 518.925 },
      { workload: { dataset: "Travel prompts", isl: 8192, osl: 512, max_concurrency: 4, num_prompts: 4 },
        ttft_ms: 823.0, tpot_ms: 9.355, tokens_per_sec_per_gpu: 1552.95 },
      { workload: { dataset: "Travel prompts", isl: 32768, osl: 512, max_concurrency: 1, num_prompts: 3 },
        ttft_ms: 1024.1, tpot_ms: 7.724, tokens_per_sec_per_gpu: 1673.75 },
      { workload: { dataset: "Travel prompts", isl: 32768, osl: 512, max_concurrency: 4, num_prompts: 4 },
        ttft_ms: 2731.4, tpot_ms: 11.585, tokens_per_sec_per_gpu: 3844.75 },
    ],
    accuracy: { gsm8k_pct: 96.66, stop_rate_pct: 99.70 },
  },
  {
    match: { hw: "gb300", quant: "fp8", spec: "dspark" },
    sglang_version: "lmsysorg/sglang:ling-3.3-flash",
    latencyPercentile: "Mean",
    notes: "4× GB300, TP4. DSpark with a four-token block and five verification tokens. GSM8K ended with 1,316 stops and 3 length cutoffs. Measurements used a source build with 8,192-token prefill chunks, 32 running requests and a 0.90 static memory fraction. See [benchmark settings](#benchmarks-on-4×-gb300-at-tp4) for the workload and commands.",
    speed: [
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 1, num_prompts: 3 },
        ttft_ms: 207.0, tpot_ms: 4.561, tokens_per_sec_per_gpu: 151.275 },
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 8, num_prompts: 8 },
        ttft_ms: 442.6, tpot_ms: 7.515, tokens_per_sec_per_gpu: 694.125 },
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 16, num_prompts: 16 },
        ttft_ms: 688.0, tpot_ms: 9.349, tokens_per_sec_per_gpu: 1078.5 },
      { workload: { dataset: "Travel prompts", isl: 1024, osl: 512, max_concurrency: 32, num_prompts: 32 },
        ttft_ms: 996.9, tpot_ms: 12.551, tokens_per_sec_per_gpu: 1579.2 },
      { workload: { dataset: "Travel prompts", isl: 8192, osl: 512, max_concurrency: 1, num_prompts: 3 },
        ttft_ms: 279.1, tpot_ms: 4.355, tokens_per_sec_per_gpu: 868.7 },
      { workload: { dataset: "Travel prompts", isl: 8192, osl: 512, max_concurrency: 4, num_prompts: 4 },
        ttft_ms: 831.3, tpot_ms: 6.241, tokens_per_sec_per_gpu: 2106.725 },
      { workload: { dataset: "Travel prompts", isl: 32768, osl: 512, max_concurrency: 1, num_prompts: 3 },
        ttft_ms: 1060.7, tpot_ms: 4.530, tokens_per_sec_per_gpu: 2463.5 },
      { workload: { dataset: "Travel prompts", isl: 32768, osl: 512, max_concurrency: 4, num_prompts: 4 },
        ttft_ms: 2775.4, tpot_ms: 8.735, tokens_per_sec_per_gpu: 4541.875 },
    ],
    accuracy: { gsm8k_pct: 96.51, stop_rate_pct: 99.77 },
  },
  // MXFP4 rows are [input tokens, concurrency, P50 TTFT, P50 TPOT, total tokens/s/GPU].
  ...[
    {
      hw: "b300", spec: "off",
      accuracy: { gsm8k_pct: 95.91, stop_rate_pct: 99.01 },
      notes: "2× B300 TP2, standard. GSM8K had 1,306 stops and 13 length cutoffs. At concurrency 4, aggregate output was 329.321 tok/s at 8K and 227.062 tok/s at 32K.",
      rows: [
        [1024, 1, 283.616, 8.4716, 164.983],
        [1024, 8, 650.092, 11.4898, 937.398],
        [1024, 16, 798.315, 14.1623, 1518.970],
        [1024, 32, 1067.724, 17.4833, 2444.859],
        [8192, 1, 783.897, 8.5290, 841.504],
        [8192, 4, 986.837, 10.1972, 2799.225],
        [32768, 1, 1027.140, 8.5523, 3067.191],
        [32768, 4, 2906.820, 11.8779, 7379.506],
      ],
    },
    {
      hw: "b300", spec: "dspark",
      accuracy: { gsm8k_pct: 96.51, stop_rate_pct: 99.24 },
      notes: "2× B300 TP2, DSpark. GSM8K had 1,309 stops and 10 length cutoffs. Verify-weighted acceptance length was 4.25 tokens on six code and math prompts. At concurrency 4, aggregate output was 567.279 tok/s at 8K and 366.988 tok/s at 32K.",
      rows: [
        [1024, 1, 228.675, 4.2406, 316.194],
        [1024, 8, 678.551, 8.0392, 1214.091],
        [1024, 16, 618.788, 11.4141, 1822.302],
        [1024, 32, 1731.483, 12.3070, 2388.391],
        [8192, 1, 376.970, 3.3756, 2043.098],
        [8192, 4, 502.291, 5.3818, 4821.873],
        [32768, 1, 1034.389, 2.3642, 7327.013],
        [32768, 4, 2902.372, 5.1011, 11927.115],
      ],
    },
    {
      hw: "h200", spec: "off",
      accuracy: { gsm8k_pct: 95.91, stop_rate_pct: 99.17 },
      notes: "4× H200 TP4, standard. GSM8K had 1,308 stops and 11 length cutoffs. At concurrency 4, aggregate output was 299.298 tok/s at 8K and 174.581 tok/s at 32K.",
      rows: [
        [1024, 1, 255.988, 8.7186, 81.345],
        [1024, 8, 692.120, 11.4258, 467.881],
        [1024, 16, 978.777, 14.8907, 714.250],
        [1024, 32, 1421.117, 18.8820, 1106.810],
        [8192, 1, 432.007, 8.7380, 443.630],
        [8192, 4, 1395.273, 10.6429, 1272.016],
        [32768, 1, 1695.247, 8.7490, 1347.784],
        [32768, 4, 4555.712, 14.0176, 2836.934],
      ],
    },
    {
      hw: "h200", spec: "dspark",
      accuracy: { gsm8k_pct: 96.21, stop_rate_pct: 99.32 },
      notes: "4× H200 TP4, DSpark with block size 4 and 5 draft tokens. GSM8K had 1,310 stops and 9 length cutoffs. Verify-weighted acceptance length was 4.44 tokens on six code and math prompts. At concurrency 4, aggregate output was 463.805 tok/s at 8K and 224.180 tok/s at 32K. At concurrency 32, DSpark saturated max_running_requests=16, so TTFT includes queueing.",
      rows: [
        [1024, 1, 267.672, 2.4740, 249.268],
        [1024, 8, 1233.050, 9.1568, 515.352],
        [1024, 16, 1080.186, 11.2634, 829.545],
        [1024, 32, 6655.059, 11.4482, 913.224],
        [8192, 1, 508.317, 3.1269, 1029.013],
        [8192, 4, 838.764, 6.5965, 1971.173],
        [32768, 1, 1721.815, 2.4278, 2800.458],
        [32768, 4, 4611.902, 7.7162, 3642.918],
      ],
    },
  ].map(({ hw, spec, accuracy, notes, rows }) => ({
    match: { hw, quant: "mxfp4", spec },
    sglang_version: hw === "h200" ? "f190fac904ba" : "7097e20d9fc",
    latencyPercentile: "P50",
    notes: "The lmsysorg/sglang:ling-3.3-flash image uses nightly-dev-20261231-53c6433b with [sgl-project/sglang#63559](https://github.com/sgl-project/sglang/pull/63559). " +
      (hw === "h200"
        ? "On Hopper (SM90), SGLang selects Humming W4A8 automatically without extra flags or environment variables. We measured source build f190fac904ba with transformers==5.19.0, flashinfer==0.7.7 and humming-kernels==0.1.18."
        : "We measured a source build of SGLang 7097e20d9fc with the same MXFP4 changes, transformers==5.19.0 and --bf16-gemm-backend torch on B300 (SM103).") +
      " One sglang.benchmark.server_traffic --flush-cache sweep per layout and mode, N = 2 × C (two timed requests at C = 1). All 1,319 GSM8K questions used enable_thinking=false. " +
      notes + ` Throughput per GPU includes input and output. See [${hw.toUpperCase()} measurements](#${hw}-mxfp4-benchmarks).`,
    speed: rows.map(([isl, max_concurrency, ttft_ms, tpot_ms, tokens_per_sec_per_gpu]) => ({
      workload: { dataset: "Travel prompts", isl, osl: 512, max_concurrency, num_prompts: 2 * max_concurrency },
      ttft_ms, tpot_ms, tokens_per_sec_per_gpu,
    })),
    accuracy,
  })),
];
