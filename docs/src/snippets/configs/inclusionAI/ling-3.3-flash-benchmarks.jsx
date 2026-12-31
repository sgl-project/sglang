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
      accuracy: { gsm8k_pct: 96.13, stop_rate_pct: 99.09 },
      notes: "4× H200 TP4, standard. GSM8K had 1,307 stops and 12 length cutoffs. At concurrency 4, aggregate output was 236.784 tok/s at 8K and 148.047 tok/s at 32K.",
      rows: [
        [1024, 1, 225.236, 10.4881, 68.668],
        [1024, 8, 724.214, 15.3978, 357.030],
        [1024, 16, 1028.020, 19.9171, 546.627],
        [1024, 32, 1539.503, 25.9358, 829.371],
        [8192, 1, 485.852, 10.5175, 370.856],
        [8192, 4, 1571.858, 13.8338, 1006.332],
        [32768, 1, 1903.202, 10.5236, 1141.635],
        [32768, 4, 5118.428, 17.0316, 2405.767],
      ],
    },
    {
      hw: "h200", spec: "dspark",
      accuracy: { gsm8k_pct: 96.06, stop_rate_pct: 99.32 },
      notes: "4× H200 TP4, DSpark. GSM8K had 1,310 stops and 9 length cutoffs. Verify-weighted acceptance length was 4.39 tokens on six code and math prompts. At concurrency 4, aggregate output was 381.907 tok/s at 8K and 210.914 tok/s at 32K. At concurrency 32, DSpark saturated max_running_requests=16, so TTFT includes queueing.",
      rows: [
        [1024, 1, 244.020, 5.7525, 120.289],
        [1024, 8, 724.654, 10.7597, 469.921],
        [1024, 16, 790.133, 14.2075, 699.667],
        [1024, 32, 8125.328, 14.3169, 720.623],
        [8192, 1, 517.698, 3.1225, 1024.188],
        [8192, 4, 696.426, 8.8569, 1623.103],
        [32768, 1, 1915.878, 3.0277, 2396.990],
        [32768, 4, 5142.745, 8.9146, 3427.360],
      ],
    },
  ].map(({ hw, spec, accuracy, notes, rows }) => ({
    match: { hw, quant: "mxfp4", spec },
    sglang_version: hw === "h200" ? "e807fc13d71" : "7097e20d9fc",
    latencyPercentile: "P50",
    notes: "The lmsysorg/sglang:ling-3.3-flash image uses nightly-dev-20261231-53c6433b with [sgl-project/sglang#63559](https://github.com/sgl-project/sglang/pull/63559). " +
      (hw === "h200"
        ? "We measured SGLang 7097e20d9fc plus #63559 (e807fc13d71) from source with transformers==5.19.0 and flashinfer==0.7.7. SM90 CUTLASS W4A16 pads the per-rank expert width from 320 to 384."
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
