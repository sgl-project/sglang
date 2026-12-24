// DFly2.1 speed rows use a running request limit of 128 for High-Throughput
// and the SGLang default of 48 for Low-Latency.
// The card shows total input + output per GPU. Notes give aggregate output.
export const benchmarks = [
  // B300
  {
    match: { hw: "b300", variant: "hy4.1-flash", quant: "bf16", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.00 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 214.32, tpot_ms: 3.12, tokens_per_sec_per_gpu: 903.84 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 712.65, tpot_ms: 8.47, tokens_per_sec_per_gpu: 9226.01 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 3223.82, tpot_ms: 10.99, tokens_per_sec_per_gpu: 10757.08 / 4,
      },
    ],
    notes: "GSM8K 186/200. TP4 output at c=1, 32 and 64 was 301.28, 3,075.34 and 3,585.69 tok/s. At 16384/512 and c=8, output was 744.95 tok/s with TTFT p50 786.48 ms and TPOT p50/p99 8.19 / 12.37 ms.",
  },
  {
    match: { hw: "b300", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.50 },
    notes: "187/200 correct. The B300 INT4 run used the Triton W4A16 MoE fallback. Serving sweep pending.",
  },
  {
    match: { hw: "b300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "high-throughput" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 95.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 213.59, tpot_ms: 2.81, tokens_per_sec_per_gpu: 965.397520790525 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 748.73, tpot_ms: 6.31, tokens_per_sec_per_gpu: 11813.87928288488 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 1507.66, tpot_ms: 7.47, tokens_per_sec_per_gpu: 17603.217677095363 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 128, num_prompts: 256 },
        ttft_ms: 2251.21, tpot_ms: 11.50, tokens_per_sec_per_gpu: 23397.763556358583 / 4,
      },
    ],
    notes: "GSM8K 191/200. TP4 output at c=1/32/64/96/128 was 321.80, 3,937.96, 5,867.74, 6,960.28, 7,799.25 tok/s (+8.7% over non-speculative serving at c=128). A separate 16384/512 run at c=8 with a 64-request limit reached 687.88 tok/s. HiCache L2 restored 7/7 passkeys and reduced 4×8K multi-turn TTFT p50 by 1.94×.",
  },
  {
    match: { hw: "b300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 95.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 836.66, tpot_ms: 5.69, tokens_per_sec_per_gpu: 12439.43 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 2981.12, tpot_ms: 9.34, tokens_per_sec_per_gpu: 13097.36 / 4,
      },
    ],
    notes: "GSM8K 191/200. TP4 output at c=32 and 64 was 4,146.48 and 4,365.79 tok/s. Low-Latency uses the default limit of 48 running requests.",
  },
  // GB300
  {
    match: { hw: "gb300", variant: "hy4.1-flash", quant: "bf16", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.00 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 223.98, tpot_ms: 2.94, tokens_per_sec_per_gpu: 945.61 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 649.48, tpot_ms: 8.64, tokens_per_sec_per_gpu: 9320.51 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 3307.69, tpot_ms: 11.25, tokens_per_sec_per_gpu: 10792.93 / 4,
      },
    ],
    notes: "GSM8K 186/200 and 10/10 vision cases. TP4 output at c=1, 32 and 64 was 315.20, 3,106.84 and 3,597.64 tok/s. At 16384/512 and c=8, output was 773.26 tok/s with TTFT p50 835.82 ms and TPOT p50/p99 7.55 / 11.44 ms.",
  },
  {
    match: { hw: "gb300", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.00 },
    notes: "186/200 correct and 9/10 vision cases. One vision response reached the token limit. The Triton W4A16 serving sweep is pending.",
  },
  {
    match: { hw: "gb300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "high-throughput" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 95.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 228.92, tpot_ms: 2.85, tokens_per_sec_per_gpu: 967.04 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 746.77, tpot_ms: 5.90, tokens_per_sec_per_gpu: 12101.56 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 1143.24, tpot_ms: 7.81, tokens_per_sec_per_gpu: 17870.0 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 128, num_prompts: 256 },
        ttft_ms: 1977.92, tpot_ms: 11.43, tokens_per_sec_per_gpu: 23868.23 / 4,
      },
    ],
    notes: "GSM8K 191/200 and 10/10 vision cases. TP4 output at c=1/32/64/96/128 was 322.35, 4,033.85, 5,956.67, 7,092.38, 7,956.08 tok/s (+10.9% over non-speculative serving at c=128). Single-node 1P1D TP2+TP2 at c=32 reached 3,584.18 output tok/s with TTFT p50 1,010.13 ms and TPOT p50/p99 5.98 / 8.11 ms.",
  },
  {
    match: { hw: "gb300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 95.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 236.21, tpot_ms: 2.76, tokens_per_sec_per_gpu: 996.25 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 665.76, tpot_ms: 6.50, tokens_per_sec_per_gpu: 11467.10 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 2898.04, tpot_ms: 8.94, tokens_per_sec_per_gpu: 13252.79 / 4,
      },
    ],
    notes: "GSM8K 191/200 and 10/10 vision cases. TP4 output at c=1, 32 and 64 was 332.08, 3,822.37 and 4,417.60 tok/s. At 16384/512 and c=8, output was 847.11 tok/s with TTFT p50 1,264.85 ms and TPOT p50/p99 6.28 / 11.09 ms.",
  },
  // H200
  {
    match: { hw: "h200", variant: "hy4.1-flash", quant: "bf16", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 194.05, tpot_ms: 3.94, tokens_per_sec_per_gpu: 719.38 / 8,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 503.18, tpot_ms: 9.87, tokens_per_sec_per_gpu: 7740.58 / 8,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 3159.66, tpot_ms: 13.28, tokens_per_sec_per_gpu: 9239.30 / 8,
      },
    ],
    notes: "187/200 correct with DFly v2 (mean acceptance length 3.57). Without DFly, the score was 191/200 (95.50%). TP8 output at c=1, 32 and 64 was 239.79, 2,580.19 and 3,079.77 tok/s. At 16384/512 and c=8 it was 561.73 tok/s.",
  },
  {
    match: { hw: "h200", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 253.06, tpot_ms: 4.25, tokens_per_sec_per_gpu: 661.61 / 8,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 544.65, tpot_ms: 9.61, tokens_per_sec_per_gpu: 8154.23 / 8,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 3327.22, tpot_ms: 13.63, tokens_per_sec_per_gpu: 9166.80 / 8,
      },
    ],
    notes: "187/200 correct with DFly v2 (mean acceptance length 3.52). Without DFly, the score was 188/200 (94.00%). Uses Hopper SM90 CUTLASS W4A8 MoE (TP8 EP2). Output at c=1, 32 and 64 was 220.54, 2,718.08 and 3,055.60 tok/s. At 16384/512 and c=8 it was 506.90 tok/s.",
  },
];
