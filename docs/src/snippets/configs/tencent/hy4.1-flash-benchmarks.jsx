// B300 NVFP4 speed rows use --max-running-requests 64. All other speed
// rows use the DFly2.1 default limit of 48.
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
        ttft_ms: 192.26, tpot_ms: 4.26, tokens_per_sec_per_gpu: 688.50 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 435.80, tpot_ms: 10.64, tokens_per_sec_per_gpu: 7345.28 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 3185.66, tpot_ms: 13.65, tokens_per_sec_per_gpu: 9000.61 / 4,
      },
    ],
    notes: "186/200 correct. TP4 output at c=1, 32 and 64 was 229.50, 2,448.43 and 3,000.20 tok/s. At 16384/512 and c=8 it was 675.76 tok/s.",
  },
  {
    match: { hw: "b300", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.50 },
    notes: "187/200 correct. The B300 INT4 run used the Triton W4A16 MoE fallback. Serving sweep pending.",
  },
  {
    match: { hw: "b300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 95.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 198.97, tpot_ms: 2.59, tokens_per_sec_per_gpu: 1057.91 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 631.08, tpot_ms: 6.15, tokens_per_sec_per_gpu: 12203.18 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 1154.41, tpot_ms: 7.75, tokens_per_sec_per_gpu: 18338.72 / 4,
      },
    ],
    notes: "GSM8K: 191/200 correct. The 4×B300 NVFP4 speed rows used TP4 with `--max-running-requests 64`. Mean output over two trials was 352.63, 4,067.73, and 6,112.90 tok/s at c=1, 32, and 64, respectively. HiCache L2 restored 7/7 passkeys and reduced 4×8K multi-turn TTFT p50 by 1.94×.",
  },
  // GB300
  {
    match: { hw: "gb300", variant: "hy4.1-flash", quant: "bf16", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.00 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 225.91, tpot_ms: 3.35, tokens_per_sec_per_gpu: 829.47 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 708.64, tpot_ms: 8.51, tokens_per_sec_per_gpu: 9305.16 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 3168.74, tpot_ms: 11.53, tokens_per_sec_per_gpu: 10614.75 / 4,
      },
    ],
    notes: "186/200 correct and 10/10 vision cases. TP4 output at c=1, 32 and 64 was 276.49, 3,101.72 and 3,538.25 tok/s. At 16384/512 and c=8 it was 662.83 tok/s.",
  },
  {
    match: { hw: "gb300", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 93.00 },
    notes: "186/200 correct and 9/10 vision cases. One vision response reached the token limit. The Triton W4A16 serving sweep is pending.",
  },
  {
    match: { hw: "gb300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "low-latency" },
    sglang_version: "lmsysorg/sglang:hy4.1-flash",
    accuracy: { gsm8k_200_pct: 95.50 },
    speed: [
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 1, num_prompts: 4 },
        ttft_ms: 254.79, tpot_ms: 3.03, tokens_per_sec_per_gpu: 900.81 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 32, num_prompts: 64 },
        ttft_ms: 704.98, tpot_ms: 6.47, tokens_per_sec_per_gpu: 11704.92 / 4,
      },
      {
        workload: { dataset: "random", isl: 2048, osl: 1024, max_concurrency: 64, num_prompts: 128 },
        ttft_ms: 3090.22, tpot_ms: 9.61, tokens_per_sec_per_gpu: 12718.39 / 4,
      },
    ],
    notes: "191/200 correct and 10/10 vision cases. TP4 output at c=1, 32 and 64 was 300.27, 3,901.64 and 4,239.46 tok/s. At 16384/512 and c=8 it was 915.33 tok/s. At 2048/1024, `--max-running-requests 64` reached 6,038.19 tok/s at c=64. Single-node 1P1D TP2+TP2 reached 3,644.36 tok/s at c=32 (p99 TPOT 8.49 ms).",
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
    notes: "187/200 correct with DFly v2 (mean acceptance length 3.57; Balanced scored 191/200, 95.50%). TP8 output at c=1, 32 and 64 was 239.79, 2,580.19 and 3,079.77 tok/s. At 16384/512 and c=8 it was 561.73 tok/s.",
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
    notes: "187/200 correct with DFly v2 (mean acceptance length 3.52; Balanced scored 188/200, 94.00%). Uses Hopper SM90 CUTLASS W4A8 MoE (TP8 EP2). Output at c=1, 32 and 64 was 220.54, 2,718.08 and 3,055.60 tok/s. At 16384/512 and c=8 it was 506.90 tok/s.",
  },
];
