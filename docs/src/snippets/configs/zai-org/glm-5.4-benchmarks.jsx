// GLM-5.4 measurements by deployment selection (P50 latency). Notes identify separate accuracy runs.
// `tokens_per_sec_per_gpu` = total (input + output) tokens/s divided by total deployment GPUs
// (4 GPUs for single-tray 4x GB300; 8 GPUs for 8x B300, 2x4 GB300, and 8x H200).

export const benchmarks = [
  // ==================== 8x B300 Single Node & Co-Hosted 4P+4D PD (MXFP8) ====================
  {
    match: { hw: "b300", quant: "mxfp8", pdMode: "single", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 32 }, ttft_ms: 77.5, tpot_ms: 2.01, tokens_per_sec_per_gpu: 262.3 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 128, num_prompts: 384 }, ttft_ms: 2319.2, tpot_ms: 18.71, tokens_per_sec_per_gpu: 2676.2 },
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 64, num_prompts: 192 }, ttft_ms: 10551.9, tpot_ms: 28.19, tokens_per_sec_per_gpu: 2659.4 },
    ],
    accuracy: { gsm8k_pct: 97.42 },
    notes: "8x B300 TP8 MXFP8 (32K breakable prefill graphs, MTP 3/1/4, random prompts with --flush-cache): 419.7 output tok/s at C=1 and 4,282.0 output tok/s at 1K/256 C=128. Full GSM8K 97.42% (1,285/1,319, 100% natural stop).",
  },
  {
    match: { hw: "b300", quant: "mxfp8", pdMode: "single", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 1536 }, ttft_ms: 30116.2, tpot_ms: 121.57, tokens_per_sec_per_gpu: 8421.9 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 72473.1, tpot_ms: 102.06, tokens_per_sec_per_gpu: 7257.0 },
    ],
    accuracy: { gsm8k_pct: 97.50 },
    notes: "8x B300 DEP8 + MegaMoE MXFP8 (MTP 5/1/6, 128 GB/rank host HiCache write-back, behind sgl-router --dp-aware with 1800s timeouts and --disable-circuit-breaker on 32K/2K; random prompts with --flush-cache): 3,963.3 output tok/s at 8K/512 C=768 and 3,415.1 output tok/s at 32K/2048 C=512. Full GSM8K 97.50% (1,286/1,319, 100% natural stop).",
  },
  {
    match: { hw: "b300", quant: "mxfp8", pdMode: "single", strategy: "long-context" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 32768, osl: 512, max_concurrency: 1, num_prompts: 8 }, ttft_ms: 624.7, tpot_ms: 3.21, tokens_per_sec_per_gpu: 1835.3 },
      { workload: { dataset: "random", isl: 32768, osl: 512, max_concurrency: 64, num_prompts: 192 }, ttft_ms: 17587.9, tpot_ms: 44.88, tokens_per_sec_per_gpu: 6351.8 },
      { workload: { dataset: "random", isl: 131072, osl: 512, max_concurrency: 8, num_prompts: 24 }, ttft_ms: 10865.3, tpot_ms: 19.72, tokens_per_sec_per_gpu: 6293.2 },
    ],
    accuracy: { gsm8k_pct: 97.42, ruler2_256k_pct: 94.58 },
    notes: "8x B300 TP8 + PCP8 MXFP8 (32K breakable prefill graphs, MTP 5/1/6, 128 GB/rank host HiCache write-back, random prompts with --flush-cache). RULER2 256K 94.58% (n=120, 100% stop); 991,232-token 3-needle exact recall 3/3 (stop, 49.05 s TTFT).",
  },
  {
    match: { hw: "b300", quant: "mxfp8", pdMode: "prefill", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 98563.9, tpot_ms: 8.09, tokens_per_sec_per_gpu: 5255.7 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 384, num_prompts: 768 }, ttft_ms: 301857.5, tpot_ms: 7.90, tokens_per_sec_per_gpu: 5013.0 },
    ],
    accuracy: { gsm8k_pct: 97.35 },
    notes: "Co-hosted 8x B300 NIXL PD: 4P (GPUs 0-3, 16K chunked prefill + PCP4, 128 GB/rank HiCache write-back) + 4D (GPUs 4-7, DEP4 + MegaMoE, MTP 5/1/6) across all 8 GPUs (random prompts with --flush-cache): 2,473.3 output tok/s at 8K/512 C=512 and 2,359.1 output tok/s at 32K/2048 C=384. Full GSM8K 97.35% (1,284/1,319, 100% natural stop).",
  },
  {
    match: { hw: "b300", quant: "mxfp8", pdMode: "decode", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 98563.9, tpot_ms: 8.09, tokens_per_sec_per_gpu: 5255.7 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 384, num_prompts: 768 }, ttft_ms: 301857.5, tpot_ms: 7.90, tokens_per_sec_per_gpu: 5013.0 },
    ],
    accuracy: { gsm8k_pct: 97.35 },
    notes: "Paired co-hosted 8x B300 NIXL PD: 4P (GPUs 0-3) + 4D (GPUs 4-7, DEP4 + MegaMoE) end-to-end throughput per GPU across all 8 GPUs via sgl-router (random prompts with --flush-cache).",
  },
  {
    match: { hw: "b300", quant: "mxfp8", pdMode: "prefill", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 32 }, ttft_ms: 122.5, tpot_ms: 2.04, tokens_per_sec_per_gpu: 233.7 },
      { workload: { dataset: "random", isl: 131072, osl: 512, max_concurrency: 16, num_prompts: 48 }, ttft_ms: 55248.0, tpot_ms: 2.11, tokens_per_sec_per_gpu: 4665.6 },
    ],
    accuracy: { gsm8k_pct: 97.50 },
    notes: "Co-hosted 8x B300 NIXL PD: 4P (GPUs 0-3, 16K chunked prefill + PCP4, 128 GB/rank HiCache write-back) + 4D (GPUs 4-7, TP4, decode CG=192, MTP 5/1/6) across all 8 GPUs (random prompts with --flush-cache). Full GSM8K 97.50% (1,286/1,319, 100% natural stop).",
  },
  {
    match: { hw: "b300", quant: "mxfp8", pdMode: "decode", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 32 }, ttft_ms: 122.5, tpot_ms: 2.04, tokens_per_sec_per_gpu: 233.7 },
      { workload: { dataset: "random", isl: 131072, osl: 512, max_concurrency: 16, num_prompts: 48 }, ttft_ms: 55248.0, tpot_ms: 2.11, tokens_per_sec_per_gpu: 4665.6 },
    ],
    accuracy: { gsm8k_pct: 97.50 },
    notes: "Paired co-hosted 8x B300 NIXL PD: 4P (GPUs 0-3) + 4D (GPUs 4-7, TP4) end-to-end throughput per GPU across all 8 GPUs via sgl-router (random prompts with --flush-cache).",
  },

  // ==================== 8x B300 NVFP4 ====================
  {
    match: { hw: "b300", quant: "nvfp4", pdMode: "single", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose", isl: 1024, osl: 512, max_concurrency: 1, num_prompts: 4 }, ttft_ms: 75.0, tpot_ms: 1.54, tokens_per_sec_per_gpu: 219.3 },
      { workload: { dataset: "prose", isl: 1024, osl: 512, max_concurrency: 32, num_prompts: 64 }, ttft_ms: 942.4, tpot_ms: 5.06, tokens_per_sec_per_gpu: 1721.1 },
    ],
    accuracy: { gsm8k_pct: 97.73, terminal_bench_21_pct: 71.91 },
    notes: "8x B300 TP8. Speed used five MTP steps. Full GSM8K used three. Terminal-Bench 2.1 scored 64 of 89 tasks.",
  },
  {
    match: { hw: "b300", quant: "nvfp4", pdMode: "single", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 768 }, ttft_ms: 3209.1, tpot_ms: 20.92, tokens_per_sec_per_gpu: 57819.8 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 512 }, ttft_ms: 6383.9, tpot_ms: 18.52, tokens_per_sec_per_gpu: 44300.4 },
    ],
    accuracy: { gsm8k_pct: 97.12, aime25_pct: 90.83 },
    notes: "8x B300 DEP8. Speed used five MTP steps. Full GSM8K and AIME25 (four runs) used three.",
  },
  {
    match: { hw: "b300", quant: "nvfp4", pdMode: "single", strategy: "long-context" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (non-periodic)", isl: 991232, osl: 64, max_concurrency: 1, num_prompts: 2 }, ttft_ms: 26480.2, tpot_ms: 5.51, tokens_per_sec_per_gpu: 4185.8 },
    ],
    notes: "8x B300 TP8 with PCP8 and 128 GB of host HiCache per rank.",
  },
  {
    match: { hw: "b300", quant: "nvfp4", pdMode: "prefill", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 768 }, ttft_ms: 8588.0, tpot_ms: 9.79, tokens_per_sec_per_gpu: 30667.9 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 512 }, ttft_ms: 10267.2, tpot_ms: 12.02, tokens_per_sec_per_gpu: 36062.2 },
    ],
    notes: "8x B300 with DEP4 decode and decode radix caching enabled. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },
  {
    match: { hw: "b300", quant: "nvfp4", pdMode: "decode", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 768 }, ttft_ms: 8588.0, tpot_ms: 9.79, tokens_per_sec_per_gpu: 30667.9 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 512 }, ttft_ms: 10267.2, tpot_ms: 12.02, tokens_per_sec_per_gpu: 36062.2 },
    ],
    notes: "8x B300 with DEP4 decode and decode radix caching enabled. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },
  {
    match: { hw: "b300", quant: "nvfp4", pdMode: "prefill", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 131072, osl: 512, max_concurrency: 16, num_prompts: 16 }, ttft_ms: 6705.4, tpot_ms: 2.67, tokens_per_sec_per_gpu: 20069.5 },
    ],
    notes: "8x B300 with TP4 decode. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },
  {
    match: { hw: "b300", quant: "nvfp4", pdMode: "decode", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 131072, osl: 512, max_concurrency: 16, num_prompts: 16 }, ttft_ms: 6705.4, tpot_ms: 2.67, tokens_per_sec_per_gpu: 20069.5 },
    ],
    notes: "8x B300 with TP4 decode. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },

  // ==================== 4x GB300 Single Tray (4 GPUs, MXFP8) ====================
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "single", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 1, num_prompts: 16 }, ttft_ms: 402.1, tpot_ms: 2.12, tokens_per_sec_per_gpu: 1429.5 },
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 256, num_prompts: 512 }, ttft_ms: 66450.0, tpot_ms: 67.08, tokens_per_sec_per_gpu: 5098.1 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 128, num_prompts: 256 }, ttft_ms: 198564.2, tpot_ms: 30.39, tokens_per_sec_per_gpu: 4094.5 },
    ],
    accuracy: { gsm8k_pct: 97.57 },
    notes: "Single-tray 4x GB300 TP4 MXFP8 (32K breakable prefill graphs, decode CG=256, MTP 5/1/6, 576 GB Grace HiCache write-back, random prompts with --flush-cache): 1,199.6 output tok/s at 8K/512 C=256 and 963.4 output tok/s at 32K/2048 C=128. Full GSM8K 97.57% (1,287/1,319, 100% natural stop).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "single", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 74391.1, tpot_ms: 87.37, tokens_per_sec_per_gpu: 8533.4 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 384, num_prompts: 768 }, ttft_ms: 688615.9, tpot_ms: 58.41, tokens_per_sec_per_gpu: 3696.4 },
    ],
    accuracy: { gsm8k_pct: 97.27 },
    notes: "Single-tray 4x GB300 DEP4 + MegaMoE MXFP8 (MTP 5/1/6, decode CG=128, 576 GB Grace HiCache write-back, behind sgl-router --dp-aware with 1800s timeouts and --disable-circuit-breaker on 32K/2K; random prompts with --flush-cache): 2,007.9 output tok/s at 8K/512 C=512 and 869.7 output tok/s at 32K/2048 C=384. Full GSM8K 97.27% (1,283/1,319, 100% natural stop).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "single", strategy: "long-context" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 32768, osl: 512, max_concurrency: 1, num_prompts: 8 }, ttft_ms: 881.7, tpot_ms: 12.78, tokens_per_sec_per_gpu: 1120.4 },
      { workload: { dataset: "random", isl: 32768, osl: 512, max_concurrency: 64, num_prompts: 192 }, ttft_ms: 51812.2, tpot_ms: 53.62, tokens_per_sec_per_gpu: 6494.2 },
    ],
    accuracy: { gsm8k_pct: 97.80, ruler2_256k_pct: 90.00 },
    notes: "Single-tray 4x GB300 TP4 + PCP4 MXFP8 (16K prefill chunks/graphs, mem-fraction-static 0.89, 1.09M Full KV slots, 576 GB Grace HiCache write-back, random prompts with --flush-cache). RULER2 256K 90.00% (n=120, 118/120 natural stop + 2 at 32K cap); 991,232-token 3-needle exact recall 3/3 (stop, 59.96 s TTFT).",
  },

  // ==================== 4x GB300 NVFP4 ====================
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "single", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose", isl: 8192, osl: 512, max_concurrency: 1, num_prompts: 4 }, ttft_ms: 412.2, tpot_ms: 1.98, tokens_per_sec_per_gpu: 1512.7 },
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 256, num_prompts: 256 }, ttft_ms: 12403.6, tpot_ms: 34.70, tokens_per_sec_per_gpu: 18125.8 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 128, num_prompts: 128 }, ttft_ms: 22113.8, tpot_ms: 21.52, tokens_per_sec_per_gpu: 16656.6 },
    ],
    notes: "4x GB300 TP4 with MTP 5/1/6 and 144 GB of host HiCache per rank.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "single", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 768 }, ttft_ms: 10756.4, tpot_ms: 41.36, tokens_per_sec_per_gpu: 48949.2 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 384, num_prompts: 384 }, ttft_ms: 19814.2, tpot_ms: 23.85, tokens_per_sec_per_gpu: 48072.3 },
    ],
    notes: "4x GB300 DEP4 with MegaMoE and MTP 5/1/6.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "single", strategy: "long-context" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (77% L2 prefix)", isl: 131072, osl: 256, max_concurrency: 4, num_prompts: 6 }, ttft_ms: 2105.9, tpot_ms: 3.87, tokens_per_sec_per_gpu: 24745.1 },
    ],
    notes: "4x GB300 TP4 with PCP4 and MTP 5/1/6.",
  },

  // ==================== 2x4 GB300 Multi-Node & Cross-Tray PD (8 GPUs, MXFP8) ====================
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "multi", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 32 }, ttft_ms: 84.4, tpot_ms: 1.56, tokens_per_sec_per_gpu: 306.5 },
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 64, num_prompts: 192 }, ttft_ms: 1242.1, tpot_ms: 10.69, tokens_per_sec_per_gpu: 2310.5 },
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 64, num_prompts: 192 }, ttft_ms: 9484.2, tpot_ms: 27.01, tokens_per_sec_per_gpu: 2825.8 },
    ],
    accuracy: { gsm8k_pct: 97.42 },
    notes: "2x4 GB300 MNNVL TP8 MXFP8 (16K prefill graphs, decode CG=192, MTP 5/1/6, random prompts with --flush-cache): 490.3 output tok/s at C=1 and 3,696.8 output tok/s at 1K/256 C=64. Full GSM8K 97.42% (1,285/1,319, 100% natural stop).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "multi", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 1536 }, ttft_ms: 28015.5, tpot_ms: 97.20, tokens_per_sec_per_gpu: 9871.9 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 79807.9, tpot_ms: 66.24, tokens_per_sec_per_gpu: 9516.2 },
    ],
    accuracy: { gsm8k_pct: 97.27 },
    notes: "2x4 GB300 MNNVL DEP8 + MegaMoE MXFP8 (MTP 5/1/6, decode CG=128 / R=1024, 144 GB/rank Grace HiCache write-back, direct sgl-router --dp-aware with 1800s timeouts and --disable-circuit-breaker; random prompts with --flush-cache): 4,645.6 output tok/s at 8K/512 C=768 and 4,478.2 output tok/s at 32K/2048 C=512. Full GSM8K 97.27% (1,283/1,319, 100% natural stop).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "multi", strategy: "long-context" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 32768, osl: 128, max_concurrency: 16, num_prompts: 64 }, ttft_ms: 4476.9, tpot_ms: 31.97, tokens_per_sec_per_gpu: 7697.1 },
      { workload: { dataset: "random", isl: 131072, osl: 128, max_concurrency: 4, num_prompts: 16 }, ttft_ms: 5608.5, tpot_ms: 25.35, tokens_per_sec_per_gpu: 7463.3 },
    ],
    accuracy: { gsm8k_pct: 97.65, ruler2_256k_pct: 90.48 },
    notes: "2x4 GB300 MNNVL TP8 + PCP8 MXFP8 (32K breakable prefill graphs, MTP 5/1/6, 144 GB/rank Grace HiCache write-back, random prompts with --flush-cache). RULER2 256K 90.48% (n=120, 100% stop); 991,232-token 3-needle exact recall 3/3 (stop, 46.93 s TTFT).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "prefill", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 32 }, ttft_ms: 127.1, tpot_ms: 2.04, tokens_per_sec_per_gpu: 231.3 },
      { workload: { dataset: "random", isl: 262144, osl: 512, max_concurrency: 16, num_prompts: 48 }, ttft_ms: 97834.2, tpot_ms: 2.14, tokens_per_sec_per_gpu: 5304.5 },
    ],
    accuracy: { gsm8k_pct: 97.42 },
    notes: "2x4 GB300 Mooncake RDMA PD: 4P (tray 0, 16K prefill graphs, 144 GB/rank Grace HiCache write-back) + 4D (tray 1, TP4, decode CG=192, MTP 5/1/6) across all 8 GPUs (active-rail IB binding on dual-port fabric; random prompts with --flush-cache). Full GSM8K 97.42% (1,285/1,319, 100% natural stop).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "decode", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 32 }, ttft_ms: 127.1, tpot_ms: 2.04, tokens_per_sec_per_gpu: 231.3 },
      { workload: { dataset: "random", isl: 262144, osl: 512, max_concurrency: 16, num_prompts: 48 }, ttft_ms: 97834.2, tpot_ms: 2.14, tokens_per_sec_per_gpu: 5304.5 },
    ],
    accuracy: { gsm8k_pct: 97.42 },
    notes: "Paired 2x4 GB300 Mooncake RDMA PD: 4P (tray 0) + 4D (tray 1, TP4) end-to-end throughput per GPU across all 8 GPUs via sgl-router (random prompts with --flush-cache).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "prefill", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 80114.2, tpot_ms: 8.21, tokens_per_sec_per_gpu: 6367.8 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 328932.9, tpot_ms: 8.10, tokens_per_sec_per_gpu: 6061.8 },
    ],
    accuracy: { gsm8k_pct: 97.27 },
    notes: "2x4 GB300 Mooncake RDMA PD: 4P (tray 0, 16K prefill graphs, 144 GB/rank Grace HiCache write-back) + 4D (tray 1, DEP4 + MegaMoE, decode CG=128, MTP 5/1/6) across all 8 GPUs (active-rail IB binding and SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=900; random prompts with --flush-cache): 2,996.6 output tok/s at 8K/512 C=512 and 2,852.6 output tok/s at 32K/2048 C=512. Full GSM8K 97.27% (1,283/1,319, 100% natural stop).",
  },
  {
    match: { hw: "gb300", quant: "mxfp8", pdMode: "decode", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 512, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 80114.2, tpot_ms: 8.21, tokens_per_sec_per_gpu: 6367.8 },
      { workload: { dataset: "random", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 1024 }, ttft_ms: 328932.9, tpot_ms: 8.10, tokens_per_sec_per_gpu: 6061.8 },
    ],
    accuracy: { gsm8k_pct: 97.27 },
    notes: "Paired 2x4 GB300 Mooncake RDMA PD: 4P (tray 0) + 4D (tray 1, DEP4 + MegaMoE) end-to-end throughput per GPU across all 8 GPUs via sgl-router (random prompts with --flush-cache).",
  },

  // ==================== 2x4 GB300 NVFP4 ====================
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "multi", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 4 }, ttft_ms: 77.3, tpot_ms: 2.35, tokens_per_sec_per_gpu: 215.9 },
    ],
    accuracy: { terminal_bench_21_pct: 77.53 },
    notes: "2x4 GB300 TP8 with 16K prefill graphs. Terminal-Bench 2.1 passed 69 of 89 tasks.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "multi", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 768 }, ttft_ms: 2186.7, tpot_ms: 24.05, tokens_per_sec_per_gpu: 55157.8 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 512 }, ttft_ms: 4896.2, tpot_ms: 19.23, tokens_per_sec_per_gpu: 48845.3 },
    ],
    notes: "2x4 GB300 DEP8 with DP-aware routing and MTP 5/1/6.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "multi", strategy: "long-context" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose", isl: 968000, osl: 32, max_concurrency: 1, num_prompts: 2 }, ttft_ms: 21899.5, tpot_ms: 7.42, tokens_per_sec_per_gpu: 5373.9 },
    ],
    notes: "2x4 GB300 TP8 with PCP8 and 16K prefill graphs.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "prefill", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 131072, osl: 512, max_concurrency: 16, num_prompts: 16 }, ttft_ms: 6029.1, tpot_ms: 2.73, tokens_per_sec_per_gpu: 22436.5 },
    ],
    notes: "2x4 GB300 with TP4 decode. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "decode", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 131072, osl: 512, max_concurrency: 16, num_prompts: 16 }, ttft_ms: 6029.1, tpot_ms: 2.73, tokens_per_sec_per_gpu: 22436.5 },
    ],
    notes: "2x4 GB300 with TP4 decode. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "prefill", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 768 }, ttft_ms: 3871.7, tpot_ms: 15.36, tokens_per_sec_per_gpu: 47768.4 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 512 }, ttft_ms: 6974.4, tpot_ms: 9.91, tokens_per_sec_per_gpu: 31608.6 },
    ],
    notes: "2x4 GB300 with DEP4 decode. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },
  {
    match: { hw: "gb300", quant: "nvfp4", pdMode: "decode", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "prose (80% prefix)", isl: 8192, osl: 512, max_concurrency: 768, num_prompts: 768 }, ttft_ms: 3871.7, tpot_ms: 15.36, tokens_per_sec_per_gpu: 47768.4 },
      { workload: { dataset: "prose (80% prefix)", isl: 32768, osl: 2048, max_concurrency: 512, num_prompts: 512 }, ttft_ms: 6974.4, tpot_ms: 9.91, tokens_per_sec_per_gpu: 31608.6 },
    ],
    notes: "2x4 GB300 with DEP4 decode. Both worker cards show the same end-to-end Mooncake 4P + 4D measurement.",
  },

  // ==================== 8x H200 Block-128 FP8 ====================
  {
    match: { hw: "h200", quant: "fp8", pdMode: "single", strategy: "low-latency" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random-ids", isl: 1024, osl: 256, max_concurrency: 1, num_prompts: 6 }, ttft_ms: 144.3, tpot_ms: 5.62, tokens_per_sec_per_gpu: 102.0 },
      { workload: { dataset: "random-ids", isl: 4096, osl: 1024, max_concurrency: 1, num_prompts: 6 }, ttft_ms: 478.5, tpot_ms: 4.06, tokens_per_sec_per_gpu: 124.9 },
      { workload: { dataset: "random-ids", isl: 1024, osl: 256, max_concurrency: 48, num_prompts: 96 }, ttft_ms: 2139.9, tpot_ms: 31.72, tokens_per_sec_per_gpu: 548.7 },
    ],
    accuracy: { gsm8k_pct: 97.42 },
    notes: "8x H200 (141 GB) TP8 Block-128 FP8 (MTP 3/1/4, 8K prefill graphs, 521,280 FP8 KV tokens/GPU): 246.3 decode tok/s at C=1 (4K/1K, accept length 3.36) and 877.9 output tok/s at C=48. Full GSM8K 97.42% (n=1,319, 100% stop).",
  },
  {
    match: { hw: "h200", quant: "fp8", pdMode: "single", strategy: "high-throughput" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "shared-prefix (80%)", isl: 8192, osl: 512, max_concurrency: 128, num_prompts: 128 }, ttft_ms: 19072.3, tpot_ms: 39.74, tokens_per_sec_per_gpu: 3175.9 },
      { workload: { dataset: "shared-prefix (80%)", isl: 8192, osl: 512, max_concurrency: 160, num_prompts: 160 }, ttft_ms: 21050.0, tpot_ms: 47.56, tokens_per_sec_per_gpu: 3468.3 },
      { workload: { dataset: "random-ids", isl: 1024, osl: 256, max_concurrency: 160, num_prompts: 160 }, ttft_ms: 4715.0, tpot_ms: 27.15, tokens_per_sec_per_gpu: 1297.1 },
    ],
    accuracy: { gsm8k_256_pct: 97.66 },
    notes: "8x H200 (141 GB) DEP8 + DeepEP Block-128 FP8 (MTP 5/1/6, decode CG=20 / R=160 within default DeepEP dispatch budget, 115,072 FP8 KV tokens/DP rank): 1,570.7 output tok/s (27,746.6 total tok/s, accept length 4.25) at 8K/512 C=160 and 2,075.4 output tok/s at 1K/256 C=160. GSM8K 97.66% (n=256, 100% stop).",
  },
  {
    match: { hw: "h200", quant: "fp8", pdMode: "single", strategy: "long-context" },
    sglang_version: "SGLang pre-release",
    speed: [
      { workload: { dataset: "random-ids", isl: 131072, osl: 64, max_concurrency: 1, num_prompts: 2 }, ttft_ms: 3445.7, tpot_ms: 20.31, tokens_per_sec_per_gpu: 3462.4 },
      { workload: { dataset: "random-ids", isl: 262144, osl: 64, max_concurrency: 1, num_prompts: 2 }, ttft_ms: 7144.8, tpot_ms: 20.83, tokens_per_sec_per_gpu: 3871.8 },
    ],
    notes: "8x H200 (141 GB) TP8 + PCP8 Block-128 FP8 (MTP off, 340,544 FP8 KV slots/GPU in single-node HBM, ~256K–320K active context): ~6.4 s cold TTFT at 128K and ~13.5 s cold TTFT at 256K (two-request mean averages one cold and one warm request; speed-only verification). Serving full 1M-token active prompts requires sufficient active HBM KV capacity (e.g., 8x B300, 4x / 2x4 GB300, or higher-capacity multi-node deployments).",
  },
];
