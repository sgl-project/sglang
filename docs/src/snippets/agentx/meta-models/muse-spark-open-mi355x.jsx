// Hand-maintained: MI355X AgentX launches of Muse Spark Open (SGLang only), rendered with the
// NVIDIA snapshot in one explorer. Same encoding as the generated agentx/ files (see _agentx.jsx).
// The commands are SemiAnalysisAI/InferenceX#5974's MI355X recipe: TP8·EP8 c1-c32 and TP4·EP4 with
// HiCache c24-c48. Each point is as srt-slurm resolves it, minus --served-model-name (the model path)
// and the Python launcher and Hugging Face cache variables.
export const agentxMi355x = {
  model: "Muse Spark Open",
  source: { repo: "https://github.com/SemiAnalysisAI/InferenceX" },
  hardware: [{ id: "mi355x", label: "MI355X" }],
  checkpoints: [{ id: "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4" }],
  cells: [
    {
      id: "musespark-fp4-mi355x-sglang-agentic-dflash#0",
      hw: "mi355x",
      ckpt: "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4",
      label: "Agg TP8·EP8",
      detail: "DFlash 8 · AMD monokernel at c1–17",
      gpus: 8,
      configKey: "musespark-fp4-mi355x-sglang-agentic-dflash",
      image: "lmsysorg/sglang-rocm-nightly:v1.0.1-rocm10-mi35x-20261223@sha256:bb74c1b97ea2ae39e47616a69478b17df6910a98200a1382cbd1e4f4383c175c",
      submitted: "sglang",
      setup: [
        {
          script: "--enable-amd-monokernel",
          reason: "Concurrency 1 to 17 run the AMD monokernels with one or two running requests. Sessions past the cap queue instead of joining the decode batch, which keeps each token stream at small-batch speed at the cost of TTFT.",
        },
        {
          script: "SGLANG_AMD_MONO_MUSE_UG_DYN",
          reason: "0 at concurrency 17 schedules the monokernel's experts statically, so the two-request step time does not depend on the routing.",
        },
        {
          script: "--schedule-policy",
          reason: "fcfs at concurrency 32 raises P90 interactivity over shortest-prefill-first but roughly doubles P90 TTFT (about 7 s to 15 s).",
        },
      ],
      disclosures: ["synthetic-acceptance"],
      kv: {
        available: [],
        unavailable: {
          hicache: "This concurrency was measured without HiCache.",
          mooncake: "Mooncake was not measured for this deployment.",
        },
      },
      prov: {
        sha: "4a971869fae82f92c2a43466a45a3f41f3a4de21",
        recipe: "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/musespark/sglang/mi355x-fp4-mtp/agentic.yaml",
        pr: "5974",
        run: "51356049571",
        status: "verified",
        goldenAL: "4.05",
      },
      points: [
        { concs: [1], override: "zip_override_tp8_mono[0]", kv: "none" },
        {
          concs: [4], override: "zip_override_tp8_mono[1]", kv: "none",
          patch: { sglang: [{
            args: {
              "--stream-interval": ["60"],
            },
          }] },
        },
        {
          concs: [7], override: "zip_override_tp8_mono[2]", kv: "none",
          patch: { sglang: [{
            args: {
              "--stream-interval": ["60"],
            },
          }] },
        },
        {
          concs: [17], override: "zip_override_tp8_mono[3]", kv: "none",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["2"],
              "--max-running-requests": ["2"],
              "--mem-fraction-static": ["0.88"],
              "--scheduler-recv-interval": ["1"],
              "--stream-interval": ["60"],
              "--swa-full-tokens-ratio": ["0.3"],
            },
            env: {
              SGLANG_AMD_MONO_MUSE_UG_DYN: "0",
            },
          }] },
        },
        {
          concs: [32], override: "override_tp8_c32", kv: "none",
          patch: { sglang: [{
            args: {
              "--chunked-prefill-size": ["32512"],
              "--cuda-graph-max-bs-decode": ["8"],
              "--enable-amd-monokernel": null,
              "--max-prefill-tokens": ["32512"],
              "--max-running-requests": ["8"],
              "--mem-fraction-static": ["0.88"],
              "--min-free-slots-delay": ["4"],
              "--schedule-policy": ["fcfs"],
              "--stream-interval": ["60"],
            },
            env: {
              SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV: null,
            },
          }] },
        },
      ],
      routers: {
        sglang: {
          install: [],
          files: [],
          blocks: [
            {
              kind: "worker",
              role: "agg",
              workers: 1,
              nodes_per_worker: 1,
              cmd: "python3 -m sglang.launch_server",
              env: {
                MUSE_MOE_BACKEND: "flydsl",
                SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV: "0",
                SGLANG_TIMEOUT_KEEP_ALIVE: "900",
                SGLANG_USE_AITER: "1",
                SGLANG_USE_AITER_UNIFIED_ATTN: "1",
                SGLANG_WARMUP_TIMEOUT: "1800",
              },
              args: [
                ["--model-path", "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"],
                ["--host", "0.0.0.0"],
                ["--port", "30000"],
                ["--attention-backend", "aiter"],
                ["--cuda-graph-max-bs-decode", "1"],
                ["--enable-amd-monokernel"],
                ["--enable-metrics"],
                ["--expert-parallel-size", "8"],
                ["--kv-cache-dtype", "fp8_e4m3"],
                ["--max-running-requests", "1"],
                ["--mem-fraction-static", "0.85"],
                ["--page-size", "16"],
                ["--prefill-decode-interval", "64"],
                ["--random-seed", "42"],
                ["--reasoning-parser", "muse"],
                ["--revision", "c7bc74fd64371315a091bc15f9723882eead0dc1"],
                ["--schedule-policy", "shortest-prefill-first"],
                ["--scheduler-recv-interval", "20"],
                ["--speculative-algorithm", "DFLASH"],
                ["--speculative-draft-attention-backend", "triton"],
                ["--speculative-draft-model-path", "RadixArk/Muse-Spark-Open-DFlash2"],
                ["--speculative-draft-window-size", "2048"],
                ["--speculative-num-draft-tokens", "8"],
                ["--stream-interval", "1"],
                ["--swa-full-tokens-ratio", "0.2"],
                ["--tensor-parallel-size", "8"],
                ["--tokenizer-worker-num", "4"],
                ["--tool-call-parser", "muse"],
                ["--watchdog-timeout", "1800"],
              ],
            },
          ],
        },
      },
    },
    {
      id: "musespark-fp4-mi355x-sglang-agentic-dflash#1",
      hw: "mi355x",
      ckpt: "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4",
      label: "Agg TP4·EP4",
      detail: "DFlash 8 · HiCache",
      gpus: 4,
      configKey: "musespark-fp4-mi355x-sglang-agentic-dflash",
      image: "lmsysorg/sglang-rocm-nightly:v1.0.1-rocm10-mi35x-20261223@sha256:bb74c1b97ea2ae39e47616a69478b17df6910a98200a1382cbd1e4f4383c175c",
      submitted: "sglang",
      setup: [
        {
          script: "--hicache-size",
          reason: "The host tier in GB per rank: 310 GB across the four ranks needs about 1.24 TB of host memory. Scale it to your host.",
        },
        {
          script: "--prefill-decode-interval",
          reason: "Decode steps between prefill chunks. More raises P90 interactivity and TTFT.",
        },
        {
          script: "SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS",
          reason: "Frees SWA KV slots that have left the sliding window. Without it the SWA pool saturates above concurrency 40 and prefix matches truncate.",
        },
        {
          script: "HSA_ENABLE_SCRATCH_ASYNC_RECLAIM",
          reason: "0 avoids HSA_STATUS_ERROR_OUT_OF_RESOURCES on the TP4 ranks under async scratch reclaim.",
        },
        {
          script: "--mem-fraction-static",
          reason: "0.84 from concurrency 44 leaves headroom for lazy hipBLASLt module loads, so hipModuleLoad does not unload active modules.",
        },
      ],
      disclosures: ["synthetic-acceptance"],
      kv: {
        available: [],
        unavailable: {
          none: "This concurrency was measured with HiCache.",
          mooncake: "Mooncake was not measured for this deployment.",
        },
      },
      prov: {
        sha: "4a971869fae82f92c2a43466a45a3f41f3a4de21",
        recipe: "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/musespark/sglang/mi355x-fp4-mtp/agentic.yaml",
        pr: "5974",
        run: "51356049571",
        status: "verified",
        goldenAL: "4.05",
      },
      points: [
        { concs: [24], override: "zip_override_tp4_hicache[0]", kv: "hicache" },
        {
          concs: [32], override: "zip_override_tp4_hicache[1]", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["72"],
              "--max-running-requests": ["72"],
              "--prefill-decode-interval": ["96"],
              "--scheduler-recv-interval": ["20"],
              "--swa-full-tokens-ratio": ["0.2"],
            },
          }] },
        },
        {
          concs: [36], override: "zip_override_tp4_hicache[2]", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["72"],
              "--max-running-requests": ["72"],
              "--prefill-decode-interval": ["48"],
              "--scheduler-recv-interval": ["20"],
              "--swa-full-tokens-ratio": ["0.2"],
            },
          }] },
        },
        {
          concs: [38], override: "zip_override_tp4_hicache[3]", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["72"],
              "--max-running-requests": ["72"],
              "--prefill-decode-interval": ["96"],
              "--scheduler-recv-interval": ["20"],
              "--swa-full-tokens-ratio": ["0.2"],
            },
          }] },
        },
        {
          concs: [40], override: "zip_override_tp4_hicache[4]", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["80"],
              "--max-running-requests": ["80"],
              "--prefill-decode-interval": ["192"],
              "--scheduler-recv-interval": ["20"],
              "--swa-full-tokens-ratio": ["0.2"],
            },
          }] },
        },
        {
          concs: [44], override: "zip_override_tp4_hicache[5]", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["80"],
              "--max-running-requests": ["80"],
              "--mem-fraction-static": ["0.84"],
              "--prefill-decode-interval": ["48"],
              "--scheduler-recv-interval": ["20"],
              "--swa-full-tokens-ratio": ["0.2"],
            },
            env: {
              SGLANG_USE_AITER_AG: "0",
            },
          }] },
        },
        {
          concs: [48], override: "zip_override_tp4_hicache[6]", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["64"],
              "--max-running-requests": ["64"],
              "--mem-fraction-static": ["0.84"],
              "--prefill-decode-interval": ["24"],
              "--scheduler-recv-interval": ["20"],
              "--swa-full-tokens-ratio": ["0.2"],
            },
            env: {
              SGLANG_USE_AITER_AG: "0",
            },
          }] },
        },
      ],
      routers: {
        sglang: {
          install: [],
          files: [],
          blocks: [
            {
              kind: "worker",
              role: "agg",
              workers: 1,
              nodes_per_worker: 1,
              cmd: "python3 -m sglang.launch_server",
              env: {
                HSA_ENABLE_SCRATCH_ASYNC_RECLAIM: "0",
                MUSE_MOE_BACKEND: "flydsl",
                SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION: "1",
                SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS: "1",
                SGLANG_TIMEOUT_KEEP_ALIVE: "900",
                SGLANG_USE_AITER: "1",
                SGLANG_USE_AITER_UNIFIED_ATTN: "1",
                SGLANG_WARMUP_TIMEOUT: "1800",
              },
              args: [
                ["--model-path", "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"],
                ["--host", "0.0.0.0"],
                ["--port", "30000"],
                ["--attention-backend", "aiter"],
                ["--chunked-prefill-size", "16384"],
                ["--cuda-graph-max-bs-decode", "48"],
                ["--enable-hierarchical-cache"],
                ["--enable-metrics"],
                ["--expert-parallel-size", "4"],
                ["--hicache-io-backend", "kernel"],
                ["--hicache-mem-layout", "page_first"],
                ["--hicache-size", "310"],
                ["--hicache-write-policy", "write_through"],
                ["--kv-cache-dtype", "fp8_e4m3"],
                ["--max-prefill-tokens", "16384"],
                ["--max-running-requests", "48"],
                ["--mem-fraction-static", "0.86"],
                ["--page-size", "128"],
                ["--prefill-decode-interval", "80"],
                ["--random-seed", "42"],
                ["--reasoning-parser", "muse"],
                ["--revision", "c7bc74fd64371315a091bc15f9723882eead0dc1"],
                ["--schedule-policy", "shortest-prefill-first"],
                ["--scheduler-recv-interval", "1"],
                ["--speculative-algorithm", "DFLASH"],
                ["--speculative-draft-attention-backend", "triton"],
                ["--speculative-draft-model-path", "RadixArk/Muse-Spark-Open-DFlash2"],
                ["--speculative-draft-window-size", "2048"],
                ["--speculative-num-draft-tokens", "8"],
                ["--stream-interval", "60"],
                ["--swa-full-tokens-ratio", "0.3"],
                ["--tensor-parallel-size", "4"],
                ["--tokenizer-worker-num", "4"],
                ["--tool-call-parser", "muse"],
                ["--watchdog-timeout", "1800"],
              ],
            },
          ],
        },
      },
    },
  ],
};
