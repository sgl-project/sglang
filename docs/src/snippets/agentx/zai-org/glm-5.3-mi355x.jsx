// Hand-maintained: MI355X AgentX launches of GLM-5.3 Quark MXFP4 (SGLang only), rendered with the
// generated NVIDIA snapshot in one explorer. Same encoding as the generated agentx/ files (see
// _agentx.jsx). The commands are SemiAnalysisAI/InferenceX#5381's MI355X recipe: TP4·EP1 on the AMD
// monokernel with HiCache at c4-c12, dense TP4·EP4 with HiCache at c14-c16, and TP8·EP1 on the
// monokernel with GPU-resident KV at c1-c4. Each point is as srt-slurm resolves it, minus
// --served-model-name (the model path) and the Python launcher and Hugging Face cache variables.
export const agentxMi355x = {
  model: "GLM-5.3",
  source: { repo: "https://github.com/SemiAnalysisAI/InferenceX" },
  hardware: [{ id: "mi355x", label: "MI355X" }],
  checkpoints: [{ id: "amd/GLM-5.3-Quark-MXFP4-AttnFP8" }],
  cells: [
    {
      id: "glm5.3-fp4-mi355x-sglang-agentic-mtp#0",
      hw: "mi355x",
      ckpt: "amd/GLM-5.3-Quark-MXFP4-AttnFP8",
      label: "Agg TP4·EP1",
      detail: "EAGLE 3/1/4 · AMD monokernel · HiCache, 4 GPUs, c4-12",
      gpus: 4,
      configKey: "glm5.3-fp4-mi355x-sglang-agentic-mtp",
      image: "lmsysorg/sglang-rocm-nightly:v1.0.1-rocm10-mi35x-20261225@sha256:c1dd2133ded4091f00ecd7bcdb9191ea072e6e9590c5fdbda2fff74d9c9b1656",
      submitted: "sglang",
      setup: [
        {
          script: "--enable-amd-monokernel",
          reason: "Runs the verify step and the NextN draft steps on the gfx950 monokernel. This image launches up to 12 rows at TP4, so three running requests at EAGLE 3/1/4 stay on it; wider steps take the normal forward, which is why concurrency 14 and above serve on the dense TP4·EP4 deployment.",
        },
        {
          script: "--ep-size",
          reason: "1, because the monokernel needs every expert on each rank. It also needs the aiter/auto MoE runner (Gluon is rejected) and EAGLE 3/1/4: the NextN draft's row-table Triton kernel uses tl.arange over the draft width, which must be a power of two, so 5/1/6 fails to compile at startup.",
        },
        {
          script: "--prefill-decode-interval",
          reason: "Decode steps a new prefill waits for, applied only while at least --prefill-decode-interval-min-bs requests are running; below the floor a prefill is admitted at once. More raises P90 interactivity and TTFT.",
        },
        {
          script: "--hicache-size",
          reason: "The host tier in GB per rank: 180 GB across the four ranks needs about 720 GB of host memory. With write_back a page reaches the host tier when it leaves the GPU, so the tier adds to the device KV capacity instead of mirroring it. Scale it to your host.",
        },
        {
          script: "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND",
          reason: "python with write-back. Each rank picks the Rust or the Python TreeCore on its own and the two fold the write-back reclaim digest differently, so mixed ranks stop the scheduler with write_back duplicate-reclaim victims diverged across PP/TP ranks (sgl-project/sglang#48112).",
        },
      ],
      disclosures: ["synthetic-acceptance"],
      kv: {
        available: [],
        unavailable: {
          none: "These concurrencies were measured with HiCache.",
          mooncake: "Mooncake was not measured for this deployment.",
        },
      },
      prov: {
        sha: "4f907eee3831e3b32a058cbb20fcc39d7792a198",
        recipe: "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3/sglang/mi355x-fp4-mtp/agentic.yaml",
        pr: "5381",
        run: null,
        status: "in-progress",
        goldenAL: "2.94",
      },
      points: [
        { concs: [4], override: "override_tp4_c4_hicache", kv: "hicache" },
        {
          concs: [8], override: "override_tp4_c8_hicache", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["16"],
              "--max-running-requests": ["16"],
              "--prefill-decode-interval": ["128"],
            },
          }] },
        },
        {
          concs: [10], override: "override_tp4_c10_hicache", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["20"],
              "--max-running-requests": ["20"],
              "--prefill-decode-interval": ["128"],
            },
          }] },
        },
        {
          concs: [12], override: "override_tp4_c12_hicache", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["24"],
              "--max-running-requests": ["24"],
              "--prefill-decode-interval": ["128"],
              "--prefill-decode-interval-min-bs": ["3"],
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
                SGLANG_OPT_USE_TOPK_V2: "true",
                SGLANG_TIMEOUT_KEEP_ALIVE: "900",
                SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND: "python",
              },
              args: [
                ["--model-path", "amd/GLM-5.3-Quark-MXFP4-AttnFP8"],
                ["--host", "0.0.0.0"],
                ["--port", "30000"],
                ["--chunked-prefill-size", "32768"],
                ["--cuda-graph-backend-prefill", "breakable"],
                ["--cuda-graph-max-bs-decode", "8"],
                ["--dsa-decode-backend", "triton"],
                ["--dsa-prefill-backend", "triton"],
                ["--enable-amd-monokernel"],
                ["--enable-hierarchical-cache"],
                ["--enable-metrics"],
                ["--expert-parallel-size", "1"],
                ["--hicache-size", "180"],
                ["--hicache-write-policy", "write_back"],
                ["--kv-cache-dtype", "fp8_e4m3"],
                ["--max-running-requests", "8"],
                ["--mem-fraction-static", "0.85"],
                ["--moe-runner-backend", "auto"],
                ["--prefill-decode-interval", "64"],
                ["--prefill-decode-interval-min-bs", "2"],
                ["--reasoning-parser", "glm45"],
                ["--speculative-algorithm", "EAGLE"],
                ["--speculative-eagle-topk", "1"],
                ["--speculative-num-draft-tokens", "4"],
                ["--speculative-num-steps", "3"],
                ["--tensor-parallel-size", "4"],
                ["--tool-call-parser", "glm47"],
                ["--trust-remote-code"],
                ["--watchdog-timeout", "1800"],
              ],
            },
          ],
        },
      },
    },
    {
      id: "glm5.3-fp4-mi355x-sglang-agentic-mtp#1",
      hw: "mi355x",
      ckpt: "amd/GLM-5.3-Quark-MXFP4-AttnFP8",
      label: "Agg TP4·EP4",
      detail: "EAGLE 5/1/6 · HiCache, 4 GPUs, c14-16",
      gpus: 4,
      configKey: "glm5.3-fp4-mi355x-sglang-agentic-mtp",
      image: "lmsysorg/sglang-rocm-nightly:v1.0.1-rocm10-mi35x-20261225@sha256:c1dd2133ded4091f00ecd7bcdb9191ea072e6e9590c5fdbda2fff74d9c9b1656",
      submitted: "sglang",
      setup: [
        {
          script: "--expert-parallel-size",
          reason: "4, the dense deployment. From concurrency 14, a verify step is wider than the 12 rows the monokernel launches at TP4, so these points keep the normal forward and five-step EAGLE.",
        },
        {
          script: "--hicache-size",
          reason: "The host tier in GB per rank: 180 GB across the four ranks needs about 720 GB of host memory. Scale it to your host.",
        },
        {
          script: "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND",
          reason: "python with write-back, as on the TP4·EP1 deployment (sgl-project/sglang#48112).",
        },
      ],
      disclosures: ["synthetic-acceptance"],
      kv: {
        available: [],
        unavailable: {
          none: "These concurrencies were measured with HiCache.",
          mooncake: "Mooncake was not measured for this deployment.",
        },
      },
      prov: {
        sha: "4f907eee3831e3b32a058cbb20fcc39d7792a198",
        recipe: "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3/sglang/mi355x-fp4-mtp/agentic.yaml",
        pr: "5381",
        run: null,
        status: "in-progress",
        goldenAL: "3.48",
      },
      points: [
        { concs: [14], override: "override_tp4_c14_hicache", kv: "hicache" },
        {
          concs: [16], override: "override_tp4_c16_hicache", kv: "hicache",
          patch: { sglang: [{
            args: {
              "--cuda-graph-max-bs-decode": ["32"],
              "--max-running-requests": ["32"],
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
                SGLANG_OPT_USE_TOPK_V2: "true",
                SGLANG_TIMEOUT_KEEP_ALIVE: "900",
                SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND: "python",
              },
              args: [
                ["--model-path", "amd/GLM-5.3-Quark-MXFP4-AttnFP8"],
                ["--host", "0.0.0.0"],
                ["--port", "30000"],
                ["--chunked-prefill-size", "32768"],
                ["--cuda-graph-backend-prefill", "breakable"],
                ["--cuda-graph-max-bs-decode", "28"],
                ["--dsa-decode-backend", "triton"],
                ["--dsa-prefill-backend", "triton"],
                ["--enable-hierarchical-cache"],
                ["--enable-metrics"],
                ["--expert-parallel-size", "4"],
                ["--hicache-size", "180"],
                ["--hicache-write-policy", "write_back"],
                ["--kv-cache-dtype", "fp8_e4m3"],
                ["--max-running-requests", "28"],
                ["--mem-fraction-static", "0.85"],
                ["--reasoning-parser", "glm45"],
                ["--speculative-algorithm", "EAGLE"],
                ["--speculative-eagle-topk", "1"],
                ["--speculative-num-draft-tokens", "6"],
                ["--speculative-num-steps", "5"],
                ["--tensor-parallel-size", "4"],
                ["--tool-call-parser", "glm47"],
                ["--trust-remote-code"],
                ["--watchdog-timeout", "1800"],
              ],
            },
          ],
        },
      },
    },
    {
      id: "glm5.3-fp4-mi355x-sglang-agentic-mtp#2",
      hw: "mi355x",
      ckpt: "amd/GLM-5.3-Quark-MXFP4-AttnFP8",
      label: "Agg TP8·EP1",
      detail: "EAGLE 3/1/4 · AMD monokernel · GPU-resident KV, 8 GPUs, c1-4",
      gpus: 8,
      configKey: "glm5.3-fp4-mi355x-sglang-agentic-mtp",
      image: "lmsysorg/sglang-rocm-nightly:v1.0.1-rocm10-mi35x-20261225@sha256:c1dd2133ded4091f00ecd7bcdb9191ea072e6e9590c5fdbda2fff74d9c9b1656",
      submitted: "sglang",
      setup: [
        {
          script: "--enable-amd-monokernel",
          reason: "This image launches up to 16 rows at TP8, so every step of these concurrencies stays on the gfx950 monokernel. It needs the aiter/auto MoE runner and EAGLE 3/1/4.",
        },
        {
          script: "--max-running-requests",
          reason: "80 at every concurrency, as submitted, together with the same decode graph batch; the admission cap does not track the concurrency on this deployment.",
        },
        {
          script: "--cuda-graph-backend-prefill",
          reason: "Not set: this deployment keeps eager prefill. In the 20261025 image, aiter gemm_afp4wfp4 returned non-finite rows for the TP8 dense down_proj shape under prefill graphs, and the sampler's device assert then stopped the server.",
        },
      ],
      disclosures: ["synthetic-acceptance"],
      kv: {
        available: [],
        unavailable: {
          hicache: "These concurrencies were measured with GPU-resident KV.",
          mooncake: "Mooncake was not measured for this deployment.",
        },
      },
      prov: {
        sha: "4f907eee3831e3b32a058cbb20fcc39d7792a198",
        recipe: "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3/sglang/mi355x-fp4-mtp/agentic.yaml",
        pr: "5381",
        run: null,
        status: "in-progress",
        goldenAL: "2.94",
      },
      points: [
        { concs: [1], override: "override_tp8_c1", kv: "none" },
        { concs: [2], override: "override_tp8_c2", kv: "none" },
        { concs: [4], override: "override_tp8_c4", kv: "none" },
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
                SGLANG_OPT_USE_TOPK_V2: "true",
                SGLANG_TIMEOUT_KEEP_ALIVE: "900",
                SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND: "python",
              },
              args: [
                ["--model-path", "amd/GLM-5.3-Quark-MXFP4-AttnFP8"],
                ["--host", "0.0.0.0"],
                ["--port", "30000"],
                ["--chunked-prefill-size", "32768"],
                ["--cuda-graph-max-bs-decode", "80"],
                ["--dsa-decode-backend", "triton"],
                ["--dsa-prefill-backend", "triton"],
                ["--enable-amd-monokernel"],
                ["--enable-metrics"],
                ["--expert-parallel-size", "1"],
                ["--kv-cache-dtype", "fp8_e4m3"],
                ["--max-running-requests", "80"],
                ["--mem-fraction-static", "0.85"],
                ["--moe-runner-backend", "auto"],
                ["--reasoning-parser", "glm45"],
                ["--speculative-algorithm", "EAGLE"],
                ["--speculative-eagle-topk", "1"],
                ["--speculative-num-draft-tokens", "4"],
                ["--speculative-num-steps", "3"],
                ["--tensor-parallel-size", "8"],
                ["--tool-call-parser", "glm47"],
                ["--trust-remote-code"],
                ["--watchdog-timeout", "1800"],
              ],
            },
          ],
        },
      },
    },
  ],
};
