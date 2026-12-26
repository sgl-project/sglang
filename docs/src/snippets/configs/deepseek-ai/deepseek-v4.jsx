// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
//
// ASCEND (A3/A5): recipes transcribed from the measured Ascend runs and from the
// registered NPU test recipes.

export const config = {
  modelName: "DeepSeek-V4",

  latencyPercentile: "P50",

  supportedHardware: [
    "h100", "h200", "b200", "b300", "gb200", "gb300",
    "rtxpro6000", "rtx5090",
    // NVIDIA DGX Spark (GB10, SM121) — Flash Official FP4 only, as a 2-node
    // TP=2 pair over ConnectX-7 RoCE; the shared HARDWARE_CATALOG carries the
    // entry and its multi-node Docker flags.
    "dgx-spark",
    // AMD ROCm — MI300X (Flash FP8) + MI355X (Flash/Pro, FP4/FP8).
    "mi300x", "mi355x",
    // Huawei Ascend (catalog entry + NPU docker block come from the engine).
    // A3 serves the ModelSlim checkpoints; A5 serves FP8.
    "a3", "a5"
  ],

  // Model-specific GPUs the shared HARDWARE_CATALOG doesn't carry — the engine
  // merges these in, so a model-specific GPU is config data, not an engine edit.
  // RTX PRO 6000 and RTX 5090 (SM120 / Blackwell Desktop) are workstation and
  // consumer cards, not datacenter GPUs.
  hardware: [
    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
    { id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "blackwell" },
  ],

  // Mintlify strips module-level statements, so shared predicates live as
  // properties on the exported object (same pattern as kimi-k3).
  isNpuHw(s) {
    return !!s && (s.hw === "a3" || s.hw === "a5");
  },

  variants: [
    { id: "flash", label: "Flash", subtitle: "284B" },
    { id: "flash-official", label: "Flash Official", subtitle: "284B · 0731" },
    { id: "flash-vision", label: "Flash Vision", subtitle: "305B · Exp" },
    { id: "pro",   label: "Pro",   subtitle: "1.6T" },
    { id: "pro-official", label: "Pro Official", subtitle: "1.6T · 0813" },
  ],
  // Quantization switches by platform, the way kimi-k3's does: CUDA/ROCm see
  // FP8 / FP4 / NVFP4. Ascend is resolved per chip — the A3 Series serves the
  // ModelSlim build wired for each variant (W8A8 Flash, W4A8 Pro Official),
  // the 950PR/DT Series (a5) serves the FP8 one.
  // `showWhen` on a legacy match dim is enough — the engine filters the row
  // before rendering, and a hidden pick is re-seated on the next visible option,
  // so switching hardware never leaves a value the other platform cannot run.
  quantizations: [
    { id: "fp8", label: "FP8",
      showWhen: (s) => !config.isNpuHw(s) || s.hw === "a5" },
    { id: "fp4", label: "FP4", showWhen: (s) => !config.isNpuHw(s) },
    // A3 Series only: the ModelScope ModelSlim checkpoint wired for this
    // variant; the 950PR/DT runs the FP8 checkpoint above.
    { id: "modelslim", label: "Modelslim", subtitle: "ModelScope NPU checkpoint",
      showWhen: (s) => s.hw === "a3" },
    { id: "nvfp4", label: "NVFP4", showWhen: (s) => !config.isNpuHw(s) },
  ],
  strategies: [
    { id: "low-latency",    label: "Low-Latency"    },
    { id: "balanced",       label: "Balanced"       },
    { id: "high-throughput", label: "High-Throughput" },
  ],
  // `multi-N` id carries the node count for `--nnodes N`.
  nodesOptions: [
    { id: "single",  label: "Single Node" },
    { id: "multi-2", label: "Multi-Node" },
  ],

  // MI355X 1P1D strategy presets use c16 / c48 / c256.
  // Pro uses its MTP head; Pro Official uses DSpark.
  // See section 3.7 for the Pro Official c1 / c512 overrides.
  overlayDims: [
    { id: "pdMode", title: "PD role", default: "prefill",
      showWhen: (s) => s.hw === "mi355x" && s.quant === "fp4"
        && ["pro", "pro-official"].includes(s.variant) && s.nodes === "multi-2",
      options: [
        { id: "router", label: "Router" },
        { id: "prefill", label: "Prefill" },
        { id: "decode", label: "Decode" },
      ] },
  ],
  resolveRecipe: (cell, sel) => {
    if (!cell.pd) return cell;
    const conc = { "low-latency": 16, balanced: 48, "high-throughput": 256 }[sel.strategy];
    const role = ["router", "prefill", "decode"].includes(sel.pdMode) ? sel.pdMode : "prefill";
    const prefill = role === "prefill";
    const dp = sel.strategy === "high-throughput";
    const official = sel.variant === "pro-official";
    const gamma = sel.strategy === "low-latency" ? 6 : 3;
    const tp = dp || !prefill ? 8 : 4;
    const image = "lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261019";
    const router = [
      "sgl-router",
      "  --model-id {{MODEL_NAME}}",
      "  --worker-urls http://<prefill-host>:30000 http://<decode-host>:30100",
      "  --host 0.0.0.0 --port 8000",
      "  --policy cache_aware --dp-aware",
      "  --disable-circuit-breaker",
    ].join(" \\\n");
    const common = { ...cell, nnodes: 1, dockerImage: image, pdMode: role,
      router: { port: 8000, command: router } };
    if (role === "router") return { ...common,
      commands: { python: router, docker: `docker run --network host --rm ${image} ${router}` } };
    // Emit overrides only. Baseline defaults originally checked against
    // SGLang 3b2ad1c6ae, MORI 879983bdbd8c. ROCm model setup enables the
    // Aiter indexer; MegaMoE MTPR defaults to 8192 and static heap is implicit.
    // This Aiter MegaMoEV2 uses mori_shmem_create_tensor, not the CCO allocator.
    // Leave SHMEM_MODE unset on every role so a Playground switch to MegaMoE
    // cannot inherit ISOLATION from an otherwise TP-only base.
    // Both command formats run in the ROCm image, which enables Aiter.
    // HSA_NO_SCRATCH_RECLAIM overrides the image's 1.
    const env = [
      "HSA_NO_SCRATCH_RECLAIM=0",
      "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
      "AITER_BF16_FP8_MOE_BOUND=0",
      "TORCH_BLAS_PREFER_HIPBLASLT=1",
      ...(dp ? [
        "MORI_IO_QP_MAX_SEND_WR=32767",
        "MORI_IO_QP_MAX_CQE=32768",
      ] : []),
      // SGE follows NIC capabilities; MORI already selects 2 on AMD AINIC.
      `GPU_MAX_HW_QUEUES=${dp ? 5 : 2}`,
      ...(prefill ? ["UMBP_STANDALONE_ADDRESS=unix:///tmp/umbp/standalone.grpc.sock"] : []),
      // Both PD peers must use the same KV layout. TP prefill and all
      // decode points use mxscale; MegaMoE prefill keeps its existing GEMMs.
      ...(official || dp ? ["SGLANG_DSV4_UNIFIED_KV_FP8=1"] : []),
      ...(official && (!dp || !prefill) ? ["SGLANG_DSV4_DENSE_MXSCALE=1"] : []),
      ...(official && !prefill ? [`MORI_MAX_DISPATCH_TOKENS_DECODE=${64 * (gamma + 1)}`] : []),
      ...(dp ? [
        // Shared-expert/gatherv default off; reduce-scatter defaults on in ROCm.
        ...(prefill ? ["SGLANG_DP_USE_REDUCE_SCATTER=0"] : [
          "SGLANG_SHARED_EXPERT_TP1=1",
          "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
          "SGLANG_DP_USE_GATHERV=1",
        ]),
      ] : []),
      ...(dp && prefill ? [
        "SGLANG_AMD_FLYDSL_MEGA_QUANT=a8w4",
        "MORI_SHMEM_HEAP_SIZE=8G",
      ] : []),
    ];
    const flags = [
      "--model-path {{MODEL_NAME}}", "--trust-remote-code", `--tp ${tp}`,
      ...(dp ? ["--attn-dp-size 8", "--enable-dp-lm-head",
        "--enable-dp-attention-local-control-broadcast"] : []),
      ...(dp && prefill ? ["--ep 8", "--moe-a2a-backend megamoe", "--moe-dense-tp-size 1"] : []),
      "--enable-deepseek-v4-fp4-indexer", "--attention-backend dsv4",
      "--kv-cache-dtype fp8_e4m3", "--page-size 256",
      `--swa-full-tokens-ratio ${dp ? 0.15 : 0.1}`,
      `--mem-fraction-static ${dp ? 0.92 : 0.86}`,
      "--enforce-shared-experts-fusion",
      "--load-balance-method round_robin", "--tokenizer-worker-num 8", "--stream-interval 20",
      "--context-length 1048576", "--watchdog-timeout 3600", "--enable-metrics",
      ...(official ? ["--speculative-algorithm DSPARK", `--speculative-dspark-block-size ${gamma}`]
        : ["--speculative-algorithm EAGLE", "--speculative-num-steps 3",
           "--speculative-eagle-topk 1", "--speculative-num-draft-tokens 4"]),
      `--max-running-requests ${conc * 2}`,
      ...(prefill ? [
        `--chunked-prefill-size ${dp ? 65536 : 16384}`, "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
        "--enable-cache-report", "--optimistic-prefill-attempts 2",
        "--enable-unified-cache-external-linker", "--unified-cache-external-linker-backend mori",
        // The cache_aware router learns prefixes only from these KV events.
        `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'`,
        "--load-publish-endpoint auto",
      ] : [`--cuda-graph-bs-decode ${Array.from({ length: conc * 2 / (dp ? 8 : 1) }, (_, i) => i + 1).join(" ")}`]),
      `--disaggregation-mode ${role}`, "--disaggregation-transfer-backend mori",
      "--host {{HOST_IP}}", `--port ${prefill ? 30000 : 30100}`,
    ];
    return { ...common, env, flags,
      dockerMounts: prefill ? ["/tmp/umbp:/tmp/umbp"] : [],
      hints: prefill ? [
        "Start the standalone UMBP tier on this prefill node before this worker (see section 3.9).",
        "Reserve hugepages for its 1.5 TB DRAM pool; wait for: host memory registered for GPU access.",
        "The Docker worker shares /tmp/umbp with the UMBP process.",
      ] : [],
    };
  },

  modelNames: {
    // A3 Series serves the ModelScope ModelSlim build; the 950PR/DT (a5) serves
    // the official FP8 checkpoint.
    "flash-official|modelslim": "Eco-Tech/DeepSeek-V4-Flash-0731-w8a8",
    // The 0813 W4A8 build bundles the DSpark head.
    "pro-official|modelslim": "Eco-Tech/DeepSeek-V4-Pro-0813-w4a8",
    "flash-official|fp8": "deepseek-ai/DeepSeek-V4-Flash-0731",
    "flash|fp4": "deepseek-ai/DeepSeek-V4-Flash",
    "flash|fp8": "deepseek-ai/DeepSeek-V4-Flash",
    "flash|nvfp4": "nvidia/DeepSeek-V4-Flash-NVFP4",
    "flash-official|fp4": "deepseek-ai/DeepSeek-V4-Flash-0731",
    "flash-official|nvfp4": "nvidia/DeepSeek-V4-Flash-0731-NVFP4",
    "flash-vision|fp4": "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
    "pro|fp4":   "deepseek-ai/DeepSeek-V4-Pro",
    "pro|fp8":   "deepseek-ai/DeepSeek-V4-Pro",
    "pro|nvfp4": "nvidia/DeepSeek-V4-Pro-NVFP4",
    "pro-official|fp4": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "pro-official|nvfp4": "nvidia/DeepSeek-V4-Pro-0813-NVFP4",
    // H200 FP8 needs the sgl-project repackaging (Hopper can't run FP4-mixed Instruct).
    "h200|flash|fp8": "sgl-project/DeepSeek-V4-Flash-FP8",
    "h200|pro|fp8":   "sgl-project/DeepSeek-V4-Pro-FP8",
    // AMD FP8 uses the sgl-project repackaging.
    "mi300x|flash|fp8": "sgl-project/DeepSeek-V4-Flash-FP8",
    "mi355x|flash|fp8": "sgl-project/DeepSeek-V4-Flash-FP8",
    "mi355x|pro|fp8":   "sgl-project/DeepSeek-V4-Pro-FP8",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",       default: "0.0.0.0"  },
    PORT:      { target: "command", label: "Bind port",       default: "30000"    },
    NODE0_IP:  { target: "command", label: "Head node IP",    default: "<node0-ip>"   },
    NODE_RANK: { target: "command", label: "This node rank",  default: "<node-rank>"  },
    NETWORK_IFACE: { target: "command", label: "Cross-node NIC", default: "<your-nic>",
      showWhen: (s) => s.hw === "a3" && s.nodes !== "single" },
    HF_TOKEN:  { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    CURL_HOST: { target: "curl",    label: "Server host",     default: "localhost" },
    CURL_PORT: { target: "curl",    label: "Server port",     default: "30000"     },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,

  // Reproduce commands for the Benchmark card's "Reproduce" modal.
  benchmarkCommands: {
    speed:
`python3 -m sglang.benchmark.server_traffic \\
  --backend sglang \\
  --host {{CURL_HOST}} --port {{CURL_PORT}} \\
  --model {{MODEL_NAME}} \\
  --dataset-name {{DATASET}} \\
  --random-input-len {{ISL}} --random-output-len {{OSL}} \\
  --random-range-ratio 1.0 \\
  --num-prompts {{NUM_PROMPTS}} --max-concurrency {{MAX_CONCURRENCY}} \\
  --warmup-requests 64 --flush-cache`,
    accuracy: {
      gsm8k_pct:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --num-threads 32`,
      gpqa_pct: {
        flash:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run gpqa \\
  --model {{MODEL_NAME}} --api-key <api-key> \\
  --n-repeats 16 --max-tokens 200000 \\
  --temperature 1.0 --top-p 1.0 --thinking \\
  --out-dir /sgl-workspace/logs \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
        "flash-official":
`# To install sgl-eval: pip install sgl-eval
sgl-eval run gpqa \\
  --model {{MODEL_NAME}} --api-key <api-key> \\
  --n-repeats 16 --max-tokens 200000 \\
  --temperature 1.0 --top-p 1.0 --thinking \\
  --out-dir /sgl-workspace/logs \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
        pro:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run gpqa \\
  --model {{MODEL_NAME}} --api-key <api-key> \\
  --n-repeats 16 --max-tokens 400000 \\
  --temperature 1.0 --top-p 1.0 --thinking \\
  --out-dir /sgl-workspace/logs \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
      },
      aime25_pct: {
        "flash-official":
`# To install sgl-eval: pip install sgl-eval
sgl-eval run aime25 \\
  --model {{MODEL_NAME}} --api-key <api-key> \\
  --n-repeats 16 --max-tokens 200000 \\
  --temperature 1.0 --top-p 1.0 --thinking \\
  --out-dir /sgl-workspace/logs \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
        flash:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run aime25 \\
  --model {{MODEL_NAME}} --api-key <api-key> \\
  --n-repeats 16 --max-tokens 200000 \\
  --temperature 1.0 --top-p 1.0 --thinking \\
  --out-dir /sgl-workspace/logs \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
        pro:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run aime25 \\
  --model {{MODEL_NAME}} --api-key <api-key> \\
  --n-repeats 16 --max-tokens 400000 \\
  --temperature 1.0 --top-p 1.0 --thinking \\
  --out-dir /sgl-workspace/logs \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
      },
      mmmu_pro_pct: {
        "flash-vision":
`# To install sgl-eval: pip install sgl-eval
sgl-eval run mmmu_pro \\
  --reasoning-effort max \\
  --temperature 1.0 --top-p 0.95 \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
      },
    },
    numPromptsByConc: { 1: 32, 16: 32, 64: 128, 256: 512, 1024: 2048, 4096: 4096 },
  },

  // Per-variant accuracy applied to every cell; per-cell `accuracy` overrides.
  defaultAccuracy: {
    flash: { gpqa_pct: 88.1, aime25_pct: 95,   gsm8k_pct: 96.13 },
    pro:   { gpqa_pct: 90.1, aime25_pct: 97.5, gsm8k_pct: 96.13 },
  },

  // The eval set rendered in the benchmark card + "Reproduce" (the engine
  // ships no default — every config declares its own).
  accuracyLabels: [
    ["gpqa_pct",   "GPQA Diamond",   "%"],
    ["aime25_pct", "AIME25",         "%"],
    ["gsm8k_pct",  "GSM8K (1-shot)", "%"],
    ["mmmu_pro_pct", "MMMU-Pro (standard, 10-option)", "%"],
  ],

  // Prepended as `# ...` comments above multi-node commands.
  multiNodeHints: {
    gb200: [
      "The following env vars may be needed depending on your cluster:",
      "  GLOO_SOCKET_IFNAME=<your-nic>",
      "  NVSHMEM_ENABLE_NIC_PE_MAPPING=1",
      "  NVSHMEM_HCA_LIST=<your-hca-list>",
    ],
    a3: [
      "NPU collectives use HCCL. Set NETWORK_IFACE (Env modal) to the cross-node NIC on EVERY node;",
      "the recipe wires GLOO_SOCKET_IFNAME and HCCL_SOCKET_IFNAME to it.",
      "If running outside the official image, source set_env.sh and atb/set_env.sh first.",
    ],
  },

  dockerImages: {
    // Flash Vision (Exp) support has not shipped in a release yet
    // (sgl-project/sglang#37253) — until it does, the variant needs this
    // preview build on every hardware.
    "flash-vision|fp4": "lmsysorg/sglang:dev-dsv4-flash-vision",
    // DGX Spark ONLY. A dedicated preview build for the 2x GB10 pair: it bakes
    // in the SM12x b12x MoE/attention kernels (sgl-project/sglang#34878,
    // #35899, #34018), the b12x dual-cache image-prefill fix that makes Flash
    // Vision serve images on SM12x, the NVFP4 MTP-layer dispatch fix, and the
    // CuTeDSL/NCCL pins the GB10 recipe needs — none of which are in `latest`.
    // v2 = branch b12x-vision @ 452239a74f. It is not built for, and must not
    // be used on, any other hardware — every other row keeps its own image.
    "dgx-spark|flash-official|fp4":   "lmsysorg/sglang:dev-v4f-2dgx-v2",
    "dgx-spark|flash-official|nvfp4": "lmsysorg/sglang:dev-v4f-2dgx-v2",
    "dgx-spark|flash-vision|fp4":     "lmsysorg/sglang:dev-v4f-2dgx-v2",
    // NVFP4 checkpoints crash at weight load on v0.5.18 (the MXFP4-packed MTP
    // layer's FP8 delegate needs the #36275 guard, merged 2026-08-26) — route
    // every NVFP4 cell to the nightly until a release contains that fix.
    "b200|nvfp4":  "lmsysorg/sglang-nightly:dev",
    "b300|nvfp4":  "lmsysorg/sglang-nightly:dev",
    "gb200|nvfp4": "lmsysorg/sglang-nightly:dev",
    "gb300|nvfp4": "lmsysorg/sglang-nightly:dev",
    h100:  "lmsysorg/sglang:latest",
    h200:  "lmsysorg/sglang:latest",
    b200:  "lmsysorg/sglang:latest",
    b300:  "lmsysorg/sglang:latest",
    gb200: "lmsysorg/sglang:latest",
    gb300: "lmsysorg/sglang:latest",
    // AMD daily-updated lmsysorg/sglang-rocm images. Bump the dated tag when you
    // re-verify on a newer build.
    mi300x: "lmsysorg/sglang-rocm:v0.5.22-rocm720-mi30x-20261028",
    mi355x: "lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261028",
    // Ascend NPUs: CANN 9.2.0 B060 builds for V4 Flash (A3/A5) and V4 Pro (A3).
    // Bump when re-verifying on a newer build.
    a3: "swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060",
    a5: "swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060",
  },

  // Pre-selects the issue template's `model` dropdown on "Submit verified cell".
  github: {
    cookbookModel: "deepseek-ai/deepseek-v4",
  },

  playgroundExclusiveGroups: [
    { axes: ["hicache", "umbp"],
      when: { hw: ["mi355x"], variant: ["pro", "pro-official"], quant: ["fp4"] },
      note: "HiCache and Unified Cache External Linker are mutually exclusive. Enabling one turns the other off." },
  ],

  playgroundFeatures: {

    // ----- Card 1: "Attention Parallelism" -----
    // DP-Attention is a single knob: value is the attention DP size, emitted as `--attn-dp-size N`.
    // CP sizes auto-gate in the engine to the runtime derivation
    // attn_cp_size = tp/dp (a user-passed --attn-cp-size is overridden).
    // CP is single-machine only (tp_size <= 8). Interleave CP + DP-Attention
    // currently fails the runtime's attn_dp_size == 1 assert but is allowed here
    // with a warning (combined support is planned upstream). No `cpStrategy`
    // knob: DeepSeek-V4 supports only interleave (the runtime rejects zigzag).
    attention: {
      // Non-NPU DeepSeek-V4 asserts attn_dp_size == 1 for interleave prefill CP
      // (see python/sglang/srt/arg_groups/deepseek_v4_hook.py).
      interleaveCpRequiresDp1: (s) => !["a3", "a5"].includes(s.hw),
      knobs: [
        { id: "tp", label: "TP", values: [
          null,
          { value: 1, hide: { variant: ["pro"] } },
          { value: 2, hide: { variant: ["pro"] } },
          4,
          8,
          // 16 needs 16 ranks, so it is absent on single-node rather than
          // listed as "(n/a)". Switch the Deploy panel's Nodes to Multi-Node
          // to get it back.
          { value: 16, hide: { workerNnodes: [1] } },
        ]},
        { id: "cp", label: "CP",
          values: [null, { value: 1, label: "Off" }, 2, 4, 8],
          disable: [
            { when: { workerNnodes: [2] },
              reason: "Prefill Context Parallel is single-machine only (SGLang asserts tp_size <= 8; cross-machine CP has precision issues)." },
          ] },
        { id: "dpAttn", label: "DP-Attention",
          // The low-latency and balanced PD roles run TP-only. That is what lets
          // their decode ladders run to the full ceiling (8, 32 on Pro Official
          // low-latency, and 96): the ceiling
          // is server-wide and floor-divided by attn_dp_size, so only at attn_dp_size
          // 1 is it also the per-rank batch. Forced rather than left to the
          // reader, because switching DP on would cut the slots per rank without
          // changing either flag in the command — the ladder would still read 96
          // while the role could only ever fill 12. High-throughput is the DP
          // point and is deliberately absent here.
          forceOff: [
            { when: { hw: ["mi355x"], strategy: ["low-latency", "balanced"],
                      pdMode: ["prefill", "decode"] },
              stripEnv: ["SGLANG_SHARED_EXPERT_TP1",
                         "SGLANG_DP_SHARED_EXPERT_LOCAL",
                         "SGLANG_DP_USE_GATHERV",
                         "SGLANG_DP_USE_REDUCE_SCATTER"],
              reason: "The low-latency and balanced PD roles are TP-only, which is what makes --cuda-graph-bs-decode equal the full ceiling. --max-running-requests is server-wide and floor-divided by attn_dp_size, so DP would cut the per-rank batch below the captured graphs." },
          ],
          values: [
            null,
            false,
            { value: 1, hide: { variant: ["pro"] } },
            { value: 2, hide: { variant: ["pro"] } },
            4,
            8,
            // Multi-node only; hidden rather than shown as "(n/a)".
            { value: 16, hide: { workerNnodes: [1] } },
          ],
          labels: { "auto": "Auto", "false": "Off" } },
      ],
    },

    // ----- Card 2: "MoE Parallelism" -----
    moe: {
      backend: {
        options: [
          { id: null,                label: "Inherited" },
          // ROCm offers only the two MORI entries below. DeepEP, FlashInfer and
          // Marlin stay hidden there: no ROCm recipe in this cookbook uses them,
          // and no ROCm cell carries a MoE backend flag, so nothing a reader can
          // select loses its derived value.
          { id: "deepep",            label: "DeepEP",
            flags: ["--moe-a2a-backend deepep"],
            hide: { hw: ["mi300x", "mi355x"] } },
          // Expert dispatch tuning belongs to this opt-in MoE backend. The
          // default PD recipes use TP MoE or MegaMoE, so MORI-IO alone does not
          // need MORI_EP_LAUNCH_CONFIG_MODE.
          { id: "mori",              label: "MORI",
            flags: ["--moe-a2a-backend mori"],
            env: ["MORI_EP_LAUNCH_CONFIG_MODE=AUTO"],
            envWhen: { hw: ["mi355x"], variant: ["pro", "pro-official"], quant: ["fp4"] },
            hide: { hw: ["h100", "h200", "b200", "b300", "gb200", "gb300",
                         "rtxpro6000", "rtx5090", "dgx-spark"] } },
          // No strategy gate — the Playground allows MegaMoE on any strategy for
          // experimentation (docs recommend it on high-throughput).
          //
          // Two implementations sit behind one option. On Blackwell it is the
          // DeepGEMM MegaMoE, tuned through the Quantization knob below. On
          // MI355X it is Aiter MegaMoEv2 (sgl-project/sglang#35619), which the
          // a2a backend selects on ROCm. MTPR has to cover the
          // per-rank prefill chunk (--chunked-prefill-size / dp_size, i.e.
          // 65536 / 8 on the DP8 recipes); tokens past it silently fall back to
          // fused MoE. MegaMoEv2 also addresses its dispatch/combine buffers
          // through MORI's symmetric heap, whose 4 GiB default overflows at the
          // ~4.2 GiB MegaMoEv2 wants at MTPR 8192 — hence the size here. The
          // Preserve the legacy manual backend preset. The MI355X Pro PD
          // deployment recipes inherit a minimal configuration instead.
          { id: "megamoe",           label: "MegaMoE",
            // Same flag, two implementations. On ROCm it is Aiter MegaMoEv2,
            // which reaches its dispatch/combine buffers through MORI's
            // symmetric heap, so the label says MORI there.
            labelWhen: [{ when: { hw: ["mi300x", "mi355x"] },
                          label: "MORI MegaMoE" }],
            flags: ["--moe-a2a-backend megamoe"],
            requiresHw: ["b200", "b300", "gb200", "gb300", "mi355x"],
            env: ["SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=8192",
                  "SGLANG_AMD_FLYDSL_MEGA_QUANT=a8w4",
                  "MORI_SHMEM_HEAP_SIZE=8G"],
            envOverrides: [
              { when: { hw: ["mi355x"], variant: ["pro", "pro-official"], quant: ["fp4"] },
                env: ["SGLANG_AMD_FLYDSL_MEGA_QUANT=a8w4", "MORI_SHMEM_HEAP_SIZE=8G"] },
            ],
            envWhen: { hw: ["mi355x"] } },
          { id: "flashinfer_mxfp4",  label: "FlashInfer (MXFP4)",
            flags: ["--moe-runner-backend flashinfer_mxfp4"],
            hide: { hw: ["mi300x", "mi355x"] },
            // FlashInfer is a CUDA kernel. On NPU the option stays visible but
            // greyed, so the reason reaches the reader instead of the chip just
            // vanishing (kimi-k3 carries the same rule).
            disable: [{ when: { hw: ["a3", "a5"] },
              reason: "FlashInfer is a CUDA kernel and is not supported on NPU." }] },
          { id: "marlin",            label: "Marlin (W4A16)",
            flags: ["--moe-runner-backend marlin"],
            hide: { hw: ["mi300x", "mi355x"] },
            disable: [{ when: { hw: ["a3", "a5"] },
              reason: "Marlin is a CUDA kernel and is not supported on NPU." }] },
        ],
      },
      // DeepGEMM MegaMoE only: the ROCm build is quantized through the backend
      // option's own SGLANG_AMD_FLYDSL_MEGA_QUANT, so neither the knob nor its
      // per-rank token budget applies there.
      megamoeQuant: {
        hideHw: ["mi300x", "mi355x"],
        stripEnv: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"],
        options: [
          { id: "w4a8", label: "W4A8",
            env: ["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320"] },
          { id: "w4a4", label: "W4A4",
            flags: ["--enable-w4a4-mxfp4-megamoe"],
            env: ["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320"] },
        ],
      },
      ep: { label: "EP", values: [
        null,
        { value: 1, hide: { variant: ["pro"] } },
        { value: 2, hide: { variant: ["pro"] } },
        4,
        8,
        // Multi-node only; hidden rather than shown as "(n/a)".
        { value: 16, hide: { nodes: ["single"] } },
      ]},
    },

    // ----- Card 3: "Parsers" -----
    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser deepseek-v4" },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser deepseekv4" },
      ],
    },

    // ----- Card 4: "Speculative Decoding" -----
    speculative: {
      options: [
        { id: "current",    label: "Inherited from base" },
        { id: "off",        label: "Off (greedy)" },
        // Both EAGLE/MTP shapes are for the original Flash / Pro checkpoints,
        // which bundle an MTP head. Pro Official (0813) ships a DSpark head
        // and no MTP head, so neither shape is offered there — the same reason
        // they are hidden on Flash Official and Flash Vision.
        { id: "mtp-314",    label: "EAGLE / MTP 3-1-4",
          flags: ["--speculative-algorithm EAGLE", "--speculative-num-steps 3",
                  "--speculative-eagle-topk 1", "--speculative-num-draft-tokens 4"],
          hide: { variant: ["flash-official", "flash-vision", "pro-official"] } },
        { id: "mtp-112",    label: "EAGLE / MTP 1-1-2",
          flags: ["--speculative-algorithm EAGLE", "--speculative-num-steps 1",
                  "--speculative-eagle-topk 1", "--speculative-num-draft-tokens 2"],
          hide: { variant: ["flash-official", "flash-vision", "pro-official"] } },
        { id: "dspark",     label: "DSpark",
          flags: ["--speculative-algorithm DSPARK"],
          hide: { variant: ["flash", "pro"] },
          disable: [
            { when: { dpAttnOn: [true], hw: ["h100", "h200", "b200", "b300", "gb200", "gb300", "rtxpro6000", "rtx5090", "dgx-spark"] },
              reason: "DSpark is not compatible with DP Attention on the current release. For a DP + DSpark agentic recipe, see the cookbook §3.6 (B200) / §3.7 (MI355X) notes." },
            { when: { dpAttnOn: [true], hw: ["mi355x"], variant: ["flash", "flash-official", "flash-vision"] },
              reason: "DSpark is not compatible with DP Attention on the current release. For a DP + DSpark agentic recipe, see the cookbook §3.6 (B200) / §3.7 (MI355X) notes." },
            { when: { dpAttnOn: [true], hw: ["mi355x"], quant: ["fp8", "nvfp4"] },
              reason: "DSpark is not compatible with DP Attention on the current release. For a DP + DSpark agentic recipe, see the cookbook §3.6 (B200) / §3.7 (MI355X) notes." },
            { when: { hw: ["mi300x"] },
              reason: "DSpark on ROCm is documented for MI355X Pro Official (0813); MI300X still requires CUDA." },
          ] },
        { id: "ngram",      label: "NGRAM",
          flags: ["--speculative-algorithm NGRAM",
                  "--speculative-num-draft-tokens 16",
                  "--speculative-ngram-max-bfs-breadth 10"],
          disable: { dpAttnOn: [true] },
          disableReason: "NGRAM is incompatible with DP-Attention. Turn DP-Attention off in the Attention card above to use NGRAM." },
        { id: "dflash",     label: "DFlash", disabled: true,
          disableReason: "Coming soon — pending DFlash kernel integration." },
      ],
    },

    // ----- Card 5: "PD Disaggregation" -----
    pdDisagg: {
      modes: [
        { id: "off",     label: "Off" },
        // The AMD role flags are the MI355X 1P x 1D agentic recipe. Both roles
        // are gated by `when` because the sizing is ROCm-specific, and they
        // differ in two places: the prefill worker runs eager (the dsv4 indexer's
        // prefill path is not graph-captured) and dispatches whole chunked-prefill
        // batches over MORI, while the decode worker captures graphs for its
        // small batch ladder and dispatches at most a step's worth of tokens.
        { id: "prefill", label: "Prefill role",
          when: { hw: ["mi355x"], strategy: ["low-latency"] },
          flags: [
            "--load-balance-method round_robin",
            "--tokenizer-worker-num 8",
            "--stream-interval 20",
            "--max-running-requests 8",
            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
            `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'`,
            "--load-publish-endpoint auto",
          ] },
        { id: "decode",  label: "Decode role",
          when: { hw: ["mi355x"], strategy: ["low-latency"] },
          flags: [
            "--load-balance-method round_robin",
            "--tokenizer-worker-num 8",
            "--stream-interval 20",
            "--max-running-requests 8",
            "--cuda-graph-bs-decode 1 2 3 4 5 6 7 8",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
          ] },
      ],
      // MORI is listed first because it is the transport every ROCm recipe in
      // this cookbook uses. It is hidden on non-ROCm platforms, and the engine
      // picks the first VISIBLE entry as the default, so Mooncake stays the
      // default there.
      transferBackends: [
        // MORI-IO transport is AMD-only — hidden on every non-ROCm platform.
        { id: "mori",     label: "MORI",
          hide: { hw: ["h100", "h200", "b200", "b300", "gb200", "gb300",
                       "rtxpro6000", "rtx5090", "dgx-spark"] },
          defaultWhen: { hw: ["mi300x", "mi355x"] },
          // MORI-IO transport tuning only — this card moves KV between the two
          // workers. The per-rank dispatch budget is sized per role (see
          // `modes` above). SGLANG_MORI_COMBINE_DTYPE is not here: it is read
          // by the MoE MORI dispatcher (token_dispatcher/moriep.py), not by
          // MORI-IO, and `auto` is what that code does when it is unset.
          env: [
            "MORI_IO_SQ_BACKOFF_TIMEOUT_US=500000",
            "MORI_IO_QP_MAX_SEND_WR=32767",
          ],
          envOverrides: [
            { when: { hw: ["mi355x"], variant: ["pro", "pro-official"], quant: ["fp4"],
                      strategy: ["high-throughput"] },
              env: ["MORI_IO_QP_MAX_SEND_WR=32767", "MORI_IO_QP_MAX_CQE=32768"] },
            { when: { hw: ["mi355x"], variant: ["pro", "pro-official"], quant: ["fp4"] },
              env: [] },
          ],
          envWhen: { hw: ["mi300x", "mi355x"] } },
        { id: "mooncake", label: "Mooncake",
          env: [
            "NCCL_MNNVL_ENABLE=1",
            "NCCL_CUMEM_ENABLE=1",
            "SGLANG_CUSTOM_MEM_POOL=True",
            "MC_FORCE_MNNVL=1",
          ],
          envWhen: { hw: ["gb200", "gb300"] } },
        { id: "nixl",     label: "NIXL" },
      ],
      // `auto` is a sentinel (emits no --disaggregation-ib-device flag).
      // The mlx5 names are ConnectX; ROCm nodes enumerate their NICs as rdmaN,
      // so the two families are mutually hidden. The AMD entry is the full
      // 8-NIC list in one value because --disaggregation-ib-device takes a
      // comma list, and the order is the MI355X NUMA-local pairing.
      ibDevices: [
        { id: "auto", label: "Auto" },
        { id: "mlx5_0", label: "mlx5_0", hide: { hw: ["mi300x", "mi355x"] } },
        { id: "mlx5_7", label: "mlx5_7", hide: { hw: ["mi300x", "mi355x"] } },
        { id: "rdma3,rdma0,rdma2,rdma1,rdma7,rdma4,rdma6,rdma5",
          label: "rdma0-7 (all NICs)",
          // PD deployment recipes inherit Auto; the NIC list is an explicit
          // Playground override. Legacy single-node bases retain their preset.
          defaultWhen: { hw: ["mi355x"], nodes: ["single"] },
          hide: { hw: ["h100", "h200", "b200", "b300", "gb200", "gb300", "rtxpro6000", "rtx5090", "dgx-spark"] } },
      ],
      // Router fronting the prefill + decode roles; substitute <prefill-host>/<decode-host>.
      router: {
        port: 8000,
        command:
`sgl-router \\
  --model-id {{MODEL_NAME}} \\
  --no-tokenizer \\
  --worker-urls http://<prefill-host>:{{PREFILL_PORT}} http://<decode-host>:{{DECODE_PORT}} \\
  --host 0.0.0.0 --port {{ROUTER_PORT}} \\
  --disable-circuit-breaker`,
      },
      // The MI355X roles above size for low latency: TP-only, a running-request
      // ceiling in the single digits, and a MORI dispatch budget per role. The
      // high-throughput point is the same two roles re-sized against the DP
      // base cell — TP8/DP8 and the wider batch come from that cell, so these
      // only carry what the operating point itself changes. The decode graph
      // ladder grows to 32 to cover the larger steady-state batch, and
      // --enable-cache-report surfaces the prefix hit rate that decides whether
      // the offload tier is paying for itself at this concurrency.
      // The balanced point sits between the two: TP-only like low-latency, but
      // with a 96-request ceiling and a HiCache tier under the prefill role
      // (see the hicache roleOverride below) instead of low-latency's bare KV
      // pool or high-throughput's linker. Its prefill role is the one that
      // still re-sizes --tp and --chunked-prefill-size, because the balanced
      // base cell is a DP recipe for aggregated serving.
      //
      // Low-latency on Pro Official (0813) keeps the base cell's TP8 on both
      // roles and adds the bundled DSpark head at block size 6 (steps / topk /
      // draft tokens are derived from it), a 32-request ceiling, and the linker
      // under the prefill role (see the umbp roleOverride below).
      //
      // None of these roles re-value --mem-fraction-static or
      // --swa-full-tokens-ratio: the base cell's values stand, so the rendered
      // command differs from the Deploy command only where the ROLE differs.
      // High-throughput is the exception and still sets 0.92, which the §3.8
      // MegaMoE heap sizing depends on.
      //
      // The base cell's --prefill-decode-interval and the decode role's
      // --chunked-prefill-size are aggregated-serving knobs, so the roles drop
      // them.
      roleOverrides: [
        { mode: "prefill",
          when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
                  strategy: ["low-latency"] },
          env: ["SGLANG_DSV4_UNIFIED_KV_FP8=1", "SGLANG_DSV4_DENSE_MXSCALE=1"],
          stripFlags: ["--prefill-decode-interval"],
          flags: [
            "--load-balance-method round_robin",
            "--tokenizer-worker-num 8",
            "--stream-interval 20",
            "--speculative-dspark-block-size 6",
            "--max-running-requests 32",
            "--chunked-prefill-size 16384",
            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
            "--context-length 1048576",
            "--optimistic-prefill-attempts 2",
            "--watchdog-timeout 3600",
            "--enable-metrics",
            "--enable-cache-report",
            `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'`,
            "--load-publish-endpoint auto",
          ] },
        { mode: "decode",
          when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
                  strategy: ["low-latency"] },
          env: ["SGLANG_DSV4_UNIFIED_KV_FP8=1", "SGLANG_DSV4_DENSE_MXSCALE=1",
                "MORI_MAX_DISPATCH_TOKENS_DECODE=448"],
          stripFlags: ["--prefill-decode-interval", "--chunked-prefill-size"],
          flags: [
            "--load-balance-method round_robin",
            "--tokenizer-worker-num 8",
            "--stream-interval 20",
            "--speculative-dspark-block-size 6",
            "--max-running-requests 32",
            "--cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
          ] },
        // Balanced on Pro Official is the same asymmetric TP4 / TP8 DSpark pair
        // re-sized for a 96-request ceiling, at gamma 3 rather than 6: the
        // larger batch leaves less verify headroom per request. The balanced
        // base cell is a target-only DP recipe, so the roles add DSpark back.
        { mode: "prefill",
          when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
                  strategy: ["balanced"] },
          env: ["SGLANG_DSV4_UNIFIED_KV_FP8=1", "SGLANG_DSV4_DENSE_MXSCALE=1"],
          stripFlags: ["--prefill-decode-interval"],
          flags: [
            "--tp 4",
            "--load-balance-method round_robin",
            "--speculative-algorithm DSPARK",
            "--speculative-dspark-block-size 3",
            "--max-running-requests 96",
            "--chunked-prefill-size 16384",
            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
            "--context-length 1048576",
            "--optimistic-prefill-attempts 2",
            "--watchdog-timeout 3600",
            "--enable-metrics",
            "--enable-cache-report",
            `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'`,
            "--load-publish-endpoint auto",
          ] },
        { mode: "decode",
          when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
                  strategy: ["balanced"] },
          env: ["SGLANG_DSV4_UNIFIED_KV_FP8=1", "SGLANG_DSV4_DENSE_MXSCALE=1",
                "MORI_MAX_DISPATCH_TOKENS_DECODE=256"],
          stripFlags: ["--prefill-decode-interval", "--chunked-prefill-size"],
          flags: [
            "--load-balance-method round_robin",
            "--speculative-algorithm DSPARK",
            "--speculative-dspark-block-size 3",
            "--max-running-requests 96",
            "--cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
          ] },
        { mode: "prefill",
          when: { hw: ["mi355x"], strategy: ["balanced"] },
          flags: [
            "--load-balance-method round_robin",
            "--max-running-requests 96",
            "--chunked-prefill-size 16384",
            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
            `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'`,
            "--load-publish-endpoint auto",
          ] },
        // TP-only, so the server-wide ceiling is also the per-rank batch and
        // the graph ladder runs all the way to 96.
        { mode: "decode",
          when: { hw: ["mi355x"], strategy: ["balanced"] },
          flags: [
            "--load-balance-method round_robin",
            "--max-running-requests 96",
            "--cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
          ] },
        // High-throughput on Pro Official is the DP-attention arm of the agentic
        // PD recipe. Both roles keep the base cell's TP8 / DP8 and add DSpark at
        // gamma 3, as balanced does. The 256-concurrency preset uses a
        // 512-request ceiling and decode graphs up to 64 per DP rank.
        //
        // The roles use DIFFERENT MoE parallelism, each matched to its work.
        // Prefill goes EP8 on Aiter MegaMoEv2 (sgl-project/sglang#35619): at a
        // 65536-token chunk, splitting the experts across ranks is what makes
        // the batch affordable, and the all-to-all it costs is amortized over
        // that many tokens. Decode stays TP8 (no --ep, no --moe-a2a-backend),
        // because an all-to-all over a few tokens per step costs more than the
        // replicated-expert path it would replace. The a2a backend follows from
        // that choice rather than being a separate one: it names the dispatch
        // path for expert parallelism, so at EP1 there is nothing for it to name.
        //
        // The four DP comm vars drive the all_gatherv / reduce_scatterv path —
        // exactly what decode's TP-MoE uses and what prefill's all-to-all
        // replaces — so they go to 0 on prefill and stay as the base cell sets
        // them on decode. Both on at once is two comm schemes over the same
        // tokens. Shared-expert fusion stays as the base cell sets it.
        //
        // SGLANG_DSV4_UNIFIED_KV_FP8 splits the single bf16 unified KV pool into
        // parallel nope-fp8 and rope-bf16 pools, a layout that only matches the
        // unified_kv_triton kernels the base cell already selects. Both roles
        // carry it because the PD handshake rejects disagreeing KV layouts; the
        // DSpark draft worker stays bf16 either way.
        { mode: "prefill",
          when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
                  strategy: ["high-throughput"] },
          env: ["SGLANG_DSV4_UNIFIED_KV_FP8=1",
                // Default MTPR 8192 covers the per-rank chunk: 65536 / 8.
                "SGLANG_AMD_FLYDSL_MEGA_QUANT=a8w4",
                // Static heap mode is the default. The 8 GiB size overrides
                // MORI's 4 GiB default to fit MegaMoEv2's ~4.2 GiB buffers at
                // MTPR 8192, within the headroom left by mem-fraction-static 0.92.
                "MORI_SHMEM_HEAP_SIZE=8G",
                "SGLANG_SHARED_EXPERT_TP1=0",
                "SGLANG_DP_SHARED_EXPERT_LOCAL=0",
                "SGLANG_DP_USE_GATHERV=0",
                "SGLANG_DP_USE_REDUCE_SCATTER=0"],
          // The base cell sets all four to 1 for the DP comm path; re-value them
          // rather than emitting both assignments.
          stripEnv: ["SGLANG_SHARED_EXPERT_TP1", "SGLANG_DP_SHARED_EXPERT_LOCAL",
                     "SGLANG_DP_USE_GATHERV", "SGLANG_DP_USE_REDUCE_SCATTER"],
          stripFlags: ["--prefill-decode-interval"],
          flags: [
            "--load-balance-method round_robin",
            "--speculative-algorithm DSPARK",
            "--speculative-dspark-block-size 3",
            "--enable-dp-lm-head",
            "--ep 8",
            "--moe-a2a-backend megamoe",
            "--moe-dense-tp-size 1",
            "--mem-fraction-static 0.92",
            "--max-running-requests 512",
            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
            "--context-length 1048576",
            "--optimistic-prefill-attempts 2",
            "--watchdog-timeout 3600",
            "--enable-metrics",
            "--enable-cache-report",
            `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'`,
            "--load-publish-endpoint auto",
          ] },
        { mode: "decode",
          when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
                  strategy: ["high-throughput"] },
          // Same value as prefill — the handshake compares KV layouts.
          env: ["SGLANG_DSV4_UNIFIED_KV_FP8=1", "SGLANG_DSV4_DENSE_MXSCALE=1",
                "MORI_MAX_DISPATCH_TOKENS_DECODE=256"],
          stripFlags: ["--prefill-decode-interval", "--chunked-prefill-size"],
          flags: [
            "--load-balance-method round_robin",
            "--speculative-algorithm DSPARK",
            "--speculative-dspark-block-size 3",
            "--enable-dp-lm-head",
            "--mem-fraction-static 0.92",
            "--max-running-requests 512",
            "--cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
          ] },
        { mode: "prefill",
          when: { hw: ["mi355x"], strategy: ["high-throughput"] },
          flags: [
            "--load-balance-method round_robin",
            "--mem-fraction-static 0.92",
            "--max-running-requests 256",
            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
            "--enable-cache-report",
            `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'`,
            "--load-publish-endpoint auto",
          ] },
        { mode: "decode",
          when: { hw: ["mi355x"], strategy: ["high-throughput"] },
          flags: [
            "--load-balance-method round_robin",
            "--mem-fraction-static 0.92",
            "--max-running-requests 256",
            "--cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32",
            "--context-length 1048576",
            "--watchdog-timeout 3600",
            "--enable-metrics",
          ] },
      ],
      // MI355X fronts the 1P x 1D agentic pair with cache_aware --dp-aware, which keeps a
      // conversation on the prefill DP rank holding its prefix (decode keeps power_of_two);
      // it learns prefixes from the prefill roles' KV events and needs a tokenizer.
      //
      // The DP-attention arm raises the router's timeouts to 4 h: the defaults (300 s to the
      // first response bytes, 600 s per request) abort requests queued behind an overloaded
      // prefill, and an abort mid-RDMA-write wedges that prefill DP's MORI transfers. Raising
      // them also delays the abort of a wedged worker, so only this pair gets them; first match
      // wins, so it goes first.
      routerOverrides: [
        { when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
                  strategy: ["high-throughput"] },
          command:
`sgl-router \\
  --model-id {{MODEL_NAME}} \\
  --worker-urls http://<prefill-host>:{{PREFILL_PORT}} http://<decode-host>:{{DECODE_PORT}} \\
  --host 0.0.0.0 --port {{ROUTER_PORT}} \\
  --policy cache_aware --dp-aware \\
  --disable-circuit-breaker \\
  --request-timeout-secs 14400 \\
  --stream-idle-timeout-secs 14400 \\
  --stale-request-timeout-secs 14400` },
        { when: { hw: ["mi355x"] },
          command:
`sgl-router \\
  --model-id {{MODEL_NAME}} \\
  --worker-urls http://<prefill-host>:{{PREFILL_PORT}} http://<decode-host>:{{DECODE_PORT}} \\
  --host 0.0.0.0 --port {{ROUTER_PORT}} \\
  --policy cache_aware --dp-aware \\
  --disable-circuit-breaker` },
      ],
    },

    // ----- Card 6: "Hierarchical KV Cache" -----
    hicache: {
      excludesHw: ["rtxpro6000"],
      // Decode-side radix cache rejects HiCache on SWA models
      // (validate_decode_radix_cache), so the card is prefill and aggregated only.
      excludesPdModes: ["decode"],
      // AMD ROCm (MI300X/MI325X/MI350X/MI355X): page_first_direct + direct io.
      amdIo: { memLayout: "page_first_direct", ioBackend: "direct", ratio: 4 },
      roleOverrides: [
        {
          when: {
            hw: ["mi355x"], variant: ["pro"], quant: ["fp4"],
            strategy: ["low-latency"], nodes: ["single"],
          },
          mode: "prefill",
          transferBackend: "mori",
          memLayout: "page_first",
          ioBackend: "direct",
          ratio: 5,
          writePolicy: "write_through",
          prefetchPolicy: "best_effort",
        },
        // Balanced on Pro Official: the same shape at a smaller ratio. 2.5 is
        // what the 96-request ceiling leaves room for once mem-fraction-static
        // drops to 0.86 — the host tier competes with the KV pool for the
        // headroom the prefill role gives up. The role defaults to UMBP
        // instead; this applies once the UMBP card is switched off.
        {
          when: {
            hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"],
            strategy: ["balanced"], nodes: ["single"],
          },
          mode: "prefill",
          transferBackend: "mori",
          memLayout: "page_first",
          ioBackend: "direct",
          ratio: 2.5,
          writePolicy: "write_through",
          prefetchPolicy: "best_effort",
        },
      ],
      amdStorageFileOnly: true,
      backends: [
        { id: null,        label: "Auto" },
        { id: "file",      label: "File" },
        { id: "mooncake",  label: "Mooncake",
          hide: { hw: ["mi300x", "mi355x"] } },
        { id: "hf3fs",     label: "HF3FS",
          hide: { hw: ["mi300x", "mi355x"] } },
        { id: "nixl",      label: "NIXL",
          hide: { hw: ["mi300x", "mi355x"] } },
      ],
      writePolicies: [
        { id: "auto",                    label: "Auto" },
        { id: "write_through",           label: "Write-through" },
        { id: "write_back",              label: "Write-back" },
        { id: "write_through_selective", label: "Write-through (selective)" },
      ],
    },

    // ----- Card 7: "Unified Cache External Linker" -----
    // Named for the flags it owns. UMBP is one backend of this feature
    // (--unified-cache-external-linker-backend mori), not the feature itself.
    // Sits beside HiCache rather than inside it. HiCache is a tiered cache
    // (GPU -> pinned host -> optional storage); UMBP links the unified radix
    // tree DIRECTLY to an external store with no host tier at all, so the two
    // are alternatives and sglang rejects them together. Enabling this card
    // therefore strips the HiCache family from the command.
    //
    // ROCm-only in practice: the store is MORI's buffer pool, the same
    // transport the PD roles use, and there is no CUDA recipe for it yet.
    umbp: {
      onlyHw: ["mi300x", "mi355x"],
      // No `requiresDpAttention`: the linker runs under pure TP as well, and the
      // TP-only Pro Official prefill roles below are that shape.
      // DP attention is a sizing question, not a prerequisite — the linker keys
      // by rank, so an 8-rank worker under pure TP opens eight keyspaces holding
      // eight copies of the same MLA KV, and the tier holds an eighth of the
      // distinct tokens its byte budget suggests. DP attention collapses the
      // keys onto one shared keyspace. Cookbook §3.9 explains the trade.
      //
      // The Pro Official prefill roles ship with the linker on. The tier lives
      // in a standalone umbp_standalone_server on the prefill node (cookbook
      // §3.9), reached over the socket in UMBP_STANDALONE_ADDRESS.
      roleOverrides: [
        { mode: "prefill",
          when: { hw: ["mi355x"], variant: ["pro-official"], quant: ["fp4"], nodes: ["single"],
                  strategy: ["low-latency", "balanced", "high-throughput"] },
          enable: true,
          env: ["UMBP_STANDALONE_ADDRESS=unix:///tmp/umbp/standalone.grpc.sock"],
          note: "Start the UMBP tier server on the prefill node first (cookbook §3.9): UMBP_DRAM_CAPACITY=1500000000000 UMBP_DRAM_USE_HUGEPAGES=1 UMBP_SSD_ENABLED=0 umbp_standalone_server unix:///tmp/umbp/standalone.grpc.sock" },
      ],
      defaultBackend: "mori",
      backends: [
        { id: "mori",     label: "MORI (UMBP)" },
        { id: "mooncake", label: "Mooncake" },
      ],
    },

    // ----- Card 8: "HiSparse" -----
    // Decode-only: shown/emitted only when the live PD-Disagg mode is `decode`.
    hisparse: {
      requiredFlags: [
        "--disable-radix-cache",
      ],
      config: { top_k: 2048, device_buffer_size: 6144 },
      hostRatios: [
        { id: 5,  label: "5 (~1TB host)" },
        { id: 10, label: "10 (~2TB host)" },
      ],
      defaultHostRatio: 10,
    },

    flagSelects: [
      {
        id: "dsparkDraftTokens",
        title: "DSpark Proposed Draft Tokens",
        showWhen: (base) =>
          (base.variant === "flash-official" || base.variant === "pro-official") &&
          base.specAlgorithm === "DSPARK",
        control: "slider",
        stripPrefixes: ["--speculative-dspark-block-size"],
        options: [
          { id: "auto", label: "Checkpoint default" },
          { id: "1", label: "1", flags: ["--speculative-dspark-block-size 1"] },
          { id: "2", label: "2", flags: ["--speculative-dspark-block-size 2"] },
          { id: "3", label: "3", flags: ["--speculative-dspark-block-size 3"] },
          { id: "4", label: "4", flags: ["--speculative-dspark-block-size 4"] },
          { id: "5", label: "5", flags: ["--speculative-dspark-block-size 5"] },
          { id: "6", label: "6", flags: ["--speculative-dspark-block-size 6"] },
        ],
      },
    ],
  },

  cells: [
    // ====================================================================
    // B200 + FP4
    // ====================================================================
    {
      match: { hw: "b200", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend deepep",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=4096",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--chunked-prefill-size 32768",
        "--swa-full-tokens-ratio 0.1",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--mem-fraction-static 0.92",
        "--cuda-graph-max-bs-decode 256",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.835",
        "--cuda-graph-max-bs-decode 544",
        "--swa-full-tokens-ratio 0.075",
        "--chunked-prefill-size 65536",
        "--tokenizer-worker-num 8",
        "--enable-prefill-delayer",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "b300", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--disable-flashinfer-autotune",
        "--chunked-prefill-size 32768",
        "--swa-full-tokens-ratio 0.1",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--mem-fraction-static 0.92",
        "--cuda-graph-max-bs-decode 256",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.835",
        "--cuda-graph-max-bs-decode 544",
        "--swa-full-tokens-ratio 0.075",
        "--chunked-prefill-size 65536",
        "--tokenizer-worker-num 8",
        "--enable-prefill-delayer",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // B200 + NVFP4
    // ====================================================================
    {
      match: { hw: "b200", variant: "pro", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "b200", variant: "flash", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // B200 + NVFP4 — Official (0731 / 0813)
    // Mirrors the Flash/Pro NVFP4 cells; the official checkpoints bundle a
    // DSpark draft head, so low-latency uses `--speculative-algorithm DSPARK`
    // instead of the EAGLE shape flags. Verified on 8xB200 (GSM8K + AIME25,
    // sgl-eval; see the benchmarks entries).
    // ====================================================================
    {
      match: { hw: "b200", variant: "flash-official", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "pro-official", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // B300 + NVFP4
    // ====================================================================
    {
      match: { hw: "b300", variant: "flash", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "pro", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // B300 + NVFP4 — Official (0731 / 0813)
    // Mirrors the Flash/Pro NVFP4 cells; the official checkpoints bundle a
    // DSpark draft head, so low-latency uses `--speculative-algorithm DSPARK`
    // instead of the EAGLE shape flags. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "b300", variant: "flash-official", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "pro-official", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // GB200 + FP4
    // ====================================================================
    {
      match: { hw: "gb200", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "multi-2" },
      verified: true,
      env: [
        "NCCL_MNNVL_ENABLE=1",
        "NCCL_CUMEM_ENABLE=1",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      verified: true,
      env: [
        "NCCL_MNNVL_ENABLE=1",
        "NCCL_CUMEM_ENABLE=1",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--mem-fraction-static 0.78",
        "--cuda-graph-max-bs-decode 64",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "multi-2" },
      verified: true,
      env: [
        "NCCL_MNNVL_ENABLE=1",
        "NCCL_CUMEM_ENABLE=1",
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.78",
        "--cuda-graph-max-bs-decode 64",
        "--max-running-requests 256",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // GB200 + NVFP4
    // ====================================================================
    {
      match: { hw: "gb200", variant: "flash", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "pro", quant: "nvfp4", strategy: "low-latency", nodes: "multi-2" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // GB200 + NVFP4 — Official (0731 / 0813)
    // Mirrors the Flash/Pro NVFP4 cells; the official checkpoints bundle a
    // DSpark draft head, so low-latency uses `--speculative-algorithm DSPARK`
    // instead of the EAGLE shape flags. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "gb200", variant: "flash-official", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "pro-official", quant: "nvfp4", strategy: "low-latency", nodes: "multi-2" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // GB300 + FP4
    // ====================================================================
    {
      match: { hw: "gb300", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--mem-fraction-static 0.9",
        "--cuda-graph-max-bs-decode 128",
        "--max-running-requests 256",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.9",
        "--cuda-graph-max-bs-decode 128",
        "--max-running-requests 256",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // GB300 + FP4 — Pro Official (0813)
    //
    // The 0813 checkpoint bundles a DSpark draft head, so the low-latency
    // recipe uses `--speculative-algorithm DSPARK` and omits the EAGLE shape
    // flags (SGLang reads gamma from the checkpoint). EAGLE loads on this
    // checkpoint without erroring but accepts no draft tokens.
    // ====================================================================
    {
      match: { hw: "gb300", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // --max-running-requests is server-wide and floor-divided by attn_dp_size,
      // so 512 gives 128 running slots per DP rank. That is the point where both
      // the slot budget and the KV pool run full on this topology; the three
      // memory flags together are what keep the KV pool large enough to reach it.
      match: { hw: "gb300", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.9",
        "--cuda-graph-max-bs-decode 128",
        "--max-running-requests 512",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // B200 + FP4 — Pro Official (0813)
    // Mirrors the verified Pro cells; speculative decoding re-fitted to the
    // bundled DSpark head. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "b200", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: ["SGLANG_OPT_USE_TOPK_V2=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // DSpark is incompatible with DP attention -> target-only.
      match: { hw: "b200", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: ["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=4096", "SGLANG_OPT_USE_TOPK_V2=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--chunked-prefill-size 32768",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.92",
        "--cuda-graph-max-bs-decode 256",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: ["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320", "SGLANG_OPT_USE_TOPK_V2=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.835",
        "--cuda-graph-max-bs-decode 544",
        "--swa-full-tokens-ratio 0.075",
        "--chunked-prefill-size 65536",
        "--tokenizer-worker-num 8",
        "--enable-prefill-delayer",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // B300 + FP4 — Pro Official (0813)
    // Mirrors the verified Pro cells; speculative decoding re-fitted to the
    // bundled DSpark head. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "b300", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // DSpark is incompatible with DP attention -> target-only.
      match: { hw: "b300", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--disable-flashinfer-autotune",
        "--chunked-prefill-size 32768",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.92",
        "--cuda-graph-max-bs-decode 256",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: ["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.835",
        "--cuda-graph-max-bs-decode 544",
        "--swa-full-tokens-ratio 0.075",
        "--chunked-prefill-size 65536",
        "--tokenizer-worker-num 8",
        "--enable-prefill-delayer",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // GB200 + FP4 — Pro Official (0813)
    // Mirrors the verified Pro cells; speculative decoding re-fitted to the
    // bundled DSpark head. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "gb200", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "multi-2" },
      verified: false,
      env: ["NCCL_MNNVL_ENABLE=1", "NCCL_CUMEM_ENABLE=1", "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // DSpark is incompatible with DP attention -> target-only.
      match: { hw: "gb200", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      verified: false,
      env: ["NCCL_MNNVL_ENABLE=1", "NCCL_CUMEM_ENABLE=1", "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend deepep",
        "--mem-fraction-static 0.78",
        "--cuda-graph-max-bs-decode 64",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "multi-2" },
      verified: false,
      env: ["NCCL_MNNVL_ENABLE=1", "NCCL_CUMEM_ENABLE=1", "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.78",
        "--cuda-graph-max-bs-decode 64",
        "--max-running-requests 256",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // H200 + FP4 — Pro Official (0813)
    // Mirrors the verified Pro cells; speculative decoding re-fitted to the
    // bundled DSpark head. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "h200", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.88",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--mem-fraction-static 0.88",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // H100 + FP4 — Pro Official (0813)
    // Mirrors the verified Pro cells; speculative decoding re-fitted to the
    // bundled DSpark head. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "h100", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "multi-2" },
      verified: false,
      env: ["SGLANG_SHARED_EXPERT_TP1=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--moe-runner-backend marlin",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.9",
        "--cuda-graph-max-bs-decode 8",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      verified: false,
      env: ["SGLANG_SHARED_EXPERT_TP1=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--moe-runner-backend marlin",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.9",
        "--cuda-graph-max-bs-decode 8",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "multi-2" },
      verified: false,
      env: ["SGLANG_SHARED_EXPERT_TP1=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--moe-runner-backend marlin",
        "--mem-fraction-static 0.9",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // MI355X + FP4 — Pro Official (0813)
    // Bundled DSpark head. Low-latency is TP-only + DSPARK on the AMD monokernel
    // (one user: cookbook §3.6); balanced / high-throughput stay target-only in
    // the Deploy panel (DP Attention).
    // The DP + DSpark agentic path is documented in cookbook §3.7.
    // ====================================================================
    {
      match: { hw: "mi355x", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      // Run end to end as generated, on a development image with the plugin of
      // sgl-amd-mono#341: "verified" once a released image carries the plugin.
      verificationStatus: "in-progress",
      // The monokernel refuses a server without SGLANG_DSV4_UNIFIED_KV_FP8=1.
      env: ["SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1", "SGLANG_DSV4_UNIFIED_KV_FP8=1", "SGLANG_USE_ROCM700A=0", "TORCH_BLAS_PREFER_HIPBLASLT=1", "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton", "AITER_BF16_FP8_MOE_BOUND=0"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--prefill-decode-interval 20",
        "--attention-backend dsv4",
        "--enable-deepseek-v4-fp4-indexer",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 16384",
        "--speculative-algorithm DSPARK",
        // The monokernel's verify step is 7 tokens a request: a block of 6 and the anchor.
        "--speculative-dspark-block-size 6",
        "--enable-amd-monokernel",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // DSpark + DP Attention is documented in cookbook §3.7, not this cell.
      match: { hw: "mi355x", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: ["SGLANG_USE_ROCM700A=0", "TORCH_BLAS_PREFER_HIPBLASLT=1", "SGLANG_SHARED_EXPERT_TP1=1", "SGLANG_DP_SHARED_EXPERT_LOCAL=1", "SGLANG_DP_USE_GATHERV=1", "SGLANG_DP_USE_REDUCE_SCATTER=1", "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton", "AITER_BF16_FP8_MOE_BOUND=0"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 20",
        "--attention-backend dsv4",
        "--enable-deepseek-v4-fp4-indexer",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // DSpark + DP Attention is documented in cookbook §3.7 and in the PD roles
      // above (§3.8), not this cell.
      match: { hw: "mi355x", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: ["SGLANG_USE_ROCM700A=0", "TORCH_BLAS_PREFER_HIPBLASLT=1", "SGLANG_SHARED_EXPERT_TP1=1", "SGLANG_DP_SHARED_EXPERT_LOCAL=1", "SGLANG_DP_USE_GATHERV=1", "SGLANG_DP_USE_REDUCE_SCATTER=1", "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton", "AITER_BF16_FP8_MOE_BOUND=0"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 20",
        "--attention-backend dsv4",
        "--enable-deepseek-v4-fp4-indexer",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // GB300 + NVFP4
    // ====================================================================
    {
      match: { hw: "gb300", variant: "flash", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "pro", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // ====================================================================
    // GB300 + NVFP4 — Official (0731 / 0813)
    // Mirrors the Flash/Pro NVFP4 cells; the official checkpoints bundle a
    // DSpark draft head, so low-latency uses `--speculative-algorithm DSPARK`
    // instead of the EAGLE shape flags. NOT yet run end-to-end on this hardware.
    // ====================================================================
    {
      match: { hw: "gb300", variant: "flash-official", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "pro-official", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_trtllm_routed",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--disable-flashinfer-autotune",
        "--swa-full-tokens-ratio 0.1",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // H200 + FP8 (deepep, no Marlin)
    // ====================================================================
    {
      match: { hw: "h200", variant: "flash", quant: "fp8", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: ["SGLANG_DSV4_FP4_EXPERTS=0"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash", quant: "fp8", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_DSV4_FP4_EXPERTS=0",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--cuda-graph-max-bs-decode 128",
        "--max-running-requests 128",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash", quant: "fp8", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_DSV4_FP4_EXPERTS=0",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--cuda-graph-max-bs-decode 128",
        "--max-running-requests 256",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro", quant: "fp8", strategy: "low-latency", nodes: "multi-2" },
      verified: true,
      env: [
        "SGLANG_DSV4_FP4_EXPERTS=0",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--attn-dp-size 16",
        "--moe-a2a-backend deepep",
        "--cuda-graph-max-bs-decode 8",
        "--max-running-requests 32",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--mem-fraction-static 0.88",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro", quant: "fp8", strategy: "balanced", nodes: "multi-2" },
      verified: true,
      env: [
        "SGLANG_DSV4_FP4_EXPERTS=0",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--attn-dp-size 16",
        "--moe-a2a-backend deepep",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--mem-fraction-static 0.88",
        "--cuda-graph-max-bs-decode 8",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro", quant: "fp8", strategy: "high-throughput", nodes: "multi-2" },
      verified: true,
      env: [
        "SGLANG_DSV4_FP4_EXPERTS=0",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--attn-dp-size 16",
        "--moe-a2a-backend deepep",
        "--mem-fraction-static 0.88",
        "--cuda-graph-max-bs-decode 128",
        "--max-running-requests 256",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "h200", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      // W4A8 (MXFP4 weights x FP8 activations, FlashInfer Humming kernels);
      // requires FlashInfer >= 0.6.18. Falls back: drop the precision flag
      // for the W4A16 path, or use --moe-runner-backend marlin.
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--flashinfer-mxfp4-moe-precision fp8",
        "--speculative-algorithm DSPARK",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      // W4A8 Humming path -- see the flash-official cell above.
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--flashinfer-mxfp4-moe-precision fp8",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.88",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend marlin",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend marlin",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "single" },
      // W4A8 Humming path -- see the flash-official cell above.
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--flashinfer-mxfp4-moe-precision fp8",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--mem-fraction-static 0.90",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--mem-fraction-static 0.88",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--mem-fraction-static 0.88",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // H100 + FP4 (Marlin runner)
    // ====================================================================
    {
      match: { hw: "h100", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend marlin",
        "--speculative-algorithm DSPARK",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend marlin",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend marlin",
        "--speculative-algorithm DSPARK",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "flash", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend marlin",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "flash-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend marlin",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "flash", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend marlin",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "multi-2" },
      verified: true,
      env: ["SGLANG_SHARED_EXPERT_TP1=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--moe-runner-backend marlin",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--mem-fraction-static 0.9",
        "--cuda-graph-max-bs-decode 8",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      verified: true,
      env: ["SGLANG_SHARED_EXPERT_TP1=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--moe-runner-backend marlin",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 1",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 2",
        "--mem-fraction-static 0.9",
        "--cuda-graph-max-bs-decode 8",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "multi-2" },
      verified: true,
      env: ["SGLANG_SHARED_EXPERT_TP1=1"],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 16",
        "--moe-runner-backend marlin",
        "--mem-fraction-static 0.9",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // RTX PRO 6000 (SM120 / Blackwell Desktop) — Flash + low-latency only
    // ====================================================================
    {
      match: { hw: "rtxpro6000", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 2",
        "--moe-runner-backend flashinfer_mxfp4",
        "--mem-fraction-static 0.92",
        "--cuda-graph-max-bs-decode 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtxpro6000", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 2",
        "--moe-runner-backend flashinfer_mxfp4",
        "--mem-fraction-static 0.92",
        "--cuda-graph-max-bs-decode 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // RTX 5090 (SM120 / Blackwell Desktop) — Flash Official + low-latency
    // ====================================================================
    {
      match: { hw: "rtx5090", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend flashinfer_mxfp4",
        "--mem-fraction-static 0.90",
        "--cuda-graph-max-bs-decode 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // AMD ROCm (MI300X / MI355X)
    // --------------------------------------------------------------------

    // ---------- MI300X (192GB) — Flash FP8 ----------
    {
      match: { hw: "mi300x", variant: "flash", quant: "fp8", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.1",
        "--disable-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 16384",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi300x", variant: "flash", quant: "fp8", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-prefill-delayer",
        "--prefill-delayer-max-delay-ms 5000",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.1",
        "--disable-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi300x", variant: "flash", quant: "fp8", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-prefill-delayer",
        "--prefill-delayer-max-delay-ms 5000",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.1",
        "--disable-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ---------- MI355X (288GB) — Flash FP4 ----------
    {
      match: { hw: "mi355x", variant: "flash-official", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 16384",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "flash", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 16384",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "flash", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "flash-official", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "flash", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ---------- MI355X (288GB) — Flash FP8 ----------
    {
      match: { hw: "mi355x", variant: "flash", quant: "fp8", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 16384",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "flash", quant: "fp8", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "flash", quant: "fp8", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ---------- MI355X (288GB) — Pro FP4 ----------
    {
      match: { hw: "mi355x", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attention-backend dsv4",
        "--enable-deepseek-v4-fp4-indexer",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 16384",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--attention-backend dsv4",
        "--enable-deepseek-v4-fp4-indexer",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--attention-backend dsv4",
        "--enable-deepseek-v4-fp4-indexer",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ---------- MI355X (288GB) — Pro FP8 ----------
    {
      match: { hw: "mi355x", variant: "pro", quant: "fp8", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 16384",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "pro", quant: "fp8", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", variant: "pro", quant: "fp8", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [
        "SGLANG_USE_ROCM700A=0",
        "TORCH_BLAS_PREFER_HIPBLASLT=1",
        "SGLANG_SHARED_EXPERT_TP1=1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL=1",
        "SGLANG_DP_USE_GATHERV=1",
        "SGLANG_DP_USE_REDUCE_SCATTER=1",
        "SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton",
        "AITER_BF16_FP8_MOE_BOUND=0",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--attn-dp-size 8",
        "--enable-dp-attention-local-control-broadcast",
        "--tokenizer-worker-num 8",
        "--stream-interval 20",
        "--prefill-decode-interval 10",
        "--enable-two-batch-overlap",
        "--attention-backend dsv4",
        "--page-size 256",
        "--mem-fraction-static 0.90",
        "--swa-full-tokens-ratio 0.15",
        "--enforce-shared-experts-fusion",
        "--kv-cache-dtype fp8_e4m3",
        "--chunked-prefill-size 65536",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // DGX Spark (GB10 / SM121) — 2-node TP=2, Balanced: Flash Official FP4,
    // Flash Official NVFP4, Flash Vision FP4
    // ====================================================================
    // Three cells, all on the GB10 recipe: SM12x b12x compressed-MLA attention
    // with DSpark, split TP=2 across two DGX Sparks over ConnectX-7 RoCE, image
    // `lmsysorg/sglang:dev-v4f-2dgx-v2` (b12x-vision @ 452239a74f). Every other
    // DGX Spark combination (other strategies / single node / Flash / Pro) is
    // intentionally absent and greys out: a single 128GB GB10 cannot hold the
    // checkpoints, and only Balanced has been run.
    // - Flash Official FP4: b12x W4A8 MoE (verified on the v2 image: GSM8K
    //   96.5%; earlier same-recipe runs: ~224 tok/s plateau, AgentX c1/c2 clean,
    //   decode microbench at parity with the qualified stack).
    // - Flash Official NVFP4: the NVFP4 routed experts need the flashinfer
    //   cutlass runner (b12x's MoE is MXFP4-only; trtllm-gen is sm100-only); the
    //   DSpark draft's MTP experts stay MXFP4 and run on b12x
    //   (--speculative-moe-runner-backend b12x); HashTopK rejects fused shared
    //   experts under the cutlass runner (--disable-shared-experts-fusion).
    //   Verified on the v2 image: GSM8K 97.5%, DSpark accept 3.96, throughput
    //   at parity with the FP4 cell.
    // - Flash Vision FP4: same flags as Flash Official; images are served
    //   natively on b12x (dual-cache prefill gate fix in the v2 image).
    //   Verified on the v2 image with the cookbook Reproduce commands:
    //   sgl-eval gsm8k 97.5% (200 q), sgl-eval mmmu_pro 85% / 0% errors
    //   (20-q subset, --reasoning-effort max, temp 1.0, top-p 0.95).
    // Env: b12x attention + FP8 wo_a opt-in + MHC post/pre fusion are the GB10
    // tuning knobs; SGLANG_B12X_MAX_TOKENS must track --chunked-prefill-size;
    // expandable_segments avoids unified-memory fragmentation OOMs.
    {
      match: { hw: "dgx-spark", variant: "flash-official", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      verified: true,
      warn: "The Docker image lmsysorg/sglang:dev-v4f-2dgx-v2 is a DGX Spark-only preview build (2x GB10, TP=2 over ConnectX-7) — do not use it on other hardware. Use Docker mode: the bare Python command needs the b12x kernel package this image ships. See [DGX Spark notes](#spark-note).",
      env: [
        "SGLANG_SM120_FLASHMLA_BACKEND=b12x",
        "B12X_MLA_SM120_DSV4_H16_NATIVE=1",
        "SGLANG_OPT_FP8_WO_A_GEMM=1",
        "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1",
        "SGLANG_B12X_MAX_TOKENS=8192",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 2",
        "--moe-runner-backend b12x",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--context-length 327680",
        "--mem-fraction-static 0.80",
        "--swa-full-tokens-ratio 0.2",
        "--cuda-graph-max-bs-decode 32",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "dgx-spark", variant: "flash-official", quant: "nvfp4", strategy: "balanced", nodes: "multi-2" },
      verified: true,
      warn: "The Docker image lmsysorg/sglang:dev-v4f-2dgx-v2 is a DGX Spark-only preview build — do not use it on other hardware, and use Docker mode. NVFP4 on DGX Spark needs the three extra MoE flags shown (cutlass runner for the NVFP4 experts, b12x for the DSpark draft's MXFP4 MTP experts, shared-experts fusion off). See [DGX Spark notes](#spark-note).",
      env: [
        "SGLANG_SM120_FLASHMLA_BACKEND=b12x",
        "B12X_MLA_SM120_DSV4_H16_NATIVE=1",
        "SGLANG_OPT_FP8_WO_A_GEMM=1",
        "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1",
        "SGLANG_B12X_MAX_TOKENS=8192",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 2",
        "--moe-runner-backend flashinfer_cutlass",
        "--speculative-moe-runner-backend b12x",
        "--disable-shared-experts-fusion",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--context-length 327680",
        "--mem-fraction-static 0.80",
        "--swa-full-tokens-ratio 0.2",
        "--cuda-graph-max-bs-decode 32",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "dgx-spark", variant: "flash-vision", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      verified: true,
      warn: "The Docker image lmsysorg/sglang:dev-v4f-2dgx-v2 is a DGX Spark-only preview build — do not use it on other hardware, and use Docker mode. Images go in as OpenAI image_url content on /v1/chat/completions (see Vision below); text-only requests work unchanged. See [DGX Spark notes](#spark-note).",
      env: [
        "SGLANG_SM120_FLASHMLA_BACKEND=b12x",
        "B12X_MLA_SM120_DSV4_H16_NATIVE=1",
        "SGLANG_OPT_FP8_WO_A_GEMM=1",
        "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1",
        "SGLANG_B12X_MAX_TOKENS=8192",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp 2",
        "--moe-runner-backend b12x",
        "--speculative-algorithm DSPARK",
        "--chunked-prefill-size 8192",
        "--context-length 327680",
        "--mem-fraction-static 0.80",
        "--swa-full-tokens-ratio 0.2",
        "--cuda-graph-max-bs-decode 32",
        "--max-running-requests 32",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // B200 + FP4 — Flash Vision (Exp)
    //
    // DeepSeek-V4-Flash-Vision-Exp (sgl-project/sglang#37253): the 0731
    // Flash base plus a vision encoder + aligner. The checkpoint bundles a
    // DSpark head; low-latency recipes enable it (--speculative-algorithm
    // DSPARK, no other spec flags — the draft ships in the main checkpoint),
    // verified on B200 via the MMMU-Pro round (4×B200, image batches).
    // Balanced / high-throughput stay target-only: those recipes run DP
    // attention, which DSpark is incompatible with on the current release.
    // GB300 verified via the same MMMU-Pro round (4×GB300); B300 /
    // GB200 / H200 / H100 — final verification in progress.
    // ====================================================================
    {
      match: { hw: "b200", variant: "flash-vision", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash-vision", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--mem-fraction-static 0.85",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash-vision", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // B300 / GB200 / GB300 + FP4 — Flash Vision (Exp)
    // ====================================================================
    {
      match: { hw: "b300", variant: "flash-vision", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash-vision", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--mem-fraction-static 0.85",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash-vision", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash-vision", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash-vision", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--mem-fraction-static 0.85",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb200", variant: "flash-vision", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash-vision", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash-vision", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: true,
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend deepep",
        "--mem-fraction-static 0.85",
        "--deepep-config '{\"normal_dispatch\":{\"num_sms\":96},\"normal_combine\":{\"num_sms\":96}}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash-vision", quant: "fp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--attn-dp-size 4",
        "--moe-a2a-backend megamoe",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // H200 + FP4 — Flash Vision (Exp)
    // ====================================================================
    {
      match: { hw: "h200", variant: "flash-vision", quant: "fp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend marlin",
        "--speculative-algorithm DSPARK",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash-vision", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--moe-runner-backend flashinfer_mxfp4",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // H100 + FP4 — Flash Vision (Exp)
    // ====================================================================
    {
      match: { hw: "h100", variant: "flash-vision", quant: "fp4", strategy: "balanced", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      warn: "DeepSeek-V4-Flash-Vision-Exp support has not shipped in an SGLang release yet (SGLang PR #37253): Docker mode already points at the preview image; for Python mode install SGLang from that PR. See [Flash Vision notes](#vision-note).",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--moe-runner-backend marlin",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // MI355X 1P1D: two independent workers, one node per role.
    // resolveRecipe supplies the selected role and strategy preset above.
    { match: { hw: "mi355x", variant: "pro", quant: "fp4", strategy: "low-latency", nodes: "multi-2" },
      pd: true, nnodes: 1, verified: false, env: [], flags: [] },
    { match: { hw: "mi355x", variant: "pro", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      pd: true, nnodes: 1, verified: false, env: [], flags: [] },
    { match: { hw: "mi355x", variant: "pro", quant: "fp4", strategy: "high-throughput", nodes: "multi-2" },
      pd: true, nnodes: 1, verified: false, env: [], flags: [] },
    { match: { hw: "mi355x", variant: "pro-official", quant: "fp4", strategy: "low-latency", nodes: "multi-2" },
      pd: true, nnodes: 1, verified: false, env: [], flags: [] },
    { match: { hw: "mi355x", variant: "pro-official", quant: "fp4", strategy: "balanced", nodes: "multi-2" },
      pd: true, nnodes: 1, verified: false, env: [], flags: [] },
    { match: { hw: "mi355x", variant: "pro-official", quant: "fp4", strategy: "high-throughput", nodes: "multi-2" },
      pd: true, nnodes: 1, verified: false, env: [], flags: [] },

    // Ascend: A3 ModelSlim recipes for Flash Official W8A8 and Pro Official
    // 0813 W4A8 (two-node PD-mixed), plus the 950PR/DT (a5) Flash FP8 recipe.
    // All verified from the measured Ascend recipes / registered NPU tests.
    {
      match: { hw: "a3", variant: "flash-official", quant: "modelslim", strategy: "balanced", nodes: "single" },
      verified: true,
      verificationStatus: "verified",
      env: [
        "SGLANG_RAGGED_VERIFY_MODE=static",
        "SGLANG_DSV4_FP4_EXPERTS=False",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--page-size 128",
        "--device npu",
        "--attention-backend dsv4",
        "--watchdog-timeout 9000",
        "--mem-fraction-static 0.7",
        "--prefill-max-requests 160",
        "--max-prefill-tokens 65536",
        "--chunked-prefill-size 131072",
        "--max-running-requests 160",
        "--attn-dp-size 16",
        "--moe-a2a-backend deepep",
        "--deepep-mode auto",
        "--quantization modelslim",
        "--enable-dp-lm-head",
        "--kv-cache-dtype bfloat16",
        "--speculative-algorithm DSPARK",
        "--speculative-draft-model-path {{MODEL_NAME}}",
        "--speculative-draft-model-quantization modelslim",
        "--speculative-draft-attention-backend ascend",
        "--speculative-num-draft-tokens 6",
        "--speculative-dspark-block-size 5",
        "--cuda-graph-bs-decode 1 2 4 8 10",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // Two A3 nodes (16 cards, 32 dies), TP32 · DP-Attention 8. The 0813
      // checkpoint bundles the DSpark draft head; the engine injects
      // --nnodes/--node-rank/--dist-init-addr from the `multi-2` node pick.
      // Operating point: 128K-in / 1K-out with a 90% shared prefix at
      // concurrency 8 (the registered test's shape), so it parks under low-latency.
      // Deliberate env omissions vs
      // test/registered/npu/performance/deepseek_v4_pro/test_npu_deepseek_v4_pro_w4a8_16p_in128k_out1k_prefix90_20ms.py:
      // SGLANG_OPT_USE_OVERLAP_STORE_CACHE, FORCE_DRAFT_MODEL_NON_QUANT,
      // SGLANG_ENABLE_SPEC_V2 and the SGLANG_DSPARK_QUANT_AUDIT toggles — the draft
      // quant is pinned explicitly below and the audit toggles are test-side only.
      match: { hw: "a3", variant: "pro-official", quant: "modelslim", strategy: "low-latency", nodes: "multi-2" },
      verified: true,
      verificationStatus: "verified",
      env: [
        "ACL_DEVICE_SYNC_TIMEOUT=60",
        "DEEPEP_HCCL_BUFFSIZE=2000",
        "DEEPEP_HYBRID_DEPLOYMENT=1",
        "DEEP_NORMAL_MODE_USE_INT8_QUANT=1",
        "GLOO_SOCKET_IFNAME={{NETWORK_IFACE}}",
        "HCCL_CONNECT_TIMEOUT=300",
        "HCCL_EXEC_TIMEOUT=300",
        "HCCL_OP_EXPANSION_MODE=AIV",
        "HCCL_SOCKET_IFNAME={{NETWORK_IFACE}}",
        "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128",
        "SGLANG_DSPARK_ENABLE_MULTI_STREAM=0",
        "SGLANG_DSV4_FP4_EXPERTS=False",
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1",
        "SGLANG_NPU_USE_MULTI_STREAM=1",
        "SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM=False",
        "SGLANG_OPT_FP8_WO_A_GEMM=False",
        "SGLANG_OPT_FUSE_WQA_WKV=0",
        "SGLANG_OPT_USE_FUSED_HASH_TOPK=False",
        "SGLANG_OPT_USE_TILELANG_MHC_POST=False",
        "SGLANG_OPT_USE_TILELANG_MHC_PRE=False",
        "SGLANG_RAGGED_VERIFY_MODE=static",
        "SGLANG_SET_CPU_AFFINITY=1",
        "STREAMS_PER_DEVICE=32",
        "TRANSFORMERS_VERBOSITY=error",
        "TRITON_CACHE_DIR=/tmp/triton_cache",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--tp-size 32",
        "--attn-dp-size 8",
        "--enable-dp-lm-head",
        "--device npu",
        "--attention-backend ascend",
        "--quantization modelslim",
        "--moe-a2a-backend deepep",
        "--deepep-mode auto",
        "--moe-dense-tp-size 1",
        "--watchdog-timeout 9000",
        "--mem-fraction-static 0.8",
        "--max-running-requests 32",
        "--chunked-prefill-size 16384",
        "--prefill-decode-interval 2",
        "--enable-prefill-delayer",
        "--kv-cache-dtype auto",
        "--cuda-graph-bs-decode 1 2 4 6 8 10 12 14 16",
        "--load-balance-method round_robin",
        "--enable-metrics",
        "--enable-cache-report",
        "--speculative-algorithm DSPARK",
        "--speculative-draft-model-path {{MODEL_NAME}}",
        "--speculative-draft-model-quantization modelslim",
        "--speculative-draft-attention-backend ascend",
        "--speculative-num-draft-tokens 6",
        "--speculative-dspark-block-size 5",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "a5", variant: "flash-official", quant: "fp8", strategy: "balanced", nodes: "single" },
      verified: true,
      verificationStatus: "verified",
      env: [
        "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True",
        "STREAMS_PER_DEVICE=32",
        "SGLANG_SET_CPU_AFFINITY=1",
        "HCCL_BUFFSIZE=2048",
        "HCCL_SOCKET_IFNAME=lo",
        "GLOO_SOCKET_IFNAME=lo",
        "HCCL_INTRA_DMA_ENABLE=1",
        "SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False",
        "FORCE_DRAFT_MODEL_NON_QUANT=1",
        "SGLANG_DSV4_FP4_EXPERTS=True",
        "SGLANG_OPT_FUSE_WQA_WKV=0",
        "SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch",
        "SGLANG_OPT_USE_FUSED_HASH_TOPK=False",
        "SGLANG_OPT_USE_TILELANG_MHC_PRE=False",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM=False",
        "SGLANG_OPT_USE_TILELANG_MHC_POST=False",
        "SGLANG_OPT_FP8_WO_A_GEMM=False",
        "SGLANG_ENABLE_SPEC_V2=1",
        "SGLANG_DSPARK_FAST_KERNEL=0",
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1",
        "SGLANG_ENABLE_WAR_BARRIER=1",
        "SGLANG_FORCE_COARSE_WAR_BARRIER=1",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--page-size 128",
        "--tp-size 4",
        "--device npu",
        "--attention-backend dsv4",
        "--watchdog-timeout 9000",
        "--mem-fraction-static 0.72",
        "--max-running-requests 64",
        "--chunked-prefill-size 65536",
        "--max-prefill-tokens 65536",
        "--cuda-graph-bs-decode 1 2 4 8 10 16",
        "--kv-cache-dtype auto",
        "--enable-dp-lm-head",
        "--attn-dp-size 4",
        "--reasoning-parser deepseek-v4",
        "--speculative-algorithm DSPARK",
        "--speculative-draft-model-path {{MODEL_NAME}}",
        "--speculative-draft-model-quantization fp8",
        "--speculative-draft-attention-backend ascend",
        "--speculative-num-draft-tokens 6",
        "--speculative-dspark-block-size 5",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
        "--enable-prefill-delayer",
        "--prefill-delayer-max-delay-passes 100",
      ],
    },
  ],
};
