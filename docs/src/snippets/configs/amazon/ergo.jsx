// Self-contained `export const config` literal — Mintlify strips top-level
// bindings outside the export at hydration.
//
// `model_overrides/ergo.py` auto-applies `--reasoning-parser ergo`,
// `--tool-call-parser ergo`, `--grammar-backend xgrammar`,
// `--enable-strict-thinking`, `--moe-runner-backend deep_gemm`,
// `--moe-a2a-backend deepep_v2` (when EP > 1), `thinking=True`, and unquantized
// DSpark draft weights. Standalone SM100/SM103/SM107 cells inherit `trtllm_mha`,
// 1M context (`config.json`), 16K chunked prefill (>=160 GiB GPUs), and
// `cuda_graph_max_bs_decode = max_running_requests // attn_dp_size`.

export const config = {
  modelName: "Amazon Ergo",

  supportedHardware: ["gb300", "vr", "b300", "gb200", "b200", "dgx-station"],

  hardware: [
    {
      id: "vr",
      label: "Vera Rubin",
      vram: "288GB",
      vendor: "blackwell",
    },
    {
      id: "dgx-station",
      label: "DGX Station",
      vram: "250GB",
      vendor: "blackwell",
      multiNodeDockerFlags: [
        "--ulimit memlock=-1:-1",
        "--cap-add IPC_LOCK",
        "--device /dev/infiniband",
      ],
    },
  ],

  runModes: (s) => (s.strategy === "balanced" || s.hw === "vr" ? ["docker"] : ["python", "docker"]),

  isMultiNode(s) {
    if (s.hw === "gb300") return s.strategy !== "single-node";
    if (s.hw === "vr") return true;
    if (s.hw === "b300" || s.hw === "b200") return s.strategy === "high-throughput";
    return true;
  },

  matchDims: [
    {
      id: "quant",
      title: "Quantization",
      options: [
        { id: "mxfp4", label: "MXFP4", subtitle: "626 GB" },
        {
          id: "mxfp8",
          label: "MXFP8",
          subtitle: "1.17 TB",
          disabled: (s) => s.hw === "dgx-station" || s.hw === "vr",
          disableReason:
            "Vera Rubin Day-0 recipes target the MXFP4 checkpoint (Amazon-FMR/Ergo) on 2×4 GPUs (TP8 · EP8); 2× DGX Station also requires MXFP4 (MXFP8 fits at most 16 of 63 MoE layers per Station).",
        },
        {
          id: "bf16",
          label: "BF16",
          subtitle: "2.22 TB",
          disabled: (s) => s.hw === "dgx-station" || s.hw === "vr",
          disableReason:
            "Vera Rubin Day-0 recipes target the MXFP4 checkpoint (Amazon-FMR/Ergo) on 2×4 GPUs (TP8 · EP8); full BF16 weights (2.22 TB) require a 16-GPU GB300 / B300 / GB200 / B200 High Throughput layout.",
        },
      ],
    },
    {
      id: "strategy",
      title: "Strategy",
      options: [
        {
          id: "single-node",
          label: "Single Node · 4× GPU",
          subtitle: "1×4 GB300 · DeepEP v2",
          showWhen: (s) => s.hw === "gb300",
          disabled: (s) => s.quant !== "mxfp4",
          disableReason:
            "Single-node 4× GB300 (TP4 · EP4) requires the MXFP4 checkpoint (626 GB). Use Low Latency or Balanced for 8-GPU MXFP8, or High Throughput for 16-GPU BF16.",
        },
        {
          id: "low-latency",
          label: "Low Latency",
          subtitle: "8-GPU · All-Reduce EP",
          disabled: (s) => s.quant === "bf16" || s.hw === "dgx-station",
          disableReason:
            "Low Latency uses 8-GPU All-Reduce EP (MXFP4 or MXFP8). Use High Throughput for 16-GPU BF16, or Balanced on 2× DGX Station.",
        },
        {
          id: "balanced",
          label: "Balanced · MegaMoE",
          subtitle: "8-GPU · MegaMoE",
          disabled: (s) => s.quant === "bf16",
          disableReason:
            "Full BF16 weights (2.22 TB) require 16 GPUs (TP16 · EP16). Select High Throughput for BF16, or switch to MXFP4 / MXFP8.",
        },
        {
          id: "high-throughput",
          label: "High Throughput",
          subtitle: "16-GPU DP4 · VR PDI=2",
          disabled: (s) => s.hw === "dgx-station",
          disableReason:
            "2× DGX Station runs a 2-GPU host-backed Balanced layout (TP2 · EP2).",
        },
      ],
    },
  ],

  overlayDims: [
    {
      id: "spec",
      title: "Spec Decode",
      default: "off",
      options: [
        {
          id: "off",
          label: "Off",
          subtitle: "Standalone",
          env: (s) =>
            s.hw === "dgx-station" ? ["SGLANG_ERGO_GPU_EXPERT_LAYERS=38"] : [],
        },
        {
          id: "dspark",
          label: "DSpark",
          subtitle: "Amazon-FMR/Ergo-dspark",
          env: (s) =>
            s.hw === "dgx-station" ? ["SGLANG_ERGO_GPU_EXPERT_LAYERS=40"] : [],
          stripPrefixes: (s) =>
            s.hw === "dgx-station" ? ["--mem-fraction-static"] : [],
          flags: (s) =>
            s.hw === "dgx-station"
              ? [
                  "--mem-fraction-static 0.862",
                  "--attention-backend trtllm_mha",
                  "--speculative-algorithm DSPARK",
                  "--speculative-draft-model-path Amazon-FMR/Ergo-dspark",
                  "--speculative-dspark-block-size 3",
                ]
              : [
                  "--attention-backend trtllm_mha",
                  "--speculative-algorithm DSPARK",
                  "--speculative-draft-model-path Amazon-FMR/Ergo-dspark",
                ],
          hints: (s) => [
            s.hw === "dgx-station"
              ? "DSpark on 2× DGX Station uses block size 3 with 40 GPU-resident MoE layers and --mem-fraction-static 0.862."
              : "Uses Amazon-FMR/Ergo-dspark (3.24B BF16 draft, block_size=8 / 9 verify tokens resolved from config.json); --attention-backend trtllm_mha keeps attention on TRT-LLM under DSpark.",
          ],
        },
      ],
    },
    {
      id: "kvCache",
      title: "KV Cache",
      default: "bf16",
      options: [
        { id: "bf16", label: "BF16 (default)" },
        {
          id: "fp8_e4m3",
          label: "FP8 (fp8_e4m3)",
          soft: (s) => s.hw === "dgx-station",
          softReason: "FP8 KV cache has not been measured on 2× DGX Station.",
          flags: ["--kv-cache-dtype fp8_e4m3"],
          hints: [
            "FP8 KV roughly doubles full-attention KV capacity and halves decode KV bandwidth; validate accuracy on your workload.",
          ],
        },
      ],
    },
    {
      id: "hicache",
      title: "HiCache",
      default: "off",
      options: [
        { id: "off", label: "Off" },
        {
          id: "l2",
          label: "L1 + L2 (host DRAM)",
          soft: (s) => s.hw === "dgx-station",
          softReason:
            "HiCache L2 has not been measured alongside host-backed experts on 2× DGX Station.",
          flags: (s) => [
            "--enable-hierarchical-cache",
            `--hicache-size ${s.hw === "vr" ? 160 : 120}`,
            "--hicache-io-backend kernel",
            "--hicache-mem-layout page_first",
            "--hicache-write-policy write_through",
          ],
          hints: (s) => [
            `Allocates ${s.hw === "vr" ? 160 : 120} GiB of pinned host RAM per GPU rank for L2 KV offload; adjust --hicache-size to fit host memory.`,
          ],
        },
      ],
    },
  ],

  modelNames: {
    mxfp4: "Amazon-FMR/Ergo",
    mxfp8: "Amazon-FMR/Ergo-mxfp8",
    bf16: "Amazon-FMR/Ergo-bf16",
    default: "Amazon-FMR/Ergo",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",      default: "0.0.0.0" },
    PORT:      { target: "command", label: "Bind port",      default: "30000" },
    NODE0_IP:  { target: "command", label: "Head node IP",   default: "<node0-ip>",  showWhen: (s) => config.isMultiNode(s) },
    NODE_RANK: { target: "command", label: "This node rank", default: "<node-rank>", showWhen: (s) => config.isMultiNode(s) },
    CURL_HOST: { target: "curl",    label: "Server host",    default: "localhost" },
    CURL_PORT: { target: "curl",    label: "Server port",    default: "30000" },
  },

  multiNodeHints: {
    gb300: [
      "All nodes must share one NVLink/IMEX domain for DeepEP v2 direct (default), All-Reduce EP, and MegaMoE.",
      "Across separate NVLink domains, switch DeepEP v2 Mode to Hybrid in the Playground and configure RDMA.",
    ],
    vr: [
      "All nodes must share one NVLink/IMEX domain for SM107 All-Reduce EP and DeepGEMM MegaMoE.",
      "Vera Rubin Day-0 recipes run 2×4 GPUs (TP8 · EP8) with the MXFP4 checkpoint (Amazon-FMR/Ergo).",
    ],
    gb200: [
      "All nodes must share one NVLink/IMEX domain for DeepEP v2 direct (default), All-Reduce EP, and MegaMoE.",
      "Across separate NVLink domains, switch DeepEP v2 Mode to Hybrid in the Playground and configure RDMA.",
    ],
    b300: [
      "2-node B300 uses --deepep-v2-mode hybrid over RDMA between nodes; ensure InfiniBand/RoCE devices are visible.",
    ],
    b200: [
      "2-node B200 uses --deepep-v2-mode hybrid over RDMA between nodes; ensure InfiniBand/RoCE devices are visible.",
    ],
    "dgx-station": [
      "Connect the two DGX Stations over 400G RDMA and launch the worker (node-rank 1) before the head (node-rank 0).",
      "Keep at least 1/16 of GPU HBM free (~24-31 GiB) for host-mapped driver allocations.",
    ],
  },

  dockerImages: {
    gb300: "lmsysorg/sglang:ergo",
    vr: "lmsysorg/sglang:ergo",
    b300: "lmsysorg/sglang:ergo",
    gb200: "lmsysorg/sglang:ergo",
    b200: "lmsysorg/sglang:ergo",
    "dgx-station": "lmsysorg/sglang:ergo",
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,

  benchmarkCommands: {
    speed:
`python3 -m sglang.benchmark.server_traffic \\
  --backend sglang \\
  --host {{CURL_HOST}} --port {{CURL_PORT}} \\
  --model {{MODEL_NAME}} \\
  --dataset-name random \\
  --random-input-len {{ISL}} --random-output-len {{OSL}} \\
  --num-prompts {{NUM_PROMPTS}} --max-concurrency {{MAX_CONCURRENCY}} \\
  --flush-cache`,
    accuracy: {
      gsm8k_pct:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --model {{MODEL_NAME}} \\
  --temperature 1.0 --top-p 0.99 --max-tokens 16384`,
    },
    numPromptsByConc: { 1: 8, 16: 32, 64: 128, 128: 256 },
  },

  accuracyLabels: [
    ["gsm8k_pct", "GSM8K", "%"],
  ],

  github: {
    cookbookModel: "Amazon-FMR/Ergo",
  },

  playgroundFeatures: {
    moe: {
      backend: {
        options: [
          { id: null, label: "Inherited" },
          {
            id: "deepep_v2",
            label: "DeepEP v2 (DeepGEMM)",
            disable: { hw: ["dgx-station"] },
            disableReason: "2× DGX Station uses All-Reduce EP (--moe-a2a-backend none) with host-backed experts.",
            flags: ["--moe-a2a-backend deepep_v2"],
            envOverrides: [
              {
                when: { hw: ["gb300"], quant: ["mxfp4"], strategy: ["single-node"] },
                env: ["SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK=4096"],
              },
            ],
            env: ["SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK=2048"],
          },
          {
            id: "megamoe",
            label: "MegaMoE (Fused)",
            disable: [
              { when: { quant: ["bf16"] }, reason: "MegaMoE requires MXFP4 or MXFP8 routed experts (not BF16)." },
              { when: { hw: ["dgx-station"] }, reason: "MegaMoE requires NVLink/MNNVL peers; 2× DGX Station has 1 GPU per node." },
              { when: { hw: ["b300", "b200"], strategy: ["high-throughput"] }, reason: "Multi-node B300/B200 spans separate NVLink domains; use DeepEP v2 hybrid." },
            ],
            flags: ["--moe-a2a-backend megamoe"],
          },
          {
            id: "none",
            label: "All-Reduce EP (DeepGEMM)",
            disable: [
              {
                when: { hw: ["gb300", "b300", "gb200", "b200"], strategy: ["high-throughput"] },
                reason: "All-Reduce EP requires TP == EP with no attention DP.",
              },
            ],
            flags: ["--moe-a2a-backend none"],
          },
          {
            id: "flashinfer_mxfp4",
            label: "All-Reduce EP (FlashInfer MXFP4)",
            disable: [
              { when: { quant: ["mxfp8", "bf16"] }, reason: "FlashInfer trtllm-gen MXFP4 requires the MXFP4 checkpoint (Amazon-FMR/Ergo)." },
              { when: { hw: ["gb300", "b300", "gb200", "b200"], strategy: ["high-throughput"] }, reason: "Requires TP == EP with no attention DP." },
              { when: { hw: ["dgx-station"] }, reason: "Not compatible with host-backed experts (SGLANG_ERGO_GPU_EXPERT_LAYERS)." },
              { when: { hw: ["vr"] }, reason: "Vera Rubin uses --moe-runner-backend auto (Prims-TS MXFP4) instead of flashinfer_mxfp4." },
            ],
            flags: ["--moe-runner-backend flashinfer_mxfp4", "--moe-a2a-backend none"],
          },
          {
            id: "auto_mxfp4",
            label: "All-Reduce EP (Auto / Prims-TS MXFP4)",
            disable: [
              { when: { hw: ["gb300", "b300", "gb200", "b200", "dgx-station"] }, reason: "SM107 Prims-TS MXFP4 auto runner targets Vera Rubin GPUs." },
            ],
            flags: ["--moe-runner-backend auto", "--moe-a2a-backend none"],
          },
        ],
      },
    },

    flagSelects: [
      {
        id: "dsparkBlockSize",
        title: "DSpark Proposed Draft Tokens",
        showWhen: (base) => base.spec === "dspark",
        control: "slider",
        stripPrefixes: ["--speculative-dspark-block-size"],
        options: [
          { id: "auto", label: "Checkpoint default (8)" },
          { id: "2", label: "2", flags: ["--speculative-dspark-block-size 2"] },
          { id: "3", label: "3", flags: ["--speculative-dspark-block-size 3"] },
          { id: "4", label: "4", flags: ["--speculative-dspark-block-size 4"] },
          { id: "5", label: "5", flags: ["--speculative-dspark-block-size 5"] },
          { id: "6", label: "6", flags: ["--speculative-dspark-block-size 6"] },
          { id: "7", label: "7", flags: ["--speculative-dspark-block-size 7"] },
          { id: "8", label: "8", flags: ["--speculative-dspark-block-size 8"] },
        ],
      },
      {
        id: "prefillDecodeInterval",
        title: "Prefill-Decode Interval (--prefill-decode-interval)",
        showWhen: (base) => base.hw !== "dgx-station",
        stripPrefixes: [
          "--prefill-decode-interval",
          "--prefill-decode-interval-min-bs",
        ],
        options: [
          { id: "auto", label: "Inherited", flags: () => null },
          { id: "off", label: "Off", flags: [] },
          { id: "2", label: "2 (peak throughput)", flags: ["--prefill-decode-interval 2", "--prefill-decode-interval-min-bs 8"] },
          { id: "16", label: "16", flags: ["--prefill-decode-interval 16", "--prefill-decode-interval-min-bs 8"] },
          { id: "22", label: "22", flags: ["--prefill-decode-interval 22", "--prefill-decode-interval-min-bs 8"] },
          { id: "40", label: "40", flags: ["--prefill-decode-interval 40", "--prefill-decode-interval-min-bs 8"] },
          { id: "48", label: "48", flags: ["--prefill-decode-interval 48", "--prefill-decode-interval-min-bs 8"] },
          { id: "64", label: "64", flags: ["--prefill-decode-interval 64", "--prefill-decode-interval-min-bs 8"] },
        ],
      },
      {
        id: "megamoeImpl",
        title: "MegaMoE Implementation",
        showWhen: (base) =>
          base.hw !== "dgx-station" &&
          (base.strategy === "balanced" || (base.hw === "vr" && base.strategy === "high-throughput")),
        stripEnv: ["SGLANG_ERGO_MEGAMOE_IMPL"],
        options: [
          { id: "auto", label: "Inherited" },
          { id: "jit", label: "JIT (stock sgl-deep-gemm)", env: [] },
          { id: "deepgemm", label: "DeepGEMM (lmsysorg/sglang:ergo)", env: ["SGLANG_ERGO_MEGAMOE_IMPL=deepgemm"] },
        ],
      },
      {
        id: "maxRunningRequests",
        title: "Max Running Requests (--max-running-requests)",
        showWhen: (base) => base.hw !== "dgx-station",
        stripPrefixes: ["--max-running-requests"],
        options: [
          { id: "auto", label: "Inherited (auto / 48 with DSpark)" },
          { id: "1", label: "1", flags: ["--max-running-requests 1"] },
          { id: "12", label: "12", flags: ["--max-running-requests 12"] },
          { id: "16", label: "16", flags: ["--max-running-requests 16"] },
          { id: "40", label: "40", flags: ["--max-running-requests 40"] },
          { id: "48", label: "48", flags: ["--max-running-requests 48"] },
          { id: "72", label: "72", flags: ["--max-running-requests 72"] },
          { id: "88", label: "88", flags: ["--max-running-requests 88"] },
          { id: "128", label: "128", flags: ["--max-running-requests 128"] },
          { id: "136", label: "136", flags: ["--max-running-requests 136"] },
          { id: "256", label: "256", flags: ["--max-running-requests 256"] },
        ],
      },
      {
        id: "toolStrict",
        title: "Tool Schema Enforcement",
        control: "toggle",
        stripEnv: ["SGLANG_TOOL_STRICT_LEVEL"],
        options: [
          { id: "off", label: "Off (default)", env: [] },
          { id: "level1", label: "Function strict (Level 1)", env: ["SGLANG_TOOL_STRICT_LEVEL=1"] },
        ],
      },
      {
        id: "memFraction",
        title: "KV Memory Fraction (--mem-fraction-static)",
        showWhen: (base) => base.hw !== "dgx-station",
        stripPrefixes: ["--mem-fraction-static"],
        options: [
          { id: "auto", label: "Inherited" },
          { id: "0.70", label: "0.70", flags: ["--mem-fraction-static 0.70"] },
          { id: "0.75", label: "0.75", flags: ["--mem-fraction-static 0.75"] },
          { id: "0.80", label: "0.80", flags: ["--mem-fraction-static 0.80"] },
          { id: "0.85", label: "0.85", flags: ["--mem-fraction-static 0.85"] },
          { id: "0.90", label: "0.90", flags: ["--mem-fraction-static 0.90"] },
        ],
      },
      {
        id: "memFractionStation",
        title: "KV Memory Fraction (--mem-fraction-static)",
        showWhen: (base) => base.hw === "dgx-station",
        stripPrefixes: ["--mem-fraction-static"],
        options: [
          { id: "auto", label: "Inherited" },
          { id: "0.80", label: "0.80 (extra margin)", flags: ["--mem-fraction-static 0.80"] },
          { id: "0.846", label: "0.846 (38 layers)", flags: ["--mem-fraction-static 0.846"] },
          { id: "0.862", label: "0.862 (40 layers)", flags: ["--mem-fraction-static 0.862"] },
          { id: "0.878", label: "0.878 (41 layers)", flags: ["--mem-fraction-static 0.878"] },
        ],
      },
      {
        id: "gpuExpertLayers",
        title: "GPU-Resident MoE Layers",
        showWhen: (base) => base.hw === "dgx-station",
        stripEnv: ["SGLANG_ERGO_GPU_EXPERT_LAYERS"],
        options: [
          { id: "auto", label: "Inherited" },
          { id: "36", label: "36 GPU / 27 host", env: ["SGLANG_ERGO_GPU_EXPERT_LAYERS=36"] },
          { id: "38", label: "38 GPU / 25 host", env: ["SGLANG_ERGO_GPU_EXPERT_LAYERS=38"] },
          { id: "40", label: "40 GPU / 23 host", env: ["SGLANG_ERGO_GPU_EXPERT_LAYERS=40"] },
          { id: "42", label: "42 GPU / 21 host", env: ["SGLANG_ERGO_GPU_EXPERT_LAYERS=42"] },
        ],
      },
      {
        id: "prefillCudaGraph",
        title: "Prefill CUDA Graph",
        showWhen: (base) => base.hw !== "dgx-station",
        control: "toggle",
        stripPrefixes: ["--disable-prefill-cuda-graph"],
        options: [
          { id: "on", label: "Enabled (default)", flags: [] },
          { id: "off", label: "Disabled", flags: ["--disable-prefill-cuda-graph"] },
        ],
      },
      {
        id: "deepepV2Mode",
        title: "DeepEP v2 Communication Mode",
        showWhen: (base) =>
          (base.hw === "gb300" || base.hw === "gb200") &&
          base.strategy === "high-throughput",
        stripPrefixes: ["--deepep-v2-mode"],
        options: [
          { id: "direct", label: "Direct (NVLink domain, default)", flags: [] },
          { id: "hybrid", label: "Hybrid (RDMA across domains)", flags: ["--deepep-v2-mode hybrid"] },
        ],
      },
      {
        id: "tokenizerWorkers",
        title: "Tokenizer Workers",
        stripPrefixes: ["--tokenizer-worker-num"],
        options: [
          { id: "default", label: "Default (1)", flags: [] },
          { id: "4", label: "4", flags: ["--tokenizer-worker-num 4"] },
          { id: "8", label: "8", flags: ["--tokenizer-worker-num 8"] },
          { id: "16", label: "16", flags: ["--tokenizer-worker-num 16"] },
        ],
      },
      {
        id: "prefillDelayer",
        title: "Adaptive Prefill Delayer",
        control: "toggle",
        stripPrefixes: [
          "--enable-prefill-delayer",
          "--prefill-delayer-queue-min-ratio",
          "--prefill-delayer-max-delay-ms",
          "--prefill-max-requests",
        ],
        options: [
          { id: "off", label: "Off", flags: [] },
          {
            id: "on",
            label: "On (queue batching)",
            flags: [
              "--enable-prefill-delayer",
              "--prefill-delayer-queue-min-ratio 0.1",
              "--prefill-delayer-max-delay-ms 1500",
              "--prefill-max-requests 8",
            ],
          },
        ],
      },
      {
        id: "hicacheWritePolicy",
        title: "HiCache Write Policy",
        showWhen: (base) => base.hicache === "l2",
        stripPrefixes: ["--hicache-write-policy"],
        options: [
          { id: "write_through", label: "Write-through", flags: ["--hicache-write-policy write_through"] },
          { id: "write_through_selective", label: "Write-through (selective)", flags: ["--hicache-write-policy write_through_selective"] },
          { id: "write_back", label: "Write-back", flags: ["--hicache-write-policy write_back"] },
        ],
      },
    ],
  },

  cells: (() => {
    const tpFlags = (tp, extraFlags = [], memFrac = "0.85", swaRatio = "0.03") => [
      "--model-path {{MODEL_NAME}}",
      `--tp-size ${tp}`,
      `--ep-size ${tp}`,
      ...extraFlags,
      "--enable-shared-experts-attn-tp",
      "--enable-fp32-lm-head",
      `--mem-fraction-static ${memFrac}`,
      `--swa-full-tokens-ratio ${swaRatio}`,
      "--host {{HOST_IP}}",
      "--port {{PORT}}",
    ];

    const dp4Flags = (extraFlags = [], memFrac = "0.70") => [
      "--model-path {{MODEL_NAME}}",
      "--tp-size 16",
      "--ep-size 16",
      "--attn-dp-size 4",
      "--enable-dp-lm-head",
      ...extraFlags,
      "--enable-shared-experts-attn-tp",
      "--enable-fp32-lm-head",
      `--mem-fraction-static ${memFrac}`,
      "--swa-full-tokens-ratio 0.05",
      "--chunked-prefill-size 8192",
      "--host {{HOST_IP}}",
      "--port {{PORT}}",
    ];

    const mnnvl = (extra = []) => ["NCCL_MNNVL_ENABLE=1", ...extra];
    const cap = (n) => `SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${n}`;
    const megaWarn = "MegaMoE requires the full-stack image (lmsysorg/sglang:ergo) until the Python backend lands.";

    const nvCoreEnv = [
      "SGLANG_ERGO_FUSE_QK_NORM=1",
      "SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV=1",
      "SGLANG_ERGO_FUSE_ROUTE_PAD_MASK=1",
      "SGLANG_DSPARK_OVERLAP_COMMIT_PROJ=1",
    ];

    const vrCommonEnv = [
      ...nvCoreEnv,
      "SGLANG_OPT_SPEC_VERIFY_FAST_PROBS=1",
      "SGLANG_OPT_ERGO_ROUTER_GEMV=1",
      "SGLANG_OPT_ERGO_VR_GEMM_TABLE=1",
      "SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS=1",
    ];

    const vrLowLatencyEnv = mnnvl([
      ...vrCommonEnv,
      "SGLANG_ERGO_PREFILL_SEQ_PARALLEL=1",
      "SGLANG_PRIMS_TS_PARTITIONED=1",
      "SGLANG_TRTLLM_MHA_PRIMS_TS_SWA=1",
      "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS=1",
      "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS=2",
      "SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS=19",
    ]);

    const vrMegaMoeEnv = mnnvl([
      "NCCL_MIN_NCHANNELS=64",
      ...vrCommonEnv,
      "SGLANG_ERGO_MEGAMOE_IMPL=deepgemm",
      "SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE=1",
      "SGLANG_ERGO_MEGA_MOE_TOKENS_PER_RANK=3840",
      "SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=3840",
      "SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL=1",
      "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM=1",
      "SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT=1",
    ]);

    return [
      {
        match: { hw: "gb300", quant: "mxfp4", strategy: "single-node" },
        nnodes: 1,
        verificationStatus: "in-progress",
        env: [cap(4096)],
        flags: tpFlags(4),
      },
      {
        match: { hw: "gb300", quant: "mxfp4", strategy: "low-latency" },
        nnodes: 2,
        verificationStatus: "in-progress",
        env: mnnvl([cap(2048), ...nvCoreEnv]),
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2", "--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "gb300", quant: "mxfp4", strategy: "balanced" },
        nnodes: 2,
        verificationStatus: "in-progress",
        warn: megaWarn,
        env: mnnvl(nvCoreEnv),
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"]),
      },
      {
        match: { hw: "gb300", quant: "mxfp4", strategy: "high-throughput" },
        nnodes: 4,
        verificationStatus: "unverified",
        env: mnnvl([cap(2048)]),
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "gb300", quant: "mxfp8", strategy: "low-latency" },
        nnodes: 2,
        verificationStatus: "in-progress",
        env: mnnvl([cap(2048), ...nvCoreEnv]),
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2", "--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "gb300", quant: "mxfp8", strategy: "balanced" },
        nnodes: 2,
        verificationStatus: "in-progress",
        warn: megaWarn,
        env: mnnvl(nvCoreEnv),
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"]),
      },
      {
        match: { hw: "gb300", quant: "mxfp8", strategy: "high-throughput" },
        nnodes: 4,
        verificationStatus: "unverified",
        env: mnnvl([cap(2048)]),
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "gb300", quant: "bf16", strategy: "high-throughput" },
        nnodes: 4,
        verificationStatus: "unverified",
        env: mnnvl([cap(2048)]),
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },

      {
        match: { hw: "vr", quant: "mxfp4", strategy: "low-latency" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: vrLowLatencyEnv,
        flags: tpFlags(8, ["--moe-runner-backend auto", "--moe-a2a-backend none"]),
      },
      {
        match: { hw: "vr", quant: "mxfp4", strategy: "balanced" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: vrMegaMoeEnv,
        flags: tpFlags(8, [
          "--moe-a2a-backend megamoe",
          "--prefill-decode-interval 48",
          "--prefill-decode-interval-min-bs 8",
        ]),
      },
      {
        match: { hw: "vr", quant: "mxfp4", strategy: "high-throughput" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: vrMegaMoeEnv,
        flags: tpFlags(
          8,
          [
            "--moe-a2a-backend megamoe",
            "--prefill-decode-interval 2",
            "--prefill-decode-interval-min-bs 8",
          ],
          "0.85",
          "0.05",
        ),
      },

      {
        match: { hw: "b300", quant: "mxfp4", strategy: "low-latency" },
        nnodes: 1,
        verificationStatus: "unverified",
        env: [cap(2048), ...nvCoreEnv],
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2"]),
      },
      {
        match: { hw: "b300", quant: "mxfp4", strategy: "balanced" },
        nnodes: 1,
        verificationStatus: "unverified",
        warn: megaWarn,
        env: nvCoreEnv,
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"]),
      },
      {
        match: { hw: "b300", quant: "mxfp4", strategy: "high-throughput" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: [cap(2048)],
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "b300", quant: "mxfp8", strategy: "low-latency" },
        nnodes: 1,
        verificationStatus: "unverified",
        env: [cap(2048), ...nvCoreEnv],
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2"]),
      },
      {
        match: { hw: "b300", quant: "mxfp8", strategy: "balanced" },
        nnodes: 1,
        verificationStatus: "unverified",
        warn: megaWarn,
        env: nvCoreEnv,
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"]),
      },
      {
        match: { hw: "b300", quant: "mxfp8", strategy: "high-throughput" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: [cap(2048)],
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "b300", quant: "bf16", strategy: "high-throughput" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: [cap(2048)],
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },

      {
        match: { hw: "gb200", quant: "mxfp4", strategy: "low-latency" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: mnnvl([cap(2048), ...nvCoreEnv]),
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2", "--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "gb200", quant: "mxfp4", strategy: "balanced" },
        nnodes: 2,
        verificationStatus: "unverified",
        warn: megaWarn,
        env: mnnvl(nvCoreEnv),
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"]),
      },
      {
        match: { hw: "gb200", quant: "mxfp4", strategy: "high-throughput" },
        nnodes: 4,
        verificationStatus: "unverified",
        env: mnnvl([cap(2048)]),
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "gb200", quant: "mxfp8", strategy: "low-latency" },
        nnodes: 2,
        verificationStatus: "unverified",
        warn: "MXFP8 weights take ~137 GiB per GPU at TP8 on 192 GB HBM; enable FP8 KV cache or HiCache L2 for long-context concurrency.",
        env: mnnvl([cap(2048), ...nvCoreEnv]),
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2", "--deepep-v2-mode hybrid"], "0.80"),
      },
      {
        match: { hw: "gb200", quant: "mxfp8", strategy: "balanced" },
        nnodes: 2,
        verificationStatus: "unverified",
        warn: "MXFP8 weights take ~137 GiB per GPU at TP8 on 192 GB HBM; enable FP8 KV cache or HiCache L2 for long-context concurrency.",
        env: mnnvl(nvCoreEnv),
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"], "0.80"),
      },
      {
        match: { hw: "gb200", quant: "mxfp8", strategy: "high-throughput" },
        nnodes: 4,
        verificationStatus: "unverified",
        env: mnnvl([cap(2048)]),
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "gb200", quant: "bf16", strategy: "high-throughput" },
        nnodes: 4,
        verificationStatus: "unverified",
        warn: "BF16 weights take ~135 GiB per GPU at TP16 on 192 GB HBM; use MXFP4 or MXFP8 for larger KV pools.",
        env: mnnvl([cap(2048)]),
        flags: dp4Flags(["--deepep-v2-mode hybrid"], "0.80"),
      },

      {
        match: { hw: "b200", quant: "mxfp4", strategy: "low-latency" },
        nnodes: 1,
        verificationStatus: "unverified",
        env: [cap(2048), ...nvCoreEnv],
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2"]),
      },
      {
        match: { hw: "b200", quant: "mxfp4", strategy: "balanced" },
        nnodes: 1,
        verificationStatus: "unverified",
        warn: megaWarn,
        env: nvCoreEnv,
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"]),
      },
      {
        match: { hw: "b200", quant: "mxfp4", strategy: "high-throughput" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: [cap(2048)],
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "b200", quant: "mxfp8", strategy: "low-latency" },
        nnodes: 1,
        verificationStatus: "unverified",
        warn: "MXFP8 weights take ~137 GiB per GPU at TP8 on 192 GB HBM; enable FP8 KV cache or HiCache L2 for long-context concurrency.",
        env: [cap(2048), ...nvCoreEnv],
        flags: tpFlags(8, ["--moe-runner-backend deep_gemm", "--moe-a2a-backend deepep_v2"], "0.80"),
      },
      {
        match: { hw: "b200", quant: "mxfp8", strategy: "balanced" },
        nnodes: 1,
        verificationStatus: "unverified",
        warn: "MXFP8 weights take ~137 GiB per GPU at TP8 on 192 GB HBM; enable FP8 KV cache or HiCache L2 for long-context concurrency.",
        env: nvCoreEnv,
        flags: tpFlags(8, ["--moe-a2a-backend megamoe"], "0.80"),
      },
      {
        match: { hw: "b200", quant: "mxfp8", strategy: "high-throughput" },
        nnodes: 2,
        verificationStatus: "unverified",
        env: [cap(2048)],
        flags: dp4Flags(["--deepep-v2-mode hybrid"]),
      },
      {
        match: { hw: "b200", quant: "bf16", strategy: "high-throughput" },
        nnodes: 2,
        verificationStatus: "unverified",
        warn: "BF16 weights take ~135 GiB per GPU at TP16 on 192 GB HBM; use MXFP4 or MXFP8 for larger KV pools.",
        env: [cap(2048)],
        flags: dp4Flags(["--deepep-v2-mode hybrid"], "0.80"),
      },

      {
        match: { hw: "dgx-station", quant: "mxfp4", strategy: "balanced" },
        nnodes: 2,
        verificationStatus: "unverified",
        warn: "Uses host-backed MoE experts (SGLANG_ERGO_GPU_EXPERT_LAYERS) over 400G RDMA with context capped at 32,768 tokens and prefill CUDA graphs disabled. Keep at least 1/16 of GPU HBM free for host-mapped driver allocations.",
        env: [],
        flags: [
          "--model-path {{MODEL_NAME}}",
          "--tp-size 2",
          "--ep-size 2",
          "--moe-a2a-backend none",
          "--enable-shared-experts-attn-tp",
          "--disable-prefill-cuda-graph",
          "--enable-fp32-lm-head",
          "--context-length 32768",
          "--mem-fraction-static 0.846",
          "--swa-full-tokens-ratio 0.3",
          "--chunked-prefill-size 8192",
          "--max-running-requests 64",
          "--host {{HOST_IP}}",
          "--port {{PORT}}",
        ],
      },
    ];
  })(),
};
