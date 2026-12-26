// Hy4.1-flash cookbook config. Consumed by _deployment.jsx + _playground.jsx;
// see _deployment.jsx header for the field contract.
//
// Deploy dims (matchDims): Hardware × Model Variant × Quantization × Strategy.
//
// Sizing (drives the TP / EP choices below):
// ~220B total / ~12B active MoE (512 routed + 1 shared experts, top-16),
// 42 layers, hybrid DeepSeek sparse MLA + 512-token sliding-window attention,
// 4 Engram n-gram memory layers, iHC, 27-layer ViT, and 5-layer DFly v2 draft
// module (dfly_block_size=8, dfly_sample_from_anchor=true -> Q=7, V=8).
//   B300 / GB300 (288GB): TP4 for BF16 (~105GB/rank), INT4 (~53GB/rank), and
//     ModelOpt NVFP4 (~55GB/rank).
//   H200 (141GB): TP8 for BF16; TP8 + `--ep-size 2` for W4A8 INT4 so
//     intermediate_size_per_partition = 1536 / (8 / 2) = 384 is divisible by
//     group_size=128 (TP8 with ep_size=1 gives 1536 / 8 = 192, which violates
//     128-element group alignment). NVFP4 is Blackwell-only.
//
// Both strategies enable DFly2.1. High-Throughput pins 128 running requests,
// while Low-Latency uses the SGLang default of 48.
// With --speculative-algorithm DFLY, SGLang reads dfly_block_size=8 from
// config.json (V=8 verify tokens, Q=7 draft positions) and automatically
// disables prefill CUDA graphs. HiCache and PD both support DFly2.1.

export const config = {
  modelName: "Hy4.1-flash",

  supportedHardware: ["h200", "b300", "gb300"],

  matchDims: [
    {
      id: "variant",
      title: "Model Variant",
      options: [
        { id: "hy4.1-flash", label: "Hy4.1-flash" },
      ],
    },
    {
      id: "quant",
      title: "Quantization",
      options: [
        { id: "bf16",  label: "BF16" },
        { id: "int4",  label: "INT4 (W4A8)" },
        {
          id: "nvfp4",
          label: "NVFP4",
          disabled: (sel) => sel.hw === "h200",
          disableReason: "NVFP4 requires NVIDIA Blackwell GPUs (B300 / GB300); use INT4 (W4A8) or BF16 on H200.",
        },
      ],
    },
    {
      id: "strategy",
      title: "Strategy",
      options: [
        { id: "low-latency",     label: "Low-Latency"     },
        { id: "high-throughput", label: "High-Throughput" },
      ],
    },
  ],

  modelNames: {
    "hy4.1-flash|bf16":  "tencent/Hy4.1-flash",
    "hy4.1-flash|int4":  "tencent/Hy4.1-flash-INT4",
    "hy4.1-flash|nvfp4": "RadixArk/Hy4.1-flash-NVFP4",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",         default: "0.0.0.0"         },
    PORT:      { target: "command", label: "Bind port",         default: "30000"           },
    HF_TOKEN:  { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    CURL_HOST: { target: "curl",    label: "Server host",       default: "localhost"       },
    CURL_PORT: { target: "curl",    label: "Server port",       default: "30000"           },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,

  benchmarkCommands: {
    speed:
`python3 -m sglang.benchmark.server_traffic \\
  --backend sglang-oai-chat \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}} \\
  --model {{MODEL_NAME}} --tokenizer {{MODEL_NAME}} \\
  --dataset-name {{DATASET}} \\
  --random-input-len {{ISL}} --random-output-len {{OSL}} \\
  --random-range-ratio 1.0 --request-rate inf --temperature 0.0 --seed 42 \\
  --num-prompts {{NUM_PROMPTS}} --max-concurrency {{MAX_CONCURRENCY}} \\
  --warmup-requests $(( {{MAX_CONCURRENCY}} == 1 ? 2 : 8 )) --flush-cache`,
    accuracy: {
      gsm8k_200_pct:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --model {{MODEL_NAME}} \\
  --num-examples 200 --num-threads 32 \\
  --temperature 0.0 --max-tokens 2048`,
    },
  },

  accuracyLabels: [
    ["gsm8k_200_pct", "GSM8K (first 200)", "%"],
  ],

  dockerImages: {
    h200:  "lmsysorg/sglang:hy4.1-flash",
    b300:  "lmsysorg/sglang:hy4.1-flash",
    gb300: "lmsysorg/sglang:hy4.1-flash",
  },

  github: {
    cookbookModel: "tencent/Hy4.1-flash",
  },

  playgroundFeatures: {

    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser auto" },
      ],
    },

    speculative: {
      options: [
        { id: "current", label: "Inherited from base" },
        { id: "off",     label: "Off" },
        { id: "dfly",    label: "DFly2.1",
          flags: ["--speculative-algorithm DFLY"] },
      ],
    },

    flagSelects: [
      {
        id: "maxRunningRequests",
        title: "Max running requests (--max-running-requests)",
        stripPrefixes: ["--max-running-requests"],
        options: [
          { id: "default", label: "Default (48 with DFly2.1)" },
          { id: "64", label: "64", flags: ["--max-running-requests 64"] },
          { id: "128", label: "128 (High throughput)", flags: ["--max-running-requests 128"] },
        ],
      },
    ],

    // ----- PD Disaggregation (compatible with both strategies) -----
    pdDisagg: {
      ports: { prefill: 30001, decode: 30101 },
      modes: [
        { id: "off",     label: "Off" },
        { id: "prefill", label: "Prefill role" },
        { id: "decode",  label: "Decode role" },
      ],
      // Multi-node 1P1D (one TP4/TP8 worker per host). Single-node 4×B300 /
      // 4×GB300 NVFP4 TP2+TP2 NVLink env is documented in §3.3 of the MDX page.
      transferBackends: [
        {
          id: "mooncake",
          label: "Mooncake",
          env: [
            "NCCL_MNNVL_ENABLE=1",
            "NCCL_CUMEM_ENABLE=1",
            "SGLANG_MOONCAKE_CUSTOM_MEM_POOL=True",
            "MC_FORCE_MNNVL=1",
          ],
          envWhen: { hw: ["gb300"] },
        },
        { id: "nixl", label: "NIXL" },
      ],
      ibDevices: [{ id: "auto", label: "Auto" }, "mlx5_0", "mlx5_7"],
      router: {
        port: 30000,
        command:
`sgl-router \\
  --model-id {{MODEL_NAME}} \\
  --no-tokenizer \\
  --worker-urls http://<prefill-host>:{{PREFILL_PORT}} http://<decode-host>:{{DECODE_PORT}} \\
  --host 0.0.0.0 --port {{ROUTER_PORT}} \\
  --disable-circuit-breaker`,
      },
    },

    // ----- Hierarchical KV Cache (L2 host DRAM + optional L3 storage) -----
    hicache: {
      backends: [
        { id: null,       label: "None (host memory)" },
        { id: "file",     label: "File" },
        { id: "mooncake", label: "Mooncake" },
        { id: "hf3fs",    label: "HF3FS" },
        { id: "nixl",     label: "NIXL" },
      ],
      writePolicies: [
        { id: "auto",                    label: "Auto" },
        { id: "write_through",           label: "Write-through" },
        { id: "write_back",              label: "Write-back" },
        { id: "write_through_selective", label: "Write-through (selective)" },
      ],
    },
  },

  cells: [
    // The first cell is the default for visits without a URL hash.
    {
      match: { hw: "gb300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--quantization modelopt_fp4",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // B300 (288GB) — TP4 across BF16, INT4 (W4A8), and NVFP4.
    // ====================================================================
    {
      match: { hw: "b300", variant: "hy4.1-flash", quant: "bf16", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "hy4.1-flash", quant: "bf16", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "hy4.1-flash", quant: "int4", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--quantization modelopt_fp4",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--quantization modelopt_fp4",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // GB300 (288GB, 4-GPU hosts) — TP4 across BF16, INT4 (W4A8), and NVFP4.
    // ====================================================================
    {
      match: { hw: "gb300", variant: "hy4.1-flash", quant: "bf16", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "hy4.1-flash", quant: "bf16", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "hy4.1-flash", quant: "int4", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "hy4.1-flash", quant: "nvfp4", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--quantization modelopt_fp4",
        "--tp 4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ====================================================================
    // H200 (141GB) — BF16 TP8; W4A8 INT4 TP8 + `--ep-size 2` (group_size=128 alignment).
    // ====================================================================
    {
      match: { hw: "h200", variant: "hy4.1-flash", quant: "bf16", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "hy4.1-flash", quant: "bf16", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "hy4.1-flash", quant: "int4", strategy: "high-throughput" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--ep-size 2",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--max-running-requests 128",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "hy4.1-flash", quant: "int4", strategy: "low-latency" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 8",
        "--ep-size 2",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--speculative-algorithm DFLY",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
