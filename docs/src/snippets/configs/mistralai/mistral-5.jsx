export const config = {
  modelName: "Mistral 5",

  supportedHardware: ["gb300", "b300", "b200", "h200"],

  variants: [
    { id: "nano",  label: "Nano",  subtitle: "95B / 7B active" },
    { id: "flash", label: "Flash", subtitle: "422B / 24B active" },
  ],
  quantizations: [
    { id: "mxfp4", label: "MXFP4" },
  ],
  strategies: [
    { id: "low-latency",     label: "Low Latency" },
    { id: "high-throughput", label: "High Throughput" },
  ],
  nodesOptions: [
    { id: "single", label: "Single Node" },
  ],

  modelNames: {
    "nano|mxfp4":  "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "flash|mxfp4": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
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
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}], "reasoning_effort": "high" }'`,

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
  --seed 42 --warmup-requests 0 \\
  --flush-cache`,
    accuracy: {
      gsm8k_pct:
`sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --model {{MODEL_NAME}} \\
  --reasoning-effort low \\
  --max-tokens 8192 --seed 1 --num-threads 64 \\
  --out-dir gsm8k`,
      mmlu_pro_pct:
`sgl-eval run mmlu_pro \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --model {{MODEL_NAME}} \\
  --reasoning-effort low \\
  --max-tokens 4096 --seed 1 --num-threads 64 \\
  --out-dir mmlu-pro`,
    },
    numPromptsByConc: { 1: 64, 4: 64, 8: 64, 16: 64, 64: 64 },
  },

  accuracyLabels: [
    ["gsm8k_pct", "GSM8K (100 samples)", "%"],
    ["mmlu_pro_pct", "MMLU-Pro (100 stratified)", "%"],
    ["niah_1m_pct", "Needle-in-a-Haystack (4K–1M context)", "%"],
  ],

  defaultAccuracy: {
    nano:  { gsm8k_pct: 97.0, mmlu_pro_pct: 80.0, niah_1m_pct: 100.0 },
    flash: { gsm8k_pct: 97.0, mmlu_pro_pct: 85.0, niah_1m_pct: 100.0 },
  },

  latencyPercentile: "P50",

  // mistral5_hook.py sets max_running_requests=128 for MTP instead of the generic 48 cap.
  specDefaultMaxRunningRequests: 128,

  dockerImages: {
    gb300: "lmsysorg/sglang:mistral5",
    b300:  "lmsysorg/sglang:mistral5",
    b200:  "lmsysorg/sglang:mistral5",
    h200:  "lmsysorg/sglang:mistral5",
  },

  github: {
    cookbookModel: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
  },

  playgroundFeatures: {
    attention: {
      knobs: [
        {
          id: "tp",
          label: "TP",
          values: [
            null,
            { value: 1, disable: { variant: ["flash"] },
              disableReason: "Mistral 5 Flash (~241 GiB) exceeds a single GPU's usable memory budget with KV cache." },
            { value: 2, disable: { variant: ["flash"], hw: ["h200", "b200"] },
              disableReason: "Flash (~241 GiB) needs at least TP4 on 141–192 GB GPUs (TP2 fits on 288 GB GB300/B300 with packed W4A8 MoE)." },
            4,
            { value: 8, disable: { hw: ["gb300"] },
              disableReason: "A single GB300 node provides 4 GPUs (TP4 ceiling)." },
          ],
        },
      ],
    },

    moe: {
      backend: {
        options: [
          { id: null,               label: "Inherited" },
          { id: "flashinfer_cutedsl", label: "FlashInfer CuTe-DSL W4A8", flags: ["--moe-runner-backend flashinfer_cutedsl"],
            requiresHw: ["gb300", "b300", "b200"] },
          { id: "deep_gemm",        label: "DeepGEMM W4A8", flags: ["--moe-runner-backend deep_gemm"],
            requiresHw: ["gb300", "b300", "b200"] },
          { id: "triton",           label: "Triton (BF16 dequant)", flags: ["--moe-runner-backend triton"] },
        ],
      },
      ep: {
        label: "EP",
        values: [
          null,
          1,
          4,
          { value: 8, hide: { hw: ["gb300"] } },
        ],
      },
    },

    speculative: {
      options: [
        { id: "off", label: "Off", flags: [] },
        {
          id: "nextn",
          label: "MTP (NEXTN, depth=3 — auto-sets steps=3, topk=1, draft=4, draft KV=BF16)",
          flags: [
            "--speculative-algorithm NEXTN",
          ],
        },
      ],
    },

    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser auto" },
      ],
    },

    flagSelects: [
      {
        id: "contextLength",
        title: "Context Length Cap",
        stripPrefixes: ["--context-length"],
        options: [
          { id: "native", label: "Default — native 1,048,576 tokens (1M)", flags: [] },
          { id: "128k",   label: "131,072 tokens (128K)", flags: ["--context-length 131072"] },
          { id: "32k",    label: "32,768 tokens (32K, low-memory smoke)", flags: ["--context-length 32768"] },
        ],
      },
      {
        id: "kvCacheDtype",
        title: "KV Cache Precision",
        stripPrefixes: ["--kv-cache-dtype"],
        options: [
          { id: "default", label: "Default — FP8 E4M3 (block-128 pow2 scaled, 1.75–1.97× KV capacity; MTP draft auto-BF16)", flags: [] },
          { id: "bf16",    label: "BF16 (explicit override for maximum single-stream MTP3 decode speed)", flags: ["--kv-cache-dtype bfloat16"] },
        ],
      },
    ],
  },

  cells: [
    // ---- GB300 (4x 288 GB, single node, TP4 — VERIFIED, true zero-flag SM100 auto-defaults) ----
    {
      match: { hw: "gb300", variant: "nano", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "nano", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ---- B300 (8x 288 GB x86_64, single node — ALL 4 CELLS VERIFIED, true zero-flag SM100 auto-defaults) ----
    {
      match: { hw: "b300", variant: "nano", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "nano", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b300", variant: "flash", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ---- B200 (8x 192 GB, single node, TP4 Nano / TP8 Flash — SM100 auto-defaults) ----
    {
      match: { hw: "b200", variant: "nano", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on B200 hardware: derived from the verified Blackwell GB300/B300 recipe for 4x B200 at TP4 (~15 GiB weights/GPU packed) with built-in MTP depth=3.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "nano", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on B200 hardware: derived from the verified Blackwell GB300/B300 recipe for 4x B200 at TP4.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on B200 hardware: derived from the verified Blackwell GB300/B300 recipe for 8x B200 at TP8 (~31 GiB weights/GPU packed) with built-in MTP depth=3.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", variant: "flash", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on B200 hardware: derived from the verified Blackwell GB300/B300 recipe for 8x B200 at TP8.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // ---- H200 (8x 141 GB, single node, TP4 Nano / TP8 Flash — full 1M sparse DSA via Mistral5DsaTritonBackend) ----
    {
      match: { hw: "h200", variant: "nano", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on native Hopper (SM90) hardware: uses --attention-backend flashinfer (Mistral5DsaTritonBackend supports full >2048 / 1M sparse DSA without Blackwell trtllm_mha, verified via --attention-backend flashinfer on B300) with Triton BF16-dequant MoE and SGLANG_MISTRAL5_NANO_DENSE_BF16=1.",
      env: ["SGLANG_MISTRAL5_NANO_DENSE_BF16=1"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--attention-backend flashinfer",
        "--page-size 64",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "nano", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on native Hopper (SM90) hardware: uses --attention-backend flashinfer (Mistral5DsaTritonBackend for full >2048 / 1M sparse DSA) with Triton BF16-dequant MoE and SGLANG_MISTRAL5_NANO_DENSE_BF16=1.",
      env: ["SGLANG_MISTRAL5_NANO_DENSE_BF16=1"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--attention-backend flashinfer",
        "--page-size 64",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash", quant: "mxfp4", strategy: "low-latency", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on native Hopper (SM90) hardware: uses --attention-backend flashinfer (Mistral5DsaTritonBackend for full >2048 / 1M sparse DSA) with Triton BF16-dequant MoE at TP8.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--attention-backend flashinfer",
        "--page-size 64",
        "--mem-fraction-static 0.85",
        "--speculative-algorithm NEXTN",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash", quant: "mxfp4", strategy: "high-throughput", nodes: "single" },
      verified: false,
      warn: "Not yet live-verified on native Hopper (SM90) hardware: uses --attention-backend flashinfer (Mistral5DsaTritonBackend for full >2048 / 1M sparse DSA) with Triton BF16-dequant MoE at TP8.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--attention-backend flashinfer",
        "--page-size 64",
        "--mem-fraction-static 0.85",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
