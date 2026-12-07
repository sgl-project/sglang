export const config = {
  modelName: "Ling-3.2-flash",
  supportedHardware: ["h200", "gb300", "b200", "h20-3e", "h100", "h800", "mi300x", "mi325x", "mi350x", "mi355x"],

  // One layout per GPU; other TP, DP-Attention, MoE and DCP settings are Playground overrides.
  matchDims: [],

  overlayDims: [
    {
      id: "spec",
      title: "Spec Decode",
      default: "off",
      options: [
        { id: "off", label: "Off" },
        {
          id: "nextn",
          label: "MTP (NEXTN)",
          stripPrefixes: ["--mem-fraction-static"],
          flags: [
            "--mem-fraction-static 0.8",
            "--speculative-algorithm NEXTN",
            "--speculative-num-steps 3",
            "--speculative-eagle-topk 1",
            "--speculative-num-draft-tokens 4",
          ],
          disabled: (s) => ["mi300x", "mi325x", "mi350x", "mi355x"].includes(s.hw),
          disableReason: "MTP has not been run on AMD GPUs.",
        },
        {
          id: "dspark",
          label: "DSpark",
          stripPrefixes: ["--mem-fraction-static"],
          flags: [
            "--mem-fraction-static 0.8",
            "--speculative-algorithm DSPARK",
            "--speculative-draft-model-path inclusionAI/Ling-3.2-flash-dspark",
          ],
          disabled: (s) => !["h200", "gb300"].includes(s.hw),
          disableReason: "The DSpark recipe covers H200 and GB300 only.",
        },
      ],
    },
  ],

  modelNames: { default: "inclusionAI/Ling-3.2-flash" },

  dockerImages: {
    h200: "lmsysorg/sglang:ling-3.2-flash",
    gb300: "lmsysorg/sglang:ling-3.2-flash",
    b200: "lmsysorg/sglang:ling-3.2-flash",
    "h20-3e": "lmsysorg/sglang:ling-3.2-flash",
    h100: "lmsysorg/sglang:ling-3.2-flash",
    h800: "lmsysorg/sglang:ling-3.2-flash",
  },

  // The image targets NVIDIA GPUs.
  runModes: (s) => (["mi300x", "mi325x", "mi350x", "mi355x"].includes(s.hw) ? ["python"] : ["python", "docker"]),

  dockerHostNetworkWhen: (_sel, { flags }) =>
    flags.some((flag) => flag === "--hicache-storage-backend mooncake"),

  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    MOONCAKE_MASTER: { target: "command", label: "Mooncake master", default: "127.0.0.1:50171" },
    MOONCAKE_METADATA_SERVER: { target: "command", label: "Mooncake metadata", default: "http://127.0.0.1:8290/metadata" },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{"model":"{{MODEL_NAME}}","messages":[{"role":"user","content":"What is 15% of 240?"}]}'`,

  github: { cookbookModel: "inclusionAI/Ling-3.2-flash" },

  benchmarkCommands: {
    speed:
`python3 -m sglang.benchmark.serving \\
  --backend sglang \\
  --host {{CURL_HOST}} --port {{CURL_PORT}} \\
  --model {{MODEL_NAME}} \\
  --dataset-name random \\
  --random-input-len {{ISL}} --random-output-len {{OSL}} --random-range-ratio 1 \\
  --num-prompts {{NUM_PROMPTS}} --max-concurrency {{MAX_CONCURRENCY}} \\
  --seed 42 --temperature 0 --flush-cache`,
    accuracy: {
      gsm8k_pct:
`# To install sgl-eval: pip install sgl-eval
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --model {{MODEL_NAME}} \\
  --num-threads 64 \\
  --temperature 1.0 --top-p 0.95 --max-tokens 65536 \\
  --thinking --chat-template-kwarg enable_thinking=true`,
    },
    numPromptsByConc: { 1: 32, 16: 32 },
  },

  accuracyLabels: [
    ["gsm8k_pct", "GSM8K (1319 questions)", "%"],
    ["stop_rate_pct", "Stop rate", "%"],
  ],

  playgroundFeatures: {
    attention: {
      knobs: [
        {
          id: "tp",
          label: "TP",
          values: [
            null,
            {
              value: 4,
              disable: { hw: ["h200", "h20-3e", "h100", "h800"] },
              disableReason: "The FP8 weights need eight GPUs on 80–141 GB hardware.",
            },
            { value: 8, disable: { hw: ["gb300"] }, disableReason: "A GB300 node has four GPUs." },
          ],
        },
        {
          id: "dpAttn",
          label: "DP-Attention",
          values: [
            null,
            false,
            1,
            2,
            4,
            {
              value: 8,
              disable: { hw: ["gb300"] },
              disableReason: "The DP-Attention size must divide TP; the GB300 recipe uses TP4.",
            },
          ],
          labels: { auto: "Auto", false: "Off" },
        },
      ],
    },
    moe: {
      backend: {
        options: [
          { id: null, label: "Inherited" },
          { id: "auto", label: "Auto", flags: ["--moe-runner-backend auto"] },
          {
            id: "deep_gemm",
            label: "DeepGEMM",
            flags: ["--moe-runner-backend deep_gemm"],
            hide: { hw: ["mi300x", "mi325x", "mi350x", "mi355x"] },
            disable: { hw: ["gb300", "b200"] },
            disableReason: "SGLang rejects the DeepGEMM runner for this FP8 expert layout on Blackwell GPUs; use Triton.",
          },
          {
            id: "aiter",
            label: "AITER",
            flags: ["--moe-runner-backend aiter"],
            hide: { hw: ["h200", "gb300", "b200", "h20-3e", "h100", "h800"] },
          },
          { id: "triton", label: "Triton", flags: ["--moe-runner-backend triton"] },
        ],
      },
      ep: {
        label: "EP",
        values: [
          null,
          4,
          {
            value: 8,
            disable: { hw: ["gb300"] },
            disableReason: "EP cannot exceed the four TP ranks of the GB300 recipe.",
          },
        ],
      },
    },
    hicache: {
      defaultBackend: "mooncake",
      requiredFlags: ["--mamba-radix-cache-strategy extra_buffer", "--enable-cache-report"],
      backends: [
        {
          id: "mooncake",
          label: "Mooncake",
          flags: ["--hicache-storage-backend-extra-config '{\"hicache_storage_pass_prefix_keys\":true}'"],
          env: [
            "MOONCAKE_MASTER={{MOONCAKE_MASTER}}",
            "MOONCAKE_PROTOCOL=tcp",
            "MC_MS_AUTO_DISC=0",
            "MOONCAKE_DEVICE=",
            "MOONCAKE_TE_META_DATA_SERVER={{MOONCAKE_METADATA_SERVER}}",
            "MOONCAKE_GLOBAL_SEGMENT_SIZE=0",
          ],
        },
      ],
    },
    flagSelects: [
      {
        id: "dcp",
        title: "Decode context parallel",
        stripPrefixes: ["--dcp-size", "--attention-backend"],
        options: [
          { id: null, label: "Off" },
          {
            id: "dcp2",
            label: "FA3 DCP=2",
            flags: ["--dcp-size 2", "--attention-backend fa3"],
            disable: { hw: ["gb300", "b200", "mi300x", "mi325x", "mi350x", "mi355x"] },
            disableReason: "FA3 runs on Hopper GPUs only.",
          },
        ],
      },
    ],
  },

  cells: [
    {
      match: { hw: "h200" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--mem-fraction-static 0.85",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 4",
        "--mem-fraction-static 0.85",
        "--bf16-gemm-backend torch",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The H200 TP8 recipe; not run on this GPU.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--mem-fraction-static 0.85",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h20-3e" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The H200 TP8 recipe; not run on this GPU.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--mem-fraction-static 0.85",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The Ling-3.1-flash TP8 + EP8 layout; not run on this GPU. The FP8 checkpoint leaves little KV-cache memory on 8 × 80 GB.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--ep 8",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h800" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The Ling-3.1-flash TP8 + EP8 layout; not run on this GPU. The FP8 checkpoint leaves little KV-cache memory on 8 × 80 GB.",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--ep 8",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi300x" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The Ling-3.1-flash AITER recipe; not run with Ling-3.2-flash on this GPU.",
      env: ["SGLANG_USE_AITER=1"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--ep 8",
        "--moe-runner-backend aiter",
        "--mem-fraction-static 0.8",
        "--cuda-graph-backend-decode full",
        "--cuda-graph-backend-prefill disabled",
        "--cuda-graph-bs-decode 1 2 4 8 16 32",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi325x" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The Ling-3.1-flash AITER recipe; not run with Ling-3.2-flash on this GPU.",
      env: ["SGLANG_USE_AITER=1"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--ep 8",
        "--moe-runner-backend aiter",
        "--mem-fraction-static 0.8",
        "--cuda-graph-backend-decode full",
        "--cuda-graph-backend-prefill disabled",
        "--cuda-graph-bs-decode 1 2 4 8 16 32",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi350x" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The Ling-3.1-flash AITER recipe; not run with Ling-3.2-flash on this GPU.",
      env: ["SGLANG_USE_AITER=1"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--ep 8",
        "--moe-runner-backend aiter",
        "--mem-fraction-static 0.8",
        "--cuda-graph-backend-decode full",
        "--cuda-graph-backend-prefill disabled",
        "--cuda-graph-bs-decode 1 2 4 8 16 32",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x" },
      nnodes: 1,
      verificationStatus: "unverified",
      warn: "The Ling-3.1-flash AITER recipe; not run with Ling-3.2-flash on this GPU.",
      env: ["SGLANG_USE_AITER=1"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp-size 8",
        "--ep 8",
        "--moe-runner-backend aiter",
        "--mem-fraction-static 0.8",
        "--cuda-graph-backend-decode full",
        "--cuda-graph-backend-prefill disabled",
        "--cuda-graph-bs-decode 1 2 4 8 16 32",
        "--trust-remote-code",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
