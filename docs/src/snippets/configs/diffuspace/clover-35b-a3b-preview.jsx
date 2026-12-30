export const config = {
  modelName: "Clover-35B-A3B-Preview",

  supportedHardware: ["h200"],

  variants: [
    { id: "default", label: "Clover-35B-A3B-Preview", subtitle: "35B / 3B active" },
  ],
  quantizations: [
    { id: "bf16", label: "BF16" },
  ],
  strategies: [
    { id: "low-latency",     label: "Low-Latency"     },
    { id: "balanced",        label: "Balanced"        },
    { id: "high-throughput", label: "High-Throughput" },
  ],
  nodesOptions: [
    { id: "single", label: "Single Node" },
  ],

  modelNames: {
    "default|bf16": "Diffuspace/Clover-35B-A3B-Preview",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",   default: "0.0.0.0"   },
    PORT:      { target: "command", label: "Bind port",   default: "30000"     },
    CURL_HOST: { target: "curl",    label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl",    label: "Server port", default: "30000"     },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"What is diffusion?"}] }'`,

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
    numPromptsByConc: { 1: 16, 4: 32, 8: 16, 16: 16, 32: 32 },
  },

  latencyPercentile: "P50",

  // clover_config.py resets an unset max_running_requests to 48 for recurrent-state sizing.
  specDefaultMaxRunningRequests: 48,

  // Scoped to Python mode because container E2E validation on a published image is pending.
  runModes: ["python"],

  github: {
    cookbookModel: "Diffuspace/Clover-35B-A3B-Preview",
  },

  playgroundFeatures: {
    attention: {
      knobs: [
        {
          id: "tp",
          label: "TP",
          values: [
            null,
            {
              value: 1,
              disable: [
                {
                  when: { strategy: ["low-latency"] },
                  reason: "Low-Latency inherits --ep 2. Select Balanced for a 1-GPU deployment.",
                },
              ],
            },
            2,
            4,
          ],
        },
      ],
    },

    moe: {
      backend: {
        options: [
          { id: null,     label: "Inherited" },
          { id: "triton", label: "Triton (required for EP > 1)", flags: ["--moe-runner-backend triton"] },
        ],
      },
      ep: {
        label: "EP",
        values: [
          null,
          1,
          {
            value: 2,
            disable: [
              {
                when: { effTp: [null, 1] },
                reason: "EP=2 requires an effective TP degree of at least 2.",
              },
            ],
          },
          {
            value: 4,
            disable: [
              {
                when: { effTp: [null, 1, 2] },
                reason: "EP=4 requires an effective TP degree of at least 4.",
              },
            ],
          },
        ],
      },
    },

    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser qwen3"       },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser qwen3_coder" },
      ],
    },

    flagSelects: [
      {
        id: "cloverAcceptRule",
        title: "Acceptance Rule",
        stripPrefixes: ["--speculative-clover-accept-rule"],
        options: [
          { id: "threshold", label: "Threshold (default)" },
          { id: "exact",     label: "Exact verify argmax", flags: ["--speculative-clover-accept-rule exact"] },
        ],
      },
      {
        id: "cloverDraftWidth",
        title: "Draft Width",
        stripPrefixes: ["--speculative-num-draft-tokens"],
        options: [
          { id: "default", label: "32 (checkpoint default)" },
          { id: "16",      label: "16", flags: ["--speculative-num-draft-tokens 16"] },
          { id: "8",       label: "8",  flags: ["--speculative-num-draft-tokens 8"]  },
          { id: "4",       label: "4",  flags: ["--speculative-num-draft-tokens 4"]  },
        ],
      },
      {
        id: "linearAttnBackend",
        title: "Linear Attention Backend",
        stripPrefixes: ["--linear-attn-backend"],
        options: [
          { id: "default",    label: "Inherited"  },
          { id: "triton",     label: "Triton",     flags: ["--linear-attn-backend triton"]     },
          { id: "flashinfer", label: "FlashInfer", flags: ["--linear-attn-backend flashinfer"] },
        ],
      },
    ],
  },

  cells: [
    {
      match: { hw: "h200", variant: "default", quant: "bf16", strategy: "low-latency", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 2",
        "--ep 2",
        "--speculative-algorithm CLOVER",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "default", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--speculative-algorithm CLOVER",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "default", quant: "bf16", strategy: "high-throughput", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--dp 4",
        "--speculative-algorithm CLOVER",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
