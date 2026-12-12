// Single `export const config` literal (no spreads, calls, or IIFEs).
// Cells are denormalized: the deployment engine injects distributed args when needed.

export const config = {
  modelName: "Zaya1.5-8B-Diffusion",

  supportedHardware: ["b200", "h200", "mi355x"],

  matchDims: [
    {
      id: "quant",
      title: "Quantization",
      options: [
        { id: "fp8",  label: "FP8"  },
        { id: "bf16", label: "BF16" },
      ],
    },
  ],

  modelNames: {
    default: "Zyphra/ZAYA1.5-8B-Diffusion",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",         default: "0.0.0.0"         },
    PORT:      { target: "command", label: "Bind port",         default: "30000"           },
    HF_TOKEN:  { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    CURL_HOST: { target: "curl",    label: "Server host",       default: "localhost"       },
    CURL_PORT: { target: "curl",    label: "Server port",       default: "30000"           },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \
-H 'Content-Type: application/json' \
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,

  dockerImages: {
    b200:   "lmsysorg/sglang:latest",
    h200:   "lmsysorg/sglang:latest",
    mi355x: "lmsysorg/sglang-rocm:v0.5.21-rocm724-mi35x-20261011",
  },

  github: {
    cookbookModel: "Zyphra/ZAYA1.5-8B-Diffusion",
  },

  latencyPercentile: "P50",

  playgroundFeatures: {
    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser auto" },
      ],
    },
  },

  cells: [
    {
      match: { hw: "b200", quant: "fp8" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa4",
        "--quantization fp8",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--trust-remote-code",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", quant: "bf16" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa4",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--trust-remote-code",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", quant: "fp8" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--quantization fp8",
        "--moe-runner-backend deep_gemm",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--trust-remote-code",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", quant: "bf16" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--trust-remote-code",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", quant: "fp8" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend aiter",
        "--quantization fp8",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--trust-remote-code",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "mi355x", quant: "bf16" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend aiter",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--trust-remote-code",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
