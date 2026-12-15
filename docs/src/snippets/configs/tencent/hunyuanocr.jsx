// HunyuanOCR cookbook config. Consumed by _deployment.jsx + _playground.jsx.
// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
//
// One checkpoint and one recipe: the 1B model fits one GPU with the default flags,
// and SGLang turns on the multimodal path for this architecture by itself.

export const config = {
  modelName: "HunyuanOCR",

  supportedHardware: ["rtx4090"],

  hardware: [
    { id: "rtx4090", label: "RTX 4090", vram: "24GB", vendor: "nvidia" },
  ],

  matchDims: [],

  modelNames: { default: "tencent/HunyuanOCR" },

  dockerImages: {
    rtx4090: "lmsysorg/sglang:dev",
  },

  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    HF_TOKEN: { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{
  "model": "{{MODEL_NAME}}",
  "messages": [
    {"role": "system", "content": ""},
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "https://www.ilankelman.org/stopsigns/australia.jpg"}},
      {"type": "text", "text": "提取图中的文字。"}
    ]}
  ],
  "temperature": 0
}'`,

  github: {
    cookbookModel: "tencent/HunyuanOCR",
  },

  // Dense 1B model with no parser and no draft model in SGLang yet: only TP applies.
  playgroundFeatures: {
    attention: {
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2] },
      ],
    },
  },

  cells: [
    {
      match: { hw: "rtx4090" },
      nnodes: 1,
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
