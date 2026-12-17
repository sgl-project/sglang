// Unlimited-SVG cookbook config. Consumed by _deployment.jsx.

export const config = {
  modelName: "Unlimited-SVG",

  supportedHardware: ["a40"],

  // model-specific hardware outside the shared catalog
  hardware: [
    { id: "a40", label: "A40", vram: "48GB", vendor: "nvidia" },
  ],

  variants: [{ id: "default", label: "Default" }],
  quantizations: [{ id: "bf16", label: "BF16" }],
  strategies: [{ id: "balanced", label: "Balanced" }],
  nodesOptions: [{ id: "single", label: "Single Node" }],

  modelNames: {
    "default|bf16": "baidu/Unlimited-SVG",
  },

  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    HF_TOKEN: {
      target: "command",
      label: "HF token (Docker)",
      default: "<your-hf-token>",
    },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{
  "model": "{{MODEL_NAME}}",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png"}},
      {"type": "text", "text": "<image> SVG:"}
    ]
  }],
  "temperature": 0.6,
  "max_tokens": 30000
}'`,

  dockerImages: {
    a40: "lmsysorg/sglang:dev",
  },

  github: {
    cookbookModel: "baidu/Unlimited-SVG",
  },

  playgroundFeatures: {
    attention: {
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2] },
      ],
    },
  },

  cells: [
    {
      match: {
        hw: "a40",
        variant: "default",
        quant: "bf16",
        strategy: "balanced",
        nodes: "single",
      },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
