// WeMM-Video cookbook config. The single-H20 recipe was smoke-tested with
// text, image, audio, video-only, and video-with-audio requests.
export const config = {
  modelName: "WeMM-Video",
  supportedHardware: ["h20"],
  hardware: [
    { id: "h20", label: "H20", vram: "96GB", vendor: "hopper" },
  ],

  matchDims: [],
  runModes: ["python"],

  // Keep the API name stable while MODEL_PATH points to a local checkpoint.
  modelNames: { default: "wemm-video" },

  placeholders: {
    MODEL_PATH: {
      target: "command",
      label: "WeMM-Video checkpoint path",
      default: "/path/to/WeMM-Video",
    },
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{"model":"{{MODEL_NAME}}","messages":[{"role":"user","content":"Hello"}]}'`,

  github: { cookbookModel: "Tencent/WeMM-Video" },

  playgroundFeatures: {
    attention: {
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2, 4, 8] },
      ],
    },
  },

  cells: [
    {
      match: { hw: "h20" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path '{{MODEL_PATH}}'",
        "--served-model-name {{MODEL_NAME}}",
        "--dtype bfloat16",
        "--attention-backend triton",
        "--linear-attn-backend triton",
        "--mm-attention-backend triton_attn",
        "--mm-preprocessing-device cpu",
        "--limit-mm-data-per-request '{\"image\": 1, \"video\": 1, \"audio\": 1}'",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
