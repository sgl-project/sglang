// BF16, TP=1 recipe validated on one NVIDIA H200.
export const config = {
  modelName: "SenseNova-Decision-4B",
  showPlaygroundLink: false,
  runModes: ["python"],
  supportedHardware: ["h200"],
  variants: [
    { id: "4b", label: "SenseNova-Decision-4B", subtitle: "4B hybrid VL, 1 GPU" },
  ],
  quantizations: [{ id: "bf16", label: "BF16" }],
  strategies: [{ id: "balanced", label: "Balanced" }],
  nodesOptions: [{ id: "single", label: "Single Node" }],
  modelNames: {
    "4b|bf16": "sensenova/SenseNova-Decision-4B",
  },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/systemone \\
  -H 'Content-Type: application/json' \\
  -d '{"model":"{{MODEL_NAME}}","state":"My Stripe integration keeps failing. Please help ASAP.","questions":{"urgency":{"type":"noul","instructions":"Does this message express urgency?"}}}'`,
  github: { cookbookModel: "sensenova/SenseNova-Decision-4B" },
  cells: [
    {
      match: { hw: "h200", variant: "4b", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
}
