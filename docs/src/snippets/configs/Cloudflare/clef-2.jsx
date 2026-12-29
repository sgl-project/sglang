// Instantiated from cookbook-add-model/templates/config.jsx.tmpl.
// BF16, TP=1 recipe validated on one NVIDIA H200.
// See clef-2-benchmarks.jsx for accuracy results.
export const config = {
  modelName: "Clef-2",
  showPlaygroundLink: false,
  supportedHardware: ["h200"],
  variants: [
    { id: "clef-2", label: "Clef-2", subtitle: "35B-A3B MoE, 1 GPU" },
  ],
  quantizations: [{ id: "bf16", label: "BF16" }],
  strategies: [{ id: "balanced", label: "Balanced" }],
  nodesOptions: [{ id: "single", label: "Single Node" }],
  modelNames: {
    "clef-2|bf16": "Cloudflare/clef-2",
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
  accuracyLabels: [
    ["gsm8k_v03_pct", "GSM8K (Decision Index 0.3)", "%"],
    ["gsm8k_v021_pct", "GSM8K (Decision Index 0.2.1)", "%"],
    ["belebele_eng_pct", "Belebele (eng_Latn)", "%"],
  ],
  dockerImages: {
    h200: "lmsysorg/sglang:dev",
  },
  github: { cookbookModel: "Cloudflare/clef-2" },
  cells: [
    {
      match: { hw: "h200", variant: "clef-2", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
}
