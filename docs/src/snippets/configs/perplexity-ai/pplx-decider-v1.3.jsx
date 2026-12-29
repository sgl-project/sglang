// PPLX-Decider-v1.3 (27B) and Flash-v1.3 (4B): protocol-v4 chunked separate
// noncausal decision checkpoints served on /v1/systemone.
export const config = {
  modelName: "PPLX-Decider-v1.3",

  latencyPercentile: "P50",

  supportedHardware: ["h200", "gb300"],
  runModes: ["python"],

  variants: [
    { id: "v1.3", label: "PPLX-Decider-v1.3", subtitle: "27B dense, 1 GPU" },
    { id: "flash-v1.3", label: "PPLX-Decider-Flash-v1.3", subtitle: "4B dense, 1 GPU" },
  ],
  quantizations: [{ id: "bf16", label: "BF16" }],
  strategies: [{ id: "balanced", label: "Balanced" }],
  nodesOptions: [{ id: "single", label: "Single Node" }],

  modelNames: {
    "v1.3|bf16": "perplexity-ai/pplx-decider-v1.3",
    "flash-v1.3|bf16": "perplexity-ai/pplx-decider-flash-v1.3",
  },

  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/systemone \\
  -H 'Content-Type: application/json' \\
  -d '{"model":"{{MODEL_NAME}}","state":"My integration keeps failing with a 401 since we rotated our API key. Please help.","questions":{"team":{"type":"choice","instructions":"Which team should handle this request?","criteria":{"billing":"Charges and refunds","support":"Technical integration errors","sales":"Product questions"}},"urgent":{"type":"noul","instructions":"Is the customer blocked right now?"}}}'`,

  dockerImages: {
    h200: "lmsysorg/sglang-nightly:dev",
    gb300: "lmsysorg/sglang-nightly:dev",
  },

  github: { cookbookModel: "perplexity-ai/pplx-decider-v1.3" },

  playgroundFeatures: {
    attention: {
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2, 4] },
      ],
    },
    flagSelects: [
      {
        id: "dp", title: "Data Parallel Replicas",
        stripPrefixes: ["--dp-size"],
        options: [
          { id: "1", label: "1" },
          { id: "2", label: "2", flags: ["--dp-size 2"] },
          { id: "4", label: "4", flags: ["--dp-size 4"] },
        ],
      },
      {
        id: "attnBackend", title: "Attention Backend",
        stripPrefixes: ["--attention-backend", "--page-size"],
        options: [
          { id: "auto", label: "Auto" },
          {
            id: "trtllm",
            label: "TRT-LLM MHA",
            flags: ["--attention-backend trtllm_mha", "--page-size 64"],
            disable: { hw: ["h200"] },
            disableReason: "trtllm_mha is a Blackwell (SM100) kernel",
          },
          { id: "flashinfer", label: "FlashInfer", flags: ["--attention-backend flashinfer"] },
          { id: "triton", label: "Triton", flags: ["--attention-backend triton"] },
        ],
      },
      {
        id: "gdnPrefill", title: "Gated DeltaNet Prefill Kernel",
        stripPrefixes: ["--linear-attn-prefill-backend"],
        options: [
          { id: "auto", label: "Auto" },
          { id: "triton", label: "Triton", flags: ["--linear-attn-prefill-backend triton"] },
          { id: "flashinfer", label: "FlashInfer", flags: ["--linear-attn-prefill-backend flashinfer"] },
        ],
      },
    ],
  },

  cells: [
    {
      match: { hw: "h200", variant: "v1.3", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "flash-v1.3", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "v1.3", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "flash-v1.3", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: false,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
}
