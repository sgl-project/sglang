export const config = {
  modelName: "Ling-3.3-flash",
  supportedHardware: ["gb300", "b300", "b200", "h200"],
  matchDims: [
    {
      id: "quant", title: "Precision", default: "fp8",
      options: [
        { id: "fp8", label: "FP8" },
        { id: "mxfp4", label: "MXFP4" },
      ],
    },
    {
      id: "gpus", title: "GPUs",
      showWhen: (s) => s.hw === "b300" && s.quant === "mxfp4",
      options: [
        { id: "auto", label: "Auto", showWhen: (s) => s.quant === "fp8" },
        { id: "2", label: "2 GPUs (TP2)", showWhen: (s) => s.quant === "mxfp4" && ["gb300", "b300"].includes(s.hw) },
        { id: "4", label: "4 GPUs (TP4)", showWhen: (s) => s.quant === "mxfp4" && s.hw !== "gb300" },
      ],
    },
  ],
  overlayDims: [
    {
      id: "spec", title: "Spec Decode", default: "off",
      options: [
        { id: "off", label: "Off" },
        {
          id: "dspark", label: "DSpark",
          flags: [
            "--speculative-algorithm DSPARK",
            "--speculative-draft-model-path inclusionAI/Ling-3.3-flash-dspark",
            "--speculative-draft-attention-backend flashinfer",
            "--speculative-dspark-block-size 4",
            "--speculative-num-draft-tokens 5",
          ],
        },
      ],
    },
  ],

  modelNames: {
    fp8: "inclusionAI/Ling-3.3-flash",
    mxfp4: "inclusionAI/Ling-3.3-flash-mxfp4",
  },
  dockerImages: {
    gb300: "lmsysorg/sglang:ling-3.3-flash",
    b300: "lmsysorg/sglang:ling-3.3-flash",
    b200: "lmsysorg/sglang:ling-3.3-flash",
    h200: "lmsysorg/sglang:ling-3.3-flash",
  },
  dockerHostNetworkWhen: (_sel, { flags }) =>
    flags.includes("--hicache-storage-backend mooncake"),

  placeholders: {
    HF_TOKEN: { target: "command", label: "HF token (Docker)", default: "$HF_TOKEN" },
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
  github: { cookbookModel: "inclusionAI/Ling-3.3-flash" },

  // The speed measurements span three input lengths at the same concurrency.
  benchmarkCommands: {
    accuracy: {
      gsm8k_pct: `# Follow-up check with sgl-eval. The original run used a different prompt and scorer.
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --model {{MODEL_NAME}} --num-examples 1319 --num-threads 32 \\
  --temperature 0 --max-tokens 768 --chat-template-kwarg enable_thinking=false`,
    },
  },
  accuracyLabels: [
    ["gsm8k_pct", "GSM8K (1,319 questions)", "%"],
    ["stop_rate_pct", "Stop rate", "%"],
  ],

  playgroundFeatures: {
    attention: {
      knobs: [
        {
          id: "tp", label: "TP",
          values: [
            null,
            {
              value: 2,
              disable: [
                { when: { quant: ["fp8"] }, reason: "Use at least four GPUs for FP8 weights and serving buffers." },
                { when: { hw: ["b200", "h200"] }, reason: "Use at least four GPUs on B200 or H200 to leave room for serving buffers." },
              ],
            },
            { value: 4, disable: { hw: ["h200"], quant: ["fp8"] }, disableReason: "Four H200 GPUs cannot fit the FP8 weights and serving buffers." },
            { value: 8, disable: { hw: ["gb300"] }, disableReason: "This GB300 layout has four GPUs." },
          ],
        },
        {
          id: "dpAttn", label: "DP-Attention",
          values: [
            null, false, 2,
            { value: 4, disable: { effTp: [2] }, disableReason: "The attention DP size must divide TP." },
            { value: 8, disable: { effTp: [2, 4] }, disableReason: "The attention DP size must divide TP." },
          ],
          forceOff: [{
            when: { spec: ["dspark"] },
            reason: "DSpark with DP-Attention also requires --enable-dp-lm-head. Select Off under Spec Decode to explore DP-Attention here.",
          }],
        },
      ],
    },
    moe: {
      backend: {
        options: [
          { id: null, label: "Inherited" },
          { id: "auto", label: "Auto", flags: ["--moe-runner-backend auto"] },
          {
            id: "triton", label: "Triton", flags: ["--moe-runner-backend triton"],
            disable: { quant: ["mxfp4"] }, disableReason: "Use FlashInfer for MXFP4 routed experts.",
          },
          {
            id: "flashinfer_mxfp4", label: "FlashInfer MXFP4", flags: ["--moe-runner-backend flashinfer_mxfp4"],
            disable: { quant: ["fp8"] }, disableReason: "This backend requires MXFP4 routed experts.",
          },
          {
            id: "deep_gemm", label: "DeepGEMM",
            flags: ["--moe-runner-backend deep_gemm"],
            disabled: true, hide: { quant: ["mxfp4"] },
            disableReason: ({ hw }) => hw === "h200"
              ? "On H200 at TP8, DeepGEMM requires EP 4 or 8. Use Auto or Triton to switch EP freely."
              : "On Blackwell, DeepGEMM requires FP8 expert shards aligned to 512 channels. Use Triton for this layout.",
          },
        ],
      },
      ep: {
        label: "EP",
        values: [
          null, 1,
          {
            value: 2,
            disable: [
              { when: { quant: ["mxfp4"], effTp: [4, 8] }, reason: "Keep EP 1 for the shared FP8 expert at TP4 and TP8." },
              { when: { effTp: [8] }, reason: "At TP8, EP 2 splits a 128-channel FP8 block. Use EP 1, 4 or 8." },
            ],
          },
          {
            value: 4,
            disable: [
              { when: { effTp: [2] }, reason: "EP cannot exceed TP." },
              { when: { quant: ["mxfp4"] }, reason: "Keep EP 1 for the shared FP8 expert at TP4 and TP8." },
            ],
          },
          {
            value: 8,
            disable: [
              { when: { effTp: [2, 4] }, reason: "EP cannot exceed TP." },
              { when: { quant: ["mxfp4"] }, reason: "Keep EP 1 for the shared FP8 expert at TP4 and TP8." },
            ],
          },
        ],
      },
    },
    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning parser", flag: "--reasoning-parser auto" },
        { id: "toolCall", label: "Tool call parser", flag: "--tool-call-parser auto" },
      ],
    },
    pdDisagg: {
      ports: { prefill: 30001, decode: 30101 },
      modes: [
        { id: "off", label: "Off" },
        { id: "prefill", label: "Prefill" },
        { id: "decode", label: "Decode" },
      ],
      transferBackends: [{ id: "mooncake", label: "Mooncake" }],
      router: {
        port: 30000,
        command: `sgl-router \\
  --model-id {{MODEL_NAME}} \\
  --no-tokenizer \\
  --worker-urls http://<prefill-host>:{{PREFILL_PORT}} http://<decode-host>:{{DECODE_PORT}} \\
  --host 0.0.0.0 --port {{ROUTER_PORT}}`,
      },
    },
    hicache: {
      excludesPdModes: ["decode"],
      requiredFlags: ["--mamba-radix-cache-strategy extra_buffer", "--enable-cache-report"],
      backends: [
        { id: null, label: "Host memory (L2)" },
        { id: "file", label: "File (L3)" },
        {
          id: "mooncake",
          label: "Mooncake (L3)",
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
  },

  cells: [
    { hw: "gb300", quant: "fp8", tp: 4, verificationStatus: "verified" },
    {
      hw: "b300", quant: "fp8", tp: 4,
      warn: "The GB300 TP4 layout has not been tested on B300. Check memory headroom before increasing concurrency.",
    },
    {
      hw: "b200", quant: "fp8", tp: 8,
      warn: "This TP8 recipe has not been tested on B200. Check startup and output quality on your system.",
    },
    {
      hw: "h200", quant: "fp8", tp: 8,
      warn: "This TP8 recipe has not been tested on H200. Check KV cache capacity before sending long prompts.",
    },
    { hw: "gb300", quant: "mxfp4", tp: 2 },
    { hw: "b300", quant: "mxfp4", tp: 2, verificationStatus: "in-progress" },
    { hw: "b300", quant: "mxfp4", tp: 4, verificationStatus: "in-progress" },
    { hw: "b200", quant: "mxfp4", tp: 4 },
    { hw: "h200", quant: "mxfp4", tp: 4 },
  ].map(({ hw, quant, tp, ...cell }) => ({
    // Keep fixed FP8 layouts distinct so changing hardware preserves precision.
    match: { hw, quant, gpus: quant === "fp8" ? "auto" : String(tp) },
    nnodes: 1, env: [],
    verificationStatus: "unverified",
    ...cell,
    flags: [
      "--model-path {{MODEL_NAME}}", `--tp-size ${tp}`,
      ...(["gb300", "b300"].includes(hw) ? ["--bf16-gemm-backend torch"] : []),
      "--trust-remote-code",
      "--reasoning-parser auto", "--tool-call-parser auto",
      "--host {{HOST_IP}}", "--port {{PORT}}",
    ],
  })),
};
