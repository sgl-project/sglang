export const config = {
  modelName: "Ling-3.3-flash",
  supportedHardware: ["gb300", "b200", "h200"],
  matchDims: [],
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

  modelNames: { default: "inclusionAI/Ling-3.3-flash" },
  dockerImages: {
    gb300: "lmsysorg/sglang:ling-3.3-flash",
    b200: "lmsysorg/sglang:ling-3.3-flash",
    h200: "lmsysorg/sglang:ling-3.3-flash",
  },
  dockerHostNetworkWhen: (_sel, { flags }) =>
    flags.includes("--hicache-storage-backend mooncake"),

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
  github: { cookbookModel: "inclusionAI/Ling-3.3-flash" },

  playgroundFeatures: {
    pdDisagg: {
      modes: [
        { id: "off", label: "Off" },
        { id: "prefill", label: "Prefill" },
        { id: "decode", label: "Decode" },
      ],
      transferBackends: [{ id: "mooncake", label: "Mooncake" }],
      router: {
        port: 8000,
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
    {
      match: { hw: "gb300" }, nnodes: 1, env: [],
      verificationStatus: "verified",
      flags: [
        "--model-path {{MODEL_NAME}}", "--tp-size 4",
        "--bf16-gemm-backend torch",
        "--trust-remote-code",
        "--reasoning-parser auto", "--tool-call-parser auto",
        "--host {{HOST_IP}}", "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200" }, nnodes: 1, env: [],
      verificationStatus: "unverified",
      flags: [
        "--model-path {{MODEL_NAME}}", "--tp-size 8",
        "--trust-remote-code",
        "--reasoning-parser auto", "--tool-call-parser auto",
        "--host {{HOST_IP}}", "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200" }, nnodes: 1, env: [],
      verificationStatus: "unverified",
      flags: [
        "--model-path {{MODEL_NAME}}", "--tp-size 8",
        "--trust-remote-code",
        "--reasoning-parser auto", "--tool-call-parser auto",
        "--host {{HOST_IP}}", "--port {{PORT}}",
      ],
    },
  ],
};
