const model = "tencent/Hy3-preview";
const nvidia = [
  { hw: "h200", tp: 8 },
  { hw: "b200", tp: 8, blackwell: true },
  { hw: "b300", tp: 4, blackwell: true },
  { hw: "gb300", tp: 4, blackwell: true },
];

const spec = [
  "--speculative-algorithm EAGLE",
  "--speculative-num-steps 3",
  "--speculative-eagle-topk 1",
  "--speculative-num-draft-tokens 4",
];

const match = (hw, strategy) => ({
  hw, variant: "default", quant: "bf16", strategy, nodes: "single",
});

export const config = {
  modelName: "Hy3 preview",
  supportedHardware: [...nvidia.map(({ hw }) => hw), "xeon", "a3"],
  hardware: [{ id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" }],
  variants: [{ id: "default", label: "Default" }],
  quantizations: [{ id: "bf16", label: "BF16" }],
  strategies: [{ id: "balanced", label: "Balanced" }],
  nodesOptions: [{ id: "single", label: "Single Node" }],
  modelNames: { "default|bf16": model },

  placeholders: {
    MODEL_PATH: {
      target: "command",
      label: "Local Hy3 preview directory (Ascend)",
      default: "/path/to/Hy3-preview",
      showWhen: (sel) => sel.hw === "a3",
    },
    HOST_IP:   { target: "command", label: "Bind host",        default: "0.0.0.0"        },
    PORT:      { target: "command", label: "Bind port",        default: "30000"          },
    CURL_HOST: { target: "curl",    label: "Server host",       default: "localhost"       },
    CURL_PORT: { target: "curl",    label: "Server port",       default: "30000"           },
  },
  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,
  dockerImages: { a3: "swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B051" },
  runModes: ["python"],
  showPlaygroundLink: false,
  github: { cookbookModel: model },


  overlayDims: [
    {
      id: "reasoning", title: "Reasoning Parser", default: "enabled",
      options: [
        { id: "disabled", label: "Disabled" },
        { id: "enabled", label: "Enabled", flags: ["--reasoning-parser hunyuan"] },
      ],
    },
    {
      id: "toolcall", title: "Tool Call Parser", default: "enabled",
      options: [
        { id: "disabled", label: "Disabled" },
        { id: "enabled", label: "Enabled", flags: ["--tool-call-parser hunyuan"] },
      ],
    },
    {
      id: "speculative", title: "Speculative Decoding (MTP)", default: "disabled",
      showWhen: (sel) => sel.hw !== "a3",
      options: [
        { id: "disabled", label: "Disabled" },
        {
          id: "enabled", label: "Enabled", subtitle: "Low Latency", flags: spec,
          disabled: (sel) => sel.hw === "xeon",
          disabledReason: "Speculative decoding (MTP) is not supported on Intel Xeon CPUs",
        },
      ],
    },
  ],

  cells: [
    ...nvidia.map(({ hw, tp, blackwell }) => ({
      match: match(hw, "balanced"),
      verified: false,
      flags: [
        "--model-path {{MODEL_NAME}}",
        `--tp ${tp}`,
        "--trust-remote-code",
        "--mem-fraction-static 0.9",
        ...(blackwell ? ["--attention-backend trtllm_mha"] : []),
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    })),
    {
      match: match("xeon", "balanced"),
      verified: false,
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tp 6",
        "--trust-remote-code",
        "--device cpu",
        "--disable-overlap-schedule",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "a3", variant: "default", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: false,
      warn: "One Atlas 800I A3 server: 8 cards, 16 devices, 64 GB per device. Set MODEL_PATH to your local Hy3 preview directory. Runtime validation for Hy3 preview is pending. See [Ascend setup](#ascend-setup).",
      env: [
        "SGLANG_SET_CPU_AFFINITY=1",
        "ASCEND_USE_FIA=1",
        "STREAMS_PER_DEVICE=32",
        "HCCL_BUFFSIZE=3000",
        "HCCL_OP_EXPANSION_MODE=AIV",
        "HCCL_SOCKET_IFNAME=lo",
        "GLOO_SOCKET_IFNAME=lo",
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1",
        "DEEP_NORMAL_MODE_USE_INT8_QUANT=1",
      ],
      flags: [
        '--model-path "{{MODEL_PATH}}"',
        '--served-model-name "{{MODEL_NAME}}"',
        "--attention-backend ascend",
        "--device npu",
        "--trust-remote-code",
        "--tp-size 16",
        "--mem-fraction-static 0.84",
        "--dtype bfloat16",
        "--base-gpu-id 0",
        "--prefill-max-requests 40",
        "--max-running-requests 40",
        "--cuda-graph-bs-decode 4 8 16 20 24 28 32 36 40",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 2",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 3",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
