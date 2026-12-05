export const config = {
  modelName: "LingBot-VLA-2.0",
  supportedHardware: ["h200", "b200", "h100"],
  groupHardware: false,
  runModes: () => ["python"],
  showPlaygroundLink: false,
  github: { cookbookModel: "robbyant/lingbot-vla-v2-6b-robotwin" },
  matchDims: [],

  overlayDims: [
    {
      id: "weights",
      title: "Checkpoint",
      scope: "base",
      default: "robotwin",
      description:
        "Choose the official RoboTwin simulator policy (50x14 joint units) or the canonical Base policy (50x55 normalized coordinates).",
      options: [
        {
          id: "robotwin",
          label: "RoboTwin",
          subtitle: "50x14 sim units",
          recommended: true,
        },
        {
          id: "base",
          label: "Base",
          subtitle: "50x55 normalized",
        },
      ],
    },
    {
      id: "dit_precision",
      title: "Precision",
      scope: "serve",
      default: "auto",
      description:
        "Checkpoint default uses FP32 for RoboTwin task evaluation (~23.7 GiB allocated) and the BF16 runtime default for Base (~12.0 GiB allocated, ~1.63x to 1.66x faster on H200).",
      learnMore: "#4-benchmarks",
      options: [
        {
          id: "auto",
          label: "Checkpoint default",
          recommended: true,
          description:
            "Selects FP32 (--dit-precision fp32) for RoboTwin evaluation and omits --dit-precision (BF16 runtime default) for Base.",
        },
        {
          id: "fp32",
          label: "FP32",
          description:
            "Explicit FP32 weights (--dit-precision fp32). Recommended for RoboTwin task evaluation.",
        },
        {
          id: "bf16",
          label: "BF16 (runtime default)",
          description:
            "Explicit BF16 runtime default omitting --dit-precision. Halves GPU memory and speeds up H200 inference ~1.63x to 1.66x, with measurable action shift relative to FP32.",
        },
        {
          id: "fp32_strict",
          label: "FP32 strict (no cuDNN TF32)",
          soft: (s) =>
            s.hw !== "h200" ||
            s.weights !== "robotwin" ||
            s.batching !== "single" ||
            s.cuda_graph !== "on",
          softReason:
            "Verified on H200 for single-client graphed RoboTwin. Base strict FP32 and other combinations are unverified here.",
          description:
            "Adds --allow-cudnn-tf32 false for strict FP32 Conv3d vision patch embedding (265.1 ms vs 265.9 ms on H200 RoboTwin).",
        },
      ],
    },
    {
      id: "batching",
      title: "Batching",
      scope: "serve",
      default: "single",
      description:
        "Keep batch size 1 for a single robot. For concurrent clients, --batching-max-size 4 alone avoids idle wait (staying graphed at 3 clients via 1 + 2), while adding --batching-delay-ms 5 coalesces 2 or 4 synchronized clients into graphed batch-2 and batch-4 buckets.",
      learnMore: "#4-benchmarks",
      options: [
        {
          id: "single",
          label: "Single client (default)",
          recommended: true,
          description:
            "Lowest single-robot latency using the captured batch-1 action CUDA graph.",
        },
        {
          id: "multi4",
          label: "Multi-client (batch 4, 0 ms delay)",
          description:
            "Emits --batching-max-size 4 with zero wait. Avoids single-client wait and runs faster than a 5 ms delay for 3 synchronized clients (forms graphed 1 + 2 batches on H200).",
        },
        {
          id: "multi4_delay5",
          label: "Multi-client (batch 4, 5 ms delay)",
          description:
            "Emits --batching-max-size 4 --batching-delay-ms 5 to coalesce 2 or 4 synchronized clients into graphed batch-2 and batch-4 buckets. Avoid for 3 synchronized clients (coalesces an eager batch of 3).",
        },
      ],
    },
    {
      id: "cuda_graph",
      title: "Action CUDA graph",
      scope: "serve",
      default: "on",
      description:
        "Enabled by default for 10-step denoising (1.60x to 3.83x faster on H200 with 0.0 bit-exact output delta). Disable via a pipeline config JSON for eager execution.",
      learnMore: "#5-validation-and-limitations",
      options: [
        {
          id: "on",
          label: "Enabled (default)",
          recommended: true,
          description:
            "Uses the runtime default CUDA graph runner for 10-step single and grouped (batch 2 or 4) denoising.",
        },
        {
          id: "off",
          label: "Eager (pipeline config)",
          soft: (s) =>
            s.hw !== "h200" ||
            s.batching !== "single" ||
            s.dit_precision === "fp32_strict",
          softReason:
            "Eager single-client BF16 and FP32 were measured on H200. Other combinations are unverified.",
          description:
            "Passes --pipeline-config-path to a JSON file containing {\"enable_action_cuda_graph\": false}.",
        },
      ],
    },
    {
      id: "source",
      title: "Model source",
      scope: "serve",
      default: "hub",
      description:
        "Both Hugging Face repo IDs and local Robbyant checkpoint directories auto-detect LingBotVLA2Pipeline from config.json and model.safetensors.index.json.",
      learnMore: "#5-validation-and-limitations",
      options: [
        {
          id: "hub",
          label: "Hugging Face",
          recommended: true,
          description:
            "Loads the official Robbyant checkpoint ID directly from Hugging Face.",
        },
        {
          id: "local",
          label: "Local directory",
          soft: true,
          softReason:
            "Auto-detection verified on a local RoboTwin snapshot on H200. Confirm directory layout and lingbotvla_cli.yaml for custom local paths.",
          description:
            "Loads a local release root (or RoboTwin checkpoints/global_step_50000/hf_ckpt inside its release directory) with automatic pipeline detection.",
        },
      ],
    },
    {
      id: "request_type",
      title: "Request",
      scope: "request",
      default: "metadata",
      description:
        "Inspect camera keys, state width, and active precision at /v1/actions/metadata, or run a 1x1 HTTP JSON smoke check.",
      learnMore: "#3-api-usage",
      options: [
        {
          id: "metadata",
          label: "Metadata (GET)",
          recommended: true,
          description:
            "Queries camera names, required camera count, state and action dimensions, materialize_dtype, and cuda_graph capability.",
        },
        {
          id: "generate",
          label: "Smoke action (POST JSON)",
          verifiedWhen: (s) => {
            const eff =
              s.dit_precision === "auto"
                ? s.weights === "base"
                  ? "bf16"
                  : "fp32"
                : s.dit_precision
            return (
              s.hw === "h200" &&
              s.source === "hub" &&
              s.batching === "single" &&
              s.cuda_graph === "on" &&
              ((s.weights === "robotwin" && eff === "fp32") ||
                (s.weights === "base" && eff === "bf16"))
            )
          },
          description:
            "Synthetic 1x1 RGB JSON smoke test verifying the HTTP contract. Use the MessagePack or WebSocket clients in Section 3 for 256x256 robot frames.",
        },
      ],
    },
  ],

  commandBuilder: {
    defaultSelection: {
      hw: "h200",
      nodes: 1,
      gpus_per_node: 1,
      topology_mode: "auto",
      tp_size: 1,
      ulysses_degree: 1,
      ring_degree: 1,
    },
    resource: {
      limits: {
        nodes: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
        gpus_per_node: {
          min: 1,
          max: 1,
          disabledWhen: () => true,
          disabledValue: 1,
        },
      },
      verifiedRecipes: [
        {
          id: "h200-1gpu-robotwin-fp32",
          hw: "h200",
          nodes: 1,
          gpus_per_node: 1,
          tp_size: 1,
          ulysses_degree: 1,
          ring_degree: 1,
          default: true,
        },
      ],
      recommendedRecipe: (s) => ({
        id:
          s.hw === "h200"
            ? `h200-1gpu-${s.weights || "robotwin"}`
            : `${s.hw}-1gpu-derived`,
        hw: s.hw,
        nodes: 1,
        gpus_per_node: 1,
        tp_size: 1,
        ulysses_degree: 1,
        ring_degree: 1,
        dit_precision: "auto",
        batching: "single",
        cuda_graph: "on",
        source: "hub",
        unverified: s.hw !== "h200" ? true : undefined,
      }),
      autoTopology: () => ({ tp_size: 1, ulysses_degree: 1, ring_degree: 1 }),
      validateTopology: (s, t) => {
        const errors = []
        if (!config.supportedHardware.includes(s.hw)) {
          errors.push("Select a supported NVIDIA CUDA GPU for LingBot-VLA-2.0.")
        }
        if (
          Number(s.nodes) !== 1 ||
          Number(s.gpus_per_node) !== 1 ||
          Number(t.tp_size) !== 1 ||
          Number(t.ulysses_degree) !== 1 ||
          Number(t.ring_degree) !== 1
        ) {
          errors.push(
            "LingBot-VLA-2.0 requires monolithic inference on one GPU (1 node, 1 GPU, TP 1, SP 1, DP 1).",
          )
        }
        return errors
      },
    },
    resolveDeployment: (s) => {
      const resource = config.commandBuilder.resource
      const topology =
        s.topology_mode === "manual"
          ? {
              tp_size: Number(s.tp_size),
              ulysses_degree: Number(s.ulysses_degree),
              ring_degree: Number(s.ring_degree),
            }
          : resource.autoTopology(s)
      const errors = resource.validateTopology(s, topology)
      const hubModel =
        s.weights === "base"
          ? "robbyant/lingbot-vla-v2-6b"
          : "robbyant/lingbot-vla-v2-6b-robotwin"
      const modelArg =
        s.source === "local" ? "'{{LOCAL_MODEL_PATH}}'" : hubModel
      const effectivePrecision =
        s.dit_precision === "auto"
          ? s.weights === "base"
            ? "bf16"
            : "fp32"
          : s.dit_precision
      const flags = [`--model-path ${modelArg}`]
      if (effectivePrecision === "fp32") {
        flags.push("--dit-precision fp32")
      } else if (effectivePrecision === "fp32_strict") {
        flags.push("--dit-precision fp32", "--allow-cudnn-tf32 false")
      }
      if (s.batching === "multi4") {
        flags.push("--batching-max-size 4")
      } else if (s.batching === "multi4_delay5") {
        flags.push("--batching-max-size 4", "--batching-delay-ms 5")
      }
      if (s.cuda_graph === "off") {
        flags.push("--pipeline-config-path '{{EAGER_CONFIG}}'")
      }
      flags.push("--host {{HOST_IP}}", "--port {{PORT}}")

      const isMulti =
        s.batching === "multi4" || s.batching === "multi4_delay5"
      const serveVerified =
        errors.length === 0 &&
        s.hw === "h200" &&
        s.source === "hub" &&
        ((effectivePrecision === "bf16" || effectivePrecision === "fp32")
          ? !(isMulti && s.cuda_graph === "off")
          : effectivePrecision === "fp32_strict" &&
            s.weights === "robotwin" &&
            s.batching === "single" &&
            s.cuda_graph === "on")

      const requestVerified =
        serveVerified &&
        (s.request_type === "metadata" ||
          (s.request_type === "generate" &&
            s.batching === "single" &&
            s.cuda_graph === "on" &&
            ((s.weights === "robotwin" && effectivePrecision === "fp32") ||
              (s.weights === "base" && effectivePrecision === "bf16"))))

      const warnings = []
      if (s.hw !== "h200") {
        warnings.push(
          "End-to-end serving and latency benchmarks were measured on 1x NVIDIA H200. Other NVIDIA GPUs are unverified here.",
        )
      }
      if (s.weights === "robotwin" && effectivePrecision === "bf16") {
        warnings.push(
          "BF16 shifts RoboTwin actions relative to FP32 (MAE 0.0143, max 0.410 on H200). Use FP32 for RoboTwin task evaluation.",
        )
      }
      if (isMulti) {
        warnings.push(
          "Grouped batching changes floating-point accumulation across batch sizes (validate action quality on your workload before enabling).",
        )
      }

      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified: serveVerified && requestVerified,
        flags,
        builder: {
          topology,
          resolvedSettings: {
            dit_precision:
              s.dit_precision === "auto"
                ? effectivePrecision === "fp32"
                  ? "FP32 (checkpoint default)"
                  : "BF16 (checkpoint default)"
                : effectivePrecision === "fp32"
                  ? "FP32"
                  : effectivePrecision === "fp32_strict"
                    ? "FP32 strict (no TF32)"
                    : "BF16 (runtime default)",
            batching:
              s.batching === "multi4_delay5"
                ? "Batch 4, 5 ms delay"
                : s.batching === "multi4"
                  ? "Batch 4, 0 ms delay"
                  : "Single client (1)",
            cuda_graph: s.cuda_graph === "off" ? "Eager" : "Enabled (10 steps)",
            source: s.source === "local" ? "Local directory" : "Hugging Face",
          },
          topologySummary: "Single-GPU monolithic policy (TP 1, SP 1, DP 1)",
          errors,
          warnings,
          verification: {
            serve: errors.length
              ? "error"
              : serveVerified
                ? "verified"
                : "unverified",
            request: errors.length
              ? "error"
              : requestVerified
                ? "verified"
                : "unverified",
          },
        },
      }
    },
  },

  modelNames: { default: "robbyant/lingbot-vla-v2-6b-robotwin" },
  placeholders: {
    LOCAL_MODEL_PATH: {
      target: "command",
      label: "Local checkpoint directory",
      default: "/path/to/lingbot-vla-v2",
      showWhen: (s) => s.source === "local",
    },
    EAGER_CONFIG: {
      target: "command",
      label: "Eager pipeline config JSON",
      default: "/path/to/eager.json",
      showWhen: (s) => s.cuda_graph === "off",
    },
    HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  curl: (s) => {
    if (s.request_type === "generate") {
      const isBase = s.weights === "base"
      const cameras = isBase
        ? ["camera_top", "camera_wrist_left", "camera_wrist_right"]
        : ["cam_high", "cam_left_wrist", "cam_right_wrist"]
      const images = Object.fromEntries(cameras.map((c) => [c, [[[0, 0, 0]]]]))
      const state = Array.from({ length: isBase ? 55 : 14 }, () => 0)
      const body = {
        input: {
          task: "Stack the two blocks.",
          observation: { images, state },
        },
        parameters: { num_inference_steps: 10, seed: 42 },
      }
      return `curl -sS --fail-with-body -X POST http://{{CURL_HOST}}:{{CURL_PORT}}/v1/actions/generations \\
  -H 'Content-Type: application/json' \\
  -d '${JSON.stringify(body)}'`
    }
    return "curl -sS --fail http://{{CURL_HOST}}:{{CURL_PORT}}/v1/actions/metadata"
  },
  cells: [],
}
