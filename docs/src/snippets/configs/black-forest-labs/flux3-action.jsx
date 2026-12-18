export const config = {
  modelName: "FLUX 3 Action",
  github: { cookbookModel: "FLUX/FLUX-3-Action" },
  supportedHardware: ["h200", "h100", "b200", "rtx5090", "arc_b"],
  hardware: [
    { id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "consumer" },
    { id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" },
  ],
  groupHardware: false,
  runModes: () => ["python"],
  showPlaygroundLink: false,
  matchDims: [],
  overlayDims: [
    {
      id: "weights",
      scope: "base",
      title: "DROID variant",
      default: "base",
      description: "Distillation removes guidance or reduces the step count. FP8 rowwise saves memory but can be slower on H200.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "base", label: "Base", subtitle: "4 steps, CFG" },
        { id: "fp8r", label: "Base FP8", subtitle: "4 steps, CFG", disabled: (s) => s.hw === "arc_b", disableReason: "FP8r is not supported on Intel Arc B-Series (BMG)." },
        { id: "gd", label: "Guidance distilled", subtitle: "4 steps" },
        { id: "gd-fp8r", label: "Guidance distilled FP8", subtitle: "4 steps", disabled: (s) => s.hw === "arc_b", disableReason: "FP8r is not supported on Intel Arc B-Series (BMG)." },
        { id: "sd", label: "Step distilled", subtitle: "1 step" },
        { id: "sd-fp8r", label: "Step distilled FP8", subtitle: "1 step", disabled: (s) => s.hw === "arc_b", disableReason: "FP8r is not supported on Intel Arc B-Series (BMG)." },
      ],
    },
    {
      id: "placement",
      title: "Layerwise offload",
      scope: "serve",
      default: "auto",
      description: "Stream layers from host memory if the policy does not fit. This saves VRAM at the cost of latency.",
      learnMore: "#3-model-deployment",
      options: [
        { id: "auto", label: "Runtime default" },
        { id: "dit", label: "DiT only", flags: ["--layerwise-offload-components dit"] },
        { id: "all", label: "All components", flags: ["--layerwise-offload-components all"] },
      ],
    },
    {
      id: "request_type",
      title: "Request",
      scope: "request",
      default: "generate",
      description: "Test the action API with blank camera frames, or inspect the loaded policy. Never execute synthetic actions on a robot.",
      learnMore: "#4-api-usage",
      options: [
        { id: "generate", label: "Sample observation" },
        { id: "metadata", label: "Policy metadata" },
      ],
    },
  ],
  commandBuilder: {
    defaultSelection: {
      hw: "h200", nodes: 1, gpus_per_node: 1,
      topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1,
    },
    resource: {
      limits: {
        nodes: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
        gpus_per_node: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
      },
      verifiedRecipes: [
        { id: "arc_b-base", hw: "arc_b", weights: "base", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1, default: true },
      ],
      autoTopology: () => ({ tp_size: 1, ulysses_degree: 1, ring_degree: 1 }),
      validateTopology: (s, t) => {
        const errors = [];
        if (!config.supportedHardware.includes(s.hw)) errors.push("Select a listed GPU.");
        if (s.hw === "arc_b" && String(s.weights).endsWith("fp8r")) {
          errors.push("FP8r packages require an SM89+ NVIDIA GPU.");
        }
        if ([s.nodes, s.gpus_per_node, t.tp_size, t.ulysses_degree, t.ring_degree].some((n) => Number(n) !== 1)) {
          errors.push("This quick start uses one GPU with TP and SP set to 1.");
        }
        return errors;
      },
    },
    resolveDeployment: (s) => {
      const resource = config.commandBuilder.resource;
      const topology = s.topology_mode === "manual"
        ? { tp_size: Number(s.tp_size), ulysses_degree: Number(s.ulysses_degree), ring_degree: Number(s.ring_degree) }
        : resource.autoTopology(s);
      const errors = resource.validateTopology(s, topology);
      const verified = errors.length === 0
        && s.hw === "arc_b"
        && (!s.weights || s.weights === "base")
        && (!s.placement || s.placement === "auto");
      const status = errors.length ? "error" : verified ? "verified" : "unverified";
      const model = config.modelNames.default;
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified,
        flags: [
          `--model-path ${model}`, "--model-type diffusion",
          ...(s.weights === "base" ? [] : [`--model-variant ${s.weights}`]),
          "--host {{HOST_IP}}", "--port {{PORT}}",
        ],
        builder: {
          topology, topologySummary: "Single GPU (TP 1, SP 1)",
          errors, warnings: [],
          verification: { serve: status, request: status },
        },
      };
    },
  },
  modelNames: { default: "black-forest-labs/flux-3-action-droid" },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  curl: (s) => {
    const url = "http://{{CURL_HOST}}:{{CURL_PORT}}/v1/actions";
    if (s.request_type === "metadata") return `curl -sS --fail-with-body ${url}/metadata`;
    return `python3 - <<'PY' | curl -sS --fail-with-body ${url}/generations \\
  -H 'Content-Type: application/json' --data-binary @-
import json

frame = [[[0, 0, 0]] * 640] * 360
cameras = ["wrist", "left", "right"]
state = [0.0] * 8
observation = {"images": {key: frame for key in cameras}, "state": state}
print(json.dumps({"input": {"task": "Pick up the block", "observation": observation}}))
PY`;
  },
  cells: [],
};
