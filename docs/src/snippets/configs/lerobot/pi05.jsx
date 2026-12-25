export const config = {
  modelName: "Pi0.5",
  github: { cookbookModel: "OpenPI/Pi0.5" },
  supportedHardware: ["h100", "h200", "b200", "rtx5090", "arc_b"],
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
      title: "Checkpoint",
      default: "base",
      description: "Match the camera keys and state to the robot. The sample observation changes with the checkpoint.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "base", label: "Base", subtitle: "3 cameras, 50 x 32 actions" },
        { id: "libero", label: "LIBERO", subtitle: "2 cameras, 50 x 7 actions" },
      ],
    },
    {
      id: "batching",
      title: "Request batching",
      scope: "serve",
      default: "default",
      description: "Group concurrent observations without waiting for more requests. Grouped results can differ slightly.",
      learnMore: "#3-1-serving-several-robots",
      options: [
        { id: "default", label: "Runtime default" },
        { id: "grouped", label: "Several robots", flags: ["--batching-max-size 8", "--batching-delay-ms 0"] },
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
      hw: "h100", nodes: 1, gpus_per_node: 1,
      topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1,
    },
    resource: {
      limits: {
        nodes: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
        gpus_per_node: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
      },
      verifiedRecipes: [
        { id: "arc_b-base", hw: "arc_b", weights: "base", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1, default: true },
        { id: "arc_b-libero", hw: "arc_b", weights: "libero", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
      ],
      autoTopology: () => ({ tp_size: 1, ulysses_degree: 1, ring_degree: 1 }),
      validateTopology: (s, t) => {
        const errors = [];
        if (!config.supportedHardware.includes(s.hw)) errors.push("Select a listed GPU.");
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
        && ["base", "libero"].includes(s.weights || "base")
        && (!s.batching || s.batching === "default");
      const status = errors.length ? "error" : verified ? "verified" : "unverified";
      const model = s.weights === "libero" ? "lerobot/pi05_libero_base" : config.modelNames.default;
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified,
        flags: [
          `--model-path ${model}`, "--model-type diffusion",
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
  modelNames: { default: "lerobot/pi05_base" },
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

frame = [[[0, 0, 0]] * 224] * 224
cameras = ${s.weights === "libero" ? '["image", "image2"]' : '["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]'}
state = [0.0] * ${s.weights === "libero" ? 8 : 32}
observation = {"images": {key: frame for key in cameras}, "state": state}
print(json.dumps({"input": {"task": "Pick up the block", "observation": observation}}))
PY`;
  },
  cells: [],
};
