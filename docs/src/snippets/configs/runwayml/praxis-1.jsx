export const config = {
  modelName: "Praxis-1",
  github: { cookbookModel: "Runway/Praxis-1" },
  supportedHardware: ["h100", "h200", "b200"],
  groupHardware: false,
  runModes: () => ["python"],
  showPlaygroundLink: false,
  matchDims: [],
  overlayDims: [
    {
      id: "weights",
      scope: "base",
      title: "Checkpoint",
      default: "droid",
      description: "Choose the arm and camera layout. Each sample starts a new episode with one frame per view.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "droid", label: "DROID", subtitle: "Single arm, 24 x 13 actions" },
        { id: "yam", label: "YAM", subtitle: "Two arms, 24 x 26 actions" },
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
      hw: "h100", nodes: 1, gpus_per_node: 1,
      topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1,
    },
    resource: {
      limits: {
        nodes: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
        gpus_per_node: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
      },
      verifiedRecipes: [],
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
      const status = errors.length ? "error" : "unverified";
      const model = s.weights === "yam" ? "runwayml/praxis-1-yam-lerobot" : config.modelNames.default;
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified: false,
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
  modelNames: { default: "runwayml/praxis-1-droid-lerobot" },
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

frame = {"dtype": "uint8", "shape": [1, ${s.weights === "yam" ? 260 : 234}, 416, 3],
         "values": [0] * (${s.weights === "yam" ? 260 : 234} * 416 * 3)}
cameras = ${s.weights === "yam" ? '["exterior", "wrist_left", "wrist_right"]' : '["exterior", "wrist"]'}
arm = [0.4, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 0.0]
state = [${s.weights === "yam" ? "arm + arm" : "arm"}]
observation = {"images": {key: frame for key in cameras}, "state": state}
print(json.dumps({"input": {"task": "Pick up the block", "observation": observation}}))
PY`;
  },
  cells: [],
};
