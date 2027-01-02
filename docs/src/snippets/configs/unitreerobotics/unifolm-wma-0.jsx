export const config = {
  modelName: "UnifoLM-WMA-0",
  github: { cookbookModel: "Unitree/UnifoLM-WMA-0" },
  supportedHardware: ["a100", "xpu"],
  hardware: [
    { id: "a100", label: "A100", vram: "40GB", vendor: "ampere" },
    { id: "xpu", label: "Intel GPU (XPU)", vram: "GPU", vendor: "intel" },
  ],
  runModes: () => ["python"],
  showPlaygroundLink: false,
  matchDims: [],
  overlayDims: [
    {
      id: "precision",
      scope: "serve",
      title: "Precision",
      default: "fp32",
      description: "bf16 uses less memory and changes the actions a little.",
      learnMore: "#3-2-server-settings",
      options: [
        { id: "fp32", label: "FP32", subtitle: "checkpoint precision", recommended: true },
        { id: "bf16", label: "BF16", flags: ["--dit-precision bf16"] },
      ],
    },
    {
      id: "request_type",
      scope: "request",
      title: "Request",
      default: "policy",
      description: "Blank camera frames and zeros in the model's [-1, 1] units. Never execute synthetic actions on a robot.",
      learnMore: "#4-request-examples",
      options: [
        { id: "policy", label: "Policy" },
        { id: "simulation", label: "Simulation" },
        { id: "metadata", label: "Policy metadata" },
      ],
    },
  ],
  commandBuilder: {
    defaultSelection: {
      hw: "a100", nodes: 1, gpus_per_node: 1,
      topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1,
    },
    resource: {
      limits: {
        nodes: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
        gpus_per_node: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
      },
      verifiedRecipes: ["a100", "xpu"].map((hw) => (
        { id: `${hw}-single`, hw, nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1, default: true }
      )),
      autoTopology: () => ({ tp_size: 1, ulysses_degree: 1, ring_degree: 1 }),
      validateTopology: (s, t) => {
        const errors = [];
        if (!config.supportedHardware.includes(s.hw)) errors.push("Select a listed GPU.");
        if ([s.nodes, s.gpus_per_node, t.tp_size, t.ulysses_degree, t.ring_degree].some((n) => Number(n) !== 1)) {
          errors.push("UnifoLM-WMA-0 runs on one GPU per replica, with TP and SP set to 1.");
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
      const status = errors.length ? "error" : "verified";
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified: errors.length === 0,
        flags: [
          "--model-path {{MODEL_NAME}}", "--model-type diffusion",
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
  modelNames: { default: "unitreerobotics/UnifoLM-WMA-0-Dual" },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  curl: (s) => {
    const url = "http://{{CURL_HOST}}:{{CURL_PORT}}/v1/actions";
    if (s.request_type === "metadata") return `curl -sS --fail-with-body ${url}/metadata`;
    const simulation = s.request_type === "simulation";
    return `python3 - <<'PY' | curl -sS --fail-with-body ${url}/generations \\
  -H 'Content-Type: application/json' --data-binary @-
import json

frame = [[[0, 0, 0]] * 512] * 320
observation = {"video": {"top": [frame, frame]}, "state": [[0.0] * 16] * 2}
parameters = {"embodiment_tag": "normalized"}
${simulation ? `observation["action"] = [[0.0] * 16] * 16
parameters["action_mode"] = "forward_dynamics"
` : ""}print(json.dumps({"input": {"task": "Pick up the block", "observation": observation}, "parameters": parameters}))
PY`;
  },
  cells: [],
};
