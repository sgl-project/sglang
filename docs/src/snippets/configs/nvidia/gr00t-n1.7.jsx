export const config = {
  modelName: "GR00T N1.7",
  github: { cookbookModel: "GR00T/GR00T-N1.7" },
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
      id: "request_type",
      title: "Request",
      scope: "request",
      default: "generate",
      description: "Test the action API with blank DROID camera frames, or inspect the loaded policy. Never execute synthetic actions on a robot.",
      learnMore: "#4-api-usage",
      options: [
        { id: "generate", label: "Sample observation" },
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
      const status = errors.length ? "error" : "verified";
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified: errors.length === 0,
        flags: [
          `--model-path ${config.modelNames.default}`, "--model-type diffusion",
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
  modelNames: { default: "nvidia/GR00T-N1.7-3B" },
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

frame = [[[0, 0, 0]] * 320] * 240
video = {key: [frame, frame] for key in ["exterior_image_1_left", "wrist_image_left"]}
state = {"eef_9d": [0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
         "gripper_position": [0.0], "joint_position": [0.0] * 7}
observation = {"video": video, "state": state}
print(json.dumps({"input": {"task": "Pick up the block", "observation": observation},
                  "parameters": {"embodiment_tag": "oxe_droid_relative_eef_relative_joint"}}))
PY`;
  },
  cells: [],
};
