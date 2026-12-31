export const config = {
  modelName: "RDT2-FM",
  github: { cookbookModel: "RDT/RDT2-FM" },
  supportedHardware: ["rtxpro6000"],
  hardware: [
    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
  ],
  runModes: () => ["python"],
  showPlaygroundLink: false,
  matchDims: [],
  overlayDims: [
    {
      id: "precision",
      title: "Precision",
      scope: "serve",
      default: "bf16",
      description: "BF16 matches the official inferencer's default. FP32 uses about twice the GPU memory.",
      learnMore: "#3-start-the-policy-server",
      options: [
        { id: "bf16", label: "BF16" },
        { id: "fp32", label: "FP32", flags: ["--dit-precision fp32"] },
      ],
    },
    {
      id: "batching",
      title: "Request batching",
      scope: "serve",
      default: "default",
      description: "Group requests whose prompts tokenize to the same length. Batch shape changes BF16 rounding.",
      learnMore: "#3-start-the-policy-server",
      options: [
        { id: "default", label: "Runtime default" },
        { id: "grouped", label: "Several clients", flags: ["--batching-max-size 4"] },
      ],
    },
    {
      id: "request_type",
      title: "Request",
      scope: "request",
      default: "generate",
      description: "Test the action API with blank camera frames, or inspect the loaded policy. Never execute synthetic actions on a robot.",
      learnMore: "#4-request-actions",
      options: [
        { id: "generate", label: "Sample observation" },
        { id: "metadata", label: "Policy metadata" },
      ],
    },
  ],
  commandBuilder: {
    defaultSelection: {
      hw: "rtxpro6000", nodes: 1, gpus_per_node: 1,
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
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified: false,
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
  modelNames: { default: "robotics-diffusion-transformer/RDT2-FM" },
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

frame = [[[0, 0, 0]] * 384] * 384
cameras = ["left_stereo", "right_stereo"]
state = [0.0] * 20
observation = {"images": {key: frame for key in cameras}, "state": state}
print(json.dumps({"input": {"task": "Pick up the apple.", "observation": observation}}))
PY`;
  },
  cells: [],
};
