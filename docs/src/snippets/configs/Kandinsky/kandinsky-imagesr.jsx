const topology = { tp_size: 1, ulysses_degree: 1, ring_degree: 1 };
const defaultSelection = {
  hw: "h100",
  nodes: 1,
  gpus_per_node: 1,
  topology_mode: "auto",
  ...topology,
};
const validateTopology = (s, t) => {
  const singleGpu = s.hw === "h100" && Number(s.nodes) === 1 && Number(s.gpus_per_node) === 1;
  const serial = Object.keys(topology).every((key) => Number(t[key]) === 1);
  return singleGpu && serial ? [] : ["This recipe uses one H100 with all parallel degrees set to 1."];
};

export const config = {
  modelName: "Kandinsky ImageSR 2.0",
  supportedHardware: ["h100"],
  groupHardware: false,
  matchDims: [],
  overlayDims: [
    {
      id: "placement", title: "Weight placement", scope: "serve", default: "resident",
      description: "Layerwise offload uses host RAM and transfers weights during inference.",
      options: [
        { id: "resident", label: "Resident" },
        { id: "offload", label: "Layerwise offload", flags: ["--layerwise-offload-components all"] },
      ],
    },
    {
      id: "scale", title: "Upscale factor", scope: "request", default: "4",
      description: "Scale both dimensions of the source image.",
      options: [{ id: "1", label: "1×" }, { id: "2", label: "2×" }, { id: "4", label: "4×" }],
    },
    {
      id: "creativity", title: "Creativity", scope: "request", kind: "number",
      min: 0, max: 8, default: 4, unit: "of 8", options: [],
      description: "Higher levels give the model more freedom to change details.",
    },
  ],
  commandBuilder: {
    defaultSelection,
    resource: {
      limits: { nodes: { min: 1, max: 1 }, gpus_per_node: { min: 1, max: 1 } },
      verifiedRecipes: [
        { ...defaultSelection, id: "h100-sdpa", placement: "resident", default: true },
      ],
      autoTopology: () => topology,
      validateTopology,
    },
    resolveDeployment: (s) => {
      const selectedTopology = s.topology_mode === "manual"
        ? Object.fromEntries(Object.keys(topology).map((key) => [key, Number(s[key])]))
        : topology;
      const errors = validateTopology(s, selectedTopology);
      const served = errors.length === 0 && s.placement === "resident";
      const verifiedCreativity = String(s.scale) === "2" ? 3 : 4;
      const requested = served && ["1", "2", "4"].includes(String(s.scale)) && Number(s.creativity) === verifiedCreativity;
      return {
        match: { hw: s.hw }, nnodes: 1, verified: requested,
        flags: [
          "--model-path {{MODEL_NAME}}", "--num-gpus 1", "--performance-mode speed",
          "--attention-backend torch_sdpa", "--warmup-mode off", "--host {{HOST_IP}}", "--port {{PORT}}",
        ],
        builder: {
          topology: selectedTopology,
          topologySummary: "TP 1, Ulysses 1, Ring 1",
          errors, warnings: [],
          verification: {
            serve: errors.length ? "error" : served ? "verified" : "unverified",
            request: errors.length ? "error" : requested ? "verified" : "unverified",
          },
        },
      };
    },
  },
  modelNames: { default: "kandinskylab/Kandinsky-ImageSR-2.0" },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
    INPUT_IMAGE: { target: "curl", label: "Input image on the client", default: "input.png" },
  },
  curl: (s) => [
    'curl -sS --fail-with-body "http://{{CURL_HOST}}:{{CURL_PORT}}/v1/images/edits"',
    '-F "model={{MODEL_NAME}}"',
    '-F "image=@{{INPUT_IMAGE}}"',
    '-F "prompt=Restore and upscale the image"',
    `-F upscale_factor=${s.scale}`,
    `-F creativity=${s.creativity}`,
    "-F seed=8888 -F response_format=b64_json",
  ].join(" \\\n  "),
  runModes: ["python"],
  showPlaygroundLink: false,
  cells: [],
};
