// Checkpoints served end to end on an A100: class, patch and metadata requests.
const VERIFIED_WEIGHTS = [
  "vits16-pretrain-lvd1689m",
  "vits16plus-pretrain-lvd1689m",
  "vitb16-pretrain-lvd1689m",
  "vitl16-pretrain-lvd1689m",
  "vith16plus-pretrain-lvd1689m",
  "vit7b16-pretrain-lvd1689m",
  "vitl16-pretrain-sat493m",
  "vit7b16-pretrain-sat493m",
];

export const config = {
  modelName: "DINOv3",
  github: { cookbookModel: "Meta/DINOv3" },
  supportedHardware: ["a100"],
  runModes: () => ["python"],
  showPlaygroundLink: false,
  matchDims: [],
  overlayDims: [
    {
      id: "weights",
      scope: "base",
      title: "Checkpoint",
      default: "vitb16-pretrain-lvd1689m",
      description: "Choose the encoder size. Larger encoders return longer feature vectors.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "vits16-pretrain-lvd1689m", label: "ViT-S", subtitle: "384 values" },
        { id: "vits16plus-pretrain-lvd1689m", label: "ViT-S+", subtitle: "384 values" },
        { id: "vitb16-pretrain-lvd1689m", label: "ViT-B", subtitle: "768 values" },
        { id: "vitl16-pretrain-lvd1689m", label: "ViT-L", subtitle: "1024 values" },
        { id: "vith16plus-pretrain-lvd1689m", label: "ViT-H+", subtitle: "1280 values" },
        { id: "vit7b16-pretrain-lvd1689m", label: "ViT-7B", subtitle: "4096 values" },
        { id: "vitl16-pretrain-sat493m", label: "ViT-L satellite", subtitle: "1024 values" },
        { id: "vit7b16-pretrain-sat493m", label: "ViT-7B satellite", subtitle: "4096 values" },
      ],
    },
    {
      id: "request_type",
      title: "Request",
      scope: "request",
      default: "cls",
      description: "Get one vector per image, one vector per patch, or the feature sizes and request limits.",
      learnMore: "#4-feature-api",
      options: [
        { id: "cls", label: "Class token" },
        { id: "patch", label: "Patch features" },
        { id: "metadata", label: "Metadata" },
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
      verifiedRecipes: VERIFIED_WEIGHTS.map((weights) => ({
        id: `a100-${weights}`, hw: "a100", nodes: 1, gpus_per_node: 1, weights,
        topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1,
      })),
      autoTopology: () => ({ tp_size: 1, ulysses_degree: 1, ring_degree: 1 }),
      validateTopology: (s, t) => {
        const errors = [];
        if (!config.supportedHardware.includes(s.hw)) errors.push("Select a listed GPU.");
        if ([s.nodes, s.gpus_per_node, t.tp_size, t.ulysses_degree, t.ring_degree].some((n) => Number(n) !== 1)) {
          errors.push("DINOv3 runs on one GPU with TP and SP set to 1.");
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
      const verified = !errors.length && VERIFIED_WEIGHTS.includes(s.weights);
      const status = errors.length ? "error" : verified ? "verified" : "unverified";
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified,
        flags: [
          `--model-path facebook/dinov3-${s.weights}`, "--model-type diffusion",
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
  modelNames: { default: "facebook/dinov3-vitb16-pretrain-lvd1689m" },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  curl: (s) => {
    const url = "http://{{CURL_HOST}}:{{CURL_PORT}}/v1/features";
    if (s.request_type === "metadata") return `curl -sS --fail-with-body ${url}/metadata`;
    return `curl -sS --fail-with-body ${url}/extractions \\
  -H 'Content-Type: application/json' \\
  -d '{"images": ["https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png"], "parameters": {"outputs": ["${s.request_type}"]}}'`;
  },
  cells: [],
};
