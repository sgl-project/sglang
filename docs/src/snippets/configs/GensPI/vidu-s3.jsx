export const config = {
  github: { cookbookModel: "GensPI/Vidu-S3" },
  modelName: "Vidu S3",
  supportedHardware: ["b300", "b200", "h200", "rtxpro6000", "rtx5090"],
  hardware: [
    { id: "b300", label: "B300", vram: "288GB", vendor: "blackwell" },
    { id: "b200", label: "B200", vram: "180GB", vendor: "blackwell" },
    { id: "h200", label: "H200", vram: "141GB", vendor: "hopper" },
    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
    { id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "blackwell" },
  ],
  groupHardware: false,
  matchDims: [],
  modelNames: { default: "GensPI/Vidu-S3" },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  runModes: ["python"],
  showPlaygroundLink: false,
  overlayDims: [{
    id: "weights", title: "Model variant", scope: "base", default: "editing-mini",
    description: "Each backbone loads its task's high-resolution refiner.",
    options: [
      { id: "editing-mini", label: "Editing Mini" },
      { id: "editing-pro", label: "Editing Pro" },
      { id: "avatar-mini", label: "Avatar Mini" },
      { id: "avatar-pro", label: "Avatar Pro" },
    ],
  }],
  commandBuilder: {
    defaultSelection: { hw: "b300", nodes: 1, gpus_per_node: 1, topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
    resource: {
      limits: {
        nodes: { min: 1, max: 1 },
        gpus_per_node: {
          min: 1, max: 4,
          allowedValues: (s) => s.weights?.endsWith("-pro") ? (s.hw === "h200" ? [1, 2, 4] : [4]) : (["rtx5090", "rtxpro6000"].includes(s.hw) ? [1] : [1, 4]),
        },
      },
      verifiedRecipes: [
        { id: "b300-mini", default: true, hw: "b300", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
        { id: "b200-mini", default: true, hw: "b200", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
        { id: "b300-pro", hw: "b300", weights: "editing-pro", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
        { id: "b300-mini-four", hw: "b300", weights: "editing-mini", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
        { id: "h200-mini", hw: "h200", weights: "editing-mini", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
        { id: "h200-pro", hw: "h200", weights: "editing-pro", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
        { id: "rtxpro6000-mini", hw: "rtxpro6000", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
        { id: "rtx5090-mini", hw: "rtx5090", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
      ],
      autoTopology: (s) => ({ tp_size: 1, ulysses_degree: Number(s.gpus_per_node), ring_degree: 1 }),
      validateTopology: (s, t) => {
        const gpus = Number(s.gpus_per_node);
        const allowed = config.commandBuilder.resource.limits.gpus_per_node.allowedValues(s);
        if (Number(s.nodes) !== 1 || !allowed.includes(gpus) || Number(t.tp_size) !== 1 ||
            Number(t.ulysses_degree) !== gpus || Number(t.ring_degree) !== 1) {
          return ["Use one host with " + allowed.join(" or ") + " GPUs and automatic topology."];
        }
        return [];
      },
    },
    resolveDeployment: (s) => {
      const resource = config.commandBuilder.resource;
      const t = s.topology_mode === "manual" ? s : resource.autoTopology(s);
      const errors = resource.validateTopology(s, t);
      const gpus = Number(s.gpus_per_node);
      const flags = [
        '--model-path "${MODEL_PATH:-GensPI/Vidu-S3}"',
        "--model-variant " + s.weights,
        ...(gpus > 1 ? ["--num-gpus " + gpus] : []),
        ...(s.hw === "rtx5090" ? ["--text-encoder-cpu-offload true"] : []),
        ...(s.hw === "b300" ? [] : ["--attention-backend " + (s.hw === "h200" ? "fa" : "torch_sdpa")]),
        "--warmup-mode off", "--host {{HOST_IP}}", "--port {{PORT}}",
      ];
      const verified = errors.length === 0 && (s.hw === "b300" || (s.hw === "b200" && gpus === 1) || s.hw === "h200" ||
        (s.hw === "rtxpro6000" && s.weights.endsWith("-mini")) || (s.hw === "rtx5090" && s.weights === "editing-mini"));
      const status = errors.length ? "error" : verified ? "verified" : "unverified";
      return { match: { hw: s.hw }, nnodes: 1, verified, flags,
        builder: { topology: t, topologySummary: gpus + (gpus === 1 ? " GPU" : " GPUs") + " on one host",
          errors, warnings: [], verification: { serve: status, request: status } } };
    },
  },
  curl: (s) => {
    const avatar = s.weights.startsWith("avatar-");
    const file = avatar ? "avatar_example_prompt.json" : "editing_example_prompt.txt";
    const media = avatar
      ? '{input_reference: ($assets + "/avatar_example_image.png"), audio_path: ($assets + "/avatar_example_audio.wav")}'
      : '{video_path: ($assets + "/editing_example_source.mp4"), reference_images: [($assets + "/editing_example_ref_img.png")]}';
    return `jq -n --rawfile prompt "$ASSETS/${file}" --arg assets "$ASSETS" '${media} + {prompt: $prompt, num_frames: ${avatar ? 49 : 48}, seed: 42}' | curl -sS http://{{CURL_HOST}}:{{CURL_PORT}}/v1/videos -H 'Content-Type: application/json' --data-binary @-`;
  },
  cells: [],
};
