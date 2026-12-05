export const config = {
  github: { cookbookModel: "GensPI/Vidu-S3" },
  modelName: "Vidu S3",
  supportedHardware: ["rtx5090"],
  hardware: [{ id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "blackwell" }],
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
    defaultSelection: { hw: "rtx5090", nodes: 1, gpus_per_node: 4, topology_mode: "auto", tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
    resource: {
      limits: { nodes: { min: 1, max: 1 }, gpus_per_node: { min: 4, max: 4 } },
      verifiedRecipes: [{ id: "rtx5090-offline", default: true, hw: "rtx5090", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 }],
      autoTopology: () => ({ tp_size: 1, ulysses_degree: 4, ring_degree: 1 }),
      validateTopology: (s, t) => Number(s.nodes) === 1 && Number(s.gpus_per_node) === 4 &&
        Number(t.tp_size) === 1 && Number(t.ulysses_degree) === 4 && Number(t.ring_degree) === 1
          ? [] : ["Choose the four-GPU topology for this recipe."],
    },
    resolveDeployment: (s) => {
      const t = s.topology_mode === "manual" ? s : { tp_size: 1, ulysses_degree: 4, ring_degree: 1 };
      const errors = Number(s.nodes) === 1 && Number(s.gpus_per_node) === 4 &&
        Number(t.tp_size) === 1 && Number(t.ulysses_degree) === 4 && Number(t.ring_degree) === 1
        ? [] : ["Choose the four-GPU topology for this recipe."];
      const flags = [
        '--model-path "${MODEL_PATH:-GensPI/Vidu-S3}"', "--model-variant " + s.weights,
        "--num-gpus 4", "--dit-cpu-offload true", "--attention-backend torch_sdpa",
        "--warmup-mode off", "--host {{HOST_IP}}", "--port {{PORT}}",
      ];
      const verified = s.hw === "rtx5090" && !errors.length;
      return { match: { hw: s.hw }, nnodes: 1, verified, flags,
        builder: { topology: t, topologySummary: "Four GPUs on one host",
          errors, warnings: [], verification: { serve: verified ? "verified" : "error", request: verified ? "verified" : "error" } } };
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
