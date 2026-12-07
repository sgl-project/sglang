const single5090Mini = (s) =>
  s.hw === "rtx5090" && Number(s.gpus_per_node) === 1 && s.weights.endsWith("-mini");

const rtxPro6000Mini = (s) =>
  s.hw === "rtxpro6000" && [1, 2].includes(Number(s.gpus_per_node)) && s.weights.endsWith("-mini");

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
  }, {
    id: "saving", title: "MP4 saving", scope: "serve", default: "inline",
    description: "Background saving lets the scheduler start another request while it encodes and writes a completed video. Restart the server after changing this setting.",
    options: [
      { id: "inline", label: "Synchronous" },
      { id: "background", label: "Background", flags: ["--async-output-save"],
        verifiedWhen: (s) => single5090Mini(s) ||
          (s.hw === "b300" && Number(s.gpus_per_node) === 4 && s.weights.startsWith("avatar-")) },
    ],
  }, {
    id: "quality", title: "Inference quality", scope: "request", default: "exact",
    description: "Exact reproduces the native recipe. High enables approximate kernels, including SageAttention2 in the refiner when its SM120 extension is installed.",
    options: [
      { id: "exact", label: "Exact" },
      { id: "lossless", label: "Lossless", verifiedWhen: (s) =>
        rtxPro6000Mini(s) || (s.hw === "b300" && Number(s.gpus_per_node) === 1 && s.weights.endsWith("-mini")) },
      { id: "high", label: "High", verifiedWhen: (s) =>
        rtxPro6000Mini(s) || (s.hw === "rtxpro6000" && Number(s.gpus_per_node) === 1 && s.weights === "editing-pro") },
    ],
  }, {
    id: "media", title: "Input files", scope: "request", default: "paths",
    description: "Use server paths when the GPU host can read your files. Upload files to send them from the client machine.",
    options: [
      { id: "paths", label: "Server paths" },
      { id: "upload", label: "Upload files", verifiedWhen: (s) => single5090Mini(s) ||
        (s.hw === "rtxpro6000" && Number(s.gpus_per_node) === 1 && s.weights.endsWith("-mini")) },
    ],
  }],
  commandBuilder: {
    defaultSelection: { hw: "b300", nodes: 1, gpus_per_node: 1, topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
    resource: {
      limits: {
        nodes: { min: 1, max: 1 },
        gpus_per_node: {
          min: 1, max: 4,
          disabledWhen: (s) => s.hw === "rtxpro6000" && s.weights?.endsWith("-pro"),
          disabledValue: 1,
          allowedValues: (s) => {
            if (s.hw === "rtxpro6000") return s.weights?.endsWith("-mini") ? [1, 2] : [1];
            if (s.hw === "rtx5090") return s.weights?.endsWith("-pro") ? [4] : [1, 4];
            return [1, 2, 4];
          },
        },
      },
      verifiedRecipes: [
        { id: "b300-mini", default: true, hw: "b300", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
        { id: "b200-mini", default: true, hw: "b200", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
        { id: "rtxpro6000-mini", default: true, hw: "rtxpro6000", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
        { id: "rtxpro6000-mini-two", hw: "rtxpro6000", weights: "editing-mini", nodes: 1, gpus_per_node: 2, tp_size: 1, ulysses_degree: 2, ring_degree: 1 },
        { id: "rtx5090-mini", default: true, hw: "rtx5090", weights: "editing-mini", nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1 },
        { id: "b300-pro", hw: "b300", weights: "editing-pro", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
        { id: "b300-mini-four", hw: "b300", weights: "editing-mini", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
        { id: "h200-mini", hw: "h200", weights: "editing-mini", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
        { id: "h200-pro", hw: "h200", weights: "editing-pro", nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 4, ring_degree: 1 },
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
        '--model-path "${MODEL_PATH:-GensPI/Vidu-S3}"', "--revision 21b5036cd7c5d8834fab0d92f737c15ac1de0ccd",
        "--model-variant " + s.weights,
        ...(gpus > 1 ? ["--num-gpus " + gpus] : []),
        ...((s.hw === "rtx5090" || (s.hw === "rtxpro6000" && s.weights.endsWith("-pro"))) ? ["--dit-cpu-offload true"] : []),
        "--attention-backend " + (s.hw === "h200" ? "fa" : "torch_sdpa"), "--warmup-mode off", "--host {{HOST_IP}}", "--port {{PORT}}",
      ];
      const mini = s.weights.endsWith("-mini");
      const verified = errors.length === 0 && (
        s.hw === "h200" || (s.hw === "b300" && (mini || gpus === 1 || gpus === 4)) ||
        (["b200", "rtx5090"].includes(s.hw) && mini && gpus === 1) ||
        (s.hw === "rtxpro6000" && (mini || (gpus === 1 && s.weights === "editing-pro")))
      );
      const status = errors.length ? "error" : verified ? "verified" : "unverified";
      return { match: { hw: s.hw }, nnodes: 1, verified, flags,
        builder: { topology: t, topologySummary: gpus + (gpus === 1 ? " GPU" : " GPUs") + " on one host",
          errors, warnings: [], verification: { serve: status, request: status } } };
    },
  },
  curl: (s) => {
    const avatar = s.weights.startsWith("avatar-");
    const file = avatar ? "avatar_example_prompt.json" : "editing_example_prompt.txt";
    const endpoint = "http://{{CURL_HOST}}:{{CURL_PORT}}/v1/videos";
    const frames = avatar ? 49 : 48;
    const quality = ["lossless", "high"].includes(s.quality) ? s.quality : null;
    if (s.media === "upload") {
      const files = avatar ? [
        '-F "input_reference=@$ASSETS/avatar_example_image.png"',
        '-F "audio_reference=@$ASSETS/avatar_example_audio.wav"',
      ] : [
        '-F "video_reference=@$ASSETS/editing_example_source.mp4"',
        '-F "reference_image_files=@$ASSETS/editing_example_ref_img.png"',
      ];
      return [
        "curl -fsS " + endpoint,
        `-F "prompt=<$ASSETS/${file}"`,
        ...files,
        ...(quality ? ["-F quality=" + quality] : []),
        `-F num_frames=${frames} -F seed=42`,
      ].join(" \\\n  ");
    }
    const media = avatar
      ? '{input_reference: ($assets + "/avatar_example_image.png"), audio_path: ($assets + "/avatar_example_audio.wav")}'
      : '{video_path: ($assets + "/editing_example_source.mp4"), reference_images: [($assets + "/editing_example_ref_img.png")]}';
    const qualityField = quality ? `, quality: "${quality}"` : "";
    return `jq -n --rawfile prompt "$ASSETS/${file}" --arg assets "$ASSETS" '${media} + {prompt: $prompt, num_frames: ${frames}, seed: 42${qualityField}}' | curl -fsS ${endpoint} -H 'Content-Type: application/json' --data-binary @-`;
  },
  cells: [],
};
