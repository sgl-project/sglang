const REPO = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-";

// [mode][variant][resolution] -> checkpoint suffix; missing entries do not exist
const CHECKPOINTS = {
  text: {
    standard: { "480p": "480p_t2v", "720p": "720p_t2v" },
    cfg_distilled: { "480p": "480p_t2v_distilled" },
  },
  image: {
    standard: { "480p": "480p_i2v", "720p": "720p_i2v" },
    cfg_distilled: { "480p": "480p_i2v_distilled", "720p": "720p_i2v_distilled" },
    step_distilled: { "480p": "480p_i2v_step_distilled" },
  },
};

// Full-length runs on H200: "mode/variant/resolution/gpus/parallel/placement"
const VERIFIED_RUNS = new Set([
  "text/standard/480p/1/ulysses/resident",
  "text/standard/480p/1/ulysses/dit",
  "text/standard/480p/1/ulysses/dit_te",
  "text/standard/480p/1/ulysses/all",
  "text/standard/480p/1/ulysses/all_t128",
  "text/standard/480p/1/ulysses/all_tt",
  "text/standard/720p/1/ulysses/resident",
  "text/cfg_distilled/480p/1/ulysses/resident",
  "image/standard/480p/1/ulysses/resident",
  "image/standard/720p/1/ulysses/resident",
  "image/step_distilled/480p/1/ulysses/resident",
  "text/standard/480p/2/ulysses/resident",
  "text/standard/480p/2/cfg/resident",
  "image/standard/480p/2/ulysses/resident",
  "image/standard/480p/2/cfg/resident",
  "text/standard/720p/2/ulysses/resident",
  "text/standard/720p/2/cfg/resident",
  "image/step_distilled/480p/2/ulysses/resident",
]);

const checkpointOf = (s) => CHECKPOINTS[s.mode]?.[s.variant]?.[s.resolution];
const usesCfg = (s) => s.variant === "standard";

export const config = {
  modelName: "HunyuanVideo-1.5",
  supportedHardware: ["h200", "b200", "h100"],
  groupHardware: false,
  matchDims: [],
  overlayDims: [
    {
      id: "mode",
      title: "Request mode",
      scope: "base",
      default: "text",
      description: "Text-to-video and image-to-video use separate checkpoints.",
      options: [
        { id: "text", label: "Text to video" },
        { id: "image", label: "Image to video" },
      ],
    },
    {
      id: "variant",
      title: "Checkpoint",
      scope: "base",
      default: "standard",
      description:
        "CFG-distilled checkpoints run one DiT pass per step; the step-distilled one also needs only 12 steps.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "standard", label: "Standard (50 steps, CFG)", recommended: true },
        { id: "cfg_distilled", label: "CFG-distilled (50 steps)",
          disabled: (s) => !CHECKPOINTS[s.mode].cfg_distilled[s.resolution],
          disableReason: "There is no 720p CFG-distilled text-to-video checkpoint." },
        { id: "step_distilled", label: "Step-distilled (12 steps)",
          disabled: (s) => !CHECKPOINTS[s.mode].step_distilled?.[s.resolution],
          disableReason: "The step-distilled checkpoint is 480p image-to-video only." },
      ],
    },
    {
      id: "resolution",
      title: "Resolution",
      scope: "base",
      default: "480p",
      description: "Each resolution has its own checkpoint and default output size.",
      options: [
        { id: "480p", label: "480p" },
        { id: "720p", label: "720p" },
      ],
    },
    {
      id: "parallel",
      title: "Multi-GPU split",
      scope: "serve",
      default: "ulysses",
      showWhen: (s) => Number(s.gpus_per_node) > 1,
      description:
        "Both match single-GPU output exactly. With a CFG checkpoint on two GPUs, CFG parallel is about 5% faster.",
      learnMore: "#4-parallelism-and-memory",
      options: [
        { id: "ulysses", label: "Ulysses", recommended: true },
        { id: "cfg", label: "CFG parallel", recommended: true,
          disabled: (s) => !usesCfg(s) || Number(s.gpus_per_node) !== 2,
          disableReason: "CFG parallel needs a checkpoint that uses CFG, on exactly two GPUs." },
      ],
    },
    {
      id: "placement",
      title: "Weight placement",
      scope: "serve",
      default: "resident",
      description:
        "Offload streams weights from pinned host memory; at 121 frames it costs under 6% and keeps the output.",
      learnMore: "#3-recipes-by-gpu-memory",
      options: [
        { id: "resident", label: "Resident (80 GB and up)", recommended: true },
        { id: "dit", label: "Layerwise offload: DiT",
          flags: ["--dit-layerwise-offload true"] },
        { id: "dit_te", label: "DiT + text encoder offload (48 GB)",
          flags: ["--dit-layerwise-offload true", "--text-encoder-cpu-offload true"] },
        { id: "all", label: "Layerwise offload: all components (32 GB)",
          flags: ["--layerwise-offload-components all"] },
        { id: "all_t128", label: "All components + 128 px VAE tiles (16–24 GB)",
          description: "The official pipeline's decode on GPUs of 21 GB or less: 38.7 dB PSNR against 256 px tiles.",
          flags: [
            "--layerwise-offload-components all",
            "--vae-config.tile-sample-min-height 128",
            "--vae-config.tile-sample-min-width 128",
            "--vae-config.tile-sample-stride-height 96",
            "--vae-config.tile-sample-stride-width 96",
          ] },
        { id: "all_tt", label: "All components + VAE frame windows (12 GB, approximate)",
          description: "Decodes overlapping frame windows, which the reference never does: 35.4 dB PSNR against 256 px tiles.",
          flags: ["--layerwise-offload-components all", "--vae-config.use-temporal-tiling true"] },
      ],
    },
    {
      id: "workload",
      title: "Workload",
      scope: "request",
      default: "full",
      description: "The smoke request checks the deployment, not output quality.",
      options: [
        { id: "full", label: "Model default, 121 frames", recommended: true },
        { id: "smoke", label: "33 frames, 8 steps" },
      ],
    },
  ],
  commandBuilder: {
    defaultSelection: {
      hw: "h200",
      nodes: 1,
      gpus_per_node: 1,
      topology_mode: "auto",
      tp_size: 1,
      ulysses_degree: 1,
      ring_degree: 1,
    },
    resource: {
      limits: { nodes: { min: 1, max: 1 }, gpus_per_node: { min: 1, max: 8 } },
      // one entry per resource shape; VERIFIED_RUNS says which checkpoints ran on it
      verifiedRecipes: [
        ["resident", 1, "ulysses"],
        ["dit", 1, "ulysses"],
        ["dit_te", 1, "ulysses"],
        ["all", 1, "ulysses"],
        ["all_t128", 1, "ulysses"],
        ["all_tt", 1, "ulysses"],
        ["resident", 2, "ulysses"],
        ["resident", 2, "cfg"],
      ].map(([placement, gpus, parallel]) => ({
        id: `h200-${gpus}-${parallel}-${placement}`,
        hw: "h200",
        mode: "text",
        variant: "standard",
        resolution: "480p",
        parallel,
        placement,
        nodes: 1,
        gpus_per_node: gpus,
        tp_size: 1,
        ulysses_degree: parallel === "cfg" ? 1 : gpus,
        ring_degree: 1,
        default: gpus === 1 && placement === "resident",
      })),
      autoTopology: (s) => ({
        tp_size: 1,
        ulysses_degree: s.parallel === "cfg" && Number(s.gpus_per_node) === 2
          ? 1 : Number(s.gpus_per_node),
        ring_degree: 1,
      }),
      validateTopology: (s, t) => {
        const errors = [];
        const gpus = Number(s.gpus_per_node);
        const cfg = s.parallel === "cfg" && gpus > 1;
        const degrees = [t.tp_size, t.ulysses_degree, t.ring_degree];
        if (!degrees.every((n) => Number.isInteger(n) && n >= 1))
          errors.push("Parallel degrees must be positive integers.");
        if (Number(s.nodes) !== 1) errors.push("This picker covers one node.");
        if (degrees.reduce((a, b) => a * b, 1) * (cfg ? 2 : 1) !== gpus)
          errors.push("GPU count must equal TP × Ulysses × Ring, times 2 with CFG parallel.");
        if (16 % (t.tp_size * t.ulysses_degree))
          errors.push("TP × Ulysses must divide the 16 attention heads.");
        if (cfg && !usesCfg(s))
          errors.push("Distilled checkpoints run without CFG; use Ulysses.");
        if (!checkpointOf(s)) errors.push("No checkpoint exists for this combination.");
        return errors;
      },
    },
    resolveDeployment: (s) => {
      const resource = config.commandBuilder.resource;
      const gpus = Number(s.gpus_per_node);
      const cfg = s.parallel === "cfg" && gpus > 1;
      const topology =
        s.topology_mode === "manual"
          ? {
              tp_size: Number(s.tp_size),
              ulysses_degree: Number(s.ulysses_degree),
              ring_degree: Number(s.ring_degree),
            }
          : resource.autoTopology(s);
      const errors = resource.validateTopology(s, topology);
      const parallel = gpus > 1 ? s.parallel : "ulysses";
      const recipe = resource.verifiedRecipes.find(
        (r) =>
          r.hw === s.hw &&
          r.parallel === parallel &&
          r.placement === s.placement &&
          r.gpus_per_node === gpus &&
          r.tp_size === topology.tp_size &&
          r.ulysses_degree === topology.ulysses_degree &&
          r.ring_degree === topology.ring_degree,
      );
      const run = [s.mode, s.variant, s.resolution, gpus, parallel, s.placement].join("/");
      const served = !!recipe && errors.length === 0 && VERIFIED_RUNS.has(run);
      const warnings = [];
      if (!served)
        warnings.push("This exact hardware, checkpoint, placement and topology has not completed an end-to-end run.");
      if (topology.tp_size > 1 || topology.ring_degree > 1)
        warnings.push("TP and Ring run, but their outputs drift further from single-GPU output than Ulysses or CFG parallel.");
      if (s.hw === "h100" && s.placement === "resident" && gpus === 1)
        warnings.push("Resident 121-frame requests peak near 80 GB on H200; on an 80 GB card offload the DiT.");
      const flags = [`--model-path ${REPO}${checkpointOf(s) ?? "480p_t2v"}`];
      if (gpus > 1) flags.push(`--num-gpus ${gpus}`);
      if (topology.tp_size > 1) flags.push(`--tp-size ${topology.tp_size}`);
      if (topology.ulysses_degree > 1) flags.push(`--ulysses-degree ${topology.ulysses_degree}`);
      if (topology.ring_degree > 1) flags.push(`--ring-degree ${topology.ring_degree}`);
      if (cfg) flags.push("--enable-cfg-parallel");
      flags.push("--host {{HOST_IP}}", "--port {{PORT}}");
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified: served,
        flags,
        builder: {
          topology,
          topologySummary: cfg
            ? "CFG parallel × 2"
            : `TP ${topology.tp_size}, Ulysses ${topology.ulysses_degree}, Ring ${topology.ring_degree}`,
          errors,
          warnings,
          verification: {
            serve: errors.length ? "error" : served ? "verified" : "unverified",
            request: errors.length ? "error" : served && s.workload === "full" ? "verified" : "unverified",
          },
        },
      };
    },
  },
  modelNames: { default: `${REPO}480p_t2v` },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
    INPUT_IMAGE: { target: "curl", label: "First-frame PNG", default: "/path/to/first_frame.png" },
  },
  curl: (s) => {
    const smoke = s.workload === "smoke";
    const body = {
      prompt:
        s.mode === "image"
          ? "The cat runs toward the camera through the grass"
          : 'A neon sign reading "OPEN" flickers above a rainy street at night',
      num_frames: smoke ? 33 : 121,
      seed: 42,
    };
    if (s.mode === "text") body.size = s.resolution === "720p" ? "1280x720" : "848x480";
    if (smoke) body.num_inference_steps = 8;
    if (s.mode === "text")
      return `curl -sS --fail-with-body http://{{CURL_HOST}}:{{CURL_PORT}}/v1/videos \\
  -H 'Content-Type: application/json' \\
  -d '${JSON.stringify(body, null, 2)}'`;
    const fields = Object.entries(body).map(([key, value]) => `  --form-string '${key}=${value}'`);
    fields.push('  -F "input_reference=@{{INPUT_IMAGE}};type=image/png"');
    return `curl -sS --fail-with-body http://{{CURL_HOST}}:{{CURL_PORT}}/v1/videos \\
${fields.join(" \\\n")}`;
  },
  runModes: () => ["python"],
  showPlaygroundLink: false,
  cells: [],
};
