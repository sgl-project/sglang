const MODELS = {
  lite: "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
  pro: "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers",
};

export const config = {
  modelName: "Kandinsky S2V 1.0",
  supportedHardware: ["h100"],
  groupHardware: false,
  matchDims: [],
  overlayDims: [
    {
      id: "weights",
      title: "Checkpoint",
      scope: "base",
      default: "lite",
      description:
        "Both are pi-Flow distilled, 16 steps without CFG. Pro is the 21B model and takes about four times as long per clip.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "lite", label: "Lite-distill (2B)", recommended: true },
        { id: "pro", label: "Pro-distill (21B)" },
      ],
    },
    {
      id: "attention",
      title: "Attention",
      scope: "serve",
      default: "torch_sdpa",
      description:
        "The parity with Diffusers was established with PyTorch SDPA on both sides.",
      learnMore: "#exactness-and-quality",
      options: [
        { id: "torch_sdpa", label: "PyTorch SDPA", recommended: true },
        { id: "fa", label: "FlashAttention", soft: true,
          softReason: "Not run end to end; a different kernel changes the output by rounding.",
          description: "A single DiT forward differs from SDPA by bf16 rounding; whole-clip parity is not established." },
      ],
    },
    {
      id: "quality",
      title: "Quality",
      scope: "request",
      default: "exact",
      description:
        "exact is bit-identical to Diffusers. lossless mounts the VAE's fused GroupNorm, whose rounding grows across chunks.",
      learnMore: "#exactness-and-quality",
      options: [
        { id: "exact", label: "Exact (default)", recommended: true },
        { id: "lossless", label: "Lossless", soft: true,
          softReason: "2-5% faster; drifts from the reference over a long clip.",
          description: "Pro, third chunk: 36 dB PSNR against Diffusers. Lite stays above 51 dB." },
      ],
    },
  ],
  commandBuilder: {
    defaultSelection: {
      hw: "h100",
      nodes: 1,
      gpus_per_node: 1,
      topology_mode: "auto",
      tp_size: 1,
      ulysses_degree: 1,
      ring_degree: 1,
    },
    resource: {
      limits: { nodes: { min: 1, max: 1 }, gpus_per_node: { min: 1, max: 8 } },
      // Ulysses 1, 2 and 4 ran end to end with both checkpoints, 8 with Pro only
      // (Lite's 28 heads reject it in validateTopology); TP x Ulysses as listed.
      verifiedRecipes: [
        ...[1, 2, 4, 8].map((gpus) => ({
          id: `h100-ulysses${gpus}`,
          hw: "h100",
          nodes: 1,
          gpus_per_node: gpus,
          tp_size: 1,
          ulysses_degree: gpus,
          ring_degree: 1,
          ...(gpus === 8 && { weights: "pro" }),
          default: gpus === 1,
        })),
        ...[[2, 1], [2, 2], [4, 1], [2, 4], [8, 1]].map(([tp, ulysses]) => ({
          id: `h100-tp${tp}-ulysses${ulysses}`,
          hw: "h100",
          nodes: 1,
          gpus_per_node: tp * ulysses,
          tp_size: tp,
          ulysses_degree: ulysses,
          ring_degree: 1,
          ...(tp * ulysses === 8 && { weights: "pro" }),
        })),
      ],
      autoTopology: (s) => ({
        tp_size: 1,
        ulysses_degree: Number(s.gpus_per_node),
        ring_degree: 1,
      }),
      validateTopology: (s, t) => {
        const errors = [];
        const degrees = [t.tp_size, t.ulysses_degree, t.ring_degree];
        if (!degrees.every((n) => Number.isInteger(n) && n >= 1))
          errors.push("Parallel degrees must be positive integers.");
        if (Number(s.nodes) !== 1) errors.push("This picker covers one node.");
        if (degrees.reduce((a, b) => a * b, 1) !== Number(s.gpus_per_node))
          errors.push("GPU count must equal TP times Ulysses times Ring.");
        if (t.ring_degree !== 1) errors.push("Ring attention is not implemented; Ring must be 1.");
        const heads = s.weights === "pro" ? 32 : 28;
        if (heads % t.tp_size) errors.push(`TP must divide the ${heads} attention heads.`);
        else if ((heads / t.tp_size) % t.ulysses_degree)
          errors.push(`Ulysses must divide the ${heads / t.tp_size} attention heads left on each TP rank.`);
        return errors;
      },
    },
    resolveDeployment: (s) => {
      const resource = config.commandBuilder.resource;
      const topology =
        s.topology_mode === "manual"
          ? {
              tp_size: Number(s.tp_size),
              ulysses_degree: Number(s.ulysses_degree),
              ring_degree: Number(s.ring_degree),
            }
          : resource.autoTopology(s);
      const errors = resource.validateTopology(s, topology);
      const recipe = resource.verifiedRecipes.find(
        (r) =>
          r.hw === s.hw &&
          r.nodes === Number(s.nodes) &&
          r.gpus_per_node === Number(s.gpus_per_node) &&
          r.ulysses_degree === topology.ulysses_degree &&
          r.tp_size === topology.tp_size &&
          r.ring_degree === topology.ring_degree,
      );
      const served = !!recipe && errors.length === 0 && s.attention === "torch_sdpa";
      const requested = served && s.quality === "exact";
      const warnings = [];
      if (!served)
        warnings.push("This checkpoint, topology and attention combination has not been run end to end.");
      if (topology.tp_size > 1)
        warnings.push("TP is not bit-exact and is slower than Ulysses on the same GPUs; on Pro the third chunk drifts to 29-37 dB PSNR.");
      if (s.quality === "lossless")
        warnings.push("lossless trades bit-exactness for 2-5% of the time; the drift grows from chunk to chunk.");
      return {
        match: { hw: s.hw },
        nnodes: Number(s.nodes),
        verified: requested,
        flags: [
          `--model-path ${MODELS[s.weights]}`,
          `--num-gpus ${Number(s.gpus_per_node)}`,
          ...(topology.tp_size > 1 ? [`--tp-size ${topology.tp_size}`] : []),
          `--ulysses-degree ${topology.ulysses_degree}`,
          `--attention-backend ${s.attention}`,
          "--warmup-mode off",
          "--host {{HOST_IP}}",
          "--port {{PORT}}",
        ],
        builder: {
          topology,
          topologySummary: `TP ${topology.tp_size}, Ulysses ${topology.ulysses_degree}, Ring ${topology.ring_degree}`,
          errors,
          warnings,
          verification: {
            serve: errors.length ? "error" : served ? "verified" : "unverified",
            request: errors.length ? "error" : requested ? "verified" : "unverified",
          },
        },
      };
    },
  },
  modelNames: { default: MODELS.lite },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
    INPUT_IMAGE: { target: "curl", label: "Reference frame", default: "/path/to/reference.png" },
    INPUT_AUDIO: { target: "curl", label: "Speech track", default: "/path/to/speech.wav" },
  },
  curl: (s) => {
    const fields = [
      '  -F "input_reference=@{{INPUT_IMAGE}};type=image/png"',
      '  -F "audio_reference=@{{INPUT_AUDIO}}"',
      "  --form-string 'seed=42'",
    ];
    if (s.quality !== "exact") fields.push(`  --form-string 'quality=${s.quality}'`);
    return `curl -sS --fail-with-body http://{{CURL_HOST}}:{{CURL_PORT}}/v1/videos \\
${fields.join(" \\\n")}`;
  },
  runModes: () => ["python"],
  showPlaygroundLink: false,
  cells: [],
};
