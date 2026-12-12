export const config = (() => {
  const modelOf = (s) =>
    ({
      default: "meituan-longcat/LongCat-Image",
    })[s.checkpoint || "default"];
  const plan = (s) => {
    const flags = ["--model-path " + modelOf(s), ...["--performance-mode auto", "--port {{PORT}}"]];
    let gpus = 1;
    let t = { tp_size: 1, ulysses_degree: 1, ring_degree: 1 };
    const env = s.hw === "xeon" ? ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu"] : s.hw === "arc_b" ? ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE=xpu"] : [];
    const warnings = [];
    const errors = [];
    if (s.hw === "arc_b") {
      gpus = 4;
      t = { tp_size: 4, ulysses_degree: 1, ring_degree: 1 };
      flags.splice(flags.length - 1, 0, "--num-gpus 4", "--tp-size 4");
    }
    return { flags, gpus, topology: t, env, warnings, errors };
  };
  const defaults = {
    hw: "cuda",
    nodes: 1,
    gpus_per_node: 1,
    topology_mode: "auto",
    tp_size: 1,
    ulysses_degree: 1,
    ring_degree: 1,
    rewrite: "on",
  };
  const config = {
    modelName: "LongCat-Image",
    supportedHardware: ["cuda", "xeon", "arc_b"],
    hardware: [
      { id: "cuda", label: "NVIDIA CUDA", vram: "", vendor: "nvidia" },
      { id: "xeon", label: "XEON", vram: "CPU", vendor: "cpu" },
      { id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" },
    ],
    groupHardware: false,
    matchDims: [],
    overlayDims: [
      {
        id: "rewrite",
        title: "Prompt rewriting",
        scope: "request",
        default: "on",
        options: [
          { id: "on", label: "Enabled" },
          { id: "off", label: "Disabled" },
        ],
      },
    ],
    commandBuilder: {
      defaultSelection: defaults,
      resource: {
        limits: {
          nodes: { min: 1, max: 1 },
          gpus_per_node: { min: 1, max: 4, disabledWhen: (s) => s.hw === "xeon", disabledValue: 1 },
        },
        verifiedRecipes: ["cuda", "xeon", "arc_b"].map((hw) => {
          const s = { ...defaults, hw };
          const p = plan(s);
          return {
            ...s,
            id: hw + "-documented",
            gpus_per_node: p.gpus,
            ...p.topology,
            default: true,
            unverified: true,
          };
        }),
        autoTopology: (s) => plan(s).topology,
        validateTopology: (s, t) => {
          const p = plan(s);
          const errors = [...(p.errors || [])];
          if (!config.supportedHardware.includes(s.hw)) errors.push("Choose a listed hardware platform.");
          if (Number(s.nodes) !== 1) errors.push("This recipe covers one node.");
          const count = Number(s.gpus_per_node);
          const maxGpus = s.hw === "arc_b" ? 4 : 1;
          if (!Number.isInteger(count) || count < 1 || count > maxGpus)
            errors.push("Choose an integer GPU count within the documented limits.");
          if (Number(s.gpus_per_node) !== p.gpus) errors.push("This recipe requires " + p.gpus + " GPUs / node.");
          if (["tp_size", "ulysses_degree", "ring_degree"].some((key) => Number(t[key]) !== p.topology[key]))
            errors.push("This topology is not a documented recipe for the selected model and hardware.");
          return errors;
        },
      },
      resolveDeployment: (s) => {
        const p = plan(s);
        const topology =
          s.topology_mode === "manual"
            ? {
                tp_size: Number(s.tp_size),
                ulysses_degree: Number(s.ulysses_degree),
                ring_degree: Number(s.ring_degree),
              }
            : p.topology;
        const errors = config.commandBuilder.resource.validateTopology(s, topology);
        const status = errors.length ? "error" : "unverified";
        const flags = [...p.flags];
        if (!flags.some((flag) => flag.startsWith("--port "))) flags.push("--port {{PORT}}");
        const automaticSP =
          flags.find((flag) => flag.startsWith("--sp-degree ")) &&
          !flags.some((flag) => flag.startsWith("--ulysses-degree"));
        const summary = automaticSP
          ? ["TP " + topology.tp_size, "SP " + topology.ulysses_degree + " (runtime-selected exchange)"]
          : ["TP " + topology.tp_size, "Ulysses " + topology.ulysses_degree, "Ring " + topology.ring_degree];
        if (flags.includes("--enable-cfg-parallel")) summary.push("CFG 2");
        return {
          match: { hw: s.hw },
          nnodes: 1,
          verified: false,
          flags,
          env: p.env || [],
          builder: {
            topology,
            topologySummary: p.summary || summary.join(" / "),
            errors,
            warnings: [
              ...(p.warnings || []),
              "Documented recipe; this exact server and request combination has not been HTTP-verified.",
            ],
            verification: { serve: status, request: status },
          },
        };
      },
    },
    modelNames: { default: modelOf(defaults) },
    placeholders: {
      PORT: { target: "command", label: "Server port", default: "30010" },
      CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
      CURL_PORT: { target: "curl", label: "Request port", default: "30010" },
    },
    curl: (s) =>
      [
        "curl -sS http://{{CURL_HOST}}:{{CURL_PORT}}/v1/images/generations",
        "-H 'Content-Type: application/json'",
        "-d '" +
          JSON.stringify(
            {
              model: modelOf(s),
              prompt: "A quiet lakeside cabin at sunrise",
              n: 1,
              response_format: "b64_json",
              ...{ enable_prompt_rewrite: s.rewrite === "on" },
            },
            null,
            2,
          ) +
          "'",
      ].join(" \\\n  "),
    runModes: ["python"],
    showPlaygroundLink: false,
    github: { cookbookModel: modelOf(defaults) },
  };
  return config;
})();
