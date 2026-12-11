export const config = (() => {
  const modelOf = (s) =>
    ({
      nf4: "ideogram-ai/ideogram-4-nf4",
      fp8: "ideogram-ai/ideogram-4-fp8",
      nvfp4: "Comfy-Org/Ideogram-4",
      dev46: "ideogram-ai/Ideogram-4.6-dev",
      dev46fp8: "ideogram-ai/Ideogram-4.6-dev-fp8",
      dev46nf4: "ideogram-ai/Ideogram-4.6-dev-nf4",
      fast: "fal/ideogram-v4-fast",
      instant: "fal/ideogram-v4-instant",
    })[s.checkpoint || "nf4"];
  const plan = (s) => {
    const quant = s.checkpoint === "dev46" ? s.quantization || "native" : "native";
    const isTwoGpu5090 =
      s.hw === "rtx5090" &&
      ((s.checkpoint === "dev46" && quant === "native") || s.checkpoint === "dev46fp8") &&
      Number(s.gpus_per_node) === 2;
    const isTwoGpuPro6000 =
      s.hw === "rtxpro6000" &&
      ((s.checkpoint === "dev46" && ["native", "mxfp8"].includes(quant)) || s.checkpoint === "dev46fp8") &&
      Number(s.gpus_per_node) === 2;
    const isTwoGpu = isTwoGpu5090 || isTwoGpuPro6000;
    const flags = [
      "--model-path " + modelOf(s),
      ...(s.hw === "xeon"
        ? ["--port {{PORT}}"]
        : isTwoGpu
          ? ["--num-gpus 2", "--tp-size 2", "--performance-mode auto", "--port {{PORT}}"]
          : ["--num-gpus 1", "--performance-mode auto", "--port {{PORT}}"]),
    ];
    if (s.hw === "arc_b" && ["fast", "instant"].includes(s.checkpoint)) {
      flags.splice(flags.length - 1, 0, "--dit-layerwise-offload");
    }
    let gpus = isTwoGpu ? 2 : 1;
    let t = { tp_size: isTwoGpu ? 2 : 1, ulysses_degree: 1, ring_degree: 1 };
    const env = [];
    const warnings = [];
    const errors = [];
    if (s.hw === "xeon") env.push("SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu");
    env.push("HF_TOKEN=$HF_TOKEN");
    if (s.hw === "rtx5090" && ["nf4", "fp8"].includes(s.checkpoint)) {
      flags.push("--attention-backend torch_sdpa");
      if (s.checkpoint === "fp8") {
        env.push("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0");
        flags.push("--component-residency dit=resident text_encoder=component-offload vae=component-offload");
      } else {
        flags.push("--component-residency all=resident");
      }
    }
    if (s.hw === "rtx5090" && ["dev46", "dev46fp8", "dev46nf4"].includes(s.checkpoint)) {
      if (isTwoGpu5090) {
        if (s.checkpoint === "dev46fp8") env.push("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0");
        flags.push("--component-residency all=resident");
      } else if (s.checkpoint === "dev46") {
        if (quant === "mxfp8") {
          flags.push("--quantization mxfp8");
          flags.push("--component-residency dit=resident text_encoder=layerwise-offload vae=resident");
        } else if (quant === "nvfp4") {
          flags.push("--quantization nvfp4");
          flags.push("--component-residency all=resident");
        } else {
          flags.push("--component-residency dit=resident text_encoder=layerwise-offload vae=resident");
        }
      } else if (s.checkpoint === "dev46fp8") {
        env.push("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0");
        flags.push("--component-residency all=resident");
      } else {
        flags.push("--component-residency all=resident");
      }
    } else if (s.hw === "rtxpro6000" && ["dev46", "dev46fp8", "dev46nf4"].includes(s.checkpoint)) {
      if (s.checkpoint === "dev46" && quant !== "native") {
        flags.push("--quantization " + quant);
        flags.push("--component-residency all=resident");
      } else if (isTwoGpuPro6000 || s.checkpoint !== "dev46") {
        flags.push("--component-residency all=resident");
      }
    } else if (s.checkpoint === "dev46" && quant !== "native") {
      flags.push("--quantization " + quant);
    }
    if (s.checkpoint === "dev46" && quant !== "native") {
      if (!["rtxpro6000", "rtx5090", "b200"].includes(s.hw))
        errors.push(
          "Online " + quant.toUpperCase() + " quantization requires a Blackwell GPU (RTX PRO 6000, RTX 5090, or B200).",
        );
      warnings.push(
        "Online " +
          quant.toUpperCase() +
          " quantizes DiT linear layers at load time; outputs are approximate and may differ from native BF16.",
      );
    }
    if (s.checkpoint === "nvfp4" && s.hw !== "b200")
      errors.push("The documented NVFP4 recipe requires Blackwell; select B200.");
    if (s.checkpoint?.startsWith("dev46") && ["xeon", "arc_b"].includes(s.hw))
      errors.push("Choose an NVIDIA GPU for the Ideogram 4.6 dev recipes.");
    if (s.mode === "edit" && !s.checkpoint?.startsWith("dev46"))
      errors.push("Ordered multi-image editing requires an Ideogram 4.6 dev checkpoint.");
    if (s.checkpoint === "fast")
      warnings.push(
        "Floating-point Fast inference bypasses its intended NVFP4 path and may degrade quality; use Instant for local inference.",
      );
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
    checkpoint: "nf4",
    mode: "t2i",
    quantization: "native",
  };
  const config = {
    modelName: "Ideogram 4",
    supportedHardware: ["cuda", "h200", "b200", "rtxpro6000", "rtx5090", "xeon", "arc_b"],
    hardware: [
      { id: "cuda", label: "NVIDIA CUDA", vram: "", vendor: "nvidia" },
      { id: "h200", label: "H200", vram: "141 GB", vendor: "hopper" },
      { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96 GB", vendor: "blackwell" },
      { id: "rtx5090", label: "RTX 5090", vram: "32 GB", vendor: "nvidia" },
      { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
      { id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" },
    ],
    groupHardware: false,
    matchDims: [],
    overlayDims: [
      {
        id: "checkpoint",
        title: "Checkpoint",
        scope: "base",
        default: "nf4",
        options: [
          { id: "nf4", label: "ideogram-4-nf4" },
          { id: "fp8", label: "ideogram-4-fp8", showWhen: (s) => s.hw !== "arc_b" },
          { id: "nvfp4", label: "Ideogram-4", showWhen: (s) => s.hw !== "arc_b", disabled: (s) => s.hw === "xeon", disableReason: "NVFP4 requires a Blackwell GPU." },
          { id: "dev46", label: "4.6 dev BF16", showWhen: (s) => !["arc_b", "xeon"].includes(s.hw) },
          { id: "dev46fp8", label: "4.6 dev FP8", showWhen: (s) => !["arc_b", "xeon"].includes(s.hw) },
          { id: "dev46nf4", label: "4.6 dev NF4", showWhen: (s) => !["arc_b", "xeon"].includes(s.hw) },
          { id: "fast", label: "ideogram-v4-fast" },
          { id: "instant", label: "ideogram-v4-instant" },
        ],
      },
      {
        id: "mode",
        title: "Task",
        scope: "base",
        default: "t2i",
        options: [
          { id: "t2i", label: "Text to image" },
          {
            id: "edit",
            label: "Multi-image editing",
            showWhen: (s) => Boolean(s.checkpoint?.startsWith("dev46")),
          },
        ],
      },
      {
        id: "quantization",
        title: "Online quantization",
        scope: "serve",
        default: "native",
        showWhen: (s) => s.checkpoint === "dev46" && ["rtxpro6000", "rtx5090", "b200"].includes(s.hw),
        description:
          "Native BF16 preserves release precision. Online MXFP8 and NVFP4 quantize the DiT on Blackwell at load time for faster inference; outputs are approximate. Restart to change.",
        options: [
          { id: "native", label: "Native BF16", recommended: true },
          {
            id: "mxfp8",
            label: "MXFP8 DiT (Blackwell)",
            showWhen: (s) => s.checkpoint === "dev46" && ["rtxpro6000", "rtx5090", "b200"].includes(s.hw),
          },
          {
            id: "nvfp4",
            label: "NVFP4 DiT (Blackwell)",
            showWhen: (s) => s.checkpoint === "dev46" && ["rtxpro6000", "rtx5090", "b200"].includes(s.hw),
          },
        ],
      },
    ],
    commandBuilder: {
      defaultSelection: defaults,
      resource: {
        limits: {
          nodes: { min: 1, max: 1 },
          gpus_per_node: {
            min: 1,
            max: 2,
            disabledWhen: (s) =>
              !(
                (s.hw === "rtx5090" &&
                  ((s.checkpoint === "dev46" && (s.quantization || "native") === "native") ||
                    s.checkpoint === "dev46fp8")) ||
                (s.hw === "rtxpro6000" &&
                  ((s.checkpoint === "dev46" && ["native", "mxfp8"].includes(s.quantization || "native")) ||
                    s.checkpoint === "dev46fp8"))
              ),
            disabledValue: 1,
          },
        },
        verifiedRecipes: [
          ...["cuda", "b200", "xeon", "arc_b"].map((hw) => ({
            ...defaults, hw, id: hw + "-documented", default: true, unverified: true,
          })),
          ...["h200", "rtx5090"].flatMap((hw) => ["nf4", "fp8"].map((checkpoint) => ({
            ...defaults, hw, checkpoint, id: hw + "-" + checkpoint,
            default: checkpoint === "nf4",
          }))),
          ...["dev46", "dev46fp8", "dev46nf4"].flatMap((checkpoint) =>
            ["t2i", "edit"].map((mode) => ({
              ...defaults, hw: "rtx5090", checkpoint, mode, id: "rtx5090-" + checkpoint + "-" + mode,
              default: false,
            })),
          ),
          ...["dev46", "dev46fp8"].flatMap((checkpoint) =>
            ["t2i", "edit"].map((mode) => ({
              ...defaults, hw: "rtx5090", gpus_per_node: 2, tp_size: 2, checkpoint, mode,
              id: "rtx5090-2gpu-" + checkpoint + "-" + mode, default: false,
            })),
          ),
          ...["dev46", "dev46fp8", "dev46nf4"].flatMap((checkpoint) =>
            ["t2i", "edit"].map((mode) => ({
              ...defaults, hw: "rtxpro6000", checkpoint, mode, id: "rtxpro6000-" + checkpoint + "-" + mode,
              default: checkpoint === "dev46" && mode === "t2i",
            })),
          ),
          ...["dev46", "dev46fp8"].flatMap((checkpoint) =>
            ["t2i", "edit"].map((mode) => ({
              ...defaults, hw: "rtxpro6000", gpus_per_node: 2, tp_size: 2, checkpoint, mode,
              id: "rtxpro6000-2gpu-" + checkpoint + "-" + mode, default: false,
            })),
          ),
        ],
        autoTopology: (s) => plan(s).topology,
        validateTopology: (s, t) => {
          const p = plan(s);
          const errors = [...(p.errors || [])];
          if (!config.supportedHardware.includes(s.hw)) errors.push("Choose a listed hardware platform.");
          if (Number(s.nodes) !== 1) errors.push("This recipe covers one node.");
          const count = Number(s.gpus_per_node);
          if (!Number.isInteger(count) || count < 1 || count > 2)
            errors.push("Choose an integer GPU count within the documented limits.");
          if (count !== p.gpus) errors.push("This recipe requires " + p.gpus + (p.gpus === 1 ? " GPU / node." : " GPUs / node."));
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
        const verified =
          errors.length === 0 &&
          ((["h200", "rtx5090"].includes(s.hw) && ["fp8", "nf4"].includes(s.checkpoint)) ||
            (["rtx5090", "rtxpro6000"].includes(s.hw) && ["dev46", "dev46fp8", "dev46nf4"].includes(s.checkpoint)));
        const status = errors.length ? "error" : verified ? "verified" : "unverified";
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
          verified,
          flags,
          env: p.env || [],
          builder: {
            topology,
            topologySummary: p.summary || summary.join(" / "),
            errors,
            warnings: [
              ...(p.warnings || []),
              ...(verified ? [] : ["This exact server and request combination has not been HTTP-verified."]),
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
      IMAGE_PATH: {
        target: "curl",
        label: "Primary reference image",
        default: "cup.png",
        showWhen: (s) => s.mode === "edit" && Boolean(s.checkpoint?.startsWith("dev46")),
      },
      IMAGE_PATH_2: {
        target: "curl",
        label: "Second reference image",
        default: "palette.png",
        showWhen: (s) => s.mode === "edit" && Boolean(s.checkpoint?.startsWith("dev46")),
      },
    },
    curl: (s) => {
      if (s.mode === "edit" && s.checkpoint?.startsWith("dev46")) {
        return [
          "curl --fail-with-body -sS http://{{CURL_HOST}}:{{CURL_PORT}}/v1/images/edits",
          `-F 'model=${modelOf(s)}'`,
          "-F 'prompt=Use the colors in the second image to repaint the cup in the first.'",
          "-F 'image=@{{IMAGE_PATH}}'",
          "-F 'image=@{{IMAGE_PATH_2}}'",
          "-F 'size=1024x1024'",
          "-F 'seed=0'",
          "-F 'output_format=png'",
          "-F 'response_format=b64_json'",
        ].join(" \\\n  ");
      }
      return [
        "curl -sS http://{{CURL_HOST}}:{{CURL_PORT}}/v1/images/generations",
        "-H 'Content-Type: application/json'",
        "-d '" +
          JSON.stringify(
            {
              model: modelOf(s),
              prompt: s.checkpoint?.startsWith("dev46")
                ? "A quiet bookstore at dusk with a hand-lettered OPEN sign."
                : JSON.stringify(
                ["fast", "instant"].includes(s.checkpoint)
                  ? {
                      high_level_description: "A bold typographic poster centered on the exact words INSTANT BY FAL, printed in black and electric orange on warm white paper.",
                      compositional_deconstruction: {
                        background: "Warm white textured paper with generous negative space.",
                        elements: [{
                          type: "text",
                          bbox: [100, 350, 900, 650],
                          text: "INSTANT BY FAL",
                          desc: "Large uppercase geometric sans-serif lettering, precisely centered.",
                          color_palette: ["#161616", "#F46821"],
                        }],
                      },
                    }
                  : {
                      high_level_description: "A quiet bookstore at dusk with a hand-lettered OPEN sign.",
                      compositional_deconstruction: {
                        background: "A blue storefront lit by warm light from the window.",
                        elements: [{
                          type: "text",
                          bbox: [350, 400, 650, 600],
                          text: "OPEN",
                          desc: "Cream lettering centered on the glass door.",
                          color_palette: ["#FFF0CB"],
                        }],
                      },
                    },
              ),
              n: 1,
              response_format: "b64_json",
              output_format: "png",
              size: "1024x1024",
              seed: 0,
              ...(["nf4", "fp8", "nvfp4"].includes(s.checkpoint || "nf4") ? { preset: s.hw === "rtx5090" ? "V4_DEFAULT_20" : "V4_QUALITY_48" } : {}),
            },
            null,
            2,
          ) +
          "'",
      ].join(" \\\n  ");
    },
    runModes: ["python"],
    showPlaygroundLink: false,
    github: { cookbookModel: modelOf(defaults) },
  };
  return config;
})();
