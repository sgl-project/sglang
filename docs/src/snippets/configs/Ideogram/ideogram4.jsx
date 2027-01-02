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
  const isDev46MultiGpu = (s) =>
    ["cuda", "h200", "b200", "rtx5090"].includes(s.hw) &&
    ["dev46", "dev46fp8"].includes(s.checkpoint);
  const autoTopoFor = (s) => {
    const count = isDev46MultiGpu(s) ? Number(s.gpus_per_node) || 1 : 1;
    if (count === 2) {
      return { tp_size: 2, ulysses_degree: 1, ring_degree: 1, kv_gather_degree: 1 };
    }
    if (count === 4) {
      return s.hw === "rtx5090"
        ? { tp_size: 2, ulysses_degree: 1, ring_degree: 1, kv_gather_degree: 2 }
        : { tp_size: 1, ulysses_degree: 2, ring_degree: 1, kv_gather_degree: 2 };
    }
    if (count === 8) {
      return s.hw === "rtx5090"
        ? { tp_size: 2, ulysses_degree: 1, ring_degree: 1, kv_gather_degree: 4 }
        : { tp_size: 1, ulysses_degree: 2, ring_degree: 1, kv_gather_degree: 4 };
    }
    return { tp_size: 1, ulysses_degree: 1, ring_degree: 1, kv_gather_degree: 1 };
  };
  const plan = (s, t) => {
    const gpus = isDev46MultiGpu(s) ? Number(s.gpus_per_node) || 1 : 1;
    const flags = ["--model-path " + modelOf(s)];
    if (s.hw === "xeon") {
      flags.push("--port {{PORT}}");
    } else {
      if (gpus > 1) flags.push("--num-gpus " + gpus);
      if (t.tp_size > 1) flags.push("--tp-size " + t.tp_size);
      if (t.ulysses_degree > 1) flags.push("--ulysses-degree " + t.ulysses_degree);
      if (t.ring_degree > 1) flags.push("--ring-degree " + t.ring_degree);
      if (t.kv_gather_degree > 1) flags.push("--kv-gather-degree " + t.kv_gather_degree);
      if (s.hw === "arc_b" && ["fast", "instant"].includes(s.checkpoint)) {
        flags.push("--dit-layerwise-offload");
      }
      flags.push("--port {{PORT}}");
    }
    const env = [];
    const warnings = [];
    const errors = [];
    if (s.hw === "xeon") env.push("SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu");
    env.push("HF_TOKEN=$HF_TOKEN");
    if (s.hw === "rtx5090" && ["nf4", "fp8"].includes(s.checkpoint)) {
      if (s.checkpoint === "fp8") {
        env.push("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0");
        flags.push("--component-residency dit=resident text_encoder=component-offload vae=component-offload");
      } else {
        flags.push("--component-residency all=resident");
      }
    }
    if (s.hw === "rtx5090" && ["dev46", "dev46fp8", "dev46nf4"].includes(s.checkpoint)) {
      if (s.checkpoint === "dev46fp8") env.push("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0");
      if (s.checkpoint === "dev46" && t.tp_size === 1) {
        flags.push("--component-residency dit=resident text_encoder=layerwise-offload vae=resident");
      } else {
        flags.push("--component-residency all=resident");
      }
    }
    if (["mi350x", "mi355x"].includes(s.hw) && ["dev46", "dev46fp8"].includes(s.checkpoint)) {
      flags.push("--component-residency all=resident");
    }
    if (["mi350x", "mi355x"].includes(s.hw) && ["nf4", "dev46nf4"].includes(s.checkpoint))
      errors.push("The NF4 checkpoints need bitsandbytes, which this ROCm recipe does not cover.");
    if (s.checkpoint === "nvfp4" && s.hw !== "b200")
      errors.push("The documented NVFP4 recipe requires Blackwell; select B200.");
    if (s.checkpoint?.startsWith("dev46") && ["xeon", "arc_b"].includes(s.hw))
      errors.push("Choose an NVIDIA GPU, MI350X or MI355X for the Ideogram 4.6 dev recipes.");
    if (s.mode === "edit" && !s.checkpoint?.startsWith("dev46"))
      errors.push("Ordered multi-image editing requires an Ideogram 4.6 dev checkpoint.");
    if (s.checkpoint === "fast")
      warnings.push(
        "Floating-point Fast inference bypasses its intended NVFP4 path and may degrade quality; use Instant for local inference.",
      );
    const localHeads = 18 % t.tp_size === 0 ? 18 / t.tp_size : 0;
    if (isDev46MultiGpu(s) && localHeads > 0 && t.ulysses_degree > 1 && localHeads % t.ulysses_degree !== 0) {
      const padded = Math.ceil(localHeads / t.ulysses_degree) * t.ulysses_degree;
      warnings.push(
        `Ulysses ${t.ulysses_degree} pads ${localHeads} TP-local attention heads to ${padded}; prefer U2×K2/K4 or T2×K2/K4 to avoid head-padding overhead.`,
      );
    }
    if (s.hw === "rtx5090" && (t.ulysses_degree > 1 || t.kv_gather_degree > 1))
      warnings.push(
        "On PCIe-only RTX 5090 systems without NVLink, sequence-parallel collectives add transfer overhead; prefer TP=2 on 2 GPUs and benchmark 4/8-GPU T2×K2/K4 on your interconnect.",
      );
    return { flags, env, warnings, errors };
  };
  const defaults = {
    hw: "cuda",
    nodes: 1,
    gpus_per_node: 1,
    topology_mode: "auto",
    tp_size: 1,
    ulysses_degree: 1,
    ring_degree: 1,
    kv_gather_degree: 1,
    checkpoint: "nf4",
    mode: "t2i",
  };
  const config = {
    modelName: "Ideogram 4",
    supportedHardware: ["cuda", "h200", "b200", "rtx5090", "mi350x", "mi355x", "xeon", "arc_b"],
    hardware: [
      { id: "cuda", label: "NVIDIA CUDA", vram: "", vendor: "nvidia" },
      { id: "h200", label: "H200", vram: "141 GB", vendor: "hopper" },
      { id: "rtx5090", label: "RTX 5090", vram: "32 GB", vendor: "nvidia" },
      { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
      { id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" },
    ],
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
    ],
    commandBuilder: {
      defaultSelection: defaults,
      resource: {
        supportsKvGather: true,
        limits: {
          nodes: { min: 1, max: 1 },
          gpus_per_node: {
            min: 1,
            max: 8,
            allowedValues: (s) => (isDev46MultiGpu(s) ? [1, 2, 4, 8] : [1]),
            disabledWhen: (s) => !isDev46MultiGpu(s),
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
              ...defaults, hw: "mi350x", checkpoint, mode, id: "mi350x-" + checkpoint + "-" + mode,
              default: checkpoint === "dev46" && mode === "t2i",
            })),
          ),
          // same gfx950 paths as MI350X, not run on an MI355X
          { ...defaults, hw: "mi355x", checkpoint: "dev46", id: "mi355x-documented", default: true, unverified: true },
          ...["dev46", "dev46fp8"].flatMap((checkpoint) =>
            ["t2i", "edit"].map((mode) => ({
              ...defaults, hw: "rtx5090", gpus_per_node: 2, tp_size: 2, checkpoint, mode,
              id: "rtx5090-2gpu-" + checkpoint + "-" + mode, default: false,
            })),
          ),
        ],
        autoTopology: (s) => autoTopoFor(s),
        validateTopology: (s, t) => {
          const p = plan(s, t);
          const errors = [...(p.errors || [])];
          if (!config.supportedHardware.includes(s.hw)) errors.push("Choose a listed hardware platform.");
          if (Number(s.nodes) !== 1) errors.push("This recipe covers one node.");
          const count = Number(s.gpus_per_node);
          const allowed = isDev46MultiGpu(s) ? [1, 2, 4, 8] : [1];
          if (!Number.isInteger(count) || !allowed.includes(count)) {
            errors.push(
              allowed.length === 1
                ? "This recipe requires 1 GPU / node."
                : "Choose 1, 2, 4, or 8 GPUs / node for Ideogram 4.6 dev.",
            );
          }
          const tp = Number(t.tp_size) || 1;
          const u = Number(t.ulysses_degree) || 1;
          const r = Number(t.ring_degree) || 1;
          const kv = Number(t.kv_gather_degree) || 1;
          if (!isDev46MultiGpu(s)) {
            if (tp !== 1 || u !== 1 || r !== 1 || kv !== 1) {
              errors.push("This topology is not a documented recipe for the selected model and hardware.");
            }
            return errors;
          }
          if (r > 1 && kv > 1) {
            errors.push("Ring SP and K/V-Gather SP cannot both exceed 1.");
          }
          if (r > 1) {
            errors.push("Ring SP is not supported on Ideogram 4's masked attention path; use Ulysses and/or K/V-Gather.");
          }
          if (tp * u * r * kv !== count) {
            errors.push(`TP (${tp}) × Ulysses (${u}) × Ring (${r}) × K/V-Gather (${kv}) must equal ${count} GPU${count === 1 ? "" : "s"}.`);
          }
          if (18 % tp !== 0) {
            errors.push("Ideogram 4.6 dev has 18 attention heads; TP must divide 18 (e.g. TP 1 or TP 2; prefer U2×K2 or T2×K2 on 4 GPUs and U2×K4 on 8 GPUs).");
          }
          return errors;
        },
      },
      resolveDeployment: (s) => {
        const topology =
          s.topology_mode === "manual"
            ? {
                tp_size: Number(s.tp_size) || 1,
                ulysses_degree: Number(s.ulysses_degree) || 1,
                ring_degree: Number(s.ring_degree) || 1,
                kv_gather_degree: Number(s.kv_gather_degree) || 1,
              }
            : autoTopoFor(s);
        const p = plan(s, topology);
        const errors = config.commandBuilder.resource.validateTopology(s, topology);
        const count = Number(s.gpus_per_node);
        const isDefaultSingle =
          count === 1 &&
          topology.tp_size === 1 &&
          topology.ulysses_degree === 1 &&
          topology.ring_degree === 1 &&
          topology.kv_gather_degree === 1;
        const isVerifiedRtx5090Dev46 =
          s.hw === "rtx5090" &&
          ((["dev46", "dev46fp8", "dev46nf4"].includes(s.checkpoint) && isDefaultSingle) ||
            (["dev46", "dev46fp8"].includes(s.checkpoint) &&
              count === 2 &&
              topology.tp_size === 2 &&
              topology.ulysses_degree === 1 &&
              topology.ring_degree === 1 &&
              topology.kv_gather_degree === 1));
        const verified =
          errors.length === 0 &&
          ((["h200", "rtx5090"].includes(s.hw) && ["fp8", "nf4"].includes(s.checkpoint) && isDefaultSingle) ||
            isVerifiedRtx5090Dev46 ||
            (s.hw === "mi350x" && ["dev46", "dev46fp8"].includes(s.checkpoint) && isDefaultSingle));
        const status = errors.length ? "error" : verified ? "verified" : "unverified";
        const flags = [...p.flags];
        if (!flags.some((flag) => flag.startsWith("--port "))) flags.push("--port {{PORT}}");
        const summary = [
          "TP " + topology.tp_size,
          "Ulysses " + topology.ulysses_degree,
          ...(topology.ring_degree > 1 ? ["Ring " + topology.ring_degree] : []),
          ...(topology.kv_gather_degree > 1 ? ["K/V gather " + topology.kv_gather_degree] : []),
          ...(topology.ring_degree <= 1 && topology.kv_gather_degree <= 1 ? ["Ring 1"] : []),
        ];
        return {
          match: { hw: s.hw },
          nnodes: 1,
          verified,
          flags,
          env: p.env || [],
          builder: {
            topology,
            topologySummary: summary.join(" / "),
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
