export const config = (() => {
  const NVIDIA_DATACENTER = ["b200", "b300", "h200", "h100"];
  const NVIDIA_LOCAL_AI = ["rtxpro6000", "dgx-spark", "rtx5090", "rtx4090"];
  const NVIDIA_ALL = [...NVIDIA_DATACENTER, ...NVIDIA_LOCAL_AI];
  const modelOf = (s) =>
    ({
      "t2v-14b": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
      "i2v-14b": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
      "ti2v-5b": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    })[s.variant];
  const nvidiaLayout = (hw, gpus) => {
    if (hw === "h100") {
      if (gpus === 4) return { gpus: 4, cfg: 1, tp: 1, sp: 4, warmupFrames: null };
      if (gpus === 8) return { gpus: 8, cfg: 2, tp: 1, sp: 4, warmupFrames: 21 };
      return null;
    }
    if (gpus === 1) return { gpus: 1, cfg: 1, tp: 1, sp: 1, warmupFrames: null };
    if (gpus === 2) return { gpus: 2, cfg: 2, tp: 1, sp: 1, warmupFrames: null };
    if (gpus === 4) return { gpus: 4, cfg: 2, tp: 1, sp: 2, warmupFrames: null };
    if (gpus === 8) return { gpus: 8, cfg: 2, tp: 1, sp: 4, warmupFrames: null };
    return null;
  };
  const localAiLayout = (hw, gpus, variant) => {
    const small = variant === "ti2v-5b";
    if (hw === "dgx-spark") {
      return gpus === 1 ? { gpus: 1, cfg: 1, tp: 1, sp: 1 } : null;
    }
    if (hw === "rtxpro6000") {
      if (gpus === 1) return { gpus: 1, cfg: 1, tp: 1, sp: 1 };
      if (gpus === 2) return { gpus: 2, cfg: 2, tp: 1, sp: 1 };
      if (gpus === 4) return { gpus: 4, cfg: 2, tp: 1, sp: 2 };
      if (gpus === 8) return { gpus: 8, cfg: 2, tp: 1, sp: 4 };
      return null;
    }
    if (small) {
      if (gpus === 1) return { gpus: 1, cfg: 1, tp: 1, sp: 1 };
      if (gpus === 2) return { gpus: 2, cfg: 1, tp: 2, sp: 1 };
      if (gpus === 4) return { gpus: 4, cfg: 2, tp: 2, sp: 1 };
      if (gpus === 8) return { gpus: 8, cfg: 2, tp: 2, sp: 2 };
      return null;
    }
    if (gpus === 1) return { gpus: 1, cfg: 1, tp: 1, sp: 1 };
    if (gpus === 2) return { gpus: 2, cfg: 1, tp: 2, sp: 1 };
    if (gpus === 4) return { gpus: 4, cfg: 1, tp: 4, sp: 1 };
    if (gpus === 8) {
      return hw === "rtx5090"
        ? { gpus: 8, cfg: 2, tp: 4, sp: 1 }
        : { gpus: 8, cfg: 1, tp: 8, sp: 1 };
    }
    return null;
  };
  const canBeResident = (s) => {
    if (!NVIDIA_LOCAL_AI.includes(s.hw)) return true;
    if (s.hw === "rtxpro6000" || s.hw === "dgx-spark") return true;
    const gpus = Number(s.gpus_per_node);
    if (s.variant === "ti2v-5b") return s.hw === "rtx5090" ? gpus >= 1 : gpus >= 2;
    return gpus >= 4;
  };
  const defaultLocalAiPlacement = (s) => {
    if (s.hw === "rtxpro6000" || s.hw === "dgx-spark") return "resident";
    const gpus = Number(s.gpus_per_node);
    if (s.variant === "ti2v-5b") return gpus >= 2 ? "resident" : "offload";
    if (s.hw === "rtx5090") return gpus >= 4 ? "resident" : "offload";
    // On 4x RTX 4090 (24 GB), TP4 resident weights (~14.5 GiB during denoise)
    // leave tight headroom for 720p/81f activations; Auto stays on offload
    // while Resident remains selectable, and 8x RTX 4090 (TP8) defaults resident.
    return gpus >= 8 ? "resident" : "offload";
  };
  const resolvedPlacementOf = (s) => {
    if (["a2", "a3", "xeon"].includes(s.hw)) return "auto";
    if (s.placement && s.placement !== "auto") return s.placement;
    if (NVIDIA_DATACENTER.includes(s.hw)) return "resident";
    if (NVIDIA_LOCAL_AI.includes(s.hw)) return defaultLocalAiPlacement(s);
    return "offload";
  };
  const isFp8Verified = (s, placement = resolvedPlacementOf(s)) =>
    ["b200", "b300"].includes(s.hw) && s.variant === "t2v-14b" && placement === "resident";
  const plan = (s) => {
    const small = !s.variant.endsWith("14b");
    const ascend = ["a2", "a3"].includes(s.hw);
    const xeon = s.hw === "xeon";
    const nvidia = NVIDIA_DATACENTER.includes(s.hw);
    const localAi = NVIDIA_LOCAL_AI.includes(s.hw);
    const placement = resolvedPlacementOf(s);
    const requestedGpus = Number(s.gpus_per_node);
    const fast = ascend ? requestedGpus === 8 : requestedGpus > 1;
    let gpus = 1,
      tp = 1,
      sp = 1,
      cfg = 1;
    const flags = ["--model-path " + modelOf(s)];
    const errors = [];
    const warnings = [];
    if (ascend) {
      if (small) {
        gpus = fast ? 8 : s.hw === "a2" ? 1 : 2;
        sp = gpus;
        if (fast) flags.push("--sp-degree 8", "--num-gpus 8");
        else if (s.hw !== "a2") flags.push("--sp-degree 2", "--num-gpus 2");
      } else {
        tp = 2;
        sp = fast ? 4 : 1;
        gpus = fast ? 8 : s.hw === "a3" ? 2 : 4;
        flags.push("--tp-size 2");
        // Keep --sp-degree 1 when num_gpus > tp_size so ServerArgs does not auto-enable CFG splitting.
        if (sp > 1 || gpus > tp) flags.push("--sp-degree " + sp);
        if (gpus > 1) flags.push("--num-gpus " + gpus);
      }
      if (fast) flags.push("--attention-backend laser_attn");
      warnings.push("Ascend recipes count NPU chips; one A3 card has two chips.");
    } else if (xeon) {
      tp = 4;
      flags.push("--tp-size 4");
    } else if (nvidia) {
      const layout = nvidiaLayout(s.hw, requestedGpus);
      if (!layout) {
        errors.push(
          s.hw === "h100"
            ? "Single-node resident H100 recipes use 4 or 8 GPUs (80 GB cards need at least 4 GPUs at 720p)."
            : "Documented NVIDIA single-node recipes use 1, 2, 4, or 8 GPUs.",
        );
      } else {
        gpus = layout.gpus;
        cfg = layout.cfg;
        tp = layout.tp;
        sp = layout.sp;
        if (gpus > 1) flags.push("--num-gpus " + gpus);
        if (cfg > 1) flags.push("--cfg-parallel-size " + cfg);
        else if (s.hw === "h100" && gpus === 4) flags.push("--cfg-parallel-size 1");
        if (sp > 1) flags.push("--ulysses-degree " + sp);
        if (placement === "offload") {
          // NVIDIA datacenter Docker commands stay pinned to lmsysorg/sglang:v1.0.1,
          // which pre-dates --layerwise-background-copy.
          flags.push("--dit-layerwise-offload true");
        } else {
          flags.push("--performance-mode speed");
        }
        if (s.precision === "fp8") {
          flags.push("--quantization fp8");
          if (!isFp8Verified(s, placement)) {
            warnings.push(
              "Online FP8 (--quantization fp8) is validated for resident single-node B200/B300 T2V A14B; other combinations run unverified.",
            );
          }
        }
        if (s.variant === "t2v-14b") {
          flags.push("--warmup-resolutions 1280x720");
          if (layout.warmupFrames) flags.push("--warmup-num-frames " + layout.warmupFrames);
        }
      }
    } else if (localAi) {
      const layout = localAiLayout(s.hw, requestedGpus, s.variant);
      if (!layout) {
        errors.push(
          s.hw === "dgx-spark"
            ? "DGX Spark uses 1 GB10 GPU per node."
            : "Documented Local AI NVIDIA single-node recipes use 1, 2, 4, or 8 GPUs.",
        );
      } else {
        gpus = layout.gpus;
        cfg = layout.cfg;
        tp = layout.tp;
        sp = layout.sp;
        if (placement === "resident" && !canBeResident(s)) {
          errors.push(
            "Resident BF16 weights exceed available VRAM on this GPU count; use Layerwise offload or add GPUs to shard with TP.",
          );
        }
        if (gpus > 1) flags.push("--num-gpus " + gpus);
        if (cfg > 1) flags.push("--cfg-parallel-size " + cfg);
        if (tp > 1) flags.push("--tp-size " + tp);
        if (sp > 1) flags.push("--ulysses-degree " + sp);
        if (placement === "resident") {
          flags.push("--performance-mode speed");
          if (s.hw === "rtx4090" && !small && gpus === 4) {
            warnings.push(
              "On 4× RTX 4090 (24 GB), TP4 resident A14B weights (~14.5 GiB during denoise with auto text_encoder snapshot-offload) are tight at 720p/81f; use 480p or Layerwise offload if activations OOM.",
            );
          }
          if (s.hw === "rtx5090" && small && gpus === 1) {
            warnings.push(
              "On 1× RTX 5090 (32 GB), resident TI2V-5B (~22 GiB weights) can be tight at 720p; use Auto/Layerwise offload if activations OOM.",
            );
          }
        } else if (
          (s.hw === "rtx5090" && ((small && gpus === 1) || (!small && tp >= 2))) ||
          (s.hw === "rtx4090" && !small && tp >= 4)
        ) {
          // One active TP-sharded expert (7-14 GiB) fits on GPU via component offload
          // while streaming UMT5 and keeping the tiny (~0.5 GiB) Wan VAE resident.
          flags.push(
            "--performance-mode memory",
            "--layerwise-offload-components text_encoder",
            "--layerwise-background-copy",
          );
        } else if (s.hw === "rtxpro6000" || s.hw === "dgx-spark") {
          flags.push("--dit-layerwise-offload true");
          if (s.hw === "rtxpro6000") {
            flags.push("--layerwise-background-copy");
          } else {
            warnings.push(
              "DGX Spark shares 128 GB unified memory between CPU and GPU; Resident (--performance-mode speed) is preferred over offload for Wan2.2 (~67.5 GiB A14B).",
            );
          }
        } else {
          // Keep the tiny (~0.5 GiB) Wan VAE resident while streaming DiT and UMT5.
          flags.push(
            "--performance-mode memory",
            "--layerwise-offload-components dit,text_encoder",
            "--layerwise-background-copy",
          );
        }
        if (s.precision === "fp8") {
          flags.push("--quantization fp8");
          warnings.push(
            "Online FP8 (--quantization fp8) is validated for resident single-node B200/B300 T2V A14B; Local AI runs are unverified.",
          );
        }
      }
    } else {
      if (placement === "resident") flags.push("--performance-mode speed");
      else flags.push("--dit-layerwise-offload true", "--layerwise-background-copy");
      if (fast) {
        gpus = 4;
        cfg = 2;
        sp = 2;
        flags.push("--num-gpus 4", "--ulysses-degree 2", "--enable-cfg-parallel");
      }
    }
    const lora = {
      "t2v-14b": "Cseti/wan2.2-14B-Arcane_Jinx-lora-v1",
      "i2v-14b": "lightx2v/Wan2.2-Distill-Loras",
    }[s.variant];
    if (!xeon && s.lora === s.variant && lora) flags.push("--lora-path " + lora);
    return {
      flags,
      gpus,
      cfg,
      placement,
      topology: { tp_size: tp, ulysses_degree: sp, ring_degree: 1 },
      env: xeon ? ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu"] : [],
      errors,
      warnings,
    };
  };
  const defaults = {
    hw: "b200",
    nodes: 1,
    gpus_per_node: 4,
    topology_mode: "auto",
    tp_size: 1,
    ulysses_degree: 2,
    ring_degree: 1,
    variant: "t2v-14b",
    placement: "auto",
    precision: "bf16",
    lora: "none",
  };
  const nvidiaVerified = (s) =>
    s.variant === "t2v-14b" &&
    s.lora === "none" &&
    resolvedPlacementOf(s) === "resident" &&
    (s.precision === "bf16" || (s.precision === "fp8" && isFp8Verified(s)));
  const nvidiaRecipes = [
    ...["b200", "b300"].flatMap((hw) => [
      { id: `${hw}-resident-1`, hw, nodes: 1, gpus_per_node: 1, placement: "resident", tp_size: 1, ulysses_degree: 1, ring_degree: 1, verifiedWhen: nvidiaVerified },
      { id: `${hw}-resident-2`, hw, nodes: 1, gpus_per_node: 2, placement: "resident", tp_size: 1, ulysses_degree: 1, ring_degree: 1, verifiedWhen: nvidiaVerified },
      { id: `${hw}-resident-4`, hw, nodes: 1, gpus_per_node: 4, placement: "resident", tp_size: 1, ulysses_degree: 2, ring_degree: 1, default: true, verifiedWhen: nvidiaVerified },
      { id: `${hw}-resident-8`, hw, nodes: 1, gpus_per_node: 8, placement: "resident", tp_size: 1, ulysses_degree: 4, ring_degree: 1, verifiedWhen: nvidiaVerified },
    ]),
    { id: "h200-resident-1-documented", hw: "h200", nodes: 1, gpus_per_node: 1, placement: "resident", tp_size: 1, ulysses_degree: 1, ring_degree: 1, unverified: true },
    { id: "h200-resident-2", hw: "h200", nodes: 1, gpus_per_node: 2, placement: "resident", tp_size: 1, ulysses_degree: 1, ring_degree: 1, verifiedWhen: nvidiaVerified },
    { id: "h200-resident-4", hw: "h200", nodes: 1, gpus_per_node: 4, placement: "resident", tp_size: 1, ulysses_degree: 2, ring_degree: 1, default: true, verifiedWhen: nvidiaVerified },
    { id: "h200-resident-8", hw: "h200", nodes: 1, gpus_per_node: 8, placement: "resident", tp_size: 1, ulysses_degree: 4, ring_degree: 1, verifiedWhen: nvidiaVerified },
    { id: "h100-resident-4", hw: "h100", nodes: 1, gpus_per_node: 4, placement: "resident", tp_size: 1, ulysses_degree: 4, ring_degree: 1, default: true, verifiedWhen: nvidiaVerified },
    { id: "h100-resident-8", hw: "h100", nodes: 1, gpus_per_node: 8, placement: "resident", tp_size: 1, ulysses_degree: 4, ring_degree: 1, verifiedWhen: nvidiaVerified },
  ];
  const localAiDocumentedRecipes = [
    ...[1, 2, 4, 8].map((gpus) => {
      const s = { ...defaults, hw: "rtxpro6000", gpus_per_node: gpus };
      const p = plan(s);
      return {
        id: `rtxpro6000-${p.placement}-${gpus}-documented`,
        hw: "rtxpro6000",
        nodes: 1,
        gpus_per_node: gpus,
        placement: p.placement,
        ...p.topology,
        default: gpus === 1,
        unverified: true,
      };
    }),
    {
      id: "dgx-spark-resident-1-documented",
      hw: "dgx-spark",
      nodes: 1,
      gpus_per_node: 1,
      placement: "resident",
      tp_size: 1,
      ulysses_degree: 1,
      ring_degree: 1,
      default: true,
      unverified: true,
    },
    ...["rtx5090", "rtx4090"].flatMap((hw) =>
      [1, 2, 4, 8].map((gpus) => {
        const s = { ...defaults, hw, gpus_per_node: gpus };
        const p = plan(s);
        return {
          id: `${hw}-${p.placement}-${gpus}-documented`,
          hw,
          nodes: 1,
          gpus_per_node: gpus,
          placement: p.placement,
          ...p.topology,
          default: gpus === 1,
          unverified: true,
        };
      }),
    ),
  ];
  const otherDocumentedRecipes = ["mi300x", "mi325x", "mi355x", "a2", "a3", "xeon"].map((hw) => {
    const s = { ...defaults, hw, gpus_per_node: 1 };
    const p = plan(s);
    return {
      ...s,
      id: hw + "-documented",
      gpus_per_node: p.gpus,
      placement: p.placement,
      ...p.topology,
      default: true,
      unverified: true,
    };
  });
  const config = {
    modelName: "Wan2.2",
    supportedHardware: [
      "b200",
      "b300",
      "h200",
      "h100",
      "rtxpro6000",
      "dgx-spark",
      "rtx5090",
      "rtx4090",
      "mi300x",
      "mi325x",
      "mi355x",
      "a2",
      "a3",
      "xeon",
    ],
    hardware: [
      { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
      { id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "consumer" },
      { id: "rtx4090", label: "RTX 4090", vram: "24GB", vendor: "consumer" },
      { id: "a2", label: "Ascend A2", vram: "", vendor: "npu" },
      { id: "a3", label: "Ascend A3", vram: "2 NPUs / card", vendor: "npu" },
      { id: "xeon", label: "XEON", vram: "CPU", vendor: "cpu" },
    ],
    matchDims: [],
    overlayDims: [
      {
        id: "variant",
        title: "Checkpoint / task",
        scope: "base",
        default: "t2v-14b",
        options: [
          { id: "t2v-14b", label: "T2V A14B" },
          { id: "i2v-14b", label: "I2V A14B" },
          { id: "ti2v-5b", label: "TI2V 5B" },
        ],
      },
      {
        id: "placement",
        title: "Placement",
        scope: "serve",
        default: "auto",
        showWhen: (s) => !["a2", "a3", "xeon"].includes(s.hw),
        options: [
          {
            id: "auto",
            label: "Auto",
            description: "Resident (--performance-mode speed) when aggregate GPU memory fits; layerwise offload on constrained VRAM.",
          },
          {
            id: "resident",
            label: "Resident",
            disabled: (s) => !canBeResident(s),
            disableReason: "Resident BF16 weights exceed available VRAM on this GPU count; use Layerwise offload or add GPUs to shard with TP.",
            description: "Keep active model weights resident in GPU memory (--performance-mode speed; on tight dual-expert GPUs such as 96 GB cards, runtime auto-switches idle experts via snapshot-offload).",
          },
          {
            id: "offload",
            label: "Layerwise offload",
            description: "Stream DiT (and UMT5 on 24–32 GB cards) from host memory for lower VRAM while keeping the Wan VAE resident.",
          },
        ],
      },
      {
        id: "precision",
        title: "Precision",
        scope: "serve",
        docsHref: "/docs/sglang-diffusion/quantization",
        default: "bf16",
        showWhen: (s) => NVIDIA_ALL.includes(s.hw),
        options: [
          {
            id: "bf16",
            label: "BF16",
            recommended: true,
            description: "Reference BF16 weights for both 14B experts and the UMT5 text encoder, with native VAE precision (FP32 for T2V A14B).",
          },
          {
            id: "fp8",
            label: "Online FP8",
            soft: (s) => !isFp8Verified(s),
            softReason:
              "Validated for resident single-node B200/B300 T2V A14B. Other hardware, variants, and placements accept --quantization fp8 but have not been through a verification round.",
            description:
              "Online per-channel FP8 quantization of DiT linear weights with dynamic per-token activations (--quantization fp8); dense attention and UMT5 stay BF16, and the VAE keeps native precision (FP32 for T2V A14B).",
          },
        ],
      },
      {
        id: "lora",
        title: "LoRA",
        scope: "serve",
        default: "none",
        options: [
          { id: "none", label: "None" },
          {
            id: "t2v-14b",
            label: "Cseti/wan2.2-14B-Arcane_Jinx-lora-v1",
            showWhen: function anonymous(s) {
              return s.variant === "t2v-14b";
            },
            disabled: (s) => s.hw === "xeon",
            disableReason: "LoRA is not supported on Intel Xeon CPUs.",
          },
          {
            id: "i2v-14b",
            label: "lightx2v/Wan2.2-Distill-Loras",
            showWhen: function anonymous(s) {
              return s.variant === "i2v-14b";
            },
            disabled: (s) => s.hw === "xeon",
            disableReason: "LoRA is not supported on Intel Xeon CPUs.",
          },
        ],
      },
    ],
    commandBuilder: {
      defaultSelection: defaults,
      resource: {
        limits: {
          nodes: { min: 1, max: 1 },
          gpus_per_node: { min: 1, max: 8, disabledWhen: (s) => ["xeon", "dgx-spark"].includes(s.hw), disabledValue: 1 },
        },
        verifiedRecipes: [...nvidiaRecipes, ...localAiDocumentedRecipes, ...otherDocumentedRecipes],
        autoTopology: (s) => plan(s).topology,
        validateTopology: (s, t) => {
          const p = plan(s);
          const errors = [...(p.errors || [])];
          if (!config.supportedHardware.includes(s.hw)) errors.push("Choose a listed hardware platform.");
          if (Number(s.nodes) !== 1) errors.push("This recipe covers one node.");
          const count = Number(s.gpus_per_node);
          if (!Number.isInteger(count) || count < 1 || count > 8)
            errors.push("Choose an integer GPU count within the documented limits.");
          if (!p.errors.length && Number(s.gpus_per_node) !== p.gpus)
            errors.push("This recipe requires " + p.gpus + " GPUs / node.");
          if (
            !p.errors.length &&
            ["tp_size", "ulysses_degree", "ring_degree"].some((key) => Number(t[key]) !== p.topology[key])
          )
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
        const matched = config.commandBuilder.resource.verifiedRecipes.find(
          (entry) =>
            entry.hw === s.hw &&
            entry.nodes === Number(s.nodes) &&
            entry.gpus_per_node === Number(s.gpus_per_node) &&
            entry.placement === p.placement &&
            entry.tp_size === topology.tp_size &&
            entry.ulysses_degree === topology.ulysses_degree &&
            entry.ring_degree === topology.ring_degree,
        );
        const verified =
          errors.length === 0 &&
          !!matched &&
          !matched.unverified &&
          (!matched.verifiedWhen || matched.verifiedWhen(s));
        const status = errors.length ? "error" : verified ? "verified" : "unverified";
        const flags = [...p.flags];
        if (!flags.some((flag) => flag.startsWith("--host "))) flags.push("--host {{HOST_IP}}");
        if (!flags.some((flag) => flag.startsWith("--port "))) flags.push("--port {{PORT}}");
        const automaticSP =
          flags.find((flag) => flag.startsWith("--sp-degree ")) &&
          !flags.some((flag) => flag.startsWith("--ulysses-degree"));
        const summary = automaticSP
          ? ["TP " + topology.tp_size, "SP " + topology.ulysses_degree + " (runtime-selected exchange)"]
          : ["TP " + topology.tp_size, "Ulysses " + topology.ulysses_degree, "Ring " + topology.ring_degree];
        if (p.cfg > 1 || flags.includes("--enable-cfg-parallel")) summary.push("CFG 2");
        if (p.placement === "resident") summary.push("Resident");
        else if (p.placement === "offload") summary.push("Layerwise offload");
        if (NVIDIA_ALL.includes(s.hw) && s.precision === "fp8") summary.push("Online FP8");
        const warnings = [...(p.warnings || [])];
        if (!verified && errors.length === 0) {
          warnings.push("Documented recipe; this exact server and request combination has not been HTTP-verified.");
        }
        return {
          match: { hw: s.hw },
          nnodes: 1,
          verified,
          verificationStatus: verified ? "verified" : "unverified",
          flags,
          env: p.env || [],
          builder: {
            topology,
            topologySummary: p.summary || summary.join(" / "),
            errors,
            warnings,
            verification: { serve: status, request: status },
            resolvedSettings: {
              placement:
                p.placement === "resident"
                  ? "Resident"
                  : p.placement === "offload"
                    ? "Layerwise offload"
                    : undefined,
              precision: NVIDIA_ALL.includes(s.hw)
                ? s.precision === "fp8"
                  ? "Online FP8"
                  : "BF16"
                : undefined,
            },
          },
        };
      },
    },
    modelNames: { default: modelOf(defaults) },
    placeholders: {
      HOST_IP: { target: "command", label: "Server host", default: "0.0.0.0" },
      PORT: { target: "command", label: "Server port", default: "30000" },
      CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
      CURL_PORT: { target: "curl", label: "Request port", default: "30000" },
      INPUT_IMAGE: { target: "curl", label: "Image path on the server", default: "/path/to/input.png" },
    },
    curl: (s) =>
      [
        "curl -sS http://{{CURL_HOST}}:{{CURL_PORT}}/v1/videos",
        "-H 'Content-Type: application/json'",
        "-d '" +
          JSON.stringify(
            {
              model: modelOf(s),
              prompt: "A quiet street at dusk",
              ...(s.variant.startsWith("i2v") ? { input_reference: "{{INPUT_IMAGE}}" } : {}),
            },
            null,
            2,
          ) +
          "'",
      ].join(" \\\n  "),
    runModes: (s) => (NVIDIA_DATACENTER.includes(s.hw) ? ["docker", "python"] : ["python"]),
    dockerImages: {
      b200: "lmsysorg/sglang:v1.0.1",
      b300: "lmsysorg/sglang:v1.0.1",
      h200: "lmsysorg/sglang:v1.0.1",
      h100: "lmsysorg/sglang:v1.0.1",
    },
    showPlaygroundLink: false,
    github: { cookbookModel: modelOf(defaults) },
  };
  return config;
})();
