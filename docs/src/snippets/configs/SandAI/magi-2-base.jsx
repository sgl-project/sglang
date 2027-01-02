// MAGI-2 (482B single-stage Magi2BasePipeline) deployment command builder.
// Source of truth for hardware x checkpoint x quality-gate launch flags and /v1/videos payloads.
export const config = (() => {
  const AMD = new Set(["mi355x", "mi350x"]);
  const BLACKWELL = new Set(["b300", "b200"]);
  const RTX = new Set(["rtxpro6000", "rtx5090"]);
  const NVFP4_PROFILES = new Set(["nvfp4_cost", "nvfp4_w4a4", "nvfp4_w4a16"]);

  const effectiveQuality = (s) => {
    if (s.quality !== "auto") return s.quality;
    return s.profile === "dense" ? "lossless" : "high";
  };

  const supportsOfficial = (s) =>
    !RTX.has(s.hw) && !(s.hw === "h200" && Number(s.gpus_per_node) === 2);

  const supportsMultiNode = (s) =>
    !RTX.has(s.hw) &&
    s.hw !== "ascend950" &&
    s.checkpoint === "official" &&
    [4, 8].includes(Number(s.gpus_per_node));

  const effectiveRing = (s) =>
    s.topology_mode === "manual" ? Number(s.ring_degree || 1) : Number(s.nodes || 1);

  const supportsGptq = (s) =>
    s.hw === "h200" || RTX.has(s.hw);

  const singlePro = (s) => s.hw === "rtxpro6000" && Number(s.gpus_per_node) === 1;
  const dualPro = (s) => s.hw === "rtxpro6000" && Number(s.gpus_per_node) === 2;
  const quad5090 = (s) => s.hw === "rtx5090" && Number(s.gpus_per_node) === 4;
  const rtxFaPrefetch = (s) =>
    (quad5090(s) && s.checkpoint === "gptq_int4") ||
    (RTX.has(s.hw) && Number(s.gpus_per_node) === 1 &&
      (s.checkpoint === "gptq_int4" || (s.hw === "rtx5090" && s.checkpoint === "nvfp4_prequant")));
  const rtxSol = (s) =>
    ((singlePro(s) || dualPro(s) || quad5090(s)) && s.checkpoint === "gptq_int4") ||
    (dualPro(s) && s.checkpoint === "nvfp4_prequant");
  const jointS6 = (s) => s.profile === "rtx_sol" && s.checkpoint === "gptq_int4" && (singlePro(s) || quad5090(s));
  const supportsNvfp4 = (s) => {
    const n = Number(s.gpus_per_node);
    return (BLACKWELL.has(s.hw) && n === 4) || (RTX.has(s.hw) && n === 1) || dualPro(s);
  };
  const nvfp4Requirement = "Use 4 × B300/B200, 1 × RTX 5090 or 1–2 × RTX PRO 6000. Dual RTX requires prequantized mixed or W4A4 experts.";

  const supportsFp8 = (s) => {
    const n = Number(s.gpus_per_node);
    return (
      (BLACKWELL.has(s.hw) && n === 4) ||
      (s.hw === "h200" && [4, 8].includes(n)) ||
      (AMD.has(s.hw) && [4, 8].includes(n))
    );
  };

  const supportsSol = (s) =>
    Number(s.nodes || 1) === 1 &&
    effectiveRing(s) === 1 &&
    ((s.hw === "b300" && Number(s.gpus_per_node) === 4) ||
      (s.hw === "h200" && [4, 8].includes(Number(s.gpus_per_node))));

  const residentLayersOf = (hw, n, profile) => {
    if (hw === "ascend950") return profile === "mxfp8" ? 30 : 40;
    if (profile === "gptq_int4" || NVFP4_PROFILES.has(profile)) {
      return hw === "rtx5090" ? 0 : 40;
    }
    if (profile === "dense") {
      if (hw === "b300") return n === 8 ? 40 : 30;
      if (hw === "b200") return n === 8 ? 32 : 18;
      if (hw === "h200") return n === 8 ? 24 : n === 4 ? 12 : 0;
      if (hw === "rtxpro6000") return 0;
      if (AMD.has(hw)) return n === 8 ? 40 : 30;
    }
    if (hw === "h200" && n === 4) return 16;
    return 40;
  };

  const tierOf = (hw, profile) => {
    if (profile === "gptq_int4") return "gptq_int4";
    if (NVFP4_PROFILES.has(profile)) return profile;
    if (profile === "a8w4") return "mxfp4_fast";
    if (profile !== "fp8_dense" && profile !== "fp8_sol") return null;
    if (AMD.has(hw)) return "fp8_mxfp8attn";
    return hw === "h200" ? "fp8_experts_sm90" : "fp8_experts_fast";
  };

  const modelPathOf = (checkpoint) => {
    if (checkpoint === "gptq_int4") return "RadixArk/MAGI-2-INT4";
    if (checkpoint === "nvfp4_prequant") return "mesmertech/MAGI-2-NVFP4";
    return "sand-ai/MAGI-2";
  };

  const checkpointSummaryOf = (checkpoint) => {
    if (checkpoint === "gptq_int4") return "RadixArk/MAGI-2-INT4 (V1)";
    if (checkpoint === "nvfp4_prequant") return "mesmertech/MAGI-2-NVFP4";
    return "sand-ai/MAGI-2 (BF16)";
  };

  const profileSummaryOf = (hw, profile) => {
    if (hw === "ascend950") return profile === "mixed" ? "MXFP8 + MXFP4 ×16" : "MXFP8";
    if (profile === "dense") return "BF16 dense";
    return profile === "fp8_sol" ? tierOf(hw, profile) + " + Sol" : tierOf(hw, profile);
  };

  // Server checks cover the launch profile. Request checks also require a
  // matching input mode, quality, duration and cache schedule.
  const verificationFor = (s, nodes, n, tp, sp, ring, quality) => {
    const result = { serve: "unverified", request: "unverified" };
    if (tp !== 1 || s.distill_lora === "radixark") return result;

    if (ring > 1 || nodes > 1) {
      if (s.checkpoint !== "official" || s.hw !== "mi355x" || n !== 8 || ring !== 2) {
        return result;
      }
      const dense = s.profile === "dense";
      const fp8 = s.profile === "fp8_dense";
      const a8w4 = s.profile === "a8w4";
      if (nodes === 2 && sp === 8) {
        if (dense) {
          result.serve = "verified";
          if (
            s.mode === "text" &&
            quality === "lossless" &&
            s.cache === "off" &&
            ["smoke", "low", "full", "long"].includes(s.clip)
          ) {
            result.request = "verified";
          }
        } else if (fp8) {
          result.serve = "verified";
          if (
            s.mode === "text" &&
            quality === "high" &&
            ((s.cache === "off" && ["smoke", "low", "full"].includes(s.clip)) ||
              (s.cache === "s5" && ["low", "full"].includes(s.clip)))
          ) {
            result.request = "verified";
          }
        } else if (a8w4) {
          result.serve = "verified";
          if (
            s.mode === "text" &&
            quality === "high" &&
            ((s.cache === "off" && ["smoke", "full", "long"].includes(s.clip)) ||
              (s.cache === "s5" && ["low", "full"].includes(s.clip)))
          ) {
            result.request = "verified";
          }
        }
      } else if (nodes === 1 && sp === 4 && (dense || fp8)) {
        result.serve = "offline";
        if (
          s.mode === "text" &&
          s.clip === "full" &&
          s.cache === "off" &&
          ((dense && quality === "lossless") || (fp8 && quality === "high"))
        ) {
          result.request = "offline";
        }
      }
      return result;
    }

    const singleW4A4 = RTX.has(s.hw) && n === 1 && s.checkpoint === "nvfp4_prequant" && s.profile === "nvfp4_w4a4";
    if (
      singleW4A4 ||
      (s.profile === "rtx_prefetch" && rtxFaPrefetch(s)) ||
      (s.profile === "rtx_sol" && rtxSol(s))
    ) {
      result.serve = "offline";
      const cache = jointS6(s) ? "s6_joint" : "off";
      if (s.mode === "text" && s.clip === "five" && quality === "high" && s.cache === cache) {
        result.request = "offline";
      }
      return result;
    }

    const dense = s.profile === "dense";
    const fp8 = s.profile === "fp8_dense" || s.profile === "fp8_sol";
    const official = s.checkpoint === "official";
    const hopper = s.hw === "h200";
    const bf16Http = official && hopper && dense && [4, 8].includes(n);
    const fp8Http = official && (hopper || s.hw === "b300") && fp8 && n === 4;
    if (bf16Http || fp8Http || (official && s.hw === "ascend950")) {
      result.serve = "verified";
    } else if (
      (official && s.hw === "b300" && n === 4 && (dense || NVFP4_PROFILES.has(s.profile))) ||
      (official && hopper && n === 8 && fp8) ||
      (official && hopper && n === 1 && dense) ||
      (s.checkpoint === "gptq_int4" && hopper && [1, 4].includes(n) && s.profile === "gptq_int4") ||
      (official && s.hw === "mi355x" && n === 8)
    ) {
      result.serve = "offline";
    }

    if (s.mode !== "text" || result.serve === "unverified" || s.hw === "ascend950") return result;
    const smoke = s.clip === "smoke";
    const full = s.clip === "full";
    const off = s.cache === "off";
    const s5 = s.cache === "s5";
    if (
      (bf16Http && quality === "lossless" && smoke && (off || (n === 4 && s5))) ||
      (fp8Http && quality === "high" && ((smoke && off) || (full && s5)))
    ) {
      result.request = "verified";
    } else if (
      (official && hopper && n === 1 && dense && smoke && off && quality === "lossless") ||
      (official && !NVFP4_PROFILES.has(s.profile) && dense && full && off && quality === "lossless" && n >= 4) ||
      (official && !dense && !NVFP4_PROFILES.has(s.profile) && full && s5 && quality === "high") ||
      (official && s.hw === "b300" && dense && smoke && off && quality === "exact")
    ) {
      result.request = "offline";
    }
    return result;
  };

  const config = {
    modelName: "MAGI-2",
    supportedHardware: ["b300", "b200", "h200", "rtxpro6000", "rtx5090", "mi355x", "mi350x", "ascend950"],
    hardware: [
      { id: "rtxpro6000", label: "RTX PRO 6000 Blackwell", vram: "96GB", vendor: "blackwell" },
      { id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "consumer" },
      { id: "ascend950", label: "Ascend 950", vendor: "npu", vram: "128GB / 96GB" },
    ],
    groupHardware: true,
    matchDims: [],
    runModes: ["python"],
    showPlaygroundLink: false,
    placeholders: {
      CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
      CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
    },
    overlayDims: [
      {
        id: "checkpoint",
        title: "Checkpoint",
        scope: "base",
        default: "official",
        description: "Choose official BF16 weights or a prequantized 4-bit expert checkpoint. Companion codecs auto-download on first run, or override locally with --component-paths.*.",
        learnMore: "#derivative-checkpoints",
        options: [
          {
            id: "official",
            label: "Official BF16",
            subtitle: "sand-ai/MAGI-2",
            recommendedWhen: (s) => !RTX.has(s.hw) && !(s.hw === "h200" && [1, 2].includes(Number(s.gpus_per_node))),
            description: "Official 482B weights (sand-ai/MAGI-2). Supports BF16 dense, FP8, AMD A8W4, and load-time NVFP4 on 4 × B300/B200.",
            disabled: (s) => !supportsOfficial(s),
            disableReason: "RTX workstation recipes and 2 × H200 use prequantized 4-bit weights; select GPTQ INT4 (RadixArk/MAGI-2-INT4) or Pre-quantized NVFP4.",
          },
          {
            id: "gptq_int4",
            label: "GPTQ INT4",
            subtitle: "RadixArk/MAGI-2-INT4",
            recommendedWhen: (s) => RTX.has(s.hw) || (s.hw === "h200" && [1, 2].includes(Number(s.gpus_per_node))),
            description: "Prepacked asymmetric INT4 experts (271 GiB on disk) for H200, RTX PRO 6000 and RTX 5090.",
            disabled: (s) => !supportsGptq(s),
            disableReason: "GPTQ INT4 experts require NVIDIA Hopper (H200) or SM120 (RTX PRO 6000 / RTX 5090).",
          },
          {
            id: "nvfp4_prequant",
            label: "Pre-quantized NVFP4",
            subtitle: "mesmertech/MAGI-2-NVFP4",
            description: "Prepacked NVFP4 experts (~243 GiB). Skips the BF16 load-time quantization RAM spike.",
            disabled: (s) => !supportsNvfp4(s),
            disableReason: nvfp4Requirement,
          },
        ],
      },
      {
        id: "distill_lora",
        title: "Distillation LoRA",
        scope: "serve",
        default: "off",
        description: "Optional pluggable LoRA adapter (~1.14 GiB) on non-expert layers for low-step inference without re-downloading ~900 GB base weights.",
        learnMore: "#derivative-checkpoints",
        options: [
          {
            id: "off",
            label: "None (16-step base)",
            description: "Run the selected base checkpoint directly with its default 16-step schedule.",
          },
          {
            id: "radixark",
            label: "MAGI-2-Ludicrous-Preview (LoRA)",
            subtitle: "RadixArk/MAGI-2-Ludicrous-Preview",
            description: "Pluggable 1.14 GiB BF16 LoRA adapter for flexible low-step ODE inference (adjustable num_inference_steps per request; e.g., 6 steps for the initial checkpoint). Supports runtime merge/unmerge.",
            disabled: (s) => s.hw === "ascend950",
            disableReason: "MAGI-2 LoRA adapters are not enabled on Ascend NPU recipes.",
          },
        ],
      },
      {
        id: "mode",
        title: "Input",
        scope: "request",
        default: "text",
        description: "For image inputs, keep the first frame, the references or both. Use server-readable paths.",
        learnMore: "#5-send-a-request",
        options: [
          { id: "text", label: "Text" },
          { id: "refs", label: "First frame + references" },
        ],
      },
      {
        id: "profile",
        title: "Server profile",
        scope: "serve",
        default: "dense",
        description: "Restart the server to change weight precision or attention backend.",
        learnMore: "#4-choose-a-hardware-configuration",
        options: [
          {
            id: "mxfp8",
            showWhen: (s) => s.hw === "ascend950",
            label: "MXFP8 streamed",
            description: "Keep 30 of 40 DiT blocks resident and stream ten from host memory.",
          },
          {
            id: "mixed",
            showWhen: (s) => s.hw === "ascend950",
            label: "MXFP8 + MXFP4 ×16",
            description: "Keep the DiT resident and use MXFP4 for routed experts in blocks 10–25.",
          },
          {
            id: "dense",
            showWhen: (s) => s.hw !== "ascend950" && s.checkpoint === "official",
            label: "BF16 dense",
            recommended: true,
            description: "Exact or lossless BF16 reference on NVIDIA and AMD GPUs.",
            disabled: (s) => !supportsOfficial(s),
            disableReason: "BF16 dense targets 1/4/8 × H200 or 4/8 × B300/B200/MI355X/MI350X.",
          },
          {
            id: "fp8_dense",
            showWhen: (s) => s.hw !== "ascend950" && s.checkpoint === "official",
            label: "FP8 experts",
            description: "Select W8-S5 for Balanced. NVIDIA uses FlashAttention. AMD keeps attention in BF16 for steps 0–3 before switching video attention to MXFP8.",
            disabled: (s) => !supportsFp8(s),
            disableReason: "FP8 experts target 4 × B300/B200, 4/8 × H200, or 4/8 × MI355X/MI350X.",
          },
          {
            id: "fp8_sol",
            showWhen: (s) => s.hw !== "ascend950" && s.checkpoint === "official",
            label: "FP8 + Sol",
            description: "For Fast on NVIDIA, set up Sol with LSE support and select W8-S5. Use a 10-second clip to check sparse execution.",
            disabled: (s) => !supportsSol(s),
            disableReason: "Sol-Attn targets single-node 4 × B300 or 4/8 × H200 with Ring 1 (ring_degree > 1 falls back to dense Ring; select BF16 dense or FP8 experts for multi-node).",
          },
          {
            id: "a8w4",
            showWhen: (s) => s.hw !== "ascend950" && s.checkpoint === "official",
            label: "A8W4 experts",
            description: "Select W8-S5 for Fast on eight MI355Xs. MXFP4 experts use W4A16 for audio and text. Keep the DiT resident.",
            disabled: (s) => !AMD.has(s.hw),
            disableReason: "Requires AMD gfx950 (MI350X or MI355X).",
          },
          {
            id: "nvfp4_cost",
            showWhen: (s) =>
              s.hw !== "ascend950" &&
              (s.checkpoint === "nvfp4_prequant" || (s.checkpoint === "official" && BLACKWELL.has(s.hw))),
            label: "NVFP4 mixed",
            recommendedWhen: (s) => s.checkpoint === "nvfp4_prequant",
            description: "Keeps BF16 activations for steps 0–1 and all audio/text tokens; later video tokens use FP4. Best audio/video balance among NVFP4 tiers.",
            disabled: (s) => !supportsNvfp4(s),
            disableReason: nvfp4Requirement,
          },
          {
            id: "nvfp4_w4a4",
            showWhen: (s) =>
              s.hw !== "ascend950" &&
              (s.checkpoint === "nvfp4_prequant" || (s.checkpoint === "official" && BLACKWELL.has(s.hw))),
            label: "NVFP4 W4A4",
            description: "Uses FP4 activations throughout. Fastest NVFP4 path; check speech timing and lip sync before deployment.",
            disabled: (s) => !supportsNvfp4(s),
            disableReason: nvfp4Requirement,
          },
          {
            id: "nvfp4_w4a16",
            showWhen: (s) =>
              s.hw !== "ascend950" &&
              (s.checkpoint === "nvfp4_prequant" || (s.checkpoint === "official" && BLACKWELL.has(s.hw))),
            label: "NVFP4 W4A16",
            description: "Unpacks FP4 experts to BF16 activations throughout. Highest NVFP4 fidelity with extra workspace and compute.",
            disabled: (s) => !supportsNvfp4(s) || dualPro(s),
            disableReason: nvfp4Requirement,
          },
          {
            id: "gptq_int4",
            showWhen: (s) => s.hw !== "ascend950" && s.checkpoint === "gptq_int4",
            label: "GPTQ INT4 experts",
            recommendedWhen: (s) => s.checkpoint === "gptq_int4",
            description: "Unpacks prepacked asymmetric INT4 experts (group 64) to BF16. Auto-places resident on 4/8 × H200 and streams on 1/2 × H200 or RTX GPUs.",
            disabled: (s) => !supportsGptq(s),
            disableReason: "GPTQ INT4 experts require NVIDIA Hopper (H200) or SM120 (RTX PRO 6000 / RTX 5090).",
          },
          {
            id: "rtx_prefetch",
            showWhen: rtxFaPrefetch,
            label: "FA + expert prefetch",
            description: "Prefetch experts on one RTX GPU or four RTX 5090s with GPTQ INT4. Use local NVMe when weights exceed host RAM.",
            learnMore: "#rtx-blackwell",
          },
          {
            id: "rtx_sol",
            showWhen: rtxSol,
            label: "Sol + expert prefetch",
            description: "Experimental. Use the 5s text clip. Protect four dense steps for INT4 or two for mixed NVFP4. Set up Sol with LSE support first.",
            learnMore: "#rtx-blackwell",
          },
        ],
      },
      {
        id: "quality",
        title: "Quality gate",
        scope: "request",
        default: "auto",
        description: "Controls exact vs lossless vs approximate fast paths per request. Evaluate approximate outputs visually and aurally rather than relying on PSNR against BF16 alone.",
        learnMore: "#3-quality-gates-and-evaluation-caveats",
        options: [
          {
            id: "auto",
            label: "Auto",
            recommended: true,
            description: "Selects lossless on BF16 dense servers and high on quantized servers.",
          },
          {
            id: "exact",
            label: "Exact (native)",
            description: "Use reference math and token ordering with caching and fast reductions off. Verify parity on your hardware.",
            disabled: (s) => s.profile !== "dense" || s.cache !== "off" || effectiveRing(s) > 1,
            disableReason: "Exact native parity requires BF16 dense with Cache-DiT off and Ring 1 (ring_degree > 1 does not support quality=\"exact\").",
          },
          {
            id: "lossless",
            label: "Lossless",
            description: "Same BF16 math with fused kernels, modality-grouped multi-ref packing and SDMA overlap.",
            disabled: (s) => s.profile !== "dense",
            disableReason: "Quantized server profiles require quality=\"high\" on the request.",
          },
          {
            id: "high",
            label: "High (lossy)",
            description: "Enables FP8/NVFP4/GPTQ INT4/MXFP4 experts and approximate fast paths. Validate perceptual video and speech quality on your checkpoint.",
          },
        ],
      },
      {
        id: "clip",
        title: "Clip",
        scope: "request",
        default: "smoke",
        description: "Start with two seconds before scaling duration and activation memory.",
        learnMore: "#5-send-a-request",
        options: [
          { id: "smoke", label: "2s · 720p · 25 fps" },
          { id: "five", label: "5s · 720p · 25 fps", showWhen: (s) => RTX.has(s.hw) },
          { id: "full", label: "10s · 720p · 25 fps" },
          { id: "low", label: "10s · 540p · 12.5 fps" },
          { id: "long", label: "30s · 720p · 25 fps" },
        ],
      },
      {
        id: "cache",
        title: "Cache-DiT",
        scope: "request",
        default: "off",
        description: "Select a 16-step schedule per request. On Ascend, cached steps also skip the separate audio update by default.",
        learnMore: "#6-check-speed-and-quality",
        options: [
          { id: "off", label: "Off" },
          {
            id: "s5",
            label: "W8-S5 (five skips)",
            description: "Skips video on steps 8, 10, 11, 13 and 14. On NVIDIA and AMD, audio runs every step if the video KV cache fits.",
            disabled: (s) => s.quality === "exact" || s.distill_lora === "radixark",
            disableReason: "The 16-step Cache-DiT presets are disabled for exact native parity and low-step distilled LoRA requests.",
          },
          {
            id: "s4",
            label: "W9-S4 (four skips)",
            description: "Conservative 4-skip schedule (steps 9, 11, 13, 14) for speech-heavy clips.",
            disabled: (s) => s.quality === "exact" || s.distill_lora === "radixark",
            disableReason: "The 16-step Cache-DiT presets are disabled for exact native parity and low-step distilled LoRA requests.",
          },
          {
            id: "s6",
            label: "S6 (six skips)",
            description: "Skips video on steps 6, 8, 10, 11, 13, 14; check speech onset on dialogue clips.",
            disabled: (s) => s.quality === "exact" || s.distill_lora === "radixark",
            disableReason: "The 16-step Cache-DiT presets are disabled for exact native parity and low-step distilled LoRA requests.",
          },
          {
            id: "s6_joint",
            label: "S6 joint (audio + video)",
            showWhen: (s) => jointS6(s) && s.distill_lora !== "radixark",
            description: "First-order TaylorSeer skips six steps for both audio and video. Check speech timing and available VRAM.",
          },
        ],
      },
    ],
    commandBuilder: {
      defaultSelection: {
        hw: "b300",
        nodes: 1,
        gpus_per_node: 4,
        topology_mode: "auto",
        tp_size: 1,
        ulysses_degree: 4,
        ring_degree: 1,
      },
      resource: {
        limits: {
          gpus_per_node: {
            min: 1,
            max: 8,
            allowedValues: (s) => {
              if (s.hw === "ascend950") return [8];
              if (s.hw === "rtxpro6000") return [1, 2];
              if (s.hw === "rtx5090") return [1, 2, 4];
              if (s.hw === "h200") return [1, 2, 4, 8];
              return [4, 8];
            },
          },
          nodes: {
            min: 1,
            max: 4,
            allowedValues: (s) => (supportsMultiNode(s) ? [1, 2, 3, 4] : [1]),
          },
        },
        verifiedRecipes: [
          { id: "ascend950-8", hw: "ascend950", checkpoint: "official", profile: "mxfp8", nodes: 1, gpus_per_node: 8, ulysses_degree: 8 },
          { id: "b300-4", hw: "b300", checkpoint: "official", profile: "dense", nodes: 1, gpus_per_node: 4, unverified: true },
          { id: "b200-4", hw: "b200", checkpoint: "official", profile: "dense", nodes: 1, gpus_per_node: 4, unverified: true },
          { id: "h200-8", hw: "h200", checkpoint: "official", profile: "dense", nodes: 1, gpus_per_node: 8 },
          { id: "rtxpro6000-1", hw: "rtxpro6000", checkpoint: "gptq_int4", profile: "gptq_int4", nodes: 1, gpus_per_node: 1, unverified: true },
          { id: "rtx5090-1", hw: "rtx5090", checkpoint: "gptq_int4", profile: "gptq_int4", nodes: 1, gpus_per_node: 1, unverified: true },
          { id: "mi355x-8", hw: "mi355x", checkpoint: "official", profile: "dense", nodes: 1, gpus_per_node: 8, default: true, unverified: true },
          { id: "mi355x-16", hw: "mi355x", checkpoint: "official", profile: "dense", nodes: 2, gpus_per_node: 8, ulysses_degree: 8, ring_degree: 2 },
          { id: "mi350x-4", hw: "mi350x", checkpoint: "official", profile: "dense", nodes: 1, gpus_per_node: 4, unverified: true },
        ],
        autoTopology: (s) => {
          const nodes = Number(s.nodes || 1);
          const perNode = Number(s.gpus_per_node);
          return { tp_size: 1, ulysses_degree: perNode, ring_degree: nodes };
        },
        validateTopology: (s, t) => {
          const nodes = Number(s.nodes || 1);
          const n = Number(s.gpus_per_node);
          const world = nodes * n;
          const tp = Number(t.tp_size);
          const sp = Number(t.ulysses_degree);
          const ring = Number(t.ring_degree);
          const allowed = config.commandBuilder.resource.limits.gpus_per_node.allowedValues(s);
          const allowedNodes = config.commandBuilder.resource.limits.nodes.allowedValues(s);
          if (s.hw === "ascend950") {
            if (nodes !== 1 || n !== 8 || tp !== 1 || sp !== 8 || ring !== 1) {
              return ["Use one host with eight Ascend 950 NPUs, TP 1, Ulysses 8 and Ring 1 (ring_degree > 1 is not supported on Ascend NPU)."];
            }
            return [];
          }
          if (!allowedNodes.includes(nodes)) {
            return ["Multi-node Ring × Ulysses requires Official BF16 on 4 or 8 datacenter GPUs per node (B300, B200, H200, MI355X, MI350X)."];
          }
          if (!allowed.includes(n)) {
            return ["Use " + allowed.join("/") + " GPUs per node on this accelerator."];
          }
          if (
            !Number.isInteger(tp) || !Number.isInteger(sp) || !Number.isInteger(ring) ||
            tp < 1 || sp < 1 || ring < 1 ||
            tp * sp * ring !== world
          ) {
            return ["Require TP × Ulysses × Ring equal to total GPUs (" + world + " = " + nodes + " × " + n + ")."];
          }
          if (ring > 1) {
            if (tp !== 1) {
              return ["MAGI-2 cannot combine TP > 1 with Ring > 1; set TP to 1 when using Ring Attention."];
            }
            if (RTX.has(s.hw) || s.checkpoint !== "official") {
              return ["Ring Attention (ring_degree > 1) targets Official BF16 on datacenter GPUs (B300, B200, H200, MI355X, MI350X)."];
            }
            if (n % sp !== 0) {
              return ["MAGI-2 keeps EP and Qwen3.5 TP strictly intra-node: GPUs per node (" + n + ") must be divisible by Ulysses (" + sp + ")."];
            }
            if (![4, 8].includes(sp)) {
              return ["Ring Attention (ring_degree > 1) requires Ulysses 4 or 8 per node so EP stays at 4 or 8 inside each host."];
            }
            return [];
          }
          if (nodes !== 1) {
            return ["Multi-node deployments require Ring equal to at least the node count (" + nodes + ") so EP stays intra-node."];
          }
          if (
            tp > 1 &&
            (AMD.has(s.hw) ||
              RTX.has(s.hw) ||
              s.checkpoint !== "official" ||
              s.profile !== "dense" ||
              n < 4 ||
              s.cache !== "off" ||
              s.quality === "exact")
          ) {
            return ["For TP above 1, use 4 or 8 NVIDIA datacenter GPUs with Official BF16 dense, Ring 1, Cache-DiT off and a non-exact quality setting."];
          }
          return [];
        },
      },
      resolveDeployment: (s) => {
        const resource = config.commandBuilder.resource;
        const t = s.topology_mode === "manual" ? s : resource.autoTopology(s);
        const errors = resource.validateTopology(s, t);
        if (!config.supportedHardware.includes(s.hw)) errors.push("Unsupported accelerator.");
        const nodes = Number(s.nodes || 1);
        const n = Number(s.gpus_per_node);
        const totalGpus = nodes * n;
        const tp = Number(t.tp_size);
        const sp = Number(t.ulysses_degree);
        const ring = Number(t.ring_degree || 1);
        const ep = tp * sp;
        const ascend = s.hw === "ascend950";
        const amd = AMD.has(s.hw);
        const q = effectiveQuality(s);
        const rtx = s.profile === "rtx_sol";
        const sol = s.profile === "fp8_sol" || rtx;
        const prefetch = rtx || s.profile === "rtx_prefetch";
        const singlePrefetch = prefetch && n === 1;
        const nvfp4Tier = singlePrefetch ? "nvfp4_w4a4" : "nvfp4_cost";
        const profile = prefetch ? (s.checkpoint === "gptq_int4" ? "gptq_int4" : nvfp4Tier) : s.profile;

        if (s.checkpoint === "official" && !supportsOfficial(s)) {
          errors.push("Official BF16 is not supported on this GPU count; choose GPTQ INT4 (RadixArk/MAGI-2-INT4) or Pre-quantized NVFP4.");
        }
        if (s.checkpoint === "gptq_int4" && !supportsGptq(s)) {
          errors.push("GPTQ INT4 (RadixArk/MAGI-2-INT4) requires NVIDIA Hopper (H200) or SM120 (RTX PRO 6000 / RTX 5090).");
        }
        if (s.distill_lora === "radixark") {
          if (ascend) {
            errors.push("MAGI-2 LoRA adapters are not enabled on Ascend NPU recipes.");
          }
          if (s.cache !== "off") {
            errors.push("The magi2_s4/s5/s6 Cache-DiT presets target 16-step sampling; set Cache-DiT to Off when using RadixArk/MAGI-2-Ludicrous-Preview.");
          }
        }
        if (s.cache === "s6_joint" && !jointS6(s)) {
          errors.push("S6 joint requires INT4 and Sol + expert prefetch on one RTX PRO 6000 or four RTX 5090s.");
        }
        if (s.profile === "fp8_sol" && !supportsSol(s)) {
          errors.push(
            ring > 1 || nodes > 1
              ? "Sol-Attn is not supported with ring_degree > 1 (falls back to dense Ring Attention at runtime); choose FP8 experts or BF16 dense, or set Ring to 1."
              : "The Sol recipe requires 4 × B300, 4 × H200 or 8 × H200.",
          );
        }
        if (s.profile === "a8w4" && !amd) {
          errors.push("A8W4 requires AMD gfx950 (MI350X or MI355X).");
        }
        if (s.profile === "fp8_dense" && !supportsFp8(s)) {
          errors.push("FP8 experts require 4 × B300/B200, 4/8 × H200 or 4/8 × MI355X/MI350X.");
        }
        if (
          (s.checkpoint === "nvfp4_prequant" || NVFP4_PROFILES.has(profile)) &&
          (!supportsNvfp4(s) || (dualPro(s) && profile === "nvfp4_w4a16"))
        ) {
          errors.push(nvfp4Requirement);
        }
        if (s.profile === "gptq_int4" && !supportsGptq(s)) {
          errors.push("GPTQ INT4 experts require NVIDIA Hopper (H200) or SM120 (RTX PRO 6000 / RTX 5090).");
        }
        const profiles = config.overlayDims.find((dim) => dim.id === "profile").options;
        if (!profiles.some((opt) => opt.id === s.profile && opt.showWhen(s))) {
          errors.push("Selected server profile does not match the chosen checkpoint and accelerator.");
        }
        if (q === "exact" && (s.profile !== "dense" || s.cache !== "off" || ring > 1)) {
          errors.push(
            ring > 1
              ? 'Ring Attention (ring_degree > 1) does not support quality="exact"; select Lossless or Auto.'
              : "Exact native parity requires BF16 dense with Cache-DiT off.",
          );
        }
        if (q === "lossless" && s.profile !== "dense") {
          errors.push('Quantized profiles require quality="high" (or Auto).');
        }
        const env = ascend
          ? ["OMP_NUM_THREADS=64", "HCCL_ALGO=mesh", "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True", "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1"]
          : amd
            ? ["SGLANG_USE_AITER=1"]
            : ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"];

        if (s.hw === "mi355x" && n === 8) env.push("SGLANG_ROCM_MHA_V4=1");

        const flags = [
          "--model-path " + modelPathOf(s.checkpoint),
          ...(s.distill_lora === "radixark" ? ["--lora-path RadixArk/MAGI-2-Ludicrous-Preview"] : []),
          ...(totalGpus > 1 ? ["--num-gpus " + totalGpus] : []),
          ...(tp > 1 ? ["--tp-size " + tp] : []),
          ...(sp > 1 ? ["--ulysses-degree " + sp] : []),
          ...(ring > 1 ? ["--ring-degree " + ring] : []),
          ...(nodes > 1 ? ["--encoder-parallel fold"] : []),
          ...(ascend
            ? ["--attention-backend ascend_sparse_attn"]
            : sol
              ? ["--attention-backend sol_attn"]
              : amd && ring > 1
                ? ["--attention-backend aiter"]
                : []),
          "--warmup-mode off",
        ];

        if (sol) {
          const params = rtx ? { tau: 1.0, dense_steps: profile === "gptq_int4" ? 4 : 2, kv_splits: 1 } : {
            tau: 1.0,
            dense_steps: s.hw === "b300" ? 3 : n === 8 ? 4 : 2,
            kv_splits: "auto",
          };
          flags.push("--attention-backend-config '" + JSON.stringify(params) + "'");
        }

        const autoGptq = (s.hw === "h200" || (prefetch && quad5090(s))) && profile === "gptq_int4";
        const proSol = rtx && singlePro(s);
        const layers = proSol ? 14 : residentLayersOf(s.hw, ep, profile);
        const offload = !autoGptq && layers < 40;

        if (ascend) {
          if (s.profile === "mixed") env.push("SGLANG_MAGI2_EXPERT_MXFP4=gate_up_down:16");
          flags.push(
            "--pipeline-class-name Magi2BasePipeline",
            "--attention-backend-config sparsity=0.8",
            "--quantization mxfp8",
            "--pin-cpu-memory false",
            "--component-residency transformer=" + (offload ? "layerwise-offload" : "resident") +
              " text_encoder=component-offload vae=component-offload turbo_vae=component-offload audio_vae=component-offload",
          );
        } else if (!autoGptq) {
          flags.push(
            "--component-residency all=component-offload text_encoder=layerwise-offload dit=" +
              (offload ? "layerwise-offload" : "resident"),
          );
        }
        if (offload) {
          flags.push("--dit-layerwise-resident-layers " + layers);
          if (layers > 0) {
            flags.push(
              "--dit-layerwise-residency-policy " + (proSol ? "leading" : "strided"),
              "--dit-layerwise-residency-lifetime permanent",
            );
          }
          flags.push("--dit-offload-prefetch-size 1");
        }

        const tier = tierOf(s.hw, profile);
        const isFp8 = s.profile === "fp8_dense" || s.profile === "fp8_sol";
        if (tier && !errors.length) {
          env.push("SGLANG_MAGI2_BASE_TIER=" + tier);
          if (prefetch) flags.push("--layerwise-prefetch-size experts=1");
          if (singlePrefetch) {
            flags.push("--pin-cpu-memory false", "--disable-conditioning-cache");
            if (tier === "nvfp4_w4a4") env.push('TMPDIR="${TMPDIR:?Set TMPDIR to a local NVMe directory}"');
          }
          if (prefetch && quad5090(s)) flags.push("--disable-conditioning-cache");
          if (rtx && profile === "nvfp4_cost") flags.push("--component-paths.dense RadixArk/MAGI-2-INT4/v1/MAGI-2-int4/base");
          if (BLACKWELL.has(s.hw) && isFp8) env.push("SGLANG_MAGI2_SM103_EP_OVERLAP=1");
          if (s.hw === "h200" && ep === 8 && isFp8) {
            env.push("SGLANG_MAGI2_SM90_EP_DIRECT=1", "SGLANG_MAGI2_SM90_EP_OVERLAP=0");
          }
        }
        // Overlap pageable host-to-device transfers on discrete GPU recipes where
        // pinning is disabled (--pin-cpu-memory false) or streamed weights exceed
        // typical host pin budgets (1x H200 full-stack BF16, RTX 5090 offload).
        const pageableBackgroundCopy =
          !ascend &&
          (singlePrefetch ||
            (s.hw === "h200" && n === 1 && s.profile === "dense") ||
            (offload && s.hw === "rtx5090"));
        if (pageableBackgroundCopy) {
          flags.push("--layerwise-background-copy");
        }

        const verification = errors.length
          ? { serve: "error", request: "error" }
          : verificationFor(s, nodes, n, tp, sp, ring, q);
        const warnings = [];
        if (ring > 1 || nodes > 1) {
          if (nodes === 2 && s.hw === "mi355x" && n === 8 && ring === 2 && sp === 8 && ["dense", "fp8_dense", "a8w4"].includes(s.profile)) {
            if (verification.request !== "verified") {
              warnings.push("On 2 × 8 MI355X (U8×R2), HTTP /v1/videos is verified for selected text-to-video clip durations and Cache-DiT schedules; this exact request combination is unverified.");
            }
          } else if (nodes === 1 && s.hw === "mi355x" && n === 8 && ring === 2 && sp === 4 && (s.profile === "dense" || s.profile === "fp8_dense")) {
            warnings.push("1 × 8 MI355X U4×R2 was tested offline for 10s 720p parity.");
          } else {
            warnings.push("Full 482B multi-node Ring × Ulysses serving is currently verified only on 2 × 8 MI355X (U8×R2); this configuration is unverified.");
          }
          if (s.cache !== "off") {
            warnings.push("With ring_degree > 1, Cache-DiT automatically uses modality-split TaylorSeer instead of audio_never_skip (passing audio_never_skip=true raises an error). Check speech timing against Cache-DiT off.");
          }
        }
        if (verification.serve === "verified" && tier && !amd) {
          warnings.push("FP8 HTTP checks used development weights. Repeat the request with your checkpoint.");
        }
        if (s.checkpoint === "gptq_int4" && singlePrefetch) {
          warnings.push("The INT4 timings used cached weights. Reading from disk on every step can take longer.");
        }
        if (s.profile === "dense" && n === 1) {
          warnings.push("Single-GPU BF16 needs ~740–1000 GiB host RAM; for ~285 GiB host RAM on 1 × H200, switch Checkpoint to GPTQ INT4 (RadixArk/MAGI-2-INT4).");
        }
        if (NVFP4_PROFILES.has(profile) && RTX.has(s.hw)) {
          warnings.push("RTX NVFP4 requires FlashInfer with CuTe DSL and B12xMoEWrapper." +
            (singlePrefetch ? " Set TMPDIR to a private directory on local NVMe with at least 34 GiB free for dense weights." : " Budget ~300–340 GiB host RAM for expert streaming."));
        }
        if (profile === "nvfp4_w4a4") {
          warnings.push("NVFP4 W4A4 quantizes audio and early-step activations; check speech timing against NVFP4 mixed (nvfp4_cost).");
        }
        if (s.clip === "long") {
          warnings.push("Check memory through VAE decoding for 30s clips. See Fit longer clips for DiT offload settings.");
        }
        if (sol) {
          warnings.push("Check for MAGI-2 Sol attention active in the worker log. Short inputs and video references can fall back to FlashAttention.");
          if (proSol) {
            warnings.push("Use S6 joint for the 5s text recipe. It peaked at 90.69 GiB VRAM. Check speech timing.");
          } else if (rtx) {
            warnings.push("See Multi-GPU RTX recipes for 5s timings and memory. On a stall, disable expert prefetch.");
            if (profile === "nvfp4_cost") warnings.push("Uses BF16 dense projections from RadixArk/MAGI-2-INT4 via --component-paths.dense. Remove that flag to run mesmertech/MAGI-2-NVFP4 alone.");
          } else {
            if (s.clip === "low" && s.mode === "text") warnings.push("This 540p clip is too short for sparse attention and runs dense. Use FP8 experts instead.");
            if (s.mode !== "text") warnings.push("Check speech timing and reference identity against FP8 with FlashAttention.");
          }
        }
        if (tp > 1) {
          warnings.push("Tensor parallelism can change the output even with the same seed.");
        }
        if (offload && s.cache !== "off" && !(proSol && s.cache === "s6_joint")) {
          warnings.push("Start with Cache-DiT off. Verify layer streaming and audio on a short cached request before increasing duration.");
        }
        if (amd && (s.mode === "refs" || s.profile === "a8w4")) {
          warnings.push("Repeat this request and compare reference fidelity and speech timing before deployment.");
        }
        if (s.distill_lora === "radixark") {
          warnings.push("Adjust num_inference_steps per request to match your MAGI-2-Ludicrous-Preview checkpoint (6 is shown as an example for the initial release; not a fixed default).");
        }
        if (s.cache === "s6") {
          warnings.push("magi2_s6 skips video at step 6 (speech-onset window); listen carefully to dialogue starts.");
        }

        const residencySummary = autoGptq
          ? s.hw === "h200" && n >= 4
            ? "Auto GPTQ placement (resident experts)"
            : "Auto GPTQ placement (streamed experts)"
          : offload
            ? "Layerwise offload (" + layers + "/40" + (proSol ? " leading" : layers > 0 ? " strided" : " streaming") + ")"
            : RTX.has(s.hw)
              ? "Resident dense DiT + streamed 4-bit experts"
              : "Resident DiT (40/40)";

        const topologySummary = ring > 1
          ? (nodes > 1 ? nodes + " × " + n + " GPUs · " : "") +
            "Ulysses " + sp + " × Ring " + ring + " · EP " + ep + "/node · " + residencySummary
          : "TP " + tp + " × Ulysses " + sp + " · EP " + ep + " · " + residencySummary;

        return {
          match: { hw: s.hw },
          nnodes: nodes,
          verified: verification.serve === "verified" && verification.request === "verified",
          env,
          flags,
          builder: {
            topology: t,
            topologySummary,
            resolvedSettings: {
              checkpoint: checkpointSummaryOf(s.checkpoint),
              ...(s.distill_lora === "radixark" ? { lora: "RadixArk/MAGI-2-Ludicrous-Preview" } : {}),
              profile: profileSummaryOf(s.hw, profile) + (rtx ? " + Sol + prefetch" : prefetch ? " + FA + prefetch" : ""),
              quality: s.quality === "auto" ? "Auto (" + q + ")" : q,
            },
            errors,
            warnings,
            verification,
          },
        };
      },
    },
    curl: (s) => {
      const low = s.clip === "low";
      const payload = {
        prompt: "A ferry crosses a quiet harbor. Waves lap against the hull.",
        target: {
          resolution: low ? "540p" : "720p",
          aspect_ratio: "16:9",
          fps: low ? 12.5 : 25,
          duration_seconds: s.clip === "smoke" ? 2 : s.clip === "five" ? 5 : s.clip === "long" ? 30 : 10,
        },
        seed: 42,
        num_inference_steps: s.distill_lora === "radixark" ? 6 : 16,
        guidance_scale: 1,
        quality: effectiveQuality(s),
        enable_cache_dit: s.distill_lora !== "radixark" && s.cache !== "off",
      };
      if (s.clip === "five" && s.mode === "text") {
        payload.prompt = 'A close medium shot of an adult clockmaker with curly dark hair, round silver glasses and a burgundy vest. She holds up a brass watch and says "It runs again." A steady tick is audible.';
        payload.seed = 17;
      }
      if (s.distill_lora !== "radixark") {
        if (s.cache === "s6_joint") {
          payload.cache_dit_params = { scm_preset: "magi2_s6", audio_never_skip: false, taylorseer_order: 1 };
        } else if (["s4", "s5", "s6"].includes(s.cache)) {
          payload.cache_dit_params = { scm_preset: "magi2_" + s.cache };
        }
      }
      if (s.mode === "refs") {
        payload.input_reference = "/data/first-frame.png";
        payload.prompt =
          "The ferry in ref_1 sails through the harbor in ref_2 under the sunset in ref_3. Waves lap against the hull.";
        payload.reference_groups = ["ferry", "harbor", "sunset"].map((name) => ({
          image_path: "/data/" + name + ".png",
        }));
      }
      return (
        "curl -sS http://{{CURL_HOST}}:{{CURL_PORT}}/v1/videos -H 'Content-Type: application/json' -d '" +
        JSON.stringify(payload, null, 2) +
        "'"
      );
    },
    cells: [],
  };

  return config;
})();
