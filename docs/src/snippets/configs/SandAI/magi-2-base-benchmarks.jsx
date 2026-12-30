// Pinned diffusion benchmark & decoupled perceptual quality samples for MAGI-2 (482B).
// - `entries`: strictly exact-measured latency & VRAM keyed on
//   (hw, gpus_per_node, checkpoint, tp_size, profile, quality, mode, clip, cache),
//   matching the text-to-video tables in docs/cookbook/diffusion/SandAI/MAGI-2.mdx.
// - `qualitySamples`: decoupled perceptual video/audio samples keyed on (profile, cache) so quality
//   tradeoffs stay visible on initial page load and across unmeasured clip durations / GPUs.
// Video/poster assets are served via jsDelivr from an immutable orphan tag on
// sgl-project/ci-data-diffusion (true `video/mp4` + Range 206 for Safari/Chrome, zero git bloat in sglang).
export const benchmarks = (() => {
  const RELEASE_BASE =
    "https://cdn.jsdelivr.net/gh/sgl-project/ci-data-diffusion@media-cookbook-magi2-v1";
  const SAMPLE_PROMPT =
    "\"Close-up film portrait of a young woman in a warm dimly lit coffee shop speaking calmly to the camera: 'The rain finally stopped outside, let us go for a walk.' Soft jazz piano and quiet cafe ambience\" (5s · 720p · 25 fps · 44.1 kHz stereo · 16 Euler steps · seed 42)";

  const cmp = (candStem, candLabel) => ({
    refLabel: "BF16 Reference",
    refVideo: `${RELEASE_BASE}/magi2-bf16-ref.mp4`,
    refPoster: `${RELEASE_BASE}/magi2-bf16-ref.jpg`,
    candLabel,
    candVideo: `${RELEASE_BASE}/${candStem}.mp4`,
    candPoster: `${RELEASE_BASE}/${candStem}.jpg`,
    prompt: SAMPLE_PROMPT,
  });

  const OFFICIAL_BF16 = {
    checkpoint: "official",
    tp_size: 1,
    quality: ["auto", "lossless"],
    mode: "text",
  };
  const OFFICIAL_QUANT = {
    checkpoint: "official",
    tp_size: 1,
    quality: ["auto", "high"],
    mode: "text",
  };

  const RTX_TEXT = {
    tp_size: 1,
    quality: ["auto", "high"],
    mode: "text",
    clip: "five",
  };

  const RTX_W4A4 = { ...RTX_TEXT, gpus_per_node: 1, checkpoint: "nvfp4_prequant", profile: "nvfp4_w4a4", cache: "off" };
  const RTX_PREFETCH = { ...RTX_TEXT, profile: "rtx_prefetch", cache: "off" };
  const RTX_SOL = { ...RTX_TEXT, profile: "rtx_sol" };

  return {
    kind: "diffusion",
    hasAudio: true,
    referenceShortLabel: "BF16",
    referenceBadgeLabel: "BF16 Baseline",
    referenceMatch: { checkpoint: "official", profile: "dense", cache: "off" },
    sglang_version: "main @ 74f837ad (#62561)",
    weights_revision: "sand-ai/MAGI-2 @ 3cd23d8b",
    workloadDims: ["clip", "cache", "mode"],
    summaryDims: ["checkpoint", "profile", "clip", "cache", "mode"],
    summaryPrefixes: { cache: "Cache-DiT" },
    omitSummaryValues: { mode: "text", checkpoint: "official" },
    shortOptionLabels: {
      clip: {
        smoke: "2s · 720p",
        five: "5s · 720p",
        full: "10s · 720p",
        low: "10s · 540p",
        long: "30s · 720p",
      },
      cache: {
        off: "Off",
        s5: "W8-S5",
        s4: "W9-S4",
        s6: "S6",
        s6_joint: "S6 joint",
      },
    },
    methodologyNote:
      "Slowest rank from pipeline entry through audio/video VAE decode (excludes model load & MP4 mux). Quality measured against same-hardware BF16 before muxing.",
    qualitySamples: [
      {
        id: "balanced",
        priority: 1,
        tabLabel: "Balanced (FP8 + W8-S5)",
        matchAny: [
          { profile: ["fp8_dense", "fp8_sol", "mxfp8", "mixed"] },
          { cache: ["s5", "s4"] },
        ],
        speedupHint: "1.87×",
        sampleMetrics: { psnr_db: 25.61, lpips: 0.0926, pcm_cos: 0.9643, audio_stft_cos: 0.9937 },
        scopeNote:
          "Generated with SGLang Diffusion (main @ 74f837ad, sand-ai/MAGI-2 @ 3cd23d8b, 8× MI355X): FP8 experts + MXFP8 attention + W8-S5 (26.1 s vs 49.0 s BF16).",
        comparison: cmp("magi2-fp8-balanced", "Balanced · FP8 + W8-S5"),
      },
      {
        id: "fast",
        priority: 10,
        tabLabel: "Fast (A8W4 + W8-S5)",
        matchAny: [{ profile: ["a8w4"] }, { cache: ["s6"] }],
        speedupHint: "2.24×",
        sampleMetrics: { psnr_db: 23.07, lpips: 0.1452, pcm_cos: 0.9441, audio_stft_cos: 0.9870 },
        scopeNote:
          "Generated with SGLang Diffusion (main @ 74f837ad, sand-ai/MAGI-2 @ 3cd23d8b, 8× MI355X): A8W4 (mxfp4_fast) + W8-S5 (21.9 s vs 49.0 s BF16, 79.8 GiB peak). Speech fidelity varies across prompts — toggle audio tracks to inspect.",
        comparison: cmp("magi2-a8w4-fast", "Fast · A8W4 + W8-S5"),
      },
    ],
    entries: [
      {
        match: { ...RTX_PREFETCH, gpus_per_node: 1, hw: "rtx5090", checkpoint: "nvfp4_prequant" },
        label: "1× 5090 · NVFP4 W4A4 + prefetch · 5s 720p",
        sglang_version: "f33db0a66a",
        weights_revision: "MAGI-2-NVFP4 @ 95c0f349",
        latency_s: 1950.35,
        peak_vram_gib: 29.27,
        notes: "Host RAM 17.90 GiB (peak PSS). First request with per-head prefetch on a 59.2 GiB host with local NVMe.",
      },
      {
        match: { ...RTX_PREFETCH, gpus_per_node: 1, hw: "rtx5090", checkpoint: "gptq_int4" },
        label: "1× 5090 · INT4 + prefetch · 5s 720p",
        sglang_version: "351749c7 + EP1 prototype",
        weights_revision: "RadixArk/MAGI-2-INT4 V1",
        latency_s: 2010.51,
        peak_vram_gib: 28.45,
        quality: { psnr_db: 21.87, lpips: 0.1962, pcm_cos: 0.9861 },
        notes: "Host RAM 90.63 GiB (peak PSS). First request with cached weights and per-head prefetch. Quality vs B300 BF16.",
      },
      {
        match: { ...RTX_SOL, hw: "rtxpro6000", gpus_per_node: 1, checkpoint: "gptq_int4", cache: "s6_joint" },
        label: "1× PRO 6000 · INT4 + Sol D4 + S6 joint · 5s 720p",
        sglang_version: "f33db0a66a",
        weights_revision: "RadixArk/MAGI-2-INT4 V1",
        latency_s: 816.36,
        peak_vram_gib: 90.69,
        notes: "Host RAM 90.82 GiB (peak combined PSS). Cached weights, 14 resident layers and per-head prefetch.",
      },
      {
        match: { ...RTX_PREFETCH, gpus_per_node: 1, hw: "rtxpro6000", checkpoint: "gptq_int4" },
        label: "1× PRO 6000 · INT4 + prefetch · 5s 720p",
        sglang_version: "351749c7 + EP1 prototype",
        weights_revision: "RadixArk/MAGI-2-INT4 V1",
        latency_s: 1289.85,
        peak_vram_gib: 69.51,
        quality: { psnr_db: 18.64, lpips: 0.3678, pcm_cos: 0.9772 },
        notes: "Host RAM 50.35 GiB (peak combined PSS). First request with cached weights and per-layer prefetch. Quality vs B300 BF16.",
      },
      {
        match: { ...RTX_W4A4, hw: "rtx5090" },
        label: "1× 5090 · NVFP4 W4A4 · 5s 720p",
        sglang_version: "aa7e6354",
        weights_revision: "MAGI-2-NVFP4 @ 95c0f349",
        latency_s: 3322.43,
        peak_vram_gib: 28.80,
        quality: { psnr_db: 14.35, lpips: 0.5791, pcm_cos: 0.9304 },
        notes: "Host RAM 336.85 GiB (peak RSS). Dense layers offloaded. Warmed offline run. Quality vs B300 BF16.",
      },
      {
        match: { ...RTX_W4A4, hw: "rtxpro6000" },
        label: "1× PRO 6000 · NVFP4 W4A4 · 5s 720p",
        sglang_version: "ffa1b548",
        weights_revision: "MAGI-2-NVFP4 @ 95c0f349",
        latency_s: 1809.67,
        peak_vram_gib: 60.68,
        quality: { psnr_db: 16.60, lpips: 0.4843, pcm_cos: 0.3031 },
        notes: "Host RAM 300.27 GiB (peak RSS). Dense layers resident. Warmed offline run. Quality vs B300 BF16.",
      },
      {
        match: { ...RTX_SOL, hw: "rtxpro6000", gpus_per_node: 2, checkpoint: "gptq_int4", cache: "off" },
        label: "INT4 + Sol D4 · 5s 720p",
        sglang_version: "d3bb399d (#62942)",
        weights_revision: "RadixArk/MAGI-2-INT4 V1",
        latency_s: 483.48,
        peak_vram_gib: 59.47,
        quality: { psnr_db: 20.98, lpips: 0.2513, pcm_cos: 0.9696 },
        notes: "Host RAM 289.04 GiB (combined PSS at request end). Warmed offline run. Quality vs B300 BF16.",
      },
      {
        match: { ...RTX_SOL, hw: "rtxpro6000", gpus_per_node: 2, checkpoint: "nvfp4_prequant", cache: "off" },
        label: "NVFP4 mixed + Sol D2 · 5s 720p",
        sglang_version: "6d3a2d02 (#62942)",
        weights_revision: "MAGI-2-NVFP4 @ 95c0f349 + INT4 V1 dense",
        latency_s: 404.45,
        peak_vram_gib: 61.90,
        quality: { psnr_db: 19.34, lpips: 0.3292, pcm_cos: 0.8921 },
        notes: "Host RAM 290.43 GiB (combined PSS at request end). Warmed offline run. Quality vs B300 BF16.",
      },
      {
        match: { ...RTX_PREFETCH, gpus_per_node: 4, hw: "rtx5090", checkpoint: "gptq_int4" },
        label: "INT4 + FA + prefetch · 5s 720p",
        sglang_version: "d3bb399d (#62942)",
        weights_revision: "RadixArk/MAGI-2-INT4 V1",
        latency_s: 528.57,
        peak_vram_gib: 24.61,
        notes: "Host RAM 356.40 GiB (peak combined PSS). First offline request with Cache-DiT off.",
      },
      {
        match: { ...RTX_SOL, hw: "rtx5090", gpus_per_node: 4, checkpoint: "gptq_int4", cache: "s6_joint" },
        label: "INT4 + Sol D4 + S6 joint · 5s 720p",
        sglang_version: "d3bb399d (#62942)",
        weights_revision: "RadixArk/MAGI-2-INT4 V1",
        latency_s: 260.09,
        peak_vram_gib: 31.74,
        quality: { psnr_db: 22.18, lpips: 0.2204, pcm_cos: 0.9644 },
        notes: "Host RAM 353.63 GiB (peak combined PSS). First offline request. Quality vs B300 BF16.",
      },
      // ---- 4 x B300 ----
      {
        match: { ...OFFICIAL_BF16, hw: "b300", gpus_per_node: 4, profile: "dense", clip: "full", cache: "off" },
        label: "BF16 · 10s 720p",
        latency_s: 229.79,
        speedup: "1.00×",
        peak_vram_gib: 214.75,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
        notes: "30/40 DiT blocks resident (strided host offload). Baseline for 4× B300 speedups.",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "b300", gpus_per_node: 4, profile: "fp8_dense", clip: "full", cache: "s5" },
        label: "FP8 + W8-S5 · 10s 720p",
        latency_s: 153.47,
        speedup: "1.50×",
        peak_vram_gib: 192.39,
        quality: { psnr_db: 18.98, lpips: 0.2923, pcm_cos: 0.9770 },
        notes: "40/40 DiT blocks resident on GPU. High speech waveform fidelity (PCM cos 0.977).",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "b300", gpus_per_node: 4, profile: "fp8_sol", clip: "full", cache: "s5" },
        label: "FP8 + Sol D3 · 10s 720p",
        latency_s: 122.57,
        speedup: "1.87×",
        peak_vram_gib: 192.39,
        quality: { psnr_db: 19.31, lpips: 0.3055, pcm_cos: 0.9694 },
        notes: "Warmed repeat (144.47 s first run). D3 keeps steps 0–2 dense to preserve audio waveform.",
      },
      {
        match: { ...OFFICIAL_BF16, hw: "b300", gpus_per_node: 4, profile: "dense", clip: "low", cache: "off" },
        label: "BF16 · 10s 540p",
        latency_s: 40.80,
        speedup: "1.00×",
        peak_vram_gib: 206.43,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
        notes: "Second warmed request at 896×512, 12.5 fps (125 frames).",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "b300", gpus_per_node: 4, profile: "fp8_dense", clip: "low", cache: "s5" },
        label: "FP8 + W8-S5 · 10s 540p",
        latency_s: 19.68,
        speedup: "2.07×",
        peak_vram_gib: 157.45,
        quality: { psnr_db: 25.28, lpips: 0.1544, pcm_cos: 0.9821 },
        notes: "Second warmed request (33.03 s first run). Below 65,536-token Sol threshold, so FA is optimal.",
      },

      // ---- 4 x H200 ----
      {
        match: { ...OFFICIAL_BF16, hw: "h200", gpus_per_node: 4, profile: "dense", clip: "full", cache: "off" },
        label: "BF16 · 10s 720p",
        latency_s: 518.42,
        speedup: "1.00×",
        peak_vram_gib: 84.88,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
        notes: "12/40 DiT blocks resident (strided offload from ~1 TiB host RAM).",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "h200", gpus_per_node: 4, profile: "fp8_dense", clip: "full", cache: "s5" },
        label: "FP8 + W8-S5 · 10s 720p",
        latency_s: 360.93,
        speedup: "1.44×",
        peak_vram_gib: 110.36,
        quality: { psnr_db: 20.31, lpips: 0.1844, pcm_cos: 0.9731 },
        notes: "16/40 DiT blocks resident on 4× H200.",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "h200", gpus_per_node: 4, profile: "fp8_sol", clip: "full", cache: "s5" },
        label: "FP8 + Sol D2 · 10s 720p",
        latency_s: 217.23,
        speedup: "2.39×",
        peak_vram_gib: 110.36,
        quality: { psnr_db: 19.02, lpips: 0.2961, pcm_cos: 0.9259 },
        notes: "16/40 DiT blocks resident with Sol D2 (HTTP first-frame dialogue check: 227.28 s).",
      },
      {
        match: { ...OFFICIAL_BF16, hw: "h200", gpus_per_node: 4, profile: "dense", clip: "low", cache: "off" },
        label: "BF16 · 10s 540p",
        latency_s: 60.43,
        speedup: "1.00×",
        peak_vram_gib: 76.63,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "h200", gpus_per_node: 4, profile: "fp8_dense", clip: "low", cache: "s5" },
        label: "FP8 + W8-S5 · 10s 540p",
        latency_s: 43.91,
        speedup: "1.38×",
        peak_vram_gib: 76.94,
        quality: { psnr_db: 18.14, lpips: 0.3882, pcm_cos: 0.9922 },
      },

      // ---- 8 x H200 ----
      {
        match: { ...OFFICIAL_BF16, hw: "h200", gpus_per_node: 8, profile: "dense", clip: "full", cache: "off" },
        label: "BF16 · 10s 720p",
        latency_s: 269.03,
        speedup: "1.00×",
        peak_vram_gib: 103.45,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
        notes: "24/40 DiT blocks resident (strided host offload).",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "h200", gpus_per_node: 8, profile: "fp8_dense", clip: "full", cache: "s5" },
        label: "FP8 + W8-S5 · 10s 720p",
        latency_s: 178.96,
        speedup: "1.50×",
        peak_vram_gib: 114.50,
        quality: { psnr_db: 22.96, lpips: 0.1620, pcm_cos: 0.9953 },
        notes: "40/40 DiT blocks resident. Strongest NVIDIA video+audio fidelity (PSNR 22.96 dB, PCM cos 0.995).",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "h200", gpus_per_node: 8, profile: "fp8_sol", clip: "full", cache: "s5" },
        label: "FP8 + Sol D4 · 10s 720p",
        latency_s: 115.54,
        speedup: "2.33×",
        peak_vram_gib: 114.50,
        quality: { psnr_db: 22.61, lpips: 0.1902, pcm_cos: 0.9859 },
        notes: "40/40 DiT resident. D4 keeps steps 0–3 dense (LPIPS 0.190 vs 0.274 with D2).",
      },
      {
        match: { ...OFFICIAL_BF16, hw: "h200", gpus_per_node: 8, profile: "dense", clip: "low", cache: "off" },
        label: "BF16 · 10s 540p",
        latency_s: 34.12,
        speedup: "1.00×",
        peak_vram_gib: 97.26,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "h200", gpus_per_node: 8, profile: "fp8_dense", clip: "low", cache: "s5" },
        label: "FP8 + W8-S5 · 10s 540p",
        latency_s: 18.43,
        speedup: "1.85×",
        peak_vram_gib: 97.18,
        quality: { psnr_db: 17.60, lpips: 0.3948, pcm_cos: 0.9062 },
      },

      // ---- 8 x MI355X ----
      {
        match: { ...OFFICIAL_BF16, hw: "mi355x", gpus_per_node: 8, profile: "dense", clip: "full", cache: "off" },
        label: "BF16 · 10s 720p",
        latency_s: 132.99,
        speedup: "1.00×",
        peak_vram_gib: 154.38,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
        notes: "40/40 DiT blocks resident on 288 GB HBM3e per GPU.",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "mi355x", gpus_per_node: 8, profile: "fp8_dense", clip: "full", cache: "s5" },
        label: "FP8 + MXFP8 + W8-S5 · 10s 720p",
        latency_s: 68.50,
        speedup: "1.94×",
        peak_vram_gib: 225.80,
        quality: { psnr_db: 19.74, lpips: 0.2670, pcm_cos: 0.9832 },
        notes: "Speech-safe default: keeps attention in BF16 on steps 0–3 and BF16 expert copy for non-video tokens.",
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "mi355x", gpus_per_node: 8, profile: "a8w4", clip: "full", cache: "s5" },
        label: "A8W4 + W8-S5 · 10s 720p",
        latency_s: 56.58,
        speedup: "2.35×",
        peak_vram_gib: 88.98,
        quality: { psnr_db: 18.62, lpips: 0.2977, pcm_cos: 0.4133, audio_warn: true },
        notes: "Cuts VRAM to 88.98 GiB/GPU and saves 11.9 s vs Balanced, but audio PCM cos dropped to 0.413 on this prompt — toggle the audio track below to hear the speech tradeoff.",
      },
      {
        match: { ...OFFICIAL_BF16, hw: "mi355x", gpus_per_node: 8, profile: "dense", clip: "low", cache: "off" },
        label: "BF16 · 10s 540p",
        latency_s: 14.84,
        speedup: "1.00×",
        peak_vram_gib: 147.98,
        is_reference: true,
        quality: { psnr_db: null, lpips: 0, pcm_cos: 1.0 },
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "mi355x", gpus_per_node: 8, profile: "fp8_dense", clip: "low", cache: "s5" },
        label: "FP8 + MXFP8 + W8-S5 · 10s 540p",
        latency_s: 9.20,
        speedup: "1.61×",
        peak_vram_gib: 204.95,
        quality: { psnr_db: 18.94, lpips: 0.3955, pcm_cos: 0.9848 },
      },
      {
        match: { ...OFFICIAL_QUANT, hw: "mi355x", gpus_per_node: 8, profile: "a8w4", clip: "low", cache: "s5" },
        label: "A8W4 + W8-S5 · 10s 540p",
        latency_s: 8.54,
        speedup: "1.74×",
        peak_vram_gib: 68.07,
        quality: { psnr_db: 17.10, lpips: 0.4246, pcm_cos: 0.9806 },
      },
    ],
  };
})();
