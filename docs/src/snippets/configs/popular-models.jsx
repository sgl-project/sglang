// Single `export const popularModels` literal — no spreads/calls/IIFE (Mintlify
// re-evals at hydration).
//
// Rotated by <PopularModels> (/src/snippets/_popular_models.jsx) on the docs home
// (`variant="hero"`, uses each entry's `hero` block) and the Cookbook home
// (compact strip, uses `name` / `badge` / `tags`). Both walk this list in order,
// so an entry added here becomes a slide on both; an entry with no `hero` block
// still rotates on the home page, just without a blurb.
//
// Keep the copy to claims that hold on the linked page: platform counts from that
// model's config `supportedHardware`, precisions from its `quantizations`, blurbs
// paraphrasing that page's own opening.

export const popularModels = [
  {
    name: "Hy4.1-flash",
    vendor: "Tencent",
    href: "/cookbook/autoregressive/Tencent/Hy4.1-flash",
    logo: "/cards/logos/tencent.png",
    badge: "New",
    tags: ["3 platforms", "DFly2.1 + Engram", "BF16 / INT4 / NVFP4"],
    hero: {
      eyebrow: "Featured model \u00b7 New",
      headline: "Meet Hy4.1-flash on SGLang",
      summary: "Tencent's vision-language MoE with DFly2.1 speculative decoding.",
      facts: ["220B / 12B active", "1M context", "3 platforms"],
      blurb:
        "Deploy Tencent's vision-language model on NVIDIA B300, GB300, or H200. Compare measured performance across precisions and try DFly2.1 speculative decoding for interactive chat.",
      tags: ["220B / 12B active MoE", "1M context", "Text + image + video"],
      cta: "Open the Hy4.1-flash cookbook",
      caption: "Hy4.1-flash deployment guide",
    },
  },
  {
    name: "GLM-5.4",
    vendor: "Z.ai",
    href: "/cookbook/autoregressive/GLM/GLM-5.4",
    logo: "/cards/logos/glm.png",
    badge: "New",
    tags: ["11 platforms", "LoopLM + MLA-DSA", "MXFP8 / NVFP4 / FP8 / MXFP4-FP8 / INT8"],
    hero: {
      eyebrow: "Featured model \u00b7 New",
      headline: "Meet GLM-5.4 on SGLang",
      summary: "Recipes for interactive chat, high throughput and long context.",
      facts: ["744B / 42B active", "1M context", "11 platforms"],
      blurb:
        "Deploy GLM-5.4 on NVIDIA B300, GB300, B200, GB200, H200 or H100, AMD Instinct MI350X or MI355X, Google Cloud TPU7x, or T-HEAD Zhenwu M890 or Zhenwu 810E. Choose a recipe for interactive chat, high throughput, long context or disaggregated serving.",
      tags: ["744B / 42B active LoopLM", "1M context", "Text + image + video"],
      cta: "Open the GLM-5.4 cookbook",
      caption: "GLM-5.4 deployment guide",
    },
  },
  {
    name: "Qwen4-35B-A3B",
    vendor: "Qwen",
    href: "/cookbook/autoregressive/Qwen/Qwen4-35B-A3B",
    logo: "/cards/logos/qwen.png",
    badge: "New",
    tags: ["14 platforms", "GDN + QSA hybrid", "BF16 / FP8 / NVFP4"],
    hero: {
      eyebrow: "Featured model \u00b7 New",
      headline: "Meet Qwen4-35B-A3B on SGLang",
      summary: "Hybrid linear and sparse attention, from data center to 16 GB GPUs.",
      facts: ["35B / 3B active", "1M context", "14 platforms"],
      blurb:
        "A Mixture-of-Experts model from Qwen4, the next generation of the Qwen family: 35B total parameters with about 3B active, Gated DeltaNet linear attention interleaved with Qwen Sparse Attention, hyper-connections, n-gram embeddings, and an in-checkpoint MTP head. Recipes cover NVIDIA H200 / B200 / B300 / GB300, AMD MI350X / MI355X, Ascend A3 / A5, Zhenwu PPU, and local DGX Spark, RTX PRO 6000, RTX 5090, and 16 GB GPUs, with MTP and DFlash2 speculative decoding.",
      tags: ["35B / 3B active", "1M context", "Data center + local devices"],
      cta: "Open the Qwen4-35B-A3B cookbook",
      caption: "Qwen4-35B-A3B deployment guide",
    },
  },
  {
    name: "ERNIE-5.5-Flash",
    vendor: "ERNIE",
    href: "/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash",
    logo: "/cards/logos/ernie.svg",
    badge: "New",
    tags: ["5 platforms", "HCA + MLA-DSA hybrid", "FP4 / FP8 / BF16"],
    hero: {
      eyebrow: "Featured model \u00b7 New",
      headline: "Meet ERNIE-5.5-Flash on SGLang",
      summary: "Multi-router latent MoE with HiCache and PD disaggregation.",
      facts: ["280B / 14B active", "HCA + MLA-DSA", "5 platforms"],
      blurb:
        "280B/14B multi-router latent MoE combining HCA and MLA-DSA attention, with ECHO speculative decoding. Recipes cover B300, GB300, B200, GB200 and H100, with HiCache and PD disaggregation.",
      tags: ["280B / 14B active", "HCA + MLA-DSA", "ECHO speculative decoding"],
      cta: "Open the ERNIE-5.5-Flash cookbook",
      caption: "ERNIE-5.5-Flash deployment guide",
    },
  },
  {
    name: "Kimi-K3.1-Pro",
    vendor: "Moonshot AI",
    href: "/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro",
    logo: "/cards/logos/moonshotai.png",
    badge: "New",
    tags: ["13 platforms", "KDA + DSA hybrid", "MXFP4"],
    hero: {
      eyebrow: "Featured model \u00b7 New",
      headline: "Meet Kimi K3.1 Pro on SGLang",
      summary: "Open-weight multimodal agentic model with a MoonViT-V2 encoder.",
      facts: ["2.8T / 104B active", "1M context", "13 platforms"],
      blurb:
        "Moonshot AI's open-weight, natively multimodal agentic model: 2.8T total parameters with 104B active, 69 KDA linear-attention and 24 Gated Sparse-MLA (DSA) layers over 896 experts, a MoonViT-V2 vision encoder for image input, and MXFP4 weights. Recipes cover NVIDIA Vera Rubin, Blackwell and Hopper, AMD MI350X / MI355X, Ascend A3, PPU, and Google TPU7x, with DFLASH speculative decoding and PD disaggregation.",
      tags: ["2.8T / 104B active", "1M context", "NVIDIA + AMD + Ascend + PPU + TPU"],
      cta: "Open the Kimi K3.1 Pro cookbook",
      caption: "Kimi K3.1 Pro deployment guide",
    },
  },
  {
    name: "Muse Spark Open",
    vendor: "Meta",
    href: "/cookbook/autoregressive/Meta/MuseSparkOpen",
    logo: "/cards/logos/meta.png",
    badge: "New",
    tags: ["7 platforms", "SWA + full attention", "NVFP4 / MXFP4 / BF16 / INT4"],
    hero: {
      eyebrow: "Featured model \u00b7 New",
      headline: "Meet Muse Spark Open on SGLang",
      summary: "Meta's open hybrid-attention model with image and video input.",
      facts: ["46 SWA + 16 full", "Up to 1M context", "7 platforms"],
      blurb:
        "Meta's open Muse Spark model: a hybrid of 46 sliding-window (2,048-token) and 16 full-attention layers, with image and video input, DFlash V2 speculative decoding, and EPD / PD disaggregation. Recipes cover B300, GB300, B200, H200, AMD MI355X, Intel Xeon, and Google TPU7x, plus an SWA-ratio calculator for sizing the KV pools.",
      tags: ["46 SWA + 16 full-attn layers", "Up to 1M context", "NVIDIA + AMD + Xeon + TPU"],
      cta: "Open the Muse Spark Open cookbook",
      caption: "Muse Spark Open deployment guide",
    },
  },
  {
    name: "DeepSeek-V4.1-Flash",
    vendor: "DeepSeek",
    href: "/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1",
    logo: "/cards/logos/deepseek.png",
    badge: "New",
    tags: ["9 platforms", "Engram + DSpark", "FP8 dense / FP4 MoE"],
    hero: {
      eyebrow: "Featured model \u00b7 New",
      headline: "Meet DeepSeek-V4.1 Flash on SGLang",
      summary: "Sparse-attention MoE with Engram memory and DSpark drafting.",
      facts: ["384 experts / top-6", "1M context", "9 platforms"],
      blurb:
        "DeepSeek's sparse-attention Mixture-of-Experts model, served through SGLang's dsv4 backend, pairing multi-ratio compressed KV pools behind FlashMLA with a learned sparse index that picks a top-512 candidate set per query, an mHC mixing stage, and Engram, an n-gram hash memory whose two FP8 tables are roughly 40% of the checkpoint. It ships DSpark, its own three-stage speculative draft. Recipes cover Vera Rubin, GB300, B300, B200, H200, RTX PRO 6000, AMD MI355X, and Ascend A3 / A5.",
      tags: ["384 experts / top-6", "Sparse index + Engram", "NVIDIA + AMD + Ascend"],
      cta: "Open the DeepSeek-V4.1 Flash cookbook",
      caption: "DeepSeek-V4.1 Flash deployment guide",
    },
  },
  {
    name: "GLM-5.3-Flash",
    vendor: "Z.ai",
    href: "/cookbook/autoregressive/GLM/GLM-5.3-Flash",
    logo: "/cards/logos/glm.png",
    tags: ["10 platforms", "MLA + DSA + KDA hybrid", "Multimodal"],
    hero: {
      eyebrow: "Featured model",
      headline: "Meet GLM-5.3-Flash on SGLang",
      summary: "Multimodal MoE with a 24-layer vision encoder and native MTP.",
      facts: ["320B / 18B active", "1M context", "10 platforms"],
      blurb:
        "Z.ai's natively multimodal Mixture-of-Experts model: 320B total parameters with 18B active, 45 text layers combining MLA, DSA sparse, and KDA linear attention, a 24-layer vision encoder for image and video input, and a native MTP draft layer for speculative decoding. Recipes cover H100 / H200 / B200 / B300 / GB200 / GB300, AMD MI355X, Google TPU7x, and Ascend A3 / A5.",
      tags: ["320B / 18B active", "1M context", "Text + image + video"],
      cta: "Open the GLM-5.3-Flash cookbook",
      caption: "GLM-5.3-Flash deployment guide",
    },
  },
  {
    name: "MiniMax-H3",
    vendor: "MiniMax",
    href: "/cookbook/diffusion/MiniMax/MiniMax-H3",
    logo: "/cards/logos/minimax.png",
    tags: ["23 platforms", "Video + audio", "BF16 / FP8"],
    hero: {
      eyebrow: "Featured model",
      headline: "Meet MiniMax-H3 on SGLang",
      summary: "One request returns 24 fps video with synchronized stereo audio.",
      facts: ["Video + audio", "4-15 s at 24 fps", "23 platforms"],
      blurb:
        "MiniMax's video-and-audio diffusion model: one request returns an MP4 carrying 24 fps video and a synchronized stereo audio track. SGLang Diffusion serves all three task profiles (text, first/last frame, and image / video / audio reference conditioning) with Ulysses × Ring sequence parallelism and recipes across NVIDIA data center and RTX GPUs, AMD MI300X / MI355X, Intel Xeon, and Intel Arc B70.",
      tags: ["Video + synced audio", "4-15 s at 24 fps", "23 platforms"],
      cta: "Open the MiniMax-H3 cookbook",
      caption: "MiniMax-H3 deployment guide",
    },
  },
];
