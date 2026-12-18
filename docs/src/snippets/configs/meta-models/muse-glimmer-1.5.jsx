// Muse Glimmer 1.5 — same architecture as Muse Glimmer 1.0 (MuseGlimmerForConditionalGeneration),
// new weights. The matrix mirrors the 1.0 page (configs/meta-models/muse-glimmer.jsx); every
// cell is "in-progress" until it is re-run on the 1.5 checkpoints. What differs from 1.0:
//   - the drafter is a DFlash-2 export (DFlash2DraftModel), one per target precision;
//   - NVFP4 is the vendor's ModelOpt repo, served with the vendor's flags
//     (GETTING_STARTED.md in meta-models/Muse-Glimmer-1.5-30B);
//   - no MLX artifact is published, so there is no Apple Silicon row.
export const config = {
  modelName: "Muse Glimmer 1.5",

  supportedHardware: ["b200", "h200", "rtx5090", "rtxpro6000", "dgx-spark", "xeon"],

  hardware: [
    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
    // Blackwell-generation consumer/workstation cards, not in the shared HARDWARE_CATALOG.
    { id: "rtx5090",    label: "RTX 5090",     vram: "32GB", vendor: "blackwell" },
    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
  ],

  variants: [{ id: "default", label: "Default" }],

  quantizations: [
    { id: "bf16",  label: "BF16" },
    { id: "nvfp4", label: "NVFP4" },
    { id: "gguf",  label: "GGUF Q4_K" },
  ],

  runModes: (s) => (s.hw === "xeon" ? ["python"] : ["python", "docker"]),

  strategies: [
    { id: "standard", label: "Standard" },
    { id: "dflash",   label: "DFlash-2" },
  ],

  nodesOptions: [{ id: "single", label: "Single Node" }],

  overlayDims: [
    {
      id: "modality",
      title: "Modality",
      default: "text",
      // GGUF is text-only in SGLang (no mmproj path).
      showWhen: (s) => s.hw !== "xeon" && s.quant !== "gguf",
      options: [
        // Image/video input is offered on BF16 only, as on the 1.0 page.
        { id: "mm", label: "Image / video + text", showWhen: (s) => s.quant === "bf16" },
        { id: "text", label: "Text only", flags: ["--language-model-only"] },
      ],
    },
    {
      // The vendor's two KV settings for the NVFP4 checkpoint. "nvfp4" stores the
      // global-attention layers in NVFP4 and keeps the sliding-window layers in BF16.
      id: "kv",
      title: "KV cache",
      default: "bf16",
      showWhen: (s) => s.quant === "nvfp4",
      options: [
        { id: "bf16",  label: "BF16",        flags: ["--kv-cache-dtype bf16"] },
        { id: "nvfp4", label: "NVFP4 (4-bit)", flags: ["--kv-cache-dtype nvfp4"] },
      ],
    },
  ],

  modelNames: {
    "default|bf16":  "meta-models/Muse-Glimmer-1.5-30B",
    "default|nvfp4": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    "default|gguf":  "meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
  },

  placeholders: {
    HOST_IP:    { target: "command", label: "Bind host",         default: "0.0.0.0" },
    PORT:       { target: "command", label: "Bind port",         default: "30000" },
    HF_TOKEN:   { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    DRAFT_PATH: { target: "command", label: "DFlash-2 draft (BF16)", default: "meta-models/Muse-Glimmer-1.5-30B-assistant" },
    NVFP4_DRAFT_PATH: { target: "command", label: "DFlash-2 draft (NVFP4)", default: "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant" },
    CURL_HOST:  { target: "curl",    label: "Server host",       default: "localhost" },
    CURL_PORT:  { target: "curl",    label: "Server port",       default: "30000" },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,

  benchmarkCommands: {
    speed:
`python3 -m sglang.benchmark.server_traffic \\
  --backend sglang \\
  --host {{CURL_HOST}} --port {{CURL_PORT}} \\
  --model {{MODEL_NAME}} \\
  --dataset-name {{DATASET}} \\
  --random-input-len {{ISL}} --random-output-len {{OSL}} \\
  --num-prompts {{NUM_PROMPTS}} --max-concurrency {{MAX_CONCURRENCY}} \\
  --flush-cache`,
    numPromptsByConc: { 1: 8, 16: 32, 64: 128, 256: 512, 1024: 2048, 4096: 4096 },
  },

  // Built from sglang#59492 (refs/pull/59492/head); rebuild when that PR moves.
  dockerImages: {
    b200:        "lmsysorg/sglang:dev-muse-glimmer-15",
    h200:        "lmsysorg/sglang:dev-muse-glimmer-15",
    rtx5090:     "lmsysorg/sglang:dev-muse-glimmer-15",
    rtxpro6000:  "lmsysorg/sglang:dev-muse-glimmer-15",
    // GB10 needs the aarch64 manifest under this tag.
    "dgx-spark": "lmsysorg/sglang:dev-muse-glimmer-15",
  },

  github: {
    cookbookModel: "meta-models/Muse-Glimmer-1.5-30B",
  },

  playgroundFeatures: {
    attention: {
      showWhen: (base) => base.hw !== "xeon",
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2] },
      ],
    },
  },

  cells: [
    // RTX 5090 (32GB): the 4-bit artifacts only; BF16 (59.6GB) does not fit.
    {
      match: { hw: "rtx5090", variant: "default", quant: "gguf", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // --speculative-draft-load-format auto: without it the draft inherits the
    // target's gguf load format and the loader rejects the draft directory.
    {
      match: { hw: "rtx5090", variant: "default", quant: "gguf", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{DRAFT_PATH}}",
        "--speculative-draft-load-format auto",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.9",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{NVFP4_DRAFT_PATH}}",
        "--speculative-draft-model-quantization modelopt_fp4",
        "--speculative-draft-kv-cache-dtype bf16",
        "--speculative-num-draft-tokens 16",
        "--mem-fraction-static 0.9",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "bf16", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{DRAFT_PATH}}",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{NVFP4_DRAFT_PATH}}",
        "--speculative-draft-model-quantization modelopt_fp4",
        "--speculative-draft-kv-cache-dtype bf16",
        "--speculative-num-draft-tokens 16",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // GB10: 128GB unified CPU/GPU memory, so the fractions are lower than on a
    // discrete GPU (the OS and client share the pool).
    {
      match: { hw: "dgx-spark", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.75",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "dgx-spark", variant: "default", quant: "bf16", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{DRAFT_PATH}}",
        "--mem-fraction-static 0.65",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "dgx-spark", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.40",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "dgx-spark", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{NVFP4_DRAFT_PATH}}",
        "--speculative-draft-model-quantization modelopt_fp4",
        "--speculative-draft-kv-cache-dtype bf16",
        "--speculative-num-draft-tokens 16",
        "--mem-fraction-static 0.38",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "b200", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "b200", variant: "default", quant: "bf16", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{DRAFT_PATH}}",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "b200", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "b200", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{NVFP4_DRAFT_PATH}}",
        "--speculative-draft-model-quantization modelopt_fp4",
        "--speculative-draft-kv-cache-dtype bf16",
        "--speculative-num-draft-tokens 16",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "h200", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "h200", variant: "default", quant: "bf16", strategy: "dflash", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{DRAFT_PATH}}",
        "--mem-fraction-static 0.85",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "xeon", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "in-progress",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--device cpu",
        "--disable-overlap-schedule",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--tp 6",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
