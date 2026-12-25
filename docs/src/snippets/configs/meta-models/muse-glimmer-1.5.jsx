// Muse Glimmer 1.5 — same architecture as Muse Glimmer 1.0 (MuseGlimmerForConditionalGeneration),
// new weights. The recipes are specific to the 1.5 checkpoints:
//   - DFlash-2 uses the matching BF16 or NVFP4 assistant. GGUF is Standard only.
//   - NVFP4 is the vendor's ModelOpt repo, served with the vendor's flags
//     (GETTING_STARTED.md in meta-models/Muse-Glimmer-1.5-30B);
//   - no MLX artifact is published, so there is no Apple Silicon row.
export const config = {
  modelName: "Muse Glimmer 1.5",

  supportedHardware: ["b200", "h200", "h100", "rtx5090", "rtxpro6000", "dgx-spark"],

  hardware: [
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

  runModes: ["python", "docker"],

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
      showWhen: (s) => s.quant !== "gguf",
      options: [
        // Image/video input is offered on BF16 only, as on the 1.0 page.
        { id: "mm", label: "Image / video + text", showWhen: (s) => s.quant === "bf16" },
        { id: "text", label: "Text only", flags: ["--language-model-only"] },
      ],
    },
    {
      // Only SM100 has native NVFP4 prefill. The DFlash-2 draft keeps BF16 KV.
      id: "kv",
      title: "KV cache",
      default: "bf16",
      showWhen: (s) => s.quant === "nvfp4",
      options: [
        {
          id: "bf16",
          label: "BF16",
          // RTX and DGX Spark recipes already pin BF16 in their base commands.
          flags: (s) => s.hw === "b200" ? ["--kv-cache-dtype bf16"] : [],
        },
        {
          id: "nvfp4",
          label: "NVFP4 (4-bit)",
          disabled: (s) => s.hw !== "b200",
          disableReason: false,
          flags: ["--kv-cache-dtype nvfp4"],
        },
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
    h100:        "lmsysorg/sglang:dev-muse-glimmer-15",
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
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2] },
      ],
    },
  },

  cells: [
    // DFlash-2 candidate selection cannot project through the Q4_K target head.
    // RTX 5090 (32GB): the 4-bit artifacts only; BF16 (59.6GB) does not fit.
    {
      match: { hw: "rtx5090", variant: "default", quant: "gguf", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "--load-format gguf",
        "--quantization gguf",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--max-running-requests 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.9",
        "--max-running-requests 16",
        "--kv-cache-dtype bf16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" },
      verificationStatus: "verified",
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
        "--context-length 65536",
        "--max-running-requests 16",
        "--kv-cache-dtype bf16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "gguf", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path meta-models/Muse-Glimmer-1.5-30B",
        "--load-format gguf",
        "--quantization gguf",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.80",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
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
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{DRAFT_PATH}}",
        "--mem-fraction-static 0.85",
        "--context-length 65536",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.85",
        "--kv-cache-dtype bf16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "rtxpro6000", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" },
      verificationStatus: "verified",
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
        "--context-length 65536",
        "--kv-cache-dtype bf16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // GB10 shares memory with the host.
    {
      match: { hw: "dgx-spark", variant: "default", quant: "gguf", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path meta-models/Muse-Glimmer-1.5-30B",
        "--load-format gguf",
        "--quantization gguf",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.65",
        "--max-running-requests 16",
        "--context-length 65536",
        "--disable-prefill-cuda-graph",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "dgx-spark", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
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
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--speculative-algorithm DFLASH",
        "--speculative-draft-model-path {{DRAFT_PATH}}",
        "--mem-fraction-static 0.65",
        "--context-length 65536",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "dgx-spark", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" },
      verificationStatus: "verified",
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--reasoning-parser muse",
        "--tool-call-parser muse",
        "--mem-fraction-static 0.40",
        "--kv-cache-dtype bf16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "dgx-spark", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" },
      verificationStatus: "verified",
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
        "--kv-cache-dtype bf16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    {
      match: { hw: "b200", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      // Verified on a single B200 from the Docker image
      // lmsysorg/sglang:dev-muse-glimmer-15 (sglang 871b8b40), both Modality
      // options: sgl-eval 0.1.3 gsm8k, 200 examples, temperature 1.0, top_p 0.95,
      // reasoning_effort low -- 0.990 text-only, 0.985 with the vision tower
      // loaded, 0% errors and 0% truncation on both.
      verificationStatus: "verified",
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
      verificationStatus: "verified",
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
      verificationStatus: "verified",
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
      verificationStatus: "verified",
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
      verificationStatus: "verified",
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
      verificationStatus: "verified",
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
      match: { hw: "h100", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" },
      verificationStatus: "unverified",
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
      match: { hw: "h100", variant: "default", quant: "bf16", strategy: "dflash", nodes: "single" },
      verificationStatus: "unverified",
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
  ],
};
