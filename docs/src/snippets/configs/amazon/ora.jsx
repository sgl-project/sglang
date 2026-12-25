// Self-contained `export const config` literal — Mintlify strips top-level
// bindings outside the export at hydration.
//
// Amazon-FAR Ora (Real-time Omni Action Model, Qwen3_5ForConditionalGeneration):
//   - 32 decoder layers (24 Gated DeltaNet FP32 linear-attention + 8 GQA 4:1
//     full-attention layers) + 27-block BF16 vision encoder + 252,175 vocab.
//   - All 6 official HF checkpoints auto-detect precision via `ora_precision` /
//     `hf_quant_config.json` (no `--quantization` or
//     `--speculative-draft-model-quantization` flags needed).
//   - Single-GPU on all 6 target platforms (explicit `nnodes: 1` on every cell).
//   - B200 SM100 and RTX PRO 6000 Blackwell SM120 cells carry exact commands
//     verified against held-out 3-camera real-robot observations; H200, H100,
//     RTX 5090, and RTX 4090 cells are marked `unverified`.

export const config = {
  modelName: "Amazon Ora",

  supportedHardware: ["b200", "rtxpro6000", "rtx5090", "h200", "h100", "rtx4090"],

  hardware: [
    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
    { id: "rtx5090",    label: "RTX 5090",     vram: "32GB", vendor: "blackwell" },
    { id: "rtx4090",    label: "RTX 4090",     vram: "24GB", vendor: "ada" },
  ],

  matchDims: [
    {
      id: "quant",
      title: "Quantization",
      options: [
        {
          id: "nvfp4",
          label: "NVFP4",
          subtitle: "9.85 GB",
          disabled: (s) => !["b200", "rtxpro6000", "rtx5090"].includes(s.hw),
          disableReason:
            "NVFP4 requires Blackwell (SM 10.0 / SM 12.0: B200, RTX PRO 6000, or RTX 5090).",
        },
        {
          id: "fp8",
          label: "FP8",
          subtitle: "12.0 GB",
        },
        {
          id: "bf16",
          label: "BF16",
          subtitle: "18.9 GB",
          disabled: (s) => s.hw === "rtx4090" || s.hw === "rtx5090",
          disableReason: (s) =>
            s.hw === "rtx4090"
              ? "BF16 weights (18.9 GB) leave minimal headroom for the vision encoder, 24 GDN states, and KV cache on 24 GB RTX 4090; use FP8 (12.0 GB)."
              : "On 32 GB RTX 5090, use NVFP4 (9.85 GB) or FP8 (12.0 GB) to leave headroom for the vision encoder, KV cache, and optional DFlash2 drafter.",
        },
      ],
    },
    {
      id: "strategy",
      title: "Strategy",
      options: [
        {
          id: "low-latency",
          label: "Low Latency (Single Robot)",
          subtitle: "6–28 Hz · single robot",
        },
        {
          id: "high-throughput",
          label: "High Throughput (Multi-Robot)",
          subtitle: "4–6+ robots · streaming eviction",
          disabled: (s) => s.hw === "rtx5090" || s.hw === "rtx4090",
          disableReason:
            "Multi-robot concurrent streaming sessions target >= 80 GB GPUs (B200, RTX PRO 6000, H200, H100). Use Low Latency (Single Robot) on 24–32 GB GPUs.",
        },
      ],
    },
  ],

  overlayDims: [
    {
      id: "spec",
      title: "Speculative Decoding",
      default: "off",
      options: [
        {
          id: "off",
          label: "Off",
          subtitle: "Target only",
        },
        {
          id: "dflash2",
          label: "DFlash2",
          subtitle: "Block drafter (tau 6.5–7.0)",
          disabled: (s) => s.hw === "rtx4090",
          disableReason:
            "DFlash2 adds 1.3–2.9 GB of draft weights plus draft KV memory; use target-only FP8 on 24 GB RTX 4090.",
          flags: (s) => [
            "--speculative-algorithm DFLASH",
            `--speculative-draft-model-path ${
              s.quant === "nvfp4"
                ? "Amazon-FAR/Ora-DFlash2-NVFP4"
                : s.quant === "fp8"
                  ? "Amazon-FAR/Ora-DFlash2-FP8"
                  : "Amazon-FAR/Ora-DFlash2-BF16"
            }`,
          ],
          hints: (s) => [
            s.quant === "nvfp4"
              ? "Uses Amazon-FAR/Ora-DFlash2-NVFP4 (1.31 GB, block_size=16 from config.json; precision auto-detected). Amazon-FAR/Ora-DFlash2-FP8 also pairs with Ora-NVFP4 if you want lower draft KL."
              : s.quant === "fp8"
                ? "Uses Amazon-FAR/Ora-DFlash2-FP8 (1.66 GB, block_size=16 from config.json; per-row FP8 auto-detected)."
                : "Uses Amazon-FAR/Ora-DFlash2-BF16 (2.95 GB, block_size=16 from config.json; lossless greedy parity with target embed_tokens[248077] preserved).",
          ],
        },
      ],
    },
    {
      id: "session",
      title: "Streaming Session",
      default: "off",
      showWhen: (s) => s.strategy === "low-latency",
      options: [
        {
          id: "off",
          label: "Off",
          subtitle: "Stateless / single-turn",
        },
        {
          id: "eviction",
          label: "Streaming + KV Eviction",
          subtitle: "Closed-loop episodes",
          flags: [
            "--enable-streaming-session",
            "--disable-overlap-schedule",
            "--mamba-radix-cache-strategy extra_buffer",
          ],
          hints: [
            "Enables open_session(streaming=True, attention_eviction=True) so transient observation/action turns evict full-attention KV while preserving all 24 Gated DeltaNet recurrent states.",
          ],
        },
      ],
    },
  ],

  modelNames: {
    nvfp4: "Amazon-FAR/Ora-NVFP4",
    fp8: "Amazon-FAR/Ora-FP8",
    bf16: "Amazon-FAR/Ora-BF16",
    default: "Amazon-FAR/Ora-NVFP4",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",   default: "0.0.0.0" },
    PORT:      { target: "command", label: "Bind port",   default: "30000" },
    CURL_HOST: { target: "curl",    label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl",    label: "Server port", default: "30000" },
  },

  dockerImages: {
    b200: "lmsysorg/sglang-nightly:dev",
    rtxpro6000: "lmsysorg/sglang-nightly:dev",
    rtx5090: "lmsysorg/sglang-nightly:dev",
    h200: "lmsysorg/sglang-nightly:dev",
    h100: "lmsysorg/sglang-nightly:dev",
    rtx4090: "lmsysorg/sglang-nightly:dev",
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Describe the workspace and plan the next step."}] }'`,

  github: {
    cookbookModel: "Amazon-FAR/Ora-NVFP4",
  },

  playgroundFeatures: {
    flagSelects: [
      {
        id: "attnBackend",
        title: "Full-Attention Backend",
        stripPrefixes: ["--attention-backend"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          {
            id: "trtllm_mha",
            label: "TRT-LLM MHA (SM90 / SM100 / SM120)",
            disable: { hw: ["rtx4090"] },
            disableReason: "trtllm_mha requires Hopper (SM90) or Blackwell (SM100 / SM120).",
            flags: ["--attention-backend trtllm_mha"],
          },
          {
            id: "fa3",
            label: "FlashAttention-3 (SM90)",
            disable: { hw: ["b200", "rtxpro6000", "rtx5090", "rtx4090"] },
            disableReason: "fa3 targets Hopper (H200 / H100).",
            flags: ["--attention-backend fa3"],
          },
          { id: "flashinfer", label: "FlashInfer", flags: ["--attention-backend flashinfer"] },
          { id: "triton", label: "Triton", flags: ["--attention-backend triton"] },
        ],
      },
      {
        id: "linearAttnPrefill",
        title: "GDN Prefill Backend",
        stripPrefixes: ["--linear-attn-prefill-backend"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          {
            id: "cutedsl",
            label: "CuteDSL (SM100 Blackwell)",
            disable: { hw: ["rtxpro6000", "rtx5090", "h200", "h100", "rtx4090"] },
            disableReason:
              "CuTe DSL GDN prefill uses tcgen05 and requires SM10x (B200); on SM120 (RTX PRO 6000 / RTX 5090), SM90, and SM89 it falls back to Triton.",
            flags: ["--linear-attn-prefill-backend cutedsl"],
          },
          {
            id: "flashinfer",
            label: "FlashInfer (SM90 / SM100)",
            disable: { hw: ["rtx4090"] },
            disableReason: "Use Triton GDN prefill on Ada (SM89).",
            flags: ["--linear-attn-prefill-backend flashinfer"],
          },
          { id: "triton", label: "Triton", flags: ["--linear-attn-prefill-backend triton"] },
        ],
      },
      {
        id: "linearAttnDecode",
        title: "GDN Decode Backend",
        stripPrefixes: ["--linear-attn-decode-backend"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          {
            id: "cutedsl",
            label: "CuteDSL (FP32 state, SM100)",
            disable: { hw: ["h200", "h100", "rtx4090"] },
            disableReason: "CuteDSL GDN decode targets Blackwell GPUs.",
            flags: ["--linear-attn-decode-backend cutedsl"],
          },
          { id: "triton", label: "Triton (FP32 state)", flags: ["--linear-attn-decode-backend triton"] },
        ],
      },
      {
        id: "mmAttnBackend",
        title: "Vision Attention Backend",
        stripPrefixes: ["--mm-attention-backend"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          { id: "auto", label: "Auto (startup benchmark)", flags: ["--mm-attention-backend auto"] },
          {
            id: "fa4",
            label: "FA4 (Blackwell)",
            disable: { hw: ["h200", "h100", "rtx4090"] },
            disableReason: "FA4 vision attention requires Blackwell (SM100 / SM120).",
            flags: ["--mm-attention-backend fa4"],
          },
          {
            id: "fa3",
            label: "FA3 (Hopper)",
            disable: { hw: ["b200", "rtxpro6000", "rtx5090", "rtx4090"] },
            disableReason: "FA3 vision attention targets Hopper (SM90).",
            flags: ["--mm-attention-backend fa3"],
          },
          { id: "fa2", label: "FA2", flags: ["--mm-attention-backend fa2"] },
        ],
      },
      {
        id: "mmTransport",
        title: "Multimodal Feature Transport",
        stripPrefixes: ["--mm-feature-transport"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          { id: "cuda_ipc", label: "CUDA IPC", flags: ["--mm-feature-transport cuda_ipc"] },
          { id: "cuda_vmm", label: "CUDA VMM", flags: ["--mm-feature-transport cuda_vmm"] },
          { id: "cpu", label: "CPU", flags: ["--mm-feature-transport cpu"] },
        ],
      },
      {
        id: "fp4GemmBackend",
        title: "NVFP4 GEMM Backend",
        showWhen: (base) => base.quant === "nvfp4",
        stripPrefixes: ["--fp4-gemm-backend"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          {
            id: "flashinfer_cutedsl",
            label: "FlashInfer CuTe-DSL (fastest SM100 / SM120)",
            flags: ["--fp4-gemm-backend flashinfer_cutedsl"],
          },
          {
            id: "flashinfer_cutlass",
            label: "FlashInfer CUTLASS",
            flags: ["--fp4-gemm-backend flashinfer_cutlass"],
          },
          { id: "auto", label: "Auto", flags: ["--fp4-gemm-backend auto"] },
        ],
      },
      {
        id: "dflashDraft",
        title: "DFlash2 Draft Checkpoint",
        showWhen: (base) => base.spec === "dflash2",
        stripPrefixes: ["--speculative-draft-model-path"],
        options: [
          { id: "inherited", label: "Matched to target precision", flags: () => null },
          {
            id: "nvfp4",
            label: "Ora-DFlash2-NVFP4 (1.31 GB)",
            disable: { hw: ["h200", "h100", "rtx4090"] },
            disableReason: "Prepacked NVFP4 draft MLPs require Blackwell (SM100 / SM120).",
            flags: ["--speculative-draft-model-path Amazon-FAR/Ora-DFlash2-NVFP4"],
          },
          {
            id: "fp8",
            label: "Ora-DFlash2-FP8 (1.66 GB)",
            flags: ["--speculative-draft-model-path Amazon-FAR/Ora-DFlash2-FP8"],
          },
          {
            id: "bf16",
            label: "Ora-DFlash2-BF16 (2.95 GB)",
            flags: ["--speculative-draft-model-path Amazon-FAR/Ora-DFlash2-BF16"],
          },
        ],
      },
      {
        id: "maxRunningRequests",
        title: "Max Running Requests (--max-running-requests)",
        stripPrefixes: ["--max-running-requests"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          { id: "1", label: "1", flags: ["--max-running-requests 1"] },
          { id: "4", label: "4", flags: ["--max-running-requests 4"] },
          { id: "6", label: "6", flags: ["--max-running-requests 6"] },
          { id: "8", label: "8", flags: ["--max-running-requests 8"] },
          { id: "12", label: "12", flags: ["--max-running-requests 12"] },
          { id: "16", label: "16", flags: ["--max-running-requests 16"] },
        ],
      },
      {
        id: "memFraction",
        title: "Static Memory Fraction (--mem-fraction-static)",
        stripPrefixes: ["--mem-fraction-static"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          { id: "0.75", label: "0.75", flags: ["--mem-fraction-static 0.75"] },
          { id: "0.80", label: "0.80", flags: ["--mem-fraction-static 0.80"] },
          { id: "0.85", label: "0.85", flags: ["--mem-fraction-static 0.85"] },
          { id: "0.90", label: "0.90", flags: ["--mem-fraction-static 0.90"] },
        ],
      },
      {
        id: "contextLength",
        title: "Context Length (--context-length)",
        stripPrefixes: ["--context-length"],
        options: [
          { id: "inherited", label: "Inherited", flags: () => null },
          { id: "32768", label: "32,768", flags: ["--context-length 32768"] },
          { id: "65536", label: "65,536", flags: ["--context-length 65536"] },
          { id: "131072", label: "131,072", flags: ["--context-length 131072"] },
          { id: "262144", label: "262,144", flags: ["--context-length 262144"] },
        ],
      },
    ],
  },

  cells: [
    // =========================================================================
    // NVIDIA B200 (SM 10.0, 192 GB) — Verified on live B200
    // =========================================================================
    {
      match: { hw: "b200", quant: "nvfp4", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend trtllm_mha",
        "--linear-attn-prefill-backend cutedsl",
        "--linear-attn-decode-backend cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", quant: "nvfp4", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend trtllm_mha",
        "--linear-attn-prefill-backend cutedsl",
        "--linear-attn-decode-backend cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", quant: "fp8", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend trtllm_mha",
        "--linear-attn-prefill-backend cutedsl",
        "--linear-attn-decode-backend cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", quant: "fp8", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend trtllm_mha",
        "--linear-attn-prefill-backend cutedsl",
        "--linear-attn-decode-backend cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", quant: "bf16", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend trtllm_mha",
        "--linear-attn-prefill-backend cutedsl",
        "--linear-attn-decode-backend cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "b200", quant: "bf16", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend trtllm_mha",
        "--linear-attn-prefill-backend cutedsl",
        "--linear-attn-decode-backend cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // =========================================================================
    // NVIDIA RTX PRO 6000 Blackwell (SM 12.0, 96 GB) — Verified on live SM120
    // =========================================================================
    {
      match: { hw: "rtxpro6000", quant: "nvfp4", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--fp4-gemm-backend flashinfer_cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.85",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtxpro6000", quant: "nvfp4", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--fp4-gemm-backend flashinfer_cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.85",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtxpro6000", quant: "fp8", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.85",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtxpro6000", quant: "fp8", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.85",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtxpro6000", quant: "bf16", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.85",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtxpro6000", quant: "bf16", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "verified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.85",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // =========================================================================
    // NVIDIA RTX 5090 (SM 12.0, 32 GB) — Unverified starting points
    // =========================================================================
    {
      match: { hw: "rtx5090", quant: "nvfp4", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--fp4-gemm-backend flashinfer_cutedsl",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 65536",
        "--max-running-requests 4",
        "--cuda-graph-max-bs-decode 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtx5090", quant: "fp8", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa4",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_vmm",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 65536",
        "--max-running-requests 4",
        "--cuda-graph-max-bs-decode 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // =========================================================================
    // NVIDIA H200 (SM 9.0, 141 GB) — Unverified starting points
    // =========================================================================
    {
      match: { hw: "h200", quant: "fp8", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", quant: "fp8", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", quant: "bf16", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", quant: "bf16", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // =========================================================================
    // NVIDIA H100 (SM 9.0, 80 GB) — Unverified starting points
    // =========================================================================
    {
      match: { hw: "h100", quant: "fp8", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", quant: "fp8", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", quant: "bf16", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", quant: "bf16", strategy: "high-throughput" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend fa3",
        "--linear-attn-prefill-backend flashinfer",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend fa3",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--enable-streaming-session",
        "--disable-overlap-schedule",
        "--mamba-radix-cache-strategy extra_buffer",
        "--mem-fraction-static 0.80",
        "--context-length 131072",
        "--cuda-graph-max-bs-decode 16",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },

    // =========================================================================
    // NVIDIA RTX 4090 (SM 8.9, 24 GB) — Unverified starting point
    // =========================================================================
    {
      match: { hw: "rtx4090", quant: "fp8", strategy: "low-latency" },
      nnodes: 1,
      verificationStatus: "unverified",
      env: [
        "SGLANG_VIT_ENABLE_CUDA_GRAPH=1",
        "SGLANG_VLM_CACHE_SIZE_MB=0",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--attention-backend flashinfer",
        "--linear-attn-prefill-backend triton",
        "--linear-attn-decode-backend triton",
        "--mm-attention-backend auto",
        "--mm-preprocessing-device cuda",
        "--mm-feature-transport cuda_ipc",
        "--mm-preprocess-cache-size-mb 0",
        "--mem-fraction-static 0.80",
        "--context-length 32768",
        "--max-running-requests 4",
        "--cuda-graph-max-bs-decode 4",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
