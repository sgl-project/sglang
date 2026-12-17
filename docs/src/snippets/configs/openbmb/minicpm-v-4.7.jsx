// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
//
// Every cell carries `--mamba-radix-cache-strategy extra_buffer` for the GDN
// hybrid backbone. FP8 / INT4 are 35B-A3B checkpoints only and are not offered
// on A3. GPU recipes are single-GPU; H100 has no 35B-A3B BF16 cell because its
// ~66 GB of weights exceed the default static memory fraction of an 80 GB card,
// so the server cannot start. A3 recipes (Atlas 800I A3) run on one die for 1B
// and two dies for 35B-A3B (--tp-size 2). DSpark is an overlay; its draft path
// follows the variant. A3 cells set --device npu and --mamba-ssm-dtype bfloat16:
// on A2/A3 (arch 2201) the CANN GDN chunk operator supports only a bfloat16
// SSM state, while the checkpoints declare an fp32 state pool. DSPARK on A3
// passes --speculative-dspark-block-size 7 because the GDN verification kernel caps
// the window at 8 tokens (7 drafts plus the bonus token), while the draft
// checkpoints' own config asks for 15. FP8 / INT4 cells load the tokenizer from
// the base repo: their tokenizer_config auto_map names processing_minicpmv4_7.py,
// which those repos do not ship.

export const config = {
  modelName: "MiniCPM-V 4.7",

  latencyPercentile: "Mean",

  supportedHardware: ["gb300", "h200", "h100", "a3"],

  matchDims: [
    { id: "variant", title: "Model Variant", options: [
      { id: "1b",      label: "1B",      subtitle: "Dense" },
      { id: "35b-a3b", label: "35B-A3B", subtitle: "MoE" },
    ] },
    { id: "quant", title: "Quantization", options: [
      { id: "bf16", label: "BF16" },
      { id: "fp8",  label: "FP8",  showWhen: (s) => s.variant === "35b-a3b" && s.hw !== "a3" },
      { id: "int4", label: "INT4", showWhen: (s) => s.variant === "35b-a3b" && s.hw !== "a3" },
    ] },
    { id: "nodes", title: "Nodes", options: [
      { id: "single", label: "Single Node" },
    ] },
  ],

  overlayDims: [
    {
      id: "spec",
      title: "Speculative",
      default: "none",
      options: [
        { id: "none", label: "Off" },
        {
          id: "dspark", label: "DSPARK",
          hints: (s) => s.hw === "a3"
            ? ["A3 caps the verification window at 8 tokens (7 drafts plus the bonus token), so the draft block is 7 rather than the 15 in the draft checkpoint's config."]
            : [],
          flags: (s) => [
            "--speculative-algorithm DSPARK",
            ...(s.hw === "a3" ? ["--speculative-dspark-block-size 7"] : []),
            s.variant === "1b"
              ? "--speculative-draft-model-path openbmb/MiniCPM-V-4.7-1B-DSpark"
              : "--speculative-draft-model-path openbmb/MiniCPM-V-4.7-35B-A3B-DSpark",
          ],
        },
      ],
    },
  ],

  modelNames: {
    "1b|bf16":      "openbmb/MiniCPM-V-4.7-1B",
    "35b-a3b|bf16": "openbmb/MiniCPM-V-4.7-35B-A3B",
    "35b-a3b|fp8":  "openbmb/MiniCPM-V-4.7-35B-A3B-FP8",
    "35b-a3b|int4": "openbmb/MiniCPM-V-4.7-35B-A3B-int4",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",         default: "0.0.0.0"  },
    PORT:      { target: "command", label: "Bind port",         default: "30000"    },
    HF_TOKEN:  { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    CURL_HOST: { target: "curl",    label: "Server host",       default: "localhost" },
    CURL_PORT: { target: "curl",    label: "Server port",       default: "30000"     },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://www.ilankelman.org/stopsigns/australia.jpg"}},{"type":"text","text":"Describe this image in one sentence."}]}] }'`,

  benchmarkCommands: {
    accuracy: {
      gsm8k_pct: `# To install sgl-eval: pip install sgl-eval
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --temperature 1.0 --top-p 0.95`,
    },
  },

  accuracyLabels: [
    ["gsm8k_pct", "GSM8K", "%"],
  ],

  // Patch image built from the #41993 head; nightly `dev` lacks 4.7 support
  // until it merges. The A3 image is the measured CANN 9.2.0 build.
  dockerImages: {
    gb300: "lmsysorg/sglang:dev-minicpm-v-4.7",
    h200:  "lmsysorg/sglang:dev-minicpm-v-4.7",
    h100:  "lmsysorg/sglang:dev-minicpm-v-4.7",
    a3:    "swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060",
  },

  // Only the Python path was measured on A3; inside the container the source
  // tree is bind-mounted, so the Docker tab would run an unvalidated build.
  runModes: (s) => (s.hw === "a3" ? ["python"] : ["python", "docker"]),

  github: {
    cookbookModel: "openbmb/MiniCPM-V-4.7-35B-A3B",
  },

  playgroundFeatures: {
    attention: {
      // A3 recipes fix their topology in the cell flags (1B TP=1,
      // 35B-A3B TP=2), so the generic TP knob does not apply.
      showWhen: (s) => s.hw !== "a3",
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2, 4] },
      ],
    },

    // Opt-out: every cell already carries both `auto` parsers, which resolve
    // from the chat template to qwen3 (reasoning) and qwen3_coder (tool calls).
    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser auto" },
      ],
    },

    // Same flags as the Deploy overlay, one chip per variant's draft checkpoint.
    speculative: {
      // A3 DSPARK needs --speculative-dspark-block-size 7, which the shared
      // GPU presets cannot carry. Use the Deploy overlay on A3 instead.
      showWhen: (s) => s.hw !== "a3",
      options: [
        { id: "current", label: "Inherited from base" },
        { id: "off",     label: "Off" },
        { id: "dspark-1b", label: "DSPARK", hide: { variant: ["35b-a3b"] },
          flags: ["--speculative-algorithm DSPARK",
                  "--speculative-draft-model-path openbmb/MiniCPM-V-4.7-1B-DSpark"] },
        { id: "dspark-35b-a3b", label: "DSPARK", hide: { variant: ["1b"] },
          flags: ["--speculative-algorithm DSPARK",
                  "--speculative-draft-model-path openbmb/MiniCPM-V-4.7-35B-A3B-DSpark"] },
      ],
    },
  },

  cells: [
    {
      match: { hw: "gb300", variant: "1b", quant: "bf16", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "35b-a3b", quant: "bf16", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "35b-a3b", quant: "fp8", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path openbmb/MiniCPM-V-4.7-35B-A3B",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "35b-a3b", quant: "int4", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path openbmb/MiniCPM-V-4.7-35B-A3B",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "1b", quant: "bf16", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "35b-a3b", quant: "bf16", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "35b-a3b", quant: "fp8", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path openbmb/MiniCPM-V-4.7-35B-A3B",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h200", variant: "35b-a3b", quant: "int4", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path openbmb/MiniCPM-V-4.7-35B-A3B",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "1b", quant: "bf16", nodes: "single" },
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "35b-a3b", quant: "fp8", nodes: "single" },
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path openbmb/MiniCPM-V-4.7-35B-A3B",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "h100", variant: "35b-a3b", quant: "int4", nodes: "single" },
      env: [],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--tokenizer-path openbmb/MiniCPM-V-4.7-35B-A3B",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "a3", variant: "1b", quant: "bf16", nodes: "single" },
      // 1B + DSPARK is not measured on A3; only the 35B-A3B DSPARK recipe is.
      verificationStatus: (s) => (s.spec === "dspark" ? "unverified" : "verified"),
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device npu",
        "--mamba-ssm-dtype bfloat16",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "a3", variant: "35b-a3b", quant: "bf16", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device npu",
        "--tp-size 2",
        "--mamba-ssm-dtype bfloat16",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
