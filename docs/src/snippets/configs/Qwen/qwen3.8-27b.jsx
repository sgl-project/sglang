// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
//
// Qwen3.8-27B: dense hybrid Gated Delta Networks vision-language model (48
// linear-attention + 16 full-attention layers, in-checkpoint MTP head, no MoE
// axis). Single-GPU on every supported card, hence one node and no
// parallelism flags in any cell.
//
// The RTX 5090 / RTX PRO 6000 cells and both overlay rows carry measured
// values (8192/1024, concurrency 1); the other platforms' cells are the
// source page's recipes. Verification per cell is documented above cells[].
// A hardware x quantization combination with no launch recipe has no cell,
// and the engine greys it out.

export const config = {
  modelName: "Qwen3.8-27B",

  supportedHardware: ["h200", "rtxpro6000", "rtx5090", "dgx-spark", "gb300", "xeon", "arc_b", "mi355x"],

  // RTX PRO 6000 and RTX 5090 (SM120 / Blackwell Desktop) are workstation and
  // consumer cards, not datacenter GPUs, so they are not in the shared catalog.
  // Ids/labels match the DeepSeek-V4 config's entries for the same two cards.
  // DGX Spark needs no entry here: it is already in the shared catalog
  // (_deployment.jsx HARDWARE_CATALOG), with its multi-node Docker flags.
  hardware: [
    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
    { id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "blackwell" },
    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
    { id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" },
  ],

  // Every cell pins `--kv-cache-dtype fp8_e4m3` at the maintainers' direction
  // (sign-off recorded in the PR description). The two RadixArk NVFP4 exports:
  // a no-op made visible (their `kv_cache_quant_algo: FP8` already resolved
  // `auto` to fp8_e4m3). BF16/FP8 and the NVIDIA NVFP4 export: a real
  // quality/capacity trade — halves kv_bytes_per_token, and those checkpoints
  // declare no KV scheme at all, so `auto` would leave the pool in bf16.
  //
  // Speculative decoding and GDN state precision are orthogonal knobs, so
  // they are overlay rows, not match dims (3 x 2 would turn 12 cells into
  // 72). Options are inline, not `optionsKey` —
  // docs/scripts/check_cookbook_configs.mjs only reads `dim.options`.
  matchDims: [
    { id: "variant", title: "Model Variant", options: [
      { id: "default", label: "Default" },
    ] },
    { id: "quant", title: "Quantization", options: [
      { id: "bf16",  label: "BF16"  },
      { id: "fp8",   label: "FP8"   },
      // Two NVFP4 exports ship separately, differing only in the lm_head:
      // one keeps it dense bf16, the other packs it to FP4. The bf16 head is
      // ~1.7GB larger on disk (~3.2GB at runtime), so it is strictly the
      // harder of the two to fit -- which is why the FP4-head cells reuse the
      // BF16-head recipes verbatim.
      { id: "nvfp4-bf16-head", label: "NVFP4-BF16-Head" },
      { id: "nvfp4-fp4-head",  label: "NVFP4-FP4-Head"  },
      // NVIDIA's own ModelOpt export of the same W4A4 body: identical
      // quantized-layer map (401 layers, FP8 attention projections + NVFP4
      // MLPs), identical tensor set, identical 21.9GB on disk, and the same
      // FP4-packed lm_head as RadixArk/Qwen3.8-27B-NVFP4 — so every cell
      // reuses that checkpoint's recipe verbatim. The one difference is that
      // it declares no `kv_cache_scheme`, so `--kv-cache-dtype auto` resolves
      // to bf16 here rather than fp8_e4m3; the cells pin fp8_e4m3 explicitly,
      // which makes the launch command and the KV pool identical either way.
      { id: "nvfp4-nvidia",    label: "NVFP4-NVIDIA"    },
      // AMD's Quark export for CDNA4 (MI355X): MXFP4 W4A4 language model,
      // vision encoder kept in bf16. OCP MXFP4, not NVFP4 -- only the
      // mi355x cell serves it.
      { id: "mxfp4",           label: "MXFP4"           },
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
        { id: "none", label: "None" },
        {
          id: "eagle", label: "EAGLE",
          // In-checkpoint MTP head; the only availability constraint is the
          // 32GB RTX 5090, where it needs the NVFP4 weights to leave room.
          disabled: (sel) => sel.hw === "xeon" || sel.hw === "arc_b" ||
            (sel.hw === "rtx5090" && !String(sel.quant).startsWith("nvfp4")),
          disableReason: (sel) => sel.hw === "xeon"
            ? "Xeon only supports no speculative decoding"
            : sel.hw === "arc_b"
            ? "Speculative decoding is not enabled for this BMG recipe"
            : "On the 32GB RTX 5090 the MTP head only fits on top of the NVFP4 weights",
          // EAGLE and DSPARK need opposite mem-fraction corrections on the
          // 5090 (EAGLE starves the state pool at boot and wants it UP;
          // DSpark starves runtime activations and wants it DOWN), so each
          // option strips the cell's value and re-pins its own.
          stripPrefixes: (sel) =>
            sel.hw === "rtx5090"
              ? ["--mem-fraction-static", "--mamba-full-memory-ratio",
                 "--max-total-tokens"]
              : [],
          flags: (sel) => [
            "--speculative-algorithm EAGLE",
            "--speculative-num-steps 3",
            "--speculative-eagle-topk 1",
            "--speculative-num-draft-tokens 4",
            // ReplaySSM spec-verify only on SM120/SM121, where it was
            // exercised; it moves the D intermediate SSM states onto a fixed
            // ring (ratio computed with D=0) and is what makes MTP fit 32GB.
            // h200 (SM90) and gb300 (SM103) keep the plain MTP recipe.
            ...(["rtx5090", "rtxpro6000", "dgx-spark"].includes(sel.hw)
              ? ["--enable-linear-replayssm-spec"]
              : []),
            // Measured on the 5090 on v0.5.19: fp32 serves at 0.94,
            // bf16 at 0.93. bf16 moved UP from 0.92 with the dense-lm_head
            // checkpoint -- the heavier weights need a larger static budget
            // before the state pool fits.
            ...(sel.hw === "rtx5090"
              ? [sel.ssmDtype === "float32"
                  ? "--mem-fraction-static 0.94"
                  : "--mem-fraction-static 0.93"]
              : []),
            // The dense-lm_head export is the one case where replayssm's tiny
            // state pool still is not enough: its head costs ~3.2GB more at
            // runtime, and at fp32 the default split leaves the pool short of
            // its slots. Measured on v0.5.19 - the published pins alone, and
            // the KV cap alone, both fail to boot here. The pins below are the
            // measured pair; pinning the ratio here overrides the calculator's
            // live value for this selection.
            ...(sel.hw === "rtx5090" &&
                sel.quant === "nvfp4-bf16-head" &&
                sel.ssmDtype === "float32"
              ? ["--max-total-tokens 16384",
                 sel.tier === "low-latency"
                   ? "--mamba-full-memory-ratio 2.67"
                   : "--mamba-full-memory-ratio 2.14"]
              : []),
          ],
        },
        {
          id: "dspark", label: "DSPARK",
          // Separately-published trained draft model; same 5090 constraint as
          // EAGLE. No --min-free-slots-delay: at --max-running-requests 1 it
          // is a strict no-op, and its real semantic (disable the delayer)
          // would silently bite anyone raising concurrency to 8+.
          // Off on MI355X: the row pins a FlashInfer draft attention backend,
          // which ROCm does not ship.
          disabled: (sel) => sel.hw === "xeon" || sel.hw === "arc_b" || sel.hw === "mi355x" ||
            (sel.hw === "rtx5090" && !String(sel.quant).startsWith("nvfp4")),
          disableReason: (sel) => sel.hw === "xeon"
            ? "Xeon only supports no speculative decoding"
            : sel.hw === "arc_b"
            ? "Speculative decoding is not enabled for this BMG recipe"
            : sel.hw === "mi355x"
            ? "DSpark's FlashInfer draft attention backend is not available on ROCm"
            : "On the 32GB RTX 5090 the DSpark draft model only fits on top of the NVFP4 weights",
          stripPrefixes: (sel) =>
            sel.hw === "rtx5090"
              ? ["--mem-fraction-static", "--mamba-full-memory-ratio",
                 "--chunked-prefill-size", "--max-total-tokens"]
              : [],
          flags: (sel) => [
            "--speculative-algorithm DSPARK",
            "--speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark",
            "--speculative-draft-attention-backend flashinfer",
            // On the 32GB 5090 this row owns the pools outright. Two things
            // fail if it does not: the KV pool sizes itself for concurrency
            // --max-running-requests 1 forbids (127,332 tokens against the
            // 9,216 one 8192-in/1024-out request needs), and the engine's
            // default split leaves the GDN state pool a fraction of what it
            // needs once the draft model's 3.64GB is counted against
            // --mem-fraction-static, so boot dies with
            // `max_mamba_cache_size=0 ... max_num_reqs=0`.
            //
            // Every value below is measured on v0.5.19 at ISL 8192 / OSL 1024,
            // concurrency 1. Pinning the ratio here overrides the calculator's
            // live value for these selections. The two FP4-head exports share
            // one set of pins; the dense-lm_head export needs its own because
            // its head costs ~3.2GB more at runtime.
            ...(sel.hw === "rtx5090"
              ? [
                  "--max-total-tokens 16384",
                  ...(sel.quant === "nvfp4-bf16-head"
                    ? ["--mem-fraction-static 0.92",
                       "--chunked-prefill-size 512",
                       sel.tier === "low-latency"
                         ? "--mamba-full-memory-ratio 3.38"
                         : "--mamba-full-memory-ratio 2.71"]
                    : sel.ssmDtype === "float32"
                      ? ["--mem-fraction-static 0.91",
                         "--chunked-prefill-size 1024",
                         sel.tier === "low-latency"
                           ? "--mamba-full-memory-ratio 6.94"
                           : "--mamba-full-memory-ratio 5.56"]
                      : ["--mem-fraction-static 0.88",
                         sel.tier === "low-latency"
                           ? "--mamba-full-memory-ratio 3.38"
                           : "--mamba-full-memory-ratio 3.12"]),
                ]
              : []),
          ],
        },
        {
          id: "dflash", label: "DFLASH2",
          // Trained block-diffusion draft, a separate checkpoint. The
          // selector projects through the target lm_head — including
          // quantized heads — so it runs on the NVFP4 checkpoint too.
          // Validated on the SM120 pair (NVFP4 measured end to end; the
          // RTX PRO 6000 BF16/FP8 cells boot-and-serve). The platforms where
          // it has not been exercised carry verificationStatus "in-progress"
          // on their cells.
          disabled: (sel) => sel.hw === "xeon" || sel.hw === "arc_b" ||
            (sel.hw === "rtx5090" && !String(sel.quant).startsWith("nvfp4")),
          disableReason: (sel) => sel.hw === "xeon"
            ? "Xeon only supports no speculative decoding"
            : sel.hw === "arc_b"
            ? "Speculative decoding is not enabled for this BMG recipe"
            : "On the 32GB RTX 5090 the DFlash2 draft model only fits on top of the NVFP4 weights",
          // fp32 needs the balanced ratio overridden, so that family is
          // stripped as well and re-emitted below.
          stripPrefixes: (sel) =>
            sel.hw === "rtx5090"
              ? sel.ssmDtype === "float32"
                ? ["--mem-fraction-static", "--mamba-full-memory-ratio"]
                : ["--mem-fraction-static"]
              : [],
          flags: (sel) => [
            "--speculative-algorithm DFLASH",
            "--speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2",
            "--speculative-num-draft-tokens 8",
            // Measured on the 5090 on v0.5.19. This cell needs a prefill chunk
            // smaller than the engine default (DSPARK is the other row that
            // does): at 0.91 the pools fit but a 2048-token chunk's activations
            // do not. The pair together is the fastest recipe on this card
            // (4.92ms median TPOT, 4.29 accept length). fp32 is greyed out by
            // the SSM dtype row.
            ...(sel.hw === "rtx5090"
              ? sel.ssmDtype === "float32"
                // FP4-head export, High-Throughput only (the SSM dtype row
                // greys out the Low-Latency tier). The balanced ratio is
                // overridden because these cells pin --max-running-requests 1,
                // so it provisions KV for concurrency the recipe never uses and
                // starves the state pool of the slots fp32 needs.
                ? ["--mem-fraction-static 0.895",
                   "--mamba-full-memory-ratio 10"]
                : ["--mem-fraction-static 0.91",
                   "--chunked-prefill-size 1024"]
              : []),
            // The dense-lm_head export carries ~3.2GB more weight at runtime,
            // which is the difference between serving at the pins above and
            // needing the pools pinned outright. Measured on v0.5.19.
            ...(sel.hw === "rtx5090" && sel.quant === "nvfp4-bf16-head"
              ? ["--max-total-tokens 16384",
                 sel.tier === "low-latency"
                   ? "--mamba-full-memory-ratio 3.38"
                   : "--mamba-full-memory-ratio 3.12"]
              : []),
          ],
        },
      ],
    },
    {
      // Serving tier via the GDN radix-cache strategy, the knob that sets S
      // (state slots per running request): extra_buffer S=5 (latency tier),
      // extra_buffer_lazy S=4 (throughput tier — fewer slots, more requests
      // per pool). The calculator reads this row for the balanced ratio.
      // The default equals the ENGINE default (extra_buffer), so an untouched
      // selection matches each platform's original recipe; both options were
      // characterized on RTX 5090 / RTX PRO 6000 only.
      id: "tier",
      title: "Serving Strategy",
      default: "low-latency",
      // Owns the flag outright: strip whatever a cell pinned, then re-emit.
      stripPrefixes: ["--mamba-radix-cache-strategy"],
      options: [
        { id: "low-latency", label: "Low-Latency",
          disabled: (sel) => sel.hw === "xeon" || sel.hw === "arc_b",
          disableReason: "Xeon and BMG do not support the GDN radix-cache serving strategy",
          flags: ["--mamba-radix-cache-strategy extra_buffer"] },
        { id: "high-throughput", label: "High-Throughput",
          disabled: (sel) => sel.hw === "xeon" || sel.hw === "arc_b",
          disableReason: "Xeon and BMG do not support the GDN radix-cache serving strategy",
          flags: ["--mamba-radix-cache-strategy extra_buffer_lazy"] },
      ],
    },
    {
      // One GDN state slot is 146.81 MiB at fp32 and 74.81 MiB at bf16 — the
      // biggest lever on the state pool that bounds concurrency on small-VRAM
      // cards. The default equals the ENGINE default (float32, the
      // checkpoint's declared precision); both precisions were characterized
      // on RTX 5090 / RTX PRO 6000 only.
      id: "ssmDtype",
      title: "Mamba SSM Dtype",
      default: "float32",
      options: [
        // Open on every platform except the 32GB RTX 5090 under DFLASH2:
        // there the fp32 state pool and the prefill CUDA-graph capture cannot
        // both fit, at any mem-fraction. Measured on main (2026-08-21, ratio
        // pinned at 10 so slots are not the binding term): 0.945 and 0.92 OOM
        // inside `Capture target prefill CUDA graph`, 0.90 OOMs on the first
        // request, and 0.88 / 0.86 / 0.84 size the state pool below the 5 (LL)
        // / 4 (HT) slots one request needs. bf16 state halves the pool and
        // serves, and is the faster cell there anyway.
        {
          id: "float32", label: "float32",
          // On the 32GB RTX 5090 a draft model plus an fp32 state pool no longer
          // fit together: the checkpoint's dense lm_head adds ~3.2GB of weights,
          // which pushes the pools up into the mem-fraction range where prefill
          // CUDA-graph capture no longer fits. Measured across 0.86-0.96 at both
          // prefill chunk sizes, plus balanced-ratio overrides up to 20: below
          // ~0.92 the state pool never reaches the tier's slot count, and at or
          // above it capture or the first request OOMs. An fp32 slot is 154MB
          // against bfloat16's 78MB, which is why only fp32 is caught. EAGLE and
          // no-speculation are unaffected -- replayssm keeps EAGLE's pool tiny
          // and no-spec loads no draft weights at all.
          // The 32GB RTX 5090 is the only card where an fp32 state pool and a
          // draft model compete, and how badly depends on the lm_head:
          //   BF16 head — the dense head's ~3.2GB leave no fp32 pool that also
          //     clears prefill CUDA-graph capture, for either draft model.
          //     Measured across 0.86-0.96 at both chunk sizes, plus balanced-
          //     ratio overrides to 20.
          //   FP4 head  — either FP4-head export (RadixArk or NVIDIA; same
          //     packed head, same footprint) frees that headroom back: DSpark
          //     serves at 0.89 on the balanced ratio and DFlash2 High-Throughput
          //     at 0.895 with the ratio overridden to 10. Only DFlash2
          //     Low-Latency stays out of reach: S=5 fp32 slots plus a full
          //     request's KV never coexist -- buying the fifth slot cuts KV to
          //     7,752 tokens against the 9,216 one 8192/1024 request needs, and
          //     generation stops after a single token.
          disabled: (sel) => sel.hw === "xeon" || sel.hw === "arc_b" ||
            (sel.hw === "rtx5090" &&
            (sel.quant === "nvfp4-bf16-head"
              ? sel.spec === "dflash" || sel.spec === "dspark"
              : sel.spec === "dflash" && sel.tier === "low-latency")),
          disableReason: (sel) => sel.hw === "xeon" || sel.hw === "arc_b"
            ? "Xeon and BMG do not support selecting the Mamba SSM dtype"
            : "On the 32GB RTX 5090 this combination has no fp32 GDN state pool that " +
              "also leaves room for prefill graph capture — use bfloat16",
          flags: ["--mamba-ssm-dtype float32"],
        },
        {
          id: "bfloat16", label: "bfloat16",
          disabled: (sel) => sel.hw === "xeon" || sel.hw === "arc_b" ||
            (sel.hw === "rtx5090" && !String(sel.quant).startsWith("nvfp4")),
          disableReason: (sel) => sel.hw === "xeon" || sel.hw === "arc_b"
            ? "Xeon and BMG do not support selecting the Mamba SSM dtype"
            : "On the 32GB RTX 5090 the bf16 GDN state pool is only a live choice for NVFP4; " +
              "the BF16 and FP8 checkpoints have no serviceable cell on this card",
          flags: ["--mamba-ssm-dtype bfloat16"],
        },
      ],
    },
  ],
  modelNames: {
    "default|bf16":  "Qwen/Qwen3.8-27B",
    "default|fp8":   "Qwen/Qwen3.8-27B-FP8",
    "default|nvfp4-bf16-head": "RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead",
    "default|nvfp4-fp4-head":  "RadixArk/Qwen3.8-27B-NVFP4",
    "default|nvfp4-nvidia":    "nvidia/Qwen3.8-27B-NVFP4",
    "default|mxfp4":           "amd/Qwen3.8-27B-Quark-AWQ-MXFP4",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",         default: "0.0.0.0"         },
    PORT:      { target: "command", label: "Bind port",         default: "30000"           },
    HF_TOKEN:  { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    CURL_HOST: { target: "curl",    label: "Server host",       default: "localhost"       },
    CURL_PORT: { target: "curl",    label: "Server port",       default: "30000"           },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,

  // The source page's measurement protocol, kept reproducible:
  // --random-range-ratio 1 pins ISL exactly; --flush-cache measures
  // cache-cold (server_traffic's `random` prompts are deterministic).
  benchmarkCommands: {
    speed:
`python3 -m sglang.benchmark.server_traffic \\
  --backend sglang-oai \\
  --host {{CURL_HOST}} --port {{CURL_PORT}} \\
  --model {{MODEL_NAME}} \\
  --dataset-name {{DATASET}} \\
  --random-input-len {{ISL}} --random-output-len {{OSL}} --random-range-ratio 1 \\
  --num-prompts {{NUM_PROMPTS}} --max-concurrency {{MAX_CONCURRENCY}} \\
  --request-rate inf \\
  --flush-cache`,
    accuracy: {
      gsm8k_pct:
`python3 -m sglang.test.run_eval \\
  --host {{CURL_HOST}} --port {{CURL_PORT}} \\
  --model {{MODEL_NAME}} \\
  --eval-name gsm8k \\
  --num-examples 1319`,
    },
  },

  accuracyLabels: [
    ["gsm8k_pct", "GSM8K", "%"],
  ],

  runModes: (s) => (s.hw === "xeon" || s.hw === "arc_b") ? ["python"] : ["python", "docker"],

  dockerImages: {
    h200:    "lmsysorg/sglang:latest",
    rtxpro6000: "lmsysorg/sglang:latest",
    rtx5090: "lmsysorg/sglang:latest",
    "dgx-spark": "lmsysorg/sglang:latest",
    gb300:   "lmsysorg/sglang:latest",
    // ROCm (gfx950) build; the generic image is CUDA-only. The MI355X cell
    // was validated on this tag.
    mi355x:  "lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261210",
  },

  github: {
    cookbookModel: "Qwen/Qwen3.8-27B",
  },

  playgroundFeatures: {
    normalizeDeltas: (deltas, derived, base) =>
      base.hw === "xeon" || base.hw === "arc_b" ? { parsers: deltas.parsers } : deltas,

    // No "Attention Parallelism" card: the page is single-GPU throughout,
    // and a TP knob would desync the ratio calculator (TP1-only geometry).
    // Re-add it together with TP-aware geometry in the calculator.

    // ----- Card: "Parsers" -----
    // Same parser pair the Qwen3.8 flagship page ships, and baked into every
    // cell: this model is used through agent harnesses, and a deploy command
    // without them returns tool calls as raw text instead of structured
    // `tool_calls`. So this card is an opt-OUT — the handler derives both chips
    // as already-on from the cell and strips the flag when one is toggled off.
    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser qwen3" },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser qwen3_coder" },
      ],
    },

    // ----- Card: "Speculative Decoding" -----
    // The in-checkpoint 1-layer MTP head. The source page wrote the preset as
    // `--speculative-algorithm NEXTN`; NEXTN is an alias of EAGLE, so it is
    // normalized here (the Playground strips/derives by the first token, and an
    // alias would survive toggles and double up). DSpark is the trained draft
    // model, a separate checkpoint.
    speculative: {
      showWhen: (base) => base.hw !== "xeon" && base.hw !== "arc_b",
      options: [
        { id: "current", label: "Inherited from base" },
        { id: "off",     label: "Off (greedy)" },
        { id: "mtp",     label: "EAGLE / MTP",
          flags: ["--speculative-algorithm EAGLE", "--speculative-num-steps 3",
                  "--speculative-eagle-topk 1", "--speculative-num-draft-tokens 4"] },
        { id: "dspark",  label: "DSpark",
          disable: { hw: ["mi355x"] },
          disableReason: "DSpark's FlashInfer draft attention backend is not available on ROCm",
          // Same three flags as the Deploy panel's DSPARK option, so the two
          // paths compose identical commands.
          flags: ["--speculative-algorithm DSPARK",
                  "--speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark",
                  "--speculative-draft-attention-backend flashinfer"] },
        { id: "dflash",  label: "DFlash2",
          // Same trio as the Deploy panel's DFLASH2 option.
          flags: ["--speculative-algorithm DFLASH",
                  "--speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2",
                  "--speculative-num-draft-tokens 8"] },
      ],
    },

    // ----- Card: single-selects over one flag family each -----
    flagSelects: [
      {
        // trtllm_mha is SM100-only, so every cell bakes flashinfer (SM90 and
        // SM120 alike). FA3 is the SM90 alternative — measured slightly faster
        // at bs=1 on H200. Triton is the documented fallback when MTP runs on a
        // FlashInfer build whose prefill `plan` predates `uniform_q_len`
        // (<= 0.6.15.post1).
        id: "attnBackend", title: "Attention Backend",
        showWhen: (b) => b.hw !== "xeon" && b.hw !== "arc_b" && b.hw !== "mi355x",
        stripPrefixes: ["--attention-backend"],
        options: [
          { id: "flashinfer", label: "FlashInfer (default)",
            flags: ["--attention-backend flashinfer"] },
          { id: "fa3", label: "FlashAttention-3 (SM90 only)",
            flags: ["--attention-backend fa3"] },
          { id: "triton", label: "Triton — MTP fallback on older FlashInfer",
            flags: ["--attention-backend triton"] },
        ],
      },
      {
        // Halving kv_bytes_per_token (65.5 KB bf16 -> 32.8 KB fp8) doubles the
        // KV pool at a fixed --mamba-full-memory-ratio. Every deployment cell
        // now pins fp8_e4m3, so this row is the opt-OUT: pick BFloat16 to undo
        // it on the BF16/FP8 checkpoints, which carry no fp8 KV calibration.
        id: "kvCacheDtype", title: "KV Cache Precision",
        showWhen: (b) => b.hw !== "xeon" && b.hw !== "arc_b",
        stripPrefixes: ["--kv-cache-dtype"],
        options: [
          { id: "auto", label: "Auto (checkpoint-declared)" },
          { id: "fp8",  label: "FP8 (E4M3) — halves KV memory", flags: ["--kv-cache-dtype fp8_e4m3"] },
          { id: "bf16", label: "BFloat16", flags: ["--kv-cache-dtype bfloat16"] },
        ],
      },
      {
        // One state slot is 154.7 MB at fp32, 79.2 MB at bf16 — the single
        // biggest lever on the GDN state pool, which is what bounds concurrency
        // on small-VRAM cards.
        id: "mambaSsmDtype", title: "GDN State Precision",
        showWhen: (b) => b.hw !== "xeon" && b.hw !== "arc_b",
        stripPrefixes: ["--mamba-ssm-dtype"],
        options: [
          { id: "auto", label: "Auto (FP32)" },
          { id: "bf16", label: "BFloat16 — halves state memory", flags: ["--mamba-ssm-dtype bfloat16"] },
        ],
      },
      {
        // Whole-model prefix cache. Off drops the per-request state cost to
        // S=1 slot, which is the cheapest way to buy concurrency on a 32GB card
        // when the traffic has no shared prefixes (offline batch, evals).
        id: "prefixCache", title: "Prefix Cache",
        showWhen: (b) => b.hw !== "xeon" && b.hw !== "arc_b",
        stripPrefixes: ["--disable-radix-cache"],
        options: [
          { id: "on",  label: "On" },
          { id: "off", label: "Off (S=1)", flags: ["--disable-radix-cache"] },
        ],
      },
      {
        // How GDN state buffers for radix reuse — slot cost per request S:
        // extra_buffer 5, extra_buffer_lazy 4, no_buffer 3. No strategy exists
        // with the prefix cache off, so the row hides (and stops emitting) there.
        // Changing S changes the balanced ratio — recompute it in the page's
        // calculator after picking a strategy here.
        id: "mambaRadix", title: "GDN Radix Cache Strategy",
        showWhen: (b, v, d) => b.hw !== "xeon" && b.hw !== "arc_b" && (((v && v.prefixCache) ?? (d && d.prefixCache)) !== "off"),
        stripPrefixes: ["--mamba-radix-cache-strategy"],
        options: [
          { id: "auto",  label: "Auto (extra_buffer, S=5)" },
          { id: "lazy",  label: "extra_buffer_lazy (S=4)", flags: ["--mamba-radix-cache-strategy extra_buffer_lazy"] },
          { id: "nobuf", label: "no_buffer (S=3)",         flags: ["--mamba-radix-cache-strategy no_buffer"] },
        ],
      },
    ],
  },

  // Verification: RTX 5090 / RTX PRO 6000 cells were measured across their
  // whole overlay envelope; the h200/gb300 badges carry the source page's
  // validation, which covers the overlay defaults (plus plain MTP on gb300) —
  // non-default overlay picks there are valid but unmeasured. DGX Spark was
  // measured across its whole overlay envelope too, but to a weaker standard
  // (boot-and-serve only — see the cell block comment below).
  //
  // Cells carry NO --mamba-full-memory-ratio: the ratio depends on workload,
  // S, D and kv_bytes_per_token, so the page's calculator computes it live
  // and the engine pins it into the rendered command — which it only does
  // while the cell stays ratio-free (_deployment.jsx `cellWithRatio`).
  cells: [
    {
      // H200 141GB, FP8 blockwise (~28.5GB of weights). The 32768-token chunk
      // is the H200-validated setting: SM90 prefill is fast enough that a big
      // chunk stalls decode far less than on SM120, and the SM90 FlashInfer GDN
      // prefill default engages under it (fp32 state pool, chunk <= 32768).
      // No NVFP4 cell on this card, for any of the three exports: SM90 has no
      // FP4 tensor cores, so a W4A4 checkpoint's MLP would fall back to the
      // Marlin W4A16 weight-only path — runnable, but not a recipe this page
      // ships.
      match: { hw: "h200", variant: "default", quant: "fp8", nodes: "single" },
      verified: true,
      // DFLASH2 has not been exercised on this platform; every other overlay
      // pick keeps this cell's original validation.
      verificationStatus: (sel) =>
        sel.spec === "dflash" ? "in-progress" : "verified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 32768",
        "--max-prefill-tokens 32768",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // H200, BF16 reference checkpoint (~54GB of weights).
      match: { hw: "h200", variant: "default", quant: "bf16", nodes: "single" },
      verified: true,
      // DFLASH2 has not been exercised on this platform; every other overlay
      // pick keeps this cell's original validation.
      verificationStatus: (sel) =>
        sel.spec === "dflash" ? "in-progress" : "verified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 32768",
        "--max-prefill-tokens 32768",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // The page's headline recipe: NVFP4 W4A4 on the 96GB workstation card,
      // ~16.5GB of weights, fp8 KV auto-enabled by the checkpoint.
      match: { hw: "rtxpro6000", variant: "default", quant: "nvfp4-bf16-head", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // Same recipe as the BF16-head cell above: the FP4 head is smaller,
      // so anything that fits the bf16 head fits here with room to spare.
      // The page's headline recipe: NVFP4 W4A4 on the 96GB workstation card,
      // ~16.5GB of weights, fp8 KV auto-enabled by the checkpoint.
      match: { hw: "rtxpro6000", variant: "default", quant: "nvfp4-fp4-head", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // NVIDIA's ModelOpt export of the same W4A4 body and FP4 lm_head as the
      // RadixArk FP4-head checkpoint above, so it reuses that recipe verbatim.
      // Re-measured against this export on v0.5.19: all 16 overlay
      // combinations (spec x tier x state dtype) serve at these pins and score
      // 94.01-95.00% on the full 1319-question GSM8K.
      match: { hw: "rtxpro6000", variant: "default", quant: "nvfp4-nvidia", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // FP8 blockwise, ~28.5GB of weights — comfortable on 96GB.
      match: { hw: "rtxpro6000", variant: "default", quant: "fp8", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // BF16, the reference checkpoint.
      match: { hw: "rtxpro6000", variant: "default", quant: "bf16", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // RTX 5090 32GB. NVFP4 is the only checkpoint that fits (FP8 does not
      // boot — total_rest_memory negative at every mem-fraction, measured —
      // and BF16 does not fit). Published operating point is ONE request in
      // flight; --cuda-graph-max-bs-decode 1 also protects the token pool (default
      // capture set costs 39,247 -> 37,347 and K 8 -> 7). The `warn` below
      // carries the user-facing guidance for raising concurrency.
      match: { hw: "rtx5090", variant: "default", quant: "nvfp4-bf16-head", nodes: "single" },
      verified: true,
      // Rendered with the cell so nobody ships the bs=1 pins into a
      // multi-user deployment unaware.
      warn:
        "This recipe serves ONE request at a time: --max-running-requests 1 " +
        "and --cuda-graph-max-bs-decode 1 pin it to the validated single-stream " +
        "envelope. To handle more concurrent requests, raise both flags " +
        "together and re-derive --mamba-full-memory-ratio (and mem-fraction) " +
        "with the [Mamba ratio calculator](#mamba-ratio-calculator) — on this " +
        "32GB card the GDN state pool, not KV, is what runs out first.",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.9",
        "--attention-backend flashinfer",
        "--max-running-requests 1",
        "--cuda-graph-max-bs-decode 1",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // Same recipe as the BF16-head cell above: the FP4 head is smaller,
      // so anything that fits the bf16 head fits here with room to spare.
      // RTX 5090 32GB. NVFP4 is the only checkpoint that fits (FP8 does not
      // boot — total_rest_memory negative at every mem-fraction, measured —
      // and BF16 does not fit). Published operating point is ONE request in
      // flight; --cuda-graph-max-bs-decode 1 also protects the token pool (default
      // capture set costs 39,247 -> 37,347 and K 8 -> 7). The `warn` below
      // carries the user-facing guidance for raising concurrency.
      match: { hw: "rtx5090", variant: "default", quant: "nvfp4-fp4-head", nodes: "single" },
      verified: true,
      // Rendered with the cell so nobody ships the bs=1 pins into a
      // multi-user deployment unaware.
      warn:
        "This recipe serves ONE request at a time: --max-running-requests 1 " +
        "and --cuda-graph-max-bs-decode 1 pin it to the validated single-stream " +
        "envelope. To handle more concurrent requests, raise both flags " +
        "together and re-derive --mamba-full-memory-ratio (and mem-fraction) " +
        "with the [Mamba ratio calculator](#mamba-ratio-calculator) — on this " +
        "32GB card the GDN state pool, not KV, is what runs out first.",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.9",
        "--attention-backend flashinfer",
        "--max-running-requests 1",
        "--cuda-graph-max-bs-decode 1",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // NVIDIA's ModelOpt export: same body, same FP4 lm_head, same 21.9GB of
      // weights as the RadixArk FP4-head checkpoint, so the 32GB fit and every
      // mem-fraction pin the overlay rows apply carry over unchanged.
      match: { hw: "rtx5090", variant: "default", quant: "nvfp4-nvidia", nodes: "single" },
      // Measured on v0.5.19 against this export: all 15 offered overlay
      // combinations serve and score 93.93-94.92% on the full 1319-question
      // GSM8K. Every winning launch command is identical to the FP4-head
      // export's, which is what "reuses that recipe verbatim" above is claiming.
      verified: true,
      // Rendered with the cell so nobody ships the bs=1 pins into a
      // multi-user deployment unaware.
      warn:
        "This recipe serves ONE request at a time: --max-running-requests 1 " +
        "and --cuda-graph-max-bs-decode 1 pin it to the validated single-stream " +
        "envelope. To handle more concurrent requests, raise both flags " +
        "together and re-derive --mamba-full-memory-ratio (and mem-fraction) " +
        "with the [Mamba ratio calculator](#mamba-ratio-calculator) — on this " +
        "32GB card the GDN state pool, not KV, is what runs out first.",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.9",
        "--attention-backend flashinfer",
        "--max-running-requests 1",
        "--cuda-graph-max-bs-decode 1",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // DGX Spark (GB10, SM121): single node, 128GB coherent unified memory
    // shared with the CPU — every checkpoint fits, so all three quants get a
    // cell. These cells reuse the RTX PRO 6000 recipe at one lower
    // mem-fraction rather than a separate SM121 operating point: both cards
    // are SM12x Blackwell, and GB10's 128GB unified pool is larger than the
    // 6000's 96GB, so a recipe that fits the smaller card has headroom here.
    //
    // Why 0.80 and not the 0.85 every other SM12x cell pins: the pool is
    // unified, so mem-fraction prices the HOST's memory too. 0.85 of 128GB
    // leaves ~8GB for the OS — exactly DGX OS earlyoom's SIGTERM threshold —
    // and the first long prefill or boot-time graph capture dips under it and
    // gets the scheduler killed (exit code -15, no traceback; check
    // `journalctl -u earlyoom`). Re-measured on v0.5.19: at 0.85,
    // 15 of 48 cells were SIGTERMed, and which 15 is margin noise, biased
    // toward the big-state configs (bfloat16 SSM, DSPARK/DFLASH2 ratios); at
    // 0.80 every cell served on every attempt.
    //
    // Validated on GB10 (SM121 / aarch64) on v0.5.19: all 80 configurations —
    // DFLASH2 included — booted and served at ISL 8192 / OSL 1024,
    // concurrency 1. Boot-and-serve only -- no throughput or acceptance-length
    // numbers were taken, so this is a weaker standard than the SM120 pair's
    // validation, and the Deploy-panel Note says so. NVFP4 was exercised with
    // the BF16-LMHead export (same as the SM120 re-measurement); the
    // packed-head export also served its DFLASH2 cells on this platform in the
    // 12-cell DFLASH2 pass.
    {
      match: { hw: "dgx-spark", variant: "default", quant: "nvfp4-bf16-head", nodes: "single" },
      // All 16 overlay combinations served on GB10 on v0.5.19, DFLASH2
      // included — its selector folded into the draft CUDA graph in all four
      // of its cells here.
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.80",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // Same recipe as the BF16-head cell above: the FP4 head is smaller,
      // so anything that fits the bf16 head fits here with room to spare.
      match: { hw: "dgx-spark", variant: "default", quant: "nvfp4-fp4-head", nodes: "single" },
      // All 16 overlay combinations served on GB10 on v0.5.19, DFLASH2
      // included — its selector folded into the draft CUDA graph in all four
      // of its cells here.
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.80",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // NVIDIA's ModelOpt export of the same W4A4 body as the RadixArk FP4-head
      // checkpoint, on that cell's recipe.
      match: { hw: "dgx-spark", variant: "default", quant: "nvfp4-nvidia", nodes: "single" },
      // Re-measured against this export on v0.5.19: all 16 overlay
      // combinations serve at these pins and score 94.16-95.07% on the full
      // 1319-question GSM8K (float32 and bfloat16 halves run on two separate
      // GB10 boxes).
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.80",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "dgx-spark", variant: "default", quant: "fp8", nodes: "single" },
      // All 16 overlay combinations served on GB10 on v0.5.19, DFLASH2
      // included. This checkpoint held the sweep's most earlyoom-prone cells
      // at 0.85 (every bfloat16-SSM pick was killed); all clean at 0.80.
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.80",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "dgx-spark", variant: "default", quant: "bf16", nodes: "single" },
      // All 16 overlay combinations served on GB10 on v0.5.19, DFLASH2
      // included. Heaviest checkpoint (52GB, ~6.5 min to load its 18 shards
      // from NVMe — budget ~10 min to READY before calling a boot hung).
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.80",
        "--attention-backend flashinfer",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    // GB300 (SM103), single 288GB GPU. Base and plain-MTP arms measured
    // 2026-08-14 on lmsysorg/sglang-nightly:dev @ c4271c3fe (attention resolves to
    // engine default — no pin, so cell and measurement see the same kernel).
    // Verified envelope: spec none|eagle at engine-default tier/state dtype.
    {
      match: { hw: "gb300", variant: "default", quant: "nvfp4-bf16-head", nodes: "single" },
      verified: true,
      // DFLASH2 has not been exercised on this platform; every other overlay
      // pick keeps this cell's original validation.
      verificationStatus: (sel) =>
        sel.spec === "dflash" ? "in-progress" : "verified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // Same recipe as the BF16-head cell above: the FP4 head is smaller,
      // so anything that fits the bf16 head fits here with room to spare.
      match: { hw: "gb300", variant: "default", quant: "nvfp4-fp4-head", nodes: "single" },
      verified: true,
      // DFLASH2 has not been exercised on this platform; every other overlay
      // pick keeps this cell's original validation.
      verificationStatus: (sel) =>
        sel.spec === "dflash" ? "in-progress" : "verified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "default", quant: "nvfp4-nvidia", nodes: "single" },
      verified: true,
      // DFLASH2 has not been exercised on this platform; every other overlay
      // pick keeps this cell's original validation.
      verificationStatus: (sel) =>
        sel.spec === "dflash" ? "in-progress" : "verified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "default", quant: "fp8", nodes: "single" },
      verified: true,
      // DFLASH2 has not been exercised on this platform; every other overlay
      // pick keeps this cell's original validation.
      verificationStatus: (sel) =>
        sel.spec === "dflash" ? "in-progress" : "verified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "gb300", variant: "default", quant: "bf16", nodes: "single" },
      verified: true,
      // DFLASH2 has not been exercised on this platform; every other overlay
      // pick keeps this cell's original validation.
      verificationStatus: (sel) =>
        sel.spec === "dflash" ? "in-progress" : "verified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.85",
        "--chunked-prefill-size 2048",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // Xeon CPU: reference recipe only, not benchmarked on this page. No
      // NVFP4 cell — those checkpoints have no verified CPU recipe.
      match: { hw: "xeon", variant: "default", quant: "bf16", nodes: "single" },
      verified: false,
      verificationStatus: "unverified",
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device cpu",
        "--disable-overlap-schedule",
        "--tp 6",
        "--mem-fraction-static 0.8",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "xeon", variant: "default", quant: "fp8", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device cpu",
        "--disable-overlap-schedule",
        "--tp 6",
        "--mem-fraction-static 0.8",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "arc_b", variant: "default", quant: "bf16", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device xpu",
        "--attention-backend intel_xpu",
        "--linear-attn-backend intel_xpu",
        "--tp 4",
        "--mem-fraction-static 0.8",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // Intel Arc Pro B-Series (BMG), 2x 32GB cards: on one 32GB card the FP8
      // checkpoint (~28.5GB) leaves no serviceable pool, so it runs at TP=2.
      // The GDN kernels are selected per phase so the umbrella --linear-attn-backend
      // stays triton, which is what lets the radix cache resolve to
      // extra_buffer / extra_buffer_lazy (an umbrella intel_xpu falls back to
      // no_buffer). No --kv-cache-dtype pin, as on Xeon: the KV pool stays bf16.
      // The ratio calculator is TP1-only, so no ratio is pinned here and SGLang
      // sizes the pools itself. Measured on main across both Serving Strategy
      // options and both Mamba SSM dtypes; speculative decoding is greyed out.
      match: { hw: "arc_b", variant: "default", quant: "fp8", nodes: "single" },
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device xpu",
        "--attention-backend intel_xpu",
        "--linear-attn-decode-backend intel_xpu",
        "--linear-attn-prefill-backend intel_xpu",
        "--tp 2",
        "--mem-fraction-static 0.8",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      // MI355X 288GB, AMD Quark MXFP4 (W4A4 language model, bf16 vision
      // encoder). SGLANG_USE_AITER selects the AITER MXFP4 GEMM, attention,
      // norm and rope kernels; the ROCm image sets it, a bare-pip host does
      // not. The flags follow the AMD nightly performance config for this
      // checkpoint at TP1, plus the breakable prefill CUDA graph: on HIP the
      // prefill graph is off unless a backend is set
      // (cuda_graph_config.default_prefill_backend), and turning it on was
      // measured at +9.5% image throughput (-16% TTFT) at TP1 and +2.5% at
      // TP2. It was accuracy-checked (GSM8K, MMMU) but is not bit-exact
      // against eager prefill. The full GSM8K run for this exact cell is
      // still outstanding, so the envelope reports in-progress.
      match: { hw: "mi355x", variant: "default", quant: "mxfp4", nodes: "single" },
      verified: false,
      verificationStatus: "in-progress",
      env: [
        "SGLANG_USE_AITER=1",
      ],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--quantization quark",
        "--kv-cache-dtype fp8_e4m3",
        "--mem-fraction-static 0.9",
        "--attention-backend aiter",
        "--chunked-prefill-size 16384",
        "--cuda-graph-backend-prefill breakable",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_coder",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
