// Migrated from legacy mimo-v25-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // MiMo-V2.5 family deployment matrix:
  //   Variant × Hardware → slug, tp, multinode, blackwell
  //
  //   V2.5-Pro (1.02T / 42B active) — text-only:
  //     H200  → tp=16, 2 nodes,     FP8 (Hopper: fa3 + DeepEP)
  //     H100  → tp=16, 2 nodes,     FP8 (Hopper: fa3 + DeepEP)
  //     B200  → tp=8,  single-node, FP8 (Blackwell verified: fa4 + flashinfer_trtllm)
  //     GB300 → tp=8,  2 nodes,     FP8 (Blackwell verified: fa4 + flashinfer_trtllm + NCCL_MNNVL)
  //   V2.5 (310B / 15B active) — multimodal. Checkpoint is TP=4 interleaved,
  //   so attention-TP per DP group must be 4; effective parallelism = TP/DP = 4.
  //     H200  → tp=8, dp=2, single-node, FP8 (verified)
  //     H100  → tp=8, dp=2, single-node, FP8
  //     B200  → tp=4, dp=1, single-node, FP8 (Blackwell: vision fa4)
  //     GB300 → tp=4, dp=1, single-node, FP8 (Blackwell: vision fa4)
  //
  //   Optional toggles:
  //     EAGLE MTP — adds --speculative-* flags (CUDA only).
  //     DeepEP    — Hopper and Ascend A5 (Blackwell uses flashinfer_trtllm).
  //                 Adds --moe-a2a-backend deepep + --moe-dense-tp-size 1
  //                 (and --ep on Pro) + SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256.
  //                 Requires `pip install deep_ep`.

  const options = {
    modelVariant: {
      name: "modelVariant",
      title: "Model Variant",
      items: [
        { id: "pro",  label: "V2.5-Pro", default: true,  subtitle: "1.02T / 42B" },
        { id: "base", label: "V2.5",     default: false, subtitle: "310B / 15B"  },
      ],
    },
    hardware: {
      name: "hardware",
      title: "Hardware Platform",
      items: [
        { id: "h200",     label: "H200",     default: true  },
        { id: "h100",     label: "H100",     default: false },
        { id: "b200",     label: "B200",     default: false },
        { id: "gb300",    label: "GB300",    default: false },
        { id: "tpu-v7x",  label: "TPU v7x",  default: false, subtitle: "sgl-jax, Pro only" },
        { id: "tpu-v6e",  label: "TPU v6e",  default: false, subtitle: "sgl-jax, Pro only" },
        { id: "ascend-a5", label: "Ascend A5",  default: false, subtitle: "950PR/DT, Pro only" },
      ],
    },
    deploymentShape: {
      name: "deploymentShape",
      title: "Deployment Shape",
      condition: (values) => values.hardware === "ascend-a5",
      items: [
        { id: "single", label: "1 Node",  subtitle: "PD mixed",  default: true },
        { id: "pd",     label: "2 Nodes", subtitle: "PD disagg", default: false },
      ],
    },
    eagleMtp: {
      name: "eagleMtp",
      title: "EAGLE MTP",
      condition: (values) => values.hardware !== "ascend-a5",
      items: [
        { id: "enabled",  label: "Enabled",  default: true,  subtitle: "EAGLE" },
        { id: "disabled", label: "Disabled", default: false },
      ],
    },
    dpAttention: {
      name: "dpAttention",
      title: "DP Attention",
      condition: (values) => values.hardware !== "ascend-a5",
      items: [
        { id: "enabled",  label: "Enabled",  default: false, subtitle: "auto for V2.5" },
        { id: "disabled", label: "Disabled", default: true },
      ],
    },
    expertParallelism: {
      name: "expertParallelism",
      title: "Expert Parallelism",
      condition: (values) => values.hardware !== "ascend-a5",
      items: [
        { id: "enabled",  label: "Enabled",  default: false, subtitle: "Pro Hopper" },
        { id: "disabled", label: "Disabled", default: true },
      ],
    },
    deepep: {
      name: "deepep",
      title: "DeepEP",
      items: [
        { id: "enabled",  label: "Enabled",  default: false, subtitle: "needs deep_ep" },
        { id: "disabled", label: "Disabled", default: true,  subtitle: "default" },
      ],
    },
    reasoningParser: {
      name: "reasoningParser",
      title: "Reasoning Parser",
      items: [
        { id: "enabled",  label: "Enabled",  default: true,  subtitle: "mimo" },
        { id: "disabled", label: "Disabled", default: false },
      ],
    },
    toolcall: {
      name: "toolcall",
      title: "Tool Call Parser",
      items: [
        { id: "enabled",  label: "Enabled",  default: true,  subtitle: "mimo" },
        { id: "disabled", label: "Disabled", default: false },
      ],
    },
  };

  // Per (variant, hardware): HF slug, tp, multinode info, Blackwell flag.
  // The attention qkv_proj is TP-interleaved, so attention-TP per DP group is
  // fixed: V2.5 (base) is TP=4-interleaved, V2.5-Pro is TP=8-interleaved. When
  // tp exceeds that factor, DP-attention is required with `dp = tp / factor`
  // (Pro: tp/8, base: tp/4); when tp equals the factor there is a single
  // attention group and no `dp` field is set. So Pro on Hopper (tp=16) needs
  // dp=2, while Pro on Blackwell (tp=8) needs no dp-attention at all.
  // TPU rows go through the sgl-jax stack (`python -m sgl_jax.launch_server`),
  // not the CUDA `sglang serve` binary; tp == total JAX devices across nodes.
  const HW_VARIANT_SPEC = {
    "pro|h200":     { slug: "XiaomiMiMo/MiMo-V2.5-Pro", tp: 16, multinode: true,  nnodes: 2,  blackwell: false, jax: false, dp: 2 },
    "pro|h100":     { slug: "XiaomiMiMo/MiMo-V2.5-Pro", tp: 16, multinode: true,  nnodes: 2,  blackwell: false, jax: false, dp: 2 },
    "pro|b200":     { slug: "XiaomiMiMo/MiMo-V2.5-Pro", tp: 8,  multinode: false,             blackwell: true,  jax: false },
    "pro|gb300":    { slug: "XiaomiMiMo/MiMo-V2.5-Pro", tp: 8,  multinode: true,  nnodes: 2,  blackwell: true,  jax: false },
    "pro|tpu-v7x":  { slug: "XiaomiMiMo/MiMo-V2.5-Pro", tp: 32, multinode: true,  nnodes: 4,  blackwell: false, jax: true  },
    "pro|tpu-v6e":  { slug: "XiaomiMiMo/MiMo-V2.5-Pro", tp: 64, multinode: true,  nnodes: 16, blackwell: false, jax: true  },
    "base|h200":    { slug: "XiaomiMiMo/MiMo-V2.5",     tp: 8,  multinode: false,             blackwell: false, jax: false, dp: 2 },
    "base|h100":    { slug: "XiaomiMiMo/MiMo-V2.5",     tp: 8,  multinode: false,             blackwell: false, jax: false, dp: 2 },
    "base|b200":    { slug: "XiaomiMiMo/MiMo-V2.5",     tp: 4,  multinode: false,             blackwell: true,  jax: false, dp: 1 },
    "base|gb300":   { slug: "XiaomiMiMo/MiMo-V2.5",     tp: 4,  multinode: false,             blackwell: true,  jax: false, dp: 1 },
  };

  const multiNodeFlags = (nnodes) => [
    `  --nnodes ${nnodes}`,
    `  --node-rank <node-rank>`,
    `  --dist-init-addr <node0-ip>:20000`,
  ];

  const prependMultiNodeNote = (cmd, nnodes) =>
    `# Multi-node (${nnodes} nodes). Run the same command on every node with:\n` +
    `#   <node-rank> = 0 on the head node, 1..${nnodes - 1} on the others\n` +
    `#   <node0-ip>  = IP of the head node (reachable from all others)\n` +
    `${cmd}`;

  // Toggles whose value is forced by the current variant + hardware. Returns
  // { optionName -> { force: "enabled" | "disabled", reason } }. The render
  // layer grays out the OTHER radio, and a useEffect snaps the value to the
  // forced choice so the UI never disagrees with the generated command.
  const computeConstraints = (variant, hardware) => {
    const isPro = variant === "pro";
    const spec = HW_VARIANT_SPEC[`${variant}|${hardware}`];
    const blackwell = spec ? spec.blackwell : false;
    const jax = hardware === "tpu-v6e" || hardware === "tpu-v7x" || (spec ? spec.jax : false);
    const c = {};
    // Ascend A5 (950PR/DT) recipes exist for MiMo-V2.5-Pro only; the
    // CUDA-only toggles are hidden for A5.
    if (hardware === "ascend-a5") {
      c.modelVariant = { force: "pro", reason: "Ascend A5 recipes exist for MiMo-V2.5-Pro only." };
      return c;
    }
    // Both checkpoints are TP-interleaved (Pro: 8, base: 4), so attention-TP per
    // DP group must equal that factor. When the spec carries dp>1 (Pro/Hopper
    // tp=16, base tp=8) DP-attention with `--attn-dp-size = tp/factor` is required; without
    // it a bare `--tp` gives attn_tp = tp != factor and the loader rejects the
    // checkpoint. When no dp>1 (Pro/Blackwell tp=8, base tp=4) it's a single
    // attention group and DP-attention must stay off.
    if (spec && !jax) {
      const factor = isPro ? 8 : 4;
      if (spec.dp > 1) {
        c.dpAttention = { force: "enabled", reason: `Checkpoint is TP=${factor}-interleaved; DP-attention is required (--attn-dp-size = tp/${factor} = ${spec.dp}).` };
      } else {
        c.dpAttention = { force: "disabled", reason: `Single attention group on this hardware (tp=${factor}, no dp-attention).` };
      }
    }
    if (blackwell) {
      // DeepEP upstream targets Ampere/Hopper PTX; only experimental paths exist
      // for sm_100 in sglang and the verified Blackwell stack uses flashinfer_trtllm.
      c.deepep = { force: "disabled", reason: "Blackwell uses flashinfer_trtllm; DeepEP is Hopper / Ampere only." };
    }
    if (jax) {
      // sgl-jax stack: only V2.5-Pro is supported on TPU today; speculative
      // decoding and the DeepEP CUDA backend do not apply to the JAX runtime.
      // EP is always on (both verified launch commands set --ep-size = --tp-size).
      c.modelVariant = { force: "pro", reason: "sgl-jax TPU runtime only supports MiMo-V2.5-Pro today." };
      c.eagleMtp = { force: "disabled", reason: "EAGLE MTP is not supported on the sgl-jax TPU runtime." };
      c.deepep = { force: "disabled", reason: "DeepEP is a CUDA-only backend; sgl-jax uses the fused Pallas MoE kernel." };
      c.expertParallelism = { force: "enabled", reason: "sgl-jax TPU recipes always use EP = TP." };
    }
    return c;
  };

  const resolveItems = (option, constraints) => {
    const c = constraints[option.name];
    if (!c) return option.items;
    // Gray out every item that doesn't match the forced choice. Works for both
    // binary (enabled/disabled) toggles and N-way options like modelVariant.
    return option.items.map((item) =>
      item.id !== c.force ? { ...item, disabled: true, disabledReason: c.reason } : item,
    );
  };

  const getInitialState = () => {
    const initialState = {};
    const constraints = computeConstraints("pro", "h200");
    for (const [key, option] of Object.entries(options)) {
      const items = resolveItems(option, constraints);
      const def = items.find((i) => i.default && !i.disabled) || items.find((i) => !i.disabled) || items[0];
      initialState[key] = def.id;
    }
    return initialState;
  };

  // Snap forced toggles to their required value whenever variant/hardware
  // changes — keeps the visible radio in sync with the generated command.

  const ascendA5SingleCommand = String.raw`# ============================================================
# Ascend A5 (950PR/DT), 1 node / 8 cards, PD mixed.
# Before running, update the following variables:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/MiMo-V2.5-Pro-FP4-DFlash

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

export DEEPEP_HYBRID_DEPLOYMENT=1
export DEEPEP_HCCL_BUFFSIZE=2500
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
export DEEPEP_NORMAL_LONG_SEQ_ROUND=10

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --chunked-prefill-size 8192 \
    --max-running-requests 8 \
    --mem-fraction-static 0.905 \
    --max-total-tokens 600000 \
    --swa-full-tokens-ratio 0.3 \
    --disable-decode-cuda-graph \
    --moe-a2a-backend deepep \
    --deepep-mode auto
`;

  const ascendA5PdCommand = String.raw`# ============================================================
# Before running, update the following variables:
#   <prefill-node-ip>, <decode-node-ip>: node IP addresses
#   <network-interface>: HCCL/GLOO network interface
#   MODEL_PATH: path to the model weights directory
#   DRAFT_MODEL_PATH: path to the draft model weights directory
# ============================================================

# ===== Prefill node (<prefill-node-ip>) =====
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_MF_TRANSFER_PROTOCOL=device_urma
export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32
export ASCEND_MF_STORE_URL=tcp://<prefill-node-ip>:24670

MODEL_PATH=/path/to/model-weights
DRAFT_MODEL_PATH=/path/to/draft-model-weights

export DEEPEP_HCCL_BUFFSIZE=2500
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
export DEEPEP_NORMAL_LONG_SEQ_ROUND=10
export GLOO_SOCKET_IFNAME=<network-interface>
export HCCL_SOCKET_IFNAME=<network-interface>

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --disaggregation-mode prefill \
    --host <prefill-node-ip> \
    --port 8000 \
    --disaggregation-bootstrap-port 8998 \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --chunked-prefill-size 16384 \
    --trust-remote-code \
    --max-running-requests 32 \
    --mem-fraction-static 0.85 \
    --max-total-tokens 800000 \
    --swa-full-tokens-ratio 0.3 \
    --disaggregation-transfer-backend ascend \
    --moe-a2a-backend deepep \
    --deepep-mode normal \
    --disable-radix-cache

# ===== Decode node (<decode-node-ip>) =====
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_MF_TRANSFER_PROTOCOL=device_urma
export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32
export ASCEND_MF_STORE_URL=tcp://<prefill-node-ip>:24670

MODEL_PATH=/path/to/model-weights
DRAFT_MODEL_PATH=/path/to/draft-model-weights

export DEEPEP_HCCL_BUFFSIZE=1200
export GLOO_SOCKET_IFNAME=<network-interface>
export HCCL_SOCKET_IFNAME=<network-interface>
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --disaggregation-mode decode \
    --host <decode-node-ip> \
    --port 8001 \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --trust-remote-code \
    --max-running-requests 16 \
    --mem-fraction-static 0.9 \
    --swa-full-tokens-ratio 0.1 \
    --cuda-graph-bs-decode 1 2 4 8 12 16 \
    --disaggregation-transfer-backend ascend \
    --moe-a2a-backend deepep \
    --deepep-mode low_latency \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path $DRAFT_MODEL_PATH \
    --speculative-num-draft-tokens 8 \
    --enable-metrics \
    --disable-radix-cache

# ===== Router (any host that can reach both nodes) =====
# --model-id must match the MODEL_PATH the workers were launched with.
sgl-router \
    --model-id /path/to/model-weights \
    --no-tokenizer \
    --worker-urls http://<prefill-node-ip>:8000 http://<decode-node-ip>:8001 \
    --host 127.0.0.1 \
    --port 6688 \
    --request-timeout-secs 1800 \
    --stale-request-timeout-secs 1800
`;

  // The A5 recipes are validated with DeepEP (the NPU "Expert Parallelism"
  // path). When the toggle is off, drop the DeepEP env vars and MoE all-to-all
  // flags so the server falls back to the default MoE backend.
  const withoutDeepEp = (cmd) =>
    cmd
      .replace(/\r\n/g, "\n")
      .split("\n")
      .filter(
        (line) =>
          !line.startsWith("export DEEPEP_") &&
          !line.startsWith("export SGLANG_DEEPEP_") &&
          !line.includes("--moe-a2a-backend deepep") &&
          !line.includes("--deepep-mode "),
      )
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      // Drop a dangling line continuation if the removed flag was last.
      .replace(/[ \t]*\\\n$/, "\n");

  const generateCommand = (values) => {
    const { modelVariant, hardware, eagleMtp, dpAttention, expertParallelism, deepep, reasoningParser, toolcall, deploymentShape } = values;
    if (hardware === "ascend-a5") {
      const cmd = deploymentShape === "pd" ? ascendA5PdCommand : ascendA5SingleCommand;
      let out = deepep === "enabled" ? cmd : withoutDeepEp(cmd);
      const parserFlags = [];
      if (reasoningParser === "enabled") parserFlags.push("--reasoning-parser mimo");
      if (toolcall === "enabled") parserFlags.push("--tool-call-parser mimo");
      if (parserFlags.length) {
        const suffix = parserFlags.map((flag) => ` \\\n    ${flag}`).join("");
        // PD recipes run prefill and decode as separate servers; both get the
        // parser flags (the router does not).
        out = deploymentShape === "pd"
          ? out.replace(/([ \t]*--disable-radix-cache)(\r?\n)/g, `$1${suffix}$2`)
          : out.replace(/\s*$/, "") + suffix;
      }
      return out;
    }
    const specKey = `${modelVariant}|${hardware}`;
    const spec = HW_VARIANT_SPEC[specKey];
    const { slug, tp, multinode, nnodes, blackwell, jax } = spec;
    const isPro = modelVariant === "pro";

    // ---------------- sgl-jax (TPU) branch ----------------
    if (jax) {
      // Recipe sources:
      //   v7x: tp=ep=32, dp=4, omits --attention-backend, mem-frac 0.95, swa 0.25
      //   v6e: tp=ep=64, dp=8, --attention-backend fa,    mem-frac 0.92, swa 0.15
      //
      // sgl-jax conventions:
      //   - `--tp-size` is always the total JAX device count; per-DP TP is
      //     derived automatically as tp/dp.
      //   - No separate attention-DP flag (SGLang's `--attn-dp-size`) —
      //     sgl-jax's `--dp-size` is DP attention by default
      //     (FFN layers auto-pick EP-split for MoE, attn-TP-split for dense).
      const isV7x = hardware === "tpu-v7x";
      const useEp = expertParallelism === "enabled";
      const useDpAttn = dpAttention === "enabled";
      const dpSize = isV7x ? 4 : 8;
      const flags = [];
      flags.push(`  --model-path ${slug}`);
      flags.push("  --trust-remote-code");
      flags.push(`  --tp-size ${tp}`);
      if (useEp) flags.push(`  --ep-size ${tp}`);
      if (useDpAttn) flags.push(`  --dp-size ${dpSize}`);
      flags.push("  --moe-backend fused");
      if (!isV7x) flags.push("  --attention-backend fa");
      flags.push("  --host 0.0.0.0");
      flags.push("  --port 30000");
      flags.push("  --page-size 256");
      flags.push("  --context-length 262144");
      flags.push("  --chunked-prefill-size 4096");
      flags.push("  --max-running-requests 512");
      if (isV7x) {
        flags.push("  --dtype bfloat16");
        flags.push("  --mem-fraction-static 0.95");
        flags.push("  --swa-full-tokens-ratio 0.25");
        flags.push("  --log-level info");
      } else {
        flags.push("  --max-seq-len 4096");
        flags.push("  --max-prefill-tokens 16384");
        flags.push("  --mem-fraction-static 0.92");
        flags.push("  --swa-full-tokens-ratio 0.15");
      }
      if (reasoningParser === "enabled") flags.push("  --reasoning-parser mimo");
      if (toolcall === "enabled") flags.push("  --tool-call-parser mimo");
      flags.push(`  --nnodes ${nnodes}`);
      flags.push("  --node-rank <node-rank>");
      flags.push("  --dist-init-addr <node0-ip>:20000");
      const cmd = `JAX_COMPILATION_CACHE_DIR=/tmp/jit_cache python -m sgl_jax.launch_server \\\n${flags.join(" \\\n")}`;
      return prependMultiNodeNote(cmd, nnodes);
    }

    // ---------------- CUDA (sglang serve) branch ----------------
    // Toggles. EAGLE MTP / EP / DeepEP / DP-attn are gated by hardware + variant
    // through computeConstraints; here we just read the (already-snapped) value.
    const useMtp = eagleMtp === "enabled";
    const useDeepep = !blackwell && deepep === "enabled";
    const useEp = isPro && !blackwell && expertParallelism === "enabled";
    const useDpAttn = dpAttention === "enabled";
    // dp size = required DP-attention degree from the spec (tp/factor), for both
    // variants. Only read when useDpAttn is on, which computeConstraints forces
    // exactly for the specs that carry dp>1 (Pro/Hopper tp=16 → 2, base tp=8 → 2).
    const dpSize = spec.dp;

    // ---- env (kept inline before `sglang serve`, matching the verified launch style) ----
    const envVars = [];
    if (isPro && blackwell && multinode) {
      envVars.push("NCCL_MNNVL_ENABLE=1", "NCCL_CUMEM_ENABLE=1");
    }
    if (useDeepep) envVars.push("SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256");

    // ---- flags ----
    const flags = [];
    flags.push("  --trust-remote-code");
    flags.push(`  --model-path ${slug}`);
    flags.push(`  --tp ${tp}`);

    if (useDpAttn) {
      flags.push(`  --attn-dp-size ${dpSize}`);
      if (!isPro) {
        flags.push("  --enable-dp-lm-head");
        flags.push("  --mm-enable-dp-encoder");
      }
    }

    if (useEp) flags.push(`  --ep ${tp}`);

    if (multinode) flags.push(...multiNodeFlags(nnodes));

    // MoE backend: Blackwell uses flashinfer_trtllm (both variants); Hopper
    // optionally uses DeepEP (toggle).
    if (blackwell) {
      flags.push("  --moe-runner-backend flashinfer_trtllm");
    } else if (useDeepep) {
      flags.push("  --moe-a2a-backend deepep");
      if (!isPro) flags.push("  --deepep-mode auto");
      flags.push("  --moe-dense-tp-size 1");
    }

    if (isPro) {
      if (blackwell) {
        flags.push("  --attention-backend fa4");
        flags.push("  --mem-fraction-static 0.8");
        flags.push("  --max-running-requests 128");
        flags.push("  --chunked-prefill-size 16384");
        if (hardware === "b200") flags.push("  --swa-full-tokens-ratio 0.1");
        flags.push(`  --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 64}'`);
      } else {
        flags.push("  --mem-fraction-static 0.7");
        flags.push("  --max-running-requests 128");
        flags.push("  --chunked-prefill-size 32768");
        flags.push("  --cuda-graph-max-bs-decode 64");
        flags.push("  --page-size 64");
        flags.push("  --swa-full-tokens-ratio 0.3");
        flags.push(`  --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 64}'`);
      }
    } else {
      if (blackwell) {
        // fa4 is required, not tuning: trtllm_mha rejects MiMoV2's 192/128 KV.
        flags.push("  --attention-backend fa4");
        flags.push("  --mm-attention-backend fa4");
      }
      flags.push("  --mem-fraction-static 0.65");
      flags.push("  --chunked-prefill-size 16384");
    }

    if (useMtp) {
      flags.push("  --speculative-algorithm EAGLE");
      flags.push("  --speculative-num-steps 3");
      flags.push("  --speculative-eagle-topk 1");
      flags.push("  --speculative-num-draft-tokens 4");
      flags.push("  --enable-multi-layer-eagle");
    }

    if (reasoningParser === "enabled") flags.push("  --reasoning-parser mimo");
    if (toolcall === "enabled") flags.push("  --tool-call-parser mimo");

    flags.push("  --host 0.0.0.0");
    flags.push("  --port 30000");

    const envInline = envVars.length ? envVars.join(" ") + " " : "";
    const base = `${envInline}sglang serve \\\n${flags.join(" \\\n")}`;
    return multinode ? prependMultiNodeNote(base, nnodes) : base;
  };

  // ---- styles ----

  const HW_CATALOG = {"b300":{"vendor":"blackwell","label":"B300","vram":"288GB"},"gb300":{"vendor":"blackwell","label":"GB300","vram":"288GB"},"b200":{"vendor":"blackwell","label":"B200","vram":"192GB"},"gb200":{"vendor":"blackwell","label":"GB200","vram":"192GB"},"b200_b300":{"vendor":"blackwell","label":"B200/B300","vram":"192-288GB"},"gb200_gb300":{"vendor":"blackwell","label":"GB200/GB300","vram":"192-288GB"},"rtx-spark":{"vendor":"blackwell","label":"RTX Spark","vram":"128GB"},"h200":{"vendor":"hopper","label":"H200","vram":"141GB"},"h100":{"vendor":"hopper","label":"H100","vram":"80GB"},"h20":{"vendor":"hopper","label":"H20-3e","vram":"141GB"},"hopper":{"vendor":"hopper","label":"Hopper","vram":"H100/H200"},"l40s":{"vendor":"ada","label":"L40S","vram":"48GB"},"a100":{"vendor":"ampere","label":"A100","vram":"80GB"},"mi300x":{"vendor":"amd","label":"MI300X","vram":"192GB"},"mi325x":{"vendor":"amd","label":"MI325X","vram":"256GB"},"mi350x":{"vendor":"amd","label":"MI350X","vram":"288GB"},"mi355x":{"vendor":"amd","label":"MI355X","vram":"288GB"},"a2":{"vendor":"npu","label":"Ascend A2","vram":"32GB"},"a3":{"vendor":"npu","label":"Ascend A3","vram":"64GB/die"},"ascend-a3":{"vendor":"npu","label":"Ascend A3","vram":"64GB/die"},"ascend_a3":{"vendor":"npu","label":"A3 Series","vram":"64GB/die"},"ascend-a5":{"vendor":"npu","label":"Ascend A5","vram":"128GB"},"arc_b":{"vendor":"intel","label":"BMG","vram":"GPU"},"xeon":{"vendor":"intel","label":"Xeon","vram":"CPU"},"tpu-v6e":{"vendor":"tpu","label":"TPU v6e","vram":"32GB"},"tpu-v7x":{"vendor":"tpu","label":"TPU v7x","vram":"192GB"}};
  const normalizeHwEntry = (item) => {
    const base = HW_CATALOG[item.id] || { vendor: "nvidia", label: item.label || item.id, vram: "" };
    const s = String(item.label || "").trim();
    const countNode = /^([A-Za-z0-9-]+)\s*[×x]\s*(\d+)\s*\(([^)]+)\)$/.exec(s);
    let label = base.label;
    let vram = base.vram;
    if (countNode) {
      label = countNode[1];
      vram = `×${countNode[2]}, ${countNode[3]}`;
    } else {
      const countOnly = /^([A-Za-z0-9-]+)\s*[×x]\s*(\d+)$/.exec(s);
      if (countOnly) {
        label = countOnly[1];
        vram = `×${countOnly[2]}`;
      } else if (s.includes("/")) {
        label = s;
        vram = item.id === "b200" ? "192GB" : (s === base.label ? base.vram : "");
      } else if (s === "A3 Series") {
        label = "A3 Series";
      }
    }
    return {
      id: item.id,
      vendor: base.vendor,
      label,
      vram,
      ...(item.description ? { description: item.description } : {}),
    };
  };
  const normalizeTitle = (title) =>
    typeof title === "string" ? title.replace(/^Speculative Decoding\b/, "Speculative").trim() : title;
  const toLegacy = (sel) => ({ ...sel, hardware: sel.hw });
  const fromLegacy = (vals) => {
    const { hardware, ...rest } = vals;
    return { ...rest, hw: hardware };
  };
  const mapOptionItem = (it) => {
    const outItem = {
      id: it.id,
      label: it.label,
      ...(it.subtitle ? { subtitle: it.subtitle } : {}),
      ...(it.description ? { description: it.description } : {}),
      ...(it.default ? { default: true } : {}),
      ...(it.required ? { required: true } : {}),
    };
    if (typeof it.disabledWhen === "function") {
      outItem.disabled = (sel) => Boolean(it.disabledWhen(toLegacy(sel)));
    } else if (it.xeonOnly) {
      outItem.disabled = (sel) => sel.hw !== "xeon";
      outItem.disableReason = it.disabledReason || "Available only on Xeon CPU";
    } else if (it.disabled) {
      outItem.disabled = true;
    }
    if (it.disabledReason && !outItem.disableReason) {
      outItem.disableReason = it.disabledReason;
    }
    return outItem;
  };

  const rawOptions = options;
  const initLegacy = typeof getInitialState === "function" ? getInitialState() : {};
  const hwOpt = rawOptions.hardware;
  const hwStaticItems = hwOpt
    ? (typeof hwOpt.getDynamicItems === "function" ? hwOpt.getDynamicItems(initLegacy) : (hwOpt.items || []))
    : [];
  const supportedHardware = hwStaticItems.map((it) => it.id);
  const hardware = hwStaticItems.map((it) => {
    const entry = normalizeHwEntry(it);
    if (hwOpt && typeof hwOpt.getDynamicItems === "function") {
      entry.disabled = (sel) => {
        const hit = hwOpt.getDynamicItems(toLegacy(sel)).find((x) => x.id === it.id);
        return hit ? Boolean(hit.disabled) : false;
      };
      entry.disableReason = (sel) => {
        const hit = hwOpt.getDynamicItems(toLegacy(sel)).find((x) => x.id === it.id);
        return (hit && hit.disabledReason) || "";
      };
    }
    return entry;
  });

  const matchDims = Object.entries(rawOptions)
    .filter(([key]) => key !== "hardware")
    .map(([key, opt]) => {
      const dim = {
        id: opt.name || key,
        title: typeof opt.getTitle === "function"
          ? (sel) => normalizeTitle(opt.getTitle(toLegacy(sel)))
          : normalizeTitle(opt.title),
      };
      if (opt.type === "checkbox") dim.kind = "multi";
      else if (opt.type === "text") {
        dim.kind = "text";
        dim.default = opt.default ?? "";
        if (opt.placeholder) dim.placeholder = opt.placeholder;
      }
      if (typeof opt.getValue === "function") {
        dim.getValue = (sel) => opt.getValue(toLegacy(sel));
      }
      if (typeof opt.condition === "function") {
        dim.showWhen = (sel) => Boolean(opt.condition(toLegacy(sel)));
      }
      dim.options = (sel) => {
        const vals = toLegacy(sel);
        const constraints = computeConstraints(vals.modelVariant, vals.hardware);
        return resolveItems(opt, constraints).map(mapOptionItem);
      };
      return dim;
    });

  const applyLegacyRadio = (optionName, value, prev) => ((prev) => {
      const next = { ...prev, [optionName]: value };
      // The A5 recipes are validated with DeepEP on; keep the toggle in sync
      // with the platform default when switching to/from A5.
      if (optionName === "hardware") {
        if (value === "ascend-a5") next.deepep = "enabled";
        else if (prev.hardware === "ascend-a5") next.deepep = "disabled";
      }
      return next;
    })(prev);

  return {
    modelName: "MiMo-V2.5",
    
    
    supportedHardware,
    hardware,
    runModes: ["python"],
    defaultSelection: fromLegacy(initLegacy),
    matchDims,
    cells: [],
    
    normalizeSelection: (next, dimId, nextVal, prev) => {
      const prevLegacy = toLegacy(prev || next);
      let vals = toLegacy(next);
      if (dimId) {
        const legacyDim = dimId === "hw" ? "hardware" : dimId;
        const spec = matchDims.find((d) => d.id === dimId);
        if (!spec || (spec.kind !== "multi" && spec.kind !== "text")) {
          vals = applyLegacyRadio(legacyDim, nextVal, prevLegacy);
        }
      }
      const constraints = computeConstraints(vals.modelVariant, vals.hardware);
      for (const [k, c] of Object.entries(constraints)) {
        if (vals[k] !== c.force) vals = { ...vals, [k]: c.force };
      }
      // Reset hidden-row picks that fell out of condition (e.g. kimi-k26 / kimi-k27-code).
      for (const [k, opt] of Object.entries(rawOptions)) {
        if (k === "hardware" || opt.type === "checkbox" || opt.type === "text") continue;
        if (typeof opt.condition === "function" && !opt.condition(vals)) {
          const items = typeof opt.getDynamicItems === "function" ? opt.getDynamicItems(vals) : (opt.items || []);
          const fallback = items.find((it) => it.default && !it.disabled) || items.find((it) => !it.disabled);
          if (fallback && vals[k] !== fallback.id) vals = { ...vals, [k]: fallback.id };
        }
      }
      return fromLegacy(vals);
    },
    resolveCommand: (sel) => generateCommand(toLegacy(sel)),
  };
})();
