// Migrated from legacy mimo-v2-flash-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config mirrors sgl-cookbook src/components/autoregressive/MiMoConfigGenerator/index.js.
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h200', label: 'H200', default: true },
        { id: 'h100', label: 'H100', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'ascend-a3', label: 'A3', default: false },
        { id: 'xeon', label: 'XEON', default: false }
      ]
    },
    modelname: {
      name: 'modelname',
      title: 'Model Name',
      items: [
        { id: 'mimo-v2-flash', label: 'MiMo-V2-Flash', default: true }
      ]
    },
    strategy: {
      name: 'strategy',
      title: 'Deployment Strategy',
      type: 'checkbox',
      items: [
        { id: 'tp', label: 'TP 8 (Required)', default: true, disabled: true },
        { id: 'dp', label: 'DP Attention (DP 2)', default: true, disabledWhen: (v) => v.hardware === 'xeon' },
        { id: 'mtp', label: 'Multi-token Prediction (MTP)', default: true, disabledWhen: (v) => v.hardware === 'xeon' },
        { id: 'optimization', label: 'Performance Optimizations', default: true, disabledWhen: (v) => v.hardware === 'xeon' }
      ]
    },
    topology: {
      name: 'topology',
      title: 'Topology',
      type: 'checkbox',
      items: [
        { id: 'pd', label: 'PD Disaggregation', subtitle: '1 prefill + 1 decode + router', default: true, disabled: true }
      ]
    },
    reasoning: {
      name: 'reasoning',
      title: 'Reasoning & Tools',
      type: 'checkbox',
      items: [
        { id: 'reasoning', label: 'Reasoning Parser (Qwen3)', default: true },
        { id: 'toolcall', label: 'Tool Call Parser', default: true }
      ]
    }
  };

  // Initialize state
  const getInitialState = () => {
    const initialState = {};
    Object.entries(options).forEach(([key, option]) => {
      if (option.type === 'checkbox') {
        initialState[key] = option.items.filter(item => item.default).map(item => item.id);
      } else {
        const defaultItem = option.items.find(item => item.default);
        initialState[key] = defaultItem ? defaultItem.id : option.items[0].id;
      }
    });
    return initialState;
  };

  // Ascend A3: validated 2-node PD-disaggregated deployment (1 prefill + 1 decode + router).
  // Mirrors the official Ascend best practice for MiMo-V2-Flash W8A8 on A3.
  const generateAscendA3Command = (strategyArray) => {
    const usesDp = strategyArray.includes('dp');
    const usesMtp = strategyArray.includes('mtp');

    const prefillCommand = [
      'sglang serve',
      '    --model-path ${MODEL_PATH}',
      '    --disaggregation-mode prefill',
      '    --host <prefill-ip>',
      '    --port 30000',
      '    --disaggregation-bootstrap-port 8998',
      '    --node-rank 0',
      '    --attention-backend ascend',
      '    --device npu',
      '    --tp-size 8',
      '    --nnodes 1',
      '    --chunked-prefill-size 8192',
      '    --trust-remote-code',
      '    --max-running-requests 64',
      '    --mem-fraction-static 0.8',
      '    --swa-full-tokens-ratio 0.3',
      '    --disaggregation-transfer-backend ascend',
      '    --disable-radix-cache',
      '    --disable-cuda-graph',
      ...(usesDp ? ['    --dp-size 2'] : []),
    ].join(' \\\n');

    const decodeCommand = [
      'sglang serve',
      '    --model-path ${MODEL_PATH}',
      '    --disaggregation-mode decode',
      '    --host <decode-ip>',
      '    --port 30000',
      '    --attention-backend ascend',
      '    --device npu',
      '    --tp-size 16',
      '    --nnodes 1',
      '    --trust-remote-code',
      '    --max-running-requests 64',
      '    --mem-fraction-static 0.8',
      '    --swa-full-tokens-ratio 0.3',
      '    --cuda-graph-bs-decode 1 2 4 8 12 16 20 24 28 32',
      '    --disaggregation-transfer-backend ascend',
      '    --disable-radix-cache',
      ...(usesDp ? ['    --enable-dp-attention --dp-size 2', '    --enable-dp-lm-head'] : []),
      '    --moe-a2a-backend deepep',
      '    --deepep-mode low_latency',
      ...(usesMtp ? [
        '    --speculative-algorithm EAGLE',
        '    --speculative-num-steps 3',
        '    --speculative-eagle-topk 1',
        '    --speculative-num-draft-tokens 4',
        '    --enable-multi-layer-eagle',
      ] : []),
    ].join(' \\\n');

    const routerCommand = [
      'sgl-router',
      '    --model-id ${MODEL_PATH}',
      '    --no-tokenizer',
      '    --worker-urls http://<prefill-ip>:30000 http://<decode-ip>:30000',
      '    --host 0.0.0.0',
      '    --port 6688',
    ].join(' \\\n');

    const lines = [
      '# ============================================================',
      '# Ascend A3 PD disaggregation: 1 prefill node + 1 decode node.',
      '# Replace <prefill-ip>, <decode-ip>, <nic> and MODEL_PATH first.',
      '# ============================================================',
      '',
      '# ---- Run on BOTH nodes: system tuning + environment ----',
      'echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor',
      'sysctl -w vm.swappiness=0',
      'sysctl -w kernel.numa_balancing=0',
      'sysctl -w kernel.sched_migration_cost_ns=50000',
      '',
      'source /usr/local/Ascend/ascend-toolkit/set_env.sh',
      'source /usr/local/Ascend/nnal/atb/set_env.sh',
      '',
      'export ASCEND_USE_FIA=1',
      'export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=3584',
      'export DEEPEP_NORMAL_LONG_SEQ_ROUND=32',
      'export DEEP_NORMAL_MODE_USE_INT8_QUANT=1',
      'export HCCL_CONNECT_TIMEOUT=1800',
      'export HCCL_OP_EXPANSION_MODE=AIV',
      'export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True',
      'export SGLANG_DEEPEP_BF16_DISPATCH=0',
      'export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600',
      'export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600',
      'export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0',
      'export SGLANG_SET_CPU_AFFINITY=1',
      'export STREAMS_PER_DEVICE=32',
      'export GLOO_SOCKET_IFNAME=<nic>',
      'export HCCL_SOCKET_IFNAME=<nic>',
      '# KV transfer store runs on the prefill node; the decode node must reach it',
      'export ASCEND_MF_STORE_URL=tcp://<prefill-ip>:24670',
      'MODEL_PATH=/path/to/MiMo-V2-Flash-W8A8',
      '',
      '# ---- Prefill node (A3, TP8 / DP2) ----',
      'export DEEPEP_HCCL_BUFFSIZE=1024',
      'export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32',
      'export SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1',
      prefillCommand,
      '',
      '# ---- Decode node (A3, TP16) ----',
      'export DEEPEP_HCCL_BUFFSIZE=800',
      'export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128',
      decodeCommand,
      '',
      '# ---- Router (any host that can reach both nodes) ----',
      routerCommand,
    ];
    return lines.join('\n');
  };

  // Generate command — mirrors sgl-cookbook's config.generateCommand(values) exactly
  const generateCommand = (values) => {
    const { hardware, strategy, reasoning } = values;
    const isMI355X = hardware === 'mi355x';
    const isAscendA3 = hardware === 'ascend-a3';
    const isXeon = hardware === 'xeon';

    const modelPath = 'XiaomiMiMo/MiMo-V2-Flash';
    const strategyArray = Array.isArray(strategy) ? strategy : [];
    const reasoningArray = Array.isArray(reasoning) ? reasoning : [];

    if (isAscendA3) {
      return generateAscendA3Command(strategyArray);
    }

    if (isMI355X && strategyArray.includes('mtp')) {
      return '# MI355X Speculative Decoding (EAGLE): Work In Progress\n'
        + '# Uncheck "Multi-token Prediction (MTP)" to view the validated non-speculative MI355X command.';
    }

    const commandPrefix = isMI355X
      ? 'PYTHONPATH=/sgl-workspace/aiter SGLANG_USE_AITER=0 USE_ROCM_AITER_ROPE_BACKEND=0 '
      : '';
    const tpSize = isMI355X || isXeon ? 4 : 8;

    let cmd = `${commandPrefix}sglang serve \\\n`;
    cmd += `  --model-path ${modelPath} \\\n`;
    cmd += `  --trust-remote-code \\\n`;
    if (isXeon) {
      cmd += `  --device cpu \\\n  --disable-overlap-schedule \\\n`;
    }
    cmd += `  --tp-size ${tpSize}`;

    // DP settings
    if (!isMI355X && !isXeon && strategyArray.includes('dp')) {
      cmd += ` \\\n  --attn-dp-size 2`;
    }

    // Performance Optimizations
    if (!isXeon && strategyArray.includes('optimization')) {
      cmd += ` \\\n  --mem-fraction-static 0.75 \\\n  --max-running-requests 128 \\\n  --chunked-prefill-size 16384 \\\n  --model-loader-extra-config '{"enable_multithread_load": "true","num_threads": 64}'`;
      cmd += isMI355X
        ? ` \\\n  --attention-backend triton \\\n  --prefill-attention-backend triton \\\n  --decode-attention-backend triton \\\n  --disable-custom-all-reduce`
        : ` \\\n  --attention-backend fa3`;
    }

    // MTP/Speculative settings
    if (!isMI355X && !isXeon && strategyArray.includes('mtp')) {
      cmd += ` \\\n  --speculative-algorithm EAGLE \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4 \\\n  --enable-multi-layer-eagle`;
    }

    // Reasoning Parser
    if (reasoningArray.includes('reasoning')) {
      cmd += ` \\\n  --reasoning-parser qwen3`;
    }

    // Tool Call Parser
    if (reasoningArray.includes('toolcall')) {
      cmd += ` \\\n  --tool-call-parser mimo`;
    }

    return cmd;
  };

  // Styles - with dark mode support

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
      if (typeof opt.getDynamicItems === "function") {
        dim.options = (sel) => (opt.getDynamicItems(toLegacy(sel)) || []).map(mapOptionItem);
      } else if (opt.type !== "text") {
        dim.options = (opt.items || []).map(mapOptionItem);
      }
      return dim;
    });

  const applyLegacyRadio = (optionName, value, prev) => (prev => {
      const next = { ...prev, [optionName]: value };
      if (optionName === 'hardware') {
        // The A3 recipe is a fixed multi-node PD command; the strategy row is locked to it,
        // and reasoning/tool-call parsers don't apply.
        if (value === 'ascend-a3') {
          next.strategy = options.strategy.items.filter(item => item.default).map(item => item.id);
          next.reasoning = [];
        } else {
          if (value === 'xeon') {
            next.strategy = ['tp'];
          } else if (prev.hardware === 'xeon') {
            next.strategy = options.strategy.items.filter(item => item.default).map(item => item.id);
          }
          if ((prev.reasoning || []).length === 0) {
            next.reasoning = options.reasoning.items.filter(item => item.default).map(item => item.id);
          }
        }
      }
      return next;
    })(prev);

  return {
    modelName: "MiMo-V2-Flash",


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
