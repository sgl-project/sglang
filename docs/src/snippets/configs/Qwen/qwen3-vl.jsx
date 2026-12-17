// Migrated from legacy qwen3-vl-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config options
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'b200', label: 'B200', default: true },
        { id: 'b300', label: 'B300', default: false },
        { id: 'h100', label: 'H100', default: false },
        { id: 'h200', label: 'H200', default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'xeon', label: 'XEON', default: false },
        { id: 'arc_b', label: 'BMG', default: false },
        { id: 'ascend_a3', label: 'A3 Series', default: false }
      ]
    },
    modelsize: {
      name: 'modelsize',
      title: 'Model Size',
      items: [
        { id: '235b', label: '235B', subtitle: 'MoE', default: true },
        { id: '30b', label: '30B', subtitle: 'MoE', default: false },
        { id: '32b', label: '32B', subtitle: 'Dense', default: false },
        { id: '8b', label: '8B', subtitle: 'Dense', default: false },
        { id: '4b', label: '4B', subtitle: 'Dense', default: false },
        { id: '2b', label: '2B', subtitle: 'Dense', default: false }
      ]
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      items: [
        { id: 'bf16', label: 'BF16', default: true },
        { id: 'fp8', label: 'FP8', default: false }
      ]
    },
    thinking: {
      name: 'thinking',
      title: 'Thinking Capabilities',
      items: [
        { id: 'instruct', label: 'Instruct', default: true },
        { id: 'thinking', label: 'Thinking', default: false }
      ]
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ]
    }
  };

  // Model configurations
  const modelConfigs = {
    '235b': {
      baseName: '235B-A22B',
      isMOE: true,
      h100: { tp: 8, ep: 0, bf16: true, fp8: true },
      h200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b300: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 8, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 6, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 16, ep: 0, bf16: true, fp8: false }
    },
    '30b': {
      baseName: '30B-A3B',
      isMOE: true,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '32b': {
      baseName: '32B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 6, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '8b': {
      baseName: '8B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '4b': {
      baseName: '4B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '2b': {
      baseName: '2B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: false },
      ascend_a3: { tp: 2, ep: 0, bf16: true, fp8: false }
    }
  };

  // Per-hardware capability tables: the model sizes, quantizations and thinking
  // editions a restricted platform supports. Hardware absent here accepts every option.
  const hardwareModels = {
    arc_b: {
      '8b': { bf16: true, fp8: true, thinking: ['thinking'] },
      '4b': { bf16: true, fp8: true, thinking: ['instruct', 'thinking'] },
      '2b': { bf16: true, fp8: false, thinking: ['thinking'] }
    },
    ascend_a3: {
      '235b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '30b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '32b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '8b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '4b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '2b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] }
    }
  };

  // Model size a restricted platform falls back to when the current one is unsupported.
  const hardwareFallbackModel = { arc_b: '4b' };

  const getDisplayOptions = (values) => {
    const displayOptions = { ...options };
    const supported = hardwareModels[values.hardware];
    if (supported) {
      const selectedModel = supported[values.modelsize];
      displayOptions.modelsize = {
        ...options.modelsize,
        items: options.modelsize.items.map(item => ({
          ...item,
          disabled: !supported[item.id]
        }))
      };
      displayOptions.quantization = {
        ...options.quantization,
        items: options.quantization.items.map(item => ({
          ...item,
          disabled: !selectedModel || !selectedModel[item.id]
        }))
      };
      displayOptions.thinking = {
        ...options.thinking,
        items: options.thinking.items.map(item => ({
          ...item,
          disabled: !selectedModel || !selectedModel.thinking.includes(item.id)
        }))
      };
    }
    return displayOptions;
  };

  // Initialize state
  const getInitialState = () => {
    const initialState = {};
    Object.entries(options).forEach(([key, option]) => {
      const defaultItem = option.items.find(item => item.default);
      initialState[key] = defaultItem ? defaultItem.id : option.items[0].id;
    });
    return initialState;
  };

  // Generate command
  const generateCommand = (values) => {
    const { hardware, modelsize, quantization, thinking, toolcall } = values;
    const commandKey = `${hardware}-${modelsize}-${quantization}-${thinking}`;
    const isXeon = hardware === 'xeon';

    // Special error handling
    if (commandKey === 'h100-235b-bf16-instruct' || commandKey === 'h100-235b-bf16-thinking') {
      return '# Error: Model is too large, cannot fit into 8*H100\n# Please use H200 (141GB) or select FP8 quantization';
    }

    const config = modelConfigs[modelsize];
    if (!config) {
      return `# Error: Unknown model size: ${modelsize}`;
    }

    const hwConfig = config[hardware];
    if (!hwConfig) {
      return `# Error: Unknown hardware platform: ${hardware}`;
    }

    const quantSuffix = quantization === 'fp8' ? '-FP8' : '';
    const thinkingSuffix = thinking === 'thinking' ? '-Thinking' : '-Instruct';
    const modelName = `Qwen/Qwen3-VL-${config.baseName}${thinkingSuffix}${quantSuffix}`;
    const isArcB = hardware === 'arc_b';
    const isAscendA3 = hardware === 'ascend_a3';

    let cmd = 'python -m sglang.launch_server \\\n';
    cmd += `  --model ${modelName}`;

    // The A3 Series runs BF16 weights only; see the Ascend NPU section of the Cookbook.
    if (isAscendA3) {
      cmd = 'source /usr/local/Ascend/ascend-toolkit/set_env.sh\n'
        + 'source /usr/local/Ascend/nnal/atb/set_env.sh\n\n'
        + cmd;
      cmd += ' \\\n  --device npu';
      cmd += ' \\\n  --attention-backend ascend';
      cmd += ' \\\n  --mm-attention-backend ascend_attn';
      cmd += ' \\\n  --enable-multimodal';
      cmd += ' \\\n  --trust-remote-code';
      cmd += ' \\\n  --dtype bfloat16';
      cmd += ` \\\n  --tp-size ${hwConfig.tp}`;
      cmd += ' \\\n  --mem-fraction-static 0.8';
      cmd += ' \\\n  --disable-radix-cache';
      cmd += ' \\\n  --chunked-prefill-size -1';
      if (thinking === 'thinking') {
        cmd += ' \\\n  --reasoning-parser qwen3-thinking';
      }
      if (toolcall === 'enabled') {
        cmd += ' \\\n  --tool-call-parser qwen';
      }
      return cmd;
    }

    if (isXeon) {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
    } else if (isArcB) {
      cmd += ` \\\n  --device xpu \\\n  --attention-backend intel_xpu`;
    }

    if (hwConfig.tp > 1) {
      cmd += ` \\\n  --tp ${hwConfig.tp}`;
    }

    let ep = hwConfig.ep;
    if (quantization === 'fp8' && hwConfig.tp === 8) {
      ep = 2;
    }

    if (ep > 0) {
      cmd += ` \\\n  --ep ${ep}`;
    }

    if (!isXeon && (hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x')) {
      if (modelsize === '32b' && quantization === 'bf16') {
        cmd += ` \\\n  --context-length 65536`;
      }
    }

    if (thinking === 'thinking' && !isArcB) {
      cmd += ' \\\n  --reasoning-parser qwen3';
    }

    if (toolcall === 'enabled') {
      cmd += ' \\\n  --tool-call-parser qwen';
    }

    if (isArcB && modelsize === '8b' && quantization === 'bf16') {
      cmd += ' \\\n  --mem-fraction-static 0.8';
    }

    if (hardware === 'b300') {
      const attentionBackend =
        modelsize === '4b' && quantization === 'bf16' && thinking === 'instruct'
          ? 'trtllm_mha'
          : 'flashinfer';
      cmd += ` \\\n  --attention-backend ${attentionBackend}`;
      cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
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
      dim.showWhen = (sel) => Boolean(getDisplayOptions(toLegacy(sel))[key]);
      dim.options = (sel) => {
        const dOpt = getDisplayOptions(toLegacy(sel))[key];
        return ((dOpt && dOpt.items) || []).map(mapOptionItem);
      };
      return dim;
    });

  const applyLegacyRadio = (optionName, value, prev) => (prev => {
      const supported = hardwareModels[prev.hardware];
      if (supported) {
        if (optionName === 'modelsize' && !supported[value]) return prev;
        if (optionName === 'quantization' && !supported[prev.modelsize][value]) return prev;
        if (optionName === 'thinking' && !supported[prev.modelsize].thinking.includes(value)) return prev;
      }

      const next = { ...prev, [optionName]: value };
      const nextSupported = hardwareModels[next.hardware];
      if (nextSupported) {
        if (!nextSupported[next.modelsize]) {
          next.modelsize = hardwareFallbackModel[next.hardware] || Object.keys(nextSupported)[0];
        }
        const supportedModel = nextSupported[next.modelsize];
        if (!supportedModel[next.quantization]) next.quantization = supportedModel.bf16 ? 'bf16' : 'fp8';
        if (!supportedModel.thinking.includes(next.thinking)) next.thinking = supportedModel.thinking[0];
      }
      return next;
    })(prev);

  return {
    modelName: "Qwen3-VL",
    
    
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
