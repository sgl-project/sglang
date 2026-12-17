// Migrated from legacy qwen3-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Model configurations
  const modelConfigs = {
    '235b': {
      baseName: '235B-A22B',
      hasThinkingVariants: true,
      h100: { tp: 8, ep: 0, bf16: true, fp8: true },
      h200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b300: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 4, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 4, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 4, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 6, ep: 0, bf16: true, fp8: true }
    },
    '30b': {
      baseName: '30B-A3B',
      hasThinkingVariants: true,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon:   { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b:  { tp: 4, ep: 0, bf16: true, fp8: false },
    },
    '32b': {
      baseName: '32B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon:   { tp: 6, ep: 0, bf16: true, fp8: true },
      arc_b:  { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '14b': {
      baseName: '14B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: false, fp8: true }
    },
    '8b': {
      baseName: '8B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true }
    },
    '4b': {
      baseName: '4B',
      hasThinkingVariants: true,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true }
    },
    '1.7b': {
      baseName: '1.7B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true }
    },
    '0.6b': {
      baseName: '0.6B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true }
    }
  };

  // Base options
  const baseOptions = {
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
      ]
    },
    modelsize: {
      name: 'modelsize',
      title: 'Model Size',
      items: [
        { id: '235b', label: '235B', subtitle: 'MoE', default: true },
        { id: '30b', label: '30B', subtitle: 'MoE', default: false },
        { id: '32b', label: '32B', subtitle: 'Dense', default: false },
        { id: '14b', label: '14B', subtitle: 'Dense', default: false },
        { id: '8b', label: '8B', subtitle: 'Dense', default: false },
        { id: '4b', label: '4B', subtitle: 'Dense', default: false },
        { id: '1.7b', label: '1.7B', subtitle: 'Dense', default: false },
        { id: '0.6b', label: '0.6B', subtitle: 'Dense', default: false }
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
    category: {
      name: 'category',
      title: 'Categories',
      items: [
        { id: 'base', label: 'Base', default: true },
        { id: 'instruct', label: 'Instruct', default: false },
        { id: 'thinking', label: 'Thinking', default: false }
      ]
    },
    reasoningParser: {
      name: 'reasoningParser',
      title: 'Reasoning Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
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

  // Get dynamic options based on current values
  const getDisplayOptions = (values) => {
    const options = { ...baseOptions };
    const currentModelConfig = modelConfigs[values.modelsize];

    if (values.hardware === 'arc_b') {
      const arcBConfig = currentModelConfig && currentModelConfig.arc_b;
      options.quantization = {
        ...baseOptions.quantization,
        items: baseOptions.quantization.items.map(item => ({
          ...item,
          disabled: !arcBConfig || !arcBConfig[item.id]
        }))
      };

      options.modelsize = {
        ...baseOptions.modelsize,
        items: baseOptions.modelsize.items.map(item => ({
          ...item,
          disabled: !modelConfigs[item.id].arc_b
        }))
      };
    }

    // If model doesn't have thinking variants, disable non-base category options
    if (values.hardware === 'arc_b' || (currentModelConfig && !currentModelConfig.hasThinkingVariants)) {
      options.category = {
        ...baseOptions.category,
        items: baseOptions.category.items.map(item => ({
          ...item,
          disabled: item.id !== 'base'
        }))
      };
    }

    // Only show reasoningParser when category is not 'instruct'
    if (values.category === 'instruct') {
      delete options.reasoningParser;
    }

    return options;
  };

  // Initialize state
  const getInitialState = () => {
    const initialState = {};
    Object.entries(baseOptions).forEach(([key, option]) => {
      const defaultItem = option.items.find(item => item.default);
      initialState[key] = defaultItem ? defaultItem.id : option.items[0].id;
    });
    return initialState;
  };

  // Generate command
  const generateCommand = (values) => {
    const { hardware, modelsize, quantization, category, reasoningParser, toolcall } = values;
    const isArcBNewModel = hardware === 'arc_b' && ['14b', '4b', '1.7b', '0.6b'].includes(modelsize);
    const effectiveQuantization = hardware === 'arc_b' && !isArcBNewModel ? 'bf16' : quantization;

    // Special error handling
    const commandKey = `${hardware}-${modelsize}-${effectiveQuantization}-${category}`;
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

    const quantSuffix = effectiveQuantization === 'fp8' ? '-FP8' : '';

    // Build model name based on model category
    let modelName;
    if (config.hasThinkingVariants) {
      if (category === 'base') {
        modelName = `Qwen/Qwen3-${config.baseName}${quantSuffix}`;
      } else {
        const thinkingSuffix = category === 'thinking' ? '-Thinking' : '-Instruct';
        const dateSuffix = '-2507';
        modelName = `Qwen/Qwen3-${config.baseName}${thinkingSuffix}${dateSuffix}${quantSuffix}`;
      }
    } else {
      modelName = `Qwen/Qwen3-${config.baseName}${quantSuffix}`;
    }

    let cmd = 'python -m sglang.launch_server \\\n';
    cmd += `  --model ${modelName}`;

    if (hardware === 'xeon') {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
    } else if (hardware === 'arc_b') {
      cmd += ` \\\n  --device xpu`;
    }

    if (hwConfig.tp > 1) {
      cmd += ` \\\n  --tp ${hwConfig.tp}`;
    }

    let ep = hwConfig.ep;
    if (effectiveQuantization === 'fp8' && hwConfig.tp === 8) {
      ep = 2;
    }

    if (ep > 0) {
      cmd += ` \\\n  --ep ${ep}`;
    }

    // Add reasoning parser
    if (reasoningParser === 'enabled' && category !== 'instruct') {
      cmd += ' \\\n  --reasoning-parser qwen3';
    }

    // Add tool call parser
    if (toolcall === 'enabled') {
      cmd += ' \\\n  --tool-call-parser qwen';
    }

    if (modelsize === '32b' && hardware === 'h200') {
      cmd += ' \\\n  --enable-mixed-chunk';
    }

    if (hardware === 'b300') {
      cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
    }

    if (hardware === 'arc_b') {
      cmd += ' \\\n  --attention-backend intel_xpu \\\n  --page-size 64';
      cmd += ' \\\n  --cuda-graph-backend-decode full \\\n  --cuda-graph-backend-prefill breakable';
    }

    return cmd;
  };

  // Get current display options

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

  const rawOptions = baseOptions;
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
      const newValues = { ...prev, [optionName]: value };

      if (optionName === 'hardware' && value === 'arc_b') {
        if (!modelConfigs[newValues.modelsize].arc_b) {
          newValues.modelsize = '32b';
        }
        const arcBConfig = modelConfigs[newValues.modelsize].arc_b;
        if (!arcBConfig[newValues.quantization]) {
          newValues.quantization = arcBConfig.bf16 ? 'bf16' : 'fp8';
        }
        newValues.category = 'base';
      }

      if (newValues.hardware === 'arc_b' && optionName === 'modelsize') {
        const arcBConfig = modelConfigs[value].arc_b;
        if (!arcBConfig[newValues.quantization]) {
          newValues.quantization = arcBConfig.bf16 ? 'bf16' : 'fp8';
        }
      }

      if (newValues.hardware === 'arc_b' && ['14b', '4b', '1.7b', '0.6b'].includes(newValues.modelsize)) {
        newValues.category = 'base';
      }

      // Auto-switch to 'base' category for models without thinking variants
      if (optionName === 'modelsize') {
        const modelConfig = modelConfigs[value];
        if (modelConfig && !modelConfig.hasThinkingVariants) {
          if (newValues.category !== 'base') {
            newValues.category = 'base';
          }
        }
      }

      // Reset reasoningParser when switching to 'instruct' category
      if (optionName === 'category' && value === 'instruct') {
        newValues.reasoningParser = 'disabled';
      }

      return newValues;
    })(prev);

  return {
    modelName: "Qwen3",
    pickerId: "gpu",
    syncHash: false,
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
