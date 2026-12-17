// Migrated from legacy llama31-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config options
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h100', label: 'H100', default: true },
        { id: 'h200', label: 'H200', default: false },
        { id: 'b200', label: 'B200', default: false },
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
        { id: '8b', label: '8B', default: false },
        { id: '70b', label: '70B', default: true },
        { id: '405b', label: '405B', default: false }
      ]
    },
    category: {
      name: 'category',
      title: 'Category',
      items: [
        { id: 'base', label: 'Base', default: false },
        { id: 'instruct', label: 'Instruct', default: true }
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
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ]
    },
    optimization: {
      name: 'optimization',
      title: 'Optimization Mode',
      items: [
        { id: 'basic', label: 'Basic', default: true },
        { id: 'throughput', label: 'Throughput Optimized', default: false },
        { id: 'latency', label: 'Latency Optimized', default: false }
      ]
    }
  };

  const normalizeSelection = (selection) => {
    const next = { ...selection };
    if (next.hardware === 'xeon' || next.hardware === 'arc_b') {
      next.quantization = 'bf16';
      next.optimization = 'basic';
    }
    if (next.hardware === 'arc_b' && next.modelsize === '405b') {
      next.modelsize = '70b';
    }
    return next;
  };

  const getDisplayOptions = (values) => {
    const isArcB = values.hardware === 'arc_b';
    const displayOptions = {
      ...options,
      modelsize: {
        ...options.modelsize,
        items: options.modelsize.items.map(item => ({
          ...item,
          disabled: isArcB && item.id === '405b'
        }))
      },
      category: {
        ...options.category,
        items: options.category.items.map(item => ({
          ...item,
          disabled: false
        }))
      },
      quantization: {
        ...options.quantization,
        items: options.quantization.items.map(item => ({
          ...item,
          disabled: (values.hardware === 'xeon' || isArcB) && item.id === 'fp8'
        }))
      },
      optimization: {
        ...options.optimization,
        items: options.optimization.items.map(item => ({
          ...item,
          disabled: (values.hardware === 'xeon' || isArcB) && item.id !== 'basic'
        }))
      }
    };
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
    const { hardware, optimization, modelsize, category, toolcall, quantization } = normalizeSelection(values);

    const isAMD = hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x';

    const isXeon = hardware === 'xeon';
    const effectiveModelSize = modelsize;

    // Model size mapping
    const sizeMap = {
      '8b': '8B',
      '70b': '70B',
      '405b': '405B'
    };
    const sizeToken = sizeMap[effectiveModelSize] || '70B';
    const categorySuffix = category === 'instruct' ? '-Instruct' : '';

    // Determine model path
    let modelPath;
    if (quantization === 'fp8' && category === 'instruct' && !isXeon) {
      if (effectiveModelSize === '405b') {
        // Meta official FP8 for 405B
        modelPath = `meta-llama/Llama-3.1-${sizeToken}${categorySuffix}-FP8`;
      } else if (isAMD) {
        // AMD FP8-KV variants for 70B/8B on AMD GPUs
        modelPath = `amd/Llama-3.1-${sizeToken}${categorySuffix}-FP8-KV`;
      } else {
        modelPath = `meta-llama/Llama-3.1-${sizeToken}${categorySuffix}`;
      }
    } else {
      modelPath = `meta-llama/Llama-3.1-${sizeToken}${categorySuffix}`;
    }

    // Determine TP size
    let tpSize;
    if (isAMD) {
      // AMD GPU TP configuration
      const amdTpConfig = {
        'mi300x': {
          '405b': { bf16: 8, fp8: 4 },
          '70b': { bf16: 1, fp8: 1 },
          '8b': { bf16: 1, fp8: 1 }
        },
        'mi325x': {
          '405b': { bf16: 8, fp8: 4 },
          '70b': { bf16: 1, fp8: 1 },
          '8b': { bf16: 1, fp8: 1 }
        },
        'mi355x': {
          '405b': { bf16: 4, fp8: 2 },
          '70b': { bf16: 1, fp8: 1 },
          '8b': { bf16: 1, fp8: 1 }
        }
      };
      tpSize = quantization === 'fp8'
        ? amdTpConfig[hardware][effectiveModelSize].fp8
        : amdTpConfig[hardware][effectiveModelSize].bf16;
    } else if (isXeon) {
      // Intel Xeon CPU TP configuration
      tpSize = effectiveModelSize === '8b' ? 3 : 6;
    } else if (hardware === 'arc_b') {
      tpSize = effectiveModelSize === '70b' ? 8 : 1;
    } else {
      // NVIDIA GPU TP configuration
      if (effectiveModelSize === '405b') {
        tpSize = 8;
      } else if (effectiveModelSize === '70b' && (hardware === 'h100' || hardware === 'h200')) {
        tpSize = 2;
      }
    }

    // Build command args
    const args = [];
    args.push(`--model-path ${modelPath}`);

    if (isXeon) {
      args.push(`--device cpu`);
      args.push(`--disable-overlap-schedule`);
    } else if (hardware === 'arc_b') {
      args.push(`--device xpu`);
      args.push(`--attention-backend intel_xpu`);
    }

    if (tpSize) {
      args.push(`--tp ${tpSize}`);
    }

    if (hardware === 'arc_b' && effectiveModelSize === '70b' && quantization === 'bf16') {
      args.push(`--mem-fraction-static 0.85`);
    }

    // Add quantization flag only if not using FP8 variant model
    if (quantization === 'fp8' && category !== 'instruct' && !isXeon) {
      args.push(`--quantization fp8`);
    }

    // NVIDIA-specific optimizations
    if (!isAMD && !isXeon && hardware !== 'arc_b') {
      if (optimization === 'throughput') {
        args.push(`--mem-fraction-static 0.85`);
      } else if (optimization === 'latency') {
        args.push(`--speculative-algorithm EAGLE3`);
        args.push(`--speculative-num-steps 3`);
        args.push(`--speculative-eagle-topk 1`);
        args.push(`--speculative-num-draft-tokens 4`);
        if (effectiveModelSize === '8b' && category === 'instruct') {
          args.push(`--speculative-draft-model-path yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`);
        } else {
          args.push(`--speculative-draft-model-path \${EAGLE3_MODEL_PATH}`);
        }
        args.push(`--disable-shared-experts-fusion`);
        args.push(`--max-running-requests 64`);
        args.push(`--mem-fraction-static 0.85`);
        args.push(`--kv-cache-dtype fp8_e4m3`);
        args.push(`--context-length 32768`);
      }
    }

    if (toolcall === 'enabled') {
      args.push(`--tool-call-parser llama3`);
    }

    let cmd = 'sglang serve \\\n';
    cmd += `  ${args.join(' \\\n  ')}`;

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

  const applyLegacyRadio = (optionName, value, prev) => (prev => normalizeSelection({ ...prev, [optionName]: value }))(prev);

  return {
    modelName: "Llama-3.1",
    
    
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
