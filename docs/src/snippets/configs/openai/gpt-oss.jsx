// Migrated from legacy gpt-oss-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config options
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'b200', label: 'B200', default: true },
        { id: 'b300', label: 'B300', default: false },
        { id: 'h200', label: 'H200', default: false },
        { id: 'h100', label: 'H100', default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'xeon', label: 'XEON', default: false },
        { id: 'arc_b', label: 'BMG', default: false }
      ]
    },
    modelsize: {
      name: 'modelsize',
      title: 'Model Size',
      items: [
        { id: '120b', label: '120B', subtitle: 'MoE', default: true },
        { id: '20b', label: '20B', subtitle: 'MoE', default: false }
      ]
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      items: [
        { id: 'mxfp4', label: 'MXFP4', default: true },
        { id: 'bf16', label: 'BF16', default: false }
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
    },
    speculative: {
      name: 'speculative',
      title: 'Speculative Decoding',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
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

  // Generate command
  const generateCommand = (values) => {
    const { hardware, modelsize, quantization, reasoningParser, toolcall, speculative } = values;

    // Model configurations
    const modelConfigs = {
      '120b': {
        baseName: '120b',
        h100: { tp: 8 },
        h200: { tp: 8 },
        b200: { tp: 8 },
        b300: { tp: 8 },
        mi300x: { tp: 8 },
        mi325x: { tp: 8 },
        mi355x: { tp: 8 },
        xeon: { tp: 3 }
      },
      '20b': {
        baseName: '20b',
        h100: { tp: 1 },
        h200: { tp: 1 },
        b200: { tp: 1 },
        b300: { tp: 1 },
        mi300x: { tp: 1 },
        mi325x: { tp: 1 },
        mi355x: { tp: 1 },
        xeon: { tp: 3 },
        arc_b: { tp: 2 }
      }
    };

    const config = modelConfigs[modelsize];
    if (!config) {
      return `# Error: Unknown model size: ${modelsize}`;
    }

    const hwConfig = config[hardware];
    if (!hwConfig) {
      return `# Error: Unknown hardware platform: ${hardware}`;
    }

    const quantSuffix = quantization === 'bf16' ? '-bf16' : '';
    const orgPrefix = quantization === 'bf16' ? 'lmsys' : 'openai';
    const modelName = `${orgPrefix}/gpt-oss-${config.baseName}${quantSuffix}`;

    let cmd = '';

    // MI30x GPUs with speculative decoding: Work In Progress
    if ((hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x') && speculative === 'enabled') {
      return '# MI30x GPUs Speculative Decoding: Work In Progress';
    }

    // MI300X/MI325X MXFP4: Work In Progress (only MI355X with gfx950 supports MXFP4)
    if ((hardware === 'mi300x' || hardware === 'mi325x') && quantization === 'mxfp4') {
      return '# MI300X/MI325X GPUs with MXFP4 quantization: Work In Progress';
    }

    // AMD MI30x requires SGLANG_USE_AITER=0 due to YaRN RoPE precision issues
    if (hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x') {
      cmd += 'SGLANG_USE_AITER=0 ';
    }

    if (speculative === 'enabled' && hardware !== 'xeon') {
      cmd += 'SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 ';
    }

    cmd += 'python -m sglang.launch_server \\\n';

    cmd += `  --model ${modelName}`;

    if (hardware === 'xeon') {
      cmd += ` \\
  --device cpu \\
  --disable-overlap-schedule`;
    } else if (hardware === 'arc_b') {
      cmd += ` \\\n  --device xpu \\\n  --attention-backend intel_xpu`;
    }

    if (hwConfig.tp > 1) {
      cmd += ` \\\n  --tp ${hwConfig.tp}`;
    }

    // Add reasoning parser if enabled
    if (reasoningParser === 'enabled') {
      cmd += ` \\\n  --reasoning-parser gpt-oss`;
    }

    // Add tool call parser if enabled
    if (toolcall === 'enabled') {
      cmd += ` \\\n  --tool-call-parser gpt-oss`;
    }

    if (hardware === 'b300') {
      cmd += ` \\\n  --attention-backend triton`;
      cmd += ` \\\n  --moe-runner-backend triton`;
      cmd += ` \\\n  --enforce-disable-flashinfer-allreduce-fusion`;
    }

    // Add speculative decoding if enabled (MI30x handled above)
    if (speculative === 'enabled') {
      if (hardware === 'xeon') {
        cmd += ` \\\n  --speculative-algorithm NGRAM`;
      } else {
        cmd += ` \\\n  --speculative-algorithm EAGLE3 \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4`;

        if (modelsize === '120b') {
          cmd += ` \\\n  --speculative-draft-model-path nvidia/gpt-oss-120b-Eagle3`;
        } else if (modelsize === '20b') {
          cmd += ` \\\n  --speculative-draft-model-path zhuyksir/EAGLE3-gpt-oss-20b-bf16`;
        }
      }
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
      if (optionName === 'hardware' && value === 'arc_b') {
        next.modelsize = '20b';
        next.quantization = 'bf16';
        next.speculative = 'disabled';
      }
      return next;
    })(prev);

  return {
    modelName: "GPT-OSS",
    
    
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
