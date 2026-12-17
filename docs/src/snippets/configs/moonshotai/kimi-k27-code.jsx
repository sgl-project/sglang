// Migrated from legacy kimi-k27-code-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Kimi-K2.7-Code reuses the Kimi-K2.6 architecture and deployment layout.
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h200', label: 'H200', default: true },
        { id: 'b300', label: 'B300', default: false },
        { id: 'gb300', label: 'GB300', default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi350x', label: 'MI350X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
      ],
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      getDynamicItems: (values) => {
        const isMXFP4 = ['mi350x', 'mi355x'].includes(values.hardware);
        return [
          { id: 'int4', label: 'INT4', subtitle: 'Base checkpoint', default: !isMXFP4 },
          { id: 'mxfp4', label: 'MXFP4', subtitle: 'AMD FP4', default: isMXFP4, disabled: !isMXFP4, disabledReason: !isMXFP4 ? 'MXFP4 only on AMD MI350X/MI355X' : '' },
        ];
      },
    },
    reasoning: {
      name: 'reasoning',
      title: 'Reasoning Parser',
      condition: (values) => values.quantization !== 'mxfp4',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled', label: 'Enabled', default: true },
      ],
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      condition: (values) => values.quantization !== 'mxfp4',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled', label: 'Enabled', default: true },
      ],
    },
    dpattention: {
      name: 'dpattention',
      title: 'DP Attention',
      condition: (values) => values.quantization !== 'mxfp4',
      items: [
        { id: 'disabled', label: 'Disabled', subtitle: 'Low Latency', default: true },
        { id: 'enabled', label: 'Enabled', subtitle: 'High Throughput', default: false },
      ],
    },
  };

  const modelConfigs = {
    h200: { tp: 8 },
    b300: { tp: 8 },
    gb300: { tp: 4 },
    mi300x: { tp: 4 },
    mi325x: { tp: 4 },
    mi350x: { tp: 4 },
    mi355x: { tp: 4 },
  };

  const resolveItems = (option, values) =>
    typeof option.getDynamicItems === 'function' ? option.getDynamicItems(values) : option.items || [];

  const getInitialState = () => {
    const initialState = {};
    for (const [key, option] of Object.entries(options)) {
      const items = resolveItems(option, initialState);
      const def = items.find((item) => item.default && !item.disabled) || items.find((item) => !item.disabled) || items[0];
      initialState[key] = def.id;
    }
    return initialState;
  };

  const generateCommand = (values) => {
    const { hardware, quantization, reasoning, toolcall, dpattention } = values;
    const isAMD = hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi350x' || hardware === 'mi355x';
    const isMXFP4 = quantization === 'mxfp4';
    const hwConfig = modelConfigs[hardware];
    const tpValue = hwConfig.tp;

    if (isMXFP4) {
      const mxfp4Env = [
        'SGLANG_USE_AITER=1',
        'HIP_FORCE_DEV_KERNARG=1',
        'SGLANG_EXPERT_PARALLEL_SIZE=1',
        'TORCH_BLAS_PREFER_HIPBLASLT=1',
        'TENSILE_STREAMK_DYNAMIC_GRID=6',
        'AITER_QUICK_REDUCE_QUANTIZATION=INT4',
        'AITER_USE_FLYDSL_MOE_SORTING=1',
        'AITER_AR_1STAGE_MAX_KB=512',
        'AITER_MXFP4_INTERMEDIATE=1',
        'ROCM_QUICK_REDUCE_QUANTIZATION=INT4',
      ].join(' \\\n');
      return (
        mxfp4Env + ' \\\n' +
        'sglang serve \\\n' +
        '  --model-path amd/Kimi-K2.7-Code-MXFP4 \\\n' +
        '  --tp 4 \\\n' +
        '  --trust-remote-code \\\n' +
        '  --attention-backend aiter \\\n' +
        '  --mem-fraction-static 0.90 \\\n' +
        '  --kv-cache-dtype fp8_e4m3 \\\n' +
        '  --disable-radix-cache \\\n' +
        '  --enable-aiter-allreduce-fusion \\\n' +
        '  --host 0.0.0.0 \\\n' +
        '  --port 30000'
      );
    }

    const modelName = 'moonshotai/Kimi-K2.7-Code';

    let cmd = '';

    if (isAMD) {
      cmd += 'SGLANG_USE_AITER=1 SGLANG_ROCM_FUSED_DECODE_MLA=0 \\\n';
    }

    cmd += 'sglang serve \\\n';
    cmd += `  --model-path ${modelName}`;
    cmd += ` \\\n  --tp ${tpValue}`;
    if (isAMD) {
      cmd += ' \\\n  --mem-fraction-static 0.8';
    }
    cmd += ' \\\n  --trust-remote-code';

    if (dpattention === 'enabled') {
      cmd += ` \\\n  --attn-dp-size ${tpValue}`;
    }

    if (reasoning === 'enabled') {
      cmd += ' \\\n  --reasoning-parser kimi_k2';
    }

    if (toolcall === 'enabled') {
      cmd += ' \\\n  --tool-call-parser kimi_k2';
    }

    const usesCutedslMla = hardware === 'b300' || hardware === 'gb300';

    if (usesCutedslMla) {
      cmd += ' \\\n  --attention-backend cutedsl_mla';
    }

    if (isAMD || usesCutedslMla) {
      cmd += ' \\\n  --kv-cache-dtype fp8_e4m3';
    }

    cmd += ' \\\n  --host 0.0.0.0 \\\n  --port 30000';
    return cmd;
  };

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

  

  return {
    modelName: "Kimi-K2.7-Code",
    
    
    supportedHardware,
    hardware,
    runModes: ["python"],
    defaultSelection: fromLegacy(initLegacy),
    matchDims,
    cells: [],
    
    normalizeSelection: (next, dimId, nextVal, prev) => {
      const prevLegacy = toLegacy(prev || next);
      let vals = toLegacy(next);
      
      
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
