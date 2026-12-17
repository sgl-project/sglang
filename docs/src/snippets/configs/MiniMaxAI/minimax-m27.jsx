// Migrated from legacy minimax-m27-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config options. `getDynamicItems(values)` is evaluated at render time so that
  // e.g. the 2-GPU option is only enabled on AMD or GB300 hardware.
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h200',   label: 'H200',   default: true  },
        { id: 'b200',   label: 'B200',   default: false },
        { id: 'b300',   label: 'B300',   default: false },
        { id: 'gb300',  label: 'GB300',  default: false },
        { id: 'a100',   label: 'A100',   default: false },
        { id: 'h100',   label: 'H100',   default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'xeon',  label: 'XEON',  default: false }
      ]
    },
    gpuCount: {
      name: 'gpuCount',
      title: 'GPU Count',
      getDynamicItems: (values) => {
        const hw = values.hardware;
        const isAMD = hw === 'mi300x' || hw === 'mi325x' || hw === 'mi355x';
        const isB300 = hw === 'b300';
        const isGB300 = hw === 'gb300';
        const isXeon = hw === 'xeon';
        if (isXeon) {
          return [
            { id: 'tp6', label: 'TP=6', default: true, disabled: true }
          ];
        }
        const canUse2GPU = isAMD || isGB300;
        return [
          { id: '2gpu', label: '2', default: canUse2GPU,  disabled: !canUse2GPU },
          { id: '4gpu', label: '4', default: !canUse2GPU || isB300, disabled: false },
          { id: '8gpu', label: '8', default: false,       disabled: isGB300 || isB300 }
        ];
      }
    },
    precision: {
      name: 'precision',
      title: 'Precision',
      getDynamicItems: (values) => {
        const hw = values.hardware;
        const isBlackwell = hw === 'b200' || hw === 'b300' || hw === 'gb300';
        return [
          { id: 'fp8', label: 'FP8', default: true,  disabled: false },
          { id: 'fp4', label: 'FP4', default: false, disabled: !isBlackwell,
            disabledReason: 'NVFP4 requires Blackwell (B200/B300/GB300)' }
        ];
      }
    },
    thinking: {
      name: 'thinking',
      title: 'Thinking Capabilities',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    }
  };

  // Helper: resolve an option's items (static or dynamic) given current values
  const resolveItems = (option, values) => {
    if (typeof option.getDynamicItems === 'function') {
      return option.getDynamicItems(values);
    }
    return option.items;
  };

  const getInitialState = () => {
    const initialState = {};
    // Resolve hardware first so gpuCount's dynamic items can see it
    for (const [key, option] of Object.entries(options)) {
      const items = resolveItems(option, initialState);
      const defaultItem = items.find(i => i.default && !i.disabled) || items.find(i => !i.disabled) || items[0];
      initialState[key] = defaultItem.id;
    }
    return initialState;
  };

  // When hardware changes, re-evaluate gpuCount so disabled/default shifts apply

  // Generate command mirrors sgl-cookbook src/components/autoregressive/MiniMaxM27ConfigGenerator/index.js
  const generateCommand = (values) => {
    const { hardware, gpuCount, precision, thinking, toolcall } = values;

    const isAMD = hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x';
    const isB300 = hardware === 'b300';
    const isGB300 = hardware === 'gb300';
    const isXeon = hardware === 'xeon';
    const canUse2GPU = isAMD || isGB300;

    if (gpuCount === '2gpu' && !canUse2GPU) {
      return '# Please select compatible hardware\n# 2-GPU requires AMD MI300X/MI325X/MI355X or GB300';
    }

    const isBlackwell = hardware === 'b200' || hardware === 'b300' || hardware === 'gb300';
    const isFp4 = precision === 'fp4';

    if (isFp4 && !isBlackwell) {
      return '# NVFP4 requires Blackwell hardware (B200, B300, or GB300)';
    }

    const modelName = isFp4 ? 'nvidia/MiniMax-M2.7-NVFP4' : 'MiniMaxAI/MiniMax-M2.7';

    const useAllreduceFusion = hardware === 'h200' || hardware === 'b200' || hardware === 'gb300';

    let cmd = '';
    if (useAllreduceFusion) {
      cmd += 'SGLANG_USE_FUSED_PARALLEL_QKNORM=1 \\\n';
    }
    cmd += 'sglang serve \\\n';
    cmd += `  --model-path ${modelName}`;

    if (isXeon) {
      cmd += ' \\\n  --device cpu';
      cmd += ' \\\n  --disable-overlap-schedule';
      cmd += ' \\\n  --tp 6';
    } else if (gpuCount === '8gpu') {
      cmd += ' \\\n  --tp 8';
      cmd += ' \\\n  --ep 8';
    } else if (gpuCount === '4gpu') {
      cmd += ' \\\n  --tp 4';
      if (isAMD) cmd += ' \\\n  --ep 4';
    } else if (gpuCount === '2gpu') {
      cmd += ' \\\n  --tp 2';
      if (isAMD) cmd += ' \\\n  --ep 2';
    }

    if (toolcall === 'enabled') cmd += ' \\\n  --tool-call-parser minimax-m2';
    if (thinking === 'enabled') cmd += ' \\\n  --reasoning-parser minimax-append-think';

    cmd += ' \\\n  --trust-remote-code';
    if (!isXeon) {
      cmd += ' \\\n  --mem-fraction-static 0.85';
    }

    if (!isXeon && isAMD) {
      cmd += ' \\\n  --kv-cache-dtype fp8_e4m3';
      cmd += ' \\\n  --attention-backend triton';
    }
    if (isB300) {
      cmd += ' \\\n  --attention-backend flashinfer';
    }

    if (isBlackwell) {
      cmd += ' \\\n  --moe-runner-backend flashinfer_trtllm_routed';
      if (!isFp4) {
        cmd += ' \\\n  --fp8-gemm-backend flashinfer_trtllm';
        cmd += ' \\\n  --dtype bfloat16';
      }
    }

    if (useAllreduceFusion) {
      cmd += ' \\\n  --flashinfer-allreduce-fusion-backend auto';
    }

    return cmd;
  };

  // Styles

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

  const applyLegacyRadio = (optionName, value, prev) => (prev => prev.hardware === 'xeon' && optionName === 'gpuCount'
      ? prev
      : { ...prev, [optionName]: value })(prev);

  return {
    modelName: "MiniMax-M2.7",
    
    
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
