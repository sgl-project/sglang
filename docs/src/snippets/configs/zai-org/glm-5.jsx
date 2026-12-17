// Migrated from legacy glm-5-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config mirrors sgl-cookbook src/components/autoregressive/GLM5ConfigGenerator/index.js.
  //
  // Supported quantization per hardware:
  //   H100 / H200 / MI300X / MI325X / MI355X → BF16 (AMD only) + FP8 (NV only)
  //   B200 → NVFP4 (default), FP8, BF16
  //   B300 → NVFP4 (default), FP8
  //
  // BF16 always needs 2x GPUs compared to FP8. AMD only supports BF16.
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h200',   label: 'H200',            default: true  },
        { id: 'b200',   label: 'B200',            default: false },
        { id: 'b300',   label: 'B300',            default: false },
        { id: 'h100',   label: 'H100',            default: false },
        { id: 'mi300x', label: 'MI300X/MI325X',   default: false },
        { id: 'mi355x', label: 'MI355X',          default: false }
      ]
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      getDynamicItems: (values) => {
        const hw = values.hardware;
        const isAMD = hw === 'mi300x' || hw === 'mi355x';
        const isB300 = hw === 'b300';
        const isBlackwell = hw === 'b200' || isB300;
        return [
          { id: 'bf16',  label: 'BF16',  subtitle: 'Full Weights',        default: isAMD, disabled: isB300, disabledReason: isB300 ? 'BF16 requires more than the validated 8-GPU B300 node' : '' },
          { id: 'fp8',   label: 'FP8',   subtitle: 'High Throughput',     default: !isAMD && !isBlackwell, disabled: isAMD,  disabledReason: 'FP8 not verified on AMD' },
          { id: 'nvfp4', label: 'NVFP4', subtitle: 'Highest Throughput',  default: isBlackwell,            disabled: !isBlackwell, disabledReason: 'NVFP4 only on B200/B300' }
        ];
      }
    },
    reasoning: {
      name: 'reasoning',
      title: 'Reasoning Parser',
      condition: (values) => values.quantization !== 'nvfp4',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      condition: (values) => values.quantization !== 'nvfp4',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    },
    dpattention: {
      name: 'dpattention',
      title: 'DP Attention',
      condition: (values) => values.quantization !== 'nvfp4',
      items: [
        { id: 'disabled', label: 'Disabled', subtitle: 'Low Latency',      default: true },
        { id: 'enabled',  label: 'Enabled',  subtitle: 'High Throughput',  default: false }
      ]
    },
    speculative: {
      name: 'speculative',
      title: 'Speculative Decoding',
      condition: (values) => values.hardware !== 'mi300x' && values.hardware !== 'mi355x' && values.quantization !== 'nvfp4',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    }
  };

  // BF16 always 2× the GPUs of FP8.
  const modelConfigs = {
    h100:   { fp8: { tp: 16, mem: 0.85 }, bf16: { tp: 32, mem: 0.85 } },
    h200:   { fp8: { tp: 8,  mem: 0.85 }, bf16: { tp: 16, mem: 0.85 } },
    b200:   { nvfp4: { tp: 4, mem: 0.9 }, fp8: { tp: 8, mem: 0.9 }, bf16: { tp: 16, mem: 0.9 } },
    b300:   { nvfp4: { tp: 4, mem: 0.9 }, fp8: { tp: 8, mem: 0.9 } },
    mi300x: { bf16: { tp: 8, mem: 0.80 } },
    mi355x: { bf16: { tp: 8, mem: 0.80 } }
  };

  const resolveItems = (option, values) => {
    if (typeof option.getDynamicItems === 'function') return option.getDynamicItems(values);
    return option.items;
  };

  const getInitialState = () => {
    const initialState = {};
    for (const [key, option] of Object.entries(options)) {
      const items = resolveItems(option, initialState);
      const def = items.find(i => i.default && !i.disabled) || items.find(i => !i.disabled) || items[0];
      initialState[key] = def.id;
    }
    return initialState;
  };

  // When hardware changes, re-resolve quantization (and downstream) defaults to
  // stay consistent (AMD→BF16, B200→NVFP4, etc.).

  const generateCommand = (values) => {
    const { hardware, quantization } = values;
    const isAMD = hardware === 'mi300x' || hardware === 'mi355x';
    const isNVFP4 = quantization === 'nvfp4';
    const effectiveQuant = isAMD ? 'bf16' : quantization;

    let modelName;
    if (isNVFP4) {
      modelName = 'nvidia/GLM-5-NVFP4';
    } else {
      const suffix = effectiveQuant === 'fp8' ? '-FP8' : '';
      modelName = `zai-org/GLM-5${suffix}`;
    }

    const hwConfig = modelConfigs[hardware]?.[effectiveQuant];
    if (!hwConfig) {
      return '# Please select a valid hardware and quantization combination';
    }
    const tpValue = hwConfig.tp;
    const memFraction = hwConfig.mem;

    let cmd = 'sglang serve \\\n';
    cmd += `  --model-path ${modelName}`;
    cmd += ` \\\n  --tp ${tpValue}`;

    if (isNVFP4) {
      cmd += ' \\\n  --trust-remote-code';
      if (hardware === 'b300') {
        cmd += ' \\\n  --attention-backend flashinfer';
        cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
        cmd += ' \\\n  --cuda-graph-backend-prefill disabled';
        cmd += ' \\\n  --moe-runner-backend flashinfer_cutlass';
        cmd += ' \\\n  --cuda-graph-backend-decode disabled';
        cmd += ' \\\n  --disable-flashinfer-autotune';
      } else {
        cmd += ' \\\n  --quantization modelopt_fp4';
        cmd += ' \\\n  --kv-cache-dtype fp8_e4m3';
        cmd += ' \\\n  --dsa-decode-backend trtllm';
        cmd += ' \\\n  --dsa-prefill-backend trtllm';
        cmd += ' \\\n  --moe-runner-backend flashinfer_trtllm';
        cmd += ' \\\n  --flashinfer-allreduce-fusion-backend auto';
        cmd += ' \\\n  --enable-dp-lm-head';
        cmd += ' \\\n  --disable-radix-cache';
        cmd += ' \\\n  --max-prefill-tokens 32768';
        cmd += ' \\\n  --chunked-prefill-size 32768';
      }
      cmd += ` \\\n  --mem-fraction-static ${memFraction}`;
      cmd += ' \\\n  --scheduler-recv-interval 10';
      cmd += ' \\\n  --tokenizer-worker-num 6';
      return cmd;
    }

    // AMD-specific: DSA tilelang backend.
    if (isAMD) {
      cmd += ' \\\n  --trust-remote-code';
      cmd += ' \\\n  --dsa-prefill-backend tilelang';
      cmd += ' \\\n  --dsa-decode-backend tilelang';
      cmd += ' \\\n  --chunked-prefill-size 131072';
      cmd += ' \\\n  --watchdog-timeout 1200';
    }

    if (values.dpattention === 'enabled') {
      cmd += ` \\\n  --attn-dp-size ${tpValue}`;
      if (hardware === 'b300') {
        cmd += ' \\\n  --cuda-graph-max-bs-decode 256';
      }
    }
    if (values.reasoning === 'enabled') cmd += ' \\\n  --reasoning-parser glm45';
    if (values.toolcall  === 'enabled') cmd += ' \\\n  --tool-call-parser glm47';
    if (values.speculative === 'enabled') {
      cmd += ' \\\n  --speculative-algorithm EAGLE';
      cmd += ' \\\n  --speculative-num-steps 3';
      cmd += ' \\\n  --speculative-eagle-topk 1';
      cmd += ' \\\n  --speculative-num-draft-tokens 4';
    }

    // B200 FP8: consolidated optimized flags.
    if (hardware === 'b200' && effectiveQuant === 'fp8') {
      cmd += ' \\\n  --ep 1';
      cmd += ' \\\n  --quantization fp8';
      cmd += ' \\\n  --attention-backend dsa';
      cmd += ' \\\n  --dsa-decode-backend trtllm';
      cmd += ' \\\n  --dsa-prefill-backend trtllm';
      cmd += ' \\\n  --moe-runner-backend flashinfer_trtllm';
      cmd += ' \\\n  --flashinfer-allreduce-fusion-backend auto';
    }

    if (hardware === 'b300' && effectiveQuant === 'fp8') {
      cmd += ' \\\n  --attention-backend flashinfer';
      cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
      cmd += ' \\\n  --cuda-graph-backend-prefill disabled';
    }

    // H200 FP8: flashinfer allreduce fusion.
    if (hardware === 'h200' && effectiveQuant === 'fp8') {
      cmd += ' \\\n  --flashinfer-allreduce-fusion-backend auto';
    }

    cmd += ` \\\n  --mem-fraction-static ${memFraction}`;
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

  

  return {
    modelName: "GLM-5",
    
    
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
