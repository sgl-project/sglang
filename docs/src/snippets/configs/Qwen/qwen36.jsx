// Migrated from legacy qwen36-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config mirrors sgl-cookbook src/components/autoregressive/Qwen36ConfigGenerator/index.js.
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h100', label: 'H100', default: true },
        { id: 'h200', label: 'H200', default: false },
        { id: 'b200', label: 'B200', default: false },
        { id: 'b300', label: 'B300', default: false },
        { id: 'xeon', label: 'XEON', default: false },
        { id: 'rtx-spark', label: 'DGX Spark', default: false },
        { id: 'a3', label: 'A3 (NPU)', default: false },
        { id: 'arc_b', label: 'BMG', default: false },
      ],
    },
    // Atlas 800I A3: 1 card = 2 dies, so --tp-size is twice the card count.
    npuCards: {
      name: 'npuCards',
      title: 'Ascend Cards',
      condition: (values) => values.hardware === 'a3',
      items: [
        { id: '1', label: '1 Card (2 dies)', default: true },
        { id: '2', label: '2 Cards (4 dies)', default: false },
      ],
    },
    modelSize: {
      name: 'modelSize',
      title: 'Model Size',
      // DGX Spark only has a validated recipe for 35B-A3B NVFP4.
      getDynamicItems: (values) => [
        { id: '35b-a3b', label: '35B-A3B (MoE)', default: true },
        { id: '27b', label: '27B (Dense)', default: false, disabled: values.hardware === 'rtx-spark',
          disabledReason: values.hardware === 'rtx-spark' ? 'Only 35B-A3B NVFP4 is validated on DGX Spark' : '' },
      ],
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      // NVFP4 checkpoints are available for both model sizes on Blackwell (B200/B300).
      // Ascend NPU deployment offers BF16 for both model sizes.
      // DGX Spark only has a validated NVFP4 recipe (35B-A3B).
      getDynamicItems: (values) => {
        if (values.hardware === 'a3') {
          return [{ id: 'bf16', label: 'BF16', default: true }];
        }
        if (values.hardware === 'arc_b') {
          return [
            { id: 'bf16', label: 'BF16', default: true },
            { id: 'fp8', label: 'FP8', default: false },
          ];
        }
        if (values.hardware === 'rtx-spark') {
          return [{ id: 'nvfp4', label: 'NVFP4', default: true }];
        }
        const items = [
          { id: 'fp8', label: 'FP8', default: true },
          { id: 'bf16', label: 'BF16', default: false },
        ];
        const nvfp4Supported = values.hardware === 'b200' || values.hardware === 'b300';
        if (nvfp4Supported) {
          items.push({ id: 'nvfp4', label: 'NVFP4', default: false });
        }
        return items;
      },
    },
    reasoning: {
      name: 'reasoning',
      title: 'Reasoning Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled', label: 'Enabled', default: true },
      ],
      commandRule: (value) => value === 'enabled' ? '--reasoning-parser qwen3' : null,
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled', label: 'Enabled', default: true },
      ],
      commandRule: (value) => value === 'enabled' ? '--tool-call-parser qwen3_coder' : null,
    },
    speculative: {
      name: 'speculative',
      title: 'Speculative Decoding (MTP)',
      getDynamicItems: (values) => {
        const isXeon = values.hardware === 'xeon';
        const isSpark = values.hardware === 'rtx-spark';
        const isArcB = values.hardware === 'arc_b';
        const noSpec = isXeon || isSpark || isArcB;
        return [
          { id: 'disabled', label: 'Disabled', default: noSpec },
          { id: 'enabled', label: 'Enabled', default: !noSpec, disabled: noSpec,
            disabledReason: isXeon ? 'Speculative decoding is not supported on Xeon' : isSpark ? 'Speculative decoding is not validated on DGX Spark' : isArcB ? 'Speculative decoding is not enabled for this BMG recipe' : '' },
        ];
      },
      commandRule: (value, values) => {
        if (value !== 'enabled') return null;
        // Ascend NPU uses the built-in MTP weights via the NEXTN algorithm.
        if (values.hardware === 'a3') {
          return `--speculative-algorithm NEXTN \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4`;
        }
        return `--speculative-algorithm EAGLE \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4 \\\n  --max-running-requests 128`;
      },
    },
    mambaCache: {
      name: 'mambaCache',
      title: 'Mamba Radix Cache',
      condition: (values) => values.hardware !== 'xeon' && values.hardware !== 'a3' && values.hardware !== 'arc_b',
      getDynamicItems: (values) => {
        const mtpEnabled = values.speculative === 'enabled';
        if (values.hardware === 'rtx-spark') {
          return [
            { id: 'v1', label: 'V1', default: false, disabled: true,
              disabledReason: 'The validated DGX Spark recipe uses extra_buffer (V2)' },
            { id: 'v2', label: 'V2', default: true },
          ];
        }
        if (mtpEnabled) {
          return [
            { id: 'v1', label: 'V1', default: false, disabled: true },
            { id: 'v2', label: 'V2', default: false },
            { id: 'v2_lazy', label: 'V2 Lazy', default: true },
          ];
        }
        return [
          { id: 'v1', label: 'V1', default: true },
          { id: 'v2', label: 'V2', default: false },
          { id: 'v2_lazy', label: 'V2 Lazy', default: false },
        ];
      },
      commandRule: (value) => {
        if (value === 'v2_lazy') return '--mamba-radix-cache-strategy extra_buffer_lazy';
        if (value === 'v2') return '--mamba-radix-cache-strategy extra_buffer';
        return null;
      },
    },
  };

  const modelConfigs = {
    '35b-a3b': {
      baseName: '35B-A3B',
      h100: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      h200: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      b200: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 }, nvfp4: { tp: 1 } },
      b300: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 }, nvfp4: { tp: 1 } },
      xeon: { bf16: { tp: 3 },           fp8: { tp: 3 } },
      arc_b: { bf16: { tp: 4, mem: 0.8 }, fp8: { tp: 2, mem: 0.8 } },
      'rtx-spark': { nvfp4: { tp: 1, mem: 0.8 } },
    },
    '27b': {
      baseName: '27B',
      h100: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      h200: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      b200: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 }, nvfp4: { tp: 1 } },
      b300: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 }, nvfp4: { tp: 1 } },
      xeon: { bf16: { tp: 6 },           fp8: { tp: 6 } },
      arc_b: { bf16: { tp: 4, mem: 0.8 }, fp8: { tp: 2, mem: 0.8 } },
    },
  };

  const resolveItems = (option, vals) =>
    typeof option.getDynamicItems === 'function' ? option.getDynamicItems(vals) : option.items;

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
    const { hardware, modelSize, quantization, speculative } = values;
    const sizeConfig = modelConfigs[modelSize];

    // Atlas 800I A3 (Ascend NPU): PD-mixed single-node serving. Follows the
    // baseline settings in the Ascend NPU tutorials — ascend attention
    // backend, bfloat16 mamba state, NEXTN speculative decoding on the built-in
    // MTP weights, with BF16 checkpoints for both model sizes.
    if (hardware === 'a3') {
      const cards = Number(values.npuCards) || 1;
      const modelName = `Qwen/Qwen3.6-${sizeConfig.baseName}`;
      let cmd = `sglang serve --model-path ${modelName}`;
      cmd += ` \\\n  --tp-size ${cards * 2} --nnodes 1`;
      cmd += ` \\\n  --attention-backend ascend --device npu`;
      const reasoningRule = options.reasoning.commandRule(values.reasoning, values);
      if (reasoningRule) cmd += ` \\\n  ${reasoningRule}`;
      const toolcallRule = options.toolcall.commandRule(values.toolcall, values);
      if (toolcallRule) cmd += ` \\\n  ${toolcallRule}`;
      if (speculative === 'enabled') {
        cmd += ` \\\n  --speculative-algorithm NEXTN --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`;
      }
      cmd += ` \\\n  --mamba-ssm-dtype bfloat16`;
      cmd += ` \\\n  --mem-fraction-static 0.7`;
      cmd += ` \\\n  --host 0.0.0.0 --port 30000`;
      return cmd;
    }

    const hwConfig = sizeConfig?.[hardware]?.[quantization];
    if (!hwConfig) {
      return '# Please select a valid hardware and quantization combination';
    }

    const adjustedValues = {
      ...values,
      mambaCache:
        speculative === 'enabled'
          ? (values.mambaCache === 'v2' ? 'v2' : 'v2_lazy')
          : values.mambaCache,
    };

    // RTX Spark (35B-A3B NVFP4 only): single GPU, no --attention-backend,
    // marlin MoE runner (keeps 16-bit activations for W4A16_NVFP4 MoE layers),
    // --mem-fraction-static 0.8, no speculative decoding.
    if (hardware === 'rtx-spark') {
      let cmd = `sglang serve --model-path nvidia/Qwen3.6-${sizeConfig.baseName}-NVFP4`;
      const reasoningRule = options.reasoning.commandRule(values.reasoning);
      if (reasoningRule) cmd += ` \\\n  ${reasoningRule}`;
      const toolcallRule = options.toolcall.commandRule(values.toolcall);
      if (toolcallRule) cmd += ` \\\n  ${toolcallRule}`;
      cmd += ` \\\n  --mamba-radix-cache-strategy extra_buffer`;
      cmd += ` \\\n  --mem-fraction-static ${hwConfig.mem}`;
      cmd += ` \\\n  --moe-runner-backend marlin`;
      return cmd;
    }

    // NVFP4: nvidia/Qwen3.6-{35B-A3B,27B}-NVFP4 on Blackwell (B200/B300). Follows the exact command
    // shape from the checkpoint's docs — explicit --tp-size 1, --attention-backend trtllm_mha,
    // new-style --mamba-radix-cache-strategy, and explicit --host/--port (no
    // --mem-fraction-static). Reasoning / tool-call parsers still follow their toggles.
    if (quantization === 'nvfp4') {
      let cmd = `sglang serve --model-path nvidia/Qwen3.6-${sizeConfig.baseName}-NVFP4`;
      cmd += ` \\\n  --tp-size ${hwConfig.tp} --attention-backend trtllm_mha`;
      const reasoningRule = options.reasoning.commandRule(values.reasoning);
      if (reasoningRule) cmd += ` \\\n  ${reasoningRule}`;
      const toolcallRule = options.toolcall.commandRule(values.toolcall);
      if (toolcallRule) cmd += ` \\\n  ${toolcallRule}`;
      if (speculative === 'enabled') {
        cmd += ` \\\n  --speculative-algorithm EAGLE --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \\\n  --max-running-requests 128`;
      }
      const mambaRule = options.mambaCache.commandRule(adjustedValues.mambaCache);
      if (mambaRule) {
        cmd += ` \\\n  ${mambaRule}`;
      }
      cmd += ` \\\n  --host 0.0.0.0 --port 30000`;
      return cmd;
    }

    const quantSuffix = quantization === 'fp8' ? '-FP8' : '';
    const modelName = `Qwen/Qwen3.6-${sizeConfig.baseName}${quantSuffix}`;

    let cmd = `sglang serve --model-path ${modelName}`;
    if (hardware === 'xeon') {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
    } else if (hardware === 'arc_b') {
      // Per-phase GDN backends: the umbrella --linear-attn-backend intel_xpu resolves the Mamba
      // radix cache to no_buffer (page 1, overlap off); per-phase flags keep extra_buffer.
      cmd += ` \\\n  --device xpu \\\n  --linear-attn-decode-backend intel_xpu \\\n  --linear-attn-prefill-backend intel_xpu \\\n  --attention-backend intel_xpu`;
    }
    if (hwConfig.tp > 1) {
      cmd += ` \\\n  --tp ${hwConfig.tp}`;
    }

    for (const [key, option] of Object.entries(options)) {
      if (key === 'quantization' || key === 'hardware' || key === 'modelSize') continue;
      if (option.condition && !option.condition(values)) continue;
      if (!option.commandRule) continue;
      const rule = option.commandRule(adjustedValues[key], values);
      if (rule) {
        cmd += ` \\\n  ${rule}`;
      }
    }

    if (hardware === 'b200' || hardware === 'b300') {
      cmd += ` \\\n  --attention-backend trtllm_mha`;
    }
    if (hwConfig.mem !== undefined) {
      cmd += ` \\\n  --mem-fraction-static ${hwConfig.mem}`;
    }
    if (hardware === 'arc_b') {
      cmd += ` \\\n  --host 127.0.0.1 --port 30000`;
    }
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

  const applyLegacyRadio = (optionName, value, prev) => ((prev) => {
      const next = { ...prev, [optionName]: value };
      if (optionName === 'hardware' && value === 'arc_b') {
        next.reasoning = 'disabled';
        next.toolcall = 'disabled';
        next.speculative = 'disabled';
      } else if (optionName === 'hardware' && value === 'rtx-spark') {
        next.mambaCache = 'v2';
      } else if (optionName === 'speculative' && value === 'enabled' && next.mambaCache === 'v1') {
        next.mambaCache = 'v2_lazy';
      }
      return next;
    })(prev);

  return {
    modelName: "Qwen3.6",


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
