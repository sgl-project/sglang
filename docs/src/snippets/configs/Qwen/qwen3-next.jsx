// Migrated from legacy qwen3-next-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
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
        { id: 'a3', label: 'A3', default: false },
        { id: 'xeon', label: 'Xeon', default: false }
      ]
    },
    modelsize: {
      name: 'modelsize',
      title: 'Model Size',
      items: [
        { id: '80b', label: '80B', subtitle: 'MoE', default: true },
      ]
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      getDynamicItems: (values) => values.hardware === 'a3'
        ? [{ id: 'w8a8', label: 'W8A8', subtitle: 'ModelSlim', default: true }]
        : [
            { id: 'bf16', label: 'BF16', subtitle: 'Full Weights', default: true },
            { id: 'fp8', label: 'FP8', subtitle: 'High Throughput', default: false }
          ]
    },
    thinking: {
      name: 'thinking',
      title: 'Thinking Capabilities',
      getDynamicItems: (values) => values.hardware === 'a3'
        ? [{ id: 'instruct', label: 'Instruct', subtitle: 'General Purpose', default: true }]
        : [
            { id: 'instruct', label: 'Instruct', subtitle: 'General Purpose', default: true },
            { id: 'thinking', label: 'Thinking', subtitle: 'Reasoning / CoT', default: false }
          ],
      commandRule: (value) => value === 'thinking' ? '--reasoning-parser qwen3' : null
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      getDynamicItems: (values) => values.hardware === 'a3'
        ? [
            { id: 'disabled', label: 'Disabled', default: false },
            { id: 'enabled', label: 'Enabled', subtitle: 'qwen3_coder', default: true }
          ]
        : [
            { id: 'disabled', label: 'Disabled', default: true },
            { id: 'enabled', label: 'Enabled', default: false }
          ],
      commandRule: (value) => value === 'enabled' ? '--tool-call-parser qwen' : null
    },
    speculative: {
      name: 'speculative',
      title: 'Speculative Decoding',
      condition: (values) => values.hardware !== 'xeon' && values.hardware !== 'a3',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ],
      commandRule: (value, values) => value !== 'enabled' ? null : values.hardware === 'xeon'
        ? '--speculative-algorithm NGRAM'
        : '--speculative-algorithm EAGLE \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4'
    },
    mambaCache: {
      name: 'mambaCache',
      title: 'Mamba Radix Cache',
      condition: (values) => values.hardware !== 'xeon' && values.hardware !== 'a3',
      items: [
        { id: 'v1', label: 'V1', default: true },
        { id: 'v2', label: 'V2', default: false }
      ],
      commandRule: (value) => value === 'v2' ? '--mamba-radix-cache-strategy extra_buffer \\\n  --page-size 64' : null
    }
  };

  const modelConfigs = {
    '80b': {
      baseName: '80B-A3B',
      isMOE: true,
      h100: { tp: 4, ep: 0, bf16: true, fp8: true },
      h200: { tp: 2, ep: 0, bf16: true, fp8: true },
      b200: { tp: 2, ep: 0, bf16: true, fp8: true },
      b300: { tp: 2, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 2, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 2, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 2, ep: 0, bf16: true, fp8: true },
      a3: { tp: 2, ep: 0, w8a8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true }
    }
  };

  const generateCommand = (values) => {
    const { hardware, modelsize: modelSize, quantization, thinking } = values;
    const commandKey = `${hardware}-${modelSize}-${quantization}-${thinking}`;

    const modelSizeConfig = modelConfigs[modelSize];
    if (!modelSizeConfig) {
      return `# Error: Unknown model size: ${modelSize}`;
    }

    const hwConfig = modelSizeConfig[hardware];
    if (!hwConfig) {
      return `# Error: Unknown hardware platform: ${hardware}`;
    }

    if (hardware === 'a3') {
      if (quantization !== 'w8a8' || thinking !== 'instruct') {
        return '# A3 supports the W8A8 Instruct recipe only';
      }

      const npuEnv = [
        'ASCEND_USE_FIA=1',
        'DEEPEP_HCCL_BUFFSIZE=2000',
        'DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048',
        'DEEPEP_NORMAL_LONG_SEQ_ROUND=10',
        'FORCE_DRAFT_MODEL_NON_QUANT=1',
        'GLOO_SOCKET_IFNAME="<gloo-network-interface>"',
        'HCCL_OP_EXPANSION_MODE=AIV',
        'HCCL_SOCKET_IFNAME="<hccl-network-interface>"',
        'PYTORCH_NPU_ALLOC_CONF=expandable_segments:True',
        'SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=400',
        'SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1',
        'SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0',
        'SGLANG_NPU_USE_MULTI_STREAM=0',
        'SGLANG_SET_CPU_AFFINITY=1',
        'SGLANG_WARMUP_TIMEOUT=3600',
        'STREAMS_PER_DEVICE=32',
        'TASK_QUEUE_ENABLE=1',
        'ZBCCL_BOOTSTRAP_URL=tcp://127.0.0.1:24669',
        'ZBCCL_ENABLE_GRAPH=1',
        'ZBCCL_LOCAL_MEM_SIZE=60416',
        'ZBCCL_NPU_ALLOC_CONF=use_vmm_for_static_memory:True',
      ].filter((env) => values.speculative === 'enabled' || !env.startsWith('FORCE_DRAFT_MODEL_NON_QUANT='));
      const npuFlags = [
        '--model-path "$MODEL_PATH"',
        '--host 127.0.0.1 --port 6688',
        '--trust-remote-code',
        '--attention-backend ascend',
        '--device npu',
        '--quantization modelslim',
        '--page-size 128',
        '--tp-size 2',
        '--watchdog-timeout 9000',
        '--mem-fraction-static 0.85',
        '--disable-radix-cache',
        '--max-prefill-tokens 28672',
        '--context-length 26384',
        '--max-total-tokens 122304',
        '--speculative-algorithm NEXTN',
        '--speculative-num-steps 3',
        '--speculative-eagle-topk 1',
        '--speculative-num-draft-tokens 4',
        '--speculative-draft-model-quantization unquant',
        '--chunked-prefill-size -1',
        '--max-running-requests 2',
        '--cuda-graph-bs-decode 2',
        '--mamba-ssm-dtype bfloat16',
        '--speculative-draft-model-path "$DRAFT_MODEL_PATH"',
        '--reasoning-parser qwen3',
        '--tool-call-parser qwen3_coder',
      ].filter((flag) => {
        if (flag.startsWith('--speculative-')) {
          return values.speculative === 'enabled';
        }
        if (flag.startsWith('--tool-call-parser')) {
          return values.toolcall === 'enabled';
        }
        return true;
      });
      const npuSetup = [
        '# Run inside quay.io/ascend/sglang:v0.5.18-cann9.0.0-a3.',
        '# Before running, set MODEL_PATH, GLOO_SOCKET_IFNAME',
        '# and HCCL_SOCKET_IFNAME for your host.',
        ...(values.speculative === 'enabled' ? ['# Set DRAFT_MODEL_PATH for NEXTN speculative decoding.'] : []),
        'MODEL_PATH="/path/to/Qwen3-Next-80B-A3B-Instruct-W8A8"',
        ...(values.speculative === 'enabled'
          ? ['DRAFT_MODEL_PATH="/path/to/Qwen3-Next-80B-A3B-Instruct"']
          : []),
        '',
        'echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor',
        'sysctl -w vm.swappiness=0',
        'sysctl -w kernel.numa_balancing=0',
        'sysctl -w kernel.sched_migration_cost_ns=50000',
        '',
        'unset https_proxy',
        'unset http_proxy',
        'unset HTTPS_PROXY',
        'unset HTTP_PROXY',
        'unset ASCEND_LAUNCH_BLOCKING',
        '',
        'source /usr/local/Ascend/ascend-toolkit/set_env.sh',
        'source /usr/local/Ascend/nnal/atb/set_env.sh',
      ];
      return `${npuSetup.join('\n')}\n\n${npuEnv.map((env) => `export ${env}`).join('\n')}\n\npython3 -m sglang.launch_server \\\n${npuFlags.map((flag) => `  ${flag}`).join(' \\\n')}`;
    }

    const quantSuffix = quantization === 'fp8' ? '-FP8' : '';
    const thinkingSuffix = thinking === 'thinking' ? '-Thinking' : '-Instruct';
    const modelName = `Qwen/Qwen3-Next-${modelSizeConfig.baseName}${thinkingSuffix}${quantSuffix}`;

    let cmd = 'python -m sglang.launch_server \\\n';
    cmd += `  --model ${modelName}`;

    if (hardware === 'xeon') {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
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

    for (const [key, option] of Object.entries(options)) {
      if (option.condition && !option.condition(values)) {
        continue;
      }
      if (option.commandRule) {
        const rule = option.commandRule(values[key], values);
        if (rule) {
          cmd += ` \\\n  ${rule}`;
        }
      }
    }

    // AMD GPUs require triton attention backend
    if (hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x') {
      cmd += ` \\\n  --attention-backend triton`;
    }
    if (hardware === 'b300') {
      cmd += ` \\\n  --attention-backend flashinfer`;
      cmd += ` \\\n  --enforce-disable-flashinfer-allreduce-fusion`;
    }

    return cmd;
  };

  const getInitialState = () => {
    const initialState = {};
    Object.entries(options).forEach(([key, option]) => {
      if (option.type === 'checkbox') {
        initialState[key] = (option.items || [])
          .filter((item) => item.default)
          .map((item) => item.id);
        return;
      }
      let items = option.items || [];
      if (option.getDynamicItems) {
        const defaultValues = {};
        Object.entries(options).forEach(([innerKey, innerOption]) => {
          if (innerOption.type === 'checkbox') {
            defaultValues[innerKey] = (innerOption.items || [])
              .filter((item) => item.default)
              .map((item) => item.id);
          } else if (innerOption.items && innerOption.items.length > 0) {
            const defaultItem = innerOption.items.find((item) => item.default);
            defaultValues[innerKey] = defaultItem ? defaultItem.id : innerOption.items[0].id;
          }
        });
        items = option.getDynamicItems(defaultValues);
      }
      const defaultItem = items && items.find((item) => item.default);
      initialState[key] = defaultItem ? defaultItem.id : items && items[0] ? items[0].id : '';
    });
    return initialState;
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
      if (optionName !== 'hardware') {
        return { ...prev, [optionName]: value };
      }
      return {
        ...prev,
        hardware: value,
        quantization: value === 'a3' ? 'w8a8' : 'bf16',
        thinking: 'instruct',
        toolcall: value === 'a3' ? 'enabled' : prev.hardware === 'a3' ? 'disabled' : prev.toolcall,
        speculative: value === 'a3' ? 'enabled' : prev.hardware === 'a3' ? 'disabled' : prev.speculative,
      };
    })(prev);

  return {
    modelName: "Qwen3-Next",
    
    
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
