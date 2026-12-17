// Migrated from legacy deepseek-v32-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Config mirrors sgl-cookbook src/components/autoregressive/DeepSeekConfigGenerator/index.js.
  //
  // Model variants:
  //   DeepSeek-V3.2, V3.2-Exp, V3.2-Speciale    → deepseek-ai/ family, TP=8
  //   DeepSeek-V3.2-NVFP4                         → nvidia/ family, B200/B300 only, TP=4
  //   DeepSeek-V3.2-MXFP4                         → amd/ family, MI300X/MI355X only, TP=8
  //
  // Ascend A3: four independent single-node instances (2P2D), 8 cards / 16 dies each.
  // Adapts the Ascend best practice to P CP16/EP16 and D attention DP16/EP16.
  // Instance IDs select hosts, not distributed node ranks. Tests cover these adaptations.
  const isAscend = (values) => values.hardware === 'a3';
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h200',   label: 'H200',          default: true  },
        { id: 'b200',   label: 'B200',          default: false },
        { id: 'b300',   label: 'B300',          default: false },
        { id: 'mi300x', label: 'MI300X',        default: false },
        { id: 'mi355x', label: 'MI355X',        default: false },
        { id: 'a3',     label: 'Ascend A3',     default: false }
      ]
    },
    modelname: {
      name: 'modelname',
      title: 'Model Name',
      getDynamicItems: (values) => {
        const hw = values.hardware;
        const isBlackwell = hw === 'b200' || hw === 'b300';
        const isAMD = hw === 'mi300x' || hw === 'mi355x';
        const isA3 = hw === 'a3';
        const a3Reason = 'This Ascend A3 recipe covers DeepSeek-V3.2 (W8A8) only';
        return [
          { id: 'v32',         label: 'DeepSeek-V3.2',           default: !isBlackwell && !isAMD, subtitle: isA3 ? 'W8A8' : undefined },
          { id: 'v32speciale', label: 'DeepSeek-V3.2-Speciale',  default: false, disabled: isA3, disabledReason: isA3 ? a3Reason : '' },
          { id: 'v32exp',      label: 'DeepSeek-V3.2-Exp',       default: false, disabled: isA3, disabledReason: isA3 ? a3Reason : '' },
          { id: 'v32nvfp4',    label: 'DeepSeek-V3.2-NVFP4',     default: isBlackwell, disabled: !isBlackwell, disabledReason: 'NVFP4 requires B200/B300 (Blackwell)' },
          { id: 'v32mxfp4',    label: 'DeepSeek-V3.2-MXFP4',     default: isAMD,   disabled: !isAMD,  disabledReason: 'MXFP4 requires AMD MI300X/MI355X' }
        ];
      }
    },
    npuDeployment: {
      name: 'npuDeployment',
      title: 'Deployment Scenario',
      condition: isAscend,
      items: [
        { id: '4a3-pd', label: '4 × A3 PD Disaggregation', subtitle: '2P2D · one instance per server', default: true }
      ]
    },
    npuRole: {
      name: 'npuRole',
      title: 'Node Role',
      condition: isAscend,
      items: [
        { id: 'prefill', label: 'Prefill', subtitle: 'CP 16 · EP 16',        default: true  },
        { id: 'decode',  label: 'Decode',  subtitle: 'Attention DP 16 · EP 16', default: false },
        { id: 'router',  label: 'Router',  subtitle: 'PD router',            default: false }
      ]
    },
    npuInstance: {
      name: 'npuInstance',
      title: 'Instance ID',
      condition: (values) => isAscend(values) && values.npuRole !== 'router',
      items: [
        { id: '0', label: 'Instance 0', subtitle: 'single-node instance', default: true  },
        { id: '1', label: 'Instance 1', subtitle: 'single-node instance', default: false }
      ]
    },
    strategy: {
      name: 'strategy',
      title: 'Deployment Strategy',
      type: 'checkbox',
      condition: (values) => !isAscend(values) && values.modelname !== 'v32nvfp4' && values.modelname !== 'v32mxfp4',
      items: [
        { id: 'tp',  label: 'TP',                       default: true,  required: true },
        { id: 'dp',  label: 'DP attention',              default: false },
        { id: 'ep',  label: 'EP',                        default: false },
        { id: 'mtp', label: 'Multi-token Prediction',    default: false }
      ]
    },
    reasoningParser: {
      name: 'reasoningParser',
      title: 'Reasoning Parser',
      condition: (values) => !isAscend(values) && values.modelname !== 'v32nvfp4' && values.modelname !== 'v32mxfp4',
      items: [
        { id: 'disabled', label: 'Disabled', default: true  },
        { id: 'enabled',  label: 'Enabled',  default: false }
      ]
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      condition: (values) => !isAscend(values) && values.modelname !== 'v32nvfp4' && values.modelname !== 'v32mxfp4' && values.modelname !== 'v32speciale',
      items: [
        { id: 'disabled', label: 'Disabled', default: true  },
        { id: 'enabled',  label: 'Enabled',  default: false }
      ]
    }
  };

  const resolveItems = (option, vals) => {
    if (typeof option.getDynamicItems === 'function') return option.getDynamicItems(vals);
    return option.items;
  };

  const getInitialState = () => {
    const initialState = {};
    for (const [key, option] of Object.entries(options)) {
      if (option.type === 'checkbox') {
        const items = resolveItems(option, initialState);
        initialState[key] = items.filter(i => i.default).map(i => i.id);
      } else {
        const items = resolveItems(option, initialState);
        const def = items.find(i => i.default && !i.disabled) || items.find(i => !i.disabled) || items[0];
        initialState[key] = def.id;
      }
    }
    return initialState;
  };

  // When hardware changes, re-resolve model name defaults (NVFP4→Blackwell, MXFP4→AMD).
  const getUpdatedValues = (prev, optionName, value) => {
    const next = { ...prev, [optionName]: value };
    if (optionName !== 'hardware') return next;
    for (const [key, option] of Object.entries(options)) {
      if (typeof option.getDynamicItems !== 'function') continue;
      const items = option.getDynamicItems(next);
      const current = items.find(i => i.id === next[key]);
      if (!current || current.disabled) {
        const fallback = items.find(i => i.default && !i.disabled) || items.find(i => !i.disabled);
        if (fallback) next[key] = fallback.id;
      }
    }
    return next;
  };

  // Ascend A3 4-node PD reference
  const npuServerPort = 30000;
  const generateAscendCommand = (values) => {
    const { npuDeployment, npuRole, npuInstance } = values;

    if (npuDeployment !== '4a3-pd') {
      return '# Error: unknown deployment scenario\n# Please select "4 × A3 PD Disaggregation" for Deployment Scenario';
    }
    if (!['prefill', 'decode', 'router'].includes(npuRole)) {
      return '# Error: unknown node role\n# Please select "Prefill", "Decode", or "Router" for Node Role';
    }

    if (npuRole === 'router') {
      return [
        '# Ascend A3 · 4-node PD disaggregation · router',
        '# Run on a host that can reach both prefill and both decode instances.',
        '# Replace all four instance IP placeholders and the model path before running.',
        'python -m sglang_router.launch_router \\',
        '  --model-path /path/to/DeepSeek-V3.2-W8A8 \\',
        '  --pd-disaggregation \\',
        '  --policy cache_aware \\',
        `  --prefill http://<prefill-node0-ip>:${npuServerPort} 8998 \\`,
        `  --prefill http://<prefill-node1-ip>:${npuServerPort} 8998 \\`,
        `  --decode http://<decode-node0-ip>:${npuServerPort} \\`,
        `  --decode http://<decode-node1-ip>:${npuServerPort} \\`,
        '  --host 127.0.0.1 \\',
        '  --port 6688 \\',
        '  --request-timeout-secs 1800'
      ].join('\n');
    }

    if (!['0', '1'].includes(npuInstance)) {
      return '# Error: unknown instance ID\n# Please select "Instance 0" or "Instance 1"';
    }
    const isPrefill = npuRole === 'prefill';
    const rank = Number(npuInstance);
    const roleName = isPrefill ? 'prefill' : 'decode';

    const header = [
      `# Ascend A3 · 2P2D · ${roleName} instance ${rank} (one server, 16 dies)`,
      '# Run inside the quay.io/ascend/sglang:v0.5.18-cann9.0.0-a3 container on this node.',
      '# Replace the <...> placeholders (node IPs, the NIC carrying them) and the model path.',
      'echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor',
      'sysctl -w vm.swappiness=0',
      'sysctl -w kernel.numa_balancing=0',
      'sysctl -w kernel.sched_migration_cost_ns=50000',
      '',
      'unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING',
      'source /usr/local/Ascend/ascend-toolkit/set_env.sh',
      'source /usr/local/Ascend/nnal/atb/set_env.sh',
      '',
      'export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True',
      'export SGLANG_SET_CPU_AFFINITY=1',
      'export STREAMS_PER_DEVICE=32',
      'export ASCEND_MF_STORE_URL="tcp://<prefill-node0-ip>:24670"',
      'export GLOO_SOCKET_IFNAME=<network-interface>',
      'export HCCL_SOCKET_IFNAME=<network-interface>'
    ];

    const roleEnv = isPrefill
      ? [
          'export DEEPEP_HCCL_BUFFSIZE=1200',
          'export DEEP_NORMAL_MODE_USE_INT8_QUANT=1',
          'export TASK_QUEUE_ENABLE=2'
        ]
      : [
          'export DEEPEP_HCCL_BUFFSIZE=400',
          'export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=8',
          'export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1',
          'export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1',
          'export TASK_QUEUE_ENABLE=0'
        ];

    const commonFlags = [
      '--model-path /path/to/DeepSeek-V3.2-W8A8',
      `--disaggregation-mode ${roleName}`,
      `--host <${roleName}-node${rank}-ip>`
    ];

    const roleFlags = isPrefill
      ? [
          `--port ${npuServerPort}`,
          `--dist-init-addr <prefill-node${rank}-ip>:5000`,
          '--disaggregation-bootstrap-port 8998',
          '--node-rank 0',
          '--nnodes 1',
          '--tp 16',
          '--ep 16',
          '--watchdog-timeout 9000',
          '--mem-fraction-static 0.73',
          '--disable-radix-cache',
          '--chunked-prefill-size -1',
          '--max-prefill-tokens 68000',
          '--max-running-requests 1',
          '--moe-a2a-backend deepep',
          '--deepep-mode normal',
          '--quantization modelslim',
          '--disaggregation-transfer-backend ascend',
          '--disable-decode-cuda-graph --disable-prefill-cuda-graph',
          '--moe-dense-tp-size 1',
          '--enable-dsa-prefill-context-parallel',
          '--dsa-prefill-cp-mode round-robin-split',
          '--attn-cp-size 16',
          '--speculative-algorithm NEXTN',
          '--speculative-num-steps 1',
          '--speculative-eagle-topk 1',
          '--speculative-num-draft-tokens 2'
        ]
      : [
          `--port ${npuServerPort}`,
          `--dist-init-addr <decode-node${rank}-ip>:5000`,
          '--node-rank 0',
          '--nnodes 1',
          '--tp 16',
          '--enable-dp-attention --dp-size 16',
          '--ep 16',
          '--moe-dense-tp-size 1',
          '--enable-dp-lm-head',
          '--watchdog-timeout 9000',
          '--mem-fraction-static 0.79',
          '--disable-radix-cache',
          '--chunked-prefill-size -1',
          '--max-prefill-tokens 68000',
          '--max-running-requests 32',
          '--cuda-graph-max-bs-decode 4',
          '--moe-a2a-backend deepep',
          '--deepep-mode low_latency',
          '--quantization modelslim',
          '--speculative-algorithm NEXTN',
          '--speculative-num-steps 3',
          '--speculative-eagle-topk 1',
          '--speculative-num-draft-tokens 4',
          '--disaggregation-transfer-backend ascend'
        ];

    const tailFlags = [
      '--reasoning-parser deepseek-v3',
      '--tool-call-parser deepseekv32',
      '--trust-remote-code',
      '--attention-backend ascend',
      '--device npu'
    ];

    const launch = ['python3 -m sglang.launch_server', ...[...commonFlags, ...roleFlags, ...tailFlags].map(f => `  ${f}`)];
    return [...header, ...roleEnv, ''].join('\n') + '\n' + launch.join(' \\\n');
  };

  const generateCommand = (values) => {
    const { hardware, modelname, strategy, reasoningParser, toolcall } = values;

    if (hardware === 'a3') {
      if (modelname !== 'v32') {
        return `# Error: This Ascend A3 recipe covers DeepSeek-V3.2 (W8A8) only\n# Please select "DeepSeek-V3.2" for Model Name`;
      }
      return generateAscendCommand(values);
    }

    const isNvfp4 = modelname === 'v32nvfp4';
    const isMxfp4 = modelname === 'v32mxfp4';
    const isAMD = hardware === 'mi300x' || hardware === 'mi355x';
    const isB300 = hardware === 'b300';
    const isBlackwell = hardware === 'b200' || isB300;

    // Validation: NVFP4 requires Blackwell
    if (isNvfp4 && !isBlackwell) {
      return `# Error: DeepSeek-V3.2-NVFP4 requires NVIDIA B200/B300 (Blackwell) hardware\n# Please select "B200" or "B300" for Hardware Platform or choose a different model`;
    }

    // Validation: MXFP4 requires AMD MI300X/MI355X
    if (isMxfp4 && !isAMD) {
      return `# Error: DeepSeek-V3.2-MXFP4 requires AMD MI300X/MI355X hardware\n# Please select "MI300X" or "MI355X" for Hardware Platform or choose a different model`;
    }

    // Validation: Speciale doesn't support tool calling
    if (modelname === 'v32speciale' && toolcall === 'enabled') {
      return `# Error: DeepSeek-V3.2-Speciale doesn't support tool calling\n# Please select "Disabled" for Tool Call Parser or choose a different model`;
    }

    // Model name mapping
    const modelMap = {
      'v32':         'DeepSeek-V3.2',
      'v32exp':      'DeepSeek-V3.2-Exp',
      'v32speciale': 'DeepSeek-V3.2-Speciale',
      'v32nvfp4':    'DeepSeek-V3.2-NVFP4',
      'v32mxfp4':    'DeepSeek-V3.2-mxfp4'
    };

    let modelFamily;
    if (isNvfp4) modelFamily = 'nvidia';
    else if (isMxfp4) modelFamily = 'amd';
    else modelFamily = 'deepseek-ai';

    const modelName = `${modelFamily}/${modelMap[modelname]}`;

    // NVFP4: fixed config
    if (isNvfp4) {
      let cmd = 'sglang serve \\\n';
      cmd += `  --model-path ${modelName}`;
      cmd += ' \\\n  --tp 4';
      if (isB300) {
        cmd += ' \\\n  --attention-backend flashinfer';
        cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
        cmd += ' \\\n  --cuda-graph-backend-prefill disabled';
        cmd += ' \\\n  --moe-runner-backend flashinfer_cutlass';
        cmd += ' \\\n  --disable-flashinfer-autotune';
      } else {
        cmd += ' \\\n  --quantization modelopt_fp4';
        cmd += ' \\\n  --moe-runner-backend flashinfer_trtllm';
      }
      return cmd;
    }

    // MXFP4: fixed config for AMD
    if (isMxfp4) {
      let cmd = 'sglang serve \\\n';
      cmd += `  --model-path ${modelName}`;
      cmd += ' \\\n  --tp 8';
      cmd += ' \\\n  --trust-remote-code';
      return cmd;
    }

    let cmd = 'sglang serve \\\n';
    cmd += `  --model-path ${modelName}`;

    // Hardware platform specific parameters
    if (isAMD) {
      cmd += ' \\\n  --trust-remote-code';
      cmd += ' \\\n  --dsa-prefill-backend tilelang';
      cmd += ' \\\n  --dsa-decode-backend tilelang';
      cmd += ' \\\n  --cuda-graph-max-bs-decode 64';
    }

    // Strategy configurations
    const strategyArray = Array.isArray(strategy) ? strategy : [];
    const tpSize = 8;
    const dpSize = 8;
    const epSize = 8;
    cmd += ` \\\n  --tp ${tpSize}`;
    if (strategyArray.includes('dp')) {
      cmd += ` \\\n  --attn-dp-size ${dpSize}`;
    }
    if (strategyArray.includes('ep')) {
      cmd += ` \\\n  --ep ${epSize}`;
    }

    // Multi-token prediction (MTP) configuration
    if (strategyArray.includes('mtp')) {
      cmd += ' \\\n  --speculative-algorithm EAGLE';
      cmd += ' \\\n  --speculative-num-steps 3';
      cmd += ' \\\n  --speculative-eagle-topk 1';
      cmd += ' \\\n  --speculative-num-draft-tokens 4';
    }

    if (isB300) {
      cmd += ' \\\n  --attention-backend flashinfer';
      if (!strategyArray.includes('dp') || strategyArray.includes('ep') || strategyArray.includes('mtp')) {
        cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
        cmd += ' \\\n  --cuda-graph-backend-prefill disabled';
      }
    }

    // Add tool-call-parser if enabled (not supported for Speciale)
    if (toolcall === 'enabled' && modelname !== 'v32speciale') {
      if (modelname === 'v32exp') {
        cmd += ' \\\n  --tool-call-parser deepseekv31';
      } else if (modelname === 'v32') {
        cmd += ' \\\n  --tool-call-parser deepseekv32';
      }
    }

    // Add reasoning-parser when enabled
    if (reasoningParser === 'enabled') {
      cmd += ' \\\n  --reasoning-parser deepseek-v3';
    }

    // Add chat-template if tool calling is enabled (only for v32exp)
    if (toolcall === 'enabled' && modelname === 'v32exp') {
      cmd += ' \\\n  --chat-template ./examples/chat_template/tool_chat_template_deepseekv32.jinja';
    }

    return cmd;
  };

  const [values, setValues] = useState(getInitialState);
  const [isDark, setIsDark] = useState(false);

  useEffect(() => {
    const checkDarkMode = () => {
      const html = document.documentElement;
      const isDarkMode = html.classList.contains('dark') ||
                         html.getAttribute('data-theme') === 'dark' ||
                         html.style.colorScheme === 'dark';
      setIsDark(isDarkMode);
    };
    checkDarkMode();
    const observer = new MutationObserver(checkDarkMode);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'data-theme', 'style'] });
    return () => observer.disconnect();
  }, []);

  const handleRadioChange = (optionName, value) => {
    setValues(prev => getUpdatedValues(prev, optionName, value));
  };

  const handleCheckboxChange = (optionName, itemId, isChecked) => {
    setValues(prev => {
      const currentValues = prev[optionName] || [];
      if (isChecked) {
        return { ...prev, [optionName]: [...currentValues, itemId] };
      } else {
        return { ...prev, [optionName]: currentValues.filter(id => id !== itemId) };
      }
    });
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
    modelName: "DeepSeek-V3.2",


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
  return (
    <div style={containerStyle} className="not-prose">
      {Object.entries(options).map(([key, option]) => {
        if (typeof option.condition === 'function' && !option.condition(values)) return null;
        const items = resolveItems(option, values);
        return (
          <div key={key} style={cardStyle}>
            <div style={titleStyle}>{option.title}</div>
            <div style={itemsStyle}>
              {option.type === 'checkbox' ? (
                items.map(item => {
                  const isChecked = (values[option.name] || []).includes(item.id);
                  const isDisabled = item.required || !!item.disabled;
                  return (
                    <label
                      key={item.id}
                      style={{ ...labelBaseStyle, ...(isChecked ? checkedStyle : {}), ...(isDisabled ? { ...disabledStyle, ...(item.required ? {} : {}) } : {}) }}
                      title={item.disabledReason || ''}
                    >
                      <input type="checkbox" checked={isChecked} disabled={isDisabled} onChange={(e) => handleCheckboxChange(option.name, item.id, e.target.checked)} style={{ display: 'none' }} />
                      {item.label}
                      {item.subtitle && <small style={{ ...subtitleStyle, color: isChecked ? 'rgba(255,255,255,0.85)' : 'inherit' }}>{item.subtitle}</small>}
                    </label>
                  );
                })
              ) : (
                items.map(item => {
                  const isChecked = values[option.name] === item.id;
                  const isDisabled = !!item.disabled;
                  return (
                    <label
                      key={item.id}
                      style={{ ...labelBaseStyle, ...(isChecked ? checkedStyle : {}), ...(isDisabled ? disabledStyle : {}) }}
                      title={item.disabledReason || ''}
                    >
                      <input
                        type="radio"
                        name={option.name}
                        value={item.id}
                        checked={isChecked}
                        disabled={isDisabled}
                        onChange={() => !isDisabled && handleRadioChange(option.name, item.id)}
                        style={{ display: 'none' }}
                      />
                      {item.label}
                      {item.subtitle && <small style={{ ...subtitleStyle, color: isChecked ? 'rgba(255,255,255,0.85)' : 'inherit' }}>{item.subtitle}</small>}
                    </label>
                  );
                })
              )}
            </div>
          </div>
        );
      })}
      <div style={cardStyle}>
        <div style={titleStyle}>Run this Command:</div>
        <pre style={commandDisplayStyle}>{generateCommand(values)}</pre>
      </div>
    </div>
  );
