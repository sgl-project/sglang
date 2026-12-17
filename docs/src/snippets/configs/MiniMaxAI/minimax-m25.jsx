// Migrated from legacy minimax-m25-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  const modelFamily = 'MiniMaxAI';
  const isAscend = (values) => values.hardware === 'a2' || values.hardware === 'a3';
  const parserItems = (values) => [
    { id: 'disabled', label: 'Disabled', default: true, disabled: isAscend(values) },
    { id: 'enabled', label: 'Enabled', default: false, disabled: isAscend(values) }
  ];

  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h200', label: 'H200', default: true },
        { id: 'b200', label: 'B200', default: false },
        { id: 'a100', label: 'A100', default: false },
        { id: 'h100', label: 'H100', default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'a2', label: 'Ascend A2', description: '8 × 910B4 / 32 GiB per device. The fixed single-request configuration is verified.', default: false },
        { id: 'a3', label: 'Ascend A3', description: '8 cards / 16 dies, W8A8 + EAGLE3. Verified on A3 hardware.', default: false },
        { id: 'xeon', label: 'XEON', default: false }
      ]
    },
    gpuCount: {
      name: 'gpuCount',
      title: 'GPU Count',
      getTitle: (values) => isAscend(values) ? 'NPU Card Count' : 'GPU Count',
      getValue: (values) => isAscend(values) ? '8gpu' : values.gpuCount,
      getDynamicItems: (values) => {
        if (isAscend(values)) return [
          { id: '2gpu', label: '2', disabled: true },
          { id: '4gpu', label: '4', disabled: true },
          { id: '8gpu', label: '8', disabled: true }
        ];
        const isAMD = values.hardware === 'mi300x' || values.hardware === 'mi325x' || values.hardware === 'mi355x';
        if (values.hardware === 'xeon') {
          return [{ id: 'tp6', label: 'TP=6', default: true, disabled: true }];
        }
        return [
          {
            id: '2gpu',
            label: '2',
            default: isAMD,
            disabled: !isAMD
          },
          {
            id: '4gpu',
            label: '4',
            default: !isAMD,
            disabled: false
          },
          {
            id: '8gpu',
            label: '8',
            default: false,
            disabled: false
          }
        ];
      }
    },
    thinking: {
      name: 'thinking',
      title: 'Thinking Capabilities',
      getValue: (values) => isAscend(values) ? 'enabled' : values.thinking,
      getDynamicItems: parserItems,
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ],
      commandRule: (value) => value === 'enabled' ? '--reasoning-parser minimax-append-think' : null
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      getValue: (values) => isAscend(values) ? 'enabled' : values.toolcall,
      getDynamicItems: parserItems,
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ],
      commandRule: (value) => value === 'enabled' ? '--tool-call-parser minimax-m2' : null
    },
    ascendPreset: {
      name: 'ascendPreset',
      title: 'A3 Configuration',
      condition: () => false,
      items: [
        {
          id: '8p-in3k5-out1k5',
          label: '1 node / 8 cards / 16 dies',
          subtitle: 'PD co-located, W8A8 + EAGLE3, 3.5k input / 1.5k output',
          default: true
        }
      ]
    },
    modelPath: {
      name: 'modelPath',
      title: 'W8A8 Model Directory',
      type: 'text',
      default: '/models/MiniMax-M2.5-w8a8-QuaRot',
      condition: (values) => values.hardware === 'a3' || values.hardware === 'a2'
    },
    tokenizerPath: {
      name: 'tokenizerPath',
      title: 'Tokenizer Directory',
      type: 'text',
      default: '/models/MiniMax-M2.5-w8a8-QuaRot',
      condition: (values) => values.hardware === 'a2'
    },
    draftModelPath: {
      name: 'draftModelPath',
      title: 'EAGLE3 Directory',
      type: 'text',
      default: '/models/MiniMax-M2.5-eagel-model-0318',
      condition: (values) => values.hardware === 'a3'
    },
    networkInterface: {
      name: 'networkInterface',
      title: 'HCCL / Gloo Interface',
      type: 'text',
      default: 'lo',
      condition: (values) => values.hardware === 'a3'
    }
  };

  const generateCommand = (values) => {
    const { hardware, gpuCount, thinking, toolcall } = values;

    if (hardware === 'a2') {
      const { modelPath, tokenizerPath } = values;
      const isAbsolutePath = (path) => typeof path === 'string' && path.startsWith('/') && !/[\u0000-\u001f\u007f]/.test(path);
      if (!isAbsolutePath(modelPath) || !isAbsolutePath(tokenizerPath)) {
        return '# Enter absolute model and tokenizer directory paths inside the container.';
      }
      const shellQuote = (value) => "'" + value.replace(/'/g, "'\\''") + "'";
      const environment = [
        '# Ascend A2: 8 x 910B4, 32 GiB per device, single-request verified configuration',
        '# Complete the A2 prerequisites in this guide before launching.',
        '# Observed KV pool: 4096 tokens; synthetic input up to 3500 + 128 output tested.',
        '# Tool-call parser configured; tool calling has not been tested.',
        `MODEL_PATH=${shellQuote(modelPath)}`,
        `TOKENIZER_PATH=${shellQuote(tokenizerPath)}`,
        'export HCCL_BUFFSIZE=128',
        'export OMP_NUM_THREADS=1',
        'export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True',
        ''
      ];
      const launch = [
        'python -m sglang.launch_server',
        '    --model-path "$MODEL_PATH"',
        '    --tokenizer-path "$TOKENIZER_PATH"',
        '    --device npu --tp-size 8 --quantization modelslim --dtype bfloat16',
        '    --reasoning-parser minimax',
        '    --tool-call-parser minimax-m2',
        '    --host 127.0.0.1 --port 31216',
        '    --context-length 4096 --max-running-requests 1',
        '    --chunked-prefill-size 128 --max-prefill-tokens 4096',
        '    --mem-fraction-static 0.96 --max-total-tokens 4096',
        '    --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache'
      ];
      return environment.join('\n') + '\n' + launch.join(' \\\n');
    }

    if (hardware === 'a3') {
      const { ascendPreset, modelPath, draftModelPath, networkInterface } = values;
      if (ascendPreset !== '8p-in3k5-out1k5') {
        return '# Select the A3 configuration: 1 node / 8 cards / 16 dies.';
      }
      const isAbsolutePath = (path) => typeof path === 'string' && path.startsWith('/') && !/[\u0000-\u001f\u007f]/.test(path);
      if (!isAbsolutePath(modelPath) || !isAbsolutePath(draftModelPath)) {
        return '# Enter absolute paths to both model directories inside the container.';
      }
      if (typeof networkInterface !== 'string' || !/^[a-zA-Z0-9_.:-]+$/.test(networkInterface)) {
        return '# Enter a valid network interface name from ip -brief address.';
      }
      const shellQuote = (value) => "'" + value.replace(/'/g, "'\\''") + "'";
      const environment = [
        '# Ascend A3: 1 node / 8 cards / 16 dies, PD co-located',
        '# Complete the Ascend prerequisites in this guide before launching.',
        `MODEL_PATH=${shellQuote(modelPath)}`,
        `DRAFT_MODEL_PATH=${shellQuote(draftModelPath)}`,
        'export PYTHONPATH="${DRAFT_MODEL_PATH}${PYTHONPATH:+:${PYTHONPATH}}"',
        '',
        'unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING',
        'source /usr/local/Ascend/ascend-toolkit/set_env.sh',
        'source /usr/local/Ascend/nnal/atb/set_env.sh',
        '',
        'export ASCEND_USE_FIA=1',
        'export DEEPEP_HCCL_BUFFSIZE=1024',
        `export GLOO_SOCKET_IFNAME=${shellQuote(networkInterface)}`,
        `export HCCL_SOCKET_IFNAME=${shellQuote(networkInterface)}`,
        'export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True',
        'export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=204800',
        'export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1',
        'export SGLANG_EXTERNAL_MODEL_PACKAGE=custom_eagle3',
        'export SGLANG_SET_CPU_AFFINITY=1',
        'export STREAMS_PER_DEVICE=32',
        'export TASK_QUEUE_ENABLE=1',
        ''
      ];
      const launch = [
        'python3 -m sglang.launch_server',
        '    --model-path "$MODEL_PATH"',
        '    --host 127.0.0.1 --port 6688',
        '    --tp-size 16',
        '    --attn-dp-size 16',
        '    --mem-fraction-static 0.75',
        '    --max-running-requests 320',
        '    --disable-radix-cache',
        '    --reasoning-parser minimax-append-think',
        '    --tool-call-parser minimax-m2',
        '    --prefill-delayer-max-delay-passes 500',
        '    --enable-prefill-delayer',
        '    --chunked-prefill-size 196608',
        '    --max-prefill-tokens 8192',
        '    --cuda-graph-bs-decode 1 2 4 8 12 16 20',
        '    --moe-a2a-backend ascend_fuseep',
        '    --fuseep-mode 2',
        '    --quantization modelslim',
        '    --speculative-algorithm EAGLE3',
        '    --speculative-draft-model-path "$DRAFT_MODEL_PATH"',
        '    --speculative-num-steps 3',
        '    --speculative-eagle-topk 1',
        '    --speculative-num-draft-tokens 4',
        '    --speculative-draft-model-quantization unquant',
        '    --dtype bfloat16',
        '    --device npu'
      ];
      return environment.join('\n') + '\n' + launch.join(' \\\n');
    }

    const isAMD = hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x';
    const isXeon = hardware === 'xeon';
    if (gpuCount === '2gpu' && !isAMD) {
      return '# Please select compatible hardware\n# 2-GPU requires AMD MI300X/MI325X/MI355X';
    }

    const modelName = `${modelFamily}/MiniMax-M2.5`;

    const isBlackwell = hardware === 'b200';
    const useAllreduceFusion = hardware === 'h200' || hardware === 'b200';

    let cmd = '';
    if (useAllreduceFusion) {
      cmd += 'SGLANG_USE_FUSED_PARALLEL_QKNORM=1 \\\n';
    }
    cmd += 'python -m sglang.launch_server \\\n';
    cmd += `  --model-path ${modelName}`;

    if (isXeon) {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
      cmd += ` \\\n  --tp 6`;
    } else if (gpuCount === '8gpu') {
      cmd += ` \\\n  --tp 8`;
      cmd += ` \\\n  --ep 8`;
    } else if (gpuCount === '4gpu') {
      cmd += ` \\\n  --tp 4`;
      if (isAMD) {
        cmd += ` \\\n  --ep 4`;
      }
    } else if (gpuCount === '2gpu') {
      cmd += ` \\\n  --tp 2`;
      if (isAMD) {
        cmd += ` \\\n  --ep 2`;
      }
    }

    if (toolcall === 'enabled') {
      cmd += ` \\\n  --tool-call-parser minimax-m2`;
    }

    if (thinking === 'enabled') {
      cmd += ` \\\n  --reasoning-parser minimax-append-think`;
    }

    cmd += ` \\\n  --trust-remote-code`;
    cmd += ` \\\n  --mem-fraction-static 0.85`;

    if (isXeon) {
      cmd += ` \\\n  --dtype bfloat16`;
    }

    if (isBlackwell) {
      cmd += ` \\\n  --moe-runner-backend flashinfer_trtllm_routed`;
      cmd += ` \\\n  --fp8-gemm-backend flashinfer_trtllm`;
      cmd += ` \\\n  --dtype bfloat16`;
    }

    if (useAllreduceFusion) {
      cmd += ` \\\n  --flashinfer-allreduce-fusion-backend auto`;
    }

    if (isAMD) {
      cmd += ` \\\n  --kv-cache-dtype fp8_e4m3`;
      cmd += ` \\\n  --attention-backend triton`;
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
      if (option.type === 'text') {
        initialState[key] = option.default || '';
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
          } else if (innerOption.type === 'text') {
            defaultValues[innerKey] = innerOption.default || '';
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

  const getUpdatedValues = (previous, optionName, value) => {
    if (isAscend(previous) && ['gpuCount', 'thinking', 'toolcall'].includes(optionName)) return previous;
    if (previous.hardware === 'xeon' && optionName === 'gpuCount') return previous;
    const next = { ...previous, [optionName]: value };
    if (optionName === 'hardware' && value !== 'a3' && value !== 'a2') {
      const items = options.gpuCount.getDynamicItems(next);
      if (!items.some((item) => item.id === next.gpuCount && !item.disabled)) {
        next.gpuCount = (items.find((item) => item.default && !item.disabled) || items[0]).id;
      }
    }
    return next;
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

  const applyLegacyRadio = (optionName, value, prev) => ((prev) => getUpdatedValues(prev, optionName, value))(prev);

  return {
    modelName: "MiniMax-M2.5",
    
    
    supportedHardware,
    hardware,
    runModes: ["python"],
    defaultSelection: fromLegacy(initLegacy),
    matchDims,
    cells: [],
    note: (sel) => isAscend(toLegacy(sel)) ? "Card count and parsers are fixed by this preset. Enabled indicates parser configuration, and tool calling has not been validated." : null,
    normalizeSelection: (next, dimId, nextVal, prev) => {
      const prevLegacy = toLegacy(prev || next);
      let vals = toLegacy(next);
      if (dimId) {
        const legacyDim = dimId === "hw" ? "hardware" : dimId;
        vals = getUpdatedValues(prevLegacy, legacyDim, nextVal);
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
