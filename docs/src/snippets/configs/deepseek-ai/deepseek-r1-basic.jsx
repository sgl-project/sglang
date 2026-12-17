// Migrated from legacy deepseek-r1-basic-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'h100', label: 'H100', default: false },
        { id: 'h200', label: 'H200', default: false },
        { id: 'b200', label: 'B200', default: true },
        { id: 'b300', label: 'B300', default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'xeon', label: 'XEON', default: false },
        { id: 'ascend-a3', label: 'Ascend A3', default: false },
      ],
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      getDynamicItems: (values) => {
        if (values.hardware === 'ascend-a3') {
          return [{ id: 'w4a8', label: 'W4A8', subtitle: 'ModelSlim', default: true }];
        }
        const isXeon = values.hardware === 'xeon';
        const fp4Disabled = values.hardware === 'h100' || values.hardware === 'mi300x' || isXeon;
        return [
          { id: 'fp8', label: 'FP8', default: true },
          {
            id: 'fp4',
            label: 'FP4',
            default: false,
            disabled: fp4Disabled,
            disabledReason: isXeon
              ? 'Intel Xeon CPUs do not support FP4 quantization'
              : 'H100 and MI300X only support FP8 quantization',
          },
          {
            id: 'int8',
            label: 'INT8',
            default: false,
            disabled: !isXeon,
            disabledReason: 'INT8 is only available when Intel Xeon hardware is selected',
          },
        ];
      },
    },
    deployshape: {
      name: 'deployshape',
      title: 'A3 deployment',
      condition: (values) => values.hardware === 'ascend-a3',
      items: [
        { id: 'colocated', label: '1×A3, PD co-located', default: true },
        { id: 'pd2node', label: '2×A3, PD disaggregated', default: false },
      ],
    },
    ascendRole: {
      name: 'ascendRole',
      title: 'PD role',
      condition: (values) => values.hardware === 'ascend-a3' && values.deployshape === 'pd2node',
      items: [
        { id: 'prefill', label: 'Prefill', default: true },
        { id: 'decode', label: 'Decode', default: false },
        { id: 'router', label: 'Router', default: false },
      ],
    },
    strategy: {
      name: 'strategy',
      title: 'Deployment Strategy',
      condition: (values) => values.hardware !== 'ascend-a3',
      type: 'checkbox',
      items: [
        { id: 'tp', label: 'TP', subtitle: 'Tensor Parallel', default: true, required: true },
        { id: 'dp', label: 'DP', subtitle: 'Data Parallel', default: false },
        { id: 'ep', label: 'EP', subtitle: 'Expert Parallel', default: false, disabledWhen: (v) => v.hardware === 'xeon', disabledReason: 'Intel Xeon CPUs only support Tensor Parallel (TP)' },
        { id: 'mtp', label: 'MTP', subtitle: 'Multi-token Prediction', default: false, disabledWhen: (v) => v.hardware === 'xeon', disabledReason: 'Intel Xeon CPUs do not support Multi-token Prediction' },
      ],
    },
    thinking: {
      name: 'thinking',
      title: 'Reasoning Parser',
      condition: (values) => values.hardware !== 'ascend-a3',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false },
      ],
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      condition: (values) => values.hardware !== 'ascend-a3',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false },
      ],
    },
  };

  const resolveItems = (option, values) =>
    typeof option.getDynamicItems === 'function' ? option.getDynamicItems(values) : option.items;

  const getInitialState = () => {
    const initialState = {};
    for (const [key, option] of Object.entries(options)) {
      if (option.type === 'checkbox') {
        initialState[key] = (option.items || [])
          .filter((item) => item.default)
          .map((item) => item.id);
        continue;
      }

      const items = resolveItems(option, initialState) || [];
      const fallback =
        items.find((item) => item.default && !item.disabled) ||
        items.find((item) => !item.disabled) ||
        items[0];
      initialState[key] = fallback ? fallback.id : '';
    }
    return initialState;
  };

  // Measured A3 recipes; see the Cookbook for results and validation limits.
  const ascendA3ReferenceFlags = {
  "prefill": [
    "--model-path \"$MODEL_PATH\"",
    "--disaggregation-mode prefill",
    "--host \"<prefill-ip>\"",
    "--port 30000",
    "--disaggregation-bootstrap-port 8998",
    "--node-rank 0",
    "--nnodes 1",
    "--tp-size 16",
    "--mem-fraction-static 0.8",
    "--quantization modelslim",
    "--max-running-requests 32",
    "--context-length 8192",
    "--disable-radix-cache",
    "--chunked-prefill-size 20480",
    "--max-prefill-tokens 20480",
    "--moe-a2a-backend deepep",
    "--deepep-mode normal",
    "--speculative-algorithm NEXTN",
    "--speculative-num-steps 1",
    "--speculative-eagle-topk 1",
    "--speculative-num-draft-tokens 2",
    "--attn-dp-size 8",
    "--disable-shared-experts-fusion",
    "--dtype bfloat16",
    "--reasoning-parser deepseek-r1",
    "--tool-call-parser deepseekv3",
    "--max-total-tokens 80000",
    "--disaggregation-transfer-backend ascend",
    "--trust-remote-code",
    "--attention-backend ascend",
    "--device npu"
  ],
  "decode": [
    "--model-path \"$MODEL_PATH\"",
    "--disaggregation-mode decode",
    "--host \"<decode-ip>\"",
    "--port 30000",
    "--nnodes 1",
    "--tp-size 16",
    "--attn-dp-size 16",
    "--mem-fraction-static 0.9",
    "--max-running-requests 416",
    "--quantization modelslim",
    "--moe-a2a-backend deepep",
    "--deepep-mode low_latency",
    "--enable-dp-lm-head",
    "--cuda-graph-bs-decode 2 4 6 8 10 12 14 16 18 20 22 24 26",
    "--watchdog-timeout 9000",
    "--context-length 8192",
    "--speculative-algorithm NEXTN",
    "--speculative-num-steps 2",
    "--speculative-eagle-topk 1",
    "--speculative-num-draft-tokens 3",
    "--disable-shared-experts-fusion",
    "--dtype bfloat16",
    "--tokenizer-worker-num 4",
    "--load-balance-method round_robin",
    "--reasoning-parser deepseek-r1",
    "--tool-call-parser deepseekv3",
    "--max-total-tokens 145792",
    "--disaggregation-transfer-backend ascend",
    "--trust-remote-code",
    "--attention-backend ascend",
    "--device npu"
  ],
  "colocated": [
    "--model-path \"$MODEL_PATH\"",
    "--enable-prefill-delayer",
    "--prefill-delayer-max-delay-passes 200",
    "--host 127.0.0.1",
    "--port 30000",
    "--tp-size 16",
    "--trust-remote-code",
    "--attention-backend ascend",
    "--device npu",
    "--quantization modelslim",
    "--watchdog-timeout 9000",
    "--cuda-graph-bs-decode 4 8 12 14",
    "--mem-fraction-static 0.9",
    "--max-running-requests 224",
    "--context-length 8188",
    "--disable-radix-cache",
    "--chunked-prefill-size 65536",
    "--max-prefill-tokens 3000",
    "--moe-a2a-backend deepep",
    "--deepep-mode auto",
    "--attn-dp-size 16",
    "--enable-dp-lm-head",
    "--speculative-algorithm NEXTN",
    "--speculative-num-steps 3",
    "--speculative-eagle-topk 1",
    "--speculative-num-draft-tokens 4",
    "--dtype bfloat16",
    "--reasoning-parser deepseek-r1",
    "--tool-call-parser deepseekv3",
    "--max-total-tokens 100000"
  ]
};
  const ascendA3Environment = {
  "colocated": {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "SGLANG_NPU_USE_MLAPO": "1",
    "SGLANG_USE_FIA_NZ": "1",
    "STREAMS_PER_DEVICE": "32",
    "DEEPEP_HCCL_BUFFSIZE": "2000",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "1024",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "10",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "72",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1"
  },
  "prefill": {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "SGLANG_NPU_USE_MLAPO": "1",
    "SGLANG_USE_FIA_NZ": "1",
    "STREAMS_PER_DEVICE": "32",
    "ENABLE_MOE_NZ": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "DEEPEP_HCCL_BUFFSIZE": "4000",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "TASK_QUEUE_ENABLE": "2"
  },
  "decode": {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "SGLANG_NPU_USE_MLAPO": "1",
    "SGLANG_USE_FIA_NZ": "1",
    "STREAMS_PER_DEVICE": "32",
    "ENABLE_MOE_NZ": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "DEEPEP_HCCL_BUFFSIZE": "800",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "78",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "TASK_QUEUE_ENABLE": "1"
  }
};

  // Pack words onto lines of at most `width` characters; a word is never split.
  const packWords = (words, first, rest, width, tail) => {
    const out = [];
    let line = first;
    let empty = true;
    words.forEach((word) => {
      const candidate = empty ? line + word : `${line} ${word}`;
      if (!empty && candidate.length + tail.length > width) {
        out.push(line + tail);
        line = rest + word;
      } else {
        line = candidate;
      }
      empty = false;
    });
    out.push(line);
    return out;
  };

  const generateAscendA3Command = (values) => {
    if (values.quantization !== 'w4a8') {
      return '# Select ModelSlim W4A8 for Ascend A3.';
    }
    if (!['colocated', 'pd2node'].includes(values.deployshape)) {
      return '# Select one A3 deployment scenario.';
    }
    const role = values.deployshape === 'colocated' ? 'colocated' : values.ascendRole;
    if (!['colocated', 'prefill', 'decode', 'router'].includes(role)) {
      return '# Select Prefill, Decode, or Router.';
    }
    const lines = ['# Ascend A3 ModelSlim W4A8: replace the <...> placeholders and the model path.'];
    if (role === 'router') {
      lines.push(
        'MODEL_PATH="/path/to/DeepSeek-R1-0528-w4a8"',
        ...packWords(
          ['--model-id "$MODEL_PATH"', '--no-tokenizer',
            '--worker-urls "http://<prefill-ip>:30000" "http://<decode-ip>:30000"',
            '--host 127.0.0.1', '--port 6688'],
          'sgl-router ', '  ', 80, ' \\',
        ),
      );
      return lines.join('\n');
    }
    lines.push(
      'MODEL_PATH="/path/to/DeepSeek-R1-0528-w4a8"',
      'export HCCL_SOCKET_IFNAME=<network-interface> GLOO_SOCKET_IFNAME=<network-interface>',
    );
    if (role !== 'colocated') {
      lines.push(
        'export ASCEND_MF_STORE_URL="tcp://<prefill-ip>:24670"',
      );
    }
    lines.push(
      'source /usr/local/Ascend/ascend-toolkit/set_env.sh',
      'source /usr/local/Ascend/nnal/atb/set_env.sh',
      'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING',
      ...packWords(
        Object.entries(ascendA3Environment[role]).map(([key, value]) => `${key}=${value}`),
        'export ', 'export ', 80, '',
      ),
      ...packWords(ascendA3ReferenceFlags[role], 'python3 -m sglang.launch_server ', '  ', 80, ' \\'),
    );
    return lines.join('\n');
  };

  const generateCommand = (values) => {
    if (values.hardware === 'ascend-a3') return generateAscendA3Command(values);
    const { hardware, quantization, strategy, thinking, toolcall } = values;
    const strategyValues = Array.isArray(strategy) ? strategy : [];

    if ((hardware === 'h100' || hardware === 'mi300x') && quantization === 'fp4') {
      return '# Error: H100 and MI300X only support FP8 quantization';
    }

    const isXeon = hardware === 'xeon';
    const modelPath =
      quantization === 'fp4'
        ? 'nvidia/DeepSeek-R1-0528-FP4-v2'
        : quantization === 'int8'
        ? 'Conexis/DeepSeek-R1-0528-Channel-INT8'
        : 'deepseek-ai/DeepSeek-R1-0528';

    const notes = [];
    let command = 'python3 -m sglang.launch_server \\\n';
    command += `  --model-path ${modelPath}`;

    if (strategyValues.includes('tp')) {
      command += isXeon ? ' \\\n  --tp 6' : ' \\\n  --tp 8';
    }
    if (strategyValues.includes('dp')) {
      if(!isXeon) {
        command += ' \\\n  --attn-dp-size 8';
      }
      else {
        command += ' \\\n  --attn-dp-size 6';
      }
    }
    if (strategyValues.includes('ep')) {
      command += ' \\\n  --ep 8';
    }
    if (strategyValues.includes('mtp')) {
      command +=
        ' \\\n  --speculative-algorithm EAGLE' +
        ' \\\n  --speculative-num-steps 3' +
        ' \\\n  --speculative-eagle-topk 1' +
        ' \\\n  --speculative-num-draft-tokens 4';
    }

    if (!isXeon) {
      notes.push('# Optional: --enable-symm-mem improves performance, but may be unstable');
      command += ' \\\n  --enable-symm-mem';
    }

    if (hardware === 'b200' || (hardware === 'mi355x' && quantization === 'fp8')) {
      notes.push('# Optional: --kv-cache-dtype fp8_e4m3 enables FP8 KV cache and FP8 attention kernels');
      command += ' \\\n  --kv-cache-dtype fp8_e4m3';
    }

    if (hardware === 'b300') {
      command += ' \\\n  --kv-cache-dtype fp8_e4m3';
      command += ' \\\n  --attention-backend flashinfer';
      command += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
      if (quantization === 'fp4') {
        command += ' \\\n  --moe-runner-backend flashinfer_cutlass';
      }
      if (quantization === 'fp4' || strategyValues.includes('mtp')) {
        command += ' \\\n  --mem-fraction-static 0.85';
      }
    }

    if (isXeon) {
      command += ' \\\n  --device cpu \\\n  --disable-overlap-schedule';
      if (quantization === 'int8') {
        command += ' \\\n  --quantization w8a8_int8';
      }
    }

    if (thinking === 'enabled') {
      command += ' \\\n  --reasoning-parser deepseek-r1';
    }
    if (toolcall === 'enabled') {
      command +=
        ' \\\n  --tool-call-parser deepseekv3' +
        ' \\\n  --chat-template examples/chat_template/tool_chat_template_deepseekr1.jinja';
    }

    return notes.length ? `${notes.join('\n')}\n${command}` : command;
  };

  const getUpdatedValues = (prev, optionName, value) => {
    const next = { ...prev, [optionName]: value };
    if (optionName === 'hardware') {
      const quantizationItems = resolveItems(options.quantization, next);
      const current = quantizationItems.find((item) => item.id === next.quantization);
      if (!current || current.disabled) {
        const fallback =
          quantizationItems.find((item) => item.default && !item.disabled) ||
          quantizationItems.find((item) => !item.disabled);
        if (fallback) {
          next.quantization = fallback.id;
        }
      }
    }
    if (optionName === 'hardware') {
      if (next.hardware === 'xeon') {
        next.quantization = 'int8';
      } else if (next.quantization === 'int8') {
        next.quantization = 'fp8';
      }
    }
    const strategyItems = options.strategy.items || [];
    const currentStrategy = Array.isArray(next.strategy) ? next.strategy : [];
    next.strategy = currentStrategy.filter((id) => {
      const item = strategyItems.find((s) => s.id === id);
      if (!item) {
        return false;
      }
      if (typeof item.disabledWhen === 'function' && item.disabledWhen(next)) {
        return false;
      }
      return true;
    });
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
    modelName: "DeepSeek-R1",
    pickerId: "basic",
    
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
