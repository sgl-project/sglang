// Migrated from legacy nemotron3-ultra-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  const MODEL_PATHS = {
    bf16: 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16',
    nvfp4: 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4',
  };

  // Verified {model, hardware, tp} combinations. Any tuple not in this list is
  // blocked by `generateCommand` so the UI cannot emit an unvalidated launch.
  // Keep in sync with the "Supported GPUs" section of Nemotron3-Ultra.mdx.
  const VERIFIED_CONFIGS = [
    { model: 'bf16',  hardware: 'h100',  tp: '16', multinode: true },
    { model: 'bf16',  hardware: 'h200',  tp: '16', multinode: true },
    { model: 'bf16',  hardware: 'b200',  tp: '8'  },
    { model: 'bf16',  hardware: 'b300',  tp: '8'  },
    { model: 'nvfp4', hardware: 'b200',  tp: '4'  },
    { model: 'nvfp4', hardware: 'b200',  tp: '8'  },
    { model: 'nvfp4', hardware: 'b300',  tp: '4'  },
    { model: 'nvfp4', hardware: 'b300',  tp: '8'  },
    { model: 'nvfp4', hardware: 'gb200', tp: '4'  },
    { model: 'nvfp4', hardware: 'gb300', tp: '4'  },
  ];

  const findVerified = (model, hardware, tp) =>
    VERIFIED_CONFIGS.find((c) => c.model === model && c.hardware === hardware && c.tp === tp);

  const verifiedHardwareForModel = (model) =>
    [...new Set(VERIFIED_CONFIGS.filter((c) => c.model === model).map((c) => c.hardware))];

  const verifiedTpForModelHardware = (model, hardware) =>
    [...new Set(VERIFIED_CONFIGS.filter((c) => c.model === model && c.hardware === hardware).map((c) => c.tp))];

  // DP attention is verified at dp=2 for BF16, and dp in {2,4,8} for NVFP4. SGLang
  // requires tp_size % attn_dp_size == 0, so dp is capped at both the selected TP and the
  // max verified TP for this model+hardware (whichever is smaller).
  const dpCandidatesForModel = (model) => (model === 'bf16' ? ['2'] : ['2', '4', '8']);

  const maxVerifiedTpForModelHardware = (model, hardware) => {
    const tps = verifiedTpForModelHardware(model, hardware).map(Number);
    return tps.length ? Math.max(...tps) : 0;
  };

  const verifiedDpForModelHardwareTp = (model, hardware, tp) => {
    const cap = Math.min(Number(tp) || 0, maxVerifiedTpForModelHardware(model, hardware));
    return dpCandidatesForModel(model).filter((d) => Number(d) <= cap);
  };

  const options = {
    model: {
      name: 'model',
      title: 'Model',
      items: [
        { id: 'bf16',   label: 'BF16',   default: false },
        { id: 'nvfp4',  label: 'NVFP4',  default: true,  subtitle: 'Blackwell only' },
      ]
    },
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      getDynamicItems: (values) => {
        const supported = new Set(verifiedHardwareForModel(values.model));
        const base = [
          { id: 'h100',  label: 'H100',  default: false },
          { id: 'h200',  label: 'H200',  default: false },
          { id: 'b200',  label: 'B200',  default: true  },
          { id: 'gb200', label: 'GB200', default: false },
          { id: 'b300',  label: 'B300',  default: false },
          { id: 'gb300', label: 'GB300', default: false }
        ];
        return base.map((it) => {
          const ok = supported.has(it.id);
          return {
            ...it,
            disabled: !ok,
            disabledReason: ok ? '' : `${values.model.toUpperCase()} is not verified on ${it.label}`
          };
        });
      }
    },
    tp: {
      name: 'tp',
      title: 'Tensor Parallel (TP)',
      getDynamicItems: (values) => {
        const supported = new Set(verifiedTpForModelHardware(values.model, values.hardware));
        const base = [
          { id: '4',  label: 'TP=4'  },
          { id: '8',  label: 'TP=8'  },
          { id: '16', label: 'TP=16', subtitle: '2-node' }
        ];
        return base.map((it) => {
          const ok = supported.has(it.id);
          return {
            ...it,
            default: ok && supported.size === 1,
            disabled: !ok,
            disabledReason: ok ? '' : `TP=${it.id} is not verified for ${values.model.toUpperCase()} on ${values.hardware.toUpperCase()}`
          };
        });
      }
    },
    ep: {
      name: 'ep',
      title: 'Expert Parallel (EP)',
      items: [
        { id: 'enabled',  label: 'Enabled', subtitle: 'EP = TP' },
        { id: 'disabled', label: 'Disabled', default: true }
      ],
      // This MoE only supports ep_size == 1 or ep_size == tp_size; when on, EP equals TP.
      commandRule: (value, state) => value === 'enabled' ? `--ep ${state.tp}` : null
    },
    dpattention: {
      name: 'dpattention',
      title: 'DP Attention',
      getDynamicItems: (values) => {
        const allowed = new Set(verifiedDpForModelHardwareTp(values.model, values.hardware, values.tp));
        const base = [
          { id: 'disabled', label: 'Disabled', subtitle: 'Low latency',    default: true },
          { id: '2',        label: 'DP=2',      subtitle: 'High throughput' },
          { id: '4',        label: 'DP=4',      subtitle: 'High throughput' },
          { id: '8',        label: 'DP=8',      subtitle: 'High throughput' }
        ];
        return base.map((it) => {
          if (it.id === 'disabled') return it;
          const ok = allowed.has(it.id);
          return {
            ...it,
            disabled: !ok,
            disabledReason: ok ? '' : `DP=${it.id} is not verified for ${values.model.toUpperCase()} on ${values.hardware.toUpperCase()} at TP=${values.tp}`
          };
        });
      },
      // attn_dp_size must divide tp_size; only emit when the selected DP is valid for the current TP.
      commandRule: (value, state) =>
        value && value !== 'disabled' &&
        dpCandidatesForModel(state.model).includes(value) &&
        Number(value) <= Number(state.tp)
          ? `--attn-dp-size ${value}`
          : null
    },
    mtp: {
      name: 'mtp',
      title: 'Multi-token Prediction (MTP)',
      items: [
        { id: 'enabled',  label: 'Enabled',  default: true  },
        { id: 'disabled', label: 'Disabled', default: false }
      ],
      commandRule: (value) => value === 'enabled' ? '--speculative-algorithm EAGLE \\\n  --speculative-num-steps 5 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 6' : null
    },
    kvcache: {
      name: 'kvcache',
      title: 'KV Cache DType',
      items: [
        { id: 'none',     label: 'None',     default: true  },
        { id: 'fp8_e4m3', label: 'fp8_e4m3', default: false },
        { id: 'bf16',     label: 'bf16',     default: false }
      ]
    },
    mambabackend: {
      name: 'mambabackend',
      title: 'Mamba Backend',
      items: [
        { id: 'triton',     label: 'Triton',     subtitle: 'Default', default: true  },
        { id: 'flashinfer', label: 'FlashInfer', subtitle: 'Faster',  default: false }
      ],
      commandRule: (value) => value === 'flashinfer' ? '--mamba-backend flashinfer' : null
    },
    mambassmdtype: {
      name: 'mambassmdtype',
      title: 'Mamba SSM DType',
      items: [
        { id: 'default', label: 'Default', subtitle: 'Model config', default: true  },
        { id: 'float16', label: 'float16', subtitle: 'Less memory',   default: false }
      ],
      commandRule: (value) => value === 'float16' ? '--mamba-ssm-dtype float16' : null
    },
    mambastochasticrounding: {
      name: 'mambastochasticrounding',
      title: 'Mamba Stochastic Rounding',
      items: [
        { id: 'disabled', label: 'Disabled', default: true  },
        { id: 'enabled',  label: 'Enabled',  subtitle: 'FP16 SSM' }
      ],
      commandRule: (value, state) =>
        value === 'enabled' && state.mambassmdtype === 'float16'
          ? '--enable-mamba-cache-stochastic-rounding'
          : null
    },
    thinking: {
      name: 'thinking',
      title: 'Reasoning Parser',
      items: [
        { id: 'enabled',  label: 'Enabled',  default: true  },
        { id: 'disabled', label: 'Disabled', default: false }
      ],
      commandRule: (value) => value === 'enabled' ? '--reasoning-parser nemotron_3' : null
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'enabled',  label: 'Enabled',  default: true  },
        { id: 'disabled', label: 'Disabled', default: false }
      ],
      commandRule: (value) => value === 'enabled' ? '--tool-call-parser qwen3_coder' : null
    }
  };

  const renderVerifiedMatrix = () => {
    const byModel = {};
    for (const c of VERIFIED_CONFIGS) {
      (byModel[c.model] ||= []).push(c);
    }
    return Object.entries(byModel)
      .map(([m, cs]) => {
        const lines = cs.map((c) => {
          const node = c.multinode ? ', 2-node' : '';
          return `#     - ${c.hardware.toUpperCase()} @ TP=${c.tp}${node}`;
        });
        return `#   ${m.toUpperCase()}:\n${lines.join('\n')}`;
      })
      .join('\n');
  };

  const generateCommand = (values) => {
    const { tp, kvcache, model, hardware } = values;
    const cfg = findVerified(model, hardware, tp);

    // Block any combination that is not in the verified support matrix.
    if (!cfg) {
      return [
        `# ERROR: ${model.toUpperCase()} on ${hardware.toUpperCase()} with TP=${tp} is not a verified configuration.`,
        `# The launch command has been suppressed to avoid running an unvalidated setup.`,
        `#`,
        `# Verified configurations:`,
        renderVerifiedMatrix(),
      ].join('\n');
    }

    const modelPath = MODEL_PATHS[model] || MODEL_PATHS['bf16'];

    let cmd = `python3 -m sglang.launch_server \\\n`;
    cmd += `  --model-path ${modelPath} \\\n`;
    cmd += `  --trust-remote-code \\\n`;
    cmd += `  --tp ${tp} \\\n`;

    for (const [key, option] of Object.entries(options)) {
      if (option.commandRule) {
        const rule = option.commandRule(values[key], values);
        if (rule) {
          cmd += `  ${rule} \\\n`;
        }
      }
    }

    cmd += `  --mamba-radix-cache-strategy extra_buffer \\\n`;
    if (['b200', 'gb200', 'b300', 'gb300'].includes(hardware)) {
      cmd += `  --attention-backend trtllm_mha \\\n`;
    }

    if (kvcache && kvcache !== 'none') {
      cmd += `  --kv-cache-dtype ${kvcache} \\\n`;
    }

    if (cfg.multinode) {
      cmd += `  --dist-init-addr <head-node-ip>:5000 \\\n`;
      cmd += `  --nnodes 2 \\\n`;
      cmd += `  --node-rank <0|1> \\\n`;
    }

    cmd = cmd.trimEnd();
    if (cmd.endsWith('\\')) {
      cmd = cmd.slice(0, -1).trimEnd();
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
      const items = option.getDynamicItems
        ? option.getDynamicItems(initialState)
        : option.items || [];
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

  

  return {
    modelName: "NVIDIA Nemotron3-Ultra",
    
    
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
