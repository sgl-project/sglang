export const Qwen36Deployment = () => {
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
        { id: 'rtx-spark', label: 'RTX Spark', default: false },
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
      // RTX Spark only has a validated recipe for 35B-A3B NVFP4.
      getDynamicItems: (values) => [
        { id: '35b-a3b', label: '35B-A3B (MoE)', default: true },
        { id: '27b', label: '27B (Dense)', default: false, disabled: values.hardware === 'rtx-spark',
          disabledReason: values.hardware === 'rtx-spark' ? 'Only 35B-A3B NVFP4 is validated on RTX Spark' : '' },
      ],
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      // NVFP4 checkpoints are available for both model sizes on Blackwell (B200/B300).
      // Ascend NPU deployment offers BF16 for both model sizes.
      // RTX Spark only has a validated NVFP4 recipe (35B-A3B).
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
            disabledReason: isXeon ? 'Speculative decoding is not supported on Xeon' : isSpark ? 'Speculative decoding is not validated on RTX Spark' : isArcB ? 'Speculative decoding is not enabled for this BMG recipe' : '' },
        ];
      },
      commandRule: (value, values) => {
        if (value !== 'enabled') return null;
        // Ascend NPU uses the built-in MTP weights via the NEXTN algorithm.
        const algo = values.hardware === 'a3' ? 'NEXTN' : 'EAGLE';
        return `--speculative-algorithm ${algo} \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4`;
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
              disabledReason: 'The validated RTX Spark recipe uses extra_buffer (V2)' },
            { id: 'v2', label: 'V2', default: true },
          ];
        }
        if (mtpEnabled) {
          return [
            { id: 'v1', label: 'V1', default: false, disabled: true },
            { id: 'v2', label: 'V2', default: true },
          ];
        }
        return [
          { id: 'v1', label: 'V1', default: true },
          { id: 'v2', label: 'V2', default: false },
        ];
      },
      commandRule: (value) => value === 'v2' ? '--mamba-radix-cache-strategy extra_buffer' : null,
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

  const [values, setValues] = useState(getInitialState);
  const [isDark, setIsDark] = useState(false);

  useEffect(() => {
    const checkDarkMode = () => {
      const html = document.documentElement;
      const isDarkMode =
        html.classList.contains('dark') ||
        html.getAttribute('data-theme') === 'dark' ||
        html.style.colorScheme === 'dark';
      setIsDark(isDarkMode);
    };
    checkDarkMode();
    const observer = new MutationObserver(checkDarkMode);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class', 'data-theme', 'style'],
    });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    setValues((prev) => {
      const next = { ...prev };
      for (const [key, option] of Object.entries(options)) {
        if (typeof option.getDynamicItems !== 'function') continue;
        const items = option.getDynamicItems(next);
        const current = items.find((item) => item.id === next[key]);
        if (!current || current.disabled) {
          const fallback = items.find((item) => item.default && !item.disabled) || items.find((item) => !item.disabled);
          if (fallback) next[key] = fallback.id;
        }
      }
      return next;
    });
  }, [values.speculative, values.hardware, values.modelSize]);

  const handleRadioChange = (optionName, value) => {
    setValues((prev) => {
      const next = { ...prev, [optionName]: value };
      if (optionName === 'hardware' && value === 'arc_b') {
        next.reasoning = 'disabled';
        next.toolcall = 'disabled';
        next.speculative = 'disabled';
      }
      return next;
    });
  };

  const generateCommand = () => {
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
      mambaCache: speculative === 'enabled' ? 'v2' : values.mambaCache,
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
        cmd += ` \\\n  --speculative-algorithm EAGLE --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`;
      }
      if (adjustedValues.mambaCache === 'v2') {
        cmd += ` \\\n  --mamba-radix-cache-strategy extra_buffer`;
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

  const containerStyle = { maxWidth: '900px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '4px' };
  const cardStyle = { padding: '8px 12px', border: `1px solid ${isDark ? '#323232' : '#e5e5e5'}`, borderLeft: '3px solid #D45D44', borderRadius: '4px', display: 'flex', alignItems: 'center', gap: '12px', background: isDark ? '#242424' : '#ffffff' };
  const titleStyle = { fontSize: '13px', fontWeight: '600', minWidth: '140px', flexShrink: 0, color: isDark ? '#ededed' : 'inherit' };
  const itemsStyle = { display: 'flex', rowGap: '2px', columnGap: '6px', flexWrap: 'wrap', alignItems: 'center', flex: 1 };
  const labelBaseStyle = { padding: '4px 10px', border: `1px solid ${isDark ? '#3f3f3f' : '#d4d4d4'}`, borderRadius: '3px', cursor: 'pointer', display: 'inline-flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', fontWeight: '500', fontSize: '13px', transition: 'all 0.2s', userSelect: 'none', minWidth: '45px', textAlign: 'center', flex: 1, background: isDark ? '#181818' : '#ffffff', color: isDark ? '#ededed' : 'inherit' };
  const checkedStyle = { background: '#D45D44', color: 'white', borderColor: '#D45D44' };
  const disabledStyle = { cursor: 'not-allowed', opacity: 0.4 };
  const commandDisplayStyle = { flex: 1, padding: '12px 16px', background: isDark ? '#141415' : '#f5f5f5', borderRadius: '6px', fontFamily: "'Menlo', 'Monaco', 'Courier New', monospace", fontSize: '12px', lineHeight: '1.5', color: isDark ? '#ededed' : '#171717', whiteSpace: 'pre-wrap', overflowX: 'auto', margin: 0, border: `1px solid ${isDark ? '#323232' : '#e5e5e5'}` };

  return (
    <div style={containerStyle} className="not-prose sg-command-visualizer sg-legacy-plate">
      {Object.entries(options).map(([key, option]) => {
        if (typeof option.condition === 'function' && !option.condition(values)) return null;
        const items = resolveItems(option, values);
        return (
          <div key={key} style={cardStyle}>
            <div style={titleStyle}>{option.title}</div>
            <div style={itemsStyle}>
              {items.map((item) => {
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
                  </label>
                );
              })}
            </div>
          </div>
        );
      })}
      <div style={cardStyle}>
        <div style={titleStyle}>Run this Command:</div>
        <pre style={commandDisplayStyle}>{generateCommand()}</pre>
      </div>
    </div>
  );
};
