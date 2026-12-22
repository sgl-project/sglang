export const Qwen3VLDeployment = () => {
  // Config options
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'b200', label: 'B200', default: true },
        { id: 'b300', label: 'B300', default: false },
        { id: 'h100', label: 'H100', default: false },
        { id: 'h200', label: 'H200', default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'xeon', label: 'XEON', default: false },
        { id: 'arc_b', label: 'BMG', default: false },
        { id: 'ascend_a3', label: 'A3 Series', default: false }
      ]
    },
    modelsize: {
      name: 'modelsize',
      title: 'Model Size',
      items: [
        { id: '235b', label: '235B', subtitle: 'MOE', default: true },
        { id: '30b', label: '30B', subtitle: 'MOE', default: false },
        { id: '32b', label: '32B', subtitle: 'Dense', default: false },
        { id: '8b', label: '8B', subtitle: 'Dense', default: false },
        { id: '4b', label: '4B', subtitle: 'Dense', default: false },
        { id: '2b', label: '2B', subtitle: 'Dense', default: false }
      ]
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      items: [
        { id: 'bf16', label: 'BF16', default: true },
        { id: 'fp8', label: 'FP8', default: false }
      ]
    },
    thinking: {
      name: 'thinking',
      title: 'Thinking Capabilities',
      items: [
        { id: 'instruct', label: 'Instruct', default: true },
        { id: 'thinking', label: 'Thinking', default: false }
      ]
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ]
    }
  };

  // Model configurations
  const modelConfigs = {
    '235b': {
      baseName: '235B-A22B',
      isMOE: true,
      h100: { tp: 8, ep: 0, bf16: true, fp8: true },
      h200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b300: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 8, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 6, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 16, ep: 0, bf16: true, fp8: false }
    },
    '30b': {
      baseName: '30B-A3B',
      isMOE: true,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '32b': {
      baseName: '32B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 6, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '8b': {
      baseName: '8B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '4b': {
      baseName: '4B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true },
      ascend_a3: { tp: 4, ep: 0, bf16: true, fp8: false }
    },
    '2b': {
      baseName: '2B',
      isMOE: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: false },
      ascend_a3: { tp: 2, ep: 0, bf16: true, fp8: false }
    }
  };

  // Per-hardware capability tables: the model sizes, quantizations and thinking
  // editions a restricted platform supports. Hardware absent here accepts every option.
  const hardwareModels = {
    arc_b: {
      '8b': { bf16: true, fp8: true, thinking: ['thinking'] },
      '4b': { bf16: true, fp8: true, thinking: ['instruct', 'thinking'] },
      '2b': { bf16: true, fp8: false, thinking: ['thinking'] }
    },
    ascend_a3: {
      '235b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '30b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '32b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '8b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '4b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] },
      '2b': { bf16: true, fp8: false, thinking: ['instruct', 'thinking'] }
    }
  };

  // Model size a restricted platform falls back to when the current one is unsupported.
  const hardwareFallbackModel = { arc_b: '4b' };

  const getDisplayOptions = (values) => {
    const displayOptions = { ...options };
    const supported = hardwareModels[values.hardware];
    if (supported) {
      const selectedModel = supported[values.modelsize];
      displayOptions.modelsize = {
        ...options.modelsize,
        items: options.modelsize.items.map(item => ({
          ...item,
          disabled: !supported[item.id]
        }))
      };
      displayOptions.quantization = {
        ...options.quantization,
        items: options.quantization.items.map(item => ({
          ...item,
          disabled: !selectedModel || !selectedModel[item.id]
        }))
      };
      displayOptions.thinking = {
        ...options.thinking,
        items: options.thinking.items.map(item => ({
          ...item,
          disabled: !selectedModel || !selectedModel.thinking.includes(item.id)
        }))
      };
    }
    return displayOptions;
  };


  // Initialize state
  const getInitialState = () => {
    const initialState = {};
    Object.entries(options).forEach(([key, option]) => {
      const defaultItem = option.items.find(item => item.default);
      initialState[key] = defaultItem ? defaultItem.id : option.items[0].id;
    });
    return initialState;
  };

  const [values, setValues] = useState(getInitialState);
  const [isDark, setIsDark] = useState(false);

  // Detect dark mode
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
    setValues(prev => {
      const supported = hardwareModels[prev.hardware];
      if (supported) {
        if (optionName === 'modelsize' && !supported[value]) return prev;
        if (optionName === 'quantization' && !supported[prev.modelsize][value]) return prev;
        if (optionName === 'thinking' && !supported[prev.modelsize].thinking.includes(value)) return prev;
      }

      const next = { ...prev, [optionName]: value };
      const nextSupported = hardwareModels[next.hardware];
      if (nextSupported) {
        if (!nextSupported[next.modelsize]) {
          next.modelsize = hardwareFallbackModel[next.hardware] || Object.keys(nextSupported)[0];
        }
        const supportedModel = nextSupported[next.modelsize];
        if (!supportedModel[next.quantization]) next.quantization = supportedModel.bf16 ? 'bf16' : 'fp8';
        if (!supportedModel.thinking.includes(next.thinking)) next.thinking = supportedModel.thinking[0];
      }
      return next;
    });
  };

  // Generate command
  const generateCommand = () => {
    const { hardware, modelsize, quantization, thinking, toolcall } = values;
    const commandKey = `${hardware}-${modelsize}-${quantization}-${thinking}`;
    const isXeon = hardware === 'xeon';

    // Special error handling
    if (commandKey === 'h100-235b-bf16-instruct' || commandKey === 'h100-235b-bf16-thinking') {
      return '# Error: Model is too large, cannot fit into 8*H100\n# Please use H200 (141GB) or select FP8 quantization';
    }

    const config = modelConfigs[modelsize];
    if (!config) {
      return `# Error: Unknown model size: ${modelsize}`;
    }

    const hwConfig = config[hardware];
    if (!hwConfig) {
      return `# Error: Unknown hardware platform: ${hardware}`;
    }

    const quantSuffix = quantization === 'fp8' ? '-FP8' : '';
    const thinkingSuffix = thinking === 'thinking' ? '-Thinking' : '-Instruct';
    const modelName = `Qwen/Qwen3-VL-${config.baseName}${thinkingSuffix}${quantSuffix}`;
    const isArcB = hardware === 'arc_b';
    const isAscendA3 = hardware === 'ascend_a3';

    let cmd = 'python -m sglang.launch_server \\\n';
    cmd += `  --model ${modelName}`;

    // The A3 Series runs BF16 weights only; see the Ascend NPU section of the Cookbook.
    if (isAscendA3) {
      cmd = 'source /usr/local/Ascend/ascend-toolkit/set_env.sh\n'
        + 'source /usr/local/Ascend/nnal/atb/set_env.sh\n\n'
        + cmd;
      cmd += ' \\\n  --device npu';
      cmd += ' \\\n  --attention-backend ascend';
      cmd += ' \\\n  --mm-attention-backend ascend_attn';
      cmd += ' \\\n  --enable-multimodal';
      cmd += ' \\\n  --trust-remote-code';
      cmd += ' \\\n  --dtype bfloat16';
      cmd += ` \\\n  --tp-size ${hwConfig.tp}`;
      cmd += ' \\\n  --mem-fraction-static 0.8';
      cmd += ' \\\n  --disable-radix-cache';
      cmd += ' \\\n  --chunked-prefill-size -1';
      if (thinking === 'thinking') {
        cmd += ' \\\n  --reasoning-parser qwen3-thinking';
      }
      if (toolcall === 'enabled') {
        cmd += ' \\\n  --tool-call-parser qwen';
      }
      return cmd;
    }

    if (isXeon) {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
    } else if (isArcB) {
      cmd += ` \\\n  --device xpu \\\n  --attention-backend intel_xpu`;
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

    if (!isXeon && (hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x')) {
      if (modelsize === '32b' && quantization === 'bf16') {
        cmd += ` \\\n  --context-length 65536`;
      }
    }

    if (thinking === 'thinking' && !isArcB) {
      cmd += ' \\\n  --reasoning-parser qwen3';
    }

    if (toolcall === 'enabled') {
      cmd += ' \\\n  --tool-call-parser qwen';
    }

    if (isArcB && modelsize === '8b' && quantization === 'bf16') {
      cmd += ' \\\n  --mem-fraction-static 0.8';
    }

    if (hardware === 'b300') {
      const attentionBackend =
        modelsize === '4b' && quantization === 'bf16' && thinking === 'instruct'
          ? 'trtllm_mha'
          : 'flashinfer';
      cmd += ` \\\n  --attention-backend ${attentionBackend}`;
      cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
    }

    return cmd;
  };

  // Styles - with dark mode support
  const containerStyle = { maxWidth: '900px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '4px' };
  const cardStyle = { padding: '8px 12px', border: `1px solid ${isDark ? '#323232' : '#e5e5e5'}`, borderLeft: '3px solid #D45D44', borderRadius: '4px', display: 'flex', alignItems: 'center', gap: '12px', background: isDark ? '#242424' : '#ffffff' };
  const titleStyle = { fontSize: '13px', fontWeight: '600', minWidth: '140px', flexShrink: 0, color: isDark ? '#ededed' : 'inherit' };
  const itemsStyle = { display: 'flex', rowGap: '2px', columnGap: '6px', flexWrap: 'wrap', alignItems: 'center', flex: 1 };
  const labelBaseStyle = { padding: '4px 10px', border: `1px solid ${isDark ? '#3f3f3f' : '#d4d4d4'}`, borderRadius: '3px', cursor: 'pointer', display: 'inline-flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', fontWeight: '500', fontSize: '13px', transition: 'all 0.2s', userSelect: 'none', minWidth: '45px', textAlign: 'center', flex: 1, background: isDark ? '#181818' : '#ffffff', color: isDark ? '#ededed' : 'inherit' };
  const checkedStyle = { background: '#D45D44', color: 'white', borderColor: '#D45D44' };
  const disabledStyle = { cursor: 'not-allowed', opacity: 0.5 };
  const subtitleStyle = { display: 'block', fontSize: '9px', marginTop: '1px', lineHeight: '1.1', opacity: 0.7 };
  const commandDisplayStyle = { flex: 1, padding: '12px 16px', background: isDark ? '#141415' : '#f5f5f5', borderRadius: '6px', fontFamily: "'Menlo', 'Monaco', 'Courier New', monospace", fontSize: '12px', lineHeight: '1.5', color: isDark ? '#ededed' : '#171717', whiteSpace: 'pre-wrap', overflowX: 'auto', margin: 0, border: `1px solid ${isDark ? '#323232' : '#e5e5e5'}` };

  return (
    <div style={containerStyle} className="not-prose sg-command-visualizer sg-legacy-plate">
      {Object.entries(getDisplayOptions(values)).map(([key, option]) => (
        <div key={key} style={cardStyle}>
          <div style={titleStyle}>{option.title}</div>
          <div style={itemsStyle}>
            {option.items.map(item => {
              const isChecked = values[option.name] === item.id;
              const isDisabled = item.disabled;
              return (
                <label key={item.id} style={{ ...labelBaseStyle, ...(isChecked ? checkedStyle : {}), ...(isDisabled ? disabledStyle : {}) }}>
                  <input type="radio" name={option.name} value={item.id} checked={isChecked} disabled={isDisabled} onChange={() => handleRadioChange(option.name, item.id)} style={{ display: 'none' }} />
                  {item.label}
                  {item.subtitle && <small style={{ ...subtitleStyle, color: isChecked ? 'rgba(255,255,255,0.85)' : 'inherit' }}>{item.subtitle}</small>}
                </label>
              );
            })}
          </div>
        </div>
      ))}
      <div style={cardStyle}>
        <div style={titleStyle}>Run this Command:</div>
        <pre style={commandDisplayStyle}>{generateCommand()}</pre>
      </div>
    </div>
  );
};
