export const MiniMaxM25Deployment = () => {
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

  const [values, setValues] = useState(getInitialState);
  const [isDark, setIsDark] = useState(false);
  const [copyState, setCopyState] = useState({ command: null, failed: false });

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

  const handleRadioChange = (optionName, value) => {
    setValues((prev) => getUpdatedValues(prev, optionName, value));
  };

  const handleCheckboxChange = (optionName, itemId, isChecked) => {
    setValues((prev) => {
      const currentValues = prev[optionName] || [];
      if (isChecked) {
        return { ...prev, [optionName]: [...currentValues, itemId] };
      }
      return {
        ...prev,
        [optionName]: currentValues.filter((id) => id !== itemId),
      };
    });
  };

  const handleTextChange = (optionName, value) => {
    setValues((prev) => ({ ...prev, [optionName]: value }));
  };

  const command = generateCommand(values);
  const handleCopyCommand = async () => {
    try {
      await navigator.clipboard.writeText(command);
      setCopyState({ command, failed: false });
    } catch {
      setCopyState({ command, failed: true });
    }
  };
  const isCopied = copyState.command === command && !copyState.failed;
  const isCopyFailed = copyState.command === command && copyState.failed;

  const containerStyle = {
    maxWidth: '900px',
    margin: '0 auto',
    display: 'flex',
    flexDirection: 'column',
    gap: '4px',
  };
  const cardStyle = {
    padding: '8px 12px',
    border: `1px solid ${isDark ? '#323232' : '#e5e5e5'}`,
    borderLeft: '3px solid #D45D44',
    borderRadius: '4px',
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: '12px',
    background: isDark ? '#242424' : '#ffffff',
  };
  const titleStyle = {
    fontSize: '13px',
    fontWeight: '600',
    minWidth: '140px',
    flexShrink: 0,
    color: isDark ? '#ededed' : 'inherit',
  };
  const itemsStyle = {
    display: 'flex',
    rowGap: '6px',
    columnGap: '6px',
    flexWrap: 'wrap',
    alignItems: 'center',
    flex: '1 1 260px',
    minWidth: 0,
  };
  const labelBaseStyle = {
    padding: '4px 10px',
    border: `1px solid ${isDark ? '#3f3f3f' : '#d4d4d4'}`,
    borderRadius: '3px',
    cursor: 'pointer',
    display: 'inline-flex',
    flexDirection: 'column',
    alignItems: 'center',
    justifyContent: 'center',
    fontWeight: '500',
    fontSize: '13px',
    userSelect: 'none',
    minWidth: '45px',
    textAlign: 'center',
    flex: 1,
    background: isDark ? '#181818' : '#ffffff',
    color: isDark ? '#ededed' : 'inherit',
  };
  const checkedStyle = {
    background: '#D45D44',
    color: 'white',
    borderColor: '#D45D44',
  };
  const disabledStyle = {
    cursor: 'not-allowed',
    opacity: 0.5,
  };
  const subtitleStyle = {
    display: 'block',
    fontSize: '12px',
    marginTop: '1px',
    lineHeight: '1.4',
    opacity: 0.7,
  };
  const textInputStyle = {
    flex: 1,
    minWidth: 0,
    width: '100%',
    boxSizing: 'border-box',
    padding: '8px 10px',
    borderRadius: '4px',
    border: `1px solid ${isDark ? '#3f3f3f' : '#d4d4d4'}`,
    background: isDark ? '#181818' : '#ffffff',
    color: isDark ? '#ededed' : '#171717',
    fontSize: '13px',
  };
  const commandDisplayStyle = {
    flex: 1,
    minWidth: 0,
    width: '100%',
    boxSizing: 'border-box',
    padding: '12px 16px',
    background: isDark ? '#141415' : '#f5f5f5',
    borderRadius: '6px',
    fontFamily: "'Menlo', 'Monaco', 'Courier New', monospace",
    fontSize: '12px',
    lineHeight: '1.5',
    color: isDark ? '#ededed' : '#171717',
    whiteSpace: 'pre-wrap',
    overflowX: 'auto',
    maxHeight: '420px',
    overflowY: 'auto',
    margin: 0,
    border: `1px solid ${isDark ? '#323232' : '#e5e5e5'}`,
  };

  const renderOption = ([key, option]) => {
    if (option.condition && !option.condition(values)) {
      return null;
    }
    const items = option.getDynamicItems ? option.getDynamicItems(values) : option.items || [];
    const selectedValue = option.getValue ? option.getValue(values) : values[option.name];
    const title = option.getTitle ? option.getTitle(values) : option.title;
    const description = items.find((item) => item.id === selectedValue)?.description;
    return (
      <div key={key} style={cardStyle}>
        <div style={titleStyle}>{title}</div>
        <div style={itemsStyle}>
          {option.type === 'text' ? (
            <input
              type="text"
              aria-label={title}
              value={values[option.name] || ''}
              placeholder={option.placeholder || ''}
              onChange={(event) => handleTextChange(option.name, event.target.value)}
              style={textInputStyle}
            />
          ) : option.type === 'checkbox' ? (
            (option.items || []).map((item) => {
              const isChecked = (values[option.name] || []).includes(item.id);
              const isDisabled =
                item.required ||
                (typeof item.disabledWhen === 'function' && item.disabledWhen(values));
              return (
                <label
                  key={item.id}
                  title={item.disabledReason || ''}
                  style={{
                    ...labelBaseStyle,
                    ...(key === 'hardware' ? { flex: '0 0 auto', whiteSpace: 'nowrap' } : {}),
                    ...(isChecked ? checkedStyle : {}),
                    ...(isDisabled ? disabledStyle : {}),
                    ...(isDisabled && isChecked ? { opacity: 1 } : {}),
                  }}
                >
                  <input
                    type="checkbox"
                    checked={isChecked}
                    disabled={isDisabled}
                    onChange={(event) =>
                      handleCheckboxChange(option.name, item.id, event.target.checked)
                    }
                    style={{ display: 'none' }}
                  />
                  {item.label}
                  {item.subtitle && (
                    <small
                      style={{
                        ...subtitleStyle,
                        color: isChecked ? 'rgba(255,255,255,0.85)' : 'inherit',
                      }}
                    >
                      {item.subtitle}
                    </small>
                  )}
                </label>
              );
            })
          ) : (
            items.map((item) => {
              const isChecked = selectedValue === item.id;
              const isDisabled = Boolean(item.disabled);
              return (
                <label
                  key={item.id}
                  title={item.disabledReason || ''}
                  style={{
                    ...labelBaseStyle,
                    ...(key === 'hardware' ? { flex: '0 0 auto', whiteSpace: 'nowrap' } : {}),
                    ...(isChecked ? checkedStyle : {}),
                    ...(isDisabled ? disabledStyle : {}),
                    ...(isDisabled && isChecked ? { opacity: 1 } : {}),
                  }}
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
                  {item.subtitle && (
                    <small
                      style={{
                        ...subtitleStyle,
                        color: isChecked ? 'rgba(255,255,255,0.85)' : 'inherit',
                      }}
                    >
                      {item.subtitle}
                    </small>
                  )}
                </label>
              );
            })
          )}
          {description && (
            <p style={{ margin: '4px 0 0', flexBasis: '100%', fontSize: '12px', lineHeight: '1.5', color: isDark ? '#a1a1a1' : '#525252' }}>
              {description}
            </p>
          )}
        </div>
      </div>
    );
  };

  return (
    <div style={containerStyle} className="not-prose sg-command-visualizer sg-legacy-plate">
      {Object.entries(options).filter(([, option]) => option.type !== 'text').map(renderOption)}
      {isAscend(values) && (
        <>
          <p style={{ margin: '4px 12px', fontSize: '12px', lineHeight: '1.5' }}>
            Card count and parsers are fixed by this preset. Enabled indicates parser configuration, and tool calling has not been validated.
          </p>
          <details style={{ ...cardStyle, display: 'block' }}>
            <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Deployment paths{values.hardware === 'a3' ? ' and network' : ''}</summary>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', marginTop: '8px' }}>
              {Object.entries(options).filter(([, option]) => option.type === 'text').map(renderOption)}
            </div>
          </details>
        </>
      )}
      <div style={{ ...cardStyle, flexDirection: 'column', alignItems: 'stretch' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '12px' }}>
          <div style={titleStyle}>Run this Command:</div>
          <button
            type="button"
            className="sg-command-action-btn"
            data-copied={isCopied ? 'true' : undefined}
            data-copy-failed={isCopyFailed ? 'true' : undefined}
            onClick={handleCopyCommand}
            aria-live="polite"
            style={{
              ...labelBaseStyle,
              flex: 'none',
              display: 'inline-grid',
              placeItems: 'center',
              flexDirection: 'row',
              borderRadius: '6px',
              fontSize: '12px',
              padding: '4px 10px',
            }}
          >
            <span style={{ gridArea: '1 / 1', display: 'inline-flex', alignItems: 'center', gap: '5px', visibility: !isCopied && !isCopyFailed ? 'visible' : 'hidden' }} aria-hidden={isCopied || isCopyFailed || undefined}>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.85" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ display: 'block', flexShrink: 0 }}>
                <rect x="9" y="9" width="12" height="12" rx="2.5" />
                <path d="M15 5v-.25A2.75 2.75 0 0 0 12.25 2h-7.5A2.75 2.75 0 0 0 2 4.75v7.5A2.75 2.75 0 0 0 4.75 15H5" />
              </svg>
              <span>Copy</span>
            </span>
            <span style={{ gridArea: '1 / 1', display: 'inline-flex', alignItems: 'center', gap: '5px', visibility: isCopied ? 'visible' : 'hidden' }} aria-hidden={!isCopied || undefined}>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ display: 'block', flexShrink: 0 }}>
                <path d="M20 6 9 17l-5-5" />
              </svg>
              <span>Copied</span>
            </span>
            <span style={{ gridArea: '1 / 1', display: 'inline-flex', alignItems: 'center', gap: '5px', visibility: isCopyFailed ? 'visible' : 'hidden' }} aria-hidden={!isCopyFailed || undefined}>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.85" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ display: 'block', flexShrink: 0 }}>
                <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z" />
                <path d="M12 9v4" />
                <path d="M12 17h.01" />
              </svg>
              <span>Failed</span>
            </span>
          </button>
        </div>
        <pre style={commandDisplayStyle}>{command}</pre>
      </div>
    </div>
  );
};
