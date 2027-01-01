export const SpecBundleDeployment = () => {
  // Config options based on SpecBundleConfigGenerator - matching original structure exactly
  const baseConfig = {
    options: {
      mode: {
        name: 'mode',
        title: 'Launch Mode',
        renderType: 'radio',
        items: [
          { id: 'with-server', label: 'With Server', subtitle: 'Launch SGLang server and benchmark concurrently', default: true },
          { id: 'without-server', label: 'Without Server', subtitle: 'Connect to an existing server (--skip-launch-server)', default: false }
        ]
      },
      common: {
        name: 'common',
        title: 'Common Configuration',
        renderType: 'inputs',
        items: [
          { id: 'modelPath', label: 'Model Path', type: 'text', placeholder: 'e.g., meta-llama/Llama-3.1-8B-Instruct', default: 'meta-llama/Llama-3.1-8B-Instruct', description: 'Path to the target model.' },
          { id: 'port', label: 'Port', type: 'number', default: 30000, description: 'Port to launch/connect the SGLang server.' },
          { id: 'configList', label: 'Config List', type: 'text', default: '1,3,1,4', description: 'Format: <batch-size>,<num-steps>,<topk>,<num-draft-tokens>.' },
          { id: 'benchmarkList', label: 'Benchmark List', type: 'textarea', default: 'mtbench:5 ceval:5:accountant', description: 'Format: <benchmark-name>:<num-prompts>:<subset>. Supported: aime, ceval, financeqa, gpqa, gsm8k, humaneval, livecodebench, math500, mmlu, mmstar, mtbench, simpleqa.' }
        ]
      },
      server: {
        name: 'server',
        title: 'Server Configuration',
        renderType: 'inputs',
        requiredMode: 'with-server',
        items: [
          { id: 'draftModelPath', label: 'Draft Model Path', type: 'text', placeholder: 'Path to draft model', default: '', description: 'Path to the speculative draft model.' },
          { id: 'tpSize', label: 'TP Size', type: 'number', default: 1, description: 'Number of GPUs for tensor parallelism.' },
          { id: 'memFraction', label: 'Memory Fraction Static', type: 'number', step: '0.1', default: 0.9, description: 'Fraction of GPU memory reserved for static allocation.' },
          { id: 'attentionBackend', label: 'Attention Backend', type: 'text', default: '', description: 'Attention backend used in SGLang.' },
          { id: 'trustRemoteCode', label: 'Trust Remote Code', type: 'checkbox', default: true, description: 'Whether to trust remote code.' }
        ]
      }
    }
  };

  // Initialize state - matching original logic
  const getInitialState = () => {
    const initialState = {};
    Object.values(baseConfig.options).forEach(option => {
      if (option.renderType === 'radio') {
        const defaultItem = option.items.find(item => item.default);
        initialState[option.name] = defaultItem ? defaultItem.id : option.items[0].id;
      } else if (option.renderType === 'inputs') {
        option.items.forEach(item => {
          initialState[item.id] = item.default;
        });
      }
    });
    return initialState;
  };

  const [values, setValues] = useState(getInitialState);
  const [isDark, setIsDark] = useState(false);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef(null);
  useEffect(() => () => { if (copyTimerRef.current) clearTimeout(copyTimerRef.current); }, []);
  const writeClipboard = async (text) => {
    if (!text) return false;
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch {}
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.top = '-9999px';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      return !!ok;
    } catch {
      return false;
    }
  };
  const handleCopyCommand = async () => {
    const text = generateCommand();
    const ok = await writeClipboard(text);
    setCopied(ok ? 'copied' : 'failed');
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    copyTimerRef.current = setTimeout(() => setCopied(false), 1800);
  };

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

  // Get display options based on current mode
  const getDisplayOptions = () => {
    const options = {};
    const currentMode = values.mode;
    Object.entries(baseConfig.options).forEach(([key, option]) => {
      if (option.requiredMode && option.requiredMode !== currentMode) {
        return;
      }
      options[key] = option;
    });
    return options;
  };

  const handleRadioChange = (optionName, itemId) => {
    setValues(prev => ({ ...prev, [optionName]: itemId }));
  };

  const handleInputChange = (itemId, value) => {
    setValues(prev => ({ ...prev, [itemId]: value }));
  };

  const handleCheckboxChange = (itemId, checked) => {
    setValues(prev => ({ ...prev, [itemId]: checked }));
  };

  const quoteShellArg = (raw) => {
    const val = String(raw ?? '').trim();
    if (!val) return '';
    if (!new RegExp('[\\s\\x22\\x27\\\\$\\x60!]').test(val)) return val;
    const sq = String.fromCharCode(39);
    return sq + val.split(sq).join(sq + '\\' + sq + sq) + sq;
  };
  const quoteShellList = (raw) =>
    String(raw ?? '')
      .trim()
      .split(/\s+/)
      .filter(Boolean)
      .map(quoteShellArg)
      .join(' ');

  const getValidationErrors = () => {
    const errs = {};
    const { mode, modelPath, port, tpSize, memFraction } = values;
    if (!String(modelPath ?? '').trim()) {
      errs.modelPath = 'Enter a target model path or Hugging Face ID.';
    }
    const portStr = String(port ?? '').trim();
    if (portStr) {
      const p = Number(portStr);
      if (!/^\d+$/.test(portStr) || !Number.isInteger(p) || p < 1 || p > 65535) {
        errs.port = 'Port must be a whole number between 1 and 65535.';
      }
    }
    if (mode !== 'without-server') {
      const tpStr = String(tpSize ?? '').trim();
      if (tpStr) {
        const tp = Number(tpStr);
        if (!/^\d+$/.test(tpStr) || !Number.isInteger(tp) || tp < 1) {
          errs.tpSize = 'Tensor parallel size must be a whole number of at least 1.';
        }
      }
      const memStr = String(memFraction ?? '').trim();
      if (memStr) {
        const mf = Number(memStr);
        if (!Number.isFinite(mf) || mf <= 0 || mf > 1) {
          errs.memFraction = 'Memory fraction must be greater than 0 and at most 1.';
        }
      }
    }
    return errs;
  };
  const validationErrors = getValidationErrors();
  const hasValidationErrors = Object.keys(validationErrors).length > 0;

  // Generate command - matching original logic, safely shell-quoting paths with spaces.
  const generateCommand = () => {
    const { mode, modelPath, port, configList, benchmarkList, draftModelPath, tpSize, memFraction, attentionBackend, trustRemoteCode } = values;

    let cmd = 'python bench_eagle3.py';
    if (String(modelPath ?? '').trim()) cmd += ` \\\n  --model-path ${quoteShellArg(modelPath)}`;
    if (String(port ?? '').trim()) cmd += ` \\\n  --port ${String(port).trim()}`;
    const quotedConfigs = quoteShellList(configList);
    const quotedBenchmarks = quoteShellList(benchmarkList);
    if (quotedConfigs) cmd += ` \\\n  --config-list ${quotedConfigs}`;
    if (quotedBenchmarks) cmd += ` \\\n  --benchmark-list ${quotedBenchmarks}`;

    if (mode === 'without-server') {
      cmd += ' \\\n  --skip-launch-server';
    } else {
      if (String(draftModelPath ?? '').trim()) cmd += ` \\\n  --speculative-draft-model-path ${quoteShellArg(draftModelPath)}`;
      if (String(tpSize ?? '').trim()) cmd += ` \\\n  --tp-size ${String(tpSize).trim()}`;
      if (String(memFraction ?? '').trim()) cmd += ` \\\n  --mem-fraction-static ${String(memFraction).trim()}`;
      if (String(attentionBackend ?? '').trim()) cmd += ` \\\n  --attention-backend ${quoteShellArg(attentionBackend)}`;
      if (trustRemoteCode) cmd += ` \\\n  --trust-remote-code`;
    }

    return cmd;
  };

  // Styles
  const borderCol = isDark ? '#323232' : '#e5e5e5';
  const containerStyle = { maxWidth: '900px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '8px' };
  const sectionCardStyle = { border: `1px solid ${borderCol}`, borderRadius: '8px', background: isDark ? '#242424' : '#ffffff', overflow: 'hidden' };
  const sectionHeadingStyle = {
    padding: '8px 12px',
    borderBottom: `1px solid ${borderCol}`,
    background: isDark ? '#1e1e20' : '#fafafa',
    fontSize: '11px',
    fontWeight: 600,
    lineHeight: '1.25',
    letterSpacing: '0.04em',
    textTransform: 'uppercase',
    color: isDark ? '#a1a1a1' : '#6b6b6b',
  };
  const cardStyle = { padding: '10px 12px', display: 'flex', alignItems: 'flex-start', gap: '12px' };
  const rowDividerStyle = { borderTop: `1px solid ${isDark ? 'rgba(255,255,255,0.06)' : 'rgba(0,0,0,0.06)'}` };
  const standaloneCardStyle = { ...cardStyle, border: `1px solid ${borderCol}`, borderRadius: '8px', background: isDark ? '#242424' : '#ffffff' };
  const titleStyle = { fontSize: '12.5px', fontWeight: '600', minWidth: '148px', flexShrink: 0, color: isDark ? '#ededed' : '#171717', lineHeight: '1.35' };
  const contentStyle = { flex: 1, minWidth: 0 };
  const itemsStyle = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 220px), 1fr))', gap: '6px', alignItems: 'stretch' };
  const labelBaseStyle = { padding: '6px 10px', borderWidth: '1px', borderStyle: 'solid', borderColor: isDark ? '#3f3f3f' : '#d4d4d4', borderRadius: '6px', cursor: 'pointer', display: 'inline-flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', fontWeight: '500', fontSize: '12.5px', userSelect: 'none', minWidth: '45px', textAlign: 'center', background: isDark ? '#181818' : '#ffffff', color: isDark ? '#ededed' : '#171717' };
  const checkedStyle = { background: '#C54E36', color: 'white', borderColor: '#C54E36' };
  const subtitleStyle = { display: 'block', fontSize: '10.5px', marginTop: '1px', lineHeight: '1.25', opacity: 1 };
  // Keep compact parenthetical groups like "(--skip-launch-server)" intact so
  // they drop cleanly onto a new line instead of breaking mid-flag at hyphens.
  const renderAutoParenthetical = (text) => {
    if (typeof text !== 'string') return text;
    const parts = text.split(/(\([^)]{1,28}\))/g);
    if (parts.length === 1) return text;
    return parts.map((part, i) =>
      part.startsWith('(') && part.endsWith(')')
        ? <span key={i} style={{ display: 'inline-block', whiteSpace: 'nowrap', maxWidth: '100%' }}>{part}</span>
        : part
    );
  };
  const inputLabelStyle = { display: 'flex', alignItems: 'center', minHeight: '34px', fontSize: '12.5px', fontWeight: '500', minWidth: '148px', flexShrink: 0, color: isDark ? '#ededed' : '#171717', lineHeight: '1.35', cursor: 'pointer' };
  const inputContentStyle = { flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column' };
  const inputStyle = { height: '34px', padding: '0 10px', border: `1px solid ${isDark ? '#3f3f3f' : '#d4d4d4'}`, borderRadius: '6px', fontSize: '13px', lineHeight: 'normal', background: isDark ? '#181818' : '#ffffff', color: isDark ? '#ededed' : '#171717', width: '100%', boxSizing: 'border-box' };
  const textareaStyle = { ...inputStyle, height: 'auto', padding: '8px 10px', lineHeight: '1.45', minHeight: '64px', resize: 'vertical' };
  const descStyle = { color: isDark ? '#a1a1a1' : '#6b6b6b', marginTop: '4px', fontSize: '11px', lineHeight: '1.45' };
  const commandWrapStyle = { flex: 1, minWidth: 0, background: isDark ? '#141415' : '#f5f5f5', borderRadius: '6px', border: `1px solid ${borderCol}`, overflow: 'hidden' };
  const commandHeaderStyle = { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', padding: '6px 8px 6px 14px', borderBottom: `1px solid ${borderCol}`, background: isDark ? '#1e1e20' : '#fafafa' };
  const commandDisplayStyle = { padding: '12px 14px', fontFamily: "'Menlo', 'Monaco', 'Courier New', monospace", fontSize: '12px', lineHeight: '1.5', color: isDark ? '#ededed' : '#171717', whiteSpace: 'pre-wrap', overflowX: 'auto', margin: 0 };
  const copyBtnStyle = { padding: '3px 10px', borderWidth: '1px', borderStyle: 'solid', borderRadius: '6px', fontSize: '11px', fontWeight: 500, lineHeight: '16px', cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: '5px' };

  const displayOptions = getDisplayOptions();
  const commonItems = (displayOptions.common && displayOptions.common.items) || [];
  const modelConnItems = commonItems.filter((it) => it.id === 'modelPath' || it.id === 'port');
  const benchItems = commonItems.filter((it) => it.id === 'configList' || it.id === 'benchmarkList');
  const serverItems = (displayOptions.server && displayOptions.server.items) || [];

  const renderFieldRow = (item, idx) => {
    const inputId = `sg-sb-${item.id}`;
    return (
      <div
        key={item.id}
        style={{ ...cardStyle, ...(idx > 0 ? rowDividerStyle : {}) }}
        className="sg-specbundle-card"
      >
        {item.type === 'checkbox' ? (
          <div
            style={{ ...inputLabelStyle, minHeight: '28px', cursor: 'default' }}
            className="sg-specbundle-label"
          >
            <span>{item.label}</span>
          </div>
        ) : (
          <label
            htmlFor={inputId}
            style={inputLabelStyle}
            className="sg-specbundle-label"
          >
            <span>{item.label}</span>
          </label>
        )}
        <div style={inputContentStyle}>
          {item.type === 'textarea' ? (
            <textarea
              id={inputId}
              className="sg-command-input"
              value={values[item.id]}
              onChange={(e) => handleInputChange(item.id, e.target.value)}
              style={textareaStyle}
            />
          ) : item.type === 'checkbox' ? (
            <label
              htmlFor={inputId}
              className="sg-checkbox-row"
              style={{ fontSize: '13px', lineHeight: 1.45, color: isDark ? '#ededed' : '#171717', padding: '4.5px 0 0' }}
            >
              <input
                id={inputId}
                type="checkbox"
                checked={values[item.id]}
                onChange={(e) => handleCheckboxChange(item.id, e.target.checked)}
              />
              <span>Enable {item.label}</span>
            </label>
          ) : (
            <input
              id={inputId}
              className="sg-command-input"
              type={item.type}
              value={values[item.id]}
              placeholder={item.placeholder}
              step={item.step}
              aria-invalid={validationErrors[item.id] ? 'true' : undefined}
              onChange={(e) => handleInputChange(item.id, e.target.value)}
              style={inputStyle}
            />
          )}
          {validationErrors[item.id]
            ? <small role="alert" style={{ ...descStyle, color: isDark ? '#f87171' : '#b91c1c' }}>{validationErrors[item.id]}</small>
            : item.description && <small style={descStyle}>{item.description}</small>}
        </div>
      </div>
    );
  };

  return (
    <div style={containerStyle} className="not-prose sg-command-visualizer sg-specbundle">
      {displayOptions.mode && (
        <div style={{ ...standaloneCardStyle, alignItems: 'center' }} className="sg-specbundle-card">
          <div id="sg-sb-mode-title" style={titleStyle} className="sg-specbundle-label"><span>{displayOptions.mode.title}</span></div>
          <div role="radiogroup" aria-labelledby="sg-sb-mode-title" style={{ ...contentStyle, ...itemsStyle }}>
            {displayOptions.mode.items.map(item => {
              const isChecked = values[displayOptions.mode.name] === item.id;
              return (
                <label key={item.id} style={{ ...labelBaseStyle, ...(isChecked ? checkedStyle : {}) }}>
                  <input type="radio" name={displayOptions.mode.name} value={item.id} checked={isChecked} onChange={() => handleRadioChange(displayOptions.mode.name, item.id)} style={{ display: 'none' }} />
                  {item.label}
                  {item.subtitle && <small style={{ ...subtitleStyle, color: isChecked ? '#ffffff' : 'inherit' }}>{renderAutoParenthetical(item.subtitle)}</small>}
                </label>
              );
            })}
          </div>
        </div>
      )}

      {modelConnItems.length > 0 && (
        <div style={sectionCardStyle}>
          <div style={sectionHeadingStyle}>Model &amp; Connection</div>
          {modelConnItems.map(renderFieldRow)}
        </div>
      )}

      {benchItems.length > 0 && (
        <div style={sectionCardStyle}>
          <div style={sectionHeadingStyle}>Benchmark</div>
          {benchItems.map(renderFieldRow)}
        </div>
      )}

      {serverItems.length > 0 && (
        <div style={sectionCardStyle}>
          <div style={sectionHeadingStyle}>Server Options</div>
          {serverItems.map(renderFieldRow)}
        </div>
      )}

      <div style={standaloneCardStyle} className="sg-specbundle-card">
        <div style={{ ...titleStyle, display: 'flex', alignItems: 'center', minHeight: '36px', paddingTop: '1px', boxSizing: 'border-box' }} className="sg-specbundle-label"><span>Generated Command</span></div>
        <div style={commandWrapStyle}>
          <div style={commandHeaderStyle}>
            <span style={{ fontSize: '11px', fontWeight: 600, lineHeight: 1, color: isDark ? '#a1a1a1' : '#6b6b6b' }}>Shell</span>
            <button
              type="button"
              className="sg-command-action-btn"
              disabled={hasValidationErrors}
              data-copied={copied === 'copied' || copied === true ? 'true' : undefined}
              data-copy-failed={copied === 'failed' ? 'true' : undefined}
              style={{ ...copyBtnStyle, ...(hasValidationErrors ? { opacity: 0.45, cursor: 'not-allowed' } : {}) }}
              onClick={handleCopyCommand}
            >
              <span style={{ display: 'inline-grid', alignItems: 'center', justifyItems: 'center' }}>
                <span style={{ gridArea: '1 / 1', display: 'inline-flex', alignItems: 'center', gap: '5px', visibility: copied ? 'hidden' : 'visible' }} aria-hidden={copied ? 'true' : undefined}>
                  <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.15" strokeLinecap="round" strokeLinejoin="round" style={{ display: 'block', flexShrink: 0 }} aria-hidden="true">
                    <rect x="2.75" y="5.5" width="7.75" height="7.75" rx="1.85" />
                    <path d="M5.5 5.5V4.6a1.85 1.85 0 0 1 1.85-1.85h4.05a1.85 1.85 0 0 1 1.85 1.85v4.05a1.85 1.85 0 0 1-1.85 1.85h-.9" />
                  </svg>
                  <span>Copy</span>
                </span>
                <span style={{ gridArea: '1 / 1', display: 'inline-flex', alignItems: 'center', gap: '5px', visibility: copied === 'copied' || copied === true ? 'visible' : 'hidden' }} aria-hidden={!(copied === 'copied' || copied === true) ? 'true' : undefined}>
                  <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" style={{ display: 'block', flexShrink: 0 }} aria-hidden="true">
                    <path d="M2.75 8.65 6.15 12.05 13.25 3.95" />
                  </svg>
                  <span>Copied</span>
                </span>
                <span style={{ gridArea: '1 / 1', display: 'inline-flex', alignItems: 'center', gap: '5px', visibility: copied === 'failed' ? 'visible' : 'hidden' }} aria-hidden={copied !== 'failed' ? 'true' : undefined}>
                  <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.15" strokeLinecap="round" strokeLinejoin="round" style={{ display: 'block', flexShrink: 0 }} aria-hidden="true">
                    <path d="M6.75 3.6a1.42 1.42 0 0 1 2.5 0l4.2 7.65a1.42 1.42 0 0 1-1.25 2.15H3.8a1.42 1.42 0 0 1-1.25-2.15l4.2-7.65Z" />
                    <path d="M8 6.55v2.75" />
                    <circle cx="8" cy="11.3" r="0.68" fill="currentColor" stroke="none" />
                  </svg>
                  <span>Failed</span>
                </span>
              </span>
            </button>
          </div>
          <pre className="sg-cmd-pre" style={commandDisplayStyle}>{generateCommand()}</pre>
        </div>
      </div>
    </div>
  );
};
