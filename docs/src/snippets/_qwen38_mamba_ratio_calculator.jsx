// Qwen3.8-27B-only calculator, live-coupled to the Deploy panel (same wiring as
// _kimi_k3_mamba_ratio_calculator.jsx): every serving parameter except the
// average request length and the target concurrency is derived from the
// effective config the Playground broadcasts (base cell + Deploy overlays +
// Playground overrides), and the computed --mamba-full-memory-ratio is
// broadcast back for the Deploy panel to pin into its command.
//
// Geometry constants are validated against boot logs on RTX PRO 6000
// (state 153.9 MB/slot at fp32, KV 32.8 KB/token at fp8). Byte-exact against
// the boot log once the pool's +1 padding slot is counted: the log's
// "ssm_state size: 27.00GB" at max_mamba_cache_size 191 is 192 slots x
// 150,994,944 B = 27.0000 GiB — divide by 191 and you get the wrong 154.7.

export const Qwen38MambaRatioCalculator = () => {
  const [isDark, setIsDark] = useState(false);
  const [requestLength, setRequestLength] = useState("5120");
  const [targetConcurrency, setTargetConcurrency] = useState("64");
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef(null);
  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);
  // Effective serving config; empty until the Playground's first broadcast
  // (the parse below then falls back to the stock defaults: fp32 state,
  // extra_buffer, no spec).
  const [cfg, setCfg] = useState({ flags: [], env: [], baseFlags: [], baseEnv: [] });

  useEffect(() => {
    const checkTheme = () => {
      const html = document.documentElement;
      setIsDark(
        html.classList.contains("dark") ||
          html.getAttribute("data-theme") === "dark" ||
          html.style.colorScheme === "dark"
      );
    };
    checkTheme();
    const observer = new MutationObserver(checkTheme);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class", "data-theme", "style"],
    });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const onCfg = (e) =>
      setCfg({
        flags: (e.detail && e.detail.flags) || [],
        env: (e.detail && e.detail.env) || [],
        baseFlags: (e.detail && e.detail.baseFlags) || [],
        baseEnv: (e.detail && e.detail.baseEnv) || [],
      });
    window.addEventListener("sglang-k3-effective-config", onCfg);
    return () => window.removeEventListener("sglang-k3-effective-config", onCfg);
  }, []);

  // The Deploy panel's live selection. Needed because the effective-config
  // broadcast carries the RAW cell flags — `--model-path` is still the
  // unresolved `{{MODEL_NAME}}` there — so the checkpoint precision, which
  // decides what `--kv-cache-dtype auto` resolves to, is only knowable from the
  // selection's quant.
  const [quant, setQuant] = useState("nvfp4-bf16-head");
  useEffect(() => {
    const onSel = (e) => {
      if (e.detail && e.detail.quant) setQuant(e.detail.quant);
    };
    window.addEventListener("sglang-deploy-sel", onSel);
    return () => window.removeEventListener("sglang-deploy-sel", onSel);
  }, []);

  const parsePositiveInt = (raw) => {
    const trimmed = String(raw ?? "").trim();
    if (!/^\d+$/.test(trimmed)) return Number.NaN;
    const n = Number(trimmed);
    return Number.isSafeInteger(n) && n > 0 ? n : Number.NaN;
  };
  const L = parsePositiveInt(requestLength);
  const C = parsePositiveInt(targetConcurrency);

  // Derive the serving parameters from a flag list and evaluate the balance
  // formula, written as a per-request cost ratio:
  //
  //   r = (S + D) x state_bytes / (L x kv_bytes_per_token)
  //
  const derive = (flags, env) => {
    const flagArg = (name) => {
      for (const f of flags) {
        const parts = f.split(/\s+/);
        if (parts[0] === name) return parts[1];
      }
      return null;
    };
    const hasFlag = (name) => flags.some((f) => f.split(/[\s=]/)[0] === name);

    // Read both spellings: the cookbook convention is --tp, but some configs
    // still emit --tp-size. The geometry below is TP1-only (this is a
    // single-GPU page and no cell carries a TP flag), so anything else is
    // reported as out of range rather than silently mis-computed.
    const tp = Number(flagArg("--tp")) || Number(flagArg("--tp-size")) || 1;

    // The two RadixArk NVFP4 exports declare kv_cache_quant_algo: FP8, so the
    // default --kv-cache-dtype auto lands on fp8_e4m3 there with no flag
    // present. The BF16 / FP8 checkpoints keep a bf16 KV pool under the same
    // default, and so does NVIDIA's NVFP4 export — it is the same W4A4 body,
    // but it ships no kv_cache_scheme, so this cannot key off the `nvfp4`
    // prefix. An explicit flag always wins over the checkpoint's declaration.
    const kvFlag = flagArg("--kv-cache-dtype");
    const kvDtype =
      kvFlag === "fp8_e4m3"
        ? "fp8_e4m3"
        : kvFlag === "bfloat16" || kvFlag === "bf16"
          ? "bfloat16"
          : quant === "nvfp4-bf16-head" || quant === "nvfp4-fp4-head"
            ? "fp8_e4m3"
            : "bfloat16";

    const ssmFlag = flagArg("--mamba-ssm-dtype");
    const ssmDtype =
      ssmFlag === "bfloat16" || ssmFlag === "float16" ? ssmFlag : "float32";

    const radixOff = hasFlag("--disable-radix-cache");
    // "auto" (and anything unrecognized) resolves to extra_buffer.
    const strategyFlag = flagArg("--mamba-radix-cache-strategy");
    const strategy =
      strategyFlag === "no_buffer" || strategyFlag === "extra_buffer_lazy"
        ? strategyFlag
        : "extra_buffer";

    // S mirrors kv_cache_configurator._calculate_mamba_ratio: base 3, minus 1
    // when SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1, plus the ping-pong track
    // buffer (2 under the overlap scheduler, 1 for extra_buffer_lazy or with
    // overlap off). no_buffer has no track buffer and no decode lock, so it
    // stays 3; with the radix cache disabled S is 1. At the stock defaults:
    // extra_buffer=5, extra_buffer_lazy=4, no_buffer=3, radix off=1.
    const skipLock = env.some((e) =>
      e.startsWith("SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"));
    const overlapOff =
      hasFlag("--disable-overlap-schedule") ||
      (Number(flagArg("--pp-size")) || 1) > 1;
    const slots = radixOff
      ? 1
      : strategy === "no_buffer"
        ? 3
        : 3 -
          (skipLock ? 1 : 0) +
          (overlapOff || strategy === "extra_buffer_lazy" ? 1 : 2);

    // D: verify intermediate states under speculative decoding, 0 with spec
    // off.
    const specOn = hasFlag("--speculative-algorithm");
    const algo = (flagArg("--speculative-algorithm") || "").toUpperCase();
    // ReplaySSM spec-verify keeps the verify intermediates on a fixed ring
    // rather than per-request state slots, so D is 0 even with spec on.
    const replaySpec = hasFlag("--enable-linear-replayssm-spec");
    // DSPARK takes no --speculative-num-draft-tokens: its verify window is
    // --speculative-dspark-block-size (gamma) + 1, and gamma is read from the
    // draft checkpoint when the flag is omitted — block_size 7 for
    // RadixArk/Qwen3.8-27B-DSpark, so D = 8.
    const dsparkBlock = Number(flagArg("--speculative-dspark-block-size")) || 7;
    const drafts = !specOn || replaySpec
      ? 0
      : algo === "DSPARK"
        ? dsparkBlock + 1
        : Number(flagArg("--speculative-num-draft-tokens")) || 4;

    // Fixed Qwen3.8-27B geometry (TP1):
    // GDN: 48 layers, 48 value heads x 128 x 128 SSM state (--mamba-ssm-dtype),
    //      conv state 10240 x 3 always bf16.
    // Full attention: 16 layers, GQA 4 kv heads x head_dim 256, K+V.
    const ssmBytes = ssmDtype === "float32" ? 4 : 2;
    const kvBytes = kvDtype === "fp8_e4m3" ? 1 : 2;
    const stateBytesPerSlot = 48 * (48 * 128 * 128 * ssmBytes + 10240 * 3 * 2);
    const kvBytesPerToken = 16 * 4 * 256 * 2 * kvBytes;

    const ratio = ((slots + drafts) * stateBytesPerSlot) / (kvBytesPerToken * L);
    return { ratio, tp, kvDtype, ssmDtype, radixOff, strategy, slots, specOn,
             drafts, stateBytesPerSlot, kvBytesPerToken };
  };

  // Two evaluations: `eff` matches the Playground's composed command, `bs`
  // matches the Deploy command (cell + overlays only).
  const eff = derive(cfg.flags, cfg.env);
  const bs = derive(
    cfg.baseFlags.length ? cfg.baseFlags : cfg.flags,
    // The env rides with the command it belongs to: a base command with an
    // empty env must not inherit the Playground's overlay env.
    cfg.baseFlags.length ? cfg.baseEnv : cfg.env,
  );
  const { ratio, tp, kvDtype, ssmDtype, radixOff, strategy, slots, specOn,
          drafts, stateBytesPerSlot, kvBytesPerToken } = eff;

  const valid = Number.isFinite(ratio) && ratio > 0 && L > 0 && tp === 1;
  const baseValid = Number.isFinite(bs.ratio) && bs.ratio > 0 && L > 0 && bs.tp === 1;
  // The engine divides the state pool by S alone (kv_cache_configurator.py:
  // mamba_cap = max_mamba_cache_size // _calculate_mamba_ratio()) and sizes
  // the speculative verify buffer separately from D, so the pin is C x S,
  // not C x (S + D).
  const pin = Math.ceil(C * slots);
  const concurrencyEntered = String(targetConcurrency ?? "").trim().length > 0;
  const concurrencyValid = Number.isSafeInteger(C) && C > 0 && Number.isSafeInteger(pin) && pin > 0;
  const pinValid = valid && concurrencyValid;

  const formatRatio = (value) => {
    if (value < 1) return Number(value.toPrecision(2)).toString();
    return (Math.round(value * 100) / 100).toString();
  };
  const ratioStr = valid ? formatRatio(ratio) : "-";
  const baseRatioStr = baseValid ? formatRatio(bs.ratio) : "-";

  const flagText = valid
    ? pinValid
      ? `--mamba-full-memory-ratio ${ratioStr}   # or: --max-mamba-cache-size ${pin}`
      : `--mamba-full-memory-ratio ${ratioStr}`
    : "";

  // Broadcast both results: the Deploy command takes the base-config value,
  // the Playground's composed command takes the effective one.
  useEffect(() => {
    window.dispatchEvent(
      new CustomEvent("sglang-k3-mamba-ratio", {
        detail: {
          ratio: valid ? ratioStr : null,
          baseRatio: baseValid ? baseRatioStr : null,
        },
      })
    );
  }, [ratioStr, valid, baseRatioStr, baseValid, cfg]);

  const writeClipboard = async (text) => {
    if (!text) return false;
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch {}
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return !!ok;
    } catch {
      return false;
    }
  };
  useEffect(() => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    setCopied(false);
  }, [flagText]);
  const copy = async () => {
    if (!valid) return;
    const ok = await writeClipboard(flagText);
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    setCopied(ok ? "copied" : "failed");
    copyTimerRef.current = window.setTimeout(() => setCopied(false), 1400);
  };

  const colors = {
    border: isDark ? "#323232" : "#e5e5e5",
    ctrlBorder: isDark ? "#3f3f3f" : "#d4d4d4",
    panel: isDark ? "#242424" : "#ffffff",
    input: isDark ? "#181818" : "#fafafa",
    code: isDark ? "#141415" : "#f5f5f5",
    text: isDark ? "#ededed" : "#171717",
    muted: isDark ? "#a1a1a1" : "#6b6b6b",
    accent: "#D45D44",
    error: isDark ? "#fca5a5" : "#b91c1c",
  };

  const inputStyle = {
    width: "100%",
    height: "34px",
    boxSizing: "border-box",
    padding: "0 10px",
    lineHeight: "normal",
    border: `1px solid ${colors.ctrlBorder}`,
    borderRadius: "6px",
    background: colors.input,
    color: colors.text,
    fontSize: "13px",
  };
  const labelStyle = {
    display: "flex",
    flexDirection: "column",
    gap: "5px",
    fontSize: "12px",
    fontWeight: 600,
  };
  const chipStyle = {
    display: "inline-flex",
    alignItems: "center",
    padding: "4px 9px",
    border: `1px solid ${colors.ctrlBorder}`,
    borderRadius: "6px",
    background: colors.input,
    color: colors.text,
    fontSize: "12px",
    lineHeight: 1.25,
    whiteSpace: "normal",
    maxWidth: "100%",
    overflowWrap: "anywhere",
    boxSizing: "border-box",
  };
  const codeBarStyle = {
    display: "flex",
    alignItems: "center",
    gap: "10px",
    minWidth: 0,
    padding: "6px 8px 6px 12px",
    border: `1px solid ${colors.border}`,
    borderRadius: "6px",
    background: colors.code,
  };
  const codeBoxStyle = {
    flex: "1 1 auto",
    minWidth: 0,
    padding: 0,
    margin: 0,
    border: 0,
    background: "transparent",
    color: colors.text,
    fontFamily: "'Menlo', 'Monaco', 'Courier New', monospace",
    fontSize: "12px",
    fontWeight: 400,
    lineHeight: 1.35,
    whiteSpace: "pre",
    overflowX: "auto",
  };
  const copyBtnStyle = {
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    gap: "5px",
    flexShrink: 0,
    minHeight: "26px",
    padding: "4px 9px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderRadius: "5px",
    fontSize: "12px",
    fontWeight: 500,
    lineHeight: 1,
    cursor: "pointer",
    whiteSpace: "nowrap",
  };
  const copyStackStyle = { display: "inline-grid", alignItems: "center", justifyItems: "center" };
  const copyLayerStyle = { gridArea: "1 / 1", display: "inline-flex", alignItems: "center", gap: "5px" };

  // Everything the ratio depends on except L and the concurrency target, read
  // back from the panels so the reader can see what the number was derived from.
  const derivedChips = [
    `KV ${kvDtype === "fp8_e4m3" ? "FP8" : "BF16"}`,
    `State ${ssmDtype === "float32" ? "FP32" : ssmDtype === "bfloat16" ? "BF16" : "FP16"}`,
    radixOff ? "Radix off (S = 1)" : `${strategy} (S = ${slots})`,
    specOn ? `Spec on (D = ${drafts})` : "NOSPEC",
  ];

  return (
    <div
      className="not-prose sg-command-visualizer sg-mamba-calc"
      style={{
        display: "grid",
        gridTemplateColumns: "minmax(0, 1fr)",
        gap: "12px",
        padding: "14px",
        border: `1px solid ${colors.border}`,
        borderRadius: "8px",
        background: colors.panel,
        color: colors.text,
      }}
    >
      <div
        className="sg-mamba-grid"
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
          gap: "12px",
          alignItems: "start",
        }}
      >
        <label htmlFor="qwen38-ratio-length" style={labelStyle}>
          Average request length
          <input
            id="qwen38-ratio-length"
            type="number"
            min="1"
            step="1"
            aria-invalid={L > 0 ? undefined : "true"}
            value={requestLength}
            onChange={(event) => setRequestLength(event.target.value)}
            style={inputStyle}
          />
          <span style={{ color: colors.muted, fontSize: "11px", fontWeight: 400 }}>
            Input + output tokens (only free parameter for the ratio)
          </span>
        </label>

        <label htmlFor="qwen38-ratio-concurrency" style={labelStyle}>
          Target concurrency
          <input
            id="qwen38-ratio-concurrency"
            type="number"
            min="1"
            step="1"
            aria-invalid={concurrencyEntered && !concurrencyValid ? "true" : undefined}
            value={targetConcurrency}
            onChange={(event) => setTargetConcurrency(event.target.value)}
            style={inputStyle}
          />
          {concurrencyEntered && !concurrencyValid ? (
            <span role="alert" style={{ color: colors.error, fontSize: "11px", fontWeight: 400 }}>
              Enter a positive whole number.
            </span>
          ) : (
            <span style={{ color: colors.muted, fontSize: "11px", fontWeight: 400 }}>
              Requests in flight (sizes the explicit pin)
            </span>
          )}
        </label>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
        <span style={{ fontSize: "12px", fontWeight: 600 }}>
          Serving configuration (follows the Deploy panel and Playground)
        </span>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
          {derivedChips.map((c) => (
            <span key={c} className="sg-mamba-chip" style={chipStyle}><span>{c}</span></span>
          ))}
        </div>
      </div>

      {!valid ? (
        <div role="alert" style={{ color: colors.error, fontSize: "12px" }}>
          {tp !== 1
            ? `This calculator models the single-GPU (TP1) geometry, while the panels are at TP${tp}.`
            : "Enter a valid request length."}
        </div>
      ) : (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "minmax(0, 1fr)",
            minWidth: 0,
            gap: "8px",
            paddingTop: "12px",
            borderTop: `1px solid ${colors.border}`,
          }}
        >
          <div>
            <div style={{ color: colors.muted, fontSize: "11px" }}>
              Balanced ratio (pinned into the commands above)
            </div>
            <div style={{ fontSize: "26px", fontWeight: 700, fontVariantNumeric: "tabular-nums", lineHeight: 1.15, marginTop: "2px" }}>{ratioStr}</div>
            {baseValid && baseRatioStr !== ratioStr ? (
              <div style={{ color: colors.muted, fontSize: "11px", fontVariantNumeric: "tabular-nums", marginTop: "2px" }}>
                Deploy command (without Playground overrides): {baseRatioStr}
              </div>
            ) : null}
          </div>
          <div style={codeBarStyle}>
            <code style={codeBoxStyle}>
              {flagText}
            </code>
            <button
              type="button"
              className="sg-command-action-btn"
              data-copied={copied === "copied" ? "true" : undefined}
              data-copy-failed={copied === "failed" ? "true" : undefined}
              onClick={copy}
              style={copyBtnStyle}
            >
              <span style={copyStackStyle}>
                <span style={{ ...copyLayerStyle, visibility: !copied ? "visible" : "hidden" }} aria-hidden={!!copied || undefined}>
                  <svg width={14} height={14} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.15} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ flexShrink: 0, display: "block" }}>
                    <rect x="2.75" y="5.5" width="7.75" height="7.75" rx="1.85" />
                    <path d="M5.5 5.5V4.6a1.85 1.85 0 0 1 1.85-1.85h4.05a1.85 1.85 0 0 1 1.85 1.85v4.05a1.85 1.85 0 0 1-1.85 1.85h-.9" />
                  </svg>
                  <span>Copy</span>
                </span>
                <span style={{ ...copyLayerStyle, visibility: copied === "copied" ? "visible" : "hidden" }} aria-hidden={copied !== "copied" || undefined}>
                  <svg width={14} height={14} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.3} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ flexShrink: 0, display: "block" }}>
                    <path d="M2.75 8.65 6.15 12.05 13.25 3.95" />
                  </svg>
                  <span>Copied</span>
                </span>
                <span style={{ ...copyLayerStyle, visibility: copied === "failed" ? "visible" : "hidden" }} aria-hidden={copied !== "failed" || undefined}>
                  <svg width={14} height={14} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.15} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ flexShrink: 0, display: "block" }}>
                    <path d="M6.75 3.6a1.42 1.42 0 0 1 2.5 0l4.2 7.65a1.42 1.42 0 0 1-1.25 2.15H3.8a1.42 1.42 0 0 1-1.25-2.15l4.2-7.65Z" />
                    <path d="M8 6.55v2.75" />
                    <circle cx="8" cy="11.3" r="0.68" fill="currentColor" stroke="none" />
                  </svg>
                  <span>Failed</span>
                </span>
              </span>
            </button>
          </div>
        </div>
      )}
      <div style={{ color: colors.muted, fontSize: "11px" }}>
        State/slot {(stateBytesPerSlot / 1e6).toFixed(1)} MB, KV/token{" "}
        {(kvBytesPerToken / 1e3).toFixed(1)} KB. The ratio prices{" "}
        {slots + drafts} state slots per request, and the pin counts S = {slots}
        {pinValid ? `, so ${C} concurrent requests pin ${pin} slots.` : "."}
      </div>
    </div>
  );
};
