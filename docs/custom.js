// Loaded globally by Mintlify: fades the floating assistant bar at the page-end feedback
// boundary with hysteresis, closes an open mobile nav drawer when resizing past 1024px, and
// keeps the assistant sheet and dialogs above the on-screen keyboard.
(() => {
  if (typeof window === "undefined" || window.__sgDocsRuntimeInit) return;
  window.__sgDocsRuntimeInit = true;

  let hidden = false;
  let rafId = 0;

  const isTypingInBar = (bar) => {
    if (!bar) return false;
    if (bar.contains(document.activeElement)) return true;
    const inp = bar.querySelector("input.chat-assistant-input, textarea.chat-assistant-input");
    return Boolean(inp && inp.value && inp.value.trim().length > 0);
  };

  // iOS Safari changes innerHeight as its toolbars move. Touch devices use the tallest height seen at
  // the current width, so toolbar movement alone cannot toggle the bar.
  let barWidth = 0;
  let barHeight = 0;
  const viewportHeight = () => {
    if (!window.matchMedia("(pointer: coarse)").matches) return window.innerHeight;
    if (window.innerWidth !== barWidth) {
      barWidth = window.innerWidth;
      barHeight = 0;
    }
    barHeight = Math.max(barHeight, window.innerHeight);
    return barHeight;
  };

  const updateAssistantBar = (reset) => {
    const bar = document.querySelector("[data-assistant-bar]");
    if (!bar) return;
    if (reset) hidden = false;
    if (isTypingInBar(bar)) {
      hidden = false;
      bar.dataset.sgBarHidden = "false";
      return;
    }
    const boundary =
      document.querySelector("#content-area > .feedback-toolbar") ||
      document.querySelector("#content-area > #pagination") ||
      document.querySelector("footer#footer");
    if (!boundary) {
      hidden = false;
      bar.dataset.sgBarHidden = "false";
      return;
    }
    const top = boundary.getBoundingClientRect().top;
    const vh = viewportHeight();
    const narrow = window.innerWidth < 640;
    const hideLine = narrow ? vh - 108 : vh - 112;
    const showLine = narrow ? vh - 28 : vh - 32;
    if (reset) {
      hidden = top <= hideLine;
    } else if (!hidden && top <= hideLine) {
      hidden = true;
    } else if (hidden && top > showLine) {
      hidden = false;
    }
    bar.dataset.sgBarHidden = hidden ? "true" : "false";
  };

  const closeStaleMobileDrawer = () => {
    if (window.innerWidth < 1024) return;
    const closeBtn = document.querySelector('button[aria-label="Close navigation"]');
    const rootLocked =
      document.documentElement.style.overflow === "hidden" ||
      document.body.style.overflow === "hidden" ||
      Boolean(document.querySelector("[data-base-ui-inert]"));
    if (closeBtn && rootLocked) {
      closeBtn.click();
    }
  };

  // The iOS keyboard shrinks and pans the visual viewport and leaves fixed boxes at full height.
  // custom.css insets the assistant sheet and dialogs by these two values. The probe measures the
  // box that position: fixed resolves against.
  let probe = null;
  const syncKeyboardInset = () => {
    const vv = window.visualViewport;
    const root = document.documentElement;
    if (!probe) {
      probe = document.createElement("div");
      probe.setAttribute("aria-hidden", "true");
      Object.assign(probe.style, {
        position: "fixed",
        inset: "0",
        visibility: "hidden",
        pointerEvents: "none",
      });
      root.appendChild(probe);
    }
    const box = probe.getBoundingClientRect();
    if (Math.abs(vv.scale - 1) > 0.01 || box.height - vv.height < 120) {
      root.style.removeProperty("--sg-vv-top");
      root.style.removeProperty("--sg-vv-bottom");
      return;
    }
    root.style.setProperty("--sg-vv-top", `${Math.max(0, Math.round(vv.offsetTop - box.top))}px`);
    root.style.setProperty("--sg-vv-bottom", `${Math.max(0, Math.round(box.bottom - vv.offsetTop - vv.height))}px`);
  };

  const scheduleUpdate = (reset = false) => {
    if (rafId && !reset) return;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(() => {
      rafId = 0;
      updateAssistantBar(reset);
    });
  };

  window.addEventListener("scroll", () => scheduleUpdate(false), { passive: true });
  window.addEventListener("resize", () => {
    closeStaleMobileDrawer();
    scheduleUpdate(false);
  }, { passive: true });
  window.addEventListener("mintlify:navigate", () => {
    scheduleUpdate(true);
    setTimeout(() => updateAssistantBar(true), 120);
  });
  document.addEventListener("focusout", () => scheduleUpdate(false), true);
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", syncKeyboardInset);
    window.visualViewport.addEventListener("scroll", syncKeyboardInset);
    document.addEventListener("focusin", syncKeyboardInset);
  }

  // Sync once Mintlify hydrates [data-assistant-bar], then disconnect the observer.
  const ensureInit = () => {
    const bar = document.querySelector("[data-assistant-bar]");
    if (bar) {
      updateAssistantBar(true);
      return true;
    }
    return false;
  };
  if (!ensureInit() && typeof MutationObserver === "function" && document.body) {
    const obs = new MutationObserver(() => {
      if (ensureInit()) obs.disconnect();
    });
    obs.observe(document.body, { childList: true, subtree: true });
    setTimeout(() => obs.disconnect(), 10000);
  }

  const PROVIDER_MARKS =
    /* BEGIN GENERATED: provider-mark-urls */
    [["/cards/providers/amazon.svg"],["/cards/providers/answerai.png"],["/cards/providers/baidu-light.svg","/cards/providers/baidu-dark.svg"],["/cards/providers/blackforestlabs-light.svg","/cards/providers/blackforestlabs-dark.svg"],["/cards/providers/cloudflare.svg"],["/cards/providers/deepreinforce.png"],["/cards/providers/deepseek.svg"],["/cards/providers/diffuspace.png"],["/cards/providers/fireredteam.png"],["/cards/providers/flashlabs.png"],["/cards/providers/glm-light.svg","/cards/providers/glm-dark.svg"],["/cards/providers/genspi-light.png","/cards/providers/genspi-dark.png"],["/cards/providers/gigachat-light.svg","/cards/providers/gigachat-dark.svg"],["/cards/providers/google.svg"],["/cards/providers/hidream.png"],["/cards/providers/ibm-light.svg","/cards/providers/ibm-dark.svg"],["/cards/providers/ifm-light.svg","/cards/providers/ifm-dark.svg"],["/cards/providers/iquestlab-light.png","/cards/providers/iquestlab-dark.png"],["/cards/providers/ideogram-light.svg","/cards/providers/ideogram-dark.svg"],["/cards/providers/inclusionai.png"],["/cards/providers/internlm-light.svg","/cards/providers/internlm-dark.svg"],["/cards/providers/internvl.png"],["/cards/providers/jd.png"],["/cards/providers/jina.svg"],["/cards/providers/kandinsky.svg"],["/cards/providers/moonshotai-light.svg","/cards/providers/moonshotai-dark.svg"],["/cards/providers/krea-light.svg","/cards/providers/krea-dark.svg"],["/cards/providers/lightricks-light.svg","/cards/providers/lightricks-dark.svg"],["/cards/providers/liquidai-light.svg","/cards/providers/liquidai-dark.svg"],["/cards/providers/magi-light.svg","/cards/providers/magi-dark.svg"],["/cards/providers/meituan.png"],["/cards/providers/meta.svg"],["/cards/providers/minimax.svg"],["/cards/providers/mistral.svg"],["/cards/providers/nvidia.svg"],["/cards/providers/openai-light.svg","/cards/providers/openai-dark.svg"],["/cards/providers/openbmb.svg"],["/cards/providers/openmoss-light.svg","/cards/providers/openmoss-dark.png"],["/cards/providers/openpi-light.png","/cards/providers/openpi-dark.png"],["/cards/providers/perplexity-light.svg","/cards/providers/perplexity-dark.svg"],["/cards/providers/poolside-light.svg","/cards/providers/poolside-dark.svg"],["/cards/providers/qwen-light.svg","/cards/providers/qwen-dark.svg"],["/cards/providers/radixark.svg"],["/cards/providers/recursive-light.svg","/cards/providers/recursive-dark.svg"],["/cards/providers/rednote.svg"],["/cards/providers/reflection-light.svg","/cards/providers/reflection-dark.svg"],["/cards/providers/robbyant-light.svg","/cards/providers/robbyant-dark.svg"],["/cards/providers/runway-light.svg","/cards/providers/runway-dark.svg"],["/cards/providers/sensenova.png"],["/cards/providers/stepfun-light.svg","/cards/providers/stepfun-dark.svg"],["/cards/providers/tencent.svg"],["/cards/providers/thinkingmachines-light.svg","/cards/providers/thinkingmachines-dark.svg"],["/cards/providers/tongyimai.png"],["/cards/providers/wan.png"],["/cards/providers/xiaomi.png"],["/cards/providers/zyphra-light.svg","/cards/providers/zyphra-dark.svg"]]
    /* END GENERATED: provider-mark-urls */
  ;

  const DIFFUSION_LOGO_PAIR = [
    "https://raw.githubusercontent.com/sgl-project/sglang/main/assets/sglang-diffusion/logo.svg",
    "https://raw.githubusercontent.com/sgl-project/sglang/main/assets/sglang-diffusion/logo-dark.svg",
  ];

  // Prebuffer and decode the SGLang Diffusion logo and cookbook provider marks during idle time
  // so AR and Diffusion overviews paint all logos together on first visit without staggered loading.
  const preloadedMarks = (window.__sgPreloadedMarks = window.__sgPreloadedMarks || new Map());
  let markPreloadStarted = false;
  let rawOriginPreconnected = false;
  const preconnectRawOrigin = () => {
    if (rawOriginPreconnected || !document.head) return;
    rawOriginPreconnected = true;
    const link = document.createElement("link");
    link.rel = "preconnect";
    link.href = "https://raw.githubusercontent.com";
    document.head.appendChild(link);
  };
  const decodeMarkUrl = (url) => {
    if (!url) return Promise.resolve();
    const existing = preloadedMarks.get(url);
    if (existing) {
      if (existing.complete && existing.naturalWidth > 0) return Promise.resolve();
      return typeof existing.decode === "function" ? existing.decode().catch(() => {}) : Promise.resolve();
    }
    const img = new Image();
    img.decoding = "async";
    preloadedMarks.set(url, img);
    return new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
      img.onload = () => {
        if (typeof img.decode === "function") img.decode().catch(() => {}).finally(done);
        else done();
      };
      img.onerror = done;
      img.src = url;
      if (img.complete && img.naturalWidth > 0) done();
    });
  };

  const warmOnCookbookIntent = (event) => {
    const target = event.target && event.target.closest
      ? event.target.closest('a[href*="/cookbook/"], a[href*="/docs/sglang-diffusion"], #navbar button, #sidebar button, #mobile-nav button')
      : null;
    if (target) prebufferProviderMarks(true);
  };
  const detachWarmListeners = () => {
    document.removeEventListener("pointerover", warmOnCookbookIntent, true);
    document.removeEventListener("touchstart", warmOnCookbookIntent, true);
    document.removeEventListener("focusin", warmOnCookbookIntent, true);
  };

  const prebufferProviderMarks = (urgent = false) => {
    if (markPreloadStarted || !PROVIDER_MARKS.length) return;
    const conn = navigator.connection;
    if (!urgent && conn && (conn.saveData || conn.effectiveType === "slow-2g" || conn.effectiveType === "2g")) {
      return;
    }
    markPreloadStarted = true;
    detachWarmListeners();
    preconnectRawOrigin();
    const root = document.documentElement;
    const dark = root.classList.contains("dark") || root.getAttribute("data-theme") === "dark";
    const primary = [dark ? DIFFUSION_LOGO_PAIR[1] : DIFFUSION_LOGO_PAIR[0]];
    const secondary = [dark ? DIFFUSION_LOGO_PAIR[0] : DIFFUSION_LOGO_PAIR[1]];
    for (const pair of PROVIDER_MARKS) {
      const lightUrl = pair[0];
      const darkUrl = pair[1] || null;
      primary.push(dark && darkUrl ? darkUrl : lightUrl);
      if (darkUrl) secondary.push(dark ? lightUrl : darkUrl);
    }
    Promise.all(primary.map(decodeMarkUrl)).then(() => {
      window.__sgMarksPrebuffered = true;
      secondary.forEach(decodeMarkUrl);
    });
  };

  const scheduleMarkPrebuffer = () => {
    preconnectRawOrigin();
    if (typeof window.requestIdleCallback === "function") {
      window.requestIdleCallback(() => prebufferProviderMarks(false), { timeout: 600 });
    } else {
      setTimeout(() => prebufferProviderMarks(false), 150);
    }
  };
  if (document.readyState === "complete") scheduleMarkPrebuffer();
  else window.addEventListener("load", scheduleMarkPrebuffer, { once: true });

  document.addEventListener("pointerover", warmOnCookbookIntent, { passive: true, capture: true });
  document.addEventListener("touchstart", warmOnCookbookIntent, { passive: true, capture: true });
  document.addEventListener("focusin", warmOnCookbookIntent, { passive: true, capture: true });
})();
