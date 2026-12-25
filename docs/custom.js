// Loaded globally by Mintlify: fades the floating assistant bar at the page-end feedback
// boundary with hysteresis and closes an open mobile nav drawer when resizing past 1024px.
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
    const vh = window.innerHeight;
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
})();
