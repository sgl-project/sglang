// Shared by the cookbook browse pages and section overviews.
// Mintlify isolates exports at hydration, so helpers live here and the
// generated cookbookModelIndex arrives via the `index` prop. Section overviews also
// pass `marks` (/src/snippets/cookbook/provider-marks.jsx) to show the provider shelf.

export const ModelDirectory = ({ index, mode = "modalities", section, marks }) => {
  const allModels = index?.models || [];
  const models = section ? allModels.filter((m) => m.section === section) : allModels;
  const vocab = (index && index.vocabulary) || {};
  const modLabels = vocab.modalities || {};
  const useCaseLabels = vocab.use_cases || {};
  const isUseCases = mode === "use-cases";

  const hasOwn = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);
  const previewLimit = 24;
  // The first two shelf rows load ahead of the rest.
  const eagerMarks = 12;
  // A short section, such as Omni, reads as a plain list: nothing to filter or browse.
  const isShort = Boolean(section) && models.length < 8;
  const tagPage = section && !isShort ? "" : "/cookbook/browse/by-modality";
  const modOrderBase = ["text", "image", "video", "action", "audio", "3d"];
  const modKeys = [
    ...modOrderBase.filter((k) => hasOwn(modLabels, k)),
    ...Object.keys(modLabels).filter((k) => !modOrderBase.includes(k)),
  ].filter((k) => !section || models.some((m) => m.modalities.includes(k)));
  const useCaseKeys = Object.keys(useCaseLabels);

  const [hash, setHash] = useState("");
  const [query, setQuery] = useState("");
  const [filters, setFilters] = useState([]);
  const [provider, setProvider] = useState(null);
  const [suggestOpen, setSuggestOpen] = useState(false);
  const [cursor, setCursor] = useState(0);
  // Cards shown per list, valid only for the view it was set in.
  const [gridLimits, setGridLimits] = useState({ view: "", limits: {} });
  // The directory renders in the browser only, so the first render already knows the theme.
  const readTheme = () => typeof document !== "undefined"
    && (document.documentElement.classList.contains("dark") || document.documentElement.getAttribute("data-theme") === "dark");
  const [isDark, setIsDark] = useState(readTheme);
  const [sortOrder, setSortOrder] = useState("recipes");
  const [sortOpen, setSortOpen] = useState(false);
  const [sortIdx, setSortIdx] = useState(0);
  const [sortPlaceTop, setSortPlaceTop] = useState(false);
  const [expandedCards, setExpandedCards] = useState({});
  const [popoverState, setPopoverState] = useState({ open: null, dismissed: [], guard: null });
  const [tagRowMetrics, setTagRowMetrics] = useState({ width: 260, font: "" });
  const [mobileSelectOpen, setMobileSelectOpen] = useState(false);
  const [mobileSelectIdx, setMobileSelectIdx] = useState(0);
  const [mobileSelectPlaceTop, setMobileSelectPlaceTop] = useState(false);
  const [mobileSelectMenuMaxH, setMobileSelectMenuMaxH] = useState(280);
  const [suggestPlaceTop, setSuggestPlaceTop] = useState(false);
  const [suggestMenuMaxH, setSuggestMenuMaxH] = useState(260);
  const dirRef = useRef(null);
  const shelfGridRef = useRef(null);
  const searchInputRef = useRef(null);
  const mobileSelectWrapRef = useRef(null);
  const mobileSelectTriggerRef = useRef(null);
  const sortWrapRef = useRef(null);
  const sortTriggerRef = useRef(null);
  const measureCacheRef = useRef({ ctx: null, key: "", widths: new Map() });
  const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  useEffect(() => {
    const sync = () => setIsDark(readTheme());
    sync();
    const observer = new MutationObserver(sync);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme"] });
    return () => observer.disconnect();
  }, []);
  const getTopSafeInset = () => {
    if (typeof document === "undefined") return 12;
    const nav = document.getElementById("navbar");
    const navBottom = nav ? Math.max(0, nav.getBoundingClientRect().bottom) : 0;
    return Math.max(12, Math.ceil(navBottom) + 8);
  };
  const measureMenuSpace = (trigger) => {
    const r = trigger.getBoundingClientRect();
    // Menus stop above the floating assistant bar while it is on screen.
    const bar = document.querySelector('[data-assistant-bar]:not([data-sg-bar-hidden="true"]) .chat-assistant-floating-input > div > div');
    const barRect = bar ? bar.getBoundingClientRect() : null;
    const bottomSafe = barRect && barRect.height ? Math.min(window.innerHeight, barRect.top) : window.innerHeight;
    return {
      spaceBelow: Math.max(0, bottomSafe - r.bottom - 12),
      spaceAbove: Math.max(0, r.top - getTopSafeInset()),
    };
  };
  const syncMobileMenuLayout = (optionCount) => {
    const trig = mobileSelectTriggerRef.current;
    if (!trig || typeof window === "undefined") return;
    const { spaceBelow, spaceAbove } = measureMenuSpace(trig);
    const rowH = window.matchMedia("(pointer: coarse)").matches ? 44 : 36;
    const estH = Math.min(320, Math.max(1, optionCount) * rowH + 12);
    const placeTop = spaceBelow < estH && spaceAbove > spaceBelow;
    setMobileSelectPlaceTop(placeTop);
    setMobileSelectMenuMaxH(Math.max(88, Math.min(320, Math.floor(placeTop ? spaceAbove : spaceBelow))));
  };
  const syncSuggestLayout = () => {
    const inp = searchInputRef.current;
    if (!inp || typeof window === "undefined") return;
    const r = inp.getBoundingClientRect();
    const vv = window.visualViewport;
    const visibleH = vv ? vv.height + vv.offsetTop : window.innerHeight;
    const spaceBelow = Math.max(0, visibleH - r.bottom - 12);
    const spaceAbove = Math.max(0, r.top - getTopSafeInset());
    const estH = 260;
    const placeTop = spaceBelow < estH && spaceAbove > spaceBelow;
    setSuggestPlaceTop(placeTop);
    setSuggestMenuMaxH(Math.max(96, Math.min(288, Math.floor(placeTop ? spaceAbove : spaceBelow))));
  };
  // Plays a menu's CSS exit, then unmounts it.
  const closeMenu = (id, setOpen) => {
    const menu = document.getElementById(id);
    if (!menu || !menu.isConnected || prefersReducedMotion()) {
      setOpen(false);
      return;
    }
    if (menu.dataset.closing) return;
    const token = String(performance.now());
    menu.dataset.closing = token;
    Promise.allSettled(menu.getAnimations().map((a) => a.finished)).then(() => {
      if (menu.dataset.closing === token) setOpen(false);
    });
  };
  const cancelMenuExit = (id) => {
    const menu = document.getElementById(id);
    if (!menu || !menu.dataset.closing) return false;
    delete menu.dataset.closing;
    return true;
  };
  const closeMobileSelect = () => closeMenu("sgc-dir-mobile-menu", setMobileSelectOpen);
  const closeSortMenu = () => closeMenu("sgc-dir-sort-menu", setSortOpen);
  const popoverTimerRef = useRef(null);
  const popoverStateRef = useRef(popoverState);
  popoverStateRef.current = popoverState;
  const lastPointerRef = useRef({ x: null, y: null });
  const lastProviderRef = useRef(null);
  const focusProviderRef = useRef(false);
  const restoreProviderFocusRef = useRef(false);
  const revealProviderRef = useRef(false);

  useEffect(() => {
    if (!mobileSelectOpen) return;
    const onPointerDown = (e) => {
      if (mobileSelectWrapRef.current && !mobileSelectWrapRef.current.contains(e.target)) {
        closeMobileSelect();
      }
    };
    const onKeyDown = (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeMobileSelect();
        if (mobileSelectTriggerRef.current && typeof mobileSelectTriggerRef.current.focus === "function") {
          mobileSelectTriggerRef.current.focus();
        }
      }
    };
    const openWidth = window.innerWidth;
    const onResize = () => {
      const trig = mobileSelectTriggerRef.current;
      // A rotation or fold moves the trigger, so the menu closes with it.
      if (!trig || trig.offsetWidth === 0 || window.innerWidth !== openWidth) {
        setMobileSelectOpen(false);
        return;
      }
      const menu = document.getElementById("sgc-dir-mobile-menu");
      const count = menu ? menu.querySelectorAll("[role=\"option\"]").length : 8;
      syncMobileMenuLayout(count);
    };
    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onResize);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onResize);
    };
  }, [mobileSelectOpen]);

  useEffect(() => {
    if (!sortOpen) return undefined;
    const openWidth = window.innerWidth;
    const onPointerDown = (e) => {
      if (sortWrapRef.current && !sortWrapRef.current.contains(e.target)) closeSortMenu();
    };
    const onKeyDown = (e) => {
      if (e.key === "Escape") closeSortMenu();
    };
    const onResize = () => {
      if (window.innerWidth !== openWidth) setSortOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onResize);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onResize);
    };
  }, [sortOpen]);

  useEffect(() => {
    if (!suggestOpen || !query.trim()) return;
    syncSuggestLayout();
    const vv = window.visualViewport;
    window.addEventListener("resize", syncSuggestLayout);
    window.addEventListener("scroll", syncSuggestLayout, true);
    if (vv) vv.addEventListener("resize", syncSuggestLayout);
    return () => {
      window.removeEventListener("resize", syncSuggestLayout);
      window.removeEventListener("scroll", syncSuggestLayout, true);
      if (vv) vv.removeEventListener("resize", syncSuggestLayout);
    };
  }, [suggestOpen, query]);

  useEffect(() => {
    if (!mobileSelectOpen) return;
    const optEl = document.getElementById(`sgc-dir-mobile-opt-${mobileSelectIdx}`);
    if (optEl && typeof optEl.scrollIntoView === "function") {
      optEl.scrollIntoView({ block: "nearest" });
    }
  }, [mobileSelectOpen, mobileSelectIdx]);

  const openPopover = popoverState.open;
  const dismissedPopovers = popoverState.dismissed;

  const nextPopoverState = (state, action) => {
    const { open = null, guard = null } = state || {};
    const dismissed = Array.isArray(state?.dismissed)
      ? state.dismissed
      : (state?.dismissed ? [state.dismissed] : []);
    const withoutKey = (list, key) => list.filter((k) => k !== key);
    const addKeys = (list, keys) => {
      const out = [...list];
      for (const k of keys) {
        if (k && !out.includes(k)) out.push(k);
      }
      return out;
    };
    if (action.type === "pointerMove") {
      if (guard && (guard.x === null || Math.abs(action.x - guard.x) >= 1 || Math.abs(action.y - guard.y) >= 1)) {
        return { open, dismissed, guard: null };
      }
      return { open, dismissed, guard };
    }
    if (action.type === "enter") {
      const guardKeys = guard ? (Array.isArray(guard.keys) ? guard.keys : (guard.key ? [guard.key] : [])) : [];
      const samePoint = Boolean(
        guard && guardKeys.includes(action.key)
          && (guard.x === null || (Math.abs(action.x - guard.x) < 1 && Math.abs(action.y - guard.y) < 1))
      );
      if (samePoint) return { open, dismissed, guard };
      return {
        open: action.isExpanded ? null : action.key,
        dismissed: withoutKey(dismissed, action.key),
        guard: null,
      };
    }
    if (action.type === "leave") {
      return {
        open,
        dismissed: !action.hasFocus ? withoutKey(dismissed, action.key) : dismissed,
        guard,
      };
    }
    if (action.type === "blur") {
      return {
        open,
        dismissed: !action.hasFocus && !action.isHovered ? withoutKey(dismissed, action.key) : dismissed,
        guard,
      };
    }
    if (action.type === "close") {
      if (action.key && open !== action.key) return { open, dismissed, guard };
      if (open === null) return { open, dismissed, guard };
      return { open: null, dismissed, guard };
    }
    if (action.type === "reset") {
      if (open === null && dismissed.length === 0 && guard === null) return { open, dismissed, guard };
      return { open: null, dismissed: [], guard: null };
    }
    if (action.type === "escape") {
      const keys = Array.isArray(action.keys)
        ? action.keys.filter(Boolean)
        : (action.key ? [action.key] : []);
      if (!keys.length) return { open, dismissed, guard };
      return {
        open: null,
        dismissed: addKeys(dismissed, keys),
        guard: { keys, x: action.x ?? null, y: action.y ?? null },
      };
    }
    if (action.type === "toggle") {
      if (action.isExpanded) {
        return {
          open: null,
          dismissed: addKeys(dismissed, [action.key]),
          guard: { keys: [action.key], x: action.x ?? null, y: action.y ?? null },
        };
      }
      return {
        open: null,
        dismissed: withoutKey(dismissed, action.key),
        guard: null,
      };
    }
    return { open, dismissed, guard };
  };

  const dispatchPopover = (action) => {
    setPopoverState((prev) => {
      const next = nextPopoverState(prev, action);
      popoverStateRef.current = next;
      return next;
    });
  };

  const cancelPopoverClose = () => {
    if (popoverTimerRef.current !== null) {
      clearTimeout(popoverTimerRef.current);
      popoverTimerRef.current = null;
    }
  };
  const schedulePopoverClose = (key) => {
    cancelPopoverClose();
    popoverTimerRef.current = setTimeout(() => {
      popoverTimerRef.current = null;
      dispatchPopover({ type: "close", key });
    }, 300);
  };
  const closePopoverNow = () => {
    cancelPopoverClose();
    dispatchPopover({ type: "close" });
  };
  const collectActivePopoverKeys = (focusedKey = null) => {
    const activeKeys = [];
    const add = (k) => {
      if (k && !activeKeys.includes(k)) activeKeys.push(k);
    };
    add(focusedKey);
    add(popoverStateRef.current.open);
    if (dirRef.current) {
      const hoveredWrap = dirRef.current.querySelector(".sgc-tag-more-wrap:hover");
      if (hoveredWrap) add(hoveredWrap.getAttribute("data-card-key"));
    }
    return activeKeys;
  };
  const dismissActivePopovers = (focusedKey = null) => {
    const activeKeys = collectActivePopoverKeys(focusedKey);
    if (!activeKeys.length) return false;
    cancelPopoverClose();
    dispatchPopover({
      type: "escape",
      keys: activeKeys,
      x: lastPointerRef.current.x,
      y: lastPointerRef.current.y,
    });
    return true;
  };
  useEffect(() => {
    const onMove = (e) => {
      lastPointerRef.current = { x: e.clientX, y: e.clientY };
      if (popoverStateRef.current.guard) {
        dispatchPopover({ type: "pointerMove", x: e.clientX, y: e.clientY });
      }
    };
    const onKey = (e) => {
      if (e.key !== "Escape" || e.isComposing) return;
      if (e.target instanceof Element && e.target.closest(".sgc-tag-more-wrap")) return;
      dismissActivePopovers(null);
    };
    window.addEventListener("mousemove", onMove, { passive: true });
    window.addEventListener("keydown", onKey);
    return () => {
      cancelPopoverClose();
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  const parseHash = (rawHash) => {
    const slug = (rawHash || "").replace(/^#/, "").trim().toLowerCase();
    if (!slug) return { selected: null, roleModality: null };
    if (isUseCases) {
      if (slug === "action-policies" && hasOwn(useCaseLabels, "robotics")) {
        return { selected: "robotics", roleModality: "action" };
      }
      if (slug === "world-models-and-simulation" && hasOwn(useCaseLabels, "robotics")) {
        return { selected: "robotics", roleModality: "video" };
      }
      if (hasOwn(useCaseLabels, slug)) return { selected: slug, roleModality: null };
      return { selected: null, roleModality: null };
    }
    if (modKeys.includes(slug)) return { selected: slug, roleModality: null };
    return { selected: null, roleModality: null };
  };

  const { selected, roleModality } = parseHash(hash);
  const cleanText = (raw) => {
    if (!raw || typeof raw !== "string") return "";
    return raw
      .split(/\n\s*\n/)[0]
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/\s+/g, " ")
      .trim();
  };

  const counts = {};
  const keys = isUseCases ? useCaseKeys : modKeys;
  const labels = isUseCases ? useCaseLabels : modLabels;
  for (const k of keys) counts[k] = 0;

  const baseModels = isUseCases ? models.filter((m) => (m.use_cases || []).length > 0) : models;
  const normalize = (s) => s.toLowerCase().replace(/[-‐‑–_\s]+/g, " ").trim();
  const trimmedQuery = normalize(query);
  const filterSignature = filters.map((t) => t.id).join(",");
  useEffect(() => {
    cancelPopoverClose();
    dispatchPopover({ type: "reset" });
  }, [index, query, selected, roleModality, provider, filterSignature, gridLimits, mode, section]);
  const fadeIn = (elements, from) => {
    if (prefersReducedMotion()) return;
    for (const el of elements) {
      el.animate([{ opacity: from }, { opacity: 1 }], { duration: 180, easing: "ease-out" });
    }
  };
  // Results fade in when the reader replaces them by filter, provider, or Back. Typing and page load stay instant.
  const fadeResultsRef = useRef(false);
  useEffect(() => {
    if (!fadeResultsRef.current) return;
    fadeResultsRef.current = false;
    if (dirRef.current) fadeIn(dirRef.current.querySelectorAll(":scope > :not(.sgc-dir-bar)"), 0.6);
  }, [provider, selected, roleModality, filterSignature]);
  const hasFilters = Boolean(selected || roleModality || provider || trimmedQuery || filters.length);
  const capabilities = vocab.capabilities || {};
  const tags = [
    ...Object.entries(capabilities).map(([id, terms]) => ({
      id,
      terms: hasOwn(useCaseLabels, id) ? [...new Set([useCaseLabels[id], ...terms])] : terms,
      field: hasOwn(useCaseLabels, id) && isUseCases ? "use_cases" : "capabilities",
    })),
    ...useCaseKeys.filter((id) => !hasOwn(capabilities, id)).map((id) => ({
      id, terms: [useCaseLabels[id], ...(id === "reranking" ? ["reranker"] : [])], field: "use_cases",
    })),
  ];
  const sortProviders = (list, order) => {
    const byName = (a, b) => a.name.localeCompare(b.name, "en");
    const byCount = (a, b) => b.count - a.count || byName(a, b);
    const byUpdated = (a, b) => b.updated.localeCompare(a.updated) || byCount(a, b);
    return [...list].sort(order === "name" ? byName : order === "recent" ? byUpdated : byCount);
  };
  const sortOptions = [
    { value: "recipes", label: "Most Recipes" },
    { value: "recent", label: "Recently Updated" },
    { value: "name", label: "Name" },
  ];
  const providerEntries = [];
  if (marks && section && !isShort) {
    for (const m of models) {
      // A recipe without a date is newer than the recency file.
      const updated = m.updated || "9999-12-31";
      const entry = providerEntries.find((p) => p.name === m.vendor);
      if (entry) {
        entry.count += 1;
        if (updated > entry.updated) entry.updated = updated;
      } else providerEntries.push({ name: m.vendor, count: 1, updated });
    }
  }
  const providers = sortProviders(providerEntries, sortOrder);
  // Keep the existing modality, use-case and robotics deep links. Repeated
  // tag parameters narrow the result set without taking over the fragment.
  useEffect(() => {
    const sync = () => {
      const url = new URL(window.location.href);
      const ids = new Set(url.searchParams.getAll("tag"));
      const vendor = url.searchParams.get("provider");
      setHash(url.hash);
      setProvider(providers.some((p) => p.name === vendor) ? vendor : null);
      setFilters([...ids].map((id) => tags.find((t) => t.id === id)).filter(Boolean));
    };
    const onHistory = () => {
      fadeResultsRef.current = true;
      sync();
    };
    sync();
    window.addEventListener("hashchange", onHistory);
    window.addEventListener("popstate", onHistory);
    return () => {
      window.removeEventListener("hashchange", onHistory);
      window.removeEventListener("popstate", onHistory);
    };
  }, [isUseCases, index]);

  const navigate = (nextHash, nextFilters, nextProvider = provider) => {
    const url = new URL(window.location.href);
    url.hash = nextHash;
    url.searchParams.delete("tag");
    url.searchParams.delete("provider");
    if (nextProvider) url.searchParams.set("provider", nextProvider);
    for (const tag of nextFilters) url.searchParams.append("tag", tag.id);
    if (url.href !== window.location.href) window.history.pushState(window.history.state, "", url);
    fadeResultsRef.current = true;
    setHash(url.hash);
    setFilters(nextFilters);
    setProvider(nextProvider);
  };
  // Leaving a provider by any route returns focus to the tile that opened it.
  useEffect(() => {
    if (provider) {
      lastProviderRef.current = provider;
      if (focusProviderRef.current && dirRef.current) {
        focusProviderRef.current = false;
        // On phones the search and filters fill the first screen, so land on the results.
        const phone = window.matchMedia("(max-width: 639.98px)").matches;
        const target = (phone && dirRef.current.querySelector(".sgc-dir-back")) || dirRef.current;
        target.scrollIntoView({ block: "start" });
        const heading = dirRef.current.querySelector(".sgc-provider-head h2");
        if (heading) heading.focus({ preventScroll: true });
      }
      return;
    }
    const name = lastProviderRef.current;
    const shouldFocus = restoreProviderFocusRef.current && document.activeElement === document.body;
    const shouldReveal = revealProviderRef.current;
    lastProviderRef.current = null;
    restoreProviderFocusRef.current = false;
    revealProviderRef.current = false;
    if (!name || !dirRef.current || !(shouldFocus || shouldReveal)) return;
    const tile = [...dirRef.current.querySelectorAll(".sgc-provider")]
      .find((a) => a.getAttribute("href") === `?provider=${encodeURIComponent(name)}`);
    if (!tile) return;
    if (shouldFocus) tile.focus();
    else tile.scrollIntoView({ block: "nearest" });
  }, [provider]);
  // The shelf gives way to the provider's recipes in place, so bring them into view and
  // move focus to their heading. Browser Back returns to the shelf.
  const openProvider = (event, name) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    focusProviderRef.current = true;
    restoreProviderFocusRef.current = event.detail === 0;
    navigate(hash, filters, name);
  };
  const toggleTag = (id) => navigate(selected === id && !roleModality ? "" : id, filters);
  const clearSearch = () => {
    setQuery("");
    setSuggestOpen(false);
    setCursor(0);
  };
  const resetAll = () => {
    navigate("", [], null);
    clearSearch();
  };
  // Returns to the shelf at the tile that opened the provider. A keyboard reader keeps focus there,
  // or in the search field when no provider was open.
  const backToProviders = (event) => {
    const keyboard = event.detail === 0;
    if (provider) {
      restoreProviderFocusRef.current = keyboard;
      revealProviderRef.current = true;
    } else if (keyboard && searchInputRef.current) {
      searchInputRef.current.focus({ preventScroll: true });
    }
    resetAll();
  };
  // Card tags link to all matches. A fragment-only or same-URL navigation
  // can leave the current component mounted with the old search still active.
  const onTagClick = (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    closePopoverNow();
    clearSearch();
    if (!tagPage) {
      event.preventDefault();
      const { hash, searchParams } = new URL(event.currentTarget.href);
      const id = searchParams.get("tag");
      navigate(hash, hash ? [] : tags.filter((tag) => tag.id === id), null);
    }
  };

  const hasTag = (m, tag) => (m[tag.field] || []).includes(tag.id);
  const exactTag = tags.find((tag) => tag.terms.some((term) => normalize(term) === trimmedQuery));
  // In a mixed query ("vlm Chroma"), the umbrella preset's label isn't
  // evidence of visual input. Exact capability tokens must match the recipe.
  const parts = trimmedQuery.split(/\s+/).map((term) => ({
    term, tag: tags.find((t) => hasOwn(capabilities, t.id) && t.terms.some((s) => normalize(s) === term)),
  }));

  const matchesQuery = (m) => {
    if (!trimmedQuery) return true;
    if (exactTag) return hasTag(m, exactTag);
    const haystack = normalize([
      m.title,
      m.vendor,
      m.section,
      cleanText(m.description),
      ...(m.modalities || []).map((t) => `${t} ${modLabels[t] || ""}`),
      ...(m.use_cases || []).map((u) => `${u} ${useCaseLabels[u] || ""}`),
      ...tags.filter((tag) => hasTag(m, tag)).flatMap((tag) => tag.terms),
    ].join(" "));
    return parts.every(({ term, tag }) => tag ? hasTag(m, tag) : haystack.includes(term));
  };

  const facetField = isUseCases ? "use_cases" : "modalities";
  const inPreset = (m) => (!selected || m[facetField].includes(selected))
    && (!roleModality || m.modalities.includes(roleModality));
  const available = baseModels.filter(
    (m) => (!provider || m.vendor === provider) && filters.every((tag) => hasTag(m, tag)),
  );
  const matches = available.filter(matchesQuery);
  for (const m of matches) for (const id of m[facetField]) counts[id] += 1;
  // Counts keep the width of their unfiltered value, so chips hold still while a reader types.
  const countWidth = (n) => ({ minWidth: `${String(n).length}ch`, textAlign: "right" });
  const totalFor = (id) => baseModels.filter((m) => m[facetField].includes(id)).length;
  const filtered = matches.filter(inPreset);

  const suggestions = [];
  if (suggestOpen && trimmedQuery) {
    const scope = available.filter(inPreset);
    // Exact aliases precede partial matches, e.g. OCR before OCR & Document Parsing.
    const matchingTags = tags.filter((t) => t.terms.some((s) => normalize(s).includes(trimmedQuery)));
    for (const t of [...new Set([exactTag, ...matchingTags])]) {
      if (!t || (t.field === facetField && selected) || filters.some((f) => f.id === t.id)) continue;
      const count = scope.filter((m) => hasTag(m, t)).length;
      if (count) suggestions.push({ tag: t, label: t.terms[0], detail: hasOwn(capabilities, t.id) && t.terms[1], count });
    }
    for (const m of filtered.filter((m) => normalize(m.title).includes(trimmedQuery)).slice(0, 5)) {
      suggestions.push({ href: m.href, label: m.title });
    }
  }
  const active = Math.min(cursor, suggestions.length - 1);
  const activeOptionId = suggestions.length ? `sgc-dir-option-${active}` : null;
  const activeItemKey = active >= 0 ? (suggestions[active].href || suggestions[active].tag.id) : null;
  useEffect(() => {
    if (!activeOptionId || typeof document === "undefined") return;
    const list = document.getElementById("sgc-dir-options");
    const opt = document.getElementById(activeOptionId);
    if (!list || !opt) return;
    if (active === 0 && list.scrollTop > 0) list.scrollTop = 0;
    const listRect = list.getBoundingClientRect();
    const optRect = opt.getBoundingClientRect();
    const top = listRect.top + list.clientTop;
    const bottom = top + list.clientHeight;
    if (optRect.top < top) list.scrollTop = Math.max(0, list.scrollTop - (top - optRect.top));
    else if (optRect.bottom > bottom) list.scrollTop += optRect.bottom - bottom;
  }, [activeOptionId, activeItemKey, query]);
  const choose = (item) => {
    if (item.href) {
      window.location.assign(item.href);
      return;
    }
    if (item.tag.field === facetField) toggleTag(item.tag.id);
    else navigate(hash, [...filters, item.tag]);
    clearSearch();
  };

  const renderModalityBlurb = (tag) => {
    if (tag === "text") {
      return (
        <div className="sgc-dir-blurb">
          Language and vision-language models, including OCR, embedding, reranking, and decision models built on a language model.
        </div>
      );
    }
    if (tag === "image") {
      return <div className="sgc-dir-blurb">Text-to-image generation and image editing.</div>;
    }
    if (tag === "video") {
      return (
        <div className="sgc-dir-blurb">
          Video generation, including world models that roll out a scene under camera or robot controls.
        </div>
      );
    }
    if (tag === "action") {
      return (
        <div className="sgc-dir-blurb">
          Robot policies that map camera frames, robot state, and a language instruction to continuous actions via the{" "}
          <a href="/docs/sglang-diffusion/api/openai_api#action-generation-sglang-extension">action API</a>. A{" "}
          <strong>dVLA</strong> policy encodes observations with a vision-language backbone and denoises actions with an action head. A{" "}
          <strong>WAM</strong> (world action model) denoises future video latents jointly with actions.
        </div>
      );
    }
    if (tag === "audio") {
      return (
        <div className="sgc-dir-blurb">
          Models that output audio alongside video (generated jointly or muxed from a driving soundtrack) or speech on its own, from end-to-end conversation to text-to-speech.
        </div>
      );
    }
    if (tag === "3d") {
      return <div className="sgc-dir-blurb">Models that generate 3D meshes.</div>;
    }
    return null;
  };

  const buildCardTags = (m, highlightTag) => {
    const items = [];
    const seen = new Set();
    for (const id of m.modalities || []) {
      if (id === highlightTag) continue;
      const label = modLabels[id];
      if (!label || seen.has(`m:${id}`)) continue;
      seen.add(`m:${id}`);
      items.push({
        key: `m:${id}`,
        label,
        href: `${tagPage}#${id}`,
        current: false,
      });
    }
    const capAndTaskIds = [
      ...(m.capabilities || []),
      ...(m.use_cases || []).filter((id) => vocab.tasks?.includes(id)),
    ];
    for (const id of capAndTaskIds) {
      const label = capabilities[id]?.[0] || useCaseLabels[id];
      if (!label || seen.has(`t:${id}`)) continue;
      seen.add(`t:${id}`);
      items.push({
        key: `t:${id}`,
        label,
        href: `${tagPage}?tag=${id}`,
        current: filters.some((f) => f.id === id),
      });
    }
    if (items.length === 0 && highlightTag && modLabels[highlightTag]) {
      items.push({
        key: `m:${highlightTag}`,
        label: modLabels[highlightTag],
        href: `${tagPage}#${highlightTag}`,
        current: true,
      });
    }
    items.sort((a, b) => Number(b.current) - Number(a.current));
    return items;
  };

  useEffect(() => {
    if (typeof document === "undefined") return undefined;
    const rootEl = dirRef.current;
    if (!rootEl) return undefined;
    let cancelled = false;
    const measure = () => {
      if (cancelled) return;
      const tagsEl = rootEl.querySelector(".sgc-model-card-tags");
      if (!tagsEl) return;
      const nextWidth = Math.floor(tagsEl.clientWidth);
      const sampleTag = tagsEl.querySelector(".sgc-model-tag");
      const cs = sampleTag ? window.getComputedStyle(sampleTag) : null;
      const nextFont = cs ? `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}` : "";
      const fontsReady = document.fonts ? document.fonts.status === "loaded" : true;
      if (nextWidth > 0) {
        setTagRowMetrics((prev) =>
          Math.abs(prev.width - nextWidth) >= 2 || prev.font !== nextFont || prev.fontsReady !== fontsReady
            ? { width: nextWidth, font: nextFont, fontsReady }
            : prev,
        );
      }
    };
    measure();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(measure);
    let ro = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(measure);
      ro.observe(rootEl);
    }
    window.addEventListener("resize", measure);
    return () => {
      cancelled = true;
      if (ro) ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [isUseCases, section, selected, query, provider, filters.length]);

  // One canvas and one width per label. Widths measured before the web font loads are dropped.
  const measureTagWidth = (label) => {
    const cache = measureCacheRef.current;
    const text = String(label || "");
    const { font, fontsReady } = tagRowMetrics;
    const key = `${font}|${fontsReady}`;
    if (cache.key !== key) {
      cache.key = key;
      cache.widths.clear();
      if (font && !cache.ctx) cache.ctx = document.createElement("canvas").getContext("2d");
      if (font && cache.ctx) cache.ctx.font = font;
    }
    if (!cache.widths.has(text)) {
      const width = font && cache.ctx ? cache.ctx.measureText(text).width : text.length * 6.4;
      cache.widths.set(text, width + 16);
    }
    return cache.widths.get(text);
  };

  const packSingleRowTags = (tagItems, budgetPx = 186, widthOf) => {
    if (tagItems.length <= 1) return { visible: tagItems, hidden: [] };
    const estWidth = widthOf || ((label) => Math.ceil(String(label || "").length * 6.4) + 16);
    const gap = 4;
    const widths = tagItems.map((item) => estWidth(item.label));
    const total = widths.reduce((sum, w) => sum + w, 0) + gap * (tagItems.length - 1);
    if (total <= budgetPx) return { visible: tagItems, hidden: [] };
    // A tag that overflows is skipped, so a shorter one after it can use the space.
    const visible = [];
    const hidden = [];
    let used = 0;
    tagItems.forEach((item, i) => {
      const next = used + (visible.length > 0 ? gap : 0) + widths[i];
      const hiddenAfter = tagItems.length - visible.length - 1;
      const moreReserve = hiddenAfter > 0 ? gap + Math.max(widthOf ? 0 : 30, estWidth(`+${hiddenAfter}`)) : 0;
      if (next + moreReserve <= budgetPx) {
        visible.push(item);
        used = next;
      } else hidden.push(item);
    });
    if (!visible.length) visible.push(hidden.shift());
    return { visible, hidden };
  };

  // 24, 48, 84, 132, 192, ... and straight to the end when at most 18 cards would remain.
  const nextVisibleLimit = (current, total) => {
    let next = 24;
    for (let step = 24; next <= current; step += 12) next += step;
    return total - next <= 18 ? total : next;
  };

  const viewKey = [mode, section, trimmedQuery, selected, roleModality, provider, filterSignature].join("|");
  const sectionLimits = gridLimits.view === viewKey ? gridLimits.limits : {};
  // Collapsing removes content above the controls, so scroll with them to keep them in place.
  const holdInPlace = (el) => {
    const top = el.getBoundingClientRect().top;
    requestAnimationFrame(() => window.scrollBy({ top: el.getBoundingClientRect().top - top, behavior: "instant" }));
  };
  const setSectionLimit = (event, scope, limit) => {
    const controls = event.currentTarget.closest(".sgc-dir-expand");
    const grid = controls.previousElementSibling;
    const before = grid.children.length;
    const keyboard = event.detail === 0;
    if (limit < before) holdInPlace(controls);
    setGridLimits({ view: viewKey, limits: { ...sectionLimits, [scope]: limit } });
    requestAnimationFrame(() => {
      const added = [...grid.children].slice(before);
      fadeIn(added, 0);
      if (!keyboard) return;
      const target = added.length ? added[0].querySelector("a") : controls.querySelector("button");
      if (target) target.focus({ preventScroll: !added.length });
    });
  };
  const renderExpandControls = (scope, label, shown, total) => {
    const next = nextVisibleLimit(shown, total);
    const step = next - shown;
    return (
      <div className="sgc-dir-expand" role="group" aria-label={`${label} models shown`}>
        {shown < total ? (
          <button type="button" className="sgc-dir-btn" onClick={(e) => setSectionLimit(e, scope, next)}>
            <span>{next === total ? `Show remaining ${step}` : `Show ${step} more`}</span>
            <span className="sgc-dir-progress">{`(${shown} of ${total})`}</span>
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.538" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M4.5 6.25 8 9.75l3.5-3.5" />
            </svg>
          </button>
        ) : null}
        {next < total ? (
          <button type="button" className="sgc-dir-link" onClick={(e) => setSectionLimit(e, scope, total)}>
            {`Show all ${total}`}
          </button>
        ) : null}
        {shown > previewLimit ? (
          <button type="button" className="sgc-dir-link" onClick={(e) => setSectionLimit(e, scope, previewLimit)}>
            Show fewer
          </button>
        ) : null}
      </div>
    );
  };

  const partialGrids = [];
  const renderGrid = (items, highlightTag, scopeKey = "", label = "matching") => {
    if (!items.length) return null;
    const gridScope = scopeKey || highlightTag || "all";
    const expandable = !isShort && items.length > previewLimit;
    const shown = expandable ? Math.min(items.length, sectionLimits[gridScope] || previewLimit) : items.length;
    if (shown < items.length) partialGrids.push(`${shown} of ${items.length} ${label}`);
    const grid = (
      <div className="sgc-model-grid" role="list">
        {items.slice(0, shown).map((m) => {
          const desc = cleanText(m.description);
          const cardTags = buildCardTags(m, highlightTag);
          const cardKey = `${gridScope}:${m.href}`;
          const isExpanded = Boolean(expandedCards[cardKey]);
          const packed = packSingleRowTags(cardTags, tagRowMetrics.width, measureTagWidth);
          return (
            <div key={cardKey} className="sgc-model-item" role="listitem">
              <div className="sgc-model-card">
                <a className="sgc-model-card-link" href={m.href}>
                  <span className="sgc-model-card-top">
                    <span className="sgc-model-card-vendor">
                      {renderMark(m.vendor, { lazy: true })}
                      {m.vendor}
                    </span>
                    <svg
                      className="sgc-model-card-arrow"
                      width="14"
                      height="14"
                      viewBox="0 0 16 16"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.429"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M3.25 8h9.5" />
                      <path d="M8.75 4 12.75 8l-4 4" />
                    </svg>
                  </span>
                  <span className="sgc-model-card-title">{m.title}</span>
                  {desc ? (
                    <span className="sgc-model-card-description" title={desc}>{desc}</span>
                  ) : null}
                </a>
                <div className="sgc-model-card-tags" data-expanded={isExpanded ? "true" : undefined}>
                  {(isExpanded ? cardTags : packed.visible).map((item) => (
                    <a
                      key={item.key}
                      className="sgc-model-tag"
                      href={item.href}
                      onClick={onTagClick}
                      data-current={item.current ? "true" : undefined}
                    >
                      {item.label}
                    </a>
                  ))}
                  {packed.hidden.length > 0 ? (
                    <span
                      className="sgc-tag-more-wrap"
                      data-card-key={cardKey}
                      data-open={!isExpanded && openPopover === cardKey ? "true" : undefined}
                      data-dismissed={dismissedPopovers.includes(cardKey) ? "true" : undefined}
                      onMouseEnter={(e) => {
                        lastPointerRef.current = { x: e.clientX, y: e.clientY };
                        cancelPopoverClose();
                        dispatchPopover({ type: "enter", key: cardKey, isExpanded, x: e.clientX, y: e.clientY });
                      }}
                      onMouseLeave={(e) => {
                        const hasFocus = typeof document !== "undefined" && e.currentTarget.contains(document.activeElement);
                        dispatchPopover({ type: "leave", key: cardKey, hasFocus });
                        schedulePopoverClose(cardKey);
                        // Focus from a mouse click would hold the popover open after the pointer leaves.
                        const focused = document.activeElement;
                        if (e.currentTarget.contains(focused) && !focused.matches(":focus-visible")) focused.blur();
                      }}
                      onBlur={(e) => {
                        const hasFocus = e.currentTarget.contains(e.relatedTarget);
                        const isHovered = e.currentTarget.matches(":hover");
                        dispatchPopover({ type: "blur", key: cardKey, hasFocus, isHovered });
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Escape") {
                          e.preventDefault();
                          dismissActivePopovers(cardKey);
                          const trigger = e.currentTarget.querySelector(".sgc-tag-more-btn");
                          if (trigger) trigger.focus();
                        }
                      }}
                    >
                      <button
                        type="button"
                        className="sgc-model-tag sgc-tag-more-btn"
                        aria-expanded={isExpanded ? "true" : "false"}
                        aria-label={isExpanded
                          ? `Show fewer tags for ${m.title}`
                          : `Show ${packed.hidden.length} more tags for ${m.title}`}
                        onClick={(e) => {
                          cancelPopoverClose();
                          const pt = e.detail > 0
                            ? { x: e.clientX, y: e.clientY }
                            : lastPointerRef.current;
                          if (e.detail > 0) lastPointerRef.current = pt;
                          dispatchPopover({ type: "toggle", key: cardKey, isExpanded, x: pt.x, y: pt.y });
                          setExpandedCards((prev) => ({ ...prev, [cardKey]: !prev[cardKey] }));
                        }}
                      >
                        {isExpanded ? "Less" : `+${packed.hidden.length}`}
                      </button>
                      {!isExpanded ? (
                        <span className="sgc-tag-more-pop-wrap">
                          <span className="sgc-tag-more-pop" role="group" aria-label={`Additional tags for ${m.title}`}>
                            {packed.hidden.map((item) => (
                              <a
                                key={item.key}
                                className="sgc-model-tag"
                                href={item.href}
                                onClick={onTagClick}
                                tabIndex={dismissedPopovers.includes(cardKey) ? -1 : undefined}
                                data-current={item.current ? "true" : undefined}
                              >
                                {item.label}
                              </a>
                            ))}
                          </span>
                        </span>
                      ) : null}
                    </span>
                  ) : null}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    );
    return <>{grid}{expandable ? renderExpandControls(gridScope, label, shown, items.length) : null}</>;
  };

  // Providers that publish no brand mark get a neutral initial. Names sit beside every
  // mark, so the artwork is decorative. Only the active theme's artwork loads.
  const renderMark = (name, { lazy = false, priority = false } = {}) => {
    if (!marks) return null;
    const mark = hasOwn(marks, name) ? marks[name] : null;
    if (!mark) return <span className="sgc-mark sgc-mark-initial" aria-hidden="true">{name.slice(0, 1)}</span>;
    return (
      <span className="sgc-mark" aria-hidden="true">
        <img
          loading={lazy ? "lazy" : undefined}
          fetchPriority={priority ? "high" : undefined}
          decoding="async"
          src={mark.dark && isDark ? mark.dark : mark.light}
          alt=""
          style={{
            aspectRatio: `auto ${mark.ratio}`,
            "--sgc-mark-scale": Number((1 / Math.sqrt(mark.ratio)).toFixed(3)),
          }}
        />
      </span>
    );
  };

  // On a cold visit the first shelf rows stay hidden until their marks decode, for at most 120ms,
  // so they appear together. Warmed marks are complete already and show on the first frame.
  const showProviderShelf = providers.length > 0 && !hasFilters;
  useEffect(() => {
    const grid = shelfGridRef.current;
    if (!grid || !showProviderShelf) return undefined;
    const reveal = () => {
      grid.dataset.marksReady = "true";
    };
    const pending = [...grid.querySelectorAll(".sgc-mark > img")]
      .slice(0, eagerMarks)
      .filter((img) => !(img.complete && img.naturalWidth > 0));
    if (!pending.length) {
      reveal();
      return undefined;
    }
    grid.dataset.marksReady = "false";
    const timer = setTimeout(reveal, 120);
    Promise.allSettled(pending.map((img) => img.decode())).then(reveal);
    return () => clearTimeout(timer);
  }, [showProviderShelf]);

  const openSortMenu = () => {
    const { spaceBelow, spaceAbove } = measureMenuSpace(sortTriggerRef.current);
    const estH = sortOptions.length * (window.matchMedia("(pointer: coarse)").matches ? 44 : 30) + 34;
    setSortPlaceTop(spaceBelow < estH && spaceAbove > spaceBelow);
    setSortIdx(sortOptions.findIndex((opt) => opt.value === sortOrder));
    setSortOpen(true);
  };
  const pickSort = (value) => {
    if (value !== sortOrder) {
      setSortOrder(value);
      if (shelfGridRef.current) fadeIn([shelfGridRef.current], 0.6);
    }
    closeSortMenu();
  };
  const onSortKeyDown = (e) => {
    const last = sortOptions.length - 1;
    const moves = {
      ArrowDown: sortIdx === last ? 0 : sortIdx + 1,
      ArrowUp: sortIdx === 0 ? last : sortIdx - 1,
      Home: 0,
      End: last,
    };
    if (e.key === "Tab") setSortOpen(false);
    else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (sortOpen) pickSort(sortOptions[sortIdx].value);
      else openSortMenu();
    } else if (hasOwn(moves, e.key)) {
      if (!sortOpen && !e.key.startsWith("Arrow")) return;
      e.preventDefault();
      if (sortOpen) setSortIdx(moves[e.key]);
      else openSortMenu();
    }
  };
  const renderSortMenu = () => (
    <div className="sgc-dir-sort" ref={sortWrapRef}>
      <button
        type="button"
        ref={sortTriggerRef}
        className="sgc-provider-order"
        role="combobox"
        aria-label="Sort providers"
        aria-haspopup="listbox"
        aria-expanded={sortOpen}
        aria-controls={sortOpen ? "sgc-dir-sort-menu" : undefined}
        aria-activedescendant={sortOpen ? `sgc-dir-sort-opt-${sortIdx}` : undefined}
        onClick={(e) => {
          // Safari leaves a clicked button unfocused, which would drop the arrow keys.
          e.currentTarget.focus();
          if (!sortOpen) openSortMenu();
          else if (!cancelMenuExit("sgc-dir-sort-menu")) closeSortMenu();
        }}
        onKeyDown={onSortKeyDown}
      >
        <svg className="sgc-dir-sort-icon" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.429" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M4.75 12.75V3.25m0 0L2.5 5.5m2.25-2.25L7 5.5M11.25 3.25v9.5m0 0 2.25-2.25m-2.25 2.25L9 10.5" />
        </svg>
        <span>{sortOptions.find((opt) => opt.value === sortOrder).label}</span>
        <svg className="sgc-dir-sort-chevron" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.429" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M4.5 6.25 8 9.75l3.5-3.5" />
        </svg>
      </button>
      {sortOpen ? (
        <div
          id="sgc-dir-sort-menu"
          role="listbox"
          aria-labelledby="sgc-dir-sort-heading"
          className="sgc-dir-sort-menu"
          data-align="end"
          data-placement={sortPlaceTop ? "top" : "bottom"}
        >
          <div id="sgc-dir-sort-heading" className="sgc-dir-sort-heading" role="presentation">
            Sort By
          </div>
          {sortOptions.map((opt, idx) => (
            <button
              key={opt.value}
              id={`sgc-dir-sort-opt-${idx}`}
              type="button"
              role="option"
              tabIndex={-1}
              aria-selected={opt.value === sortOrder}
              data-highlighted={idx === sortIdx ? "true" : undefined}
              className="sgc-dir-sort-option"
              onMouseEnter={() => setSortIdx(idx)}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => pickSort(opt.value)}
            >
              <span>{opt.label}</span>
              {opt.value === sortOrder ? (
                <svg className="sgc-dir-sort-check" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.429" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M2.75 8.4 6.2 11.85 13.25 4.15" />
                </svg>
              ) : null}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );

  const renderProviderShelf = () => {
    if (!showProviderShelf) return null;
    return (
      <section className="sgc-provider-shelf" aria-label="Providers">
        <div className="sgc-dir-head">
          <div className="sgc-dir-head-title">
            <h2 className="sgc-dir-title">Providers</h2>
            <span className="sgc-dir-count">{providers.length}</span>
          </div>
          {renderSortMenu()}
        </div>
        <ul className="sgc-provider-grid" ref={shelfGridRef}>
          {providers.map((p, i) => (
            <li key={p.name}>
              <a className="sgc-provider" href={`?provider=${encodeURIComponent(p.name)}`} onClick={(e) => openProvider(e, p.name)}>
                {renderMark(p.name, { lazy: i >= 18, priority: i < eagerMarks })}
                <span className="sgc-provider-name">{p.name}</span>
                <span className="sgc-provider-count">{p.count === 1 ? "1 recipe" : `${p.count} recipes`}</span>
              </a>
            </li>
          ))}
        </ul>
      </section>
    );
  };

  const renderRoleBlurb = (isAction) =>
    isAction ? (
      <div className="sgc-dir-blurb">
        Run inside the control loop, mapping camera frames, robot state, and a language instruction to a chunk of future actions through the{" "}
        <a href="/docs/sglang-diffusion/api/openai_api#action-generation-sglang-extension">action API</a>.
      </div>
    ) : (
      <div className="sgc-dir-blurb">
        Run outside the control loop, predicting how a scene evolves as video from a starting observation and camera or robot controls.
      </div>
    );

  const renderAudioSubsections = (list, highlightTag) => {
    const videoAudioList = list.filter((m) => (m.modalities || []).includes("video"));
    const audioOnlyList = list.filter((m) => !(m.modalities || []).includes("video"));
    return (
      <div className="sgc-dir-sections">
        {videoAudioList.length ? (
          <section className="sgc-dir-section" aria-label="Video + Audio">
            <div className="sgc-dir-head">
              <h3 className="sgc-dir-subtitle">Video + Audio</h3>
              <span className="sgc-dir-count">{videoAudioList.length}</span>
            </div>
            <div className="sgc-dir-blurb">
              Video models with audio output, either generated jointly with video or muxed from a supplied driving soundtrack.
            </div>
            {renderGrid(videoAudioList, highlightTag, "audio-video", "Video + Audio")}
          </section>
        ) : null}
        {audioOnlyList.length ? (
          <section className="sgc-dir-section" aria-label="Speech">
            <div className="sgc-dir-head">
              <h3 className="sgc-dir-subtitle">Speech</h3>
              <span className="sgc-dir-count">{audioOnlyList.length}</span>
            </div>
            <div className="sgc-dir-blurb">
              End-to-end speech, voice generation, and text-to-speech models.
            </div>
            {renderGrid(audioOnlyList, highlightTag, "audio-speech", "Speech")}
          </section>
        ) : null}
      </div>
    );
  };

  const useCaseBlurbs = {
    "vlm-mllm": "Language models with visual or other non-text inputs. Supported inputs can vary by checkpoint and serving configuration.",
    dllm: "Diffusion and hybrid language models. Check each recipe for supported decoding modes. Some serve only the autoregressive path.",
    ocr: "Dedicated optical character recognition and document-parsing models for multi-page text, tables, formulas, and charts.",
    embeddings: "Encode each input as a vector for similarity search or retrieval.",
    reranking: "Score candidate documents against a query to reorder search results.",
    "decision-making": "Models trained to score choices, yes-or-no questions, and ordered ratings without generating text.",
    "image-generation": "Text-to-image generators, instruction-guided image editors, and layered design models.",
    "video-generation": "Text-to-video, image-to-video, video-and-audio, character animation, and video super-resolution models.",
  };

  const renderUseCaseSection = (tag, list) => {
    if (!list.length) return null;
    if (tag === "robotics") {
      const actionList = list.filter((m) => (m.modalities || []).includes("action"));
      const worldList = list.filter((m) => (m.modalities || []).includes("video"));
      const otherList = list.filter(
        (m) => !(m.modalities || []).includes("action") && !(m.modalities || []).includes("video")
      );
      const hasOverlap = actionList.some((m) => (m.modalities || []).includes("video"));
      return (
        <div key={tag} className="sgc-dir-sections">
          <div className="sgc-dir-section">
            <div className="sgc-dir-head">
              <h2 className="sgc-dir-title">{useCaseLabels.robotics || "Robotics & Physical AI"}</h2>
              <span className="sgc-dir-count">{list.length}</span>
            </div>
            <div className="sgc-dir-blurb">
              Action policies for robot control alongside world models and simulators used to roll out scenes under control inputs.
              {hasOverlap ? " Models outputting both actions and video appear in both subsections." : null}
            </div>
          </div>
          {actionList.length ? (
            <section className="sgc-dir-section" aria-label="Action policies">
              <div className="sgc-dir-head">
                <h3 className="sgc-dir-subtitle">Action policies</h3>
                <span className="sgc-dir-count">{actionList.length}</span>
              </div>
              {renderRoleBlurb(true)}
              {renderGrid(actionList, null, "robotics-action", "action policy")}
            </section>
          ) : null}
          {worldList.length ? (
            <section className="sgc-dir-section" aria-label="World models and simulation">
              <div className="sgc-dir-head">
                <h3 className="sgc-dir-subtitle">World models and simulation</h3>
                <span className="sgc-dir-count">{worldList.length}</span>
              </div>
              {renderRoleBlurb(false)}
              {renderGrid(worldList, null, "robotics-world", "world")}
            </section>
          ) : null}
          {otherList.length ? (
            <section className="sgc-dir-section" aria-label="Other Robotics & Physical AI models">
              <div className="sgc-dir-head">
                <h3 className="sgc-dir-subtitle">Other Robotics &amp; Physical AI models</h3>
                <span className="sgc-dir-count">{otherList.length}</span>
              </div>
              {renderGrid(otherList, null, "robotics-other", "other robotics")}
            </section>
          ) : null}
        </div>
      );
    }
    if (tag === "video-generation") {
      const jointAudioList = list.filter((m) => (m.modalities || []).includes("audio"));
      const videoOnlyList = list.filter((m) => !(m.modalities || []).includes("audio"));
      return (
        <div key={tag} className="sgc-dir-sections">
          <div className="sgc-dir-section">
            <div className="sgc-dir-head">
              <h2 className="sgc-dir-title">{useCaseLabels[tag] || tag}</h2>
              <span className="sgc-dir-count">{list.length}</span>
            </div>
            <div className="sgc-dir-blurb">{useCaseBlurbs[tag]}</div>
          </div>
          {jointAudioList.length ? (
            <section className="sgc-dir-section" aria-label="Video + Audio">
              <div className="sgc-dir-head">
                <h3 className="sgc-dir-subtitle">Video + Audio</h3>
                <span className="sgc-dir-count">{jointAudioList.length}</span>
              </div>
              <div className="sgc-dir-blurb">
                Generate video and synchronized audio together, or animate video from a supplied driving soundtrack.
              </div>
              {renderGrid(jointAudioList, null, "video-audio", "Video + Audio")}
            </section>
          ) : null}
          {videoOnlyList.length ? (
            <section className="sgc-dir-section" aria-label="Video">
              <div className="sgc-dir-head">
                <h3 className="sgc-dir-subtitle">Video</h3>
                <span className="sgc-dir-count">{videoOnlyList.length}</span>
              </div>
              <div className="sgc-dir-blurb">
                Text-to-video, image-to-video, character animation, and video super-resolution models.
              </div>
              {renderGrid(videoOnlyList, null, "video-only", "Video")}
            </section>
          ) : null}
        </div>
      );
    }
    return (
      <section key={tag} className="sgc-dir-section" aria-label={useCaseLabels[tag] || tag}>
        <div className="sgc-dir-head">
          <h2 className="sgc-dir-title">{useCaseLabels[tag] || tag}</h2>
          <span className="sgc-dir-count">{list.length}</span>
        </div>
        {hasOwn(useCaseBlurbs, tag) ? <div className="sgc-dir-blurb">{useCaseBlurbs[tag]}</div> : null}
        {renderGrid(list, null, tag, useCaseLabels[tag])}
      </section>
    );
  };

  const renderContent = () => {
    if (!filtered.length) {
      return (
        <div className="sgc-dir-empty">
          <div className="sgc-dir-empty-title">No matching models</div>
          <button type="button" className="sgc-dir-btn" onClick={resetAll}>
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.429" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ display: "block", flexShrink: 0 }}>
              <path d="M3.45 5.38A5.25 5.25 0 1 1 2.75 8" />
              <path d="M3.45 2.75v2.63h2.63" />
            </svg>
            <span>Reset filters</span>
          </button>
        </div>
      );
    }

    if (provider) {
      return (
        <section className="sgc-dir-section" aria-label={provider}>
          <div className="sgc-dir-head sgc-provider-head">
            <h2 className="sgc-dir-title" tabIndex={-1}>{provider}</h2>
            <span className="sgc-dir-count">{filtered.length}</span>
          </div>
          {renderGrid(filtered, null, "provider", provider)}
        </section>
      );
    }

    if (isShort) return renderGrid(filtered, null);

    if (trimmedQuery || filters.length) {
      return renderGrid(filtered, isUseCases ? null : selected);
    }

    if (roleModality) {
      const isActionRole = roleModality === "action";
      const roleTitle = isActionRole ? "Action policies" : "World models and simulation";
      return (
        <section className="sgc-dir-section" aria-label={roleTitle}>
          <div className="sgc-dir-head">
            <h2 className="sgc-dir-title">{roleTitle}</h2>
            <span className="sgc-dir-count">{filtered.length}</span>
          </div>
          {renderRoleBlurb(isActionRole)}
          {renderGrid(filtered, null, "role", isActionRole ? "action policy" : "world")}
        </section>
      );
    }

    if (isUseCases) {
      const activeKeys = selected ? [selected] : useCaseKeys;
      return (
        <div className="sgc-dir-sections">
          {activeKeys.map((tag) =>
            renderUseCaseSection(
              tag,
              filtered.filter((m) => (m.use_cases || []).includes(tag))
            )
          )}
        </div>
      );
    }

    if (selected) {
      return (
        <section className="sgc-dir-section" aria-label={modLabels[selected] || selected}>
          <div className="sgc-dir-head">
            <h2 className="sgc-dir-title">{modLabels[selected] || selected}</h2>
            <span className="sgc-dir-count">{filtered.length}</span>
            {selected === "action" ? (
              <a className="sgc-dir-link" href="/cookbook/browse/by-use-case#robotics">
                Robotics &amp; Physical AI
              </a>
            ) : null}
          </div>
          {renderModalityBlurb(selected)}
          {selected === "audio" ? renderAudioSubsections(filtered, selected) : renderGrid(filtered, selected, "", modLabels[selected])}
        </section>
      );
    }

    return (
      <div className="sgc-dir-sections">
        {modKeys.map((tag) => {
          const list = models.filter((m) => (m.modalities || []).includes(tag));
          if (!list.length) return null;
          return (
            <section key={tag} className="sgc-dir-section" aria-label={modLabels[tag] || tag}>
              <div className="sgc-dir-head">
                <h2 className="sgc-dir-title">{modLabels[tag] || tag}</h2>
                <span className="sgc-dir-count">{list.length}</span>
                {tag === "action" ? (
                  <a className="sgc-dir-link" href="/cookbook/browse/by-use-case#robotics">
                    Robotics &amp; Physical AI
                  </a>
                ) : null}
              </div>
              {renderModalityBlurb(tag)}
              {tag === "audio" ? renderAudioSubsections(list, tag) : renderGrid(list, tag, "", modLabels[tag])}
            </section>
          );
        })}
      </div>
    );
  };

  // Rendering the cards first records which lists are cut short.
  const content = renderContent();
  const scopeText = isUseCases && !hasFilters ? `${baseModels.length} models across featured use cases`
    : hasFilters ? `${filtered.length} of ${baseModels.length} ${isUseCases ? "featured " : ""}models`
    : `${baseModels.length} models`;
  const statusText = partialGrids.length ? `${scopeText} (showing ${partialGrids.join(", ")} models)`
    : isUseCases && !hasFilters ? scopeText
    : `Showing ${filtered.length} of ${baseModels.length} ${isUseCases ? "featured " : ""}models`;

  if (isShort) {
    return <div ref={dirRef} className="not-prose sgc-dir">{content}</div>;
  }

  return (
    <div ref={dirRef} className="not-prose sgc-dir">
      <section className="sgc-dir-bar" aria-label={isUseCases ? "Filter models by use case" : "Filter models by modality"}>
        <div className="sgc-dir-search-row">
          <label htmlFor="sgc-dir-search" className="sr-only">
            Search cookbook models
          </label>
          <svg
            className="sgc-dir-search-icon"
            width="16"
            height="16"
            viewBox="0 0 16 16"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="7.25" cy="7.25" r="4.25" />
            <path d="M10.35 10.35 13.25 13.25" />
          </svg>
          <input
            ref={searchInputRef}
            id="sgc-dir-search"
            type="search"
            className="sgc-dir-search"
            placeholder="Search by model, provider, or tag"
            role="combobox"
            aria-autocomplete="list"
            aria-expanded={suggestions.length > 0}
            aria-controls={suggestions.length ? "sgc-dir-options" : undefined}
            aria-activedescendant={activeOptionId || undefined}
            value={query}
            onFocus={() => setSuggestOpen(true)}
            onBlur={() => setSuggestOpen(false)}
            onChange={(e) => { setQuery(e.target.value); setSuggestOpen(true); setCursor(0); }}
            onKeyDown={(e) => {
              if (e.nativeEvent?.isComposing) return;
              if (e.key === "Escape") {
                e.preventDefault();
                if (suggestions.length) setSuggestOpen(false);
                else setQuery("");
              } else if (trimmedQuery && !suggestOpen && e.key === "ArrowDown") {
                e.preventDefault();
                setCursor(0);
                setSuggestOpen(true);
              } else if (suggestions.length && ["ArrowDown", "ArrowUp", "Enter"].includes(e.key)) {
                e.preventDefault();
                if (e.key === "Enter") choose(suggestions[active]);
                else setCursor((active + (e.key === "ArrowDown" ? 1 : -1) + suggestions.length) % suggestions.length);
              }
            }}
          />
          {query ? (
            <button
              type="button"
              className="sgc-dir-clear-btn"
              aria-label="Clear search"
              onClick={() => {
                clearSearch();
                const input = document.getElementById("sgc-dir-search");
                if (input) input.focus();
              }}
            >
              <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.429" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M4.25 4.25 11.75 11.75" />
                <path d="M11.75 4.25 4.25 11.75" />
              </svg>
            </button>
          ) : null}
          {suggestions.length ? (
            <div
              id="sgc-dir-options"
              role="listbox"
              aria-label="Search suggestions"
              className="sgc-dir-options"
              data-placement={suggestPlaceTop ? "top" : "bottom"}
              style={{ maxHeight: `${suggestMenuMaxH}px` }}
            >
              {["Tags", "Models"].map((group) => {
                const items = suggestions.filter((item) => group === "Tags" ? item.tag : item.href);
                return items.length ? (
                  <div key={group} role="group" aria-label={group}>
                    <span className="sgc-dir-label" aria-hidden="true">{group}</span>
                    {items.map((item) => {
                      const i = suggestions.indexOf(item);
                      return (
                        <div key={item.href || item.tag.id} id={`sgc-dir-option-${i}`} role="option" aria-selected={i === active}
                          onMouseDown={(e) => e.preventDefault()} onClick={() => choose(item)}>
                          {item.label}{item.detail ? `, ${item.detail}` : ""}{item.count != null ? ` (${item.count})` : ""}
                        </div>
                      );
                    })}
                  </div>
                ) : null;
              })}
            </div>
          ) : null}
        </div>

        <div className="sgc-dir-row">
          <span className="sgc-dir-label"><span>{isUseCases ? "Use case" : "Modality"}</span></span>
          {(() => {
            const mobileVal = roleModality
              ? (roleModality === "action" ? "action-policies" : "world-models-and-simulation")
              : (selected || "");
            const mobileOptions = [
              { value: "", label: isUseCases ? "All use cases" : `All (${matches.length})` },
              ...(roleModality === "action" ? [{ value: "action-policies", label: `Action policies (${filtered.length})` }] : []),
              ...(roleModality === "video" ? [{ value: "world-models-and-simulation", label: `World models and simulation (${filtered.length})` }] : []),
              ...keys.map((tag) => ({ value: tag, label: `${labels[tag] || tag} (${counts[tag] || 0})` })),
            ];
            const currentIdx = Math.max(0, mobileOptions.findIndex((opt) => opt.value === mobileVal));
            const currentOpt = mobileOptions[currentIdx] || mobileOptions[0];
            const openMobileMenu = () => {
              syncMobileMenuLayout(mobileOptions.length);
              setMobileSelectIdx(currentIdx);
              setMobileSelectOpen(true);
            };
            const pickMobileOption = (opt) => {
              if (!opt) return;
              navigate(opt.value, filters);
              closeMobileSelect();
              if (mobileSelectTriggerRef.current && typeof mobileSelectTriggerRef.current.focus === "function") {
                mobileSelectTriggerRef.current.focus();
              }
            };
            return (
              <div
                ref={mobileSelectWrapRef}
                className="sgc-dir-mobile-select-wrap"
                data-open={mobileSelectOpen ? "true" : "false"}
              >
                <button
                  type="button"
                  ref={mobileSelectTriggerRef}
                  className="sgc-dir-mobile-select"
                  role="combobox"
                  aria-haspopup="listbox"
                  aria-expanded={mobileSelectOpen}
                  aria-controls={mobileSelectOpen ? "sgc-dir-mobile-menu" : undefined}
                  aria-activedescendant={mobileSelectOpen ? `sgc-dir-mobile-opt-${mobileSelectIdx}` : undefined}
                  aria-label={isUseCases ? "Filter by use case" : "Filter by output modality"}
                  onClick={() => {
                    if (mobileSelectOpen) cancelMenuExit("sgc-dir-mobile-menu") || closeMobileSelect();
                    else openMobileMenu();
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                      e.preventDefault();
                      if (!mobileSelectOpen) openMobileMenu();
                      else {
                        const delta = e.key === "ArrowDown" ? 1 : -1;
                        setMobileSelectIdx((idx) => (idx + delta + mobileOptions.length) % mobileOptions.length);
                      }
                    } else if (e.key === "Home" && mobileSelectOpen) {
                      e.preventDefault();
                      setMobileSelectIdx(0);
                    } else if (e.key === "End" && mobileSelectOpen) {
                      e.preventDefault();
                      setMobileSelectIdx(mobileOptions.length - 1);
                    } else if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      if (!mobileSelectOpen) openMobileMenu();
                      else pickMobileOption(mobileOptions[mobileSelectIdx]);
                    } else if (e.key === "Tab" && mobileSelectOpen) {
                      setMobileSelectOpen(false);
                    }
                  }}
                >
                  <span className="sgc-dir-mobile-select-value">{currentOpt ? currentOpt.label : ""}</span>
                  <svg
                    className="sgc-dir-mobile-select-chevron"
                    width="13"
                    height="13"
                    viewBox="0 0 16 16"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.538"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M4.5 6.25 8 9.75l3.5-3.5" />
                  </svg>
                </button>
                {mobileSelectOpen ? (
                  <div
                    id="sgc-dir-mobile-menu"
                    role="listbox"
                    aria-label={isUseCases ? "Filter by use case" : "Filter by output modality"}
                    className="sgc-dir-mobile-select-menu"
                    data-placement={mobileSelectPlaceTop ? "top" : "bottom"}
                    style={{ maxHeight: `${mobileSelectMenuMaxH}px` }}
                  >
                    {mobileOptions.map((opt, idx) => {
                      const active = opt.value === mobileVal;
                      const highlighted = idx === mobileSelectIdx;
                      return (
                        <button
                          key={opt.value || "__all__"}
                          id={`sgc-dir-mobile-opt-${idx}`}
                          type="button"
                          role="option"
                          tabIndex={-1}
                          aria-selected={active}
                          data-highlighted={highlighted ? "true" : "false"}
                          className="sgc-dir-mobile-select-option"
                          onMouseEnter={() => setMobileSelectIdx(idx)}
                          onMouseDown={(e) => e.preventDefault()}
                          onClick={() => pickMobileOption(opt)}
                        >
                          <span>{opt.label}</span>
                          {active ? (
                            <svg
                              className="sgc-dir-mobile-select-check"
                              width="14"
                              height="14"
                              viewBox="0 0 16 16"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="1.429"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              aria-hidden="true"
                            >
                              <path d="M2.75 8.4 6.2 11.85 13.25 4.15" />
                            </svg>
                          ) : null}
                        </button>
                      );
                    })}
                  </div>
                ) : null}
              </div>
            );
          })()}
          <div className="sgc-dir-pills" role="group" aria-label={isUseCases ? "Filter by use case" : "Filter by output modality"}>
            <button
              type="button"
              className="sgc-pill"
              aria-pressed={selected === null && roleModality === null ? "true" : "false"}
              data-active={selected === null && roleModality === null ? "true" : undefined}
              onClick={() => navigate("", filters)}
            >
              <span>{isUseCases ? "All use cases" : "All"}</span>
              {!isUseCases ? <span className="sgc-pill-count" style={countWidth(baseModels.length)}>{matches.length}</span> : null}
            </button>
            {keys.map((tag) => (
              <button
                key={tag}
                type="button"
                className="sgc-pill"
                aria-pressed={selected === tag ? "true" : "false"}
                data-active={selected === tag ? "true" : undefined}
                onClick={() => toggleTag(tag)}
              >
                <span>{labels[tag] || tag}</span>
                <span className="sgc-pill-count" style={countWidth(totalFor(tag))}>{counts[tag] || 0}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Under the modality row, so choosing a filter never moves the row. */}
        {(filters.length > 0 || provider) && (
          <div className="sgc-dir-pills" role="group" aria-label={marks ? "Selected filters" : "Selected tags"}>
            {provider ? (
              <button type="button" className="sgc-pill" data-active="true" aria-label={`Remove ${provider} filter`}
                onClick={() => navigate(hash, filters, null)}>
                <span>{provider}</span>
                <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.667" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M4.25 4.25 11.75 11.75" />
                  <path d="M11.75 4.25 4.25 11.75" />
                </svg>
              </button>
            ) : null}
            {filters.map((tag) => (
              <button key={tag.id} type="button" className="sgc-pill" data-active="true" aria-label={`Remove ${tag.terms[0]} filter`}
                onClick={() => navigate(hash, filters.filter((f) => f.id !== tag.id))}>
                <span>{tag.terms[0]}</span>
                <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.667" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M4.25 4.25 11.75 11.75" />
                  <path d="M11.75 4.25 4.25 11.75" />
                </svg>
              </button>
            ))}
          </div>
        )}
      </section>

      {renderProviderShelf()}

      {providers.length > 0 && hasFilters ? (
        <button type="button" className="sgc-dir-link sgc-dir-back" onClick={backToProviders}>
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.429" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M9.75 3.75 5.5 8l4.25 4.25" />
          </svg>
          <span>All providers</span>
        </button>
      ) : null}

      <div className="sgc-dir-status-bar">
        <div className="sgc-dir-status" aria-live="polite">
          {statusText}
        </div>
        {hasFilters ? (
          <button type="button" className="sgc-dir-link" onClick={resetAll}>
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.429" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ display: "block", flexShrink: 0 }}>
              <path d="M3.45 5.38A5.25 5.25 0 1 1 2.75 8" />
              <path d="M3.45 2.75v2.63h2.63" />
            </svg>
            <span>Reset filters</span>
          </button>
        ) : null}
      </div>

      {content}
    </div>
  );
};
