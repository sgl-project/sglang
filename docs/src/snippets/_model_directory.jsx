// Shared by the cookbook browse pages and section overviews.
// Mintlify isolates exports at hydration, so helpers live here and the
// generated cookbookModelIndex arrives via the `index` prop.

export const ModelDirectory = ({ index, mode = "modalities", section }) => {
  const allModels = index?.models || [];
  const models = section ? allModels.filter((m) => m.section === section) : allModels;
  const vocab = (index && index.vocabulary) || {};
  const modLabels = vocab.modalities || {};
  const useCaseLabels = vocab.use_cases || {};
  const isUseCases = mode === "use-cases";
  const tagPage = section ? "" : "/cookbook/browse/by-modality";

  const hasOwn = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);
  const textPreviewLimit = 24;
  const modOrderBase = ["text", "image", "video", "action", "audio", "3d"];
  const modKeys = [
    ...modOrderBase.filter((k) => hasOwn(modLabels, k)),
    ...Object.keys(modLabels).filter((k) => !modOrderBase.includes(k)),
  ].filter((k) => !section || models.some((m) => m.modalities.includes(k)));
  const useCaseKeys = Object.keys(useCaseLabels);

  const [hash, setHash] = useState("");
  const [query, setQuery] = useState("");
  const [filters, setFilters] = useState([]);
  const [suggestOpen, setSuggestOpen] = useState(false);
  const [cursor, setCursor] = useState(0);
  const [showAllText, setShowAllText] = useState(false);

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
  const hasFilters = Boolean(selected || roleModality || trimmedQuery || filters.length);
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
  // Keep the existing modality, use-case and robotics deep links. Repeated
  // tag parameters narrow the result set without taking over the fragment.
  useEffect(() => {
    const sync = () => {
      const url = new URL(window.location.href);
      const ids = new Set(url.searchParams.getAll("tag"));
      setHash(url.hash);
      setFilters([...ids].map((id) => tags.find((t) => t.id === id)).filter(Boolean));
    };
    sync();
    window.addEventListener("hashchange", sync);
    window.addEventListener("popstate", sync);
    return () => {
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("popstate", sync);
    };
  }, [isUseCases, index]);

  const navigate = (nextHash, nextFilters) => {
    const url = new URL(window.location.href);
    url.hash = nextHash;
    url.searchParams.delete("tag");
    for (const tag of nextFilters) url.searchParams.append("tag", tag.id);
    if (url.href !== window.location.href) window.history.pushState(window.history.state, "", url);
    setHash(url.hash);
    setFilters(nextFilters);
  };
  const toggleTag = (id) => navigate(selected === id && !roleModality ? "" : id, filters);
  const clearSearch = () => {
    setQuery("");
    setSuggestOpen(false);
    setCursor(0);
  };
  const resetAll = () => {
    navigate("", []);
    clearSearch();
  };
  // Card tags link to all matches. A fragment-only or same-URL navigation
  // can leave the current component mounted with the old search still active.
  const onTagClick = (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    clearSearch();
    if (section) {
      event.preventDefault();
      const { hash, searchParams } = new URL(event.currentTarget.href);
      const id = searchParams.get("tag");
      navigate(hash, hash ? [] : tags.filter((tag) => tag.id === id));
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
  const available = baseModels.filter((m) => filters.every((tag) => hasTag(m, tag)));
  const matches = available.filter(matchesQuery);
  for (const m of matches) for (const id of m[facetField]) counts[id] += 1;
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
          Models that output audio alongside video (generated jointly or muxed from a driving soundtrack) or end-to-end speech (excludes standalone ASR and TTS pipelines).
        </div>
      );
    }
    if (tag === "3d") {
      return <div className="sgc-dir-blurb">Models that generate 3D meshes.</div>;
    }
    return null;
  };

  const renderGrid = (items, compact, highlightTag) => {
    if (!items.length) return null;
    return (
      <div
        className={`sgc-model-grid${compact ? " sgc-model-grid--compact" : ""}`}
        role="list"
      >
        {items.map((m) => {
          const desc = cleanText(m.description);
          return (
            <div key={m.href} className="sgc-model-item" role="listitem">
              <div className="sgc-model-card">
                <a className="sgc-model-card-link" href={m.href}>
                  <span className="sgc-model-card-vendor">{m.vendor}</span>
                  <span className="sgc-model-card-title">{m.title}</span>
                  {desc && !compact ? (
                    <span className="sgc-model-card-description" title={desc}>{desc}</span>
                  ) : null}
                </a>
                <div className="sgc-model-card-tags">
                  {m.modalities.map((id) => (
                    <a key={id} className="sgc-model-tag" href={`${tagPage}#${id}`} onClick={onTagClick}
                      data-current={id === highlightTag ? "true" : undefined}>
                      {modLabels[id]}
                    </a>
                  ))}
                  {[...(m.capabilities || []), ...m.use_cases.filter((id) => vocab.tasks?.includes(id))].map((id) => (
                    <a key={id} className="sgc-model-tag" href={`${tagPage}?tag=${id}`} onClick={onTagClick}
                      data-current={filters.some((f) => f.id === id) ? "true" : undefined}>
                      {capabilities[id]?.[0] || useCaseLabels[id]}
                    </a>
                  ))}
                </div>
              </div>
            </div>
          );
        })}
      </div>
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
            {renderGrid(videoAudioList, false, highlightTag)}
          </section>
        ) : null}
        {audioOnlyList.length ? (
          <section className="sgc-dir-section" aria-label="Speech">
            <div className="sgc-dir-head">
              <h3 className="sgc-dir-subtitle">Speech</h3>
              <span className="sgc-dir-count">{audioOnlyList.length}</span>
            </div>
            <div className="sgc-dir-blurb">
              End-to-end speech and voice generation models.
            </div>
            {renderGrid(audioOnlyList, false, highlightTag)}
          </section>
        ) : null}
      </div>
    );
  };

  const useCaseBlurbs = {
    "vlm-mllm": "Language models with visual or other non-text inputs. Supported inputs can vary by checkpoint and serving configuration.",
    dllm: "Diffusion and hybrid language models. Check each recipe for supported decoding modes; some serve only the autoregressive path.",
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
              {renderGrid(actionList, false, null)}
            </section>
          ) : null}
          {worldList.length ? (
            <section className="sgc-dir-section" aria-label="World models and simulation">
              <div className="sgc-dir-head">
                <h3 className="sgc-dir-subtitle">World models and simulation</h3>
                <span className="sgc-dir-count">{worldList.length}</span>
              </div>
              {renderRoleBlurb(false)}
              {renderGrid(worldList, false, null)}
            </section>
          ) : null}
          {otherList.length ? (
            <section className="sgc-dir-section" aria-label="Other Robotics & Physical AI models">
              <div className="sgc-dir-head">
                <h3 className="sgc-dir-subtitle">Other Robotics &amp; Physical AI models</h3>
                <span className="sgc-dir-count">{otherList.length}</span>
              </div>
              {renderGrid(otherList, false, null)}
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
              {renderGrid(jointAudioList, false, null)}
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
              {renderGrid(videoOnlyList, false, null)}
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
        {renderGrid(list, false, null)}
      </section>
    );
  };

  const renderContent = () => {
    if (!filtered.length) {
      return (
        <div className="sgc-dir-empty">
          <div className="sgc-dir-empty-title">No matching models</div>
          <button type="button" className="sgc-dir-btn" onClick={resetAll}>
            Reset filters
          </button>
        </div>
      );
    }

    if (trimmedQuery || filters.length) {
      return renderGrid(filtered, false, isUseCases ? null : selected);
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
          {renderGrid(filtered, false, null)}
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
          {selected === "audio" ? renderAudioSubsections(filtered, selected) : renderGrid(filtered, selected === "text", selected)}
        </section>
      );
    }

    return (
      <div className="sgc-dir-sections">
        {modKeys.map((tag) => {
          const list = models.filter((m) => (m.modalities || []).includes(tag));
          if (!list.length) return null;
          const isText = tag === "text";
          const visible = isText && !showAllText ? list.slice(0, textPreviewLimit) : list;
          const remaining = list.length - visible.length;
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
              {tag === "audio" ? renderAudioSubsections(visible, tag) : renderGrid(visible, isText, tag)}
              {isText && list.length > textPreviewLimit ? (
                <div className="sgc-dir-expand">
                  <button
                    type="button"
                    className="sgc-dir-btn"
                    aria-expanded={showAllText ? "true" : "false"}
                    onClick={() => setShowAllText((v) => !v)}
                  >
                    {showAllText ? "Show fewer Text models" : `Show all ${list.length} Text models (${remaining} more)`}
                  </button>
                </div>
              ) : null}
            </section>
          );
        })}
      </div>
    );
  };

  const isTextPreview =
    !isUseCases && !hasFilters && !showAllText && (counts.text || 0) > textPreviewLimit;
  const statusText = isTextPreview
    ? `${baseModels.length} models (showing first ${textPreviewLimit} of ${counts.text} Text models)`
    : isUseCases && !hasFilters ? `${baseModels.length} models across featured use cases`
    : `Showing ${filtered.length} of ${baseModels.length} ${isUseCases ? "featured " : ""}models`;

  return (
    <div className="not-prose sgc-dir">
      <section className="sgc-dir-bar" aria-label={isUseCases ? "Filter models by use case" : "Filter models by modality"}>
        <div className="sgc-dir-search-row">
          <label htmlFor="sgc-dir-search" className="sr-only">
            Search cookbook models
          </label>
          <input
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
            <button type="button" className="sgc-dir-btn" aria-label="Clear search" onClick={() => setQuery("")}>
              Clear
            </button>
          ) : null}
          {suggestions.length ? (
            <div id="sgc-dir-options" role="listbox" aria-label="Search suggestions" className="sgc-dir-options">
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
                          {item.label}{item.detail ? ` · ${item.detail}` : ""}{item.count != null ? ` (${item.count})` : ""}
                        </div>
                      );
                    })}
                  </div>
                ) : null;
              })}
            </div>
          ) : null}
        </div>

        {filters.length > 0 && (
          <div className="sgc-dir-pills" role="group" aria-label="Selected tags">
            {filters.map((tag) => (
              <button key={tag.id} type="button" className="sgc-pill" aria-label={`Remove ${tag.terms[0]} filter`}
                onClick={() => navigate(hash, filters.filter((f) => f.id !== tag.id))}>
                {tag.terms[0]} <span aria-hidden="true">&times;</span>
              </button>
            ))}
          </div>
        )}

        <div className="sgc-dir-row">
          <span className="sgc-dir-label">{isUseCases ? "Use case" : "Modality"}</span>
          <div className="sgc-dir-pills" role="group" aria-label={isUseCases ? "Filter by use case" : "Filter by output modality"}>
            <button
              type="button"
              className="sgc-pill"
              aria-pressed={selected === null && roleModality === null ? "true" : "false"}
              data-active={selected === null && roleModality === null ? "true" : undefined}
              onClick={() => navigate("", filters)}
            >
              <span>{isUseCases ? "All use cases" : "All"}</span>
              {!isUseCases ? <span className="sgc-pill-count">{matches.length}</span> : null}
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
                <span className="sgc-pill-count">{counts[tag] || 0}</span>
              </button>
            ))}
          </div>
        </div>
      </section>

      <div className="sgc-dir-status-bar">
        <div className="sgc-dir-status" aria-live="polite">
          {statusText}
        </div>
        {hasFilters ? (
          <button type="button" className="sgc-dir-link" onClick={resetAll}>
            Reset filters
          </button>
        ) : null}
      </div>

      {renderContent()}
    </div>
  );
};
