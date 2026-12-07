// Single-export interactive directory for /cookbook/browse/by-modality and
// /cookbook/browse/by-use-case. Mintlify isolates each snippet export at
// hydration and forbids cross-snippet imports, so helpers live inside this
// component and cookbookModelIndex arrives via the `index` prop.

export const ModelDirectory = ({ index, mode = "modalities" }) => {
  const models = (index && index.models) || [];
  const vocab = (index && index.vocabulary) || {};
  const modLabels = vocab.modalities || {};
  const useCaseLabels = vocab.use_cases || {};
  const isUseCases = mode === "use-cases";

  const hasOwn = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);
  const textPreviewLimit = 24;
  const modOrderBase = ["text", "image", "video", "action", "audio", "3d"];
  const modKeys = [
    ...modOrderBase.filter((k) => hasOwn(modLabels, k)),
    ...Object.keys(modLabels).filter((k) => !modOrderBase.includes(k)),
  ];
  const useCaseKeys = Object.keys(useCaseLabels);

  const [selected, setSelected] = useState(null);
  const [roleModality, setRoleModality] = useState(null);
  const [query, setQuery] = useState("");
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
    if (hasOwn(modLabels, slug)) return { selected: slug, roleModality: null };
    return { selected: null, roleModality: null };
  };

  useEffect(() => {
    if (typeof window === "undefined") return;
    const syncFromHash = () => {
      const next = parseHash(window.location.hash);
      setSelected(next.selected);
      setRoleModality(next.roleModality);
    };
    syncFromHash();
    window.addEventListener("hashchange", syncFromHash);
    window.addEventListener("popstate", syncFromHash);
    return () => {
      window.removeEventListener("hashchange", syncFromHash);
      window.removeEventListener("popstate", syncFromHash);
    };
  }, [isUseCases]);

  const writeHash = (nextSelected) => {
    if (typeof window === "undefined") return;
    const hash = nextSelected ? `#${nextSelected}` : "";
    const base = `${window.location.pathname}${window.location.search}`;
    const target = hash ? `${base}${hash}` : base;
    if (`${window.location.pathname}${window.location.search}${window.location.hash}` !== target) {
      window.history.pushState(window.history.state, "", target);
    }
  };

  const toggleTag = (tag) => {
    const next = selected === tag && !roleModality ? null : tag;
    setSelected(next);
    setRoleModality(null);
    writeHash(next);
  };

  const resetAll = () => {
    setSelected(null);
    setRoleModality(null);
    setQuery("");
    writeHash(null);
  };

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
  for (const m of baseModels) {
    const fieldValues = isUseCases ? m.use_cases || [] : m.modalities || [];
    for (const t of fieldValues) {
      if (hasOwn(counts, t)) counts[t] += 1;
    }
  }

  const trimmedQuery = query.trim().toLowerCase();
  const hasFilters = Boolean(selected || roleModality || trimmedQuery);

  const matchesQuery = (m) => {
    if (!trimmedQuery) return true;
    const haystack = [
      m.title,
      m.vendor,
      m.section,
      cleanText(m.description),
      ...(m.modalities || []).map((t) => `${t} ${modLabels[t] || ""}`),
      ...(m.use_cases || []).map((u) => `${u} ${useCaseLabels[u] || ""}`),
    ]
      .join(" ")
      .toLowerCase();
    return trimmedQuery.split(/\s+/).every((part) => haystack.includes(part));
  };

  const filtered = baseModels.filter((m) => {
    if (selected) {
      const fieldValues = isUseCases ? m.use_cases || [] : m.modalities || [];
      if (!fieldValues.includes(selected)) return false;
    }
    if (roleModality && !(m.modalities || []).includes(roleModality)) return false;
    return matchesQuery(m);
  });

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
          Generative audio models producing synchronized video soundtracks or end-to-end speech (excludes standalone ASR and TTS pipelines).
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
              <a className="sgc-model-card" href={m.href}>
                <span className="sgc-model-card-vendor">{m.vendor}</span>
                <span className="sgc-model-card-title">{m.title}</span>
                {desc && !compact ? (
                  <span className="sgc-model-card-description" title={desc}>
                    {desc}
                  </span>
                ) : null}
                <span className="sgc-model-card-tags">
                  {(m.modalities || []).map((tag) => (
                    <span
                      key={tag}
                      className="sgc-model-tag"
                      data-current={tag === highlightTag ? "true" : undefined}
                    >
                      {modLabels[tag] || tag}
                    </span>
                  ))}
                </span>
              </a>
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
              Joint video-and-audio models that generate sound alongside video.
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
    ocr: "Dedicated optical character recognition and document-parsing models for multi-page text, tables, formulas, and charts.",
    "embeddings-reranking": "Text and multimodal embedding models alongside neural rerankers for retrieval and search pipelines.",
    "decision-making": "Models trained to score choices, yes-or-no questions, and ordered ratings without generating text.",
    "image-generation": "Text-to-image generators, instruction-guided image editors, and layered design models.",
    "video-generation": "Text-to-video, image-to-video, joint video-and-audio, character animation, and video super-resolution models.",
  };

  const renderUseCaseSection = (tag, list) => {
    if (!list.length) return null;
    if (tag === "robotics") {
      const actionList = list.filter((m) => (m.modalities || []).includes("action"));
      const worldList = list.filter((m) => (m.modalities || []).includes("video"));
      const otherList = list.filter(
        (m) => !(m.modalities || []).includes("action") && !(m.modalities || []).includes("video")
      );
      return (
        <div key={tag} className="sgc-dir-sections">
          <div className="sgc-dir-section">
            <div className="sgc-dir-head">
              <h2 className="sgc-dir-title">{useCaseLabels.robotics || "Robotics & Physical AI"}</h2>
              <span className="sgc-dir-count">{list.length}</span>
            </div>
            <div className="sgc-dir-blurb">
              Action policies for robot control alongside world models and simulators used to roll out scenes under control inputs.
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
                Generate video and synchronized sound together in one pass.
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

    if (trimmedQuery) {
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
    !isUseCases && !selected && !trimmedQuery && !showAllText && (counts.text || 0) > textPreviewLimit;
  const statusText = isTextPreview
    ? `${baseModels.length} models (showing first ${textPreviewLimit} of ${counts.text} Text models)`
    : `Showing ${filtered.length} of ${baseModels.length} models`;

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
            placeholder={`Search ${isUseCases ? baseModels.length : models.length} models by name or provider`}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape" && query) setQuery("");
            }}
          />
          {query ? (
            <button type="button" className="sgc-dir-btn" aria-label="Clear search" onClick={() => setQuery("")}>
              Clear
            </button>
          ) : null}
        </div>

        <div className="sgc-dir-row">
          <span className="sgc-dir-label">{isUseCases ? "Use case" : "Modality"}</span>
          <div className="sgc-dir-pills" role="group" aria-label={isUseCases ? "Filter by use case" : "Filter by output modality"}>
            <button
              type="button"
              className="sgc-pill"
              aria-pressed={selected === null && roleModality === null ? "true" : "false"}
              data-active={selected === null && roleModality === null ? "true" : undefined}
              onClick={() => {
                setSelected(null);
                setRoleModality(null);
                writeHash(null);
              }}
            >
              <span>All</span>
              <span className="sgc-pill-count">{baseModels.length}</span>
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
