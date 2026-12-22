// Community notes: reader tips for a cookbook page, shown as a collapsible panel
// in its own section at the bottom of the page. A page opts in by adding:
//
//   ## Community notes
//
//   import { CommunityNotes } from "/src/snippets/_community.jsx";
//
//   <CommunityNotes />
//
// Notes live in the cookbook ratings service (sgl-project/sglang-cookbook-ratings).
// Posting needs a GitHub sign-in (a popup that postMessage()s a token back), and
// every note and every edit is reviewed before it shows. Notes are plain text:
// rendered as text nodes and <pre>, never as HTML. The service answers only
// https://docs.sglang.io (CORS and an Origin check), so local and preview builds
// show the section as unavailable.
//
// Notes are keyed by page path and tagged with the Deployment panel's selection
// (the same ids as the recipe ratings). The Deployment panel announces its
// selection tags and the command it shows with a "sglang-deploy-recipe" window
// event, and leaves the latest one on window.__sglangDeployRecipe for a section
// that mounts after it. Without a Deployment panel on the page, every note shows
// under "Whole page" and "This setup" matches only untagged notes.
//
// Mintlify snippet rules: no module-level statements besides the export, and no
// capitalized sub-components (use helper functions that return JSX).

export const CommunityNotes = () => {
  const ENDPOINT = "https://sglang-cookbook-ratings.vercel.app/";
  const TOKEN_KEY = "sglang-community-token";

  const [isDark, setIsDark] = useState(false);
  useEffect(() => {
    const check = () => {
      const html = document.documentElement;
      setIsDark(
        html.classList.contains("dark") ||
          html.getAttribute("data-theme") === "dark" ||
          html.style.colorScheme === "dark"
      );
    };
    check();
    const observer = new MutationObserver(check);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme", "style"] });
    return () => observer.disconnect();
  }, []);

  // Page path, read after mount because the static render has no window.
  // Lowercased like the ratings key, so URL case does not split a page's notes.
  const [page, setPage] = useState(null);
  useEffect(() => {
    setPage(window.location.pathname.replace(/\/+$/, "").toLowerCase() || "/");
  }, []);

  // The Deployment panel's current recipe: {tags, command}.
  const [recipe, setRecipe] = useState({ tags: {}, command: "" });
  useEffect(() => {
    const take = (detail) => {
      if (detail && typeof detail === "object") setRecipe({ tags: detail.tags || {}, command: detail.command || "" });
    };
    take(window.__sglangDeployRecipe);
    const onRecipe = (e) => take(e.detail);
    window.addEventListener("sglang-deploy-recipe", onRecipe);
    return () => window.removeEventListener("sglang-deploy-recipe", onRecipe);
  }, []);

  // A note is relevant to the current setup when every tag it carries matches
  // the selection (an untagged note is relevant everywhere), so a note tagged
  // only hw=gb300 shows under every GB300 combination. A tag on a dim the
  // selection does not carry (a hidden overlay row, a dim the page dropped)
  // does not match; the note still shows under "Whole page".
  const noteMatches = (noteTags, selTags) =>
    Object.entries(noteTags).every(([k, v]) => selTags[k] === v);

  const readToken = () => {
    try { return window.localStorage.getItem(TOKEN_KEY); } catch { return null; }
  };
  const [token, setToken] = useState(null);
  const [me, setMe] = useState(null);
  // {page, notes}, or {page, failed: true} when the service did not answer.
  const [notesState, setNotesState] = useState(null);
  const [open, setOpen] = useState(false); // collapsed by default: the section sits at the page bottom
  const [scope, setScope] = useState("setup"); // setup | page
  const PAGE_SIZE = 10;
  const [limit, setLimit] = useState(PAGE_SIZE); // notes rendered; "Show more" adds PAGE_SIZE
  const [sort, setSort] = useState("top"); // top | new
  const [expanded, setExpanded] = useState({});
  const [form, setForm] = useState(null); // {editing, title, body, tags, version, license, error, busy}
  const [error, setError] = useState("");
  const authHeaders = (t) => (t ? { Authorization: `Bearer ${t}` } : {});
  const signOut = () => {
    try { window.localStorage.removeItem(TOKEN_KEY); } catch {}
    setToken(null);
    setMe(null);
  };
  useEffect(() => { setToken(readToken()); }, []);
  useEffect(() => {
    if (!token) return;
    fetch(`${ENDPOINT}me`, { headers: authHeaders(token) })
      .then((r) => (r.status === 401 ? (signOut(), null) : r.ok ? r.json() : null))
      .then((data) => { if (data) setMe(data); })
      .catch(() => {});
  }, [token]);
  const loadNotes = (p, t) => {
    fetch(`${ENDPOINT}notes?page=${encodeURIComponent(p)}`, { headers: authHeaders(t) })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => setNotesState(data ? { page: p, notes: data.notes } : { page: p, failed: true }))
      .catch(() => setNotesState({ page: p, failed: true })); // A down service must never break the page.
  };
  useEffect(() => { if (page) loadNotes(page, token); }, [page, token]);
  const current = notesState && notesState.page === page ? notesState : null;
  const notes = current && current.notes ? current.notes : null;

  const signIn = () => {
    const api = new URL(ENDPOINT);
    const popup = window.open(
      `${ENDPOINT}auth/github/start?origin=${encodeURIComponent(window.location.origin)}`,
      "sglang-community-signin", "width=600,height=720");
    const onMessage = (e) => {
      if (e.origin !== api.origin || !e.data || e.data.type !== "sglang-community-auth") return;
      window.removeEventListener("message", onMessage);
      try { window.localStorage.setItem(TOKEN_KEY, e.data.token); } catch {}
      setToken(e.data.token);
      setMe({ ...e.data.user, canPost: true });
    };
    window.addEventListener("message", onMessage);
    if (!popup) setError("Allow pop-ups for this site to sign in with GitHub.");
  };
  const openForm = (note) => {
    setError("");
    setForm(note
      ? { editing: note.id, title: note.title, body: note.body, tags: { ...note.tags }, version: note.sglangVersion || "", license: false, error: "", busy: false }
      : { editing: null, title: "", body: "", tags: { ...recipe.tags }, version: "", license: false, error: "", busy: false });
  };
  const submit = () => {
    if (!form || form.busy) return;
    const f = form;
    if (!f.title.trim() || !f.body.trim()) return setForm({ ...f, error: "Add a title and a note." });
    if (f.body.includes("```") && !f.version.trim()) return setForm({ ...f, error: "A note with a command needs the SGLang version you ran." });
    if (!f.license) return setForm({ ...f, error: "Accept the content license to submit." });
    setForm({ ...f, busy: true, error: "" });
    const body = { title: f.title, body: f.body, tags: f.tags, sglangVersion: f.version.trim(), license: true };
    fetch(f.editing ? `${ENDPOINT}notes/${f.editing}` : `${ENDPOINT}notes`, {
      method: f.editing ? "PATCH" : "POST",
      headers: { "Content-Type": "application/json", ...authHeaders(token) },
      body: JSON.stringify(f.editing ? body : { ...body, page }),
    })
      .then((r) => r.json().then((data) => ({ ok: r.ok, status: r.status, data })))
      .then(({ ok, status, data }) => {
        if (status === 401) signOut();
        if (!ok) return setForm({ ...f, busy: false, error: (data && data.error) || "Could not submit; try again." });
        setForm(null);
        setScope("page");
        setLimit(PAGE_SIZE);
        loadNotes(page, token);
      })
      .catch(() => setForm({ ...f, busy: false, error: "Could not reach the notes service; try again." }));
  };
  const remove = (id) => {
    if (!window.confirm("Delete this note? This cannot be undone.")) return;
    fetch(`${ENDPOINT}notes/${id}`, { method: "DELETE", headers: authHeaders(token) })
      .then(() => loadNotes(page, token))
      .catch(() => {});
  };
  const vote = (note, v) => {
    const next = note.mine === v ? "none" : v;
    fetch(ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: `note:${note.id}`, vote: next, fp: "" }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!data) return;
        setNotesState((prev) => prev && prev.notes && {
          ...prev, notes: prev.notes.map((n) => (n.id === note.id ? { ...n, ...data } : n)),
        });
      })
      .catch(() => {});
  };

  const forSetup = (notes || []).filter((n) => noteMatches(n.tags || {}, recipe.tags));
  // The reader's own unpublished notes come first, so a note just submitted is
  // on the first page whatever the order.
  const unpublished = (n) => (n.own && n.status !== "approved" ? 1 : 0);
  const shown = (scope === "setup" ? forSetup : notes || [])
    .slice()
    .sort((a, b) => unpublished(b) - unpublished(a) || (sort === "new"
      ? String(b.createdAt).localeCompare(String(a.createdAt))
      : (b.up - b.down) - (a.up - a.down) || String(b.createdAt).localeCompare(String(a.createdAt))));

  // ---- rendering (helpers, not sub-components) ----
  const text = isDark ? "#e5e7eb" : "#374151";
  const muted = isDark ? "#9ca3af" : "#6b7280";
  const line = isDark ? "#374151" : "#e5e7eb";
  const accent = isDark ? "#FDBA74" : "#C2410C";
  const danger = isDark ? "#fca5a5" : "#b91c1c";
  const button = {
    padding: "4px 10px", border: `1px solid ${isDark ? "#4b5563" : "#d1d5db"}`, borderRadius: "4px",
    background: isDark ? "#1f2937" : "#fff", color: text, fontSize: "12px", fontWeight: 500,
    fontVariantNumeric: "tabular-nums",
    cursor: "pointer", display: "inline-flex", alignItems: "center", gap: "4px",
    transition: "background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), border-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1)",
  };
  const active = {
    borderColor: accent,
    background: isDark ? "rgba(253, 186, 116, 0.14)" : "rgba(194, 65, 12, 0.10)",
    fontWeight: 600,
    boxShadow: isDark ? "inset 0 0 0 1px rgba(253, 186, 116, 0.25)" : "inset 0 0 0 1px rgba(194, 65, 12, 0.18)",
  };
  const primaryButton = {
    ...button,
    background: "#C54E36",
    borderColor: "#C54E36",
    color: "#ffffff",
    fontWeight: 600,
  };
  const field = {
    width: "100%", boxSizing: "border-box", padding: "6px 8px", fontSize: "13px",
    border: `1px solid ${isDark ? "#4b5563" : "#d1d5db"}`, borderRadius: "4px",
    background: isDark ? "#111827" : "#fff", color: isDark ? "#e5e7eb" : "#111827",
  };
  const chip = {
    display: "inline-block", fontSize: "11px", padding: "0 6px", marginRight: "4px",
    border: `1px solid ${line}`, borderRadius: "8px", color: muted,
  };
  const card = {
    border: `1px solid ${line}`, borderRadius: "8px", padding: "12px 14px",
    background: isDark ? "#111827" : "#fff", color: text, fontSize: "13px",
  };

  const renderIcon = (name, size = 12, extraStyle) => {
    const dim = String(size);
    const props = {
      width: dim,
      height: dim,
      viewBox: "0 0 24 24",
      fill: "none",
      stroke: "currentColor",
      strokeWidth: "1.85",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      style: { display: "block", flexShrink: 0, ...extraStyle },
      "aria-hidden": "true",
    };
    if (name === "up") {
      return (
        <svg {...props} width="13" height="13" style={{ display: "block", flexShrink: 0, transform: "translateY(-0.5px)" }}>
          <path d="M7 10v12" />
          <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
        </svg>
      );
    }
    if (name === "down") {
      return (
        <svg {...props} width="13" height="13" style={{ display: "block", flexShrink: 0, transform: "translateY(0.5px)" }}>
          <path d="M17 14V2" />
          <path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z" />
        </svg>
      );
    }
    if (name === "close") {
      return (
        <svg {...props} strokeWidth="2.1">
          <line x1="18" y1="6" x2="6" y2="18" />
          <line x1="6" y1="6" x2="18" y2="18" />
        </svg>
      );
    }
    if (name === "chevron") {
      return (
        <svg {...props} strokeWidth="2">
          <path d="m6 9 6 6 6-6" />
        </svg>
      );
    }
    if (name === "plus") {
      return (
        <svg {...props} strokeWidth="2">
          <path d="M12 5v14" />
          <path d="M5 12h14" />
        </svg>
      );
    }
    if (name === "pencil") {
      return (
        <svg {...props}>
          <path d="M17 3a2.83 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z" />
        </svg>
      );
    }
    if (name === "trash") {
      return (
        <svg {...props}>
          <path d="M3 6h18" />
          <path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2" />
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
        </svg>
      );
    }
    if (name === "curl") {
      return (
        <svg {...props}>
          <polyline points="4 17 10 11 4 5" />
          <line x1="12" y1="19" x2="20" y2="19" />
        </svg>
      );
    }
    if (name === "log-out") {
      return (
        <svg {...props}>
          <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
          <polyline points="16 17 21 12 16 7" />
          <line x1="21" y1="12" x2="9" y2="12" />
        </svg>
      );
    }
    return (
      <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" style={{ display: "block", flexShrink: 0 }} aria-hidden="true">
        <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.18 1.18a11.1 11.1 0 0 1 5.79 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.39-5.26 5.67.41.36.78 1.06.78 2.14 0 1.54-.01 2.79-.01 3.17 0 .31.21.68.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
      </svg>
    );
  };

  // Text with ``` fences -> text runs and <pre> blocks, all as text nodes.
  const renderBody = (body, clamp) => {
    const parts = body.split(/```[^\n]*\n?/);
    const visible = clamp ? parts.slice(0, 1).map((p) => (p.length > 280 ? `${p.slice(0, 280)}…` : p)) : parts;
    return visible.map((p, i) => (i % 2 === 1
      ? <pre key={i} style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", fontSize: "12px", padding: "8px", margin: "6px 0", borderRadius: "4px", background: isDark ? "#0b1220" : "#f9fafb", border: `1px solid ${line}` }}>{p.replace(/\n$/, "")}</pre>
      : p.trim() && <div key={i} style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", margin: "4px 0" }}>{p.trim()}</div>));
  };
  const statusLine = (n) => {
    if (!n.own || n.status === "approved") return null;
    const msg = n.status === "rejected"
      ? `Not published${n.rejectReason ? `: ${n.rejectReason}` : ""}. Edit it to resubmit.`
      : n.live ? "Your edit is in review; readers still see the approved version." : "Pending review · only you can see this.";
    return <div style={{ fontSize: "12px", color: n.status === "rejected" ? danger : accent, margin: "4px 0" }}>{msg}</div>;
  };
  const renderNote = (n) => {
    const open = !!expanded[n.id];
    const long = n.body.includes("```") || n.body.length > 280;
    return (
      <div key={n.id} style={{ ...card, marginTop: "10px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", color: muted }}>
          {n.author.avatarUrl && <img src={n.author.avatarUrl} alt="" width="16" height="16" style={{ borderRadius: "50%", margin: 0, display: "inline-block" }} />}
          <a href={`https://github.com/${n.author.login}`} target="_blank" rel="noopener noreferrer nofollow" style={{ color: muted }}>@{n.author.login}</a>
          <span>· {String(n.createdAt).slice(0, 10)}</span>
          {n.sglangVersion && <span>· SGLang {n.sglangVersion}</span>}
        </div>
        <div style={{ fontWeight: 600, fontSize: "14px", margin: "4px 0" }}>{n.title}</div>
        {statusLine(n)}
        <div style={{ marginBottom: "4px" }}>
          {Object.keys(n.tags || {}).length
            ? Object.entries(n.tags).map(([k, v]) => <span key={k} style={chip}>{v}</span>)
            : <span style={chip}>whole page</span>}
        </div>
        <div>{renderBody(n.body, long && !open)}</div>
        <div style={{ display: "flex", alignItems: "center", gap: "6px", marginTop: "8px", flexWrap: "wrap" }}>
          {n.status === "approved" && ["up", "down"].map((v) => (
            <button key={v} type="button" aria-pressed={n.mine === v} onClick={() => vote(n, v)}
              aria-label={v === "up" ? `Helpful (${n[v]})` : `Not helpful (${n[v]})`}
              style={{ ...button, ...(n.mine === v ? active : {}) }}>
              {renderIcon(v)}
              <span>{n[v]}</span>
            </button>
          ))}
          {long && (
            <button type="button" style={button} aria-expanded={open} onClick={() => setExpanded({ ...expanded, [n.id]: !open })}>
              <span>{open ? "Show less" : "Read more"}</span>
              {renderIcon("chevron", 12, { transform: open ? "rotate(180deg)" : "none", transition: "transform 150ms ease" })}
            </button>
          )}
          {n.own && (
            <button type="button" style={button} onClick={() => openForm(n)}>
              {renderIcon("pencil", 12)}
              <span>Edit</span>
            </button>
          )}
          {n.own && (
            <button type="button" style={button} onClick={() => remove(n.id)}>
              {renderIcon("trash", 12)}
              <span>Delete</span>
            </button>
          )}
        </div>
      </div>
    );
  };
  const renderForm = () => {
    const f = form;
    const set = (patch) => setForm({ ...f, ...patch });
    return (
      <div style={{ ...card, marginTop: "10px", display: "grid", gap: "8px" }}>
        <div style={{ fontWeight: 600 }}>{f.editing ? "Edit your note" : "Share a note"}</div>
        <input style={field} maxLength={120} placeholder="Title, e.g. “--mem-fraction-static 0.8 avoids OOM on GB300”"
          value={f.title} onChange={(e) => set({ title: e.target.value })} />
        <textarea style={{ ...field, minHeight: "120px", fontFamily: "inherit" }} maxLength={5000}
          placeholder={"What did you run, what happened, what fixed it? Put commands between ``` lines."}
          value={f.body} onChange={(e) => set({ body: e.target.value })} />
        {recipe.command && (
          <div>
            <button type="button" style={button}
              onClick={() => set({ body: `${f.body}${f.body && !f.body.endsWith("\n") ? "\n" : ""}\`\`\`\n${recipe.command}\n\`\`\`\n` })}>
              {renderIcon("curl", 12)}
              <span>Insert the command from Deployment</span>
            </button>
          </div>
        )}
        <div style={{ color: muted, fontSize: "12px", display: "flex", alignItems: "center", flexWrap: "wrap", gap: "4px" }}>
          <span>Applies to:</span>
          {Object.keys(f.tags).length ? Object.entries(f.tags).map(([k, v]) => (
            <button key={k} type="button" title="Remove this tag" style={{ ...chip, marginRight: 0, display: "inline-flex", alignItems: "center", gap: "4px", cursor: "pointer", background: "none" }}
              onClick={() => { const t = { ...f.tags }; delete t[k]; set({ tags: t }); }}>
              <span>{v}</span>
              {renderIcon("close", 11)}
            </button>
          )) : <span>the whole page</span>}
        </div>
        <input style={{ ...field, maxWidth: "220px" }} maxLength={40}
          placeholder={f.body.includes("```") ? "SGLang version (required)" : "SGLang version (optional)"}
          value={f.version} onChange={(e) => set({ version: e.target.value })} />
        <label style={{ display: "flex", gap: "6px", alignItems: "flex-start", fontSize: "12px", color: muted }}>
          <input type="checkbox" checked={f.license} onChange={(e) => set({ license: e.target.checked })} />
          <span>I license this note under Apache-2.0, and SGLang may edit it or fold it into an official recipe. It is published after review.</span>
        </label>
        {f.error && <div style={{ color: danger, fontSize: "12px" }}>{f.error}</div>}
        <div style={{ display: "flex", gap: "6px" }}>
          <button type="button" disabled={f.busy} onClick={submit}
            style={{ ...primaryButton, opacity: f.busy ? 0.6 : 1 }}>
            {f.editing ? "Submit edit for review" : "Submit for review"}
          </button>
          <button type="button" style={button} onClick={() => setForm(null)}>Cancel</button>
        </div>
      </div>
    );
  };
  const toggle = (value, cur, setter, label) => (
    <button type="button" onClick={() => setter(value)} aria-pressed={cur === value}
      style={{ ...button, ...(cur === value ? active : {}) }}>{label}</button>
  );

  if (!current) return null; // Still loading: render nothing rather than a flash.
  if (!notes) {
    return (
      <div style={{ fontSize: "13px", color: muted }}>
        Community notes are unavailable right now.
      </div>
    );
  }
  const setupTags = Object.values(recipe.tags);
  const share = () => { setOpen(true); openForm(null); };
  // A new filter or order starts again from the first page.
  const pickScope = (v) => { setScope(v); setLimit(PAGE_SIZE); };
  const pickSort = (v) => { setSort(v); setLimit(PAGE_SIZE); };
  const rest = shown.length - limit;
  // A bordered panel: a header that toggles it, then (open) the filters, the
  // form and a list that scrolls inside a fixed height instead of growing the page.
  return (
    <div style={{ border: `1px solid ${line}`, borderRadius: "8px", color: text, background: isDark ? "#0b1220" : "#fafafa" }}>
      <div style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap", padding: "10px 14px" }}>
        <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}
          style={{ background: "none", border: "none", padding: 0, cursor: "pointer", color: text, fontSize: "14px", display: "inline-flex", gap: "6px", alignItems: "center" }}>
          <span style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", width: "14px" }}>
            {renderIcon("chevron", 12, { transform: open ? "rotate(0deg)" : "rotate(-90deg)", transition: "transform 150ms ease" })}
          </span>
          <strong>{notes.length ? `${notes.length} ${notes.length === 1 ? "note" : "notes"}` : "No notes yet"}</strong>
          {notes.length > 0 && <span style={{ color: muted, fontSize: "13px" }}>· {forSetup.length} for your Deployment setup</span>}
        </button>
        <span style={{ flex: 1 }} />
        {me ? (
          <>
            <span style={{ fontSize: "12px", color: muted }}>@{me.login}</span>
            {me.canPost !== false && !form && (
              <button type="button" style={primaryButton} onClick={share}>
                {renderIcon("plus", 12)}
                <span>Share a note</span>
              </button>
            )}
            <button type="button" style={button} onClick={signOut}>
              {renderIcon("log-out", 12)}
              <span>Sign out</span>
            </button>
          </>
        ) : (
          <button type="button" style={button} onClick={signIn}>
            {renderIcon("github", 13)}
            <span>Sign in with GitHub to share a note</span>
          </button>
        )}
      </div>
      {error && <div style={{ color: danger, fontSize: "12px", padding: "0 14px 8px" }}>{error}</div>}
      {open && (
        <div style={{ borderTop: `1px solid ${line}`, padding: "10px 14px 14px" }}>
          <div style={{ display: "flex", gap: "6px", flexWrap: "wrap", alignItems: "center" }}>
            {toggle("setup", scope, pickScope, `This setup (${forSetup.length})`)}
            {toggle("page", scope, pickScope, `Whole page (${notes.length})`)}
            <span style={{ width: "8px" }} />
            {toggle("top", sort, pickSort, "Top")}
            {toggle("new", sort, pickSort, "New")}
          </div>
          {scope === "setup" && setupTags.length > 0 && (
            <div style={{ fontSize: "12px", color: muted, marginTop: "8px" }}>
              Setup selected in Deployment: {setupTags.map((v) => <span key={v} style={chip}>{v}</span>)}
            </div>
          )}
          {form && renderForm()}
          <div style={{ maxHeight: "480px", overflowY: "auto", marginTop: "2px", paddingRight: "4px" }}>
            {shown.slice(0, limit).map(renderNote)}
            {rest > 0 && (
              <div style={{ textAlign: "center", marginTop: "10px" }}>
                <button type="button" style={button} onClick={() => setLimit(limit + PAGE_SIZE)}>
                  <span>Show {Math.min(rest, PAGE_SIZE)} more ({rest} left)</span>
                  {renderIcon("chevron", 12)}
                </button>
              </div>
            )}
            {!shown.length && (
              <div style={{ fontSize: "13px", color: muted, padding: "12px 0" }}>
                {scope === "setup" && notes.length ? "No notes for this setup yet; see the whole page." : "No notes yet. Be the first to share one."}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
