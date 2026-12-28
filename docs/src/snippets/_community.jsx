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
  const submitSeqRef = useRef(0);
  const voteSeqRef = useRef({});
  const openForm = (note) => {
    submitSeqRef.current += 1;
    setError("");
    setForm(note
      ? { editing: note.id, title: note.title, body: note.body, tags: { ...note.tags }, version: note.sglangVersion || "", license: false, error: "", busy: false }
      : { editing: null, title: "", body: "", tags: { ...recipe.tags }, version: "", license: false, error: "", busy: false });
  };
  const closeForm = () => {
    submitSeqRef.current += 1;
    setForm(null);
  };
  const submit = () => {
    if (!form || form.busy) return;
    const f = form;
    if (!f.title.trim() || !f.body.trim()) return setForm({ ...f, error: "Add a title and a note." });
    if (f.body.includes("```") && !f.version.trim()) return setForm({ ...f, error: "A note with a command needs the SGLang version you ran." });
    if (!f.license) return setForm({ ...f, error: "Accept the content license to submit." });
    const reqId = ++submitSeqRef.current;
    setForm((prev) => (prev ? { ...prev, busy: true, error: "" } : prev));
    const body = { title: f.title, body: f.body, tags: f.tags, sglangVersion: f.version.trim(), license: true };
    fetch(f.editing ? `${ENDPOINT}notes/${f.editing}` : `${ENDPOINT}notes`, {
      method: f.editing ? "PATCH" : "POST",
      headers: { "Content-Type": "application/json", ...authHeaders(token) },
      body: JSON.stringify(f.editing ? body : { ...body, page }),
    })
      .then((r) => r.json().then((data) => ({ ok: r.ok, status: r.status, data })))
      .then(({ ok, status, data }) => {
        if (submitSeqRef.current !== reqId) return;
        if (status === 401) signOut();
        if (!ok) return setForm((prev) => (prev ? { ...prev, busy: false, error: (data && data.error) || "Could not submit; try again." } : prev));
        setForm(null);
        setScope("page");
        setLimit(PAGE_SIZE);
        loadNotes(page, token);
      })
      .catch(() => {
        if (submitSeqRef.current !== reqId) return;
        setForm((prev) => (prev ? { ...prev, busy: false, error: "Could not reach the notes service; try again." } : prev));
      });
  };
  const remove = (id) => {
    if (!window.confirm("Delete this note? This cannot be undone.")) return;
    fetch(`${ENDPOINT}notes/${id}`, { method: "DELETE", headers: authHeaders(token) })
      .then(() => loadNotes(page, token))
      .catch(() => {});
  };
  const vote = (note, v) => {
    const next = note.mine === v ? "none" : v;
    const change = (f) => setNotesState((prev) => prev && prev.notes && {
      ...prev, notes: prev.notes.map((n) => (n.id === note.id ? { ...n, ...f(n) } : n)),
    });
    const count = (k) => (typeof note[k] === "number" ? note[k] : 0) - (note.mine === k ? 1 : 0) + (next === k ? 1 : 0);
    const seq = (voteSeqRef.current[note.id] = (voteSeqRef.current[note.id] || 0) + 1);
    const isLatest = () => voteSeqRef.current[note.id] === seq;
    // Show the vote at once. base keeps the last server state for the list order and for a rollback,
    // and only the latest vote on a note settles it.
    change((n) => ({ mine: next, up: count("up"), down: count("down"), base: n.base || { mine: n.mine, up: n.up, down: n.down } }));
    const accept = (data) => change((n) => (isLatest() ? { ...data, base: undefined } : { base: { ...n.base, ...data } }));
    const undo = () => isLatest() && change((n) => ({ ...n.base, base: undefined }));
    fetch(ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: `note:${note.id}`, vote: next, fp: "" }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => (data ? accept(data) : undo()))
      .catch(undo);
  };

  const forSetup = (notes || []).filter((n) => noteMatches(n.tags || {}, recipe.tags));
  // The reader's own unpublished notes come first, so a note just submitted is
  // on the first page whatever the order.
  const unpublished = (n) => (n.own && n.status !== "approved" ? 1 : 0);
  const standing = ({ base, up, down }) => (base ? base.up - base.down : up - down);
  const shown = (scope === "setup" ? forSetup : notes || [])
    .slice()
    .sort((a, b) => unpublished(b) - unpublished(a) || (sort === "new"
      ? String(b.createdAt).localeCompare(String(a.createdAt))
      : standing(b) - standing(a) || String(b.createdAt).localeCompare(String(a.createdAt))));

  // ---- rendering (helpers, not sub-components) ----
  const text = isDark ? "#ededed" : "#262626";
  const muted = isDark ? "#a1a1a1" : "#6b6b6b";
  const line = isDark ? "#323232" : "#e5e5e5";
  const accent = isDark ? "#E06D53" : "#C54E36";
  const danger = isDark ? "#fca5a5" : "#b91c1c";
  const button = {
    minHeight: "26px", boxSizing: "border-box", padding: "0 10px",
    borderWidth: "1px", borderStyle: "solid", borderColor: isDark ? "#3f3f3f" : "#d4d4d4", borderRadius: "6px",
    background: isDark ? "#181818" : "#fff", color: text, fontSize: "12px", fontWeight: 500,
    lineHeight: "1", maxWidth: "100%", textAlign: "left",
    fontVariantNumeric: "tabular-nums",
    cursor: "pointer", display: "inline-flex", alignItems: "center", justifyContent: "center", gap: "4px",
    transition: "background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), border-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1), transform 110ms cubic-bezier(0.22, 1, 0.36, 1)",
  };
  const active = {
    borderColor: accent,
    background: isDark ? "rgba(212, 93, 68, 0.22)" : "rgba(212, 93, 68, 0.12)",
    fontWeight: 600,
    boxShadow: isDark ? "inset 0 0 0 1px rgba(224, 109, 83, 0.28)" : "inset 0 0 0 1px rgba(197, 78, 54, 0.18)",
  };
  const primaryButton = {
    ...button,
    background: "#C54E36",
    borderColor: "#C54E36",
    color: "#ffffff",
    fontWeight: 600,
  };
  const field = {
    width: "100%", height: "34px", boxSizing: "border-box", padding: "0 10px", fontSize: "13px", lineHeight: "normal",
    border: `1px solid ${isDark ? "#3f3f3f" : "#d4d4d4"}`, borderRadius: "6px",
    background: isDark ? "#181818" : "#fff", color: isDark ? "#ededed" : "#171717",
  };
  const chip = {
    display: "inline-flex", alignItems: "center", fontSize: "11px", lineHeight: 1.2,
    padding: "3px 7px", marginRight: 0,
    border: `1px solid ${line}`, borderRadius: "8px", color: muted,
  };
  const card = {
    border: `1px solid ${line}`, borderRadius: "8px", padding: "12px 14px",
    background: isDark ? "#242424" : "#fff", color: text, fontSize: "13px",
  };

  const renderIcon = (name, size = 14, extraStyle) => {
    const dimNum = size || 14;
    const dim = String(dimNum);
    const sw = dimNum <= 12 ? "1.35" : dimNum <= 13 ? "1.25" : "1.15";
    const props = {
      width: dim,
      height: dim,
      viewBox: "0 0 16 16",
      fill: "none",
      stroke: "currentColor",
      strokeWidth: sw,
      strokeLinecap: "round",
      strokeLinejoin: "round",
      style: { display: "block", flexShrink: 0, ...extraStyle },
      "aria-hidden": "true",
    };
    if (name === "up") {
      return (
        <svg {...props} width="14" height="14" viewBox="0 0 18 18" strokeWidth="1.5">
          <path d="M5.25 8.244C5.25 7.764 5.423 7.3 5.736 6.937L10 2C10.854 2.427 11.25 3.428 10.92 4.324L9.75 7.5H14.152C15.465 7.5 16.421 8.743 16.085 10.012L14.894 14.512C14.662 15.389 13.868 16 12.961 16H7.25C6.145 16 5.25 15.105 5.25 14" />
          <path d="M4.25 7.5H2.75C2.19772 7.5 1.75 7.94772 1.75 8.5V15C1.75 15.5523 2.19772 16 2.75 16H4.25C4.80228 16 5.25 15.5523 5.25 15V8.5C5.25 7.94772 4.80228 7.5 4.25 7.5Z" />
        </svg>
      );
    }
    if (name === "down") {
      return (
        <svg {...props} width="14" height="14" viewBox="0 0 18 18" strokeWidth="1.5">
          <path d="M5.25 9.756C5.25 10.236 5.423 10.7 5.736 11.063L10 16C10.854 15.573 11.25 14.572 10.92 13.676L9.75 10.5H14.152C15.465 10.5 16.421 9.257 16.085 7.988L14.894 3.488C14.662 2.611 13.868 2 12.961 2H7.25C6.145 2 5.25 2.895 5.25 4" />
          <path d="M4.25 2H2.75C2.19772 2 1.75 2.44772 1.75 3V9.5C1.75 10.0523 2.19772 10.5 2.75 10.5H4.25C4.80228 10.5 5.25 10.0523 5.25 9.5V3C5.25 2.44772 4.80228 2 4.25 2Z" />
        </svg>
      );
    }
    if (name === "close") {
      return (
        <svg {...props} strokeWidth="1.4">
          <path d="M4.25 4.25 11.75 11.75" />
          <path d="M11.75 4.25 4.25 11.75" />
        </svg>
      );
    }
    if (name === "chevron") {
      return (
        <svg {...props}>
          <path d="M4.5 6.25 8 9.75l3.5-3.5" />
        </svg>
      );
    }
    if (name === "plus") {
      return (
        <svg {...props} strokeWidth="1.3">
          <path d="M8 2.75v10.5" />
          <path d="M2.75 8h10.5" />
        </svg>
      );
    }
    if (name === "pencil") {
      return (
        <svg {...props}>
          <path d="M8.5 2.75H4.75a2 2 0 0 0-2 2v6.5a2 2 0 0 0 2 2h6.5a2 2 0 0 0 2-2V7.5" />
          <path d="M11.35 3.05a1.05 1.05 0 0 1 1.5 1.5L8.25 9.15l-2 .45.45-2 4.65-4.55Z" />
        </svg>
      );
    }
    if (name === "trash") {
      return (
        <svg {...props}>
          <path d="M3.1 4.65h9.8" />
          <path d="M6.25 4.65v-.9a1 1 0 0 1 1-1h1.5a1 1 0 0 1 1 1v.9" />
          <path d="M4.3 4.65l.58 7.1a1.6 1.6 0 0 0 1.6 1.5h3.04a1.6 1.6 0 0 0 1.6-1.5l.58-7.1" />
          <path d="M6.85 7.1v3.7" />
          <path d="M9.15 7.1v3.7" />
        </svg>
      );
    }
    if (name === "curl") {
      return (
        <svg {...props}>
          <rect x="2.75" y="2.75" width="10.5" height="10.5" rx="2" />
          <path d="M5.4 6.5 7.15 8 5.4 9.5" />
          <path d="M8.5 9.5h2.1" />
        </svg>
      );
    }
    if (name === "log-out") {
      return (
        <svg {...props}>
          <path d="M8.5 2.75H4.75a2 2 0 0 0-2 2v6.5a2 2 0 0 0 2 2H8.5" />
          <path d="M10.75 5.5 13.25 8l-2.5 2.5" />
          <path d="M13 8H7" />
        </svg>
      );
    }
    return (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" style={{ display: "block", flexShrink: 0 }} aria-hidden="true">
        <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.18 1.18a11.1 11.1 0 0 1 5.79 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.39-5.26 5.67.41.36.78 1.06.78 2.14 0 1.54-.01 2.79-.01 3.17 0 .31.21.68.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
      </svg>
    );
  };

  // Text with ``` fences -> text runs and <pre> blocks, all as text nodes.
  const renderBody = (body, clamp) => {
    const parts = body.split(/```[^\n]*\n?/);
    const visible = clamp ? parts.slice(0, 1).map((p) => (p.length > 280 ? `${p.slice(0, 280)}…` : p)) : parts;
    return visible.map((p, i) => (i % 2 === 1
      ? <pre key={i} style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", fontSize: "12px", padding: "8px", margin: "6px 0", borderRadius: "4px", background: isDark ? "#181818" : "#f5f5f5", color: text, border: `1px solid ${line}` }}>{p.replace(/\n$/, "")}</pre>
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
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "2px 6px", fontSize: "12px", color: muted }}>
          {n.author.avatarUrl && <img src={n.author.avatarUrl} alt="" width="16" height="16" style={{ borderRadius: "50%", margin: 0, display: "inline-block", flexShrink: 0 }} />}
          <a href={`https://github.com/${n.author.login}`} target="_blank" rel="noopener noreferrer nofollow" style={{ color: muted, textDecoration: "none", overflowWrap: "anywhere" }}>@{n.author.login}</a>
          <span style={{ whiteSpace: "nowrap" }}>· {String(n.createdAt).slice(0, 10)}</span>
          {n.sglangVersion && <span style={{ whiteSpace: "nowrap" }}>· SGLang {n.sglangVersion}</span>}
        </div>
        <div style={{ fontWeight: 600, fontSize: "14px", margin: "4px 0" }}>{n.title}</div>
        {statusLine(n)}
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px", marginBottom: "6px" }}>
          {Object.keys(n.tags || {}).length
            ? Object.entries(n.tags).map(([k, v]) => <span key={k} style={chip}>{v}</span>)
            : <span style={chip}>Whole page</span>}
        </div>
        <div>{renderBody(n.body, long && !open)}</div>
        <div style={{ display: "flex", alignItems: "center", gap: "6px", marginTop: "8px", flexWrap: "wrap" }}>
          {n.status === "approved" && ["up", "down"].map((v) => {
            const count = typeof n[v] === "number" ? n[v] : 0;
            return (
              <button key={v} type="button" className="sg-community-btn" data-active={n.mine === v ? "true" : undefined} aria-pressed={n.mine === v} onClick={() => vote(n, v)}
                aria-label={v === "up" ? `Helpful (${count})` : `Not helpful (${count})`}
                style={{ ...button, ...(n.mine === v ? active : {}) }}>
                {renderIcon(v)}
                <span>{count}</span>
              </button>
            );
          })}
          {long && (
            <button type="button" className="sg-community-btn" style={button} aria-expanded={open} onClick={() => setExpanded({ ...expanded, [n.id]: !open })}>
              <span>{open ? "Show less" : "Read more"}</span>
              {renderIcon("chevron", 12, { transform: open ? "rotate(180deg)" : "none", transition: "transform 150ms ease" })}
            </button>
          )}
          {n.own && (
            <button type="button" className="sg-community-btn" style={button} onClick={() => openForm(n)}>
              {renderIcon("pencil", 14)}
              <span>Edit</span>
            </button>
          )}
          {n.own && (
            <button type="button" className="sg-community-btn" style={button} onClick={() => remove(n.id)}>
              {renderIcon("trash", 14)}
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
      <div style={{ ...card, marginTop: "10px", display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: "8px" }}>
        <div style={{ fontWeight: 600 }}>{f.editing ? "Edit your note" : "Share a note"}</div>
        <input style={field} aria-label="Note title" maxLength={120} placeholder="Title, e.g. “--mem-fraction-static 0.8 avoids OOM on GB300”"
          value={f.title} onChange={(e) => set({ title: e.target.value })} />
        <textarea style={{ ...field, height: "auto", padding: "8px 10px", lineHeight: 1.45, minHeight: "120px", fontFamily: "inherit" }} aria-label="Note details" maxLength={5000}
          placeholder={"What did you run, what happened, what fixed it? Put commands between ``` lines."}
          value={f.body} onChange={(e) => set({ body: e.target.value })} />
        {recipe.command && (
          <div style={{ minWidth: 0 }}>
            <button type="button" className="sg-community-btn" style={button}
              onClick={() => set({
                body: `${f.body}${f.body && !f.body.endsWith("\n") ? "\n" : ""}\`\`\`\n${recipe.command}\n\`\`\`\n`,
                tags: { ...recipe.tags },
              })}>
              {renderIcon("curl", 14)}
              <span>Insert the command from Deployment</span>
            </button>
          </div>
        )}
        <div style={{ color: muted, fontSize: "12px", display: "flex", alignItems: "center", flexWrap: "wrap", gap: "4px" }}>
          <span>Applies to:</span>
          {Object.keys(f.tags).length ? Object.entries(f.tags).map(([k, v]) => (
            <button key={k} type="button" title="Remove this tag" aria-label={`Remove ${v} tag`} style={{ ...chip, marginRight: 0, display: "inline-flex", alignItems: "center", gap: "4px", cursor: "pointer", background: "none" }}
              onClick={() => { const t = { ...f.tags }; delete t[k]; set({ tags: t }); }}>
              <span>{v}</span>
              {renderIcon("close", 11)}
            </button>
          )) : <span>the whole page</span>}
        </div>
        <input style={{ ...field, maxWidth: "220px" }} aria-label="SGLang version" maxLength={40}
          placeholder={f.body.includes("```") ? "SGLang version (required)" : "SGLang version (optional)"}
          value={f.version} onChange={(e) => set({ version: e.target.value })} />
        <label className="sg-checkbox-row" style={{ fontSize: "12px", lineHeight: 1.45, color: muted }}>
          <input type="checkbox" checked={f.license} onChange={(e) => set({ license: e.target.checked })} />
          <span>I license this note under Apache-2.0, and SGLang may edit it or fold it into an official recipe. It is published after review.</span>
        </label>
        {f.error && <div role="alert" style={{ color: danger, fontSize: "12px" }}>{f.error}</div>}
        <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
          <button type="button" className="sg-community-primary" disabled={f.busy} onClick={submit}
            style={{ ...primaryButton, opacity: f.busy ? 0.6 : 1 }}>
            <span>{f.editing ? "Submit edit for review" : "Submit for review"}</span>
          </button>
          <button type="button" className="sg-community-btn" style={button} onClick={closeForm}><span>Cancel</span></button>
        </div>
      </div>
    );
  };
  const toggle = (value, cur, setter, label) => (
    <button type="button" className="sg-community-btn" data-active={cur === value ? "true" : undefined} onClick={() => setter(value)} aria-pressed={cur === value}
      style={{ ...button, ...(cur === value ? active : {}) }}><span>{label}</span></button>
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
    <div className="not-prose sg-community-notes" style={{ border: `1px solid ${line}`, borderRadius: "8px", color: text, background: isDark ? "#1e1e1e" : "#fafafa", lineHeight: 1.5 }}>
      <div style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap", padding: "10px 14px" }}>
        <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}
          style={{ background: "none", border: "none", padding: "6px 0", minHeight: "36px", cursor: "pointer", color: text, fontSize: "14px", display: "inline-flex", flexWrap: "wrap", gap: "4px 6px", alignItems: "center", textAlign: "left", maxWidth: "100%" }}>
          <span style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", width: "14px", flexShrink: 0 }}>
            {renderIcon("chevron", 12, { transform: open ? "rotate(0deg)" : "rotate(-90deg)", transition: "transform 150ms ease" })}
          </span>
          <strong style={{ whiteSpace: "nowrap" }}>{notes.length ? `${notes.length} ${notes.length === 1 ? "note" : "notes"}` : "No notes yet"}</strong>
          {notes.length > 0 && <span style={{ color: muted, fontSize: "13px" }}>· {forSetup.length} for your Deployment setup</span>}
        </button>
        <span style={{ flex: 1 }} />
        {me ? (
          <>
            <span style={{ fontSize: "12px", color: muted, overflowWrap: "anywhere" }}>@{me.login}</span>
            {me.canPost !== false && !form && (
              <button type="button" className="sg-community-primary" style={primaryButton} onClick={share}>
                {renderIcon("plus", 14)}
                <span>Share a note</span>
              </button>
            )}
            <button type="button" className="sg-community-btn" style={button} onClick={signOut}>
              {renderIcon("log-out", 14)}
              <span>Sign out</span>
            </button>
          </>
        ) : (
          <button type="button" className="sg-community-btn" style={button} onClick={signIn}>
            {renderIcon("github", 14)}
            <span>Sign in with GitHub to share a note</span>
          </button>
        )}
      </div>
      {error && <div role="alert" style={{ color: danger, fontSize: "12px", padding: "0 14px 8px" }}>{error}</div>}
      {open && (
        <div style={{ borderTop: `1px solid ${line}`, padding: "10px 14px 14px" }}>
          <div style={{ display: "flex", gap: "6px 14px", flexWrap: "wrap", alignItems: "center" }}>
            <div style={{ display: "inline-flex", gap: "6px", flexWrap: "wrap", alignItems: "center" }}>
              {toggle("setup", scope, pickScope, `This setup (${forSetup.length})`)}
              {toggle("page", scope, pickScope, `Whole page (${notes.length})`)}
            </div>
            <div style={{ display: "inline-flex", gap: "6px", alignItems: "center" }}>
              {toggle("top", sort, pickSort, "Top")}
              {toggle("new", sort, pickSort, "New")}
            </div>
          </div>
          {scope === "setup" && setupTags.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "4px", fontSize: "12px", color: muted, marginTop: "8px" }}>
              <span>Setup selected in Deployment:</span>
              {setupTags.map((v) => <span key={v} style={chip}>{v}</span>)}
            </div>
          )}
          {form && renderForm()}
          <div className="sg-community-list" style={{ maxHeight: "480px", overflowY: "auto", marginTop: "2px" }}>
            {shown.slice(0, limit).map(renderNote)}
            {rest > 0 && (
              <div style={{ textAlign: "center", marginTop: "10px" }}>
                <button type="button" className="sg-community-btn" style={button} onClick={() => setLimit(limit + PAGE_SIZE)}>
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
