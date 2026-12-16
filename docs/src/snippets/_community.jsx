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
    cursor: "pointer", display: "inline-flex", alignItems: "center", gap: "4px",
  };
  const active = { borderColor: accent, fontWeight: 600 };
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
          {n.status === "approved" && [["up", "👍"], ["down", "👎"]].map(([v, icon]) => (
            <button key={v} type="button" aria-pressed={n.mine === v} onClick={() => vote(n, v)}
              style={{ ...button, ...(n.mine === v ? active : {}) }}>
              {icon} {n[v]}
            </button>
          ))}
          {long && (
            <button type="button" style={button} onClick={() => setExpanded({ ...expanded, [n.id]: !open })}>
              {open ? "Show less" : "Read more"}
            </button>
          )}
          {n.own && <button type="button" style={button} onClick={() => openForm(n)}>Edit</button>}
          {n.own && <button type="button" style={button} onClick={() => remove(n.id)}>Delete</button>}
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
              Insert the command from Deployment
            </button>
          </div>
        )}
        <div style={{ color: muted, fontSize: "12px" }}>
          Applies to: {Object.keys(f.tags).length ? Object.entries(f.tags).map(([k, v]) => (
            <button key={k} type="button" title="Remove this tag" style={{ ...chip, cursor: "pointer", background: "none" }}
              onClick={() => { const t = { ...f.tags }; delete t[k]; set({ tags: t }); }}>{v} ×</button>
          )) : "the whole page"}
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
            style={{ ...button, background: accent, borderColor: accent, color: "#fff", opacity: f.busy ? 0.6 : 1 }}>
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
          <span style={{ display: "inline-block", width: "12px" }}>{open ? "▾" : "▸"}</span>
          <strong>{notes.length ? `${notes.length} ${notes.length === 1 ? "note" : "notes"}` : "No notes yet"}</strong>
          {notes.length > 0 && <span style={{ color: muted, fontSize: "13px" }}>· {forSetup.length} for your Deployment setup</span>}
        </button>
        <span style={{ flex: 1 }} />
        {me ? (
          <>
            <span style={{ fontSize: "12px", color: muted }}>@{me.login}</span>
            {me.canPost !== false && !form && (
              <button type="button" style={{ ...button, ...active }} onClick={share}>Share a note</button>
            )}
            <button type="button" style={button} onClick={signOut}>Sign out</button>
          </>
        ) : (
          <button type="button" style={button} onClick={signIn}>Sign in with GitHub to share a note</button>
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
                  Show {Math.min(rest, PAGE_SIZE)} more ({rest} left)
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
