"use strict";

const $ = id => document.getElementById(id);
const stages = {
  E0: "Environment", S1: "Contract", S2: "Adaptation", S3: "Baseline",
  "S3.5": "Diagnosis", S4: "Features", S5: "Tuning", S6: "Delivery",
};
const headlines = {
  E0: "Environment setup", S1: "Model contract", S2: "Model adaptation",
  S3: "Performance baseline", "S3.5": "Baseline diagnosis", S4: "Feature development",
  S5: "Deep optimization", S6: "Acceptance and delivery", blocked: "Bring-up blocked",
};
const roles = {
  pm: "PM", environment: "Environment", scan: "Checkpoint scan", architecture: "Architecture", knowledge: "Knowledge",
  operator: "Operator", service: "Service", analysis: "Analysis", delivery: "Delivery",
};
const labels = {
  pending: ["○", "Pending"], pass: ["✓", "Passed"], fail: ["×", "Failed"],
  in_progress: ["◉", "In progress"], waiting_user: ["Ⅱ", "Waiting for user"],
  blocked: ["!", "Blocked"], done: ["✓", "Done"],
  started: ["▷", "Started"], progress: ["◉", "Update"], verified: ["✓", "Verified"],
  retained: ["✓", "Retained"], reverted: ["↶", "Reverted"], invalid: ["×", "Invalid"],
  unknown: ["—", "No record"], running: ["●", "Running"], waiting: ["Ⅱ", "Waiting"],
  completed: ["✓", "Completed"], returned: ["↩", "Reported"], stopped: ["■", "Stopped"],
};
const gateNames = ["Load", "Accuracy", "State", "Serving"];
const number = value => value.toLocaleString("en-US", { maximumFractionDigits: 2 });
const time = at => new Date(at).toTimeString().slice(0, 8);
const stamp = at => new Date(at).toLocaleString("en-GB", {
  day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit",
});
const id = item => `#${String(item.index + 1).padStart(2, "0")}`;
const load = data => `C${data.c} / N${data.n}`;
let snapshot = { state: {}, events: [] };
let events = [], selected = -1, following = true;
let replay = null, replayEnd = Infinity;
let phase = "P", metric = "tps", connected = false;
let viewChoice = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function label(key = "unknown") {
  const [icon, title] = labels[key];
  const node = element("span", null, "badge " + key);
  node.append(element("i", icon, key), title);
  return node;
}

function connection() {
  $("connection").classList.toggle("offline", !connected);
  $("connection").textContent = connected ? "Connected" : "Offline";
  const warnings = [];
  if (!connected) warnings.push("Refresh unavailable. Keeping the last snapshot and retrying.");
  if (snapshot.skipped) warnings.push(`Skipped ${snapshot.skipped} malformed records.`);
  if (snapshot.partial) warnings.push("Waiting for the last complete line.");
  if (snapshot.activity_unavailable) warnings.push("Some agent signals are unavailable. Showing reported updates where available.");
  $("notice").hidden = !warnings.length;
  $("notice").textContent = warnings.join(" ");
  $("refresh").textContent = snapshot.demo ? "Demo replay · Synthetic" : "Refresh every 3s";
}

function overview() {
  const { state, demo } = snapshot;
  $("demo").hidden = !demo;
  $("runTitle").hidden = !snapshot.title;
  $("runTitle").textContent = snapshot.title;
  document.title = (snapshot.title ? snapshot.title + " · " : "") + "SGLang NPU Bring-up";
  $("status").replaceChildren(label(state.status));
  const updated = [state.updated_at, events.at(-1)?.at].filter(Boolean).sort().at(-1);
  $("updated").textContent = updated ? "Last milestone  " + stamp(updated) : "Waiting for the first update";
  const active = state.stage || events.at(-1)?.stage;
  const step = Object.keys(stages).indexOf(active) + 1;
  $("step").textContent = step ? `Stage ${step} of 8` : "";
  $("headline").textContent = headlines[active] || "Model bring-up";
  const retained = events.filter(e => e.result === "retained").length;
  const total = events.length ? events.length + (events.length === 1 ? " event" : " events") : "";
  $("activity").textContent = retained ? total + " · " + retained + " retained" : total;
  const visited = new Set(events.map(e => e.stage));
  $("stages").replaceChildren(...Object.entries(stages).map(([key, title]) => {
    const node = element("li");
    node.append(element("b", key), title);
    if (visited.has(key)) node.className = "visited";
    if (key === active) {
      node.className = "active";
      node.setAttribute("aria-current", "step");
    }
    return node;
  }));
  const passed = Object.values(state.gates || {}).filter(status => status === "pass").length;
  $("passed").textContent = `${passed} of 4 passed`;
  $("gates").replaceChildren(...gateNames.map((title, i) => {
    const key = `G${i + 1}`, node = element("span");
    node.append(element("strong", title), label(state.gates?.[key]));
    node.title = key + " " + title;
    return node;
  }));
}

const reported = status => ["completed", "returned"].includes(status);
const openWork = status => ["running", "waiting", "blocked"].includes(status);

function teamMembers(stage) {
  const members = new Map();
  const states = { started: "running", progress: "running", waiting: "waiting", completed: "completed", blocked: "blocked" };
  for (const e of events) {
    if (e.stage !== stage) continue;
    const handoff = ["E0", "S1"].includes(stage) && e.result === "verified";
    const status = handoff ? "completed" : states[e.result];
    if (!status) continue;
    const name = e.agent || roles[e.role];
    const key = e.role + "/" + name;
    if (e.agent) members.delete(e.role + "/" + roles[e.role]);
    const context = e.context || (e.result !== "started" ? members.get(key)?.context : null);
    members.set(key, { ...e, agent: name, status, context });
  }
  for (const signal of snapshot.agents || []) {
    if (signal.stage && signal.stage !== stage && !openWork(signal.status)) continue;
    const key = signal.role + "/" + signal.agent;
    const placeholder = signal.role + "/" + roles[signal.role];
    const entry = members.get(key) || members.get(placeholder);
    members.delete(placeholder);
    const merged = { ...entry, ...signal, stage: signal.stage || stage };
    if (entry?.context && entry.at > signal.at) merged.context = entry.context;
    if (entry && (entry.at > signal.at || (signal.status === "returned" && ["blocked", "completed"].includes(entry.status)))) {
      merged.status = entry.status;
      merged.at = entry.at;
    }
    members.set(key, merged);
  }
  const rank = m => m.role === "pm" ? 0 : openWork(m.status) ? 1 : 2;
  return [...members.values()].sort((a, b) => rank(a) - rank(b) || b.at.localeCompare(a.at));
}

function taskProgress(stage, members) {
  const steps = $("tasks"), heading = $("taskSummary");
  steps.replaceChildren();
  if (stage !== "S1") {
    const current = members.filter(m => m.stage === stage && m.role !== "pm");
    heading.textContent = current.length
      ? stage + " · " + current.filter(m => reported(m.status)).length + " reported · " + current.length + " known assignments"
      : "Waiting for assignment updates";
    return;
  }
  const tasks = ["scan", "architecture", "knowledge", "operator"];
  let done = 0;
  for (const role of tasks) {
    const assigned = members.filter(m => m.stage === stage && m.role === role);
    const member = assigned.find(m => openWork(m.status)) || assigned[0];
    let status = member?.status || "pending";
    if (role === "scan" && snapshot.state.scan_imported && (!member || member.at < snapshot.state.updated_at)) {
      status = "completed";
    }
    if (reported(status)) done++;
    const card = element("div", null, "task " + status);
    card.append(element("strong", role === "scan" ? "Scan import" : roles[role]), label(status));
    steps.append(card);
  }
  heading.textContent = "S1 · " + done + " of 4 reported";
}

function agentRow(member) {
  const row = element("div", null, "member");
  row.setAttribute("role", "listitem");
  const name = element("div", null, "identity");
  const role = member.role === "pm" ? "Coordination" : roles[member.role];
  name.append(element("strong", member.agent), element("small", member.agent === role ? member.stage : role));
  const usage = member.context, context = element("div", null, "usage");
  if (usage) {
    const percent = (100 * usage.input / usage.window).toFixed(1) + "%";
    const text = number(usage.input) + " / " + number(usage.window);
    const meter = element("progress");
    meter.max = usage.window;
    meter.value = usage.input;
    meter.setAttribute("aria-label", member.agent + " context usage");
    meter.title = text + " tokens · " + percent;
    const summary = element("div", text);
    summary.append(element("strong", percent));
    context.append(summary, meter);
  } else context.append("No context data");
  const count = member.compactions ?? usage?.compactions;
  const meta = element("div", null, "signal");
  meta.append(element("time", time(member.at)), element("small", count == null ? "" : count + (count === 1 ? " compaction" : " compactions")));
  meta.title = stamp(member.at);
  row.append(name, label(member.status), context, meta);
  if (member.title) row.title = member.title;
  return row;
}

function teamView() {
  const stage = snapshot.state.stage || events.at(-1)?.stage;
  const members = teamMembers(stage);
  const active = members.filter(m => openWork(m.status)).length;
  $("activeCount").textContent = active + " open";
  $("teamTab").title = active + " open assignments including waiting and blocked roles";
  const newest = members.map(m => m.at).sort().at(-1);
  $("teamTime").textContent = newest ? "Last signal " + time(newest) : "";
  taskProgress(stage, members);
  $("roster").replaceChildren(...members.map(agentRow));
  $("usageNote").textContent = "Latest input / effective window · A handoff does not confirm acceptance.";
  const team = viewChoice === "team" || (!viewChoice && (stage === "S1" || members.length > 0) && !events.some(e => e.formal));
  $("team").hidden = !team;
  $("teamTime").hidden = !team;
  $("phase").hidden = team;
  $("performance").hidden = team;
  $("teamTab").setAttribute("aria-pressed", team);
  $("performanceTab").setAttribute("aria-pressed", !team);
}

function table() {
  const visible = events.filter(e => !$("stageFilter").value || e.stage === $("stageFilter").value);
  $("count").textContent = visible.length === events.length ? String(visible.length) : `${visible.length} of ${events.length}`;
  $("empty").hidden = visible.length > 0;
  const rows = visible.reverse().map(e => {
    const row = element("tr"), f = e.formal;
    row.dataset.index = e.index;
    if (f) row.className = "measured";
    const title = element("button", e.title);
    for (const value of [`${id(e)}  ${time(e.at)}`, [e.stage, e.phase].filter(Boolean).join(" · "),
      title, e.agent ? e.agent + " · " + roles[e.role] : roles[e.role], label(e.result), f ? load(f) : "—", f ? number(f.tps) : "—", f?.avg_ms != null ? number(f.avg_ms) : "—"]) {
      const cell = row.insertCell();
      cell.append(value);
    }
    row.onclick = () => select(e.index);
    return row;
  });
  $("rows").replaceChildren(...rows);
}

function detail() {
  const e = events[selected], box = $("detail");
  $("detailTitle").textContent = replay ? "Replaying" : following ? "Last milestone" : "Iteration details";
  $("position").textContent = e ? `${id(e)} / ${events.length}` : "—";
  $("play").textContent = replay ? "Pause" : replayEnd !== Infinity && selected < events.length - 1 ? "Resume" : "Replay";
  $("play").setAttribute("aria-pressed", Boolean(replay));
  $("play").disabled = events.length < 2;
  $("previous").disabled = selected <= 0;
  $("next").disabled = selected >= events.length - 1;
  $("latest").setAttribute("aria-pressed", following);
  $("latest").textContent = following ? "Following" : "Go to latest";
  $("latest").disabled = following;
  for (const row of $("rows").children) {
    if (Number(row.dataset.index) === selected) row.setAttribute("aria-current", "true");
    else row.removeAttribute("aria-current");
  }
  box.replaceChildren();
  if (!e) {
    box.append(element("p", "Waiting for the first milestone."));
    return;
  }
  const info = element("div", null, "meta");
  info.append(label(e.result), [e.stage, e.phase, roles[e.role]].filter(Boolean).join(" · "), element("time", time(e.at)));
  box.append(info, element("h3", e.title));
  if (e.note) box.append(element("p", e.note));
  else if (e.formal) {
    const f = e.formal, latency = e.phase === "P" ? "TTFT" : "TPOT";
    const delay = f.avg_ms == null ? "" : ` · Avg ${latency} ${number(f.avg_ms)} ms`;
    box.append(element("p", `${number(f.tps)} tok/s${delay} at ${f.c} concurrent requests.`));
  }
  if (e.completed != null) {
    const progress = element("progress");
    progress.max = 198;
    progress.value = e.completed;
    progress.setAttribute("aria-label", "Completed GPQA predictions");
    box.append(element("strong", `GPQA · ${e.completed} / 198 completed`), progress);
  }
}

function matchedBaseline(points, current) {
  const measurement = current?.formal;
  if (!measurement?.group) return;
  return points.find(e => e.index < current.index && e.stage === "S3" && e.result === "verified"
    && e.formal.group === measurement.group && e.formal.c === measurement.c && e.formal.n === measurement.n);
}

function metricSummary(current, baseline) {
  const latency = phase === "P" ? "Avg TTFT" : "Avg TPOT";
  const throughput = phase === "P" ? "Input throughput" : "Output throughput";
  for (const [key, title, unit] of [["tps", throughput, "tok/s"], ["avg_ms", latency, "ms"]]) {
    const button = $(key);
    button.setAttribute("aria-pressed", key === metric);
    const value = element("span", null, "value");
    value.append(element("b", current?.formal[key] != null ? number(current.formal[key]) : "—"), element("small", unit));
    button.replaceChildren(element("span", title, "metric-label"), value);
    if (baseline?.formal[key] != null && current.formal[key] != null) {
      const delta = (current.formal[key] / baseline.formal[key] - 1) * 100;
      const improvement = key === "tps" ? delta > 0 : delta < 0;
      const change = Math.abs(delta) < .05 ? "Flat" : (delta > 0 ? "↑ " : "↓ ") + Math.abs(delta).toFixed(1) + "%";
      const tag = element("span", change, "delta");
      if (change !== "Flat") tag.classList.add(improvement ? "gain" : "loss");
      value.append(tag);
    }
  }
  const matched = $("matched");
  matched.hidden = !baseline || selected !== current.index;
  matched.replaceChildren();
  if (!matched.hidden) {
    for (const [name, e] of [["Baseline", baseline], ["Selected", current]]) {
      const column = element("div");
      column.append(element("dt", name + " " + id(e)),
        element("dd", number(e.formal.tps) + " tok/s"),
        element("dd", latency + " · " + (e.formal.avg_ms == null ? "—" : number(e.formal.avg_ms) + " ms")));
      matched.append(column);
    }
  }
  $("comparison").textContent = baseline ? `Change vs. baseline ${id(baseline)}` : "Verified measurements only";
  $("load").textContent = current ? `${id(current)} · ${current.formal.c} concurrent · ${current.formal.n} requests` : "";
  return metric === "tps" ? throughput + " · tok/s" : latency + " · ms";
}

function plot() {
  const measured = events.filter(e => e.phase === phase && e.formal && e.index <= replayEnd);
  const current = measured.findLast(e => e.index <= selected);
  const points = measured.filter(e => e.formal[metric] != null);
  const box = $("chart");
  box.replaceChildren();
  for (const btn of $("phase").children) btn.setAttribute("aria-pressed", btn.dataset.value === phase);
  const chartLabel = metricSummary(current, matchedBaseline(measured, current));
  if (current && current.formal[metric] == null) {
    box.append(element("span", "Average latency unavailable for this measurement"));
    return;
  }
  if (!current) {
    box.append(element("span", `No ${phase} measurements yet`));
    return;
  }
  const width = box.clientWidth, height = box.clientHeight;
  if (!width || !height) return;
  const values = points.map(e => e.formal[metric]);
  const max = Math.max(...values), min = Math.min(...values);
  const spread = max - min || max / 2;
  const unit = 10 ** Math.floor(Math.log10(spread / 3));
  const interval = Math.ceil(spread / (3 * unit)) * unit;
  const bottom = Math.max(0, Math.floor(min / interval) * interval - (max === min ? interval : 0));
  const divisions = Math.max(2, Math.ceil((max - bottom) / interval));
  const top = bottom + divisions * interval;
  const ticks = Array.from({ length: divisions + 1 }, (_, i) => number(top - i * interval));
  const left = Math.max(...ticks.map(v => v.length)) * 7 + 12, right = width - 18;
  const step = (right - left) / Math.max(1, points.length - 1);
  const x = i => points.length === 1 ? (left + right) / 2 : left + i * step;
  const y = i => 14 + (height - 47) * (top - values[i]) / (top - bottom);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  function mark(tag, attributes, text) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    svg.append(node);
    return node;
  }
  svg.setAttribute("role", "slider");
  svg.setAttribute("tabindex", "0");
  svg.setAttribute("aria-label", chartLabel);
  svg.setAttribute("aria-valuemin", "1");
  svg.setAttribute("aria-valuemax", points.length);
  box.append(svg);
  const gradient = mark("linearGradient", { id: "wash", x1: 0, x2: 0, y1: 0, y2: 1 });
  for (const [offset, opacity] of [[0, .17], [1, .01]]) {
    const stop = document.createElementNS(svg.namespaceURI, "stop");
    stop.setAttribute("offset", offset);
    stop.setAttribute("stop-opacity", opacity);
    gradient.append(stop);
  }
  ticks.forEach((text, i) => {
    const pos = 14 + (height - 47) * i / divisions;
    mark("line", { x1: left, y1: pos, x2: right, y2: pos, class: "grid" });
    mark("text", { x: left - 10, y: pos + 4, "text-anchor": "end" }, text);
  });
  const guide = mark("line", { y1: 10, y2: height - 32, class: "guide" });
  const path = points.map((_, i) => `${x(i)},${y(i)}`).join(" ");
  if (points.length > 1) mark("polygon", { points: `${path} ${right},${height - 33} ${left},${height - 33}`, fill: "url(#wash)" });
  mark("polyline", { points: path, class: "trace" });
  points.forEach((point, i) => {
    mark("circle", { cx: x(i), cy: y(i), r: 5, class: "point" });
    if ((i % Math.max(1, Math.ceil(48 / step)) === 0 && x(i) < right - 38) || i === points.length - 1) {
      mark("text", { x: x(i), y: height - 8, "text-anchor": "middle" }, id(point));
    }
  });
  const halo = mark("circle", { r: 12, class: "halo" });
  const marker = mark("circle", { r: 6, class: "chosen" });
  const tip = element("div");
  tip.id = "tip";
  box.append(tip);
  let cursor = points.indexOf(current);
  function focus(i, show = true) {
    cursor = Math.max(0, Math.min(i, points.length - 1));
    const e = points[cursor], cx = x(cursor), cy = y(cursor);
    for (const key of ["x1", "x2"]) guide.setAttribute(key, cx);
    for (const dot of [marker, halo]) {
      dot.setAttribute("cx", cx);
      dot.setAttribute("cy", cy);
    }
    tip.hidden = !show;
    tip.replaceChildren(element("strong", `${number(values[cursor])} ${metric === "tps" ? "tok/s" : "ms"} · ${load(e.formal)}`),
      element("span", `${id(e)} ${e.title}`));
    svg.setAttribute("aria-valuenow", cursor + 1);
    svg.setAttribute("aria-valuetext", tip.textContent);
    if (show) {
      tip.style.left = `${Math.max(0, Math.min(cx - tip.offsetWidth / 2, width - tip.offsetWidth))}px`;
      tip.style.top = `${cy < tip.offsetHeight + 15 ? cy + 12 : cy - tip.offsetHeight - 12}px`;
    }
  }
  const nearest = ev => Math.round((ev.clientX - svg.getBoundingClientRect().left - left) / step);
  svg.onpointermove = ev => focus(nearest(ev));
  svg.onfocus = () => focus(cursor);
  svg.onblur = svg.onpointerleave = () => focus(points.indexOf(current), false);
  svg.onclick = ev => { focus(nearest(ev)); select(points[cursor].index); };
  svg.onkeydown = ev => {
    if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") focus(cursor + (ev.key === "ArrowLeft" ? -1 : 1));
    else if (ev.key === "Enter" || ev.key === " ") { select(points[cursor].index); $("chart").querySelector("svg").focus(); }
    else return;
    ev.preventDefault();
  };
  focus(cursor, false);
}

function select(index, live = false, playing = false) {
  if (!playing || index >= events.length - 1) {
    clearInterval(replay);
    replay = null;
  }
  following = live;
  selected = live ? events.length - 1 : index;
  replayEnd = playing ? index : Infinity;
  phase = events[selected]?.phase || phase;
  detail();
  plot();
}

$("play").onclick = () => {
  if (replay) {
    clearInterval(replay);
    replay = null;
    detail();
    return;
  }
  replay = setInterval(() => select(selected + 1, false, true), 1800);
  select(following || selected === events.length - 1 ? 0 : selected, false, true);
};
$("latest").onclick = () => select(events.length - 1, true);
$("previous").onclick = () => select(selected - 1);
$("next").onclick = () => select(selected + 1);
$("phase").onclick = ev => {
  if (ev.target.dataset.value) {
    phase = ev.target.dataset.value;
    const point = events.findLast(e => e.phase === phase && e.formal);
    if (point) select(point.index);
    else plot();
  }
};
for (const key of ["tps", "avg_ms"]) $(key).onclick = () => { metric = key; plot(); };
$("stageFilter").onchange = () => { table(); detail(); };
for (const key of ["team", "performance"]) $(key + "Tab").onclick = () => {
  viewChoice = key;
  teamView();
  if (key === "performance") plot();
};
new ResizeObserver(plot).observe($("chart"));

let previous = "";
async function refresh() {
  try {
    const response = await fetch("/snapshot", { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw Error();
    const text = await response.text();
    connected = true;
    if (text !== previous) {
      const next = JSON.parse(text);
      const changed = !previous || JSON.stringify(next.events) !== JSON.stringify(snapshot.events);
      snapshot = next;
      if (changed) events = snapshot.events.map((e, index) => ({ ...e, index }));
      overview();
      teamView();
      if (changed) {
        table();
        if (following || !events[selected]) select(events.length - 1, true);
        else {
          detail();
          plot();
        }
      }
      previous = text;
    }
  } catch {
    connected = false;
  }
  connection();
  setTimeout(refresh, 3000);
}

const theme = matchMedia("(prefers-color-scheme: dark)");
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").title = dark ? "Use light theme" : "Use dark theme";
  $("theme").setAttribute("aria-label", $("theme").title);
}
setTheme(theme.matches);
theme.onchange = () => setTheme(theme.matches);
$("theme").onclick = () => setTheme(document.documentElement.dataset.theme !== "dark");

function presentation(enabled) {
  document.body.classList.toggle("presenting", enabled);
  $("present").setAttribute("aria-pressed", enabled);
  $("present").querySelector("span").textContent = enabled ? "Exit" : "Present";
  if (enabled) window.scrollTo(0, 0);
}
$("present").onclick = async () => {
  const enabled = !document.body.classList.contains("presenting");
  $("present").title = enabled ? "Exit presentation (Esc)" : "Presentation view";
  presentation(enabled);
  if (!enabled && document.fullscreenElement) await document.exitFullscreen();
  else if (enabled && document.fullscreenEnabled) {
    try {
      await document.documentElement.requestFullscreen();
    } catch {
      $("present").title = "Windowed presentation (Esc to exit)";
    }
  }
};
document.onfullscreenchange = () => presentation(Boolean(document.fullscreenElement));
document.addEventListener("keydown", ev => {
  if (ev.key === "Escape" && document.body.classList.contains("presenting")) {
    if (document.fullscreenElement) document.exitFullscreen();
    presentation(false);
  }
});
for (const [key, title] of Object.entries(stages)) $("stageFilter").add(new Option(key + " · " + title, key));
refresh();
