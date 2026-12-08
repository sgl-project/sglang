// Launch explorer for SemiAnalysis InferenceX AgentX submissions on SGLang cookbook pages.
//
// Reads a generated `agentx/<org>/<model>.jsx` (`agentx` export, produced by the
// sa-infx-cookbook sync scripts). Pick hardware -> checkpoint -> deployment shape ->
// concurrency -> KV offload -> router and get every process of that deployment as raw
// commands (etcd / NATS / Mooncake, workers, frontend or router), one tab per process, with
// provenance back to the SA run. Only the measured KV tier + submitted router is verified;
// the other combinations are derived (see kvTransform).
//
// Data encoding (mirrors the Python encoder, which verifies every point decodes exactly):
//   cell.routers[r].blocks   base blocks of the cell's first point. A block is either full
//                            ({kind, cmd, args, env|envRef, ...}), `{ref:[cell, router, i], diff}`
//                            (relative to another cell's block) or `{from: i, diff}` (relative
//                            to block i of this cell's submitted router).
//   point.patch[r]           later points: null | {replace: blocks} | per-block
//                            {args: {flag: [values]|null}, env: {k: v|null}} | {block: full}.
//   point.files[r]           later points whose config files differ from the cell's first point
//                            (e.g. an nginx.conf for another frontend count): their file ids.
// `data` may also be an array of such files (a generated snapshot plus a hand-maintained
// platform): they render as one explorer, and each file's source.text labels its own hardware.
export const AgentX = ({ data: input }) => {
  // Concatenating shifts the cell indexes of cross-cell `ref` blocks and the `envRef` indexes, in
  // base blocks and point patches alike.
  const data = !Array.isArray(input) ? input : input.reduce((acc, d) => {
    const shift = (b) => ({
      ...b,
      ...(b.ref ? { ref: [b.ref[0] + acc.cells.length, ...b.ref.slice(1)] } : {}),
      ...(b.envRef !== undefined ? { envRef: b.envRef + acc.envs.length } : {}),
    });
    const shiftPatch = (p) => (!p ? p : Array.isArray(p)
      ? p.map((x) => (x && x.block ? { ...x, block: shift(x.block) } : x))
      : { ...p, replace: p.replace.map(shift) });
    const cells = d.cells.map((c) => ({
      ...c,
      routers: Object.fromEntries(Object.entries(c.routers).map(([r, v]) => [r, { ...v, blocks: v.blocks.map(shift) }])),
      points: c.points.map((pt) => (!pt.patch ? pt : {
        ...pt,
        patch: Object.fromEntries(Object.entries(pt.patch).map(([r, p]) => [r, shiftPatch(p)])),
      })),
    }));
    return {
      ...acc,
      hardware: [...acc.hardware, ...d.hardware],
      checkpoints: [...acc.checkpoints, ...d.checkpoints.filter((k) => !acc.checkpoints.some((a) => a.id === k.id))],
      cells: [...acc.cells, ...cells],
      envs: [...acc.envs, ...(d.envs || [])],
      files: { ...acc.files, ...(d.files || {}) },
      kvMooncake: acc.kvMooncake || d.kvMooncake,
      hardwareText: { ...acc.hardwareText, ...Object.fromEntries(d.hardware.map((h) => [h.id, d.source.text || {}])) },
    };
  }, { ...input[0], hardware: [], checkpoints: [], cells: [], envs: [], files: {}, kvMooncake: null, hardwareText: {} });
  if (!data || !data.cells) {
    return <div style={{padding: 12, color: "#b91c1c"}}>AgentX: missing <code style={S.code}>data</code> prop</div>;
  }

  // ==== 1. Decoder ====
  const LEAD_FLAGS = [
    "--model-path", "--served-model-name", "--host", "--port", "--disaggregation-mode",
    "--disaggregation-bootstrap-port", "--dist-init-addr", "--nnodes", "--node-rank", "--request-plane",
    "--kv-events-config",
  ];
  const argRank = (name) => {
    const i = LEAD_FLAGS.indexOf(name);
    return i >= 0 ? [i, ""] : [LEAD_FLAGS.length, name];
  };
  const cmpArgs = (a, b) => {
    const [ra, na] = argRank(a[0]);
    const [rb, nb] = argRank(b[0]);
    if (ra !== rb) return ra - rb;
    return na < nb ? -1 : na > nb ? 1 : 0;
  };
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const sortedObj = (o) => Object.fromEntries(Object.keys(o).sort().map((k) => [k, o[k]]));

  const applyDiff = (block, d) => {
    if (!d) return clone(block);
    if (d.block) return clone(d.block);
    const b = clone(block);
    const da = d.args || {};
    let args = b.args.filter((a) => da[a[0]] !== null);
    args = args.map((a) => (da[a[0]] !== undefined ? [a[0], ...da[a[0]]] : a));
    const names = new Set(args.map((a) => a[0]));
    for (const [k, v] of Object.entries(da)) if (v !== null && !names.has(k)) args.push([k, ...v]);
    if (b.kind === "worker") args.sort(cmpArgs);
    b.args = args;
    const de = d.env || {};
    const env = {};
    for (const [k, v] of Object.entries(b.env || {})) if (de[k] !== null) env[k] = v;
    for (const [k, v] of Object.entries(de)) if (v !== null) env[k] = v;
    b.env = sortedObj(env);
    return b;
  };
  const applyPatch = (base, p) => {
    if (!p) return clone(base);
    if (!Array.isArray(p)) return clone(p.replace);
    return base.map((b, i) => applyDiff(b, p[i]));
  };
  const fromRef = (ref, e) => {
    const drop = e.drop || [];
    const r = Object.fromEntries(Object.entries(clone(ref)).filter(([k]) => !drop.includes(k)));
    for (const [k, v] of Object.entries(e)) if (!["from", "diff", "drop", "ref"].includes(k)) r[k] = v;
    return applyDiff(r, e.diff);
  };
  const memo = {};
  const materialize = (ci, router) => {
    const key = `${ci}|${router}`;
    if (memo[key]) return memo[key];
    const cell = data.cells[ci];
    const out = cell.routers[router].blocks.map((e) => {
      if (e.ref) return fromRef(materialize(e.ref[0], e.ref[1])[e.ref[2]], e);
      if (e.from !== undefined) return fromRef(materialize(ci, cell.submitted)[e.from], e);
      return clone(e);
    });
    const resolved = out.map((b) => (b.envRef === undefined ? b : {
      ...Object.fromEntries(Object.entries(b).filter(([k]) => k !== "envRef")),
      env: sortedObj(data.envs[b.envRef]),
    }));
    memo[key] = resolved;
    return resolved;
  };
  // KV-offload tiers: "none" | "hicache" | "mooncake" (external linker). A derived tier strips
  // the measured tier from the cache-owning workers and adds the target tier's settings
  // (cell.kv.hicache / data.kvMooncake), mirroring the generator's kv.py.
  const LINKER_FLAGS = ["--enable-unified-cache-external-linker", "--unified-cache-external-linker-backend", "--unified-cache-external-linker-config", "--hicache-storage-backend-extra-config"];
  const STORE_ONLY_ENV = ["MOONCAKE_MASTER", "MOONCAKE_TE_META_DATA_SERVER", "MOONCAKE_GLOBAL_SEGMENT_SIZE", "MOONCAKE_STANDALONE_STORAGE"];
  const CACHE_ROLES = ["agg", "prefill"];
  const isKvFlag = (n) => n === "--enable-hierarchical-cache" || n.startsWith("--hicache-") || LINKER_FLAGS.includes(n);
  const kvTransform = (blocks, source, target, cellKv, router) => {
    if (source === target) return blocks;
    const mc = data.kvMooncake;
    const sourceUsesStore = source === "mooncake" || blocks.some((b) =>
      b.kind === "worker" && (b.args || []).some((a) => a[0] === "--hicache-storage-backend" && a[1] === "mooncake"));
    const out = [];
    for (const b0 of blocks) {
      if (sourceUsesStore && (b0.kind === "mooncake-master" || b0.kind === "mooncake-store")) continue;
      const b = { ...b0, args: (b0.args || []).map((a) => [...a]), env: { ...(b0.env || {}) } };
      if (b.kind === "worker") {
        b.args = b.args.filter((a) => !isKvFlag(a[0]));
        if (sourceUsesStore) b.env = Object.fromEntries(Object.entries(b.env).filter(([k]) => !STORE_ONLY_ENV.includes(k)));
        let add = [];
        let env = {};
        if (CACHE_ROLES.includes(b.role)) {
          if (target === "hicache") add = cellKv.hicache.args;
          else if (target === "mooncake") { add = mc.args; env = mc.env; }
        } else if (target === "mooncake") env = mc.decode_env;
        const names = new Set(b.args.map((a) => a[0]));
        for (const a of add) if (!names.has(a[0])) b.args.push([...a]);
        b.args.sort(cmpArgs);
        for (const [k, v] of Object.entries(env)) if (b.env[k] === undefined) b.env[k] = v;
        b.env = sortedObj(b.env);
      }
      out.push(b);
    }
    if (target === "mooncake") {
      // Right before the first worker: after etcd / NATS and the Dynamo frontend (launch order).
      out.splice(out.findIndex((b) => b.kind === "worker"), 0, clone(mc.master[router]));
    }
    return out;
  };
  // Submissions record router flags that sgl-router does not all take; render the sgl-router command that
  // python/sglang/test/agentx_common.py launches for them, and keep the two in step.
  // sgl-router reads each worker's PD role from its /server_info, so one --worker-urls list
  // replaces --prefill/--decode.
  // Flags whose behavior is sgl-router's default, or that it has no counterpart for.
  const ROUTER_FLAGS_DROPPED = new Set(["--pd-disaggregation", "--request-id-headers",
    "--connect-timeout-secs", "--disable-health-check", "--balance-abs-threshold",
    "--retry-backoff-multiplier"]);
  // cache_aware learns prefixes only from the cache-owning workers' KV events. sgl-router finds
  // them through each worker's /server_info: one port per DP rank from the advertised base, and
  // with --load-publish-endpoint auto as many again for load reports. Workers sharing a node
  // offset that base by LOCAL_WORKER_RANK.
  const KV_EVENTS_PORT = 5557;
  const kvEventsConfig = (port) => `{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:${port}"}`;
  // The router renders chats itself, so it needs the workers' render defaults.
  const RENDER_ENV = ["SGLANG_DEFAULT_THINKING", "SGLANG_DSV4_REASONING_EFFORT", "SGLANG_DSV41_REASONING_EFFORT"];
  const flag = (blk, name) => (((blk && blk.args) || []).find((a) => a[0] === name) || [])[1];
  const withKvEvents = (w) => {
    if (w.kind !== "worker" || !CACHE_ROLES.includes(w.role) || flag(w, "--kv-events-config")) return w;
    const ranks = Number(flag(w, "--data-parallel-size") || flag(w, "--dp-size") || flag(w, "--dp") || 1)
      * Number(flag(w, "--attn-dp-size") || 1);
    const shared = w.local_ranks
      ? `KV_EVENTS_CONFIG=${JSON.stringify(kvEventsConfig(`$((${KV_EVENTS_PORT} + ${2 * ranks} * LOCAL_WORKER_RANK))`))}`
      : null;
    const args = [...w.args, ["--kv-events-config", shared ? "$KV_EVENTS_CONFIG" : kvEventsConfig(KV_EVENTS_PORT)],
      ["--load-publish-endpoint", "auto"]].sort(cmpArgs);
    return { ...w, ...(shared ? { preamble: [...(w.preamble || []), shared] } : {}), args };
  };
  const toSglRouter = (blocks) => {
    const b = blocks.find((x) => x.kind === "sgl-router");
    const worker = blocks.find((w) => w.kind === "worker");
    const model = flag(worker, "--model-path");
    const served = flag(worker, "--served-model-name") || model;
    const urls = [];
    const rest = [];
    // --disable-retries wins over --retry-max-retries, as it does in the gateway.
    const retriesOff = (b.args || []).some((a) => a[0] === "--disable-retries");
    for (const a of b.args || []) {
      if (a[0] === "--prefill" || a[0] === "--decode") urls.push(a[1]);
      else if (a[0] === "--worker-urls") urls.push(...a.slice(1));
      // consistent_hashing pinned a routing key to a worker; cache_aware, which keeps a
      // conversation on the worker holding its prefix, stands in for it (sgl-router's sticky
      // is the exact counterpart, but needs clients to send the key).
      else if (a[0] === "--policy") rest.push(["--policy", a[1] === "consistent_hashing" ? "cache_aware" : a[1]]);
      // The recipe bounds the whole request; sgl-router bounds the time to response headers,
      // the silence between chunks and the request lifetime separately.
      else if (a[0] === "--request-timeout-secs") rest.push(a, ["--stream-idle-timeout-secs", a[1]], ["--stale-request-timeout-secs", a[1]]);
      else if (a[0] === "--retry-max-retries") { if (!retriesOff) rest.push(["--retry-max-attempts", String(Number(a[1]) + 1)]); }
      else if (a[0] === "--disable-retries") rest.push(["--retry-max-attempts", "1"]);
      else if (!ROUTER_FLAGS_DROPPED.has(a[0])) rest.push(a);
    }
    const cacheAware = rest.some((a) => a[0] === "--policy" && a[1] === "cache_aware");
    if (!cacheAware) {
      const router = { ...b, cmd: "sgl-router", args: [["--model-id", served], ["--no-tokenizer"], ["--worker-urls", ...urls], ...rest] };
      return blocks.map((x) => (x === b ? router : x));
    }
    const cacheWorker = blocks.find((w) => w.kind === "worker" && CACHE_ROLES.includes(w.role));
    const env = Object.fromEntries(Object.entries((cacheWorker && cacheWorker.env) || {}).filter(([k]) => RENDER_ENV.includes(k)));
    const router = { ...b, cmd: "sgl-router", env: sortedObj({ ...(b.env || {}), ...env }),
      args: [["--model-id", served], ["--tokenizer-path", model], ["--worker-urls", ...urls], ...rest] };
    return blocks.map((x) => (x === b ? router : withKvEvents(x)));
  };
  // SGLang 1.0 takes the linker's storage options only from --unified-cache-external-linker-config
  // and refuses --hicache-storage-backend-extra-config, which older submissions and kv.py record.
  // Builds from before --unified-cache-external-linker-config existed (2026-09-07 to 2026-10-25) take
  // only the old spelling: their cells carry kv.legacyLinkerConfig and keep it.
  const withLinkerConfig = (b, cell) => {
    const args = b.args || [];
    if ((cell.kv || {}).legacyLinkerConfig) return b;
    if (!args.some((a) => a[0] === "--enable-unified-cache-external-linker")
      || args.some((a) => a[0] === "--unified-cache-external-linker-config")) return b;
    return { ...b, args: args.map((a) => (a[0] === "--hicache-storage-backend-extra-config"
      ? ["--unified-cache-external-linker-config", ...a.slice(1)] : a)).sort(cmpArgs) };
  };
  const blocksFor = (ci, pi, router, kv) => {
    const cell = data.cells[ci];
    const base = materialize(ci, router);
    const measured = pi === 0 ? base : applyPatch(base, ((cell.points[pi] || {}).patch || {})[router]);
    const blocks = kvTransform(measured, cell.points[pi].kv, kv || cell.points[pi].kv, cell.kv, router).map((b) => withLinkerConfig(b, cell));
    return blocks.some((b) => b.kind === "sgl-router") ? toSglRouter(blocks) : blocks;
  };

  // ==== 2. Shell formatting ====
  const quote = (v) => {
    const s = String(v);
    if (/^[A-Za-z0-9_@%+=:,./-]+$/.test(s)) return s;
    if (/^[A-Za-z0-9_@%+=:,./${}-]+$/.test(s)) return `"${s}"`; // keep $PLACEHOLDERS expandable
    return `'${s.replace(/'/g, `'\\''`)}'`;
  };
  const formatBlock = (b) => {
    const lines = [];
    for (const p of b.preamble || []) lines.push(p);
    for (const [k, v] of Object.entries(b.env || {})) lines.push(`${k}=${quote(v)} \\`);
    const args = b.args || [];
    if (!args.length) {
      lines.push(b.kind === "nginx" ? "nginx -c nginx.conf -g 'daemon off;'" : b.cmd);
      return lines.join("\n");
    }
    lines.push(`${b.cmd} \\`);
    args.forEach((a, i) => {
      const vals = a.slice(1).map(quote).join(" ");
      lines.push(`  ${a[0]}${vals ? " " + vals : ""}${i < args.length - 1 ? " \\" : ""}`);
    });
    return lines.join("\n");
  };

  // ==== 3. Labels and notes ====
  const ROLE_TITLE = { agg: "Worker", prefill: "Prefill worker", decode: "Decode worker" };
  const ROLE_HEAD = { agg: "$AGG_HEAD_IP", prefill: "$PREFILL_HEAD_IP", decode: "$DECODE_HEAD_IP" };
  const KIND_TITLE = {
    etcd: "etcd — Dynamo control plane",
    nats: "NATS — Dynamo KV-event plane",
    "mooncake-master": "Mooncake master",
    "mooncake-store": "Mooncake store",
    "dynamo-frontend": "Dynamo frontend (OpenAI API)",
    "sgl-router": "SGLang router (OpenAI API)",
    nginx: "nginx — optional frontend load balancer",
  };
  const where = (b, router, workerCount, sidecars) => {
    if (b.kind === "worker") {
      const n = b.nodes_per_worker || 1;
      const parts = [];
      if (b.workers > 1) parts.push(`Start ${b.workers} ${b.role} workers${n > 1 ? `, each spanning ${n} nodes` : b.gpu_pinning ? " across the shared nodes" : ", one per node"}.`);
      if (n > 1) parts.push(`Run on every node of a worker with NODE_RANK=0..${n - 1}; ${ROLE_HEAD[b.role]} is that worker's first node.`);
      if (b.local_ranks) parts.push(`Workers share nodes: set LOCAL_WORKER_RANK per worker (${b.local_ranks.map((r, i) => `worker ${i}: ${r}`).join(" · ")}); the first lines pick its GPUs and ports.`);
      else if (b.gpu_pinning) parts.push(`Workers share nodes: pin GPUs per worker with CUDA_VISIBLE_DEVICES = ${b.gpu_pinning.map((w, i) => `worker ${i}: ${w.filter(Boolean).join(" / ") || "all"}`).join(" · ")}.`);
      if (router === "sglang" && workerCount === 1 && b.role === "agg" && n === 1) parts.push("Serves the OpenAI API on port 30000.");
      if (router === "dynamo") parts.push(sidecars
        ? "Each worker is plain SGLang with its native gRPC server; its Dynamo sidecar (next tab) registers it with Dynamo. Start the workers after etcd/NATS."
        : "Workers register with Dynamo through etcd; start them after etcd/NATS.");
      return parts.join(" ") || `Run on the ${b.role} node.`;
    }
    if (b.kind === "dynamo-sidecar") {
      const n = b.workers || 1;
      const nodes = b.nodes_per_worker || 1;
      const parts = [nodes > 1
        ? `Run one on every node of each ${b.role} worker${n > 1 ? ` (${n} workers × ${nodes} nodes)` : ` (${nodes} nodes)`}, next to that node's process: each waits for its node's gRPC port, then registers that node's ranks with Dynamo through etcd and serves their requests.`
        : `Run one per ${b.role} worker${n > 1 ? ` (${n})` : ""}, on the worker's first node, next to it: it waits for the worker's gRPC port, then registers the worker with Dynamo through etcd and serves its requests.`];
      if (b.local_ranks) parts.push(`Set LOCAL_WORKER_RANK to its worker's (${b.local_ranks.map((r, i) => `worker ${i}: ${r}`).join(" · ")}).`);
      return parts.join(" ");
    }
    if (b.kind === "etcd") return "Start once, before everything else, on $ETCD_IP.";
    if (b.kind === "nats") return (b.cmd || "").includes("nats.conf")
      ? "Start once on $NATS_IP, with nats.conf (below) in the working directory."
      : "Start once on $NATS_IP (JetStream on, storing its state in /tmp/nats).";
    if (b.kind === "mooncake-master") return "Start once on $MOONCAKE_MASTER_IP before the workers.";
    if (b.kind === "mooncake-store") {
      const ports = b.ports || [];
      const per = ports.length > 1 ? `, one instance per port (${ports.join(", ")}; change --port)` : "";
      // srt-slurm's store-infra instances (InfX #4695) run on a node with no worker, adding its DRAM to the store.
      return b.placement === "infra"
        ? `Start on ${b.count_nodes || 1} separate node(s) that run no worker${per}; they add that node's host memory to the store.`
        : `Start on each of the ${b.count_nodes || 1} ${b.placement === "prefill" ? "prefill" : "decode"} node(s)${per}.`;
    }
    if (b.kind === "dynamo-frontend") return (b.count > 1 ? `SA ran ${b.count} frontends on separate nodes behind nginx (previous tab; port 8180 each, nginx on 8000). One frontend on port 8000 also works.` : "Start once; clients connect to port 8000.") + " It finds the workers through etcd, so it can start before them.";
    if (b.kind === "nginx") return "Optional scale-out in front of the frontends (next tab): hashes each session onto one frontend and listens on port 8000, with nginx.conf (below) in the working directory.";
    if (b.kind === "sgl-router") return "Start once after the workers; clients connect to port 8000.";
    return "";
  };
  const noteText = (S) => ({
    "rename-mamba-strategy": <>Flags are mirrored from the submission image: <code style={S.code}>--mamba-scheduler-strategy</code> is the older spelling of <code style={S.code}>--mamba-radix-cache-strategy</code> (<a style={S.a} href="https://github.com/sgl-project/sglang/pull/28151">#28151</a>). Current SGLang accepts only the new name.</>,
    "hicache-size": <><code style={S.code}>--hicache-size</code> is host DRAM per rank in GB, sized to SemiAnalysis's nodes. Scale it to your host memory.</>,
    efa: <><code style={S.code}>MOONCAKE_PROTOCOL=efa</code> reflects SemiAnalysis's AWS-EFA B300 cluster. Use <code style={S.code}>rdma</code> on InfiniBand.</>,
    "nixl-libfabric": <><code style={S.code}>SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC</code> reflects SemiAnalysis's AWS-EFA B300 cluster. On InfiniBand, leave it unset to use NIXL's default UCX backend.</>,
    "ib-devices": <>Set <code style={S.code}>IB_DEVICES</code> to your node's RDMA NICs (comma-separated, e.g. <code style={S.code}>mlx5_0,mlx5_1</code>).</>,
    "mooncake-segment": <><code style={S.code}>MOONCAKE_GLOBAL_SEGMENT_SIZE</code> is the host DRAM each worker process contributes to the Mooncake store. Size it to your host memory.</>,
    "engram-group-store": <><code style={S.code}>group_store</code> in <code style={S.code}>--engram-config</code> must be an empty directory that every worker of the Engram group can see (a shared filesystem across nodes), new for each deployment. SemiAnalysis used a fresh directory under its job log mount; replace <code style={S.code}>/path/to/shared/engram-group-store</code>.</>,
    "sgl-router": <>The router command here is the recorded router flags translated to <code style={S.code}>sgl-router</code>, as the AgentX test harness launches it. Its <code style={S.code}>cache_aware</code> policy learns prefixes only from the workers' KV events, so the workers that hold the cache add <code style={S.code}>--kv-events-config</code> and <code style={S.code}>--load-publish-endpoint auto</code>.</>,
  });
  const notesFor = (blocks) => {
    const names = new Set(blocks.flatMap((b) => (b.args || []).map((a) => a[0])));
    const env = Object.assign({}, ...blocks.map((b) => b.env || {}));
    const text = JSON.stringify(blocks);
    return [
      names.has("--mamba-scheduler-strategy") && "rename-mamba-strategy",
      names.has("--hicache-size") && "hicache-size",
      env.MOONCAKE_PROTOCOL === "efa" && "efa",
      env.SGLANG_DISAGGREGATION_NIXL_BACKEND === "LIBFABRIC" && "nixl-libfabric",
      env.MOONCAKE_GLOBAL_SEGMENT_SIZE !== undefined && "mooncake-segment",
      text.includes("$IB_DEVICES") && "ib-devices",
      blocks.some((b) => b.kind === "sgl-router") && "sgl-router",
      text.includes("/path/to/shared/engram-group-store") && "engram-group-store",
    ].filter(Boolean);
  };
  const PLACEHOLDERS = {
    NODE_RANK: "rank of this node within its worker (0 on the worker's first node)",
    LOCAL_WORKER_RANK: "this worker's index on its node (selects its GPUs and ports)",
    NODE_IP: "IP of the node the command runs on",
    ETCD_IP: "node running etcd",
    NATS_IP: "node running NATS",
    MOONCAKE_MASTER_IP: "node running mooncake_master",
    AGG_HEAD_IP: "first node of this worker",
    PREFILL_HEAD_IP: "first node of this prefill worker",
    DECODE_HEAD_IP: "first node of this decode worker",
    IB_DEVICES: "the node's RDMA NICs",
    EFA_DEVICES: "EFA device filter (AWS EFA fabrics only)",
    DRAFT_MODEL_DIR: "local snapshot directory of the draft checkpoint (see the setup note)",
    SRT_SLURM_RUNTIME: "src/srtctl/runtime_scripts/ of a srt-slurm checkout (see the setup note)",
  };
  const placeholderText = (name) =>
    PLACEHOLDERS[name] ||
    (/^(AGG|PREFILL|DECODE)_(\d+)_HEAD_IP$/.test(name)
      ? `first node of ${name.split("_")[0].toLowerCase()} worker ${name.split("_")[1]}`
      : /^FRONTEND_(\d+)_IP$/.test(name)
        ? `node of frontend ${name.split("_")[1]}`
        : "");

  // Shareable links: the selection lives in `ax_*` query parameters (the Deployment panel above owns
  // the URL hash). Deployments are named by their label, not by SA's search-space index, so links
  // survive re-syncs; anything that no longer exists falls back to the nearest valid choice.
  const slugify = (s) => s.toLowerCase()
    .replace(/\s*\((\d+) nodes?\)/g, "-$1n")
    .replace(/\s*·\s*prefill\s+/g, "-p-")
    .replace(/\s*·\s*decode\s+/g, "-d-")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  const ckptSlug = (k) => k.split("/").pop().toLowerCase();
  const cellSlugs = (() => {
    const out = {};
    const groups = {};
    data.cells.forEach((c, i) => { const g = `${c.hw}|${c.ckpt}`; groups[g] = (groups[g] || []).concat([i]); });
    Object.values(groups).forEach((idx) => {
      const count = (arr, v) => arr.filter((x) => x === v).length;
      // Same label: add the spec detail (without the config-key suffix emit adds to tell twins apart),
      // then the submitted router, then a number.
      const base = idx.map((i) => slugify(data.cells[i].label));
      const spec = idx.map((i, j) => (count(base, base[j]) > 1 ? `${base[j]}-${slugify(data.cells[i].detail.replace(` · ${data.cells[i].configKey}`, ""))}` : base[j]));
      const named = idx.map((i, j) => (count(spec, spec[j]) > 1 ? `${spec[j]}-${data.cells[i].submitted}` : spec[j]));
      const seen = {};
      idx.forEach((i, j) => {
        seen[named[j]] = (seen[named[j]] || 0) + 1;
        out[i] = count(named, named[j]) > 1 ? `${named[j]}-${seen[named[j]]}` : named[j];
      });
    });
    return out;
  })();
  const tabSlug = (t) => (t.id === "exports" ? "env"
    : t.file ? t.file.name
    : t.block.kind === "worker" ? (t.block.role === "agg" ? "worker" : t.block.role)
    : t.block.kind === "dynamo-sidecar" ? (t.block.role === "agg" ? "sidecar" : `${t.block.role}-sidecar`)
    : t.block.kind === "mooncake-store" && t.block.placement && t.block.placement !== "decode" ? `mooncake-store-${t.block.placement}`
    : { "dynamo-frontend": "frontend", "sgl-router": "router" }[t.block.kind] || t.block.kind);

  // Provenance: values shared by every point of a deployment live once in cell.prov, and GitHub
  // URLs are stored as ids (mirrors expand_point() in emit.py, which checks the round trip).
  const pointInfo = (c, p) => {
    const q = { ...(c.prov || {}), ...p };
    const R = data.source.repo;
    return {
      ...q,
      recipeUrl: q.recipe ? `${R}/blob/${q.sha}/${q.recipe}` : undefined,
      runUrl: q.run ? `${R}/actions/runs/${q.run}` : undefined,
      jobUrl: q.job ? `${R}/actions/runs/${q.job}` : undefined,
      prUrl: q.pr ? `${R}/pull/${q.pr}` : undefined,
      useComment: q.comment ? `${R}/pull/${q.pr}#issuecomment-${q.comment}` : undefined,
    };
  };

  // ==== 4. State ====
  const [isDark, setIsDark] = useState(false);
  useEffect(() => {
    const check = () => {
      const html = document.documentElement;
      setIsDark(html.classList.contains("dark") || html.getAttribute("data-theme") === "dark" || html.style.colorScheme === "dark");
    };
    check();
    const observer = new MutationObserver(check);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme", "style"] });
    return () => observer.disconnect();
  }, []);

  const hwList = data.hardware.map((h) => h.id);
  const [hw, setHw] = useState(hwList[0]);
  const ckptsFor = (h) => [...new Set(data.cells.filter((c) => c.hw === h).map((c) => c.ckpt))];
  const [ckpt, setCkpt] = useState(ckptsFor(hwList[0])[0]);
  const cellsFor = (h, k) => data.cells.map((c, i) => [c, i]).filter(([c]) => c.hw === h && c.ckpt === k);
  const [cellIdx, setCellIdx] = useState(cellsFor(hwList[0], ckptsFor(hwList[0])[0])[0][1]);
  const [pointIdx, setPointIdx] = useState(0);
  const [router, setRouter] = useState(data.cells[cellIdx].submitted);
  const [kvChoice, setKvChoice] = useState(null); // null = the tier the point was measured with
  // A point's measured tier is always selectable; other tiers only when the deployment can derive them.
  const kvSelectable = (c, p, t) => c.kv.available.includes(t) || t === p.kv;
  const [tab, setTab] = useState(null);
  const [copied, setCopied] = useState(null);
  const [urlRead, setUrlRead] = useState(false);
  const [linked, setLinked] = useState(false); // write ax_* to the URL only once the reader uses the explorer

  const resetCell = (ci) => { setCellIdx(ci); setPointIdx(0); setRouter(data.cells[ci].submitted); setKvChoice(null); };
  const pickHw = (h) => {
    const k = ckptsFor(h)[0];
    setHw(h); setCkpt(k); resetCell(cellsFor(h, k)[0][1]); setLinked(true);
  };
  const pickCkpt = (k) => { setCkpt(k); resetCell(cellsFor(hw, k)[0][1]); setLinked(true); };
  const pickCell = (ci) => { resetCell(ci); setLinked(true); };
  const pick = (set) => (v) => { set(v); setLinked(true); };

  // Open a shared link: restore the selection from ax_* and bring the explorer into view.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    if ([...q.keys()].some((k) => k.startsWith("ax_"))) {
      const h = hwList.includes(q.get("ax_hw")) ? q.get("ax_hw") : hwList[0];
      const k = ckptsFor(h).find((x) => ckptSlug(x) === q.get("ax_ckpt")) || ckptsFor(h)[0];
      const options = cellsFor(h, k);
      const ci = (options.find(([, i]) => cellSlugs[i] === q.get("ax_cfg")) || options[0])[1];
      const c = data.cells[ci];
      const want = q.get("ax_c") || "";
      let p = c.points.findIndex((x) => x.concs.join("-") === want);
      if (p < 0) {
        const n = parseInt(want, 10);
        const dist = c.points.map((x) => (Number.isNaN(n) ? 0 : Math.min(...x.concs.map((v) => Math.abs(v - n)))));
        p = dist.indexOf(Math.min(...dist));
      }
      setHw(h); setCkpt(k); setCellIdx(ci); setPointIdx(p);
      setRouter(Object.keys(c.routers).includes(q.get("ax_router")) ? q.get("ax_router") : c.submitted);
      setKvChoice(kvSelectable(c, c.points[p], q.get("ax_kv")) ? q.get("ax_kv") : null);
      setTab(q.get("ax_tab"));
      setLinked(true);
      // After the Deployment panel's own hash scroll, if any.
      setTimeout(() => {
        const el = document.querySelector(".sg-agentx");
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 700);
    }
    setUrlRead(true);
  }, []);

  const cell = data.cells[cellIdx];
  const pi = Math.min(pointIdx, cell.points.length - 1);
  const point = pointInfo(cell, cell.points[pi]);
  const kv = kvChoice && kvSelectable(cell, point, kvChoice) ? kvChoice : point.kv;
  const routerData = cell.routers[router];
  const fileIds = ((cell.points[pi] || {}).files || {})[router] || routerData.files;
  const blocks = blocksFor(cellIdx, pi, router, kv);
  const status = router === cell.submitted && kv === point.kv ? point.status : "derived";
  const workerCount = blocks.filter((b) => b.kind === "worker").reduce((n, b) => n + (b.workers || 1), 0);
  const blockText = blocks.map(formatBlock);
  const sidecars = blocks.some((b) => b.kind === "dynamo-sidecar");
  const blockTitle = (b) => (b.kind === "worker" ? ROLE_TITLE[b.role]
    : b.kind === "dynamo-sidecar" ? `${ROLE_TITLE[b.role]} — Dynamo sidecar`
    : b.kind === "mooncake-store" && b.placement === "infra" ? "Mooncake store (own node)"
    : KIND_TITLE[b.kind] || b.kind);
  const allText = blocks.map((b, i) => `# ${blockTitle(b)}\n${blockText[i]}`).join("\n\n");
  const usedPlaceholders = [...new Set((allText + JSON.stringify(fileIds.map((f) => data.files[f]))).match(/\$[A-Z][A-Z0-9_]*/g) || [])]
    .map((p) => p.slice(1))
    .filter((p) => placeholderText(p));
  const exportText = usedPlaceholders.map((p) => `export ${p}=<${placeholderText(p)}>`).join("\n");
  const copyAllText = (exportText ? `# Set per node before running the commands below\n${exportText}\n\n` : "") + allText;

  const shortTitle = (b) => {
    const base = b.kind === "worker" ? { agg: "Worker", prefill: "Prefill", decode: "Decode" }[b.role]
      : b.kind === "dynamo-sidecar" ? { agg: "Sidecar", prefill: "Prefill sidecar", decode: "Decode sidecar" }[b.role]
      : b.kind === "mooncake-store" && b.placement === "infra" ? "Store node"
      : { etcd: "etcd", nats: "NATS", "mooncake-master": "Mooncake master", "mooncake-store": "Mooncake store", "dynamo-frontend": "Frontend", "sgl-router": "Router", nginx: "nginx (optional)" }[b.kind] || b.kind;
    const n = b.kind === "worker" || b.kind === "dynamo-sidecar" ? b.workers : b.count;
    return n > 1 ? `${base} ×${n}` : base;
  };
  // Config files sit in the tab of the process that reads them (nats.conf under NATS, ...).
  const fileList = fileIds.map((fid) => data.files[fid]);
  const looseFiles = fileList.filter((f) => !blockText.some((t) => t.includes(f.name)));
  const tabs = [
    ...(usedPlaceholders.length ? [{ id: "exports", label: "Env Vars" }] : []),
    ...blocks.map((b, i) => ({ id: `block:${b.kind}:${b.role || b.placement || ""}`, label: shortTitle(b), block: b, text: blockText[i], files: fileList.filter((f) => blockText[i].includes(f.name)) })),
    ...looseFiles.map((f) => ({ id: `file:${f.name}`, label: f.name, file: f })),
  ];
  tabs.forEach((t) => { t.slug = tabSlug(t); });
  // Separate store commands can share a placement but use different NUMA bindings.
  const tabTotals = {};
  const tabSeen = {};
  tabs.forEach((t) => { tabTotals[t.slug] = (tabTotals[t.slug] || 0) + 1; });
  tabs.forEach((t) => {
    if (tabTotals[t.slug] > 1) {
      const n = tabSeen[t.slug] = (tabSeen[t.slug] || 0) + 1;
      t.id += `:${n}`;
      t.slug += `-${n}`;
      t.label += ` ${n}`;
    }
  });
  const single = blocks.length === 1 && !looseFiles.length; // one process: no tab bar
  const active = (!single && tabs.find((t) => t.slug === tab)) || tabs[0];
  const activeTab = active.id;

  const query = new URLSearchParams([
    ["ax_hw", hw], ["ax_ckpt", ckptSlug(ckpt)], ["ax_cfg", cellSlugs[cellIdx]], ["ax_c", point.concs.join("-")],
    ["ax_kv", kv], ["ax_router", router],
  ].concat(single ? [] : [["ax_tab", active.slug]])).toString();
  // Keep the address bar in sync (replaceState: no reload, no history entry; the hash is kept).
  useEffect(() => {
    if (!urlRead || !linked) return;
    const others = [...new URLSearchParams(window.location.search)].filter(([k]) => !k.startsWith("ax_"));
    const search = new URLSearchParams(others.concat([...new URLSearchParams(query)])).toString();
    if (window.location.search !== `?${search}`) {
      window.history.replaceState(window.history.state, "", `${window.location.pathname}?${search}${window.location.hash}`);
    }
  }, [urlRead, linked, query]);
  const tabText = (t) => (t.block ? t.text : t.file ? t.file.content : exportText);
  const KV_LABEL = { none: "No KV offload", hicache: "HiCache (host DRAM)", mooncake: "Mooncake store (external linker)" };

  // Clipboard API first; it only exists on HTTPS / localhost, so fall back to a hidden textarea +
  // execCommand("copy") (plain-HTTP previews, older browsers). Report what actually happened.
  const copy = (text, id) => {
    const show = (state) => { setCopied(state); setTimeout(() => setCopied(null), 1500); };
    const fallback = () => {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-1000px";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      show(ok ? id : `failed:${id}`);
    };
    if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(() => show(id), fallback);
    else fallback();
  };
  const copyLabel = (id, label) => (copied === id ? "Copied" : copied === `failed:${id}` ? "Copy failed" : label);

  // ==== 5. Styles ====
  const accent = isDark ? "#E85D4D" : "#D45D44";
  const border = isDark ? "#374151" : "#e5e7eb";
  const muted = isDark ? "#9ca3af" : "#6b7280";
  const mono = "'Menlo', 'Monaco', 'Courier New', monospace";
  const S = {
    wrap: { maxWidth: "900px", margin: "0 auto", display: "flex", flexDirection: "column", gap: "4px" },
    card: { padding: "6px 10px", border: `1px solid ${border}`, borderLeft: `3px solid ${accent}`, borderRadius: "4px", display: "flex", alignItems: "flex-start", gap: "10px", background: isDark ? "#1f2937" : "#fff" },
    title: { fontSize: "12px", fontWeight: 600, minWidth: "108px", flexShrink: 0, paddingTop: "4px", color: isDark ? "#e5e7eb" : "inherit" },
    chips: { display: "flex", flexWrap: "wrap", gap: "4px", flex: 1 },
    chip: (on) => ({
      padding: "3px 9px", border: `1px solid ${on ? "#D45D44" : isDark ? "#9ca3af" : "#d1d5db"}`, borderRadius: "3px", cursor: "pointer",
      fontSize: "12px", fontWeight: 500, background: on ? "#D45D44" : isDark ? "#374151" : "#fff", color: on ? "#fff" : isDark ? "#e5e7eb" : "inherit",
      textAlign: "left", lineHeight: 1.3,
    }),
    sub: { display: "block", fontSize: "10px", opacity: 0.75, fontWeight: 400 },
    badge: (kind) => {
      const c = { verified: ["#065f46", "#d1fae5"], "verified-pr": ["#065f46", "#d1fae5"], "in-progress": ["#92400e", "#fef3c7"], derived: ["#374151", "#e5e7eb"] }[kind];
      return { display: "inline-block", padding: "2px 8px", borderRadius: "10px", fontSize: "12px", fontWeight: 600, color: c[0], background: c[1] };
    },
    meta: { fontSize: "12px", color: isDark ? "#9ca3af" : "#4b5563", lineHeight: 1.6 },
    // Command window (modeled on the vLLM recipes' launch-step panel).
    window: { border: `1px solid ${border}`, borderRadius: "12px", overflow: "hidden", background: isDark ? "#111827" : "#f6f7f9", marginTop: "4px" },
    winHead: { flex: 1, paddingTop: "4px", fontFamily: mono, fontSize: "11px", lineHeight: 1.5, color: muted },
    winBar: { display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "10px", padding: "10px 14px 0" },
    seg: { display: "flex", flexWrap: "wrap", gap: "2px", margin: "8px 14px 0", padding: "2px", borderRadius: "7px", background: isDark ? "rgba(255,255,255,0.06)" : "rgba(15,23,42,0.05)" },
    segTab: (on) => ({
      padding: "4px 10px", fontSize: "12px", fontWeight: on ? 600 : 500, border: "none", borderRadius: "5px", cursor: "pointer", whiteSpace: "nowrap",
      background: on ? (isDark ? "#374151" : "#fff") : "transparent", boxShadow: on ? "0 1px 2px rgba(15,23,42,0.12)" : "none",
      color: on ? (isDark ? "#f9fafb" : "#111827") : muted,
    }),
    segNum: { fontFamily: mono, opacity: 0.45, marginRight: "4px" },
    winActions: { display: "flex", gap: "6px", flexShrink: 0 },
    winButton: { fontSize: "12px", fontWeight: 500, padding: "4px 10px", border: "none", borderRadius: "6px", cursor: "pointer", background: isDark ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.07)", color: isDark ? "#e5e7eb" : "#374151" },
    comment: { padding: "10px 14px 0", fontFamily: mono, fontSize: "11px", lineHeight: 1.5, color: muted },
    secHead: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", margin: "4px 14px 0", padding: "8px 0 0", borderTop: `1px dashed ${border}`, fontFamily: mono, fontSize: "11px", color: muted },
    secHeadFirst: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", margin: "0 14px", padding: "10px 0 0", fontFamily: mono, fontSize: "11px", color: muted },
    miniButton: { fontSize: "11px", padding: "1px 8px", border: "none", borderRadius: "5px", cursor: "pointer", background: isDark ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.07)", color: isDark ? "#e5e7eb" : "#374151" },
    pre: { padding: "8px 14px 12px", margin: 0, background: "transparent", fontFamily: mono, fontSize: "12px", lineHeight: 1.5, whiteSpace: "pre", overflowX: "auto", color: isDark ? "#e5e7eb" : "#1f2937" },
    list: { margin: "4px 0", paddingLeft: "18px", listStyleType: "disc", fontSize: "12px", lineHeight: 1.55, color: isDark ? "#d1d5db" : "#374151" },
    code: { fontFamily: "'Menlo', 'Monaco', 'Courier New', monospace", fontSize: "11px", padding: "0 4px", borderRadius: "3px", background: isDark ? "#374151" : "#f3f4f6", color: isDark ? "#e5e7eb" : "#1f2937" },
    a: { color: accent, textDecoration: "underline" },
  };

  // Pages whose launches were not measured in InferenceX name their source in data.source.text.
  const T = (data.hardwareText || {})[hw] || data.source.text || {};
  const statusText = {
    verified: T.verified || "✓ Verified in SemiAnalysis InferenceX AgentX",
    "verified-pr": `✓ Verified in SemiAnalysis InferenceX AgentX (PR #${point.pr}, pending merge)`,
    "in-progress": `◐ In progress in SemiAnalysis InferenceX AgentX (PR #${point.pr})`,
    derived: T.derived || "Derived — not run in SemiAnalysis InferenceX AgentX",
  }[status];
  const routerLabel = { sglang: "SGLang", dynamo: "Dynamo + SGLang" };
  const concLabel = (p) => `c${p.concs.join(" / c")}`;
  const link = (href, text) => (href ? <a style={S.a} href={href} target="_blank" rel="noopener noreferrer">{text}</a> : null);

  // ==== 6. Render ====
  return (
    <div style={S.wrap} className="not-prose sg-agentx">
      <div style={S.card}>
        <span style={S.title} className="sg-agentx-row sg-agentx-row-hw">Hardware</span>
        <div style={S.chips}>
          {data.hardware.map((h) => (
            <button key={h.id} style={S.chip(hw === h.id)} onClick={() => pickHw(h.id)}>{h.label}</button>
          ))}
        </div>
      </div>
      <div style={S.card}>
        <span style={S.title} className="sg-agentx-row sg-agentx-row-ckpt">Checkpoint</span>
        <div style={S.chips}>
          {ckptsFor(hw).map((k) => (
            <button key={k} style={S.chip(ckpt === k)} onClick={() => pickCkpt(k)}>{k}</button>
          ))}
        </div>
      </div>
      <div style={S.card}>
        <span style={S.title} className="sg-agentx-row sg-agentx-row-cell">Deployment</span>
        <div style={{ ...S.chips, flexDirection: "column", flexWrap: "nowrap" }}>
          {cellsFor(hw, ckpt).map(([c, i]) => (
            <button key={c.id} value={c.id} style={S.chip(cellIdx === i)} onClick={() => pickCell(i)}>
              {c.label}
              <span style={S.sub}>{c.detail} · {c.gpus} GPU{c.gpus === 1 ? "" : "s"} · c{c.points.flatMap((p) => p.concs).join(", ")}</span>
            </button>
          ))}
          <span style={{ ...S.sub, paddingTop: "2px" }}>Ordered from low latency (top) to high throughput (bottom).</span>
        </div>
      </div>
      <div style={S.card}>
        <span style={S.title} className="sg-agentx-row sg-agentx-row-conc">Concurrency</span>
        <div style={S.chips}>
          {cell.points.map((p, i) => (
            <button key={i} value={p.concs.join(",")} style={S.chip(pointIdx === i)} onClick={() => pick(setPointIdx)(i)}>{concLabel(p)}</button>
          ))}
        </div>
      </div>
      <div style={S.card}>
        <span style={S.title} className="sg-agentx-row sg-agentx-row-kv">KV offload</span>
        <div style={S.chips}>
          {["none", "hicache", "mooncake"].map((t) => {
            const ok = kvSelectable(cell, point, t);
            return (
              <button key={t} value={t} disabled={!ok} title={ok ? "" : cell.kv.unavailable[t]}
                style={{ ...S.chip(kv === t), ...(ok ? {} : { opacity: 0.4, cursor: "not-allowed" }) }}
                onClick={() => ok && pick(setKvChoice)(t)}>
                {KV_LABEL[t]}{t === point.kv ? " ✓" : ""}
                <span style={S.sub}>{t === point.kv ? "as measured" : ok ? "derived" : "not available"}</span>
              </button>
            );
          })}
        </div>
      </div>
      <div style={S.card}>
        <span style={S.title} className="sg-agentx-row sg-agentx-row-router">Router</span>
        <div style={S.chips}>
          {Object.keys(cell.routers).sort().map((r) => (
            <button key={r} value={r} style={S.chip(router === r)} onClick={() => pick(setRouter)(r)}>
              {routerLabel[r]}{r === cell.submitted ? " ✓" : ""}
              <span style={S.sub}>{r === cell.submitted ? T.submitted || "as submitted to SA" : "derived"}</span>
            </button>
          ))}
        </div>
      </div>

      <div style={{ ...S.card, flexDirection: "column", gap: "4px" }}>
        <div><span style={S.badge(status)}>{statusText}</span></div>
        <div style={S.meta}>
          {status !== "derived" && <>
            {link(point.runUrl, "SA sweep run")}{point.runUrl && " · "}
            {point.prUrl && <>{link(point.prUrl, `InferenceX PR #${point.pr}`)} · </>}
            {point.jobUrl && <>{link(point.jobUrl, "job log")} · </>}
            {point.date && <>{T.dateLabel || "dashboard date"} {point.date} · </>}
          </>}
          config <code style={S.code}>{cell.configKey}</code>
          {point.recipeUrl && <> · {link(point.recipeUrl, "recipe")}{point.override ? <> (<code style={S.code}>{point.override}</code>)</> : null}</>}
          {" "}· image <code style={S.code}>{cell.image}</code>
        </div>
        {cell.imageStatus === "pruned" && (
          <div style={S.meta}>⚠️ This nightly tag has since been removed from Docker Hub. It was built from SGLang commit {cell.imageCommit ? link(`https://github.com/sgl-project/sglang/commit/${cell.imageCommit}`, cell.imageCommit) : "(unknown)"}; use an image or source build at or after that commit.</div>
        )}
        {cell.imageStatus === "digest-only" && (
          <div style={S.meta}>The tag has been removed from Docker Hub; pull the image by its digest (the <code style={S.code}>@sha256:...</code> part).</div>
        )}
        {status === "derived" && (
          <ul style={S.list}>
            <li>Derived from the verified launch ({routerLabel[cell.submitted]}, {KV_LABEL[point.kv].toLowerCase()}); {T.notRun || "SemiAnalysis did not run this combination"}.</li>
            {router !== cell.submitted && (
              <li>Router: re-rendered with {router === "dynamo" ? "srt-slurm's Dynamo frontend" : "sgl-router"}. Engine flags are unchanged; only the launcher, routing and router-specific flags differ.</li>
            )}
            {kv !== point.kv && kv === "none" && <li>KV offload: removed; only the GPU KV cache is used.</li>}
            {kv !== point.kv && kv === "hicache" && (
              <li>KV offload: HiCache settings from the verified <code style={S.code}>{cell.kv.hicache.donor}</code> launch{cell.kv.hicache.donorRef === "main" ? " on InferenceX main" : ""} ({cell.kv.hicache.donorHardware.toUpperCase()}), applied to the workers that hold the prefix cache ({blocks.some((b) => b.role === "prefill") ? "prefill" : "aggregated"}).</li>
            )}
            {kv !== point.kv && kv === "mooncake" && (
              <li>KV offload: Mooncake external-linker flags, store-client environment and <code style={S.code}>mooncake_master</code> from the verified <code style={S.code}>{data.kvMooncake.donor}</code> launch ({data.kvMooncake.donorHardware.toUpperCase()}). Its optional standalone Mooncake stores are not included.</li>
            )}
          </ul>
        )}
        <ul style={S.list}>
          {cell.disclosures.includes("synthetic-acceptance") && point.goldenAL && (
            T.acceptance ? <li>{T.acceptance.replace("{al}", point.goldenAL)}</li> :
            <li>{point.status === "in-progress" ? "The pending submission specifies" : "SemiAnalysis measured this point with"} a synthetic speculative-decoding acceptance length of {point.goldenAL} (InferenceX golden AL via <code style={S.code}>SGLANG_SIMULATE_ACC_LEN</code>), which is not part of these commands. Real speed depends on your workload's acceptance.</li>
          )}
          {cell.disclosures.includes("chat-template") && (
            <li>The SA run passed InferenceX's thinking-only chat template (<code style={S.code}>deepseek_v4_thinking.jinja</code>, which drops tool definitions). These commands keep SGLang's built-in DeepSeek-V4 encoding, which supports tool calling.</li>
          )}
          {notesFor(blocks).map((n) => noteText(S)[n] && <li key={n}>{noteText(S)[n]}</li>)}
          {routerData.install.map((cmd) => (
            <li key={cmd}>{cmd.startsWith("#") ? <>Dynamo: {cmd.replace(/^# /, "")}</> : router === cell.submitted ? <>Dynamo install used by SA: <code style={S.code}>{cmd}</code></> : <>This image does not bundle <code style={S.code}>ai-dynamo</code>. Install the release built for its SGLang version first: <code style={S.code}>{cmd}</code></>}</li>
          ))}
          {router === "dynamo" && !routerData.install.length && <li>Dynamo: the <code style={S.code}>ai-dynamo</code> release bundled in the image.</li>}
          {cell.setup.map((s, i) => (
            <li key={i}>{s.command ? <>Before launch, on every worker node: <code style={S.code}>{s.command}</code> — {s.reason}</> : <>{s.url ? <a href={s.url}><code style={S.code}>{s.script}</code></a> : <code style={S.code}>{s.script}</code>}: {s.reason}</>}</li>
          ))}
        </ul>
      </div>

      <div style={S.window} className="sg-agentx-window">
        <div style={S.winBar}>
          <span style={S.winHead}>
            {data.hardware.find((h) => h.id === hw).label} · {cell.label} · {concLabel(point)} · {KV_LABEL[kv]} · {routerLabel[router]}
          </span>
          <div style={S.winActions}>
            <button style={S.winButton} onClick={() => copy(single ? blockText[0] : tabText(tabs.find((t) => t.id === activeTab)), "tab")}>{copyLabel("tab", "⧉ Copy")}</button>
            <button style={S.winButton} onClick={() => copy(copyAllText, "all")}>{copyLabel("all", "⧉ Copy all")}</button>
            <button style={S.winButton} className="sg-agentx-link" title="Copy a link that opens this page with this selection"
              onClick={() => { setLinked(true); copy(`${window.location.origin}${window.location.pathname}?${query}`, "link"); }}>
              {copyLabel("link", "🔗 Copy link")}
            </button>
          </div>
        </div>
        {!single && (
          <div role="tablist" aria-label="Processes" style={S.seg} className="sg-agentx-tabs">
            {tabs.map((t, i) => (
              <button key={t.id} value={t.id} role="tab" aria-selected={activeTab === t.id} style={S.segTab(activeTab === t.id)} onClick={() => pick(setTab)(t.slug)}>
                <span style={S.segNum}>{i + 1}·</span>{t.label}
              </button>
            ))}
          </div>
        )}
        {(single ? tabs.filter((t) => t.block) : tabs).map((t) => {
          const visible = single || activeTab === t.id;
          const section = (label, text, className, id, first) => (
            <>
              <div style={first ? S.secHeadFirst : S.secHead}>
                <span>{label}</span>
                <button style={S.miniButton} onClick={() => copy(text, id)}>{copyLabel(id, "⧉ Copy")}</button>
              </div>
              <pre style={S.pre} className={className}>{text}</pre>
            </>
          );
          let body;
          if (t.block) {
            const envFirst = single && exportText;
            const split = envFirst || t.files.length > 0;
            body = (
              <>
                <div style={S.comment}># {blockTitle(t.block)}{t.block.count > 1 ? ` ×${t.block.count}` : ""}<br /># {where(t.block, router, workerCount, sidecars)}</div>
                {envFirst && section("Env Vars — set first", exportText, "sg-agentx-exports", "exports", true)}
                {split ? section("Command", t.text, "sg-agentx-block", `${t.id}:cmd`, !envFirst) : <pre style={S.pre} className="sg-agentx-block">{t.text}</pre>}
                {t.files.map((f) => <div key={f.name}>{section(f.name, f.content, "sg-agentx-file", `${t.id}:${f.name}`, false)}</div>)}
              </>
            );
          } else if (t.file) {
            body = (
              <>
                <div style={S.comment}># {t.file.name}</div>
                <pre style={S.pre} className="sg-agentx-file">{t.file.content}</pre>
              </>
            );
          } else {
            body = (
              <>
                <div style={S.comment}># Env Vars — set these on every node before running the commands in the other tabs.</div>
                <pre style={S.pre} className="sg-agentx-exports">{exportText}</pre>
              </>
            );
          }
          return (
            <div key={`${cellIdx}-${pi}-${router}-${kv}-${t.id}`} style={{ display: visible ? "block" : "none" }} className="sg-agentx-panel">
              {body}
            </div>
          );
        })}
      </div>
    </div>
  );
};
