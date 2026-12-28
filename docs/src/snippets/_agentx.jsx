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
    return <div style={{padding: 12, color: "#b91c1c"}}>AgentX: missing <code>data</code> prop</div>;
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
    const backends = new Set(blocks.flatMap((b) => (b.kind === "worker" ? (b.args || []) : [])
      .filter((a) => a[0] === "--hicache-storage-backend" && a.length > 1).map((a) => a[1])));
    const sourceUsesStore = source === "mooncake" || backends.has("mooncake");
    // Processes of the measured HiCache L3 backend (Mooncake store, NIXL DRAM L3 pools) go with its tier.
    const drop = new Set([...(sourceUsesStore ? ["mooncake-master", "mooncake-store"] : []), ...(backends.has("nixl_dram") ? ["nixl-dram-l3"] : [])]);
    const out = [];
    for (const b0 of blocks) {
      if (drop.has(b0.kind)) continue;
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
    etcd: "etcd (Dynamo control plane)",
    nats: "NATS (Dynamo KV-event plane)",
    "mooncake-master": "Mooncake master",
    "mooncake-store": "Mooncake store",
    "nixl-dram-l3": "NIXL DRAM L3 pool",
    "dynamo-frontend": "Dynamo frontend (OpenAI API)",
    "sgl-router": "SGLang router (OpenAI API)",
    nginx: "nginx (optional frontend load balancer)",
  };
  const where = (b, router, workerCount, sidecars) => {
    if (b.kind === "worker") {
      const n = b.nodes_per_worker || 1;
      const parts = [];
      if (b.workers > 1) parts.push(`Start ${b.workers} ${b.role} workers${n > 1 ? `, each spanning ${n} nodes` : b.gpu_pinning ? " across the shared nodes" : ", one per node"}.`);
      if (n > 1) parts.push(`Run on every node of a worker with NODE_RANK=0..${n - 1}. ${ROLE_HEAD[b.role]} is that worker's first node.`);
      if (b.local_ranks) parts.push(`Workers share nodes: set LOCAL_WORKER_RANK per worker (${b.local_ranks.map((r, i) => `worker ${i}: ${r}`).join(", ")}), and the first lines pick its GPUs and ports.`);
      else if (b.gpu_pinning) parts.push(`Workers share nodes: pin GPUs per worker with CUDA_VISIBLE_DEVICES = ${b.gpu_pinning.map((w, i) => `worker ${i}: ${w.filter(Boolean).join(" / ") || "all"}`).join(", ")}.`);
      if (router === "sglang" && workerCount === 1 && b.role === "agg" && n === 1) parts.push("Serves the OpenAI API on port 30000.");
      if (router === "dynamo") parts.push(sidecars
        ? "Each worker is plain SGLang with its native gRPC server, and its Dynamo sidecar (next tab) registers it with Dynamo. Start the workers after etcd/NATS."
        : "Workers register with Dynamo through etcd. Start them after etcd/NATS.");
      return parts.join(" ") || `Run on the ${b.role} node.`;
    }
    if (b.kind === "dynamo-sidecar") {
      const n = b.workers || 1;
      const nodes = b.nodes_per_worker || 1;
      const parts = [nodes > 1
        ? `Run one on every node of each ${b.role} worker${n > 1 ? ` (${n} workers × ${nodes} nodes)` : ` (${nodes} nodes)`}, next to that node's process: each waits for its node's gRPC port, then registers that node's ranks with Dynamo through etcd and serves their requests.`
        : `Run one per ${b.role} worker${n > 1 ? ` (${n})` : ""}, on the worker's first node, next to it: it waits for the worker's gRPC port, then registers the worker with Dynamo through etcd and serves its requests.`];
      if (b.local_ranks) parts.push(`Set LOCAL_WORKER_RANK to its worker's (${b.local_ranks.map((r, i) => `worker ${i}: ${r}`).join(", ")}).`);
      return parts.join(" ");
    }
    if (b.kind === "etcd") return "Start once, before everything else, on $ETCD_IP.";
    if (b.kind === "nats") return (b.cmd || "").includes("nats.conf")
      ? "Start once on $NATS_IP, with nats.conf (below) in the working directory."
      : "Start once on $NATS_IP (JetStream on, storing its state in /tmp/nats).";
    if (b.kind === "mooncake-master") return "Start once on $MOONCAKE_MASTER_IP before the workers.";
    if (b.kind === "mooncake-store") {
      const ports = b.ports || [];
      const per = ports.length > 1 ? `, one instance per port (${ports.join(", ")}, change --port)` : "";
      // srt-slurm's store-infra instances (InfX #4695) run on a node with no worker, adding its DRAM to the store.
      return b.placement === "infra"
        ? `Start on ${b.count_nodes || 1} separate node(s) that run no worker${per}. They add that node's host memory to the store.`
        : `Start on each of the ${b.count_nodes || 1} ${b.placement === "prefill" ? "prefill" : "decode"} node(s)${per}.`;
    }
    if (b.kind === "nixl-dram-l3") {
      // One pool per NUMA node of each decode node (InfX #5799); exceptions name the node that differs.
      const numa = (b.placement || "").replace(/^numa/, "");
      return [`Start one on each ${b.on || "decode"} node, bound to NUMA node ${numa}, before the workers (${b.count_nodes || 1} in all).`,
        ...(b.exceptions || []).map((e) => (e.skip ? `Not on ${e.where}.` : `On ${e.where}, use ${e.args.map((a) => a.join(" ")).join(" ")}.`)),
        "It serves that NUMA node's host memory to the workers' HiCache L3 tier over NVLink."].join(" ");
    }
    if (b.kind === "dynamo-frontend") return (b.count > 1 ? `SA ran ${b.count} frontends on separate nodes behind nginx (previous tab, port 8180 each, nginx on 8000). One frontend on port 8000 also works.` : "Start once. Clients connect to port 8000.") + " It finds the workers through etcd, so it can start before them.";
    if (b.kind === "nginx") return "Optional scale-out in front of the frontends (next tab): hashes each session onto one frontend and listens on port 8000, with nginx.conf (below) in the working directory.";
    if (b.kind === "sgl-router") return "Start once after the workers. Clients connect to port 8000.";
    return "";
  };
  const noteText = (S) => ({
    "rename-mamba-strategy": <>Flags are mirrored from the submission image: <code style={S.code}>--mamba-scheduler-strategy</code> is the older spelling of <code style={S.code}>--mamba-radix-cache-strategy</code> (<a style={S.a} href="https://github.com/sgl-project/sglang/pull/28151">#28151</a>). Current SGLang accepts only the new name.</>,
    "rename-megakernel": <>Flags are mirrored from the submission image: <code style={S.code}>--enable-nvidia-megakernel</code> is renamed <code style={S.code}>--enable-megakernel</code> in the latest nightly images (<a style={S.a} href="https://github.com/sgl-project/sglang/pull/53202">#53202</a>), which accept only the new name.</>,
    "rename-custom-mem-pool": <>Environment variables are mirrored from the submission image: <code style={S.code}>SGLANG_MOONCAKE_CUSTOM_MEM_POOL</code> is renamed <code style={S.code}>SGLANG_CUSTOM_MEM_POOL</code> in the latest nightly images (<a style={S.a} href="https://github.com/sgl-project/sglang/pull/38024">#38024</a>), which still accept the old name as deprecated.</>,
    "hicache-size": <><code style={S.code}>--hicache-size</code> is host DRAM per rank in GB, sized to SemiAnalysis's nodes. Scale it to your host memory.</>,
    efa: <><code style={S.code}>MOONCAKE_PROTOCOL=efa</code> reflects SemiAnalysis's AWS-EFA B300 cluster. Use <code style={S.code}>rdma</code> on InfiniBand.</>,
    "nixl-libfabric": <><code style={S.code}>SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC</code> reflects SemiAnalysis's AWS-EFA B300 cluster. On InfiniBand, leave it unset to use NIXL's default UCX backend.</>,
    "ib-devices": <>Set <code style={S.code}>IB_DEVICES</code> to your node's RDMA NICs (comma-separated, e.g. <code style={S.code}>mlx5_0,mlx5_1</code>).</>,
    "mooncake-segment": <><code style={S.code}>MOONCAKE_GLOBAL_SEGMENT_SIZE</code> is the host DRAM each worker process contributes to the Mooncake store. Size it to your host memory.</>,
    "nixl-dram-registry": <>The NIXL DRAM L3 pools register in <code style={S.code}>/path/to/shared/nixl-dram-registry</code> (<code style={S.code}>--registry-dir</code>), and the workers find them there (<code style={S.code}>nixl_dram_registry_dir</code>): create it on a filesystem every node sees. <code style={S.code}>nixl_dram_expected_services</code> in the workers' config is the number of pools the deployment starts.</>,
    "engram-group-store": <><code style={S.code}>group_store</code> in <code style={S.code}>--engram-config</code> must be an empty directory that every worker of the Engram group can see (a shared filesystem across nodes), new for each deployment. SemiAnalysis used a fresh directory under its job log mount. Replace <code style={S.code}>/path/to/shared/engram-group-store</code>.</>,
    "sgl-router": <>The router command here is the recorded router flags translated to <code style={S.code}>sgl-router</code>, as the AgentX test harness launches it. Its <code style={S.code}>cache_aware</code> policy learns prefixes only from the workers' KV events, so the workers that hold the cache add <code style={S.code}>--kv-events-config</code> and <code style={S.code}>--load-publish-endpoint auto</code>.</>,
  });
  const notesFor = (blocks) => {
    const names = new Set(blocks.flatMap((b) => (b.args || []).map((a) => a[0])));
    const env = Object.assign({}, ...blocks.map((b) => b.env || {}));
    const text = JSON.stringify(blocks);
    return [
      names.has("--mamba-scheduler-strategy") && "rename-mamba-strategy",
      names.has("--enable-nvidia-megakernel") && "rename-megakernel",
      env.SGLANG_MOONCAKE_CUSTOM_MEM_POOL !== undefined && "rename-custom-mem-pool",
      names.has("--hicache-size") && "hicache-size",
      env.MOONCAKE_PROTOCOL === "efa" && "efa",
      env.SGLANG_DISAGGREGATION_NIXL_BACKEND === "LIBFABRIC" && "nixl-libfabric",
      env.MOONCAKE_GLOBAL_SEGMENT_SIZE !== undefined && "mooncake-segment",
      text.includes("$IB_DEVICES") && "ib-devices",
      blocks.some((b) => b.kind === "sgl-router") && "sgl-router",
      text.includes("/path/to/shared/engram-group-store") && "engram-group-store",
      text.includes("/path/to/shared/nixl-dram-registry") && "nixl-dram-registry",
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
  // Hardware ids are lower-case page ids ("gb300", "vr_nvl72"); show the page's label when it has one.
  const hwName = (h) => (data.hardware.find((x) => x.id === h) || {}).label || h.toUpperCase();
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
    : t.block.kind === "nixl-dram-l3" ? `nixl-dram-l3-${t.block.placement}`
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
  const copyTimerRef = useRef(null);
  const tabsRef = useRef(null);
  const [tabFade, setTabFade] = useState({ left: false, right: false });
  const [urlRead, setUrlRead] = useState(false);
  const [linked, setLinked] = useState(false); // write ax_* to the URL only once the reader uses the explorer
  const scrollBehavior = () =>
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ? "instant"
      : "smooth";
  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);

  const resetCell = (ci) => { setCellIdx(ci); setPointIdx(0); setRouter(data.cells[ci].submitted); setKvChoice(null); };
  const pickHw = (h) => {
    if (h === hw) return;
    const k = ckptsFor(h)[0];
    setHw(h); setCkpt(k); resetCell(cellsFor(h, k)[0][1]); setLinked(true);
  };
  const pickCkpt = (k) => {
    if (k === ckpt) return;
    setCkpt(k); resetCell(cellsFor(hw, k)[0][1]); setLinked(true);
  };
  const pickCell = (ci) => {
    if (ci === cellIdx) return;
    resetCell(ci); setLinked(true);
  };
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
      const linkedKv = q.get("ax_kv");
      setKvChoice(linkedKv !== pointInfo(c, c.points[p]).kv && kvSelectable(c, c.points[p], linkedKv) ? linkedKv : null);
      setTab(q.get("ax_tab"));
      setLinked(true);
      // After the Deployment panel's own hash scroll, if any.
      setTimeout(() => {
        const el = document.querySelector(".sg-agentx");
        if (el) el.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
      }, 700);
    }
    setUrlRead(true);
  }, []);

  const cell = data.cells[cellIdx];
  const pi = Math.min(pointIdx, cell.points.length - 1);
  const point = pointInfo(cell, cell.points[pi]);
  const kv = kvChoice && kvSelectable(cell, point, kvChoice) ? kvChoice : point.kv;
  const routerData = cell.routers[router];
  const blocks = blocksFor(cellIdx, pi, router, kv);
  const blockText = blocks.map(formatBlock);
  // A derived KV tier can drop the process that names a file (the standalone stores' JSON configs,
  // InfX #5721): show only the files a shown command still names.
  const fileIds = (((cell.points[pi] || {}).files || {})[router] || routerData.files)
    .filter((fid) => kv === point.kv || blockText.some((t) => t.includes(data.files[fid].name)));
  const status = router === cell.submitted && kv === point.kv ? point.status : "derived";
  const workerCount = blocks.filter((b) => b.kind === "worker").reduce((n, b) => n + (b.workers || 1), 0);
  const sidecars = blocks.some((b) => b.kind === "dynamo-sidecar");
  const blockTitle = (b) => (b.kind === "worker" ? ROLE_TITLE[b.role]
    : b.kind === "dynamo-sidecar" ? `${ROLE_TITLE[b.role]} (Dynamo sidecar)`
    : b.kind === "mooncake-store" && b.placement === "infra" ? "Mooncake store (own node)"
    : b.kind === "nixl-dram-l3" ? `NIXL DRAM L3 pool (NUMA ${(b.placement || "").replace(/^numa/, "")})`
    : KIND_TITLE[b.kind] || b.kind);
  const fileList = fileIds.map((fid) => data.files[fid]);
  const looseFiles = fileList.filter((f) => !blockText.some((t) => t.includes(f.name)));
  const allParts = blocks.map((b, i) => {
    const countSuffix = b.count > 1 ? " ×" + b.count : ""
    const heading = "# " + blockTitle(b) + countSuffix + "\n# " + where(b, router, workerCount, sidecars)
    const attached = fileList.filter((f) => blockText[i].includes(f.name))
      .map((f) => "# " + f.name + "\n" + f.content)
      .join("\n\n")
    return attached ? heading + "\n" + blockText[i] + "\n\n" + attached : heading + "\n" + blockText[i]
  })
  for (const f of looseFiles) allParts.push("# " + f.name + "\n" + f.content)
  const allText = allParts.join("\n\n")
  const usedPlaceholders = [...new Set((allText + JSON.stringify(fileIds.map((f) => data.files[f]))).match(/\$[A-Z][A-Z0-9_]*/g) || [])]
    .map((p) => p.slice(1))
    .filter((p) => placeholderText(p));
  const exportText = usedPlaceholders.map((p) => `export ${p}=<${placeholderText(p)}>`).join("\n");
  const copyAllText = (exportText ? `# Set per node before running the commands below\n${exportText}\n\n` : "") + allText;

  const shortTitle = (b) => {
    const base = b.kind === "worker" ? { agg: "Worker", prefill: "Prefill", decode: "Decode" }[b.role]
      : b.kind === "dynamo-sidecar" ? { agg: "Sidecar", prefill: "Prefill sidecar", decode: "Decode sidecar" }[b.role]
      : b.kind === "mooncake-store" && b.placement === "infra" ? "Store node"
      : b.kind === "nixl-dram-l3" ? `L3 pool NUMA ${(b.placement || "").replace(/^numa/, "")}`
      : { etcd: "etcd", nats: "NATS", "mooncake-master": "Mooncake master", "mooncake-store": "Mooncake store", "dynamo-frontend": "Frontend", "sgl-router": "Router", nginx: "nginx (optional)" }[b.kind] || b.kind;
    const n = b.kind === "worker" || b.kind === "dynamo-sidecar" ? b.workers : b.count;
    return n > 1 ? `${base} ×${n}` : base;
  };
  // Config files sit in the tab of the process that reads them (nats.conf under NATS, ...).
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

  useEffect(() => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    setCopied(null);
  }, [hw, ckpt, cellIdx, pi, router, kv, activeTab]);

  useEffect(() => {
    const el = tabsRef.current;
    if (!el || single) {
      setTabFade({ left: false, right: false });
      return undefined;
    }
    const update = () => {
      const left = el.scrollLeft > 4;
      const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 4;
      setTabFade((prev) => (prev.left === left && prev.right === right ? prev : { left, right }));
    };
    update();
    el.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      el.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, [single, tabs.length, cellIdx, router, kv]);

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
    const show = (state) => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      setCopied(state);
      copyTimerRef.current = setTimeout(() => setCopied(null), 1500);
    };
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

  // ==== 5. Styles ====
  const accent = "#D45D44";
  const border = isDark ? "#323232" : "#e5e5e5";
  const ctrlBorder = isDark ? "#3f3f3f" : "#d4d4d4";
  const muted = isDark ? "#a1a1a1" : "#6b6b6b";
  const ink = isDark ? "#ededed" : "#171717";
  const mono = "'Menlo', 'Monaco', 'Courier New', monospace";
  const cleanAgentxText = (text) => (typeof text === "string" ? text.replace(/\s*\u00b7\s*/g, ", ") : text);
  const renderAgentxIcon = (kind) => {
    const props = { width: 14, height: 14, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", strokeWidth: kind === "check" ? 1.3 : 1.15, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": "true", style: { flexShrink: 0, display: "block" } };
    if (kind === "check") return <svg {...props}><path d="M2.75 8.65 6.15 12.05 13.25 3.95" /></svg>;
    if (kind === "warning") return <svg {...props}><path d="M6.75 3.6a1.42 1.42 0 0 1 2.5 0l4.2 7.65a1.42 1.42 0 0 1-1.25 2.15H3.8a1.42 1.42 0 0 1-1.25-2.15l4.2-7.65Z" /><path d="M8 6.55v2.75" /><circle cx="8" cy="11.3" r="0.68" fill="currentColor" stroke="none" /></svg>;
    if (kind === "copy") return <svg {...props}><rect x="2.75" y="5.5" width="7.75" height="7.75" rx="1.85" /><path d="M5.5 5.5V4.6a1.85 1.85 0 0 1 1.85-1.85h4.05a1.85 1.85 0 0 1 1.85 1.85v4.05a1.85 1.85 0 0 1-1.85 1.85h-.9" /></svg>;
    if (kind === "copyAll") return <svg {...props}><rect x="2.75" y="5.5" width="7.75" height="7.75" rx="1.85" /><path d="M5.5 5.5V4.6a1.85 1.85 0 0 1 1.85-1.85h4.05a1.85 1.85 0 0 1 1.85 1.85v4.05a1.85 1.85 0 0 1-1.85 1.85h-.9" /><path d="M5.08 8.33h3.1" /><path d="M5.08 10.43h3.1" /></svg>;
    return <svg {...props}><path d="M4.92 6.62 3.42 8.13A3.15 3.15 0 1 0 7.87 12.58L9.38 11.08" /><path d="M11.08 9.38 12.58 7.87A3.15 3.15 0 1 0 8.13 3.42L6.62 4.92" /><path d="M6.13 9.87 9.87 6.13" /></svg>;
  };
  const S = {
    wrap: { maxWidth: "900px", margin: "0 auto", display: "flex", flexDirection: "column", gap: "6px" },
    card: {
      padding: "8px 12px", border: `1px solid ${border}`,
      borderRadius: "8px", display: "flex", alignItems: "flex-start", gap: "12px",
      background: isDark ? "#242424" : "#ffffff",
    },
    title: { display: "flex", alignItems: "center", minHeight: "28px", fontSize: "12px", fontWeight: 600, lineHeight: 1.25, minWidth: "108px", flexShrink: 0, color: ink },
    chips: { display: "flex", flexWrap: "wrap", gap: "6px", flex: 1, minWidth: 0 },
    chip: (on, singleOpt) => (singleOpt ? {
      display: "inline-flex", alignItems: "center", gap: "6px", minHeight: "28px", padding: "5px 10px",
      border: `1px solid ${ctrlBorder}`, borderRadius: "6px", cursor: "default",
      fontSize: "12px", fontWeight: 500, background: isDark ? "#181818" : "#fafafa", color: ink,
      textAlign: "left", lineHeight: 1,
    } : {
      display: "inline-flex", flexDirection: "column", alignItems: "flex-start", justifyContent: "center", gap: "2px",
      minHeight: "28px", padding: "5px 10px", boxSizing: "border-box", borderWidth: "1px", borderStyle: "solid", borderRadius: "6px",
      cursor: "pointer", fontSize: "12px", fontWeight: 500,
      ...(on ? { background: "#C54E36", borderColor: "#C54E36", color: "#ffffff" } : {}),
      textAlign: "left", lineHeight: 1.25,
    }),
    deployChip: (on) => ({
      display: "flex", flexDirection: "column", alignItems: "flex-start", gap: "2px",
      width: "100%", padding: "5px 11px", borderWidth: "1px", borderStyle: "solid",
      borderRadius: "6px", cursor: "pointer", fontSize: "12px", fontWeight: 500,
      ...(on ? { background: "#C54E36", borderColor: "#C54E36", color: "#ffffff" } : {}),
      textAlign: "left", lineHeight: 1.35,
    }),
    chipLabel: { display: "inline-flex", alignItems: "center", gap: "5px", lineHeight: 1.25 },
    staticDot: { width: "6px", height: "6px", borderRadius: "999px", background: accent, flexShrink: 0 },
    sub: (on, disabled) => ({
      display: "block", fontSize: "11px", fontWeight: 400, lineHeight: 1.35,
      color: on ? "#ffffff" : disabled ? (isDark ? "#9e9e9e" : "#666666") : muted,
    }),
    badge: (kind) => {
      const palette = {
        verified: isDark ? { fg: "#6ee7b7", bg: "rgba(16, 185, 129, 0.14)", bd: "rgba(16, 185, 129, 0.28)", dot: "#10b981" }
          : { fg: "#065f46", bg: "#ecfdf5", bd: "#a7f3d0", dot: "#10b981" },
        "verified-pr": isDark ? { fg: "#6ee7b7", bg: "rgba(16, 185, 129, 0.14)", bd: "rgba(16, 185, 129, 0.28)", dot: "#10b981" }
          : { fg: "#065f46", bg: "#ecfdf5", bd: "#a7f3d0", dot: "#10b981" },
        "in-progress": isDark ? { fg: "#fcd34d", bg: "rgba(245, 158, 11, 0.14)", bd: "rgba(245, 158, 11, 0.28)", dot: "#f59e0b" }
          : { fg: "#92400e", bg: "#fffbeb", bd: "#fde68a", dot: "#f59e0b" },
        derived: isDark ? { fg: "#d4d4d8", bg: "rgba(255, 255, 255, 0.06)", bd: ctrlBorder, dot: "#a1a1a1" }
          : { fg: "#52525b", bg: "#f4f4f5", bd: "#d4d4d8", dot: "#71717a" },
      }[kind];
      return {
        display: "inline-flex", alignItems: "flex-start", gap: "7px", padding: "4px 9px",
        borderRadius: "6px", fontSize: "12px", fontWeight: 600, lineHeight: 1.35,
        color: palette.fg, background: palette.bg, border: `1px solid ${palette.bd}`,
        dot: palette.dot,
      };
    },
    meta: { fontSize: "12px", color: muted, lineHeight: 1.75, overflowWrap: "anywhere" },
    window: {
      border: `1px solid ${border}`,
      borderRadius: "8px", overflow: "hidden", background: isDark ? "#181818" : "#fafafa",
    },
    winBar: {
      display: "flex", alignItems: "flex-start", justifyContent: "space-between",
      flexWrap: "wrap", gap: "8px 12px", padding: "9px 12px",
      background: isDark ? "#242424" : "#ffffff", borderBottom: `1px solid ${border}`,
    },
    winTokens: { display: "flex", flexWrap: "wrap", alignItems: "center", gap: "5px", flex: "1 1 0%", minWidth: 0 },
    winToken: {
      display: "inline-flex", alignItems: "center", minHeight: "26px", padding: "3px 7px", borderRadius: "5px",
      fontSize: "11px", fontWeight: 500, fontFamily: mono, lineHeight: 1, boxSizing: "border-box",
      background: isDark ? "#181818" : "#f4f4f5", border: `1px solid ${border}`, color: ink,
    },
    seg: {
      display: "flex", flexWrap: "wrap", alignItems: "center", gap: "4px", padding: "8px 12px",
      background: isDark ? "#1f1f21" : "#f4f4f5", borderBottom: `1px solid ${border}`,
    },
    segTab: (on) => ({
      display: "inline-flex", alignItems: "center", gap: "6px",
      minHeight: "28px", padding: "5px 10px", fontSize: "12px", fontWeight: on ? 600 : 500, lineHeight: 1,
      borderWidth: "1px", borderStyle: "solid", borderColor: on ? "#C54E36" : "transparent",
      borderRadius: "6px", cursor: "pointer",
      whiteSpace: "nowrap", flexShrink: 0, boxSizing: "border-box",
      ...(on ? { background: "#C54E36", color: "#ffffff" } : {}),
    }),
    segNum: (on) => ({
      display: "inline-flex", alignItems: "center", justifyContent: "center",
      width: "18px", height: "18px", padding: 0, boxSizing: "border-box",
      borderRadius: "4px", flexShrink: 0,
      fontSize: "11px", fontWeight: 700, lineHeight: "18px",
      background: on ? "rgba(0, 0, 0, 0.22)" : isDark ? "rgba(255, 255, 255, 0.08)" : "rgba(0, 0, 0, 0.07)",
      color: on ? "#ffffff" : isDark ? muted : "#525252",
    }),
    winActions: { display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px", flexShrink: 0 },
    winButton: {
      display: "inline-flex", alignItems: "center", justifyContent: "center", gap: "5px",
      minHeight: "26px", fontSize: "12px", fontWeight: 500, lineHeight: 1, padding: "4px 9px",
      borderWidth: "1px", borderStyle: "solid", borderRadius: "6px", cursor: "pointer", boxSizing: "border-box",
      whiteSpace: "nowrap",
    },
    copyStack: { display: "inline-grid", alignItems: "center", justifyItems: "center" },
    copyLayer: { gridArea: "1 / 1", display: "inline-flex", alignItems: "center", gap: "5px" },
    comment: { padding: "10px 14px 2px", fontFamily: mono, fontSize: "11px", lineHeight: 1.55, color: muted },
    secHead: {
      display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px",
      margin: "4px 14px 0", padding: "8px 0 0", borderTop: `1px dashed ${border}`,
      fontFamily: mono, fontSize: "11px", color: muted,
    },
    secHeadFirst: {
      display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px",
      margin: "0 14px", padding: "10px 0 0", fontFamily: mono, fontSize: "11px", color: muted,
    },
    miniButton: {
      display: "inline-flex", alignItems: "center", justifyContent: "center", gap: "4px",
      minHeight: "22px", fontSize: "11px", fontWeight: 500, lineHeight: 1, padding: "2px 8px",
      borderWidth: "1px", borderStyle: "solid", borderRadius: "5px", cursor: "pointer",
    },
    pre: {
      padding: "8px 14px 12px", margin: 0, background: "transparent",
      fontFamily: mono, fontSize: "12px", lineHeight: 1.55, whiteSpace: "pre",
      overflowX: "auto", color: ink,
    },
    list: { margin: "4px 0 0", paddingLeft: "18px", listStyleType: "disc", fontSize: "12px", lineHeight: 1.7, color: isDark ? "#d4d4d8" : "#3f3f46" },
    code: {
      fontFamily: mono, fontSize: "11px", padding: "1px 5px", borderRadius: "4px",
      background: isDark ? "rgba(255, 255, 255, 0.11)" : "rgba(0, 0, 0, 0.06)",
      color: isDark ? "#f4f4f5" : "#171717",
      boxDecorationBreak: "clone", WebkitBoxDecorationBreak: "clone",
      overflowWrap: "anywhere",
    },
    a: { color: isDark ? "#f08a73" : "#c2410c", textDecoration: "underline", textUnderlineOffset: "0.34em", textDecorationThickness: "1px", textDecorationSkipInk: "none" },
  };

  const T = (data.hardwareText || {})[hw] || data.source.text || {};
  const statusText = {
    verified: T.verified || "Verified in SemiAnalysis InferenceX AgentX",
    "verified-pr": `Verified in SemiAnalysis InferenceX AgentX (PR #${point.pr}, pending merge)`,
    "in-progress": `In progress in SemiAnalysis InferenceX AgentX (PR #${point.pr})`,
    derived: T.derived || "Derived, not run in SemiAnalysis InferenceX AgentX",
  }[status];
  const badgeStyle = S.badge(status);
  const { dot: badgeDot, ...badgeCss } = badgeStyle;
  const routerLabel = { sglang: "SGLang", dynamo: "Dynamo + SGLang" };
  const concLabel = (p) => `c${p.concs.join(" / c")}`;
  const link = (href, text) => (href ? <a style={S.a} href={href} target="_blank" rel="noopener noreferrer">{text}</a> : null);
  const ckptOptions = ckptsFor(hw);
  const singleHw = data.hardware.length === 1;
  const singleCkpt = ckptOptions.length === 1;
  const singleConc = cell.points.length === 1;
  const renderCopyStack = (id, iconKind, idleLabel, gap = "5px") => {
    const isCopied = copied === id;
    const isFailed = copied === `failed:${id}`;
    return (
      <span style={S.copyStack}>
        <span style={{ ...S.copyLayer, gap, visibility: !isCopied && !isFailed ? "visible" : "hidden" }} aria-hidden={isCopied || isFailed || undefined}>
          {renderAgentxIcon(iconKind)}
          <span>{idleLabel}</span>
        </span>
        <span style={{ ...S.copyLayer, gap, visibility: isCopied ? "visible" : "hidden" }} aria-hidden={!isCopied || undefined}>
          {renderAgentxIcon("check")}
          <span>Copied</span>
        </span>
        <span style={{ ...S.copyLayer, gap, visibility: isFailed ? "visible" : "hidden" }} aria-hidden={!isFailed || undefined}>
          {renderAgentxIcon("warning")}
          <span>Failed</span>
        </span>
      </span>
    );
  };

  // ==== 6. Render ====
  return (
    <div style={S.wrap} className="not-prose sg-command-visualizer sg-agentx">
      <div style={S.card} className="sg-agentx-card">
        <span style={S.title} className="sg-agentx-row sg-agentx-row-hw">Hardware</span>
        <div style={S.chips}>
          {data.hardware.map((h) => (singleHw ? (
            <span key={h.id} style={S.chip(true, true)}>
              <span style={S.staticDot} aria-hidden="true" />
              <span>{h.label}</span>
            </span>
          ) : (
            <button
              key={h.id}
              type="button"
              className="sg-command-visualizer-choice"
              aria-pressed={hw === h.id}
              style={S.chip(hw === h.id, false)}
              onClick={() => pickHw(h.id)}
            >
              <span>{h.label}</span>
            </button>
          )))}
        </div>
      </div>
      <div style={S.card} className="sg-agentx-card">
        <span style={S.title} className="sg-agentx-row sg-agentx-row-ckpt">Checkpoint</span>
        <div style={S.chips}>
          {ckptOptions.map((k) => (singleCkpt ? (
            <span key={k} style={S.chip(true, true)}>
              <span style={S.staticDot} aria-hidden="true" />
              <span>{k}</span>
            </span>
          ) : (
            <button
              key={k}
              type="button"
              className="sg-command-visualizer-choice"
              aria-pressed={ckpt === k}
              style={S.chip(ckpt === k, false)}
              onClick={() => pickCkpt(k)}
            >
              <span>{k}</span>
            </button>
          )))}
        </div>
      </div>
      <div style={S.card} className="sg-agentx-card">
        <span style={S.title} className="sg-agentx-row sg-agentx-row-cell">Deployment</span>
        <div style={{ ...S.chips, flexDirection: "column", flexWrap: "nowrap" }}>
          {cellsFor(hw, ckpt).map(([c, i]) => {
            const on = cellIdx === i;
            return (
              <button
                key={c.id}
                type="button"
                className="sg-command-visualizer-choice"
                aria-pressed={on}
                value={c.id}
                style={S.deployChip(on)}
                onClick={() => pickCell(i)}
              >
                <span>{cleanAgentxText(c.label)}</span>
                <span style={S.sub(on)}>{cleanAgentxText(c.detail)}, {c.gpus} GPU{c.gpus === 1 ? "" : "s"}, c{c.points.flatMap((p) => p.concs).join(", ")}</span>
              </button>
            );
          })}
          <span style={{ ...S.sub(false), paddingTop: "2px" }}>Ordered from low latency (top) to high throughput (bottom).</span>
        </div>
      </div>
      <div style={S.card} className="sg-agentx-card">
        <span style={S.title} className="sg-agentx-row sg-agentx-row-conc">Concurrency</span>
        <div style={S.chips}>
          {cell.points.map((p, i) => (singleConc ? (
            <span key={i} style={S.chip(true, true)}>
              <span style={S.staticDot} aria-hidden="true" />
              <span>{concLabel(p)}</span>
            </span>
          ) : (
            <button
              key={i}
              type="button"
              className="sg-command-visualizer-choice"
              aria-pressed={pointIdx === i}
              value={p.concs.join(",")}
              style={S.chip(pointIdx === i, false)}
              onClick={() => pick(setPointIdx)(i)}
            >
              <span>{concLabel(p)}</span>
            </button>
          )))}
        </div>
      </div>
      <div style={S.card} className="sg-agentx-card">
        <span style={{ ...S.title, minHeight: "44px" }} className="sg-agentx-row sg-agentx-row-kv">KV offload</span>
        <div style={S.chips}>
          {["none", "hicache", "mooncake"].map((t) => {
            const ok = kvSelectable(cell, point, t);
            const on = kv === t;
            return (
              <button
                key={t}
                type="button"
                className="sg-command-visualizer-choice"
                aria-pressed={on}
                value={t}
                disabled={!ok}
                title={ok ? "" : cell.kv.unavailable[t]}
                style={{ ...S.chip(on, false), ...(ok ? {} : { opacity: isDark ? 0.68 : 0.72, cursor: "not-allowed" }) }}
                onClick={() => ok && pick(setKvChoice)(t)}
              >
                <span style={S.chipLabel}>
                  <span>{KV_LABEL[t]}</span>
                </span>
                <span style={S.sub(on, !ok)}>{t === point.kv ? "as measured" : ok ? "derived" : "not available"}</span>
              </button>
            );
          })}
        </div>
      </div>
      <div style={S.card} className="sg-agentx-card">
        <span style={{ ...S.title, minHeight: "44px" }} className="sg-agentx-row sg-agentx-row-router">Router</span>
        <div style={S.chips}>
          {Object.keys(cell.routers).sort().map((r) => {
            const on = router === r;
            return (
              <button
                key={r}
                type="button"
                className="sg-command-visualizer-choice"
                aria-pressed={on}
                value={r}
                style={S.chip(on, false)}
                onClick={() => pick(setRouter)(r)}
              >
                <span style={S.chipLabel}>
                  <span>{routerLabel[r]}</span>
                </span>
                <span style={S.sub(on)}>{r === cell.submitted ? T.submitted || "as submitted to SA" : "derived"}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div style={{ ...S.card, flexDirection: "column", gap: "6px" }} className="sg-agentx-card">
        <div>
          <span style={badgeCss}>
            <span style={{ width: "6px", height: "6px", marginTop: "0.42em", borderRadius: "999px", background: badgeDot, flexShrink: 0 }} aria-hidden="true" />
            <span>{statusText}</span>
          </span>
        </div>
        <div style={S.meta}>
          {status !== "derived" && <>
            {link(point.runUrl, "SA sweep run")}{point.runUrl && " / "}
            {point.prUrl && <>{link(point.prUrl, `InferenceX PR #${point.pr}`)} / </>}
            {point.jobUrl && <>{link(point.jobUrl, "job log")} / </>}
            {point.date && <>{T.dateLabel || "dashboard date"} {point.date} / </>}
          </>}
          config <code style={S.code}>{cell.configKey}</code>
          {point.recipeUrl && <> / {link(point.recipeUrl, "recipe")}{point.override ? <> (<code style={S.code}>{point.override}</code>)</> : null}</>}
          {" "}/ image <code style={S.code}>{cell.image}</code>
        </div>
        {cell.imageStatus === "pruned" && (
          <div style={S.meta}>Notice: this nightly tag has since been removed from Docker Hub. It was built from SGLang commit {cell.imageCommit ? link(`https://github.com/sgl-project/sglang/commit/${cell.imageCommit}`, cell.imageCommit) : "(unknown)"}. Use an image or source build at or after that commit.</div>
        )}
        {cell.imageStatus === "digest-only" && (
          <div style={S.meta}>The tag has been removed from Docker Hub. Pull the image by its digest (the <code style={S.code}>@sha256:...</code> part).</div>
        )}
        {status === "derived" && (
          <ul style={S.list}>
            <li>Derived from the verified launch ({routerLabel[cell.submitted]}, {KV_LABEL[point.kv]}). {T.notRun || "SemiAnalysis did not run this combination"}.</li>
            {router !== cell.submitted && (
              <li>Router: re-rendered with {router === "dynamo" ? "srt-slurm's Dynamo frontend" : "sgl-router"}. Engine flags are unchanged, and only the launcher, routing, and router-specific flags differ.</li>
            )}
            {kv !== point.kv && kv === "none" && <li>KV offload: removed, so only the GPU KV cache is used.</li>}
            {kv !== point.kv && kv === "hicache" && (
              <li>KV offload: HiCache settings from the verified <code style={S.code}>{cell.kv.hicache.donor}</code> launch{cell.kv.hicache.donorRef === "main" ? " on InferenceX main" : ""} ({hwName(cell.kv.hicache.donorHardware)}), applied to the workers that hold the prefix cache ({blocks.some((b) => b.role === "prefill") ? "prefill" : "aggregated"}).</li>
            )}
            {kv !== point.kv && kv === "mooncake" && (
              <li>KV offload: Mooncake external-linker flags, store-client environment and <code style={S.code}>mooncake_master</code> from the verified <code style={S.code}>{data.kvMooncake.donor}</code> launch ({hwName(data.kvMooncake.donorHardware)}). Its optional standalone Mooncake stores are not included.</li>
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
            <li key={i}>{s.command ? <>Before launch, on every worker node: <code style={S.code}>{s.command}</code> ({s.reason})</> : <>{s.url ? <a href={s.url}><code style={S.code}>{s.script}</code></a> : <code style={S.code}>{s.script}</code>}: {s.reason}</>}</li>
          ))}
        </ul>
      </div>

      <div style={S.window} className="sg-agentx-window">
        <div style={S.winBar} className="sg-agentx-win-bar">
          <div style={S.winTokens} className="sg-agentx-win-tokens">
            {[
              data.hardware.find((h) => h.id === hw).label,
              cleanAgentxText(cell.label),
              concLabel(point),
              KV_LABEL[kv],
              routerLabel[router],
            ].map((tok, i) => (
              <span key={i} style={S.winToken}>{tok}</span>
            ))}
          </div>
          <div style={S.winActions} className="sg-agentx-win-actions">
            <button
              type="button"
              className="sg-command-action-btn"
              data-copied={copied === "tab" ? "true" : undefined}
              data-copy-failed={copied === "failed:tab" ? "true" : undefined}
              style={S.winButton}
              onClick={() => copy(single ? blockText[0] : tabText(tabs.find((t) => t.id === activeTab)), "tab")}
            >
              {renderCopyStack("tab", "copy", "Copy")}
            </button>
            <button
              type="button"
              className="sg-command-action-btn"
              data-copied={copied === "all" ? "true" : undefined}
              data-copy-failed={copied === "failed:all" ? "true" : undefined}
              style={S.winButton}
              onClick={() => copy(copyAllText, "all")}
            >
              {renderCopyStack("all", "copyAll", "Copy all")}
            </button>
            <button
              type="button"
              className="sg-command-action-btn sg-agentx-link"
              data-copied={copied === "link" ? "true" : undefined}
              data-copy-failed={copied === "failed:link" ? "true" : undefined}
              style={S.winButton}
              title="Copy a link that opens this page with this selection"
              onClick={() => { setLinked(true); copy(`${window.location.origin}${window.location.pathname}?${query}`, "link"); }}
            >
              {renderCopyStack("link", "link", "Copy link")}
            </button>
          </div>
        </div>
        {!single && (
          <div
            ref={tabsRef}
            role="tablist"
            aria-label="Processes"
            style={S.seg}
            className="sg-agentx-tabs"
            data-fade-left={tabFade.left ? "true" : undefined}
            data-fade-right={tabFade.right ? "true" : undefined}
          >
            {tabs.map((t, i) => {
              const tabDomId = `sg-agentx-tab-${t.slug}`;
              const panelDomId = `sg-agentx-panel-${t.slug}`;
              const isSelected = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  id={tabDomId}
                  type="button"
                  className="sg-command-visualizer-tab"
                  value={t.id}
                  role="tab"
                  tabIndex={isSelected ? 0 : -1}
                  aria-selected={isSelected}
                  aria-controls={panelDomId}
                  style={S.segTab(isSelected)}
                  onClick={(e) => {
                    pick(setTab)(t.slug);
                    if (typeof e.currentTarget.scrollIntoView === "function") {
                      e.currentTarget.scrollIntoView({ behavior: scrollBehavior(), inline: "nearest", block: "nearest" });
                    }
                  }}
                  onKeyDown={(e) => {
                    if (tabs.length < 2) return;
                    let nextIdx = -1;
                    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
                      nextIdx = (i + 1) % tabs.length;
                    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
                      nextIdx = (i - 1 + tabs.length) % tabs.length;
                    } else if (e.key === "Home") {
                      nextIdx = 0;
                    } else if (e.key === "End") {
                      nextIdx = tabs.length - 1;
                    }
                    if (nextIdx === -1) return;
                    e.preventDefault();
                    const nextTab = tabs[nextIdx];
                    pick(setTab)(nextTab.slug);
                    const nextEl = tabsRef.current && tabsRef.current.querySelectorAll('[role="tab"]')[nextIdx];
                    if (nextEl) {
                      nextEl.focus();
                      if (typeof nextEl.scrollIntoView === "function") {
                        nextEl.scrollIntoView({ behavior: scrollBehavior(), inline: "nearest", block: "nearest" });
                      }
                    }
                  }}
                >
                  <span style={S.segNum(isSelected)}>
                    <span style={{ display: "block", lineHeight: "16px", fontWeight: 700 }}>{i + 1}</span>
                  </span>
                  <span>{t.label}</span>
                </button>
              );
            })}
          </div>
        )}
        {(single ? tabs.filter((t) => t.block) : tabs).map((t) => {
          const visible = single || activeTab === t.id;
          const section = (label, text, className, id, first) => (
            <>
              <div style={first ? S.secHeadFirst : S.secHead}>
                <span>{label}</span>
                <button
                  type="button"
                  className="sg-command-action-btn"
                  data-copied={copied === id ? "true" : undefined}
                  data-copy-failed={copied === `failed:${id}` ? "true" : undefined}
                  style={S.miniButton}
                  onClick={() => copy(text, id)}
                >
                  {renderCopyStack(id, "copy", "Copy", "4px")}
                </button>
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
                {envFirst && section("Env Vars: set first", exportText, "sg-agentx-exports", "exports", true)}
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
                <div style={S.comment}># Env Vars: set these on every node before running the commands in the other tabs.</div>
                <pre style={S.pre} className="sg-agentx-exports">{exportText}</pre>
              </>
            );
          }
          return (
            <div
              key={`${cellIdx}-${pi}-${router}-${kv}-${t.id}`}
              id={!single ? `sg-agentx-panel-${t.slug}` : undefined}
              role={!single ? "tabpanel" : undefined}
              aria-labelledby={!single ? `sg-agentx-tab-${t.slug}` : undefined}
              style={{ display: visible ? "block" : "none" }}
              className="sg-agentx-panel"
            >
              {body}
            </div>
          );
        })}
      </div>
    </div>
  );
};
