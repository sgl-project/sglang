//! PD KV bootstrap registry — rust port of Python `CommonKVBootstrapServer` (shared by all
//! transfer backends): prefill ranks PUT `/route`, decode ranks GET routes and the `-1`-sentinel
//! topology, the PD router tracks per-room dp ranks; the wire format is Python-owned parity.
//! Mounted on the prefill api listener (bootstrap port = api port) before `init_disaggregation`.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{post, put};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use crate::utils::environ;
use crate::utils::response::json_error;
use crate::utils::serialize::{parse_int, parse_int_opt, parse_int_vec};

/// Python default: `SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL`.
const ENTRY_CLEANUP_INTERVAL_ENV: &str = "SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL";
const ENTRY_CLEANUP_INTERVAL_DEFAULT_SECS: u64 = 120;
const ROOM_SHARD_COUNT: usize = 64;

/// Python's (`PrefillRankInfo`).
#[derive(Clone, Serialize)]
struct PrefillRankInfo {
    rank_ip: String,
    rank_port: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    watermark_policy: Option<String>,
}

/// Python's (`PrefillServerInfo`).
#[derive(Serialize)]
struct PrefillServerInfo {
    attn_tp_size: i64,
    attn_cp_size: i64,
    dp_size: i64,
    pp_size: i64,
    page_size: Option<i64>,
    kv_cache_dtype: Option<String>,
    /// Omitted, as a server that predates version negotiation answers, when
    /// the prefill ranks did not register them.
    #[serde(skip_serializing_if = "Option::is_none")]
    transfer_backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    header_vers: Option<Vec<u16>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transport_vers: Option<Vec<[u16; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_layout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dsv41_spec_layout: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_kv_layout: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_ring_layout: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    watermark_policy: Option<String>,
    /// The PD state entries every pipeline stage registers alike; omitted
    /// when there are none, as a server that predates them answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    state_wire: Option<serde_json::Value>,
    /// Each stage's state entries, by stage, when the stages differ.
    #[serde(skip_serializing_if = "Option::is_none")]
    state_wires: Option<Vec<Option<serde_json::Value>>>,
    /// Non-checksum metadata row sizes registered by prefill. Older peers may omit them.
    #[serde(skip_serializing_if = "Option::is_none")]
    aux_item_lens: Option<Vec<i64>>,
    follow_bootstrap_room: bool,
    enable_dsa_cache_layer_split: bool,
    stores_to_linker: bool,
    prefill_http_port: Option<i64>,
    decode_allocation_policy: String,
}

struct RoomEntry {
    dp_rank: i64,
    registered_at: Instant,
}

/// Mirror of the Python server's mutable state, split by write pattern.
#[derive(Default)]
struct Registry {
    /// Copy-on-write topology.
    topology: ArcSwap<Topology>,
    /// Per shard locking map.
    rooms: RoomShards,
}

/// Room→dp-rank entries, sharded `room % `[`ROOM_SHARD_COUNT`].
struct RoomShards([Mutex<HashMap<i64, RoomEntry>>; ROOM_SHARD_COUNT]);

// Manual: `Default` is only derivable for arrays up to 32 elements.
impl Default for RoomShards {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Mutex::new(HashMap::new())))
    }
}

impl RoomShards {
    fn shard(&self, room: i64) -> &Mutex<HashMap<i64, RoomEntry>> {
        &self.0[(room as u64 % ROOM_SHARD_COUNT as u64) as usize]
    }

    fn insert(&self, room: i64, entry: RoomEntry) {
        self.shard(room).lock().unwrap().insert(room, entry);
    }

    fn dp_rank(&self, room: i64) -> Option<i64> {
        self.shard(room)
            .lock()
            .unwrap()
            .get(&room)
            .map(|entry| entry.dp_rank)
    }

    /// Drop entries older than `ttl`, one shard at a time.
    fn sweep(&self, ttl: Duration) {
        for shard in &self.0 {
            shard
                .lock()
                .unwrap()
                .retain(|_, entry| entry.registered_at.elapsed() <= ttl);
        }
    }
}

/// The registration topology.
#[derive(Clone, Default)]
struct Topology {
    attn_tp_size: Option<i64>,
    attn_cp_size: Option<i64>,
    dp_size: Option<i64>,
    pp_size: Option<i64>,
    page_size: Option<i64>,
    kv_cache_dtype: Option<String>,
    transfer_backend: Option<String>,
    /// Header layout versions (`Header Ver`) the ranks speak.
    header_vers: Option<Vec<u16>>,
    /// Inclusive `[min, max]` `Transport Ver` under each `header_vers` entry.
    transport_vers: Option<Vec<[u16; 2]>>,
    kv_layout: Option<String>,
    dsv41_spec_layout: Option<serde_json::Value>,
    spec_kv_layout: Option<serde_json::Value>,
    spec_ring_layout: Option<serde_json::Value>,
    watermark_policy: Option<String>,
    /// Each pipeline stage's PD state entries (`state_wire`), as its ranks
    /// registered them; every rank of a stage registers the same ones.
    state_wire_by_stage: BTreeMap<i64, Option<serde_json::Value>>,
    aux_item_lens: Option<Vec<i64>>,
    follow_bootstrap_room: Option<bool>,
    enable_dsa_cache_layer_split: Option<bool>,
    stores_to_linker: Option<bool>,
    prefill_http_port: Option<i64>,
    decode_allocation_policy: Option<String>,
    /// Keyed `(dp_group, attn_cp_rank, attn_tp_rank, pp_rank)` — the flat form
    /// of Python's nested `prefill_port_table` dicts.
    prefill_ranks: HashMap<(i64, i64, i64, i64), PrefillRankInfo>,
    registered_count: i64,
}

impl Topology {
    /// `dp * cp * tp * pp` once every size is known (saturating: absurd sizes
    /// stay "never ready" instead of overflowing).
    fn expected(&self) -> Option<i64> {
        Some(
            self.dp_size?
                .saturating_mul(self.attn_cp_size?)
                .saturating_mul(self.attn_tp_size?)
                .saturating_mul(self.pp_size?),
        )
    }

    fn is_ready(&self) -> bool {
        self.expected()
            .is_some_and(|expected| self.registered_count >= expected)
    }

    /// The state entries every pipeline stage registers alike, if so (Python
    /// `_state_wire`).
    fn state_wire(&self) -> Option<serde_json::Value> {
        let mut wires = self.state_wire_by_stage.values();
        let first = wires.next()?;
        if wires.all(|wire| wire == first) {
            first.clone()
        } else {
            None
        }
    }

    /// Each stage's state entries, by stage, when the stages differ; None when
    /// no stage registers any (Python `_state_wires`).
    fn state_wires(&self) -> Option<Vec<Option<serde_json::Value>>> {
        let any = self
            .state_wire_by_stage
            .values()
            .any(|wire| wire.as_ref().is_some_and(truthy));
        if !any || self.state_wire().is_some() {
            return None;
        }
        let last = *self.state_wire_by_stage.keys().next_back()?;
        Some(
            (0..=last)
                .map(|stage| self.state_wire_by_stage.get(&stage).cloned().flatten())
                .collect(),
        )
    }
}

/// Python truthiness of a JSON value: null, false, zero and empty strings,
/// lists and objects are false.
fn truthy(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64() != Some(0.0),
        serde_json::Value::String(s) => !s.is_empty(),
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(o) => !o.is_empty(),
    }
}

/// PUT /route payload (`CommonKVManager.register_to_bootstrap`).
#[derive(Deserialize)]
struct Route {
    attn_tp_size: i64,
    attn_tp_rank: i64,
    attn_cp_size: i64,
    attn_cp_rank: i64,
    attn_dp_size: i64,
    attn_dp_rank: i64,
    pp_size: i64,
    pp_rank: i64,
    system_dp_size: i64,
    system_dp_rank: i64,
    rank_ip: String,
    #[serde(deserialize_with = "parse_int")]
    rank_port: i64,
    #[serde(deserialize_with = "parse_int")]
    page_size: i64,
    #[serde(default)]
    kv_cache_dtype: Option<String>,
    #[serde(default)]
    transfer_backend: Option<String>,
    #[serde(default)]
    header_vers: Option<Vec<u16>>,
    #[serde(default)]
    transport_vers: Option<Vec<[u16; 2]>>,
    #[serde(default)]
    kv_layout: Option<String>,
    #[serde(default)]
    dsv41_spec_layout: Option<serde_json::Value>,
    #[serde(default)]
    spec_kv_layout: Option<serde_json::Value>,
    #[serde(default)]
    spec_ring_layout: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "parse_int_opt")]
    prefill_http_port: Option<i64>,
    #[serde(default)]
    load_balance_method: Option<String>,
    #[serde(default)]
    enable_dsa_cache_layer_split: Option<bool>,
    #[serde(default)]
    stores_to_linker: Option<bool>,
    watermark_policy: Option<String>,
    /// The rank's PD state entries (Python `state_wire(kv_args)`); absent from
    /// a rank that registers none.
    #[serde(default)]
    state_wire: Option<serde_json::Value>,
    #[serde(default)]
    aux_item_lens: Option<Vec<i64>>,
    #[serde(default)]
    decode_allocation_policy: Option<String>,
}

async fn route_put(State(state): State<Arc<Registry>>, Json(body): Json<Route>) -> Response {
    // `system_dp_size == 1` → attention-dp topology; else system-dp topology.
    let dp_size = if body.system_dp_size == 1 {
        body.attn_dp_size
    } else {
        body.system_dp_size
    };
    let dp_group = if body.system_dp_size == 1 {
        body.attn_dp_rank
    } else {
        body.system_dp_rank
    };

    // Copy-on-write update. `rcu` may re-run the closure under write
    // contention, so it only reads `body` and clones what it stores.
    let mut wire_mismatch = false;
    let mut layout_mismatch = false;
    let mut spec_mismatch = false;
    let mut ring_mismatch = false;
    let mut watermark_mismatch = false;
    let mut state_wire_mismatch = false;
    let mut aux_item_lens_mismatch = false;
    let mut policy_mismatch = false;
    state.topology.rcu(|current| {
        let mut topo = (**current).clone();
        let policy = body.decode_allocation_policy.as_deref().unwrap_or("early");
        wire_mismatch = topo.registered_count > 0
            && (topo.transfer_backend != body.transfer_backend
                || topo.header_vers != body.header_vers
                || topo.transport_vers != body.transport_vers);
        layout_mismatch =
            topo.registered_count > 0 && topo.dsv41_spec_layout != body.dsv41_spec_layout;
        spec_mismatch = topo.spec_kv_layout.is_some()
            && body.spec_kv_layout.is_some()
            && topo.spec_kv_layout != body.spec_kv_layout;
        ring_mismatch = topo.spec_ring_layout.is_some()
            && body.spec_ring_layout.is_some()
            && topo.spec_ring_layout != body.spec_ring_layout;
        state_wire_mismatch = topo
            .state_wire_by_stage
            .get(&body.pp_rank)
            .is_some_and(|wire| *wire != body.state_wire);
        watermark_mismatch =
            topo.registered_count > 0 && topo.watermark_policy != body.watermark_policy;
        aux_item_lens_mismatch =
            topo.registered_count > 0 && topo.aux_item_lens != body.aux_item_lens;
        policy_mismatch = topo.registered_count > 0
            && topo.decode_allocation_policy.as_deref().unwrap_or("early") != policy;
        if wire_mismatch
            || layout_mismatch
            || spec_mismatch
            || ring_mismatch
            || state_wire_mismatch
            || watermark_mismatch
            || aux_item_lens_mismatch
            || policy_mismatch
        {
            return topo;
        }
        topo.watermark_policy = body.watermark_policy.clone();
        topo.transfer_backend = body.transfer_backend.clone();
        topo.header_vers = body.header_vers.clone();
        topo.transport_vers = body.transport_vers.clone();
        topo.dsv41_spec_layout = body.dsv41_spec_layout.clone();
        if topo.spec_kv_layout.is_none() {
            topo.spec_kv_layout = body.spec_kv_layout.clone();
        }
        if topo.spec_ring_layout.is_none() {
            topo.spec_ring_layout = body.spec_ring_layout.clone();
        }
        topo.state_wire_by_stage
            .insert(body.pp_rank, body.state_wire.clone());
        topo.aux_item_lens = body.aux_item_lens.clone();
        topo.decode_allocation_policy = Some(policy.to_owned());
        topo.attn_tp_size.get_or_insert(body.attn_tp_size);
        topo.attn_cp_size.get_or_insert(body.attn_cp_size);
        topo.dp_size.get_or_insert(dp_size);
        topo.pp_size.get_or_insert(body.pp_size);
        topo.page_size.get_or_insert(body.page_size);
        if topo.kv_cache_dtype.is_none() {
            topo.kv_cache_dtype = body.kv_cache_dtype.clone();
        }
        if topo.kv_layout.is_none() {
            topo.kv_layout = body.kv_layout.clone();
        }
        if topo.prefill_http_port.is_none() {
            topo.prefill_http_port = body.prefill_http_port;
        }
        topo.follow_bootstrap_room.get_or_insert(
            body.load_balance_method
                .as_deref()
                .unwrap_or("follow_bootstrap_room")
                == "follow_bootstrap_room",
        );
        topo.enable_dsa_cache_layer_split
            .get_or_insert(body.enable_dsa_cache_layer_split.unwrap_or(false));
        topo.stores_to_linker
            .get_or_insert(body.stores_to_linker.unwrap_or(false));
        if topo
            .prefill_ranks
            .insert(
                (dp_group, body.attn_cp_rank, body.attn_tp_rank, body.pp_rank),
                PrefillRankInfo {
                    rank_ip: body.rank_ip.clone(),
                    rank_port: body.rank_port,
                    watermark_policy: body.watermark_policy.clone(),
                },
            )
            .is_none()
        {
            topo.registered_count += 1;
        }
        topo
    });

    if wire_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Transfer backend or PD versions differ across prefill ranks",
        );
    }
    if layout_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "DeepSeek-V4.1 DSpark PD layout differs across prefill ranks",
        );
    }
    if spec_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Speculative KV layout differs across prefill ranks",
        );
    }
    if ring_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Speculative ring layout differs across prefill ranks",
        );
    }
    if watermark_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Watermark policies differ across prefill ranks",
        );
    }
    if state_wire_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "PD state entries differ across the ranks of one pipeline stage",
        );
    }
    if aux_item_lens_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Disaggregation metadata buffer layout differs across prefill ranks",
        );
    }
    if policy_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Inconsistent prefill allocation policies",
        );
    }

    let topo = state.topology.load();
    tracing::debug!(
        dp_group,
        cp = body.attn_cp_rank,
        tp = body.attn_tp_rank,
        pp = body.pp_rank,
        rank_ip = %body.rank_ip,
        rank_port = body.rank_port,
        registered = topo.registered_count,
        expected = topo.expected(),
        "registered prefill bootstrap rank"
    );
    "OK".into_response()
}

async fn route_get(
    State(state): State<Arc<Registry>>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    // A missing, empty (Python truthiness), or non-integer param → 400.
    let rank = |k: &str| query.get(k).and_then(|v| v.trim().parse::<i64>().ok());
    let (Some(dp), Some(cp), Some(tp), Some(pp)) = (
        rank("prefill_dp_rank"),
        rank("prefill_cp_rank"),
        rank("target_tp_rank"),
        rank("target_pp_rank"),
    ) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Missing inputs for bootstrap server.",
        );
    };

    let topo = state.topology.load();
    // Python checks readiness in both branches; hoisted, same behavior.
    if !topo.is_ready() {
        let registered_count = topo.registered_count;
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!(
                "Prefill server not fully registered yet ({registered_count} workers registered)."
            ),
        );
    }

    if (dp, cp, tp, pp) == (-1, -1, -1, -1) {
        // Aggregate-topology sentinel.
        return Json(PrefillServerInfo {
            attn_tp_size: topo.attn_tp_size.unwrap(),
            attn_cp_size: topo.attn_cp_size.unwrap(),
            dp_size: topo.dp_size.unwrap(),
            pp_size: topo.pp_size.unwrap(),
            page_size: topo.page_size,
            kv_cache_dtype: topo.kv_cache_dtype.clone(),
            transfer_backend: topo.transfer_backend.clone(),
            header_vers: topo.header_vers.clone(),
            transport_vers: topo.transport_vers.clone(),
            kv_layout: topo.kv_layout.clone(),
            dsv41_spec_layout: topo.dsv41_spec_layout.clone(),
            spec_kv_layout: topo.spec_kv_layout.clone(),
            spec_ring_layout: topo.spec_ring_layout.clone(),
            watermark_policy: topo.watermark_policy.clone(),
            // No state entries are stated as none, as a server that predates
            // them answers, so an older decode reads a dense prefill's answer.
            state_wire: topo.state_wire().filter(truthy),
            state_wires: topo.state_wires().filter(|wires| !wires.is_empty()),
            aux_item_lens: topo.aux_item_lens.clone(),
            follow_bootstrap_room: topo.follow_bootstrap_room.unwrap_or(true),
            enable_dsa_cache_layer_split: topo.enable_dsa_cache_layer_split.unwrap_or(false),
            stores_to_linker: topo.stores_to_linker.unwrap_or(false),
            prefill_http_port: topo.prefill_http_port,
            decode_allocation_policy: topo
                .decode_allocation_policy
                .clone()
                .unwrap_or_else(|| "early".to_owned()),
        })
        .into_response();
    }

    match topo.prefill_ranks.get(&(dp, cp, tp, pp)) {
        Some(info) => Json(info.clone()).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            format!(
                "Bootstrap info not found for dp_rank={dp} cp_rank={cp} \
                 tp_rank={tp} pp_rank={pp}"
            ),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct RegisterDpRank {
    #[serde(deserialize_with = "parse_int")]
    bootstrap_room: i64,
    #[serde(deserialize_with = "parse_int")]
    dp_rank: i64,
}

async fn register_dp_rank(
    State(state): State<Arc<Registry>>,
    Json(body): Json<RegisterDpRank>,
) -> Response {
    state.rooms.insert(
        body.bootstrap_room,
        RoomEntry {
            dp_rank: body.dp_rank,
            registered_at: Instant::now(),
        },
    );
    "OK".into_response()
}

#[derive(Deserialize)]
struct QueryDpRanks {
    #[serde(deserialize_with = "parse_int_vec")]
    bootstrap_rooms: Vec<i64>,
}

/// Unknown rooms are silently omitted from the response, not an error. JSON
/// object keys are strings — Python's `str(room_int)` for free.
async fn query_dp_ranks(
    State(state): State<Arc<Registry>>,
    Json(body): Json<QueryDpRanks>,
) -> Response {
    let result: HashMap<String, i64> = body
        .bootstrap_rooms
        .iter()
        .filter_map(|room| Some((room.to_string(), state.rooms.dp_rank(*room)?)))
        .collect();
    Json(result).into_response()
}

/// The registry's routes, which decode engines and KV managers on other hosts
/// reach on the prefill's plaintext listener.
pub(crate) const ROUTE_PATHS: [&str; 3] = ["/route", "/register_dp_rank", "/query_dp_ranks"];

/// No `/health` here: the merged api router serves it, answering the decode
/// heartbeat without a generation probe like the standalone Python bootstrap server.
fn router(state: Arc<Registry>) -> Router {
    let [route, register_dp_rank_path, query_dp_ranks_path] = ROUTE_PATHS;
    Router::new()
        // Unmatched methods on a routed path get axum's built-in 405, matching
        // Python's explicit method_not_allowed branch.
        .route(route, put(route_put).get(route_get))
        .route(register_dp_rank_path, post(register_dp_rank))
        .route(query_dp_ranks_path, post(query_dp_ranks))
        .with_state(state)
}

/// Drop room entries
async fn cleanup_sweeper(state: Arc<Registry>) {
    let cleanup_interval = Duration::from_secs(
        environ::env_i64(
            ENTRY_CLEANUP_INTERVAL_ENV,
            ENTRY_CLEANUP_INTERVAL_DEFAULT_SECS as i64,
        )
        .max(0) as u64,
    );
    loop {
        tokio::time::sleep(cleanup_interval).await;
        state.rooms.sweep(cleanup_interval);
    }
}

pub(crate) fn router_and_sweeper() -> (Router, impl std::future::Future<Output = ()>) {
    let state = Arc::new(Registry::default());
    let sweeper = cleanup_sweeper(state.clone());
    (router(state), sweeper)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::{
        DisaggregationMode, RuntimeConfig, RustServerServerArgs, ServerArgs,
    };
    use crate::runtime::Runtime;
    use std::io::{Read, Write};
    use std::net::SocketAddr;

    /// Minimal HTTP/1.1 client (same style as the `runtime` tests): returns
    /// `(status, body)`.
    fn request(
        addr: SocketAddr,
        method: &str,
        path_query: &str,
        body: Option<&serde_json::Value>,
    ) -> (u16, String) {
        let body = body.map(|b| b.to_string()).unwrap_or_default();
        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        let req = format!(
            "{method} {path_query} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        conn.write_all(req.as_bytes()).unwrap();
        let mut response = String::new();
        conn.read_to_string(&mut response).unwrap();
        let status = response
            .split_whitespace()
            .nth(1)
            .expect("status line")
            .parse()
            .expect("status code");
        let body = response
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (status, body)
    }

    fn put_route(overrides: serde_json::Value) -> serde_json::Value {
        let mut body = serde_json::json!({
            "attn_tp_size": 1, "attn_tp_rank": 0,
            "attn_cp_size": 1, "attn_cp_rank": 0,
            "attn_dp_size": 1, "attn_dp_rank": 0,
            "pp_size": 1, "pp_rank": 0,
            "system_dp_size": 1, "system_dp_rank": 0,
            "rank_ip": "10.0.0.1", "rank_port": 17000,
            "page_size": 64, "kv_cache_dtype": "auto",
            "transfer_backend": "mooncake",
            "header_vers": [0], "transport_vers": [[0, 0]],
            "load_balance_method": "follow_bootstrap_room",
            "enable_dsa_cache_layer_split": false,
            "prefill_http_port": 30000,
        });
        body.as_object_mut()
            .unwrap()
            .extend(overrides.as_object().unwrap().clone());
        body
    }

    const SENTINEL: &str =
        "/route?prefill_dp_rank=-1&prefill_cp_rank=-1&target_tp_rank=-1&target_pp_rank=-1";

    /// Minimal boot config (same shape as the `runtime` tests): no tokenizer
    /// load, a complete default `model_config`, and the given PD role.
    fn test_server_args(disaggregation_mode: DisaggregationMode) -> ServerArgs {
        ServerArgs {
            skip_tokenizer_init: true,
            disaggregation_mode,
            ..Default::default()
        }
    }

    /// Pick a free port (probe-bind pattern, as in the `runtime` tests) and
    /// boot the full runtime there with the bootstrap registry mounted — the
    /// registry serves on the api listener, so these tests also pin the merge
    /// wiring (including the `enable_pd_bootstrap()` derivation from the
    /// role), not just the handlers.
    fn start_on_free_port() -> (Runtime, SocketAddr) {
        start_runtime(test_server_args(DisaggregationMode::Prefill))
    }

    fn start_runtime(server_args: ServerArgs) -> (Runtime, SocketAddr) {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
            generate_hook: None,
            generate_body_hook: None,
            generate_validator: None,
            abort_hook: None,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: None,
        };
        (
            crate::runtime::start(cfg, None).expect("start runtime"),
            addr,
        )
    }

    /// The full wire contract the Python decode side / PD router depends on:
    /// 503 until every rank is registered, the `-1` sentinel returning
    /// `PrefillServerInfo` with Python's exact field names, per-rank lookup
    /// returning `PrefillRankInfo`, 404 for an unknown rank, 400 for missing
    /// params, and `int(...)`-style acceptance of a string `rank_port`. Field
    /// names and status codes are external literals owned by
    /// disaggregation/common/conn.py — this pins the copy.
    #[test]
    fn route_contract_matches_python_client() {
        let (_rt, addr) = start_on_free_port();

        // Not registered yet → 503 (the decode side retries on exactly this).
        let (status, _) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 503);

        // Missing/empty params → 400.
        let (status, _) = request(addr, "GET", "/route?prefill_dp_rank=0", None);
        assert_eq!(status, 400);
        let (status, _) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=0&prefill_cp_rank=&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 400);

        // Register the single rank; rank_port as a STRING (Python coerces
        // with `int(data["rank_port"])`, so the wire tolerates it).
        let body = put_route(serde_json::json!({"rank_port": "17000"}));
        let (status, text) = request(addr, "PUT", "/route", Some(&body));
        assert_eq!((status, text.as_str()), (200, "OK"));

        // Sentinel now serves the topology, keys verbatim from
        // `dataclasses.asdict(PrefillServerInfo)`.
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            info,
            serde_json::json!({
                "attn_tp_size": 1, "attn_cp_size": 1, "dp_size": 1, "pp_size": 1,
                "page_size": 64, "kv_cache_dtype": "auto",
                "transfer_backend": "mooncake",
                "header_vers": [0], "transport_vers": [[0, 0]],
                "follow_bootstrap_room": true,
                "enable_dsa_cache_layer_split": false,
                "stores_to_linker": false,
                "prefill_http_port": 30000,
                "decode_allocation_policy": "early",
            })
        );

        // Per-rank lookup: `PrefillRankInfo` shape, rank_port back as an int.
        let (status, body) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=0&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 200);
        let rank: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            rank,
            serde_json::json!({"rank_ip": "10.0.0.1", "rank_port": 17000})
        );

        // Unknown rank → 404 (ready, but no such entry).
        let (status, _) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=1&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 404);
    }

    #[test]
    fn dspark_layout_round_trip_and_rank_mismatch() {
        let (_rt, addr) = start_on_free_port();
        let layout = serde_json::json!({"num_draft_tokens": 6, "state_item_lens": [[4096]]});
        let body = put_route(serde_json::json!({"dsv41_spec_layout": layout}));
        assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["dsv41_spec_layout"], layout);

        let incompatible = put_route(serde_json::json!({"dsv41_spec_layout": null}));
        assert_eq!(request(addr, "PUT", "/route", Some(&incompatible)).0, 400);
        let (_, body) = request(addr, "GET", SENTINEL, None);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["dsv41_spec_layout"], layout);
    }

    #[test]
    fn aux_item_lens_round_trip_and_rank_mismatch() {
        let (_rt, addr) = start_on_free_port();
        let lens = serde_json::json!([8, 64, 128]);
        let body = put_route(serde_json::json!({"aux_item_lens": lens}));
        assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);
        assert_eq!(sentinel_info(addr)["aux_item_lens"], lens);

        let incompatible = put_route(serde_json::json!({"aux_item_lens": [8, 64]}));
        assert_eq!(request(addr, "PUT", "/route", Some(&incompatible)).0, 400);
        let other_backend = put_route(serde_json::json!({
            "transfer_backend": "nixl", "aux_item_lens": lens,
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&other_backend)).0, 400);
        let info = sentinel_info(addr);
        assert_eq!(info["aux_item_lens"], lens);
        assert_eq!(info["transfer_backend"], "mooncake");
    }

    #[test]
    fn decode_allocation_policy_round_trip_and_rank_mismatch() {
        let (_rt, addr) = start_on_free_port();
        let rank0 = put_route(serde_json::json!({
            "attn_tp_size": 2, "attn_tp_rank": 0, "decode_allocation_policy": "prefill_start",
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&rank0)).0, 200);

        for bad in [
            serde_json::json!({"attn_tp_size": 2, "attn_tp_rank": 1, "decode_allocation_policy": "prefill_complete"}),
            serde_json::json!({"attn_tp_size": 2, "attn_tp_rank": 1}),
        ] {
            let (status, body) = request(addr, "PUT", "/route", Some(&put_route(bad)));
            assert_eq!(status, 400, "{body}");
            assert!(
                body.contains("Inconsistent prefill allocation policies"),
                "{body}"
            );
        }
        assert_eq!(request(addr, "GET", SENTINEL, None).0, 503);

        let rank1 = put_route(serde_json::json!({
            "attn_tp_size": 2, "attn_tp_rank": 1, "decode_allocation_policy": "prefill_start",
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&rank1)).0, 200);
        assert_eq!(
            sentinel_info(addr)["decode_allocation_policy"],
            "prefill_start"
        );
    }

    #[test]
    fn spec_kv_layout_rank_compatibility() {
        let (_rt, addr) = start_on_free_port();
        let layout = serde_json::json!({
            "algorithm": "DSPARK", "num_draft_entries": 6, "dspark_block_size": 4
        });
        let body = put_route(serde_json::json!({"pp_size": 2, "spec_kv_layout": layout}));
        assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);

        let incompatible = put_route(serde_json::json!({
            "pp_size": 2, "pp_rank": 1,
            "spec_kv_layout": {"algorithm": "DSPARK", "num_draft_entries": 7},
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&incompatible)).0, 400);
        assert_eq!(request(addr, "GET", SENTINEL, None).0, 503);

        let draftless = put_route(serde_json::json!({"pp_size": 2, "pp_rank": 1}));
        assert_eq!(request(addr, "PUT", "/route", Some(&draftless)).0, 200);
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["spec_kv_layout"], layout);
    }

    #[test]
    fn spec_ring_layout_rank_compatibility() {
        let (_rt, addr) = start_on_free_port();
        let layout = serde_json::json!({
            "draft_ring": {"paged": true, "rows_per_req": 2176}
        });
        let draftless = put_route(serde_json::json!({"pp_size": 2, "pp_rank": 0}));
        assert_eq!(request(addr, "PUT", "/route", Some(&draftless)).0, 200);

        let active = put_route(serde_json::json!({
            "pp_size": 2, "pp_rank": 1, "spec_ring_layout": layout,
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&active)).0, 200);
        assert_eq!(sentinel_info(addr)["spec_ring_layout"], layout);

        let incompatible = put_route(serde_json::json!({
            "pp_size": 2, "pp_rank": 1,
            "spec_ring_layout": {"draft_ring": {"paged": true, "rows_per_req": 2240}},
        }));
        let (status, body) = request(addr, "PUT", "/route", Some(&incompatible));
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("Speculative ring layout differs"), "{body}");
    }

    #[test]
    fn spec_ring_layout_retried_draftless_put_waits_for_active_stage() {
        let (_rt, addr) = start_on_free_port();
        let layout = serde_json::json!({
            "draft_ring": {"paged": true, "rows_per_req": 2176}
        });
        let draftless = put_route(serde_json::json!({"pp_size": 2, "pp_rank": 0}));
        assert_eq!(request(addr, "PUT", "/route", Some(&draftless)).0, 200);
        // Retrying the same draftless rank must not satisfy readiness before stage 1 registers.
        assert_eq!(request(addr, "PUT", "/route", Some(&draftless)).0, 200);
        assert_eq!(
            request(
                addr,
                "GET",
                "/route?prefill_dp_rank=-1&prefill_cp_rank=-1&target_tp_rank=-1&target_pp_rank=-1",
                None
            )
            .0,
            503
        );

        let active = put_route(serde_json::json!({
            "pp_size": 2, "pp_rank": 1, "spec_ring_layout": layout,
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&active)).0, 200);
        assert_eq!(sentinel_info(addr)["spec_ring_layout"], layout);
    }

    /// A window entry as Python's `state_wire(kv_args)` states it: (state
    /// type, sub-pool, window tail).
    fn wire(sub_pool: &str, tail: i64) -> serde_json::Value {
        serde_json::json!([["swa", sub_pool, tail]])
    }

    fn sentinel_info(addr: SocketAddr) -> serde_json::Value {
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    /// The prefill's state entries reach the decode through the topology
    /// sentinel as Python's server answers them: `state_wire` when every stage
    /// registers the same entries, `state_wires` by stage when they differ,
    /// neither when no stage registers any.
    #[test]
    fn state_wire_round_trips_through_the_sentinel() {
        let (_rt, addr) = start_on_free_port();
        let body = put_route(serde_json::json!({"state_wire": wire("window_4096", 4096)}));
        assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);
        let info = sentinel_info(addr);
        assert_eq!(info["state_wire"], wire("window_4096", 4096));
        assert!(info.get("state_wires").is_none(), "{info}");

        let (_rt, addr) = start_on_free_port();
        for (pp_rank, state_wire) in [(0, wire("window_4096", 4096)), (1, wire("window_512", 512))]
        {
            let body = put_route(serde_json::json!({
                "pp_size": 2, "pp_rank": pp_rank, "state_wire": state_wire,
            }));
            assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);
        }
        let info = sentinel_info(addr);
        assert!(info.get("state_wire").is_none(), "{info}");
        assert_eq!(
            info["state_wires"],
            serde_json::json!([wire("window_4096", 4096), wire("window_512", 512)])
        );

        // A stage registering no entries is null in its slot.
        let (_rt, addr) = start_on_free_port();
        let stage0 = put_route(serde_json::json!({"pp_size": 2, "pp_rank": 0}));
        let stage1 = put_route(serde_json::json!({
            "pp_size": 2, "pp_rank": 1, "state_wire": wire("window_512", 512),
        }));
        for body in [stage0, stage1] {
            assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);
        }
        let info = sentinel_info(addr);
        assert!(info.get("state_wire").is_none(), "{info}");
        assert_eq!(
            info["state_wires"],
            serde_json::json!([null, wire("window_512", 512)])
        );

        // A dense prefill registers no state entries (or an empty list): the
        // sentinel states neither field, so a decode reads it as a peer that
        // predates them.
        for registered in [None, Some(serde_json::json!([]))] {
            let (_rt, addr) = start_on_free_port();
            let body = match &registered {
                None => put_route(serde_json::json!({})),
                Some(wire) => put_route(serde_json::json!({"state_wire": wire})),
            };
            assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);
            let info = sentinel_info(addr);
            assert!(info.get("state_wire").is_none(), "{info}");
            assert!(info.get("state_wires").is_none(), "{info}");
        }
    }

    /// Every rank of one pipeline stage must register the same state entries:
    /// a rank that disagrees is refused and not counted, as in Python.
    #[test]
    fn conflicting_state_wire_in_one_stage_is_refused() {
        let (_rt, addr) = start_on_free_port();
        let rank0 = put_route(serde_json::json!({
            "attn_tp_size": 2, "attn_tp_rank": 0, "state_wire": wire("window_4096", 4096),
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&rank0)).0, 200);
        for other in [wire("window_512", 512), serde_json::Value::Null] {
            let rank1 = put_route(serde_json::json!({
                "attn_tp_size": 2, "attn_tp_rank": 1, "state_wire": other,
            }));
            let (status, body) = request(addr, "PUT", "/route", Some(&rank1));
            assert_eq!(status, 400, "{body}");
            assert!(body.contains("PD state entries differ"), "{body}");
        }
        // The refused rank is not registered.
        assert_eq!(request(addr, "GET", SENTINEL, None).0, 503);
        let rank1 = put_route(serde_json::json!({
            "attn_tp_size": 2, "attn_tp_rank": 1, "state_wire": wire("window_4096", 4096),
        }));
        assert_eq!(request(addr, "PUT", "/route", Some(&rank1)).0, 200);
        assert_eq!(sentinel_info(addr)["state_wire"], wire("window_4096", 4096));
    }

    #[test]
    fn watermark_policy_must_match_across_prefill_ranks() {
        let rank0_route =
            "/route?prefill_dp_rank=0&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0";
        for (first, mismatches) in [
            (Some("wm-a"), vec![Some("wm-b"), None]),
            (None, vec![Some("wm-a")]),
        ] {
            let (_rt, addr) = start_on_free_port();
            let mut r0 = serde_json::json!({"attn_tp_size": 2, "attn_tp_rank": 0});
            if let Some(p) = first {
                r0["watermark_policy"] = serde_json::json!(p);
            }
            assert_eq!(request(addr, "PUT", "/route", Some(&put_route(r0))).0, 200);

            for bad in mismatches {
                let mut r1 = serde_json::json!({"attn_tp_size": 2, "attn_tp_rank": 1});
                if let Some(p) = bad {
                    r1["watermark_policy"] = serde_json::json!(p);
                }
                let (status, body) = request(addr, "PUT", "/route", Some(&put_route(r1)));
                assert_eq!(status, 400, "{body}");
                assert!(body.contains("Watermark policies differ"), "{body}");
            }
            assert_eq!(request(addr, "GET", SENTINEL, None).0, 503);

            let mut r1_ok = serde_json::json!({"attn_tp_size": 2, "attn_tp_rank": 1});
            if let Some(p) = first {
                r1_ok["watermark_policy"] = serde_json::json!(p);
            }
            assert_eq!(
                request(addr, "PUT", "/route", Some(&put_route(r1_ok))).0,
                200
            );

            let info = sentinel_info(addr);
            let (status, rank_body) = request(addr, "GET", rank0_route, None);
            assert_eq!(status, 200, "{rank_body}");
            let rank_json: serde_json::Value = serde_json::from_str(&rank_body).unwrap();
            match first {
                Some(p) => {
                    assert_eq!(info["watermark_policy"], p);
                    assert_eq!(rank_json["watermark_policy"], p);
                }
                None => {
                    assert!(info.get("watermark_policy").is_none());
                    assert!(rank_json.get("watermark_policy").is_none());
                }
            }
        }
    }

    /// System-dp topology derivation: with `system_dp_size > 1` the dp axis
    /// (readiness expectation AND rank keying) comes from `system_dp_*`, not
    /// `attn_dp_*` — a "looks equivalent" simplification to always using
    /// `attn_dp_*` passes single-dp tests but strands multi-dp deployments at
    /// 503 / wrong-rank routes.
    #[test]
    fn system_dp_drives_readiness_and_rank_keys() {
        let (_rt, addr) = start_on_free_port();

        let rank0 = put_route(serde_json::json!({
            "system_dp_size": 2, "system_dp_rank": 0, "rank_ip": "10.0.0.1",
        }));
        let (status, _) = request(addr, "PUT", "/route", Some(&rank0));
        assert_eq!(status, 200);

        // dp_size resolved to system_dp_size=2 → one registration isn't ready.
        let (status, _) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 503);

        let rank1 = put_route(serde_json::json!({
            "system_dp_size": 2, "system_dp_rank": 1, "rank_ip": "10.0.0.2",
        }));
        let (status, _) = request(addr, "PUT", "/route", Some(&rank1));
        assert_eq!(status, 200);

        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["dp_size"], 2);

        // Ranks are keyed by system_dp_rank: dp=1 must be the second rank's ip.
        let (status, body) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=1&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 200);
        let rank: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(rank["rank_ip"], "10.0.0.2");
    }

    /// The PD router's room→dp-rank side channel: register/query round-trip
    /// with Python's `{str(room): dp_rank}` response shape, unknown rooms
    /// silently omitted (not an error). (`/health` liveness now belongs to the
    /// api router the registry is merged into.)
    #[test]
    fn dp_rank_round_trip() {
        let (_rt, addr) = start_on_free_port();

        let (status, text) = request(
            addr,
            "POST",
            "/register_dp_rank",
            Some(&serde_json::json!({"bootstrap_room": 42, "dp_rank": 3})),
        );
        assert_eq!((status, text.as_str()), (200, "OK"));

        let (status, body) = request(
            addr,
            "POST",
            "/query_dp_ranks",
            Some(&serde_json::json!({"bootstrap_rooms": [42, 99]})),
        );
        assert_eq!(status, 200);
        let result: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(result, serde_json::json!({"42": 3}));
    }

    /// The registry mounts only on prefill (`enable_pd_bootstrap()`): a
    /// non-prefill server must 404 the bootstrap routes rather than host an
    /// empty replica — that replica would answer 503 "not registered" forever,
    /// hiding a misdirected decode/router behind its retry loop.
    #[test]
    fn routes_absent_off_prefill() {
        let (_rt, addr) = start_runtime(test_server_args(DisaggregationMode::Null));

        let (status, _) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 404);
        let (status, _) = request(
            addr,
            "PUT",
            "/route",
            Some(&put_route(serde_json::json!({}))),
        );
        assert_eq!(status, 404);
    }
}
