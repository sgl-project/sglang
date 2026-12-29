// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Global KVCM stores worker placements reported by the KV-event bridge.
//! This backend translates `ApplyExternalKvBatch` into ordered `ReportEvent` calls
//! and maps `GetHostCacheState` matches back to worker IDs. Prefix queries use
//! whole-block matching or the configured Mamba-aware variant.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use tonic::transport::Channel;
use tonic::{Request, Status};

use crate::client::parse_endpoint;
use crate::kvcm_pb::meta_service_client::MetaServiceClient;
use crate::kvcm_pb::{
    event_item, BlockAddEventParams, BlockDeleteEventParams, BlockSnapshotEventParams,
    CommonResponseHeader, ErrorCode, EventItem, GetHostCacheStateRequest,
    GetHostCacheStateResponse, HeartbeatEventParams, HostCacheMatch, LocationSpec,
    LocationSpecInfo, ModelDeployment, NodeRegisterEventParams, QueryType, RegisterInstanceRequest,
    ReportEventRequest, ReportEventResponse, ReportEventType, StorageType,
};
use crate::pb::{
    ApplyExternalKvBatchRequest, ApplyExternalKvBatchResponse, ExternalKvActionType,
    GetExternalKvHitCountsRequest, GetExternalKvHitCountsResponse, MatchExternalKvPrefixRequest,
    MatchExternalKvPrefixResponse, MatchExternalKvRequest, MatchExternalKvResponse, TierType,
    WorkerCacheSpec,
};
use crate::service::{
    assemble_prefix_response, prefix_limit, tier_in_mask, KvIndexerBackend, COMPONENT_FULL,
    COMPONENT_MAMBA, COMPONENT_SWA, SERVABLE_TIER_MASK, SUPPORTED_SPEC_VERSION,
};

/// Per-query deadline for `GetHostCacheState`: half the router-side prefix
/// deadline, since this budget starts after the service layer's admission
/// checks, and a full router deadline here would outlive the router's ask.
pub const DEFAULT_QUERY_TIMEOUT_MS: u64 = 50;
/// Deadline for mutation and registration RPCs, shared by every chunk of one
/// apply batch. Applies are never shed by the service layer, so this is what
/// keeps a hung manager from stalling a bridge.
pub const DEFAULT_APPLY_TIMEOUT_MS: u64 = 5_000;
/// Default heartbeat cadence. Beating for every worker the backend has seen
/// keeps idle caches routable at the cost of liveness never reclaiming a dead
/// reporter; the Router's health intersection is what hides those.
pub const DEFAULT_HEARTBEAT_INTERVAL_MS: u64 = 30_000;
/// Events per `ReportEvent` RPC: a maximal apply batch would otherwise be one
/// multi-hundred-kilobyte message. Order is preserved across chunks.
const MAX_EVENTS_PER_REPORT_EVENT: usize = 4_096;

const ENV_ENDPOINT: &str = "KV_INDEXER_KVCM_ENDPOINT";
const ENV_INSTANCE_ID: &str = "KV_INDEXER_KVCM_INSTANCE_ID";
const ENV_STORAGE_TYPE: &str = "KV_INDEXER_KVCM_STORAGE_TYPE";
const ENV_REPORT_TIERS: &str = "KV_INDEXER_KVCM_REPORT_TIERS";
const ENV_AUTO_REGISTER: &str = "KV_INDEXER_KVCM_AUTO_REGISTER";
const ENV_INSTANCE_GROUP: &str = "KV_INDEXER_KVCM_INSTANCE_GROUP";
const ENV_BLOCK_SIZE: &str = "KV_INDEXER_KVCM_BLOCK_SIZE";
const ENV_MODEL_NAME: &str = "KV_INDEXER_KVCM_MODEL_NAME";
const ENV_MODEL_DTYPE: &str = "KV_INDEXER_KVCM_MODEL_DTYPE";
const ENV_QUERY_TIMEOUT_MS: &str = "KV_INDEXER_KVCM_QUERY_TIMEOUT_MS";
const ENV_APPLY_TIMEOUT_MS: &str = "KV_INDEXER_KVCM_APPLY_TIMEOUT_MS";
const ENV_HEARTBEAT_INTERVAL_MS: &str = "KV_INDEXER_KVCM_HEARTBEAT_INTERVAL_MS";

/// Location-spec names reported per component: also the `LocationSpecInfo` names
/// an auto-registered instance declares, and the `spec_names` a REVOKE deletes.
pub const SPEC_FULL: &str = "full";
pub const SPEC_SWA: &str = "swa";
pub const SPEC_MAMBA: &str = "mamba";
const SPEC_NAMES: [&str; 3] = [SPEC_FULL, SPEC_SWA, SPEC_MAMBA];

/// A misconfigured [`KvcmBackendConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvcmConfigError {
    Missing(&'static str),
    Invalid { key: &'static str, reason: String },
}

impl KvcmConfigError {
    fn invalid(key: &'static str, reason: impl Into<String>) -> Self {
        Self::Invalid {
            key,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for KvcmConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(key) => write!(f, "{key} is required"),
            Self::Invalid { key, reason } => write!(f, "invalid {key}: {reason}"),
        }
    }
}

impl std::error::Error for KvcmConfigError {}

/// Instance registration for routing-only deployments (the connector registers
/// otherwise); a second registration with different fields fails
/// `DUPLICATE_ENTITY`. A model deployment and a positive block size are both
/// required by the manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvcmAutoRegister {
    pub instance_group: String,
    pub block_size: u32,
    /// The routed deployment's identity: the indexer knows the fleet's workers,
    /// not their model, so the operator states the name and dtype the manager
    /// demands. Every field must match a pre-registered instance, so the rest of
    /// `ModelDeployment` keeps its defaults.
    pub model_name: String,
    pub dtype: String,
}

/// KVCM backend configuration.
#[derive(Debug, Clone)]
pub struct KvcmBackendConfig {
    /// gRPC endpoint of the KVCM MetaService, e.g. `http://kvcm.example:50052`.
    pub endpoint: String,
    /// KVCM instance, one per model deployment across the routed fleet.
    pub instance_id: String,
    /// Event-report channel the deployment provisioned (`l1p5` or `l2`).
    pub storage_type: StorageType,
    /// Tiers whose events are forwarded to KVCM. Everything else is dropped.
    pub report_tiers: Vec<TierType>,
    /// Require a recurrent checkpoint at the matched boundary.
    pub hybrid_mamba: bool,
    /// Opt-in `RegisterInstance` before the first apply batch or query.
    pub auto_register: Option<KvcmAutoRegister>,
    pub query_timeout: Duration,
    pub apply_timeout: Duration,
    /// `None` disables heartbeats (KVCM liveness then reclaims idle workers).
    pub heartbeat_interval: Option<Duration>,
}

impl KvcmBackendConfig {
    pub fn new(endpoint: impl Into<String>, instance_id: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            instance_id: instance_id.into(),
            storage_type: StorageType::StEventReportL1p5,
            report_tiers: vec![TierType::TierHbm],
            hybrid_mamba: false,
            auto_register: None,
            query_timeout: Duration::from_millis(DEFAULT_QUERY_TIMEOUT_MS),
            apply_timeout: Duration::from_millis(DEFAULT_APPLY_TIMEOUT_MS),
            heartbeat_interval: Some(Duration::from_millis(DEFAULT_HEARTBEAT_INTERVAL_MS)),
        }
    }

    /// Builds the configuration from `KV_INDEXER_KVCM_*` environment
    /// variables. `KV_INDEXER_KVCM_ENDPOINT` and
    /// `KV_INDEXER_KVCM_INSTANCE_ID` are required.
    pub fn from_env() -> Result<Self, KvcmConfigError> {
        let endpoint = env_nonempty(ENV_ENDPOINT).ok_or(KvcmConfigError::Missing(ENV_ENDPOINT))?;
        let instance_id =
            env_nonempty(ENV_INSTANCE_ID).ok_or(KvcmConfigError::Missing(ENV_INSTANCE_ID))?;
        let mut config = Self::new(endpoint, instance_id);
        config.storage_type = parse_storage_type(env_nonempty(ENV_STORAGE_TYPE).as_deref())?;
        config.report_tiers = parse_report_tiers(env_nonempty(ENV_REPORT_TIERS).as_deref())?;
        config.query_timeout = Duration::from_millis(parse_timeout_ms(
            ENV_QUERY_TIMEOUT_MS,
            DEFAULT_QUERY_TIMEOUT_MS,
        )?);
        config.apply_timeout = Duration::from_millis(parse_timeout_ms(
            ENV_APPLY_TIMEOUT_MS,
            DEFAULT_APPLY_TIMEOUT_MS,
        )?);
        let heartbeat_ms =
            parse_timeout_ms(ENV_HEARTBEAT_INTERVAL_MS, DEFAULT_HEARTBEAT_INTERVAL_MS)?;
        config.heartbeat_interval = (heartbeat_ms > 0).then(|| Duration::from_millis(heartbeat_ms));
        config.hybrid_mamba = env_nonempty("KV_INDEXER_KVCM_HYBRID_MAMBA").as_deref() == Some("1");
        if let Some(flag) = env_nonempty(ENV_AUTO_REGISTER) {
            if flag == "1" || flag.eq_ignore_ascii_case("true") {
                let instance_group = env_nonempty(ENV_INSTANCE_GROUP)
                    .ok_or(KvcmConfigError::Missing(ENV_INSTANCE_GROUP))?;
                let block_size = parse_u64(ENV_BLOCK_SIZE, 0)?;
                let block_size = u32::try_from(block_size)
                    .map_err(|_| KvcmConfigError::invalid(ENV_BLOCK_SIZE, "value exceeds u32"))?;
                if block_size == 0 {
                    return Err(KvcmConfigError::invalid(
                        ENV_BLOCK_SIZE,
                        "must be the fleet's block size; KVCM rejects a missing or zero value",
                    ));
                }
                config.auto_register = Some(KvcmAutoRegister {
                    instance_group,
                    block_size,
                    model_name: env_nonempty(ENV_MODEL_NAME)
                        .ok_or(KvcmConfigError::Missing(ENV_MODEL_NAME))?,
                    dtype: env_nonempty(ENV_MODEL_DTYPE)
                        .ok_or(KvcmConfigError::Missing(ENV_MODEL_DTYPE))?,
                });
            } else if flag != "0" && !flag.eq_ignore_ascii_case("false") {
                return Err(KvcmConfigError::invalid(
                    ENV_AUTO_REGISTER,
                    format!("expected 0 or 1, got `{flag}`"),
                ));
            }
        }
        Ok(config)
    }

    /// Medium names for the reported tiers, sent as the `NODE_REGISTER`
    /// mediums and the `GetHostCacheState` medium filter.
    fn report_mediums(&self) -> Vec<String> {
        self.report_tiers
            .iter()
            .filter_map(|tier| tier_medium(*tier))
            .map(str::to_string)
            .collect()
    }
}

/// Medium string a tier reports under. Free-form in the KVCM contract; these
/// names match the vocabulary KVCM's own tools use (`hbm`/`mem`/`disk`).
fn tier_medium(tier: TierType) -> Option<&'static str> {
    match tier {
        TierType::TierHbm => Some("hbm"),
        TierType::TierDram => Some("mem"),
        TierType::TierSsd => Some("disk"),
        TierType::TierUnknown => None,
    }
}

fn parse_storage_type(raw: Option<&str>) -> Result<StorageType, KvcmConfigError> {
    match raw {
        None | Some("l1p5") => Ok(StorageType::StEventReportL1p5),
        Some("l2") => Ok(StorageType::StEventReportL2),
        Some(other) => Err(KvcmConfigError::invalid(
            ENV_STORAGE_TYPE,
            format!("expected `l1p5` or `l2`, got `{other}`"),
        )),
    }
}

fn parse_report_tiers(raw: Option<&str>) -> Result<Vec<TierType>, KvcmConfigError> {
    let raw = raw.unwrap_or("HBM");
    let mut tiers = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let tier = match part.to_ascii_uppercase().as_str() {
            "HBM" => TierType::TierHbm,
            "DRAM" => TierType::TierDram,
            "SSD" => TierType::TierSsd,
            other => {
                return Err(KvcmConfigError::invalid(
                    ENV_REPORT_TIERS,
                    format!("unknown tier `{other}`; expected HBM, DRAM or SSD"),
                ))
            }
        };
        if !tiers.contains(&tier) {
            tiers.push(tier);
        }
    }
    if tiers.is_empty() {
        return Err(KvcmConfigError::invalid(
            ENV_REPORT_TIERS,
            "at least one tier is required",
        ));
    }
    Ok(tiers)
}

/// Parses a millisecond timeout, `default` when unset, capped at one day:
/// the apply path adds the value to an `Instant`, which panics on overflow.
fn parse_timeout_ms(key: &'static str, default: u64) -> Result<u64, KvcmConfigError> {
    let value = parse_u64(key, default)?;
    if value > 86_400_000 {
        return Err(KvcmConfigError::invalid(
            key,
            format!("must be at most 86400000 (one day), got {value}"),
        ));
    }
    Ok(value)
}

/// Parses a non-negative integer, `default` when unset; a `0` is meaningful
/// rather than an error (it disables heartbeats and means "no block size").
fn parse_u64(key: &'static str, default: u64) -> Result<u64, KvcmConfigError> {
    let Some(raw) = env_nonempty(key) else {
        return Ok(default);
    };
    raw.parse::<u64>().map_err(|_| {
        KvcmConfigError::invalid(key, format!("expected a non-negative integer, got `{raw}`"))
    })
}

fn env_nonempty(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(value) => {
            let value = value.trim().to_string();
            (!value.is_empty()).then_some(value)
        }
        _ => None,
    }
}

/// Resident component-spec names for a reported bitmask. Legacy (mask 0) means
/// the full component alone. Under whole-block `QT_PREFIX_MATCH` (`!hybrid_mamba`),
/// a mask without FULL yields no specs and the caller drops the block, because
/// the manager counts a held block by *any* spec present. Under `hybrid_mamba`,
/// `QT_PREFIX_MATCH_WITH_MAMBA` evaluates `full` and `mamba` separately, so a
/// MAMBA-only snapshot must still emit `mamba` (and withdraw stale `full`).
fn component_spec_names(mask: u32, hybrid_mamba: bool) -> Vec<&'static str> {
    if mask == 0 {
        return vec![SPEC_FULL];
    }
    if mask & COMPONENT_FULL == 0 {
        return if hybrid_mamba && mask & COMPONENT_MAMBA != 0 {
            vec![SPEC_MAMBA]
        } else {
            Vec::new()
        };
    }
    let mut names = vec![SPEC_FULL];
    if mask & COMPONENT_SWA != 0 {
        names.push(SPEC_SWA);
    }
    if mask & COMPONENT_MAMBA != 0 {
        names.push(SPEC_MAMBA);
    }
    names
}

/// Rejects placements the configured KVCM query cannot match correctly, such as
/// SWA windows or Mamba checkpoints when using whole-block prefix matching.
fn batch_is_kvcm_eligible(
    request: &ApplyExternalKvBatchRequest,
    report_tiers: &[TierType],
    hybrid_mamba: bool,
) -> Result<bool, Status> {
    for action in &request.actions {
        match TierType::try_from(action.tier) {
            // `try_from` accepts the proto default 0; the service layer
            // rejects it, so a direct caller must not see it vanish silently.
            Err(_) | Ok(TierType::TierUnknown) => {
                return Err(Status::invalid_argument("action tier is not supported"));
            }
            Ok(_) => {}
        }
        let kind = ExternalKvActionType::try_from(action.r#type)
            .map_err(|_| Status::invalid_argument("action type is not supported"))?;
        // Defense for direct callers: the service layer already enforces
        // alignment, but the trait is public and a short side array would
        // otherwise panic in `translate_batch`.
        if !action.component_masks.is_empty() && action.component_masks.len() != action.hashes.len()
        {
            return Err(Status::invalid_argument(
                "component_masks must be empty or match the hashes length",
            ));
        }
        if !matches!(
            kind,
            ExternalKvActionType::ActionReport | ExternalKvActionType::ActionReportPlacement
        ) {
            continue;
        }
        match request.cache_spec.as_ref() {
            // A legacy worker reporting component detail fails the rule engine closed.
            None => {
                if !action.component_masks.is_empty() {
                    return Ok(false);
                }
            }
            Some(spec) => {
                let valid_mask = |mask: &u32| {
                    if hybrid_mamba {
                        *mask != 0 && *mask & !(COMPONENT_FULL | COMPONENT_MAMBA) == 0
                    } else {
                        *mask & COMPONENT_FULL != 0
                    }
                };
                if !spec_is_answerable(spec, report_tiers, hybrid_mamba)
                    || action.component_masks.is_empty()
                    || !action.component_masks.iter().all(valid_mask)
                {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// Full and optional Mamba state must be available on each reported tier.
fn spec_is_answerable(
    spec: &WorkerCacheSpec,
    report_tiers: &[TierType],
    hybrid_mamba: bool,
) -> bool {
    let components = if hybrid_mamba {
        COMPONENT_FULL | COMPONENT_MAMBA
    } else {
        COMPONENT_FULL
    };
    spec.version <= SUPPORTED_SPEC_VERSION
        && spec.components == components
        && report_tiers.iter().all(|tier| {
            let tier = *tier as i32;
            tier_in_mask(SERVABLE_TIER_MASK, tier)
                && tier_in_mask(spec.full_tier_mask, tier)
                && (!hybrid_mamba || tier_in_mask(spec.mamba_tier_mask, tier))
        })
}

fn node_register_event(mediums: &[String]) -> EventItem {
    EventItem {
        event_type: ReportEventType::EventNodeRegister as i32,
        event_params: Some(event_item::EventParams::NodeRegister(
            NodeRegisterEventParams {
                mediums: mediums.to_vec(),
            },
        )),
    }
}

/// URI scheme KVCM expects for a channel's spec URIs (l1p5 reports as
/// `event_report://`, l2 as `vineyard://`).
fn storage_uri_scheme(storage_type: StorageType) -> &'static str {
    match storage_type {
        StorageType::StEventReportL2 => "vineyard",
        _ => "event_report",
    }
}

/// The URI authority identifying the reporter: the worker address's `host:port`
/// when one is restated, else the worker id. The manager only validates the
/// structure; the data plane resolves the authority when fetching.
fn reporter_uri_authority<'a>(worker_address: &'a str, worker_id: &'a str) -> &'a str {
    let Some((scheme, rest)) = worker_address.split_once("://") else {
        return worker_id;
    };
    if scheme.is_empty() {
        return worker_id;
    }
    let authority = rest.split(['/', '?']).next().unwrap_or_default();
    if authority.is_empty() {
        worker_id
    } else {
        authority
    }
}

fn block_add_event(hash: i64, medium: &str, uri: &str, specs: Vec<&'static str>) -> EventItem {
    EventItem {
        event_type: ReportEventType::EventBlockAdd as i32,
        event_params: Some(event_item::EventParams::BlockAdd(BlockAddEventParams {
            block_key: hash.to_string(),
            uri: String::new(),
            medium: medium.to_string(),
            specs: specs
                .into_iter()
                .map(|name| LocationSpec {
                    name: name.to_string(),
                    uri: uri.to_string(),
                })
                .collect(),
        })),
    }
}

fn block_delete_event(hash: i64, medium: &str, spec_names: Vec<String>) -> EventItem {
    EventItem {
        event_type: ReportEventType::EventBlockDelete as i32,
        event_params: Some(event_item::EventParams::BlockDelete(
            BlockDeleteEventParams {
                block_key: hash.to_string(),
                medium: medium.to_string(),
                spec_names,
            },
        )),
    }
}

/// `CLEAR_ALL_AT_TIER` as KVCM can express it: one complete snapshot with an
/// empty block set. KVCM defines empty as "this reporter owns no blocks" for
/// the whole (instance, reporter, storage channel), commits it synchronously,
/// and immediately fences every older location of that reporter behind strict
/// visibility -- the closest thing to a clear the protocol has. It must travel
/// alone in its request: KVCM rejects a snapshot mixed with deltas
/// (`CacheManager::ReportEvent`).
fn block_snapshot_event() -> EventItem {
    EventItem {
        event_type: ReportEventType::EventBlockSnapshot as i32,
        event_params: Some(event_item::EventParams::BlockSnapshot(
            BlockSnapshotEventParams {
                // The deprecated single-medium form stays at its default: the
                // block set below is the complete one, and an empty set names
                // no medium at all.
                blocks: Vec::new(),
                ..Default::default()
            },
        )),
    }
}

fn heartbeat_event() -> EventItem {
    EventItem {
        event_type: ReportEventType::EventHeartbeat as i32,
        event_params: Some(event_item::EventParams::Heartbeat(
            HeartbeatEventParams::default(),
        )),
    }
}

fn carries_node_register(events: &[EventItem]) -> bool {
    events
        .iter()
        .any(|event| event.event_type == ReportEventType::EventNodeRegister as i32)
}

/// Whether an event list mutates placements. KVCM answers `snapshot_required`
/// for a reporter with no committed snapshot version, and the request that
/// creates one is a delta request (see `CacheManager::refresh_snapshot_response`).
fn carries_delta(events: &[EventItem]) -> bool {
    events.iter().any(|event| {
        event.event_type == ReportEventType::EventBlockAdd as i32
            || event.event_type == ReportEventType::EventBlockDelete as i32
            || event.event_type == ReportEventType::EventBlockSnapshot as i32
    })
}

/// One wire request's worth of work, in action order.
enum TranslatedSegment {
    /// ADD/DELETE events for a run of actions (chunked on the wire as before).
    Delta(Vec<EventItem>),
    /// `CLEAR_ALL_AT_TIER`: an empty all-medium snapshot, alone in its request.
    /// `register` marks the request that carries the reporter's pending
    /// `NODE_REGISTER` (a snapshot may share a request with one).
    Clear { register: bool },
}

/// Pure translation of one validated apply batch into the requests it takes to
/// apply it, in action order. Actions outside `report_tiers` are dropped first;
/// `prepend_node_register` rides the batch's first request.
fn translate_batch(
    request: &ApplyExternalKvBatchRequest,
    prepend_node_register: bool,
    report_tiers: &[TierType],
    mediums: &[String],
    uri_prefix: &str,
    hybrid_mamba: bool,
) -> Vec<TranslatedSegment> {
    let mut segments: Vec<TranslatedSegment> = Vec::new();
    let mut events: Vec<EventItem> = Vec::new();
    // The pending registration rides the first request the batch sends: a
    // delta chunk, or the clear's snapshot when a clear opens the batch.
    let mut register_pending = prepend_node_register;
    for action in &request.actions {
        // The service layer already rejects unknown tiers and action types;
        // `batch_is_kvcm_eligible` re-checks both for direct callers.
        let Ok(tier) = TierType::try_from(action.tier) else {
            continue;
        };
        if !report_tiers.contains(&tier) {
            continue;
        }
        let Some(medium) = tier_medium(tier) else {
            continue;
        };
        match ExternalKvActionType::try_from(action.r#type) {
            Ok(
                ExternalKvActionType::ActionReport | ExternalKvActionType::ActionReportPlacement,
            ) => {
                let has_masks = !action.component_masks.is_empty();
                for (index, hash) in action.hashes.iter().copied().enumerate() {
                    let mask = if has_masks {
                        action.component_masks[index]
                    } else {
                        0
                    };
                    let specs = component_spec_names(mask, hybrid_mamba);
                    if specs.is_empty() {
                        continue;
                    }
                    if hybrid_mamba && has_masks {
                        // BLOCK_ADD merges specs. Withdraw missing components
                        // first to replace the old readiness snapshot.
                        let missing: Vec<_> =
                            [(COMPONENT_FULL, SPEC_FULL), (COMPONENT_MAMBA, SPEC_MAMBA)]
                                .into_iter()
                                .filter(|(bit, _)| mask & bit == 0)
                                .map(|(_, name)| name.to_owned())
                                .collect();
                        if !missing.is_empty() {
                            events.push(block_delete_event(hash, medium, missing));
                        }
                    }
                    events.push(block_add_event(
                        hash,
                        medium,
                        &format!("{uri_prefix}/{medium}"),
                        specs,
                    ));
                }
            }
            Ok(ExternalKvActionType::ActionRevoke) => {
                for hash in &action.hashes {
                    let names = SPEC_NAMES.into_iter().map(str::to_owned).collect();
                    events.push(block_delete_event(*hash, medium, names));
                }
            }
            Ok(ExternalKvActionType::ActionClearAllAtTier) => {
                // The clear's position is its meaning: mutations before it are
                // fenced off by the snapshot, mutations after it land on the
                // fresh generation. Emit the pending deltas first.
                let register = if events.is_empty() {
                    // A clear that opens the batch carries the registration
                    // itself; a snapshot may share a request with one.
                    std::mem::take(&mut register_pending)
                } else {
                    // The registration has to ride the batch's *first* request,
                    // which is the delta segment below. Leaving it for the
                    // snapshot would send it one request late: a reporter KVCM
                    // has forgotten would fail that delta and lose the batch.
                    if register_pending {
                        events.insert(0, node_register_event(mediums));
                        register_pending = false;
                    }
                    false
                };
                if !events.is_empty() {
                    segments.push(TranslatedSegment::Delta(std::mem::take(&mut events)));
                }
                segments.push(TranslatedSegment::Clear { register });
            }
            Ok(ExternalKvActionType::ActionUnknown) | Err(_) => {}
        }
    }
    if register_pending {
        // Nothing in this batch is forwardable, but the reporter still has to
        // be registered (the batch that discovered it owes KVCM that).
        events.insert(0, node_register_event(mediums));
    }
    if !events.is_empty() {
        segments.push(TranslatedSegment::Delta(events));
    }
    segments
}

/// The outcome a KVCM response header carries.
enum HeaderOutcome {
    Ok,
    Failed { code: ErrorCode, message: String },
}

fn header_outcome(header: Option<&CommonResponseHeader>) -> HeaderOutcome {
    let failed = |code, message| HeaderOutcome::Failed { code, message };
    let Some(header) = header else {
        return failed(
            ErrorCode::UnknownError,
            "response is missing its header".to_string(),
        );
    };
    let Some(status) = header.status.as_ref() else {
        return failed(
            ErrorCode::UnknownError,
            "response header is missing its status".to_string(),
        );
    };
    let code = ErrorCode::try_from(status.code).unwrap_or(ErrorCode::UnknownError);
    if matches!(code, ErrorCode::Ok) {
        HeaderOutcome::Ok
    } else {
        HeaderOutcome::Failed {
            code,
            message: status.message.clone(),
        }
    }
}

/// Maps a manager response header into a `Result`. `INVALID_ARGUMENT` and
/// `DUPLICATE_ENTITY` stay loud contract errors, and permanent configuration
/// faults become `FAILED_PRECONDITION` so the bridge exits instead of
/// reconnecting forever on a typo'd instance id; every other code, including
/// `NODE_NOT_REGISTERED`, is transient.
fn check_header(header: Option<&CommonResponseHeader>, what: &str) -> Result<(), Status> {
    match header_outcome(header) {
        HeaderOutcome::Ok => Ok(()),
        HeaderOutcome::Failed { code, message } => Err(match code {
            ErrorCode::InvalidArgument => {
                Status::invalid_argument(format!("KVCM rejected {what}: {message}"))
            }
            ErrorCode::DuplicateEntity => Status::failed_precondition(format!(
                "KVCM {what}: entity already registered with different configuration: {message}"
            )),
            ErrorCode::InstanceNotExist
            | ErrorCode::Unsupported
            | ErrorCode::ReachMaxEntityCapacity => Status::failed_precondition(format!(
                "KVCM {what} failed on a permanent configuration fault: {code:?}: {message}"
            )),
            code => Status::unavailable(format!("KVCM {what} failed: {code:?}: {message}")),
        }),
    }
}

/// `(worker_id, address, matched blocks)` for one host match: the worker must be
/// answerable (see [`batch_is_kvcm_eligible`]) with a non-empty
/// router-facing address, and the prefix is clamped to the query length.
fn prefix_entry(
    host: HostCacheMatch,
    blocks_read: u32,
    record: &WorkerRecord,
) -> Option<(String, String, u32)> {
    if !record.kvcm_eligible || record.address.is_empty() {
        return None;
    }
    let matched = u32::try_from(host.local).ok()?.min(blocks_read);
    (matched > 0).then(|| (host.host_ip_port, record.address.clone(), matched))
}

/// Router-facing bookkeeping per worker, refreshed by every apply batch.
#[derive(Debug, Default, Clone)]
struct WorkerRecord {
    address: String,
    /// Whether a `NODE_REGISTER` for this reporter has been accepted. The flag
    /// flips only on a successful report carrying one: a failed first batch must
    /// not burn the registration, and a liveness cleanup makes the manager
    /// forget it.
    node_registered: bool,
    /// Sticky: once a batch makes the worker unanswerable by whole-block
    /// matching (see [`batch_is_kvcm_eligible`]), it stays excluded — the
    /// placements KVCM already holds cannot be un-reported.
    kvcm_eligible: bool,
}

struct Inner {
    client: MetaServiceClient<Channel>,
    config: KvcmBackendConfig,
    mediums: Vec<String>,
    /// Router-facing record per worker, refreshed by every apply batch: the
    /// query side resolves KVCM reporter ids back into addresses here.
    workers: RwLock<HashMap<String, WorkerRecord>>,
    instance_registered: AtomicBool,
    trace: AtomicU64,
}

impl Inner {
    fn next_trace(&self, what: &str) -> String {
        format!(
            "sgl-kv-indexer-{what}-{}",
            self.trace.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn workers_read(
        &self,
    ) -> Result<std::sync::RwLockReadGuard<'_, HashMap<String, WorkerRecord>>, Status> {
        self.workers
            .read()
            .map_err(|_| Status::internal("KVCM backend workers map lock poisoned"))
    }

    fn set_node_registered(&self, host: &str, registered: bool) {
        if let Ok(mut workers) = self.workers.write() {
            if let Some(record) = workers.get_mut(host) {
                record.node_registered = registered;
            }
        }
    }

    /// One `ReportEvent` on the wire, unclassified: the delta path and the
    /// flush path disagree on what a failure means (deltas fail the batch,
    /// a rate-limited flush must not), so only the transport lives here.
    async fn report_event_response(
        &self,
        host: &str,
        events: Vec<EventItem>,
        timeout: Duration,
    ) -> Result<ReportEventResponse, Status> {
        let mut client = self.client.clone();
        let mut request = Request::new(ReportEventRequest {
            trace_id: self.next_trace("apply"),
            instance_id: self.config.instance_id.clone(),
            host_ip_port: host.to_string(),
            events,
            storage_type: self.config.storage_type as i32,
        });
        request.set_timeout(timeout);
        let response = tokio::time::timeout(timeout, client.report_event(request))
            .await
            .map_err(|_| Status::deadline_exceeded("KVCM ReportEvent timed out"))??;
        Ok(response.into_inner())
    }

    /// Forwards one `ReportEvent` and maintains the reporter's registration
    /// flag: success carrying `NODE_REGISTER` marks it registered, and a
    /// `NODE_NOT_REGISTERED` failure resets it so the next report re-registers.
    async fn report_event_checked(
        &self,
        host: &str,
        events: Vec<EventItem>,
        timeout: Duration,
    ) -> Result<(), Status> {
        let registered_node = carries_node_register(&events);
        let has_delta = carries_delta(&events);
        let response = self.report_event_response(host, events, timeout).await?;
        self.classify_report_response(host, &response, registered_node, has_delta)
    }

    /// Turns one `ReportEvent` response into the status the caller should see,
    /// and keeps the reporter's registration flag in step. Shared by the delta
    /// and flush paths: they differ only in what they do with a failure.
    fn classify_report_response(
        &self,
        host: &str,
        response: &ReportEventResponse,
        carried_register: bool,
        carried_delta: bool,
    ) -> Result<(), Status> {
        if let HeaderOutcome::Failed {
            code: ErrorCode::NodeNotRegistered,
            ..
        } = header_outcome(response.header.as_ref())
        {
            self.set_node_registered(host, false);
        }
        if response.snapshot_required {
            // A lifecycle start, not a fault: a request carrying deltas is
            // what creates the version KVCM is asking about, while a beat from
            // a reporter that never wrote one is only worth a debug line. This
            // backend holds no placement state and cannot reconcile either way.
            if carried_delta {
                tracing::info!(
                    host,
                    "KVCM has no committed snapshot for this reporter; it stays delta-only"
                );
            } else {
                tracing::debug!(
                    host,
                    "KVCM still has no committed snapshot for this reporter"
                );
            }
        }
        // Header first, then items: one failure, one classification.
        check_header(response.header.as_ref(), "ReportEvent")?;
        if !response.item_results.is_empty() {
            // A structurally invalid event is a contract violation: report it
            // as INVALID_ARGUMENT so the bridge exits instead of reconnecting
            // and re-sending the same bad batch forever.
            let invalid = response
                .item_results
                .contains(&(ErrorCode::InvalidArgument as i32));
            let status = |code: tonic::Code, what: &str| {
                Status::new(
                    code,
                    format!(
                        "KVCM ReportEvent partially failed ({what}): item results {:?}",
                        response.item_results
                    ),
                )
            };
            return Err(if invalid {
                status(tonic::Code::InvalidArgument, "invalid event")
            } else {
                status(tonic::Code::Internal, "transient")
            });
        }
        if carried_register {
            self.set_node_registered(host, true);
        }
        Ok(())
    }

    /// Clears the reporter with an empty all-medium snapshot. Snapshot races
    /// retry within the apply budget and a forgotten reporter re-registers.
    /// Rate limiting skips the flush with a warning: the cooldown outlasts the
    /// budget, and failing the batch would drop its remaining deltas on reconnect.
    async fn report_flush_snapshot(
        &self,
        host: &str,
        with_register: bool,
        deadline: tokio::time::Instant,
    ) -> Result<(), Status> {
        const ATTEMPTS: usize = 3;
        const IN_PROGRESS_BACKOFF: Duration = Duration::from_millis(100);
        let mut register = with_register;
        for attempt in 1..=ATTEMPTS {
            let mut events = Vec::with_capacity(2);
            if register {
                events.push(node_register_event(&self.mediums));
            }
            events.push(block_snapshot_event());
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err(Status::deadline_exceeded(
                    "KVCM apply budget exhausted before the flush snapshot was sent",
                ));
            }
            let response = self.report_event_response(host, events, remaining).await?;
            let outcome = header_outcome(response.header.as_ref());
            // KVCM answers a request-level failure in the header alone, and a
            // per-item failure in both the header (naming the same code) and
            // `item_results`. A header naming a different fault means this is
            // not our code, whatever the item list says.
            let failed_with = |code: ErrorCode| match &outcome {
                HeaderOutcome::Failed { code: found, .. } => *found == code,
                HeaderOutcome::Ok => response.item_results.contains(&(code as i32)),
            };
            if matches!(outcome, HeaderOutcome::Ok) && response.item_results.is_empty() {
                if register {
                    self.set_node_registered(host, true);
                }
                tracing::info!(
                    host,
                    commit = %response.committed_snapshot_version,
                    report_tiers = self.config.report_tiers.len(),
                    "CLEAR_ALL_AT_TIER applied as an empty BLOCK_SNAPSHOT: every placement this reporter owns on the channel is fenced"
                );
                return Ok(());
            }
            if failed_with(ErrorCode::SnapshotRateLimited) {
                // Dropped on purpose: see the doc comment. The flush is a
                // best-effort improvement over a stale answer, not a promise
                // worth losing the rest of the batch for.
                tracing::warn!(
                    host,
                    retry_after_ms = response.retry_after_ms,
                    report_tiers = self.config.report_tiers.len(),
                    "flush dropped, placements stay: KVCM rate-limited the snapshot; a later clear retries"
                );
                return Ok(());
            }
            if failed_with(ErrorCode::NodeNotRegistered) {
                // KVCM forgot the reporter: re-register on the retry rather
                // than leaving the flush to the next batch.
                self.set_node_registered(host, false);
                register = true;
                if attempt < ATTEMPTS {
                    continue;
                }
                return self.classify_report_response(host, &response, register, true);
            }
            if failed_with(ErrorCode::SnapshotInProgress) && attempt < ATTEMPTS {
                tokio::time::sleep(IN_PROGRESS_BACKOFF * attempt as u32).await;
                continue;
            }
            // Not a flush-specific outcome: let the delta path's classification
            // decide, so the batch fails exactly as it would for a delta.
            return self.classify_report_response(host, &response, register, true);
        }
        // Every branch above returns on the final attempt; this keeps the
        // signature total without inventing a panic path.
        Err(Status::unavailable(
            "KVCM reported a snapshot in progress on every flush attempt",
        ))
    }

    async fn get_host_cache_state(
        &self,
        hashes: &[i64],
    ) -> Result<GetHostCacheStateResponse, Status> {
        let mut client = self.client.clone();
        let mut request = Request::new(GetHostCacheStateRequest {
            trace_id: self.next_trace("query"),
            instance_id: self.config.instance_id.clone(),
            query_type: if self.config.hybrid_mamba {
                QueryType::QtPrefixMatchWithMamba as i32
            } else {
                QueryType::QtPrefixMatch as i32
            },
            block_cache_keys: hashes.to_vec(),
            medium: self.mediums.clone(),
            p2p_host_count: 0,
        });
        request.set_timeout(self.config.query_timeout);
        let response = tokio::time::timeout(
            self.config.query_timeout,
            client.get_host_cache_state(request),
        )
        .await
        .map_err(|_| Status::deadline_exceeded("KVCM GetHostCacheState timed out"))??;
        let response = response.into_inner();
        check_header(response.header.as_ref(), "GetHostCacheState")?;
        Ok(response)
    }

    /// One-shot `RegisterInstance` when auto-registration is configured. It runs
    /// on the apply budget (a setup call, not an answer), concurrent cold-start
    /// calls may each send one, and the flag short-circuits the rest.
    async fn register_instance(&self) -> Result<(), Status> {
        let Some(auto) = &self.config.auto_register else {
            return Ok(());
        };
        if self.instance_registered.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut client = self.client.clone();
        let mut request = Request::new(RegisterInstanceRequest {
            trace_id: self.next_trace("register"),
            instance_group: auto.instance_group.clone(),
            instance_id: self.config.instance_id.clone(),
            block_size: auto.block_size as i32,
            location_spec_infos: SPEC_NAMES
                .iter()
                .map(|&name| LocationSpecInfo {
                    name: name.to_string(),
                    size: 0,
                })
                .collect(),
            model_deployment: Some(ModelDeployment {
                model_name: auto.model_name.clone(),
                dtype: auto.dtype.clone(),
                ..Default::default()
            }),
            location_spec_groups: Vec::new(),
            default_query_type: QueryType::QtPrefixMatch as i32,
        });
        request.set_timeout(self.config.apply_timeout);
        let response =
            tokio::time::timeout(self.config.apply_timeout, client.register_instance(request))
                .await
                .map_err(|_| Status::deadline_exceeded("KVCM RegisterInstance timed out"))??;
        check_header(response.into_inner().header.as_ref(), "RegisterInstance")?;
        self.instance_registered.store(true, Ordering::Release);
        Ok(())
    }
}

/// A [`KvIndexerBackend`] backed by a KVCM MetaService.
pub struct KvcmIndexerBackend {
    inner: Arc<Inner>,
}

impl fmt::Debug for KvcmIndexerBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvcmIndexerBackend")
            .field("instance_id", &self.inner.config.instance_id)
            .field("storage_type", &self.inner.config.storage_type)
            .field("report_tiers", &self.inner.config.report_tiers)
            .finish_non_exhaustive()
    }
}

impl KvcmIndexerBackend {
    /// Connects lazily; a misconfigured endpoint is rejected up front (see
    /// [`parse_endpoint`]) rather than failing every RPC later.
    pub fn new(config: KvcmBackendConfig) -> Result<Self, crate::InvalidEndpoint> {
        let endpoint = parse_endpoint(&config.endpoint)?;
        // A non-servable report tier (SSD) silently excludes every
        // spec-declaring worker; legacy workers are unaffected. Warn at
        // startup instead of letting the first fleet look empty.
        if config
            .report_tiers
            .iter()
            .any(|tier| !tier_in_mask(SERVABLE_TIER_MASK, *tier as i32))
        {
            tracing::warn!(
                report_tiers = ?config.report_tiers,
                "report tiers outside HBM/DRAM exclude every worker that declares a cache spec from prefix answers"
            );
        }
        let mediums = config.report_mediums();
        Ok(Self {
            inner: Arc::new(Inner {
                client: MetaServiceClient::new(endpoint.connect_lazy()),
                mediums,
                workers: RwLock::new(HashMap::new()),
                instance_registered: AtomicBool::new(false),
                trace: AtomicU64::new(0),
                config,
            }),
        })
    }

    /// Keeps one reporter alive per worker. The task holds a weak handle, so
    /// dropping the backend stops it; workers that stopped being answerable are
    /// skipped, since nothing is reported for them.
    fn spawn_heartbeat(&self, worker_id: String) {
        let Some(interval) = self.inner.config.heartbeat_interval else {
            return;
        };
        let inner = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                let Some(inner) = inner.upgrade() else {
                    break;
                };
                let (eligible, registered) = {
                    let Ok(workers) = inner.workers_read() else {
                        break;
                    };
                    let Some(record) = workers.get(&worker_id) else {
                        break;
                    };
                    (record.kvcm_eligible, record.node_registered)
                };
                if !eligible {
                    // Eligibility only narrows: an excluded worker never gets
                    // another report, so its heartbeat task has no work left.
                    break;
                }
                // A heartbeat that follows a forgotten registration (or a
                // failed first report) re-registers the reporter in passing.
                let mut events = Vec::new();
                if !registered {
                    events.push(node_register_event(&inner.mediums));
                }
                events.push(heartbeat_event());
                if let Err(error) = inner
                    .report_event_checked(&worker_id, events, inner.config.apply_timeout)
                    .await
                {
                    tracing::warn!(worker = %worker_id, %error, "KVCM heartbeat failed");
                }
            }
        });
    }
}

#[tonic::async_trait]
impl KvIndexerBackend for KvcmIndexerBackend {
    async fn apply_external_kv_batch(
        &self,
        request: ApplyExternalKvBatchRequest,
    ) -> Result<ApplyExternalKvBatchResponse, Status> {
        // '#' is the KVCM location-id separator; a worker id carrying it would
        // corrupt every placement the reporter ever sends.
        if request.worker_id.contains('#') {
            return Err(Status::invalid_argument(
                "worker_id must not contain '#' (KVCM location-id component)",
            ));
        }
        let (first_seen, node_registered, kvcm_eligible) = {
            let mut workers = self
                .inner
                .workers
                .write()
                .map_err(|_| Status::internal("KVCM backend workers map lock poisoned"))?;
            match workers.entry(request.worker_id.clone()) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    let record = entry.get_mut();
                    // The address is restated on every batch, so record it even
                    // when the batch translates to no events at all.
                    record.address = request.worker_address.clone();
                    (false, record.node_registered, record.kvcm_eligible)
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(WorkerRecord {
                        address: request.worker_address.clone(),
                        node_registered: false,
                        kvcm_eligible: true,
                    });
                    (true, false, true)
                }
            }
        };
        if first_seen {
            self.spawn_heartbeat(request.worker_id.clone());
        }
        self.inner.register_instance().await?;
        let batch_eligible = batch_is_kvcm_eligible(
            &request,
            &self.inner.config.report_tiers,
            self.inner.config.hybrid_mamba,
        )?;
        // Eligibility only ever narrows: once a worker is excluded it stays
        // excluded, because KVCM already holds its earlier placements.
        if kvcm_eligible && !batch_eligible {
            tracing::warn!(
                worker = %request.worker_id,
                "cache spec or component detail requires prefix rules KVCM cannot evaluate; excluding the worker from prefix answers (fail closed)"
            );
            if let Ok(mut workers) = self.inner.workers.write() {
                if let Some(record) = workers.get_mut(&request.worker_id) {
                    record.kvcm_eligible = false;
                }
            }
        }
        if !batch_eligible {
            // Nothing is reported for an excluded worker, so there is nothing
            // to forward — not even its node registration.
            return Ok(ApplyExternalKvBatchResponse::default());
        }
        let translated = translate_batch(
            &request,
            !node_registered,
            &self.inner.config.report_tiers,
            &self.inner.mediums,
            &format!(
                "{}://{}",
                storage_uri_scheme(self.inner.config.storage_type),
                reporter_uri_authority(&request.worker_address, &request.worker_id)
            ),
            self.inner.config.hybrid_mamba,
        );
        // One deadline for the whole batch: a slow KVCM must not turn four
        // chunk RPCs into four full timeouts while the bridge's own channel
        // timeout expires underneath and drops the batch.
        let deadline = tokio::time::Instant::now() + self.inner.config.apply_timeout;
        for segment in translated {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err(Status::deadline_exceeded(
                    "KVCM apply budget exhausted before all events were forwarded",
                ));
            }
            match segment {
                TranslatedSegment::Delta(events) => {
                    for chunk in events.chunks(MAX_EVENTS_PER_REPORT_EVENT) {
                        let remaining =
                            deadline.saturating_duration_since(tokio::time::Instant::now());
                        if remaining.is_zero() {
                            return Err(Status::deadline_exceeded(
                                "KVCM apply budget exhausted before all chunks were forwarded",
                            ));
                        }
                        self.inner
                            .report_event_checked(&request.worker_id, chunk.to_vec(), remaining)
                            .await?;
                    }
                }
                TranslatedSegment::Clear { register } => {
                    // Synchronous by design: the fence must be committed before
                    // the actions that follow it are sent, or they would land
                    // on the generation this clear ends.
                    self.inner
                        .report_flush_snapshot(&request.worker_id, register, deadline)
                        .await?;
                }
            }
        }
        Ok(ApplyExternalKvBatchResponse::default())
    }

    async fn match_external_kv(
        &self,
        _request: MatchExternalKvRequest,
    ) -> Result<MatchExternalKvResponse, Status> {
        Err(Status::unimplemented(
            "the KVCM backend answers prefix queries only: KVCM has no per-worker per-block placement query (use MatchExternalKvPrefix)",
        ))
    }

    /// Returns the prefix reported by `GetHostCacheState` for eligible workers.
    async fn match_external_kv_prefix(
        &self,
        request: MatchExternalKvPrefixRequest,
    ) -> Result<MatchExternalKvPrefixResponse, Status> {
        let limit = prefix_limit(request.hashes.len(), request.max_blocks);
        let hashes: Vec<i64> = request.hashes.into_iter().take(limit).collect();
        if hashes.is_empty() {
            return Ok(MatchExternalKvPrefixResponse::default());
        }
        // A prefix query can be the first thing this backend ever does, and an
        // unregistered instance is a permanent fault the router turns into a
        // 503 for every request. Registration needs nothing from a batch, so
        // the query path ensures it too; without `auto_register` the fault
        // stays, and is then a real configuration error.
        self.inner.register_instance().await?;
        let response = self.inner.get_host_cache_state(&hashes).await?;
        let blocks_read = hashes.len() as u32;
        let workers = self.inner.workers_read()?;
        let entries: Vec<(String, String, u32)> = response
            .hosts
            .into_iter()
            .filter_map(|host| {
                let record = workers.get(&host.host_ip_port)?;
                prefix_entry(host, blocks_read, record)
            })
            .collect();
        Ok(assemble_prefix_response(entries, blocks_read))
    }

    /// Hit counting is tied to `MatchExternalKv`, which this backend does not
    /// answer; the diagnostic counters stay empty rather than invented.
    async fn get_external_kv_hit_counts(
        &self,
        _request: GetExternalKvHitCountsRequest,
    ) -> Result<GetExternalKvHitCountsResponse, Status> {
        Ok(GetExternalKvHitCountsResponse::default())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::net::SocketAddr;
    use std::sync::Mutex;

    use tonic::transport::Server;
    use tonic::Response;

    use super::*;
    use crate::kvcm_pb::meta_service_server::{MetaService, MetaServiceServer};
    use crate::kvcm_pb::{RegisterInstanceResponse, Status as KvcmStatus};
    use crate::pb::ExternalKvAction;

    type PlacementMap = HashMap<(String, String, i64), BTreeSet<String>>;

    #[derive(Clone, Default)]
    struct TestKvcmService {
        placements: Arc<Mutex<PlacementMap>>,
    }

    impl TestKvcmService {
        fn ok_header() -> Option<CommonResponseHeader> {
            Some(CommonResponseHeader {
                status: Some(KvcmStatus {
                    code: ErrorCode::Ok as i32,
                    message: String::new(),
                }),
                request_id: String::new(),
                tracer_result: String::new(),
            })
        }
    }

    #[tonic::async_trait]
    impl MetaService for TestKvcmService {
        async fn register_instance(
            &self,
            _request: Request<RegisterInstanceRequest>,
        ) -> Result<Response<RegisterInstanceResponse>, Status> {
            Ok(Response::new(RegisterInstanceResponse {
                header: Self::ok_header(),
                storage_configs: String::new(),
                extra_info: String::new(),
            }))
        }

        async fn report_event(
            &self,
            request: Request<ReportEventRequest>,
        ) -> Result<Response<ReportEventResponse>, Status> {
            let req = request.into_inner();
            let mut placements = self.placements.lock().unwrap();
            for event in &req.events {
                match event.event_params.as_ref() {
                    Some(event_item::EventParams::BlockAdd(add)) => {
                        let key: i64 = add.block_key.parse().unwrap();
                        let entry = placements
                            .entry((req.host_ip_port.clone(), add.medium.clone(), key))
                            .or_default();
                        for spec in &add.specs {
                            entry.insert(spec.name.clone());
                        }
                    }
                    Some(event_item::EventParams::BlockDelete(del)) => {
                        let key: i64 = del.block_key.parse().unwrap();
                        let k = (req.host_ip_port.clone(), del.medium.clone(), key);
                        if let Some(specs) = placements.get_mut(&k) {
                            for name in &del.spec_names {
                                specs.remove(name);
                            }
                            if specs.is_empty() {
                                placements.remove(&k);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(Response::new(ReportEventResponse {
                header: Self::ok_header(),
                item_results: Vec::new(),
                committed_snapshot_version: "1".to_string(),
                retry_after_ms: 0,
                snapshot_required: false,
                extra_info: String::new(),
            }))
        }

        async fn get_host_cache_state(
            &self,
            request: Request<GetHostCacheStateRequest>,
        ) -> Result<Response<GetHostCacheStateResponse>, Status> {
            let req = request.into_inner();
            let placements = self.placements.lock().unwrap();
            let mamba_mode = req.query_type == QueryType::QtPrefixMatchWithMamba as i32;
            let all_hosts: BTreeSet<String> =
                placements.keys().map(|(h, _, _)| h.clone()).collect();
            let mut hosts = Vec::new();
            for host in all_hosts {
                let mut full_prefix = 0i64;
                let mut mamba_prefix = 0i64;
                for (idx, key) in req.block_cache_keys.iter().copied().enumerate() {
                    let mut combined = BTreeSet::new();
                    for ((h, medium, k), specs) in placements.iter() {
                        if h == &host
                            && *k == key
                            && (req.medium.is_empty() || req.medium.iter().any(|m| m == medium))
                        {
                            combined.extend(specs.iter().map(String::as_str));
                        }
                    }
                    if !combined.contains(SPEC_FULL) {
                        break;
                    }
                    full_prefix = (idx + 1) as i64;
                    if combined.contains(SPEC_MAMBA) {
                        mamba_prefix = (idx + 1) as i64;
                    }
                }
                let matched = if mamba_mode {
                    mamba_prefix
                } else {
                    full_prefix
                };
                if matched > 0 {
                    hosts.push(HostCacheMatch {
                        host_ip_port: host,
                        local: matched,
                        p2p_1_fetch: 0,
                        p2p_1_total_match: matched,
                    });
                }
            }
            Ok(Response::new(GetHostCacheStateResponse {
                header: Self::ok_header(),
                hosts,
            }))
        }
    }

    async fn start_test_kvcm() -> (String, tokio::task::JoinHandle<()>) {
        let addr: SocketAddr = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let svc = MetaServiceServer::new(TestKvcmService::default());
        let handle = tokio::spawn(async move {
            Server::builder()
                .add_service(svc)
                .serve(addr)
                .await
                .unwrap();
        });
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                return (format!("http://{addr}"), handle);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("test kvcm failed to start on {addr}");
    }

    fn hybrid_mamba_batch(
        worker_id: &str,
        worker_address: &str,
        tier_mask: u32,
        actions: Vec<ExternalKvAction>,
    ) -> ApplyExternalKvBatchRequest {
        ApplyExternalKvBatchRequest {
            worker_id: worker_id.to_string(),
            worker_address: worker_address.to_string(),
            seq: 1,
            actions,
            cache_spec: Some(WorkerCacheSpec {
                version: 1,
                components: COMPONENT_FULL | COMPONENT_MAMBA,
                full_tier_mask: tier_mask,
                swa_tier_mask: 0,
                mamba_tier_mask: tier_mask,
                swa_window_tokens: 0,
            }),
        }
    }

    fn placement_action(tier: TierType, hashes: &[i64], masks: &[u32]) -> ExternalKvAction {
        ExternalKvAction {
            r#type: ExternalKvActionType::ActionReportPlacement as i32,
            tier: tier as i32,
            hashes: hashes.to_vec(),
            component_masks: masks.to_vec(),
            block_sizes: vec![64; hashes.len()],
            parent_block_hash: None,
        }
    }

    #[test]
    fn hybrid_mamba_translates_mamba_only_mask_with_full_withdrawal() {
        let req = hybrid_mamba_batch(
            "w1",
            "http://10.0.0.1:8000",
            1 << (TierType::TierHbm as i32),
            vec![placement_action(
                TierType::TierHbm,
                &[42],
                &[COMPONENT_MAMBA],
            )],
        );
        let mediums = vec!["hbm".to_string()];

        // Under hybrid_mamba, a MAMBA-only snapshot must withdraw stale "full"
        // and report "mamba".
        let segments = translate_batch(
            &req,
            false,
            &[TierType::TierHbm],
            &mediums,
            "event_report://10.0.0.1:8000",
            true,
        );
        assert_eq!(segments.len(), 1);
        let TranslatedSegment::Delta(events) = &segments[0] else {
            panic!("expected delta segment");
        };
        assert_eq!(events.len(), 2);
        match events[0].event_params.as_ref() {
            Some(event_item::EventParams::BlockDelete(del)) => {
                assert_eq!(del.block_key, "42");
                assert_eq!(del.medium, "hbm");
                assert_eq!(del.spec_names, vec![SPEC_FULL.to_string()]);
            }
            other => panic!("expected BlockDelete for stale full, got {other:?}"),
        }
        match events[1].event_params.as_ref() {
            Some(event_item::EventParams::BlockAdd(add)) => {
                assert_eq!(add.block_key, "42");
                assert_eq!(add.medium, "hbm");
                let names: Vec<&str> = add.specs.iter().map(|s| s.name.as_str()).collect();
                assert_eq!(names, vec![SPEC_MAMBA]);
            }
            other => panic!("expected BlockAdd for mamba, got {other:?}"),
        }

        // Under non-hybrid whole-block matching, a mask without FULL stays dropped.
        let non_mamba = translate_batch(
            &req,
            false,
            &[TierType::TierHbm],
            &mediums,
            "event_report://10.0.0.1:8000",
            false,
        );
        assert!(non_mamba.is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hybrid_mamba_mamba_only_update_withdraws_full_and_shrinks_prefix() {
        let (endpoint, handle) = start_test_kvcm().await;
        let mut cfg = KvcmBackendConfig::new(endpoint, "inst-mamba-evict");
        cfg.report_tiers = vec![TierType::TierHbm];
        cfg.hybrid_mamba = true;
        cfg.heartbeat_interval = None;
        let backend = KvcmIndexerBackend::new(cfg).unwrap();
        let hbm_mask = 1 << (TierType::TierHbm as i32);

        backend
            .apply_external_kv_batch(hybrid_mamba_batch(
                "w1",
                "http://10.0.0.1:8000",
                hbm_mask,
                vec![placement_action(
                    TierType::TierHbm,
                    &[10, 20],
                    &[
                        COMPONENT_FULL | COMPONENT_MAMBA,
                        COMPONENT_FULL | COMPONENT_MAMBA,
                    ],
                )],
            ))
            .await
            .unwrap();

        let before = backend
            .match_external_kv_prefix(MatchExternalKvPrefixRequest {
                hashes: vec![10, 20],
                max_blocks: 0,
            })
            .await
            .unwrap();
        assert_eq!(before.best_prefix_blocks, 2);

        // Evicting FULL while MAMBA stays resident reports a MAMBA-only snapshot
        // for block 20; KVCM must withdraw "full" so the prefix shrinks to 1.
        backend
            .apply_external_kv_batch(hybrid_mamba_batch(
                "w1",
                "http://10.0.0.1:8000",
                hbm_mask,
                vec![placement_action(
                    TierType::TierHbm,
                    &[20],
                    &[COMPONENT_MAMBA],
                )],
            ))
            .await
            .unwrap();

        let after = backend
            .match_external_kv_prefix(MatchExternalKvPrefixRequest {
                hashes: vec![10, 20],
                max_blocks: 0,
            })
            .await
            .unwrap();
        assert_eq!(after.best_prefix_blocks, 1);
        assert_eq!(after.matches.len(), 1);
        assert_eq!(after.matches[0].matched_prefix_blocks, 1);

        handle.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hybrid_mamba_split_tier_full_and_mamba_matches_prefix() {
        let (endpoint, handle) = start_test_kvcm().await;
        let mut cfg = KvcmBackendConfig::new(endpoint, "inst-mamba-split");
        cfg.report_tiers = vec![TierType::TierHbm, TierType::TierDram];
        cfg.hybrid_mamba = true;
        cfg.heartbeat_interval = None;
        let backend = KvcmIndexerBackend::new(cfg).unwrap();
        let both_tiers = (1 << (TierType::TierHbm as i32)) | (1 << (TierType::TierDram as i32));

        // Block 10 holds FULL on DRAM and MAMBA on HBM; block 20 holds MAMBA only.
        backend
            .apply_external_kv_batch(hybrid_mamba_batch(
                "w1",
                "http://10.0.0.1:8000",
                both_tiers,
                vec![
                    placement_action(TierType::TierDram, &[10], &[COMPONENT_FULL]),
                    placement_action(
                        TierType::TierHbm,
                        &[10, 20],
                        &[COMPONENT_MAMBA, COMPONENT_MAMBA],
                    ),
                ],
            ))
            .await
            .unwrap();

        let resp = backend
            .match_external_kv_prefix(MatchExternalKvPrefixRequest {
                hashes: vec![10, 20],
                max_blocks: 0,
            })
            .await
            .unwrap();
        assert_eq!(resp.best_prefix_blocks, 1);
        assert_eq!(resp.matches.len(), 1);
        assert_eq!(resp.matches[0].matched_prefix_blocks, 1);

        handle.abort();
    }
}
