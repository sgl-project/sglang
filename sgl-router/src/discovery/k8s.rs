// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes EndpointSlice discovery backend.
//!
//! Watches `EndpointSlice` resources by label selector in the configured
//! namespace, diffing against in-memory state and emitting
//! [`DiscoveryEvent`]s for the worker manager.

use crate::config::{K8sDiscoveryConfig, K8sDiscoveryMode};
use crate::discovery::{DiscoveryEvent, WorkerId, WorkerMode, WorkerSpec};
use anyhow::{Context, Result};
use futures::{Stream, StreamExt};
use k8s_openapi::api::discovery::v1::{Endpoint, EndpointSlice};
use kube::{api::Api, runtime::watcher, Client};
use std::collections::{BTreeMap, HashMap, HashSet};
use tokio::sync::mpsc;

mod peers;

pub use peers::{peer_address_family, spawn_peer_watch, AddressFamily};

/// Decide which [`WorkerMode`] an `EndpointSlice` should be assigned, based
/// on the configured discovery mode.
///
/// * `Plain` mode — every slice yields `Some(WorkerMode::Plain)`. The
///   server-side label selector has already filtered to the right set.
/// * `PD` mode — the slice's labels are matched against `prefill_selector`
///   and `decode_selector` (in that order). Returns `Some(Prefill)` /
///   `Some(Decode)` on the first match, `None` if neither matches.  The
///   server-side watch in PD mode is unfiltered (label selectors for the
///   two roles may not be mergeable into one Kubernetes selector), so this
///   client-side classification is the gate that drops irrelevant slices.
fn classify_mode(es: &EndpointSlice, mode: &K8sDiscoveryMode) -> Option<WorkerMode> {
    match mode {
        K8sDiscoveryMode::Plain { .. } => Some(WorkerMode::Plain),
        K8sDiscoveryMode::PdDisaggregation {
            prefill_selector,
            decode_selector,
        } => {
            let labels = es.metadata.labels.as_ref().cloned().unwrap_or_default();
            if labels_match_selector(&labels, prefill_selector) {
                Some(WorkerMode::Prefill)
            } else if labels_match_selector(&labels, decode_selector) {
                Some(WorkerMode::Decode)
            } else {
                None
            }
        }
    }
}

/// Match a Kubernetes label set against a comma-separated equality
/// selector like `"app=sglang,role=prefill"`.
///
/// Supports the equality-based subset of the K8s label-selector grammar:
/// `key=value` (and the alias `key==value`). Set-based operators (`in`,
/// `not in`, presence tests) are not supported — fall back to the
/// server-side selector in plain mode if you need them.
fn labels_match_selector(labels: &BTreeMap<String, String>, selector: &str) -> bool {
    for term in selector.split(',') {
        let term = term.trim();
        if term.is_empty() {
            continue;
        }
        // Accept both `=` and `==` for equality.
        let (key, expected) = if let Some((k, v)) = term.split_once("==") {
            (k.trim(), v.trim())
        } else if let Some((k, v)) = term.split_once('=') {
            (k.trim(), v.trim())
        } else {
            // Set-based or presence-only term — not supported here.
            return false;
        };
        match labels.get(key) {
            Some(v) if v == expected => {}
            _ => return false,
        }
    }
    true
}

/// A slice's PD version group: the configured label's value, inherited from its
/// Service. A missing or empty label yields `None`, its own group.
fn version_group(es: &EndpointSlice, label: Option<&str>) -> Option<String> {
    let group = es.metadata.labels.as_ref()?.get(label?)?;
    (!group.is_empty()).then(|| group.clone())
}

/// The slice port that carries the worker API, plus a warning when the choice
/// is a guess or impossible.
///
/// The EndpointSlice controller sorts `ports` by a hash of each port, not in
/// Service spec order, so with several ports `ports[0]` can be any of them.
///
/// - `port_name` set: the port of that name. A slice with exactly one port
///   uses it whatever its name (there is nothing to choose between), and a
///   slice with no ports uses `30000`, as without a name. Otherwise
///   `None`: the slice registers no workers rather than guessing.
/// - `port_name` unset: `ports[0]`, defaulting to `30000` if absent, with a
///   warning when the slice has more than one port.
fn worker_port(es: &EndpointSlice, port_name: Option<&str>) -> (Option<i32>, Option<String>) {
    let ports = es.ports.as_deref().unwrap_or_default();
    let listed = || {
        ports
            .iter()
            .map(|p| {
                let number = p.port.map_or_else(|| "?".to_string(), |n| n.to_string());
                format!("{}={number}", p.name.as_deref().unwrap_or("<unnamed>"))
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let Some(name) = port_name else {
        let port = ports.first().and_then(|p| p.port).unwrap_or(30000);
        let warning = (ports.len() > 1).then(|| {
            format!(
                "EndpointSlice has several ports ({}); using the first, {port}, which is \
                 not necessarily the first in the Service; set --service-discovery-port-name",
                listed()
            )
        });
        return (Some(port), warning);
    };
    let named = ports
        .iter()
        .find(|p| p.name.as_deref() == Some(name))
        .and_then(|p| p.port);
    let port = match (named, ports) {
        (Some(port), _) => Some(port),
        (None, [only]) => only.port,
        // No ports at all: the same 30000 default as without a name.
        (None, []) => Some(30000),
        _ => None,
    };
    let warning = port.is_none().then(|| {
        format!(
            "EndpointSlice has no usable port named {name:?} (ports: {}); its endpoints \
             are not registered",
            listed()
        )
    });
    (port, warning)
}

/// Convert an `EndpointSlice` into a list of [`WorkerSpec`]s with the
/// supplied [`WorkerMode`].
///
/// Skips endpoints whose `conditions.ready` is explicitly `Some(false)`.
/// Per the EndpointSlice API spec, `conditions.ready = None` (absent) means
/// the endpoint should be considered ready.
///
/// The worker URL is `http://<addr>:<port>`; see [`worker_port`] for how the
/// port is chosen.
///
/// The [`WorkerId`] is `{ns}/{uid}` where `uid` is the pod's K8s UID
/// from `endpoint.target_ref.uid`. Pod UIDs are globally unique per
/// pod incarnation, so when a pod dies and a new pod gets the same IP
/// (kubelet IP reuse on a busy podCIDR), the router sees a fresh
/// `WorkerId` and emits a clean Removed→Added cycle — old breaker /
/// active-load state is shed instead of being mis-applied to the new
/// pod. For manually-created EndpointSlices that lack `target_ref`
/// (rare in real clusters but common in unit tests), falls back to
/// `{ns}/{slice_name}/{addr}:{port}`.
///
/// `model_ids` is intentionally left empty — model membership is resolved
/// by the worker manager via `/server_info` introspection after the
/// `Added` event is emitted.
fn extract_workers(
    es: &EndpointSlice,
    mode: WorkerMode,
    port_name: Option<&str>,
) -> Vec<WorkerSpec> {
    let Some(port) = worker_port(es, port_name).0 else {
        return Vec::new();
    };

    let ns = es.metadata.namespace.as_deref().unwrap_or("");
    let slice_name = es.metadata.name.as_deref().unwrap_or("");

    let mut out = Vec::new();
    for ep in es.endpoints.iter() {
        if !endpoint_ready(ep) {
            continue;
        }
        let pod_uid: Option<&str> = ep.target_ref.as_ref().and_then(|r| r.uid.as_deref());
        for addr in &ep.addresses {
            let host = if es.address_type == "IPv6" {
                format!("[{addr}]")
            } else {
                addr.clone()
            };
            let url = format!("http://{host}:{port}");
            let id = match pod_uid {
                Some(uid) => WorkerId(format!("{ns}/{uid}")),
                None => WorkerId(format!("{ns}/{slice_name}/{addr}:{port}")),
            };
            // bootstrap_port stays `None` here on purpose. The final
            // `WorkerMode` and the bootstrap port are both filled in by
            // the worker manager from each worker's `/server_info`
            // body (`disaggregation_mode` + `disaggregation_bootstrap_port`,
            // both fields on SGLang's ServerArgs and already surfaced
            // via `**asdict(server_args)` in the response). EndpointSlice
            // carries neither, but doesn't need to — see
            // `src/workers/introspect.rs` for the extraction and
            // `register_one` in `src/workers/manager.rs` for the override.
            out.push(WorkerSpec {
                id,
                url,
                mode,
                model_ids: Vec::new(),
                services: es
                    .metadata
                    .labels
                    .as_ref()
                    .and_then(|labels| labels.get("kubernetes.io/service-name"))
                    .filter(|service| !ns.is_empty() && !service.is_empty())
                    .map(|service| format!("{ns}/{service}"))
                    .into_iter()
                    .collect(),
                ..Default::default()
            });
        }
    }
    out
}

/// Per the EndpointSlice API, an absent `conditions.ready` means ready.
fn endpoint_ready(ep: &Endpoint) -> bool {
    ep.conditions.as_ref().and_then(|c| c.ready).unwrap_or(true)
}

/// Spawn the k8s discovery task.
///
/// Connects to the cluster via `KUBECONFIG` / in-cluster service account,
/// then watches `EndpointSlice` resources in `cfg.namespace`. Diffs against
/// in-memory state and emits [`DiscoveryEvent`]s to `tx`.
///
/// In plain mode the configured `label_selector` is pushed to the server
/// side; in PD mode the watch is unfiltered and per-slice classification
/// happens client-side via `classify_mode`.
///
/// Stable per-slice key.
///
/// Uses `metadata.uid` when present (the normal case in a real cluster), and
/// falls back to `{ns}/{name}` for slices without a UID (rare: CR shims,
/// tests, certain fake/in-memory backends).  The fallback is unique per slice
/// because EndpointSlice names are unique within a namespace.
fn slice_key(es: &EndpointSlice) -> String {
    if let Some(uid) = es.metadata.uid.as_deref() {
        if !uid.is_empty() {
            return uid.to_string();
        }
    }
    let ns = es.metadata.namespace.as_deref().unwrap_or("");
    let name = es.metadata.name.as_deref().unwrap_or("");
    format!("{ns}/{name}")
}

/// Send all `Added` / `Removed` / `ModeChanged` events that bring the
/// consumer from `prev_union` to the recomputed union of `per_slice`.
///
/// Returns `Err` on the first send failure (consumer dropped); the caller is
/// expected to exit the watcher loop.  Updates `prev_union` in place to the
/// new union on success.
async fn emit_diff(
    tx: &mpsc::Sender<DiscoveryEvent>,
    per_slice: &HashMap<String, HashMap<WorkerId, WorkerSpec>>,
    prev_union: &mut HashMap<WorkerId, WorkerSpec>,
) -> Result<(), mpsc::error::SendError<DiscoveryEvent>> {
    // A pod can be selected by several Services or temporarily appear in
    // overlapping slices. Keep every membership until its last slice leaves.
    let mut union: HashMap<WorkerId, WorkerSpec> = HashMap::new();
    for (id, spec) in per_slice.values().flat_map(|slice| slice.iter()) {
        union
            .entry(id.clone())
            .and_modify(|worker| worker.services.extend(spec.services.iter().cloned()))
            .or_insert_with(|| spec.clone());
    }

    for (id, spec) in &union {
        match prev_union.get(id) {
            Some(prev) => {
                if prev.mode != spec.mode {
                    tx.send(DiscoveryEvent::ModeChanged {
                        id: id.clone(),
                        mode: spec.mode,
                    })
                    .await?;
                }
                if prev.url != spec.url
                    || prev.model_ids != spec.model_ids
                    || prev.version_group != spec.version_group
                {
                    tx.send(DiscoveryEvent::Removed { id: id.clone() }).await?;
                    tx.send(DiscoveryEvent::Added(spec.clone())).await?;
                } else if prev.services != spec.services {
                    tx.send(DiscoveryEvent::ServicesChanged {
                        id: id.clone(),
                        services: spec.services.clone(),
                    })
                    .await?;
                }
            }
            None => {
                tx.send(DiscoveryEvent::Added(spec.clone())).await?;
            }
        }
    }

    let dropped: Vec<WorkerId> = prev_union
        .keys()
        .filter(|id| !union.contains_key(id))
        .cloned()
        .collect();
    for id in dropped {
        tx.send(DiscoveryEvent::Removed { id }).await?;
    }

    *prev_union = union;
    Ok(())
}

/// Drive the event-processing loop for a stream of `watcher::Event`s.
///
/// Handles the full set of `kube` watcher events:
/// * `Init` / `InitApply` / `InitDone` — full-LIST resync.  Objects are
///   buffered until `InitDone`, then swapped in atomically.  Any slices that
///   were present before but not seen during the resync are diffed out as
///   `Removed`, which catches deletions that occurred while the watcher was
///   disconnected.
/// * `Apply` — single-object upsert into `per_slice`.
/// * `Delete` — single-object removal from `per_slice`; the diff emits
///   `Removed` for every worker that lived in that slice.
///
/// On any watcher error the kube-runtime watcher auto-restarts and emits a
/// new `Init` cycle, so the resync logic above is what reconciles state
/// after transient errors — no separate state reset is required.
///
/// The loop returns when the input stream ends (logged at WARN) or when the
/// consumer drops the receiving end of `tx` (logged at INFO).
async fn process_events<S>(
    mut stream: S,
    tx: mpsc::Sender<DiscoveryEvent>,
    mode: K8sDiscoveryMode,
    version_group_label: Option<String>,
    port_name: Option<String>,
) where
    S: Stream<Item = Result<watcher::Event<EndpointSlice>, watcher::Error>> + Unpin,
{
    let mut per_slice: HashMap<String, HashMap<WorkerId, WorkerSpec>> = HashMap::new();
    let mut prev_union: HashMap<WorkerId, WorkerSpec> = HashMap::new();
    let mut init_buffer: Option<HashMap<String, HashMap<WorkerId, WorkerSpec>>> = None;
    let mut warned: HashSet<String> = HashSet::new();

    fn workers_for_slice(
        es: &EndpointSlice,
        mode: &K8sDiscoveryMode,
        version_group_label: Option<&str>,
        port_name: Option<&str>,
        warned: &mut HashSet<String>,
    ) -> HashMap<WorkerId, WorkerSpec> {
        let Some(wm) = classify_mode(es, mode) else {
            return HashMap::new();
        };
        // Warn once per slice, and only when it has endpoints to register: the
        // controller's placeholder slice has neither endpoints nor ports.
        let key = slice_key(es);
        match worker_port(es, port_name).1 {
            Some(warning) if es.endpoints.iter().any(endpoint_ready) => {
                if warned.insert(key) {
                    tracing::warn!(
                        slice = es.metadata.name.as_deref().unwrap_or(""),
                        namespace = es.metadata.namespace.as_deref().unwrap_or(""),
                        "{warning}"
                    );
                }
            }
            Some(_) => {}
            None => {
                warned.remove(&key);
            }
        }
        let group = version_group(es, version_group_label);
        extract_workers(es, wm, port_name)
            .into_iter()
            .map(|mut w| {
                w.version_group = group.clone();
                (w.id.clone(), w)
            })
            .collect()
    }

    while let Some(event) = stream.next().await {
        let result = match event {
            Ok(watcher::Event::Init) => {
                init_buffer = Some(HashMap::new());
                Ok(())
            }
            Ok(watcher::Event::InitApply(es)) => {
                let key = slice_key(&es);
                let workers = workers_for_slice(
                    &es,
                    &mode,
                    version_group_label.as_deref(),
                    port_name.as_deref(),
                    &mut warned,
                );
                if let Some(buf) = init_buffer.as_mut() {
                    buf.insert(key, workers);
                    Ok(())
                } else {
                    // Defensive: InitApply outside an Init cycle.  Treat as Apply.
                    per_slice.insert(key, workers);
                    emit_diff(&tx, &per_slice, &mut prev_union).await
                }
            }
            Ok(watcher::Event::InitDone) => {
                if let Some(buf) = init_buffer.take() {
                    per_slice = buf;
                    // Slices gone during a watch gap never sent `Delete`.
                    warned.retain(|key| per_slice.contains_key(key));
                    emit_diff(&tx, &per_slice, &mut prev_union).await
                } else {
                    Ok(())
                }
            }
            Ok(watcher::Event::Apply(es)) => {
                let key = slice_key(&es);
                let workers = workers_for_slice(
                    &es,
                    &mode,
                    version_group_label.as_deref(),
                    port_name.as_deref(),
                    &mut warned,
                );
                per_slice.insert(key, workers);
                emit_diff(&tx, &per_slice, &mut prev_union).await
            }
            Ok(watcher::Event::Delete(es)) => {
                let key = slice_key(&es);
                warned.remove(&key);
                per_slice.remove(&key);
                emit_diff(&tx, &per_slice, &mut prev_union).await
            }
            Err(e) => {
                tracing::warn!(error = ?e, "k8s watcher error; awaiting auto-restart");
                Ok(())
            }
        };
        if result.is_err() {
            tracing::info!("k8s discovery: event channel closed; exiting watcher");
            return;
        }
    }
    tracing::warn!("k8s watcher stream ended; discovery task exiting");
}

/// An `EndpointSlice` API handle from the default client config.
///
/// An empty `namespace` means a cluster-wide watch via `Api::all(client)`.
/// `Api::namespaced(client, "")` is namespace-scoped to the empty-named
/// namespace, which is almost never what callers intend.
async fn endpoint_slice_api(namespace: &str) -> Result<Api<EndpointSlice>, kube::Error> {
    let client = Client::try_default().await?;
    Ok(if namespace.is_empty() {
        Api::all(client)
    } else {
        Api::namespaced(client, namespace)
    })
}

/// How a watched namespace appears in startup logs.
fn namespace_display(namespace: &str) -> &str {
    if namespace.is_empty() {
        "<all namespaces>"
    } else {
        namespace
    }
}

/// State is tracked per-slice as `HashMap<SliceKey, HashMap<WorkerId,
/// WorkerSpec>>`.  K8s auto-shards Services with >100 endpoints and CNIs
/// often shard per AZ, so multiple `EndpointSlice` objects can exist per
/// Service; a flat state map would let each slice's event silently drop all
/// workers from sibling slices.  The global union is recomputed from all
/// submaps on every event and diffed against `prev_union` to produce
/// `DiscoveryEvent`s.
///
/// The returned `JoinHandle` runs until the channel is closed or the watcher
/// stream ends (server restart, RBAC change, etc.).
pub async fn spawn(
    cfg: K8sDiscoveryConfig,
    tx: mpsc::Sender<DiscoveryEvent>,
) -> Result<tokio::task::JoinHandle<()>> {
    // The mode was resolved + validated at construction (`resolve_mode` in
    // `Cli::build_discovery`); just destructure it here.
    // `peer_selector` names sibling routers, not the workers streamed here.
    let K8sDiscoveryConfig {
        namespace,
        mode,
        peer_selector: _,
        version_group_label,
        port_name,
    } = cfg;

    let api = endpoint_slice_api(&namespace)
        .await
        .context("kube client default config")?;

    // Plain mode pushes the single selector to the server side so the LIST
    // is already filtered.  PD mode leaves the server-side selector empty
    // because the prefill/decode selectors may not be expressible as one
    // K8s label-selector — classification happens client-side per slice
    // via `classify_mode`.
    let server_side_selector = match &mode {
        K8sDiscoveryMode::Plain { label_selector } => label_selector.clone(),
        K8sDiscoveryMode::PdDisaggregation { .. } => String::new(),
    };
    let watcher_cfg = watcher::Config::default().labels(&server_side_selector);

    // Log the resolved namespace + selector(s) at startup. We can't
    // verify the namespace exists (the router's RBAC covers
    // endpointslices/services/pods, not namespaces, and a correct
    // namespace legitimately has zero matching workers until they come
    // up), so a typo'd `--service-discovery-namespace` silently watches
    // an empty namespace. Surfacing the watch target here lets an
    // operator spot the typo in the first log lines instead of only
    // discovering it via later `no workers available` request failures.
    let namespace_display = namespace_display(&namespace);
    match &mode {
        K8sDiscoveryMode::Plain { label_selector } => tracing::info!(
            namespace = %namespace_display,
            label_selector = %label_selector,
            port_name = %port_name.as_deref().unwrap_or("<first>"),
            "k8s discovery starting (plain mode); a wrong namespace or selector matches zero EndpointSlices"
        ),
        K8sDiscoveryMode::PdDisaggregation {
            prefill_selector,
            decode_selector,
        } => tracing::info!(
            namespace = %namespace_display,
            prefill_selector = %prefill_selector,
            decode_selector = %decode_selector,
            version_group_label = version_group_label.as_deref().unwrap_or("<none>"),
            port_name = %port_name.as_deref().unwrap_or("<first>"),
            "k8s discovery starting (PD mode); a wrong namespace or selector matches zero EndpointSlices"
        ),
    }

    let handle = tokio::spawn(async move {
        let stream = watcher(api, watcher_cfg);
        tokio::pin!(stream);
        process_events(stream, tx, mode, version_group_label, port_name).await;
    });
    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use k8s_openapi::api::core::v1::ObjectReference;
    use k8s_openapi::api::discovery::v1::{EndpointConditions, EndpointPort};
    use kube::core::ObjectMeta;

    /// Helper: build a minimal EndpointSlice with predictable metadata.
    fn make_slice(addrs: &[&str], port: i32, ready: bool) -> EndpointSlice {
        make_slice_full(addrs, port, ready, "testns", "test-slice", &[])
    }

    fn make_slice_ns(
        addrs: &[&str],
        port: i32,
        ready: bool,
        ns: &str,
        slice_name: &str,
    ) -> EndpointSlice {
        make_slice_full(addrs, port, ready, ns, slice_name, &[])
    }

    fn make_slice_with_labels(
        addrs: &[&str],
        port: i32,
        ready: bool,
        labels: &[(&str, &str)],
    ) -> EndpointSlice {
        make_slice_full(addrs, port, ready, "testns", "test-slice", labels)
    }

    fn make_slice_full(
        addrs: &[&str],
        port: i32,
        ready: bool,
        ns: &str,
        slice_name: &str,
        labels: &[(&str, &str)],
    ) -> EndpointSlice {
        let label_map: BTreeMap<String, String> = labels
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        EndpointSlice {
            metadata: ObjectMeta {
                labels: if label_map.is_empty() {
                    None
                } else {
                    Some(label_map)
                },
                name: if slice_name.is_empty() {
                    None
                } else {
                    Some(slice_name.into())
                },
                namespace: if ns.is_empty() { None } else { Some(ns.into()) },
                ..Default::default()
            },
            address_type: "IPv4".into(),
            endpoints: vec![Endpoint {
                addresses: addrs.iter().map(|a| (*a).to_string()).collect(),
                conditions: Some(EndpointConditions {
                    ready: Some(ready),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ports: Some(vec![EndpointPort {
                port: Some(port),
                ..Default::default()
            }]),
        }
    }

    fn plain_mode() -> K8sDiscoveryMode {
        K8sDiscoveryMode::Plain {
            label_selector: "app=sglang".into(),
        }
    }

    fn pd_mode() -> K8sDiscoveryMode {
        K8sDiscoveryMode::PdDisaggregation {
            prefill_selector: "app=sglang,role=prefill".into(),
            decode_selector: "app=sglang,role=decode".into(),
        }
    }

    #[test]
    fn classify_mode_plain_returns_some_plain_for_any_slice() {
        let s = make_slice(&["10.0.0.1"], 30000, true);
        assert_eq!(classify_mode(&s, &plain_mode()), Some(WorkerMode::Plain));
    }

    #[test]
    fn classify_mode_pd_returns_prefill_when_labels_match_prefill_selector() {
        let s = make_slice_with_labels(
            &["10.0.0.1"],
            30000,
            true,
            &[("app", "sglang"), ("role", "prefill")],
        );
        assert_eq!(classify_mode(&s, &pd_mode()), Some(WorkerMode::Prefill));
    }

    #[test]
    fn classify_mode_pd_returns_decode_when_labels_match_decode_selector() {
        let s = make_slice_with_labels(
            &["10.0.0.1"],
            30000,
            true,
            &[("app", "sglang"), ("role", "decode")],
        );
        assert_eq!(classify_mode(&s, &pd_mode()), Some(WorkerMode::Decode));
    }

    #[test]
    fn classify_mode_pd_returns_none_when_no_selector_matches() {
        let s = make_slice_with_labels(
            &["10.0.0.1"],
            30000,
            true,
            &[("app", "sglang"), ("role", "router")],
        );
        assert!(classify_mode(&s, &pd_mode()).is_none());

        // No labels at all => still None in PD mode (every selector term
        // requires a key/value).
        let s = make_slice(&["10.0.0.1"], 30000, true);
        assert!(classify_mode(&s, &pd_mode()).is_none());
    }

    #[test]
    fn extract_workers_emits_workers_with_supplied_mode_and_empty_model_ids() {
        let s = make_slice(&["10.0.0.1"], 30000, true);
        let ws = extract_workers(&s, WorkerMode::Plain, None);
        assert_eq!(ws.len(), 1);
        assert_eq!(ws[0].mode, WorkerMode::Plain);
        assert_eq!(ws[0].url, "http://10.0.0.1:30000");
        assert_eq!(ws[0].id.0, "testns/test-slice/10.0.0.1:30000");
        assert!(
            ws[0].model_ids.is_empty(),
            "model_ids are resolved via /server_info, not at extract time"
        );

        // The mode argument flows through unchanged.
        let ws = extract_workers(&s, WorkerMode::Prefill, None);
        assert_eq!(ws[0].mode, WorkerMode::Prefill);
        let ws = extract_workers(&s, WorkerMode::Decode, None);
        assert_eq!(ws[0].mode, WorkerMode::Decode);
    }

    #[test]
    fn brackets_ipv6_worker_addresses() {
        let mut slice = make_slice(&["2001:db8::1"], 30000, true);
        slice.address_type = "IPv6".into();
        let workers = extract_workers(&slice, WorkerMode::Plain, None);
        assert_eq!(workers[0].url, "http://[2001:db8::1]:30000");
        assert!(url::Url::parse(&workers[0].url).is_ok());
    }

    /// A slice whose ports list `metrics` (8002) before `http` (8001).
    fn metrics_first_slice() -> EndpointSlice {
        let mut s = make_slice(&["10.0.0.1"], 8002, true);
        s.ports = Some(vec![
            EndpointPort {
                name: Some("metrics".into()),
                port: Some(8002),
                ..Default::default()
            },
            EndpointPort {
                name: Some("http".into()),
                port: Some(8001),
                ..Default::default()
            },
        ]);
        s
    }

    #[test]
    fn without_a_port_name_the_first_slice_port_is_used() {
        let ws = extract_workers(&metrics_first_slice(), WorkerMode::Plain, None);
        assert_eq!(ws[0].url, "http://10.0.0.1:8002");
    }

    #[test]
    fn a_port_name_picks_that_port_when_it_is_not_first() {
        let ws = extract_workers(&metrics_first_slice(), WorkerMode::Plain, Some("http"));
        assert_eq!(ws.len(), 1);
        assert_eq!(ws[0].url, "http://10.0.0.1:8001");
        assert_eq!(ws[0].id.0, "testns/test-slice/10.0.0.1:8001");
    }

    #[test]
    fn a_port_name_missing_from_the_slice_registers_no_workers() {
        let ws = extract_workers(&metrics_first_slice(), WorkerMode::Plain, Some("grpc"));
        assert!(ws.is_empty(), "must not fall back to another port");
        let (port, warning) = worker_port(&metrics_first_slice(), Some("grpc"));
        assert_eq!(port, None);
        let warning = warning.expect("a missing name warns");
        assert!(warning.contains("metrics=8002, http=8001"), "{warning}");
    }

    #[test]
    fn a_port_name_on_a_single_port_slice_uses_that_port_whatever_its_name() {
        // e.g. a decode Service with one unnamed port next to a multi-port
        // prefill Service: one flag must serve both.
        let s = make_slice(&["10.0.0.1"], 30000, true);
        let ws = extract_workers(&s, WorkerMode::Decode, Some("http"));
        assert_eq!(ws[0].url, "http://10.0.0.1:30000");
        assert_eq!(worker_port(&s, Some("http")).1, None);
    }

    #[test]
    fn a_port_name_on_a_slice_without_ports_keeps_the_default() {
        let mut s = make_slice(&["10.0.0.1"], 30000, true);
        s.ports = None;
        assert_eq!(worker_port(&s, Some("http")), (Some(30000), None));
    }

    #[test]
    fn without_a_port_name_only_a_multi_port_slice_warns() {
        assert_eq!(
            worker_port(&make_slice(&["10.0.0.1"], 30000, true), None).1,
            None
        );
        let warning = worker_port(&metrics_first_slice(), None)
            .1
            .expect("several ports and no name warns");
        assert!(
            warning.contains("--service-discovery-port-name"),
            "{warning}"
        );
    }

    #[tokio::test]
    async fn process_events_threads_the_port_name_in_pd_mode() {
        // Prefill: metrics sorted first, `http` second. Decode: one unnamed port.
        let mut prefill = with_uid(
            make_slice_with_labels(
                &["10.0.0.1"],
                8002,
                true,
                &[("app", "sglang"), ("role", "prefill")],
            ),
            "u-p",
        );
        prefill.ports = metrics_first_slice().ports;
        let decode = with_uid(
            make_slice_with_labels(
                &["10.0.0.2"],
                30000,
                true,
                &[("app", "sglang"), ("role", "decode"), ("group", "g1")],
            ),
            "u-d",
        );
        let (tx, mut rx) = mpsc::channel(16);
        process_events(
            futures::stream::iter(vec![
                Ok(watcher::Event::Apply(prefill)),
                Ok(watcher::Event::Apply(decode)),
            ]),
            tx,
            pd_mode(),
            Some("group".into()),
            Some("http".into()),
        )
        .await;
        let mut urls = Vec::new();
        while let Ok(e) = rx.try_recv() {
            if let DiscoveryEvent::Added(w) = e {
                urls.push((w.url, w.version_group));
            }
        }
        urls.sort();
        assert_eq!(
            urls,
            vec![
                ("http://10.0.0.1:8001".to_string(), None),
                ("http://10.0.0.2:30000".to_string(), Some("g1".to_string())),
            ]
        );
    }

    #[test]
    fn skips_not_ready_endpoints() {
        let s = make_slice(&["10.0.0.1"], 30000, false);
        assert!(extract_workers(&s, WorkerMode::Plain, None).is_empty());
    }

    /// `conditions.ready = None` must default to ready=true per EndpointSlice
    /// API spec ("undefined → endpoint should be considered ready").
    #[test]
    fn is_ready_none_defaults_to_ready() {
        let mut s = make_slice(&["10.0.0.1"], 30000, false /* overridden below */);
        s.endpoints[0].conditions.as_mut().unwrap().ready = None;
        let ws = extract_workers(&s, WorkerMode::Plain, None);
        assert_eq!(
            ws.len(),
            1,
            "endpoint with None ready should be treated as ready"
        );
    }

    /// WorkerId must include namespace + slice name to avoid cross-namespace
    /// IP collisions on overlay networks.
    #[test]
    fn worker_id_includes_namespace_and_slice_name() {
        let mut s = make_slice(&["10.0.0.1"], 30000, true);
        s.metadata.namespace = Some("prod".to_string());
        s.metadata.name = Some("svc-abc-xyz".to_string());
        let ws = extract_workers(&s, WorkerMode::Plain, None);
        assert_eq!(ws[0].id.0, "prod/svc-abc-xyz/10.0.0.1:30000");
    }

    /// A cluster-scoped slice (no namespace metadata) must still produce a
    /// valid `WorkerId` — empty-namespace prefix yields a leading slash.
    #[test]
    fn worker_id_handles_missing_namespace() {
        // make_slice_ns with empty ns leaves metadata.namespace = None.
        let s = make_slice_ns(&["10.0.0.1"], 30000, true, "", "my-slice");
        let ws = extract_workers(&s, WorkerMode::Plain, None);
        assert!(
            ws[0].id.0.contains("10.0.0.1:30000"),
            "id must contain addr:port"
        );
        assert!(
            ws[0].id.0.starts_with('/'),
            "empty ns => id starts with '/', got: {}",
            ws[0].id.0
        );
    }

    /// Two slices with no `metadata.uid` must hash to distinct per-slice
    /// keys; otherwise an event for slice B would overwrite slice A's state.
    #[test]
    fn slice_key_falls_back_to_ns_and_name_when_uid_missing() {
        let a = make_slice_ns(&["10.0.0.1"], 30000, true, "ns1", "a");
        let b = make_slice_ns(&["10.0.0.2"], 30000, true, "ns1", "b");
        assert_ne!(slice_key(&a), slice_key(&b));
        assert_eq!(slice_key(&a), "ns1/a");
    }

    #[test]
    fn slice_key_uses_uid_when_present() {
        let mut a = make_slice_ns(&["10.0.0.1"], 30000, true, "ns1", "a");
        a.metadata.uid = Some("uid-abc".into());
        assert_eq!(slice_key(&a), "uid-abc");
    }

    fn with_uid(mut es: EndpointSlice, uid: &str) -> EndpointSlice {
        es.metadata.uid = Some(uid.into());
        es
    }

    /// Apply → Delete on the same slice removes its workers from the union
    /// (the missing variant for `.applied_objects()` before the rewrite).
    #[tokio::test]
    async fn delete_event_emits_removed_for_workers_in_slice() {
        let s = with_uid(make_slice_ns(&["10.0.0.1"], 30000, true, "ns", "svc"), "u1");
        let events = vec![
            Ok(watcher::Event::Apply(s.clone())),
            Ok(watcher::Event::Delete(s)),
        ];
        let (tx, mut rx) = mpsc::channel(16);
        let stream = futures::stream::iter(events);
        process_events(stream, tx, plain_mode(), None, None).await;
        let mut out = Vec::new();
        while let Ok(e) = rx.try_recv() {
            out.push(e);
        }
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(matches!(out[0], DiscoveryEvent::Added(_)));
        assert!(matches!(out[1], DiscoveryEvent::Removed { .. }));
    }

    /// Init/InitDone replaces state atomically: any worker present before
    /// the Init cycle but not seen during it is diffed out as Removed.  This
    /// covers the "slice deleted while watcher was disconnected" case.
    #[tokio::test]
    async fn init_cycle_diffs_out_unseen_slices() {
        let a = with_uid(make_slice_ns(&["10.0.0.1"], 30000, true, "ns", "a"), "u-a");
        let b = with_uid(make_slice_ns(&["10.0.0.2"], 30000, true, "ns", "b"), "u-b");

        let events = vec![
            // Initial state: both slices live.
            Ok(watcher::Event::Apply(a.clone())),
            Ok(watcher::Event::Apply(b.clone())),
            // Watcher restart resyncs and only sees `a` (b was deleted offline).
            Ok(watcher::Event::Init),
            Ok(watcher::Event::InitApply(a.clone())),
            Ok(watcher::Event::InitDone),
        ];
        let (tx, mut rx) = mpsc::channel(16);
        process_events(futures::stream::iter(events), tx, plain_mode(), None, None).await;
        let mut out = Vec::new();
        while let Ok(e) = rx.try_recv() {
            out.push(e);
        }
        let removed: Vec<_> = out
            .iter()
            .filter_map(|e| match e {
                DiscoveryEvent::Removed { id } => Some(id.0.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            removed.contains(&"ns/b/10.0.0.2:30000"),
            "init resync should diff out the deleted slice: out={out:?}"
        );
        assert!(
            !removed.contains(&"ns/a/10.0.0.1:30000"),
            "live slice must not be removed: out={out:?}"
        );
    }

    /// When the consumer drops the receiver, the watcher loop exits cleanly
    /// rather than continuing to process events into the void.
    #[tokio::test]
    async fn watcher_exits_when_consumer_drops_receiver() {
        use std::time::Duration;
        let s = with_uid(make_slice_ns(&["10.0.0.1"], 30000, true, "ns", "a"), "u-a");
        // A stream that never ends — only consumer drop should stop the loop.
        let events = futures::stream::iter(std::iter::repeat_with(move || {
            Ok(watcher::Event::Apply(s.clone()))
        }));
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let handle = tokio::spawn(process_events(events, tx, plain_mode(), None, None));
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("process_events must exit promptly when consumer drops")
            .expect("task should not panic");
    }

    /// Watcher errors are logged but state is preserved; the next successful
    /// event continues to diff against the pre-error union.
    #[tokio::test]
    async fn watcher_error_preserves_state_and_diffs_against_pre_error_union() {
        let s = with_uid(make_slice_ns(&["10.0.0.1"], 30000, true, "ns", "a"), "u-a");
        let events = vec![
            Ok(watcher::Event::Apply(s.clone())),
            Err(watcher::Error::NoResourceVersion),
            // Same slice; nothing should be re-emitted because state survived.
            Ok(watcher::Event::Apply(s)),
        ];
        let (tx, mut rx) = mpsc::channel(16);
        process_events(futures::stream::iter(events), tx, plain_mode(), None, None).await;
        let mut out = Vec::new();
        while let Ok(e) = rx.try_recv() {
            out.push(e);
        }
        // Exactly one Added — the second Apply is a no-op against the
        // existing union.
        let added = out
            .iter()
            .filter(|e| matches!(e, DiscoveryEvent::Added(_)))
            .count();
        assert_eq!(added, 1, "out={out:?}");
    }

    /// In PD mode, only slices whose labels match one of the role selectors
    /// produce workers; unrelated slices in the same namespace are dropped
    /// without registration.
    #[tokio::test]
    async fn pd_mode_drops_slices_whose_labels_match_no_role_selector() {
        let prefill_slice = with_uid(
            make_slice_full(
                &["10.0.0.1"],
                30000,
                true,
                "ns",
                "p",
                &[("app", "sglang"), ("role", "prefill")],
            ),
            "u-p",
        );
        let unrelated_slice = with_uid(
            make_slice_full(
                &["10.0.0.2"],
                30000,
                true,
                "ns",
                "x",
                &[("app", "sglang"), ("role", "router")],
            ),
            "u-x",
        );
        let events = vec![
            Ok(watcher::Event::Apply(prefill_slice)),
            Ok(watcher::Event::Apply(unrelated_slice)),
        ];
        let (tx, mut rx) = mpsc::channel(16);
        process_events(futures::stream::iter(events), tx, pd_mode(), None, None).await;
        let mut out = Vec::new();
        while let Ok(e) = rx.try_recv() {
            out.push(e);
        }
        let added: Vec<_> = out
            .iter()
            .filter_map(|e| match e {
                DiscoveryEvent::Added(spec) => Some(spec),
                _ => None,
            })
            .collect();
        assert_eq!(
            added.len(),
            1,
            "only the prefill-labelled slice should be registered: out={out:?}"
        );
        assert_eq!(added[0].mode, WorkerMode::Prefill);
        assert_eq!(added[0].id.0, "ns/p/10.0.0.1:30000");
    }

    /// Each slice's label value becomes its workers' version group; a missing
    /// or empty label yields `None`.
    #[tokio::test]
    async fn pd_mode_reads_version_group_from_slice_label() {
        let events = [
            ("p-v1", "10.0.0.1", "prefill", "v1"),
            ("d-v2", "10.0.0.2", "decode", "v2"),
            ("d-empty", "10.0.0.3", "decode", ""),
        ]
        .map(|(name, addr, role, group)| {
            let labels = [
                ("app", "sglang"),
                ("role", role),
                ("sglang.ai/version-group", group),
            ];
            let es = make_slice_full(&[addr], 30000, true, "ns", name, &labels);
            Ok(watcher::Event::Apply(with_uid(es, &format!("u-{name}"))))
        });
        let (tx, mut rx) = mpsc::channel(16);
        let label = Some("sglang.ai/version-group".into());
        process_events(futures::stream::iter(events), tx, pd_mode(), label, None).await;
        let mut groups = Vec::new();
        while let Ok(DiscoveryEvent::Added(spec)) = rx.try_recv() {
            groups.push((spec.url, spec.version_group));
        }
        groups.sort_unstable();
        let group = |g: &str| Some(g.to_owned());
        assert_eq!(
            groups,
            [
                ("http://10.0.0.1:30000".into(), group("v1")),
                ("http://10.0.0.2:30000".into(), group("v2")),
                ("http://10.0.0.3:30000".into(), None),
            ]
        );
    }

    /// End-to-end K8s + PD integration: synthesize EndpointSlice events
    /// for two prefill pods and two decode pods (each backed by a real
    /// HTTP listener mounting `/server_info`), pipe them through
    /// `process_events` → DiscoveryEvent channel → manager, and assert
    /// the resulting registry has:
    ///   * two `Prefill` workers, each with `bootstrap_port` matching
    ///     what its own `/server_info` advertised (so per-worker
    ///     plumbing is verified, not just "some prefill registered"),
    ///   * two `Decode` workers with `bootstrap_port = None`.
    ///
    /// This is the load-bearing integration covering the seam this PR
    /// just opened: the K8s backend emits `bootstrap_port: None`, the
    /// PD-disaggregation classification comes from slice labels, and
    /// `WorkerMode` + `bootstrap_port` are re-resolved by the manager
    /// from each worker's `/server_info`. A regression at *any* of
    /// those three layers (k8s extract → process_events label
    /// classification → manager introspect-and-override) fails this
    /// test.
    #[tokio::test]
    async fn k8s_pd_pipeline_registers_workers_with_per_pod_bootstrap_port() {
        use crate::workers::introspect::WorkerIntrospector;
        use crate::workers::manager::run_with_introspector;
        use crate::workers::WorkerRegistry;
        use axum::{routing::get, Json, Router};
        use serde_json::{json, Value};
        use std::sync::Arc;
        use std::time::Duration;
        use tokio::net::TcpListener;
        use tokio::sync::oneshot;

        /// Bind axum on an OS-assigned 127.0.0.1 port, mount a
        /// `/server_info` returning `body`, return the port + shutdown
        /// channel so the test can join cleanly.
        async fn spawn_fake_server_info(body: Value) -> (u16, oneshot::Sender<()>) {
            let body = Arc::new(body);
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let app = Router::new().route(
                "/server_info",
                get(move || {
                    let body = body.clone();
                    async move { Json((*body).clone()) }
                }),
            );
            let (tx, rx) = oneshot::channel::<()>();
            tokio::spawn(async move {
                let _ = axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = rx.await;
                    })
                    .await;
            });
            (port, tx)
        }

        // Four fake SGLang workers — two prefill (each with a distinct
        // bootstrap_port to verify per-pod plumbing) and two decode.
        let (port_p1, _shut_p1) = spawn_fake_server_info(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
        }))
        .await;
        let (port_p2, _shut_p2) = spawn_fake_server_info(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8999,
        }))
        .await;
        let (port_d1, _shut_d1) = spawn_fake_server_info(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
        }))
        .await;
        let (port_d2, _shut_d2) = spawn_fake_server_info(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
        }))
        .await;

        // One EndpointSlice per worker (one address each, so the slice
        // port matches the worker's axum listener port exactly).
        // Labels match the PD selectors so `classify_mode` sends each
        // slice to the right pool.
        let prefill_labels = &[("app", "sglang"), ("role", "prefill")];
        let decode_labels = &[("app", "sglang"), ("role", "decode")];
        let p1 = with_uid(
            make_slice_full(
                &["127.0.0.1"],
                port_p1 as i32,
                true,
                "ns",
                "prefill-1",
                prefill_labels,
            ),
            "u-p1",
        );
        let p2 = with_uid(
            make_slice_full(
                &["127.0.0.1"],
                port_p2 as i32,
                true,
                "ns",
                "prefill-2",
                prefill_labels,
            ),
            "u-p2",
        );
        let d1 = with_uid(
            make_slice_full(
                &["127.0.0.1"],
                port_d1 as i32,
                true,
                "ns",
                "decode-1",
                decode_labels,
            ),
            "u-d1",
        );
        let d2 = with_uid(
            make_slice_full(
                &["127.0.0.1"],
                port_d2 as i32,
                true,
                "ns",
                "decode-2",
                decode_labels,
            ),
            "u-d2",
        );

        // Manager pipeline: DiscoveryEvent channel → run_with_introspector.
        let registry = Arc::new(WorkerRegistry::default());
        let (dtx, drx) = mpsc::channel::<DiscoveryEvent>(16);
        let introspector = Arc::new(WorkerIntrospector::new(Duration::from_millis(500)));
        let manager_handle = tokio::spawn(run_with_introspector(
            drx,
            registry.clone(),
            None,
            None,
            None,
            introspector,
        ));

        // Drive process_events with the four slice Apply events, then
        // drop dtx so the manager loop exits cleanly once it has drained.
        let events = vec![
            Ok(watcher::Event::Apply(p1)),
            Ok(watcher::Event::Apply(p2)),
            Ok(watcher::Event::Apply(d1)),
            Ok(watcher::Event::Apply(d2)),
        ];
        let producer = tokio::spawn(async move {
            let stream = futures::stream::iter(events);
            process_events(stream, dtx, pd_mode(), None, None).await;
        });

        // Poll the registry until all four workers are present with
        // their resolved mode + bootstrap_port — order isn't deterministic
        // because each worker's `/server_info` round-trip happens in a
        // separate manager task.
        let expected_p1_id = WorkerId(format!("ns/prefill-1/127.0.0.1:{port_p1}"));
        let expected_p2_id = WorkerId(format!("ns/prefill-2/127.0.0.1:{port_p2}"));
        let expected_d1_id = WorkerId(format!("ns/decode-1/127.0.0.1:{port_d1}"));
        let expected_d2_id = WorkerId(format!("ns/decode-2/127.0.0.1:{port_d2}"));

        let settled = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let p1 = registry.get(&expected_p1_id);
                let p2 = registry.get(&expected_p2_id);
                let d1 = registry.get(&expected_d1_id);
                let d2 = registry.get(&expected_d2_id);
                if let (Some(p1), Some(p2), Some(d1), Some(d2)) = (p1, p2, d1, d2) {
                    if p1.mode() == WorkerMode::Prefill
                        && p2.mode() == WorkerMode::Prefill
                        && d1.mode() == WorkerMode::Decode
                        && d2.mode() == WorkerMode::Decode
                        && p1.bootstrap_port() == Some(8998)
                        && p2.bootstrap_port() == Some(8999)
                        && d1.bootstrap_port().is_none()
                        && d2.bootstrap_port().is_none()
                    {
                        return true;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            settled.is_ok(),
            "registry did not converge to (2 prefill + 2 decode) with per-pod \
             bootstrap_port within 3s. current state: \
             p1={:?}, p2={:?}, d1={:?}, d2={:?}",
            registry
                .get(&expected_p1_id)
                .map(|w| (w.mode(), w.bootstrap_port())),
            registry
                .get(&expected_p2_id)
                .map(|w| (w.mode(), w.bootstrap_port())),
            registry
                .get(&expected_d1_id)
                .map(|w| (w.mode(), w.bootstrap_port())),
            registry
                .get(&expected_d2_id)
                .map(|w| (w.mode(), w.bootstrap_port())),
        );

        // Producer should exit when the iter stream ends; manager exits
        // when the producer drops dtx. Both should finish quickly.
        let _ = tokio::time::timeout(Duration::from_secs(1), producer).await;
        let _ = tokio::time::timeout(Duration::from_secs(1), manager_handle).await;
    }

    /// Helper: build a slice where every endpoint carries a synthetic
    /// `target_ref.uid`. The endpoint at position `i` gets `uids[i]`.
    fn make_slice_with_uids(addrs: &[&str], port: i32, uids: &[&str]) -> EndpointSlice {
        assert_eq!(addrs.len(), uids.len());
        let endpoints = addrs
            .iter()
            .zip(uids.iter())
            .map(|(addr, uid)| Endpoint {
                addresses: vec![(*addr).to_string()],
                conditions: Some(EndpointConditions {
                    ready: Some(true),
                    ..Default::default()
                }),
                target_ref: Some(ObjectReference {
                    uid: Some((*uid).to_string()),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect();
        EndpointSlice {
            metadata: ObjectMeta {
                name: Some("svc".into()),
                namespace: Some("ns".into()),
                ..Default::default()
            },
            address_type: "IPv4".into(),
            endpoints,
            ports: Some(vec![EndpointPort {
                port: Some(port),
                ..Default::default()
            }]),
        }
    }

    /// Pod is replaced (same IP, different UID) — router must see this as
    /// a Removed+Added cycle so the new pod gets fresh CB/router_inflight_load
    /// state. Without UID-keyed WorkerIds, two consecutive
    /// `process_events` snapshots would dedup by `addr:port` and the
    /// new pod would inherit the dead pod's state.
    #[tokio::test]
    async fn pod_replace_with_same_ip_emits_remove_then_add() {
        let s_old = with_uid(
            make_slice_with_uids(&["10.0.0.1"], 30000, &["uid-old"]),
            "u-1",
        );
        let s_new = with_uid(
            make_slice_with_uids(&["10.0.0.1"], 30000, &["uid-new"]),
            "u-1",
        );
        let (tx, mut rx) = mpsc::channel(16);
        process_events(
            futures::stream::iter(vec![
                Ok(watcher::Event::Apply(s_old)),
                Ok(watcher::Event::Apply(s_new)),
            ]),
            tx,
            plain_mode(),
            None,
            None,
        )
        .await;
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        // Expect: Added(uid-old) → Removed(uid-old) + Added(uid-new).
        // The order of Removed/Added within the second apply depends on
        // emit_diff's iteration; assert by counting each variant.
        assert_eq!(events.len(), 3, "got {events:?}");
        let added: Vec<&WorkerSpec> = events
            .iter()
            .filter_map(|e| match e {
                DiscoveryEvent::Added(spec) => Some(spec),
                _ => None,
            })
            .collect();
        let removed: Vec<&WorkerId> = events
            .iter()
            .filter_map(|e| match e {
                DiscoveryEvent::Removed { id } => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(added.len(), 2, "two Added (one per UID): {events:?}");
        assert_eq!(removed.len(), 1, "one Removed (for uid-old): {events:?}");
        assert_eq!(
            added[0].id.0, "ns/uid-old",
            "first Added is the original pod",
        );
        assert_eq!(
            added[1].id.0, "ns/uid-new",
            "second Added is the replacement pod with a fresh UID",
        );
        assert_eq!(
            removed[0].0, "ns/uid-old",
            "Removed targets the original pod's UID, not the IP-keyed id",
        );
        // Same URL across both, confirming the IP didn't change.
        assert_eq!(added[0].url, added[1].url);
    }

    /// Service pools must survive pod replacement, and a shared pod must retain
    /// its other Service when one EndpointSlice disappears.
    #[tokio::test]
    async fn service_membership_survives_replacement_and_merges_slices() {
        use crate::buckets_reorg::{Bucket, BucketGroups, EngineGroup};
        use crate::discovery::ModelId;
        use crate::policies_reorg::{power_of_two::PowerOfTwoPolicy, PickRequest, Stage};
        use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;
        use crate::workers::WorkerRegistry;
        use std::sync::Arc;

        let slice = |uid: &str, pod: &str, namespace: &str, service: &str| {
            let mut es = with_uid(make_slice_with_uids(&["10.0.0.1"], 30000, &[pod]), uid);
            es.metadata.namespace = Some(namespace.into());
            es.metadata.labels = Some(BTreeMap::from([(
                "kubernetes.io/service-name".into(),
                service.into(),
            )]));
            es
        };
        let old = slice("slice", "old", "ns", "short");
        let new = slice("slice", "new", "ns", "short");
        let other = slice("other-slice", "new", "ns", "other");
        let overlapping = slice("overlapping-slice", "new", "ns", "short");
        let (tx, mut rx) = mpsc::channel(16);
        process_events(
            futures::stream::iter(vec![
                Ok(watcher::Event::Apply(old)),
                Ok(watcher::Event::Apply(new.clone())),
                Ok(watcher::Event::Apply(other)),
                Ok(watcher::Event::Apply(overlapping.clone())),
                Ok(watcher::Event::Delete(new)),
                Ok(watcher::Event::Delete(overlapping)),
            ]),
            tx,
            plain_mode(),
            None,
            None,
        )
        .await;
        let mut group = EngineGroup::new(Arc::new(PowerOfTwoPolicy::new(
            EngineReportedLoadTable::new(),
        )));
        group.worker_services = Some(["ns/short".into()].into());
        let bucket = Bucket::new("short", BucketGroups::Plain(group));
        let BucketGroups::Plain(group) = &bucket.groups else {
            unreachable!()
        };
        let registry = WorkerRegistry::default();
        let model = ModelId("m".into());
        let request = PickRequest::new(&model, Stage::Plain, 1);
        // Same Service name in another namespace must not leak into the pool.
        let mut foreign = extract_workers(
            &slice("foreign", "foreign", "elsewhere", "short"),
            Stage::Plain,
            None,
        )
        .remove(0);
        foreign.model_ids = vec![model.clone()];
        registry.add(foreign).unwrap();
        assert!(!bucket.has_ready_workers(&registry, &model));
        let mut selected = Vec::new();
        let mut membership_updates = Vec::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                DiscoveryEvent::Added(mut spec) => {
                    spec.model_ids = vec![model.clone()];
                    let spec_id = spec.id.0.clone();
                    registry.add(spec).unwrap();
                    selected.push(spec_id.clone());
                    if spec_id == "ns/old" {
                        assert_eq!(
                            group.pick(&registry, &request).await.unwrap().engine.id.0,
                            "ns/old"
                        );
                    }
                    assert!(bucket.has_ready_workers(&registry, &model));
                }
                DiscoveryEvent::Removed { id } => {
                    registry.remove(&id);
                    assert_eq!(
                        group.pick(&registry, &request).await.unwrap().engine.id.0,
                        "ns/new"
                    );
                }
                DiscoveryEvent::ServicesChanged { id, services } => {
                    membership_updates.push(services.clone());
                    let worker = registry.get(&id).unwrap();
                    worker.set_services(services);
                }
                _ => panic!("unexpected discovery event"),
            }
        }
        assert_eq!(selected, ["ns/old", "ns/new"]);
        assert_eq!(
            membership_updates,
            vec![
                ["ns/short".into(), "ns/other".into()].into(),
                ["ns/other".into()].into(),
            ]
        );
        assert!(registry.get(&WorkerId("ns/old".into())).is_none());
        let worker = registry.get(&WorkerId("ns/new".into())).unwrap();
        assert_eq!(worker.services(), ["ns/other".into()].into());
        assert!(!bucket.has_ready_workers(&registry, &model));
        assert!(group.pick(&registry, &request).await.is_err());
    }

    /// End-to-end reconcile: an EndpointSlice flips `ready=true` while the
    /// engine's `/server_info` is still failing (503) — the production
    /// race where K8s readiness (cheap `/health`) leads the
    /// scheduler-backed `/server_info`. The worker registers with empty
    /// `model_ids` (invisible to routing), and discovery emits no further
    /// event. The manager's reconcile loop must re-introspect it and move
    /// it into the model pool once `/server_info` recovers — driven
    /// through the real `process_events` → manager path.
    #[tokio::test]
    async fn k8s_reconcile_recovers_worker_whose_server_info_was_initially_failing() {
        use crate::discovery::ModelId;
        use crate::workers::introspect::WorkerIntrospector;
        use crate::workers::manager::run_with_introspector_and_reconcile;
        use crate::workers::WorkerRegistry;
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use axum::{routing::get, Json, Router};
        use serde_json::json;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Duration;
        use tokio::net::TcpListener;

        // Fake engine: 503 on /server_info until `ready` flips true, then
        // serves a valid body advertising model "m".
        let ready = Arc::new(AtomicBool::new(false));
        let ready_handler = ready.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/server_info",
            get(move || {
                let ready = ready_handler.clone();
                async move {
                    if ready.load(Ordering::SeqCst) {
                        Json(json!({"served_model_name": "m"})).into_response()
                    } else {
                        StatusCode::SERVICE_UNAVAILABLE.into_response()
                    }
                }
            }),
        );
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        // EndpointSlice already marked ready=true (kubelet's /health probe
        // passed) pointing at the engine whose /server_info is still 503.
        let slice = with_uid(
            make_slice_full(&["127.0.0.1"], port as i32, true, "ns", "engine-1", &[]),
            "u-e1",
        );

        let registry = Arc::new(WorkerRegistry::default());
        let (dtx, drx) = mpsc::channel::<DiscoveryEvent>(16);
        // Hold a second sender so the channel stays open after the
        // producer's single-event stream ends — otherwise the manager
        // loop would exit before any reconcile tick fires.
        let dtx_keepalive = dtx.clone();
        let introspector = Arc::new(WorkerIntrospector::new(Duration::from_millis(300)));
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            drx,
            registry.clone(),
            None,
            None,
            None,
            introspector,
            Duration::from_millis(150),
        ));

        // Drive the ready=true slice through the real discovery processor.
        let producer = tokio::spawn(async move {
            let stream = futures::stream::iter(vec![Ok(watcher::Event::Apply(slice))]);
            process_events(stream, dtx, plain_mode(), None, None).await;
        });

        // No target_ref on the endpoint => id falls back to ns/slice/addr:port.
        let id = WorkerId(format!("ns/engine-1/127.0.0.1:{port}"));
        let model = ModelId("m".into());

        // Phase 1: worker is registered but absent from the model pool
        // while /server_info keeps failing.
        let stuck = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(w) = registry.get(&id) {
                    if w.model_ids.is_empty() && registry.workers_for(&model).is_empty() {
                        return true;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            stuck.is_ok(),
            "worker should register with empty model_ids while /server_info is failing",
        );

        // Engine finishes coming up.
        ready.store(true, Ordering::SeqCst);

        // Phase 2: reconcile re-introspects and the worker joins the pool,
        // with no further discovery event.
        let recovered = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if !registry.workers_for(&model).is_empty() {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            recovered.is_ok(),
            "reconcile must re-introspect the worker and add it to the model pool once \
             /server_info recovers; registry state: {:?}",
            registry.get(&id).map(|w| w.model_ids.clone()),
        );

        drop(dtx_keepalive);
        let _ = shutdown_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(1), producer).await;
        let _ = tokio::time::timeout(Duration::from_secs(1), manager_handle).await;
    }
}
