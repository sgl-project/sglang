// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Process-local storage backend for the KV Indexer.
//!
//! The complete placement view lives behind one [`RwLock`], making an apply batch
//! atomic and every query a consistent snapshot. The state is soft: not shared
//! with another server, and lost when the process exits.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use tokio::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use tonic::Status;

use crate::pb::{
    ApplyExternalKvBatchRequest, ApplyExternalKvBatchResponse, ExternalKvAction,
    ExternalKvActionType, ExternalKvNodeMatch, GetExternalKvHitCountsRequest,
    GetExternalKvHitCountsResponse, HitCountEntry, MatchExternalKvPrefixRequest,
    MatchExternalKvPrefixResponse, MatchExternalKvRequest, MatchExternalKvResponse, TierHashes,
    TierType, WorkerCacheSpec,
};
use crate::service::{assemble_prefix_response, prefix_limit, WorkerPrefixScanner, COMPONENT_FULL};
use crate::{BlockComponents, KvIndexerBackend, WorkerPrefixInput};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ParentLink {
    #[default]
    Unknown,
    Root,
    Hash(i64),
}

#[derive(Debug, Default)]
struct BlockRecord {
    /// Chain relationship reported by the worker. Prefix-derived state is valid
    /// only along links rooted at `Root`.
    parent: ParentLink,
    children: HashSet<i64>,
    /// Shared block token count. A zero value means legacy/unspecified.
    token_count: u32,
    /// Resident component snapshot for each `(worker, tier)`.
    placements: HashMap<(String, i32), u32>,
    /// Workers for which the root-to-this-block prefix is complete and this
    /// boundary is servable by the Legacy/FULL-only fast path.
    prefix_complete_workers: HashSet<String>,
}

#[derive(Debug, Default)]
struct WorkerRecord {
    address: String,
    spec: Option<WorkerCacheSpec>,
    placement_only: bool,
    /// Reverse index used by CLEAR_ALL_AT_TIER.
    holdings: HashMap<i32, HashSet<i64>>,
    /// Number of non-legacy component placements. A spec-less worker can use
    /// the derived fast path only while this is zero.
    component_placement_count: usize,
    /// Assigned from `State::next_invalidation_generation` on whole-worker
    /// invalidations (`CLEAR_ALL_AT_TIER` or address/spec changes). Chunked
    /// prefix scans freeze any candidate whose generation advances mid-scan so
    /// a query never stitches a phantom prefix across a concurrent clear or
    /// worker restart.
    invalidation_generation: u64,
    /// Monotonically incremented on each per-block `REVOKE` or component-mask
    /// shrink for this worker, paired with a bounded ring of recent invalidated
    /// hashes so chunked scans only freeze when an already-scanned prefix hash
    /// was invalidated (or the ring overflowed).
    revoke_seq: u64,
    recent_revokes: VecDeque<i64>,
}

#[derive(Debug, Default)]
struct State {
    blocks: HashMap<i64, BlockRecord>,
    workers: HashMap<String, WorkerRecord>,
    hit_counts: HashMap<i64, u64>,
    /// Global monotonic counter for `WorkerRecord::invalidation_generation` so
    /// a recreated worker record cannot collide with an earlier generation.
    next_invalidation_generation: u64,
}

struct WorkerView {
    worker_id: String,
    address: String,
    spec: Option<WorkerCacheSpec>,
    hashes_by_tier: BTreeMap<i32, Vec<(i64, u32, u32)>>,
    blocks: Vec<Option<BlockComponents>>,
}

#[derive(Debug)]
struct PrefixCandidate {
    worker_id: String,
    address: String,
    scanner: WorkerPrefixScanner,
    expected_generation: u64,
    expected_revoke_seq: u64,
    frozen: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastPathKind {
    Legacy,
    FullOnly { tier_mask: u32 },
}

/// Per-acquisition limits for the component-aware prefix scan slow path:
/// each read guard scans at most `PREFIX_SCAN_MAX_CHUNK_BLOCKS` blocks and
/// stops early once `PREFIX_SCAN_WORK_BUDGET` placement/candidate visits have
/// been performed (always scanning at least one block per acquisition for
/// forward progress).
const PREFIX_SCAN_MAX_CHUNK_BLOCKS: usize = 128;
const PREFIX_SCAN_WORK_BUDGET: usize = 8_192;
const MAX_RECENT_REVOKES: usize = 256;
const MAX_TRACKED_SCANNED_HASHES: usize = 16_384;

/// Single-process, soft-state KV placement index.
#[derive(Debug, Default)]
pub struct InMemoryKvIndexerBackend {
    state: RwLock<State>,
}

impl InMemoryKvIndexerBackend {
    pub fn new() -> Self {
        Self::default()
    }

    async fn read_state(&self) -> RwLockReadGuard<'_, State> {
        self.state.read().await
    }

    async fn write_state(&self) -> RwLockWriteGuard<'_, State> {
        self.state.write().await
    }

    async fn apply(
        &self,
        req: ApplyExternalKvBatchRequest,
    ) -> Result<ApplyExternalKvBatchResponse, Status> {
        let mut state = self.write_state().await;
        let worker_id = req.worker_id;

        validate_actions(&state, &req.actions)?;

        let previous_fast_path = state.workers.get(&worker_id).and_then(fast_path_kind);

        // Address and spec are snapshots carried on every batch. Empty address
        // makes the worker unroutable; absent spec returns it to legacy mode.
        let mut worker_invalidated = false;
        {
            let is_new = !state.workers.contains_key(&worker_id);
            let worker = state.workers.entry(worker_id.clone()).or_default();
            if is_new || worker.address != req.worker_address || worker.spec != req.cache_spec {
                worker_invalidated = true;
            }
            worker.address = req.worker_address;
            worker.spec = req.cache_spec;
        }

        let mut dirty_roots = Vec::new();
        let mut reported_chains = Vec::new();
        let mut revoked_hashes = Vec::new();
        let mut block_invalidations = Vec::new();
        // Only a fast-path worker identity change requires a full recompute.
        // REPORT, REVOKE, and CLEAR enqueue their affected hashes directly.
        let mut recompute_from_graph_roots = false;
        for action in req.actions {
            match ExternalKvActionType::try_from(action.r#type) {
                Ok(
                    ExternalKvActionType::ActionReport
                    | ExternalKvActionType::ActionReportPlacement,
                ) => {
                    let has_masks = !action.component_masks.is_empty();
                    let has_sizes = !action.block_sizes.is_empty();
                    let hashes = action.hashes;
                    if action.r#type == ExternalKvActionType::ActionReportPlacement as i32 {
                        state
                            .workers
                            .entry(worker_id.clone())
                            .or_default()
                            .placement_only = true;
                    } else {
                        apply_report_chain(&mut state, action.parent_block_hash, &hashes);
                    }

                    for (index, hash) in hashes.iter().copied().enumerate() {
                        let mask = if has_masks {
                            action.component_masks[index]
                        } else {
                            0
                        };
                        let token_count = if has_sizes {
                            action.block_sizes[index]
                        } else {
                            0
                        };
                        let old_mask = state
                            .blocks
                            .entry(hash)
                            .or_default()
                            .placements
                            .insert((worker_id.clone(), action.tier), mask);
                        if old_mask
                            .is_some_and(|prev| prev != mask && (prev == 0 || (prev & !mask) != 0))
                        {
                            block_invalidations.push(hash);
                        }
                        adjust_component_placement_count(
                            &mut state,
                            &worker_id,
                            old_mask,
                            Some(mask),
                        );
                        // A legacy report carries no size, so 0 means
                        // "unknown" and must not erase a known count.
                        if token_count > 0 {
                            state.blocks.entry(hash).or_default().token_count = token_count;
                        }
                        state
                            .workers
                            .entry(worker_id.clone())
                            .or_default()
                            .holdings
                            .entry(action.tier)
                            .or_default()
                            .insert(hash);
                    }
                    if !hashes.is_empty() {
                        reported_chains.push(hashes);
                    }
                }
                Ok(ExternalKvActionType::ActionRevoke) => {
                    for hash in action.hashes {
                        if revoke_one(&mut state, &worker_id, &hash, action.tier) {
                            block_invalidations.push(hash);
                        }
                        dirty_roots.push(hash);
                        revoked_hashes.push(hash);
                    }
                }
                Ok(ExternalKvActionType::ActionClearAllAtTier) => {
                    worker_invalidated = true;
                    let hashes = state
                        .workers
                        .get(&worker_id)
                        .and_then(|worker| worker.holdings.get(&action.tier))
                        .cloned()
                        .unwrap_or_default();
                    for hash in hashes {
                        revoke_one(&mut state, &worker_id, &hash, action.tier);
                        dirty_roots.push(hash);
                        revoked_hashes.push(hash);
                    }
                }
                Ok(ExternalKvActionType::ActionUnknown) | Err(_) => {
                    return Err(Status::invalid_argument("unsupported action type"));
                }
            }
        }

        let current_fast_path = state.workers.get(&worker_id).and_then(fast_path_kind);
        if previous_fast_path != current_fast_path {
            for block in state.blocks.values_mut() {
                block.prefix_complete_workers.remove(&worker_id);
            }
            recompute_from_graph_roots = true;
        }
        if recompute_from_graph_roots {
            dirty_roots = state
                .blocks
                .iter()
                .filter_map(|(hash, block)| (block.parent == ParentLink::Root).then_some(*hash))
                .collect();
        } else {
            for hashes in reported_chains {
                dirty_roots.extend(refresh_linear_report_chain_prefix_completeness(
                    &mut state, &worker_id, &hashes,
                ));
            }
        }
        recompute_worker_subtrees(&mut state, &worker_id, dirty_roots);
        if worker_invalidated {
            state.next_invalidation_generation = state.next_invalidation_generation.wrapping_add(1);
            let next_gen = state.next_invalidation_generation;
            if let Some(worker) = state.workers.get_mut(&worker_id) {
                worker.invalidation_generation = next_gen;
            }
        }
        if !block_invalidations.is_empty() {
            if let Some(worker) = state.workers.get_mut(&worker_id) {
                for hash in block_invalidations {
                    worker.revoke_seq = worker.revoke_seq.wrapping_add(1);
                    if worker.recent_revokes.len() == MAX_RECENT_REVOKES {
                        worker.recent_revokes.pop_front();
                    }
                    worker.recent_revokes.push_back(hash);
                }
            }
        }
        for hash in revoked_hashes {
            prune_empty_leaf(&mut state, hash);
        }

        Ok(ApplyExternalKvBatchResponse {})
    }

    async fn do_match(
        &self,
        req: MatchExternalKvRequest,
    ) -> Result<MatchExternalKvResponse, Status> {
        let hashes = dedup_preserve_order(&req.hashes);
        let workers = if req.count_as_hit {
            let mut state = self.write_state().await;
            let (workers, matched_hashes) = Self::collect_worker_views(&state, &hashes, false);
            for hash in matched_hashes {
                let count = state.hit_counts.entry(hash).or_default();
                *count = count.saturating_add(1);
            }
            workers
        } else {
            let state = self.read_state().await;
            Self::collect_worker_views(&state, &hashes, false).0
        };
        let matches = workers
            .into_iter()
            .map(|worker| ExternalKvNodeMatch {
                worker_id: worker.worker_id,
                address: worker.address,
                hashes_by_tier: worker
                    .hashes_by_tier
                    .into_iter()
                    .map(|(tier, placements)| TierHashes {
                        tier,
                        hashes: placements.iter().map(|(hash, _, _)| *hash).collect(),
                        component_masks: placements.iter().map(|(_, mask, _)| *mask).collect(),
                        block_sizes: placements
                            .into_iter()
                            .map(|(_, _, block_size)| block_size)
                            .collect(),
                    })
                    .collect(),
            })
            .collect();

        Ok(MatchExternalKvResponse { matches })
    }

    fn collect_worker_views(
        state: &State,
        hashes: &[i64],
        with_blocks: bool,
    ) -> (Vec<WorkerView>, Vec<i64>) {
        // Keyed by a borrow of the stored worker id, so it is copied once per
        // worker in the result rather than once per scanned placement.
        let mut worker_order: Vec<&str> = Vec::new();
        let mut by_worker: HashMap<&str, WorkerView> = HashMap::new();
        let mut matched_hashes = Vec::new();

        for (index, hash) in hashes.iter().enumerate() {
            let Some(block) = state.blocks.get(hash) else {
                continue;
            };
            if block.placements.is_empty() {
                continue;
            }
            matched_hashes.push(*hash);
            for ((worker, tier), mask) in &block.placements {
                let view = by_worker.entry(worker.as_str()).or_insert_with(|| {
                    worker_order.push(worker.as_str());
                    let metadata = state.workers.get(worker);
                    WorkerView {
                        worker_id: worker.clone(),
                        address: metadata
                            .map(|worker| worker.address.clone())
                            .unwrap_or_default(),
                        spec: metadata.and_then(|worker| worker.spec),
                        hashes_by_tier: BTreeMap::new(),
                        blocks: if with_blocks {
                            vec![None; hashes.len()]
                        } else {
                            Vec::new()
                        },
                    }
                });
                if with_blocks {
                    let components = view.blocks[index].get_or_insert_with(|| BlockComponents {
                        token_count: block.token_count,
                        tier_masks: Vec::new(),
                    });
                    components.tier_masks.push((*tier, *mask));
                } else {
                    view.hashes_by_tier.entry(*tier).or_default().push((
                        *hash,
                        *mask,
                        block.token_count,
                    ));
                }
            }
        }

        let workers = worker_order
            .into_iter()
            .filter_map(|worker| by_worker.remove(worker))
            .collect();
        (workers, matched_hashes)
    }

    fn collect_prefix_inputs_locked(state: &State, hashes: &[i64]) -> Vec<WorkerPrefixInput> {
        Self::collect_worker_views(state, hashes, true)
            .0
            .into_iter()
            .map(|worker| WorkerPrefixInput {
                worker_id: worker.worker_id,
                address: worker.address,
                spec: worker.spec,
                blocks: worker.blocks,
            })
            .collect()
    }

    async fn do_match_prefix(
        &self,
        req: MatchExternalKvPrefixRequest,
    ) -> Result<MatchExternalKvPrefixResponse, Status> {
        let limit = prefix_limit(req.hashes.len(), req.max_blocks);
        let hashes = &req.hashes[..limit];
        if hashes.is_empty() {
            return Ok(MatchExternalKvPrefixResponse::default());
        }

        // Only workers holding block zero can own a non-empty prefix, so the
        // candidate set and addresses are captured up front and each candidate
        // reuses one scanner and one block view. Long component-aware scans
        // release the read lock between bounded chunks so concurrent writers
        // are not starved; any candidate invalidated between chunks is frozen
        // at its already-verified prefix (never stitching a phantom prefix).
        let mut entries;
        let mut candidates: Vec<PrefixCandidate>;
        let candidate_by_id: HashMap<String, usize>;
        let mut present: Vec<bool>;
        let mut block_views: Vec<BlockComponents>;
        let mut next_idx = 0usize;

        {
            let state = self.read_state().await;
            let Some(first) = state
                .blocks
                .get(&hashes[0])
                .filter(|block| !block.placements.is_empty())
            else {
                return Ok(MatchExternalKvPrefixResponse {
                    matches: Vec::new(),
                    best_prefix_blocks: 0,
                    blocks_read: 1,
                });
            };
            let known_prefix_len = known_request_prefix_len(&state, hashes).unwrap_or(0);
            let fast_worker_ids: HashSet<&str> = if known_prefix_len > 0 {
                first
                    .prefix_complete_workers
                    .iter()
                    .filter_map(|worker_id| {
                        state.workers.get(worker_id).and_then(|worker| {
                            (fast_path_kind(worker).is_some() && !worker.address.is_empty())
                                .then_some(worker_id.as_str())
                        })
                    })
                    .collect()
            } else {
                HashSet::new()
            };
            let mut seen = HashSet::new();
            candidates = first
                .placements
                .keys()
                .filter(|(worker, _)| {
                    !fast_worker_ids.contains(worker.as_str()) && seen.insert(worker.as_str())
                })
                .map(|(worker, _)| {
                    let metadata = state.workers.get(worker);
                    PrefixCandidate {
                        address: metadata
                            .map(|worker| worker.address.clone())
                            .unwrap_or_default(),
                        scanner: WorkerPrefixScanner::new(
                            metadata.and_then(|worker| worker.spec.as_ref()),
                        ),
                        expected_generation: metadata
                            .map(|worker| worker.invalidation_generation)
                            .unwrap_or(0),
                        expected_revoke_seq: metadata.map(|worker| worker.revoke_seq).unwrap_or(0),
                        frozen: false,
                        worker_id: worker.clone(),
                    }
                })
                .collect();
            entries = Vec::with_capacity(fast_worker_ids.len() + candidates.len());
            let mut unresolved = fast_worker_ids;
            for (index, hash) in hashes[..known_prefix_len].iter().enumerate().rev() {
                if unresolved.is_empty() {
                    break;
                }
                if let Some(block) = state.blocks.get(hash) {
                    for worker_id in &block.prefix_complete_workers {
                        if unresolved.remove(worker_id.as_str()) {
                            if let Some(worker) = state.workers.get(worker_id) {
                                entries.push((
                                    worker_id.clone(),
                                    worker.address.clone(),
                                    (index + 1) as u32,
                                ));
                            }
                        }
                    }
                }
            }

            if candidates.is_empty() {
                return Ok(assemble_prefix_response(entries, limit as u32));
            }

            candidate_by_id = candidates
                .iter()
                .enumerate()
                .map(|(index, candidate)| (candidate.worker_id.clone(), index))
                .collect();
            present = vec![false; candidates.len()];
            block_views = (0..candidates.len())
                .map(|_| BlockComponents {
                    token_count: 0,
                    tier_masks: Vec::new(),
                })
                .collect();

            // Reuse the setup read guard for chunk 0 so short queries acquire
            // the read lock only once.
            let mut blocks_in_chunk = 0usize;
            let mut work_in_chunk = 0usize;
            while next_idx < hashes.len() {
                if blocks_in_chunk > 0
                    && (blocks_in_chunk >= PREFIX_SCAN_MAX_CHUNK_BLOCKS
                        || work_in_chunk >= PREFIX_SCAN_WORK_BUDGET)
                {
                    break;
                }
                work_in_chunk += Self::scan_prefix_block(
                    &state,
                    hashes[next_idx],
                    &candidate_by_id,
                    &mut candidates,
                    &mut present,
                    &mut block_views,
                );
                blocks_in_chunk += 1;
                next_idx += 1;
            }
        }

        let mut scanned_hashes: HashSet<i64> = HashSet::new();
        let mut scanned_overflowed = false;
        let mut chunk_start = 0usize;

        while next_idx < hashes.len() {
            // Update the bounded scanned-prefix membership index outside the
            // read lock so subsequent revoke checks are O(missed) per candidate.
            if !scanned_overflowed {
                for &h in &hashes[chunk_start..next_idx] {
                    if scanned_hashes.len() >= MAX_TRACKED_SCANNED_HASHES
                        && !scanned_hashes.contains(&h)
                    {
                        scanned_overflowed = true;
                        scanned_hashes.clear();
                        break;
                    }
                    scanned_hashes.insert(h);
                }
            }
            tokio::task::yield_now().await;
            let state = self.read_state().await;
            let mut work_in_chunk = 0usize;
            for candidate in &mut candidates {
                if candidate.frozen {
                    continue;
                }
                let Some(worker) = state.workers.get(&candidate.worker_id) else {
                    candidate.frozen = true;
                    continue;
                };
                if worker.invalidation_generation != candidate.expected_generation {
                    candidate.frozen = true;
                    continue;
                }
                if worker.revoke_seq != candidate.expected_revoke_seq {
                    let missed = worker
                        .revoke_seq
                        .wrapping_sub(candidate.expected_revoke_seq);
                    if scanned_overflowed || missed > worker.recent_revokes.len() as u64 {
                        // Either the scanned-hash set or the revoke ring
                        // overflowed between chunks; freeze conservatively.
                        candidate.frozen = true;
                        continue;
                    }
                    let missed_usize = missed as usize;
                    work_in_chunk += missed_usize;
                    let start_idx = worker.recent_revokes.len() - missed_usize;
                    if worker
                        .recent_revokes
                        .range(start_idx..)
                        .any(|h| scanned_hashes.contains(h))
                    {
                        candidate.frozen = true;
                        continue;
                    }
                    candidate.expected_revoke_seq = worker.revoke_seq;
                }
            }
            if candidates.iter().all(|c| c.frozen) {
                break;
            }
            chunk_start = next_idx;
            let mut blocks_in_chunk = 0usize;
            while next_idx < hashes.len() {
                if blocks_in_chunk > 0
                    && (blocks_in_chunk >= PREFIX_SCAN_MAX_CHUNK_BLOCKS
                        || work_in_chunk >= PREFIX_SCAN_WORK_BUDGET)
                {
                    break;
                }
                work_in_chunk += Self::scan_prefix_block(
                    &state,
                    hashes[next_idx],
                    &candidate_by_id,
                    &mut candidates,
                    &mut present,
                    &mut block_views,
                );
                blocks_in_chunk += 1;
                next_idx += 1;
            }
        }

        entries.extend(candidates.into_iter().filter_map(|candidate| {
            let prefix = candidate.scanner.prefix();
            (!candidate.address.is_empty() && prefix > 0).then_some((
                candidate.worker_id,
                candidate.address,
                prefix,
            ))
        }));
        Ok(assemble_prefix_response(entries, limit as u32))
    }

    fn scan_prefix_block(
        state: &State,
        hash: i64,
        candidate_by_id: &HashMap<String, usize>,
        candidates: &mut [PrefixCandidate],
        present: &mut [bool],
        block_views: &mut [BlockComponents],
    ) -> usize {
        present.fill(false);
        for block in block_views.iter_mut() {
            block.token_count = 0;
            block.tier_masks.clear();
        }
        let mut work = candidates.len();
        if let Some(block) = state.blocks.get(&hash) {
            work += block.placements.len();
            for ((worker, tier), mask) in &block.placements {
                let Some(&index) = candidate_by_id.get(worker) else {
                    continue;
                };
                if candidates[index].frozen {
                    continue;
                }
                present[index] = true;
                block_views[index].token_count = block.token_count;
                block_views[index].tier_masks.push((*tier, *mask));
            }
        }
        for (index, candidate) in candidates.iter_mut().enumerate() {
            if candidate.frozen {
                continue;
            }
            candidate
                .scanner
                .push(present[index].then_some(&block_views[index]));
        }
        work
    }

    async fn do_hit_counts(
        &self,
        req: GetExternalKvHitCountsRequest,
    ) -> Result<GetExternalKvHitCountsResponse, Status> {
        let state = self.read_state().await;
        let entries = dedup_preserve_order(&req.hashes)
            .into_iter()
            .filter_map(|hash| {
                state
                    .hit_counts
                    .get(&hash)
                    .copied()
                    .map(|hit_count_total| HitCountEntry {
                        hash,
                        hit_count_total,
                    })
            })
            .collect();
        Ok(GetExternalKvHitCountsResponse { entries })
    }
}

fn fast_path_kind(worker: &WorkerRecord) -> Option<FastPathKind> {
    if worker.placement_only {
        return None;
    }
    match worker.spec.as_ref() {
        None if worker.component_placement_count == 0 => Some(FastPathKind::Legacy),
        Some(spec) if spec.version <= 1 && spec.components == COMPONENT_FULL => {
            Some(FastPathKind::FullOnly {
                tier_mask: spec.full_tier_mask,
            })
        }
        _ => None,
    }
}

fn tier_in_mask(mask: u32, tier: i32) -> bool {
    tier >= 0 && mask & (1u32 << tier) != 0
}

fn block_servable(state: &State, hash: i64, worker_id: &str, kind: FastPathKind) -> bool {
    match kind {
        // A globally component-free legacy worker only needs membership, which
        // its reverse holdings index answers without scanning every other
        // worker placed on this popular block.
        FastPathKind::Legacy => state.workers.get(worker_id).is_some_and(|worker| {
            worker
                .holdings
                .values()
                .any(|hashes| hashes.contains(&hash))
        }),
        FastPathKind::FullOnly { tier_mask } => {
            let indexer_tiers =
                (1 << (TierType::TierHbm as u32)) | (1 << (TierType::TierDram as u32));
            state.blocks.get(&hash).is_some_and(|block| {
                block.placements.iter().any(|((worker, tier), mask)| {
                    worker == worker_id
                        && mask & COMPONENT_FULL != 0
                        && tier_in_mask(indexer_tiers & tier_mask, *tier)
                })
            })
        }
    }
}

#[cfg(test)]
fn link_report_chain(
    state: &mut State,
    parent_block_hash: Option<i64>,
    hashes: &[i64],
) -> Result<(), Status> {
    let mut planned_parents = HashMap::with_capacity(hashes.len());
    validate_report_chain(state, &mut planned_parents, parent_block_hash, hashes)?;
    validate_parent_graph_acyclic(state, &planned_parents)?;

    apply_report_chain(state, parent_block_hash, hashes);
    Ok(())
}

fn apply_report_chain(state: &mut State, parent_block_hash: Option<i64>, hashes: &[i64]) {
    let mut parent = parent_block_hash.map_or(ParentLink::Root, ParentLink::Hash);
    for hash in hashes {
        if let ParentLink::Hash(parent_hash) = parent {
            state
                .blocks
                .entry(parent_hash)
                .or_default()
                .children
                .insert(*hash);
        }
        state.blocks.entry(*hash).or_default().parent = parent;
        parent = ParentLink::Hash(*hash);
    }
}

fn validate_actions(state: &State, actions: &[ExternalKvAction]) -> Result<(), Status> {
    let mut planned_parents = HashMap::new();
    for action in actions {
        match ExternalKvActionType::try_from(action.r#type) {
            Ok(ExternalKvActionType::ActionReport) => validate_report_chain(
                state,
                &mut planned_parents,
                action.parent_block_hash,
                &action.hashes,
            )?,
            Ok(ExternalKvActionType::ActionReportPlacement)
            | Ok(ExternalKvActionType::ActionRevoke)
            | Ok(ExternalKvActionType::ActionClearAllAtTier) => {}
            Ok(ExternalKvActionType::ActionUnknown) | Err(_) => {
                return Err(Status::invalid_argument("unsupported action type"));
            }
        }
    }
    validate_parent_graph_acyclic(state, &planned_parents)
}

fn validate_report_chain(
    state: &State,
    planned_parents: &mut HashMap<i64, ParentLink>,
    parent_block_hash: Option<i64>,
    hashes: &[i64],
) -> Result<(), Status> {
    let mut parent = parent_block_hash.map_or(ParentLink::Root, ParentLink::Hash);
    for hash in hashes {
        if parent == ParentLink::Hash(*hash) {
            return Err(Status::invalid_argument(
                "block hash cannot be its own parent",
            ));
        }
        let existing = planned_parents
            .get(hash)
            .copied()
            .or_else(|| state.blocks.get(hash).map(|block| block.parent))
            .unwrap_or_default();
        if existing != ParentLink::Unknown && existing != parent {
            return Err(Status::invalid_argument(format!(
                "block hash {hash} was reported with conflicting parents"
            )));
        }
        planned_parents.insert(*hash, parent);
        parent = ParentLink::Hash(*hash);
    }
    Ok(())
}

fn validate_parent_graph_acyclic(
    state: &State,
    planned_parents: &HashMap<i64, ParentLink>,
) -> Result<(), Status> {
    let mut complete = HashSet::new();
    for start in planned_parents.keys().copied() {
        if complete.contains(&start) {
            continue;
        }

        let mut path = Vec::new();
        let mut on_path = HashSet::new();
        let mut current = start;
        loop {
            if complete.contains(&current) {
                break;
            }
            if !on_path.insert(current) {
                return Err(Status::invalid_argument(
                    "report would create a parent cycle",
                ));
            }
            path.push(current);

            let parent = planned_parents
                .get(&current)
                .copied()
                .or_else(|| state.blocks.get(&current).map(|block| block.parent))
                .unwrap_or_default();
            match parent {
                ParentLink::Hash(parent) => current = parent,
                ParentLink::Unknown | ParentLink::Root => break,
            }
        }
        complete.extend(path);
    }
    Ok(())
}

fn adjust_component_placement_count(
    state: &mut State,
    worker_id: &str,
    old_mask: Option<u32>,
    new_mask: Option<u32>,
) {
    let worker = state.workers.entry(worker_id.to_string()).or_default();
    if old_mask.is_some_and(|mask| mask != 0) {
        worker.component_placement_count = worker.component_placement_count.saturating_sub(1);
    }
    if new_mask.is_some_and(|mask| mask != 0) {
        worker.component_placement_count = worker.component_placement_count.saturating_add(1);
    }
}

fn recompute_worker_subtrees(
    state: &mut State,
    worker_id: &str,
    roots: impl IntoIterator<Item = i64>,
) {
    let kind = state.workers.get(worker_id).and_then(fast_path_kind);
    let mut queue: VecDeque<i64> = roots.into_iter().collect();
    let mut visited = HashSet::new();
    while let Some(hash) = queue.pop_front() {
        if !visited.insert(hash) {
            continue;
        }
        let Some(block) = state.blocks.get(&hash) else {
            continue;
        };
        let parent_complete = match block.parent {
            ParentLink::Unknown => false,
            ParentLink::Root => true,
            ParentLink::Hash(parent) => state
                .blocks
                .get(&parent)
                .is_some_and(|parent| parent.prefix_complete_workers.contains(worker_id)),
        };
        let complete = kind
            .is_some_and(|kind| parent_complete && block_servable(state, hash, worker_id, kind));
        let children: Vec<i64> = block.children.iter().copied().collect();
        let block = state.blocks.get_mut(&hash).expect("block exists");
        if complete {
            block.prefix_complete_workers.insert(worker_id.to_string());
        } else {
            block.prefix_complete_workers.remove(worker_id);
        }
        queue.extend(children);
    }
}

/// Returns direct children held by this worker but outside the current REPORT chain.
fn external_children_held_by_worker(
    state: &State,
    worker_id: &str,
    reported_hashes: &HashSet<i64>,
    parent: i64,
) -> Vec<i64> {
    state
        .blocks
        .get(&parent)
        .into_iter()
        .flat_map(|block| block.children.iter().copied())
        .filter(|child| {
            !reported_hashes.contains(child)
                && state.blocks.get(child).is_some_and(|child| {
                    child
                        .placements
                        .keys()
                        .any(|(worker, _)| worker == worker_id)
                })
        })
        .collect()
}

/// Refreshes derived prefix state along a closed linear REPORT chain.
///
/// The caller has verified that no node in the chain has an external child.
fn refresh_linear_report_chain_prefix_completeness(
    state: &mut State,
    worker_id: &str,
    hashes: &[i64],
) -> Vec<i64> {
    let kind = state.workers.get(worker_id).and_then(fast_path_kind);
    let reported_hashes: HashSet<i64> = hashes.iter().copied().collect();
    let mut external_dirty_roots = Vec::new();
    let mut parent_complete = hashes
        .first()
        .and_then(|hash| state.blocks.get(hash))
        .is_some_and(|block| match block.parent {
            ParentLink::Root => true,
            ParentLink::Hash(parent) => state
                .blocks
                .get(&parent)
                .is_some_and(|parent| parent.prefix_complete_workers.contains(worker_id)),
            ParentLink::Unknown => false,
        });

    for hash in hashes {
        let was_complete = state
            .blocks
            .get(hash)
            .is_some_and(|block| block.prefix_complete_workers.contains(worker_id));
        let complete = kind
            .is_some_and(|kind| parent_complete && block_servable(state, *hash, worker_id, kind));
        if was_complete != complete {
            external_dirty_roots.extend(external_children_held_by_worker(
                state,
                worker_id,
                &reported_hashes,
                *hash,
            ));
        }
        let Some(block) = state.blocks.get_mut(hash) else {
            continue;
        };
        if complete {
            block.prefix_complete_workers.insert(worker_id.to_string());
        } else {
            block.prefix_complete_workers.remove(worker_id);
        }
        parent_complete = complete;
    }
    external_dirty_roots
}

/// Returns the length of the longest leading request chain already known to the
/// Indexer. A missing block starts the normal uncached suffix; a present block
/// with the wrong parent is a chain conflict and disables the derived fast path.
fn known_request_prefix_len(state: &State, hashes: &[i64]) -> Option<usize> {
    let mut known = 0;
    for (index, hash) in hashes.iter().enumerate() {
        let expected = if index == 0 {
            ParentLink::Root
        } else {
            ParentLink::Hash(hashes[index - 1])
        };
        let Some(block) = state.blocks.get(hash) else {
            break;
        };
        if block.parent != expected {
            return None;
        }
        known += 1;
    }
    Some(known)
}

fn revoke_one(state: &mut State, worker_id: &str, hash: &i64, tier: i32) -> bool {
    let mut removed_mask = None;
    if let Some(block) = state.blocks.get_mut(hash) {
        removed_mask = block.placements.remove(&(worker_id.to_string(), tier));
    }
    adjust_component_placement_count(state, worker_id, removed_mask, None);

    if let Some(worker) = state.workers.get_mut(worker_id) {
        if let Some(hashes) = worker.holdings.get_mut(&tier) {
            hashes.remove(hash);
            if hashes.is_empty() {
                worker.holdings.remove(&tier);
            }
        }
    }

    if state
        .blocks
        .get(hash)
        .is_some_and(|block| block.placements.is_empty())
    {
        state.hit_counts.remove(hash);
    }
    removed_mask.is_some()
}

fn prune_empty_leaf(state: &mut State, mut hash: i64) {
    loop {
        let Some(block) = state.blocks.get(&hash) else {
            return;
        };
        if !block.placements.is_empty()
            || !block.children.is_empty()
            || !block.prefix_complete_workers.is_empty()
        {
            return;
        }
        let parent = block.parent;
        state.blocks.remove(&hash);
        let ParentLink::Hash(parent_hash) = parent else {
            return;
        };
        if let Some(parent) = state.blocks.get_mut(&parent_hash) {
            parent.children.remove(&hash);
        }
        hash = parent_hash;
    }
}

fn dedup_preserve_order(hashes: &[i64]) -> Vec<i64> {
    let mut seen = HashSet::new();
    hashes
        .iter()
        .filter(|hash| seen.insert(**hash))
        .copied()
        .collect()
}

#[tonic::async_trait]
impl KvIndexerBackend for InMemoryKvIndexerBackend {
    async fn apply_external_kv_batch(
        &self,
        request: ApplyExternalKvBatchRequest,
    ) -> Result<ApplyExternalKvBatchResponse, Status> {
        self.apply(request).await
    }

    async fn match_external_kv(
        &self,
        request: MatchExternalKvRequest,
    ) -> Result<MatchExternalKvResponse, Status> {
        self.do_match(request).await
    }

    async fn collect_worker_prefix_inputs(
        &self,
        hashes: &[i64],
    ) -> Result<Vec<WorkerPrefixInput>, Status> {
        let state = self.read_state().await;
        Ok(Self::collect_prefix_inputs_locked(&state, hashes))
    }

    async fn match_external_kv_prefix(
        &self,
        request: MatchExternalKvPrefixRequest,
    ) -> Result<MatchExternalKvPrefixResponse, Status> {
        self.do_match_prefix(request).await
    }

    async fn get_external_kv_hit_counts(
        &self,
        request: GetExternalKvHitCountsRequest,
    ) -> Result<GetExternalKvHitCountsResponse, Status> {
        self.do_hit_counts(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn dedup_keeps_first_seen_order() {
        let hashes = vec![1, -2, 1, 3];
        assert_eq!(dedup_preserve_order(&hashes), vec![1, -2, 3]);
    }

    #[tokio::test]
    async fn match_without_hit_count_uses_shared_lock() {
        let backend = Arc::new(InMemoryKvIndexerBackend::new());
        let read_guard = backend.read_state().await;
        let query_backend = Arc::clone(&backend);

        tokio::time::timeout(
            Duration::from_secs(1),
            query_backend.do_match(MatchExternalKvRequest {
                hashes: vec![-1],
                count_as_hit: false,
            }),
        )
        .await
        .expect("read-only match should not wait for another reader")
        .unwrap();
        drop(read_guard);
    }

    fn noop_waker() -> std::task::Waker {
        struct NoopWake;
        impl std::task::Wake for NoopWake {
            fn wake(self: Arc<Self>) {}
        }
        std::task::Waker::from(Arc::new(NoopWake))
    }

    #[tokio::test]
    async fn chunked_prefix_scan_yields_lock_mid_scan_and_freezes_invalidated_worker() {
        use std::future::Future;
        use std::task::{Context, Poll};

        let backend = Arc::new(InMemoryKvIndexerBackend::new());
        let chain_len = (PREFIX_SCAN_MAX_CHUNK_BLOCKS * 2 + 1) as i64;
        let hashes: Vec<i64> = (1..=chain_len).collect();
        let masks = vec![COMPONENT_FULL | 2; hashes.len()];
        let sizes = vec![256u32; hashes.len()];
        let spec = WorkerCacheSpec {
            version: 1,
            components: COMPONENT_FULL | 2,
            swa_window_tokens: 4096,
            full_tier_mask: 1 << (TierType::TierHbm as i32),
            swa_tier_mask: 1 << (TierType::TierHbm as i32),
            mamba_tier_mask: 0,
        };
        // Seed w0 with chunk 0 only, w1 with the full chain + an actually
        // seeded unrelated block (999_999), and w2 with the full chain +
        // MAX_RECENT_REVOKES + 1 seeded unrelated blocks for overflow testing.
        let chunk0 = PREFIX_SCAN_MAX_CHUNK_BLOCKS;
        let overflow_hashes: Vec<i64> =
            (500_000..500_000 + MAX_RECENT_REVOKES as i64 + 1).collect();
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w0".to_string(),
                worker_address: "10.0.0.1:8000".to_string(),
                seq: 1,
                cache_spec: Some(spec),
                actions: vec![ExternalKvAction {
                    r#type: ExternalKvActionType::ActionReport as i32,
                    tier: TierType::TierHbm as i32,
                    hashes: hashes[..chunk0].to_vec(),
                    component_masks: masks[..chunk0].to_vec(),
                    block_sizes: sizes[..chunk0].to_vec(),
                    parent_block_hash: None,
                }],
            })
            .await
            .unwrap();
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w1".to_string(),
                worker_address: "10.0.0.2:8000".to_string(),
                seq: 1,
                cache_spec: Some(spec),
                actions: vec![
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: hashes.clone(),
                        component_masks: masks.clone(),
                        block_sizes: sizes.clone(),
                        parent_block_hash: None,
                    },
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: vec![999_999],
                        component_masks: vec![COMPONENT_FULL | 2],
                        block_sizes: vec![256],
                        parent_block_hash: None,
                    },
                ],
            })
            .await
            .unwrap();
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w2".to_string(),
                worker_address: "10.0.0.3:8000".to_string(),
                seq: 1,
                cache_spec: Some(spec),
                actions: vec![
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: hashes.clone(),
                        component_masks: masks.clone(),
                        block_sizes: sizes.clone(),
                        parent_block_hash: None,
                    },
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: overflow_hashes.clone(),
                        component_masks: vec![COMPONENT_FULL | 2; overflow_hashes.len()],
                        block_sizes: vec![256; overflow_hashes.len()],
                        parent_block_hash: None,
                    },
                ],
            })
            .await
            .unwrap();

        // Poll the prefix scan future ONCE: it completes chunk 0 and suspends
        // at yield_now() with the read lock released (fails on main where the
        // scan runs synchronously under one read guard).
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut scan_fut = Box::pin(backend.match_external_kv_prefix(
            MatchExternalKvPrefixRequest {
                hashes: hashes.clone(),
                max_blocks: 0,
            },
        ));
        assert!(
            matches!(scan_fut.as_mut().poll(&mut cx), Poll::Pending),
            "multi-chunk prefix scan must yield between chunks"
        );

        // While the scan is suspended mid-flight, an apply MUST immediately
        // acquire the write lock on a single poll (fails immediately instead of
        // hanging if a regression keeps the read lock held).
        // 1) w0 revokes its already-scanned chunk 0 and reports chunk 1..end ->
        //    must freeze at chunk 0 (no phantom prefix).
        let mut apply_w0 = Box::pin(
            backend.apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w0".to_string(),
                worker_address: "10.0.0.1:8000".to_string(),
                seq: 2,
                cache_spec: Some(spec),
                actions: vec![
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionRevoke as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: hashes[..chunk0].to_vec(),
                        component_masks: Vec::new(),
                        block_sizes: Vec::new(),
                        parent_block_hash: None,
                    },
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: hashes[chunk0..].to_vec(),
                        component_masks: masks[chunk0..].to_vec(),
                        block_sizes: sizes[chunk0..].to_vec(),
                        parent_block_hash: Some(hashes[chunk0 - 1]),
                    },
                ],
            }),
        );
        assert!(
            matches!(apply_w0.as_mut().poll(&mut cx), Poll::Ready(Ok(_))),
            "apply must acquire the write lock immediately while scan is yielded"
        );

        // 2) w1 revokes a seeded unrelated hash, grows the mask on already-
        //    scanned hashes[0], and receives an additive report -> must NOT freeze.
        let mut apply_w1 = Box::pin(
            backend.apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w1".to_string(),
                worker_address: "10.0.0.2:8000".to_string(),
                seq: 2,
                cache_spec: Some(spec),
                actions: vec![
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionRevoke as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: vec![999_999],
                        component_masks: Vec::new(),
                        block_sizes: Vec::new(),
                        parent_block_hash: None,
                    },
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: vec![hashes[0]],
                        component_masks: vec![COMPONENT_FULL | 2 | 4],
                        block_sizes: vec![256],
                        parent_block_hash: None,
                    },
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: vec![999_998],
                        component_masks: vec![COMPONENT_FULL | 2],
                        block_sizes: vec![256],
                        parent_block_hash: None,
                    },
                ],
            }),
        );
        assert!(matches!(
            apply_w1.as_mut().poll(&mut cx),
            Poll::Ready(Ok(_))
        ));

        // 3) w2 experiences MAX_RECENT_REVOKES + 1 real unrelated revokes ->
        //    ring overflows and conservatively freezes at chunk 0.
        let mut apply_w2 = Box::pin(
            backend.apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w2".to_string(),
                worker_address: "10.0.0.3:8000".to_string(),
                seq: 2,
                cache_spec: Some(spec),
                actions: vec![ExternalKvAction {
                    r#type: ExternalKvActionType::ActionRevoke as i32,
                    tier: TierType::TierHbm as i32,
                    hashes: overflow_hashes,
                    component_masks: Vec::new(),
                    block_sizes: Vec::new(),
                    parent_block_hash: None,
                }],
            }),
        );
        assert!(matches!(
            apply_w2.as_mut().poll(&mut cx),
            Poll::Ready(Ok(_))
        ));

        // Finish scanning: w1 matches the full chain, while w0 (scanned revoke)
        // and w2 (ring overflow) are frozen at chunk0.
        let resp = scan_fut.await.unwrap();
        let prefix_of = |wid: &str| {
            resp.matches
                .iter()
                .find(|m| m.worker_id == wid)
                .map(|m| m.matched_prefix_blocks)
                .unwrap_or(0)
        };
        assert_eq!(prefix_of("w0"), chunk0 as u32);
        assert_eq!(prefix_of("w1"), chain_len as u32);
        assert_eq!(prefix_of("w2"), chunk0 as u32);
    }

    #[tokio::test]
    async fn chunked_prefix_scan_freezes_on_clear_mask_shrink_and_metadata_change() {
        use std::future::Future;
        use std::task::{Context, Poll};

        let backend = InMemoryKvIndexerBackend::new();
        let chain_len = PREFIX_SCAN_MAX_CHUNK_BLOCKS * 2;
        let hashes: Vec<i64> = (1..=chain_len as i64).collect();
        let masks = vec![COMPONENT_FULL | 2; chain_len];
        let sizes = vec![16u32; chain_len];
        let spec = WorkerCacheSpec {
            version: 1,
            components: COMPONENT_FULL | 2,
            swa_window_tokens: 4096,
            full_tier_mask: 1 << (TierType::TierHbm as i32),
            swa_tier_mask: 1 << (TierType::TierHbm as i32),
            mamba_tier_mask: 0,
        };
        let chunk0 = PREFIX_SCAN_MAX_CHUNK_BLOCKS;

        for (wid, addr) in [
            ("w_clear", "10.0.0.1:8000"),
            ("w_shrink", "10.0.0.2:8000"),
            ("w_addr", "10.0.0.3:8000"),
            ("w_unrelated_shrink", "10.0.0.4:8000"),
        ] {
            backend
                .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                    worker_id: wid.to_string(),
                    worker_address: addr.to_string(),
                    seq: 1,
                    cache_spec: Some(spec),
                    actions: vec![
                        ExternalKvAction {
                            r#type: ExternalKvActionType::ActionReport as i32,
                            tier: TierType::TierHbm as i32,
                            hashes: hashes.clone(),
                            component_masks: masks.clone(),
                            block_sizes: sizes.clone(),
                            parent_block_hash: None,
                        },
                        ExternalKvAction {
                            r#type: ExternalKvActionType::ActionReport as i32,
                            tier: TierType::TierHbm as i32,
                            hashes: vec![888_888],
                            component_masks: vec![COMPONENT_FULL | 2],
                            block_sizes: vec![16],
                            parent_block_hash: None,
                        },
                    ],
                })
                .await
                .unwrap();
        }

        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut scan_fut = Box::pin(backend.match_external_kv_prefix(
            MatchExternalKvPrefixRequest {
                hashes: hashes.clone(),
                max_blocks: 0,
            },
        ));
        assert!(matches!(scan_fut.as_mut().poll(&mut cx), Poll::Pending));

        // 1) CLEAR_ALL_AT_TIER + re-report suffix on w_clear: without generation
        //    bump, w_clear would stitch a phantom full-chain prefix.
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w_clear".to_string(),
                worker_address: "10.0.0.1:8000".to_string(),
                seq: 2,
                cache_spec: Some(spec),
                actions: vec![
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionClearAllAtTier as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: Vec::new(),
                        component_masks: Vec::new(),
                        block_sizes: Vec::new(),
                        parent_block_hash: None,
                    },
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: hashes[chunk0..].to_vec(),
                        component_masks: masks[chunk0..].to_vec(),
                        block_sizes: sizes[chunk0..].to_vec(),
                        parent_block_hash: Some(hashes[chunk0 - 1]),
                    },
                ],
            })
            .await
            .unwrap();
        // 2) Component-mask shrink on scanned block 0 -> must freeze w_shrink
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w_shrink".to_string(),
                worker_address: "10.0.0.2:8000".to_string(),
                seq: 2,
                cache_spec: Some(spec),
                actions: vec![ExternalKvAction {
                    r#type: ExternalKvActionType::ActionReport as i32,
                    tier: TierType::TierHbm as i32,
                    hashes: vec![hashes[0]],
                    component_masks: vec![COMPONENT_FULL],
                    block_sizes: vec![16],
                    parent_block_hash: None,
                }],
            })
            .await
            .unwrap();
        // 3) Address change on w_addr -> must freeze w_addr
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w_addr".to_string(),
                worker_address: "10.0.0.99:8000".to_string(),
                seq: 2,
                cache_spec: Some(spec),
                actions: Vec::new(),
            })
            .await
            .unwrap();
        // 4) Component-mask shrink on an UNRELATED block (e.g. SWA window slide)
        //    must NOT freeze w_unrelated_shrink.
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w_unrelated_shrink".to_string(),
                worker_address: "10.0.0.4:8000".to_string(),
                seq: 2,
                cache_spec: Some(spec),
                actions: vec![ExternalKvAction {
                    r#type: ExternalKvActionType::ActionReport as i32,
                    tier: TierType::TierHbm as i32,
                    hashes: vec![888_888],
                    component_masks: vec![COMPONENT_FULL],
                    block_sizes: vec![16],
                    parent_block_hash: None,
                }],
            })
            .await
            .unwrap();

        let resp = scan_fut.await.unwrap();
        let prefix_of = |wid: &str| {
            resp.matches
                .iter()
                .find(|m| m.worker_id == wid)
                .map(|m| m.matched_prefix_blocks)
                .unwrap_or(0)
        };
        for wid in ["w_clear", "w_shrink", "w_addr"] {
            assert_eq!(prefix_of(wid), chunk0 as u32, "{wid} must freeze at chunk0");
        }
        assert_eq!(
            prefix_of("w_unrelated_shrink"),
            chain_len as u32,
            "unrelated mask shrink must not truncate prefix scan"
        );
    }

    #[tokio::test]
    async fn chunked_prefix_scan_respects_dynamic_placement_work_budget() {
        use std::future::Future;
        use std::task::{Context, Poll};

        let backend = InMemoryKvIndexerBackend::new();
        // Chain is shorter than PREFIX_SCAN_MAX_CHUNK_BLOCKS, but block 1 has
        // enough placements to exhaust PREFIX_SCAN_WORK_BUDGET on its own.
        let hashes: Vec<i64> = vec![10, 11, 12];
        let spec = WorkerCacheSpec {
            version: 1,
            components: COMPONENT_FULL | 2,
            swa_window_tokens: 4096,
            full_tier_mask: 1 << (TierType::TierHbm as i32),
            swa_tier_mask: 1 << (TierType::TierHbm as i32),
            mamba_tier_mask: 0,
        };
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "slow".to_string(),
                worker_address: "10.0.0.1:8000".to_string(),
                seq: 1,
                cache_spec: Some(spec),
                actions: vec![ExternalKvAction {
                    r#type: ExternalKvActionType::ActionReport as i32,
                    tier: TierType::TierHbm as i32,
                    hashes: hashes.clone(),
                    component_masks: vec![COMPONENT_FULL | 2; hashes.len()],
                    block_sizes: vec![16; hashes.len()],
                    parent_block_hash: None,
                }],
            })
            .await
            .unwrap();
        {
            let mut state = backend.write_state().await;
            let block1 = state.blocks.get_mut(&11).unwrap();
            for i in 0..PREFIX_SCAN_WORK_BUDGET {
                block1
                    .placements
                    .insert((format!("other-{i}"), TierType::TierHbm as i32), 0);
            }
        }

        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut scan_fut = Box::pin(backend.match_external_kv_prefix(
            MatchExternalKvPrefixRequest {
                hashes: hashes.clone(),
                max_blocks: 0,
            },
        ));
        // Must yield after block 1 exhausts the placement budget, even though
        // block 0 only had 1 placement and hashes.len() < 128.
        assert!(
            matches!(scan_fut.as_mut().poll(&mut cx), Poll::Pending),
            "oversized later block must trigger early yield"
        );
        let resp = scan_fut.await.unwrap();
        assert_eq!(resp.best_prefix_blocks, 3);
    }

    #[tokio::test]
    async fn long_prefix_scan_under_sustained_unrelated_revokes_stays_linear() {
        use std::future::Future;
        use std::task::{Context, Poll};

        let backend = InMemoryKvIndexerBackend::new();
        // Longer than PREFIX_SCAN_WORK_BUDGET (8192) to guard against O(N^2)
        // rescanning or 1-block-per-chunk collapse under steady eviction churn.
        let chain_len = PREFIX_SCAN_WORK_BUDGET + PREFIX_SCAN_MAX_CHUNK_BLOCKS * 10;
        let hashes: Vec<i64> = (1..=chain_len as i64).collect();
        let spec = WorkerCacheSpec {
            version: 1,
            components: COMPONENT_FULL | 2,
            swa_window_tokens: 4096,
            full_tier_mask: 1 << (TierType::TierHbm as i32),
            swa_tier_mask: 1 << (TierType::TierHbm as i32),
            mamba_tier_mask: 0,
        };
        let unrelated_count = chain_len / PREFIX_SCAN_MAX_CHUNK_BLOCKS + 8;
        let unrelated: Vec<i64> = (1_000_000..1_000_000 + unrelated_count as i64).collect();
        backend
            .apply_external_kv_batch(ApplyExternalKvBatchRequest {
                worker_id: "w0".to_string(),
                worker_address: "10.0.0.1:8000".to_string(),
                seq: 1,
                cache_spec: Some(spec),
                actions: vec![
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: hashes.clone(),
                        component_masks: vec![COMPONENT_FULL | 2; chain_len],
                        block_sizes: vec![16; chain_len],
                        parent_block_hash: None,
                    },
                    ExternalKvAction {
                        r#type: ExternalKvActionType::ActionReport as i32,
                        tier: TierType::TierHbm as i32,
                        hashes: unrelated.clone(),
                        component_masks: vec![COMPONENT_FULL | 2; unrelated.len()],
                        block_sizes: vec![16; unrelated.len()],
                        parent_block_hash: None,
                    },
                ],
            })
            .await
            .unwrap();

        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut scan_fut = Box::pin(backend.match_external_kv_prefix(
            MatchExternalKvPrefixRequest {
                hashes: hashes.clone(),
                max_blocks: 0,
            },
        ));
        let mut polls = 0usize;
        let max_expected_polls = chain_len.div_ceil(PREFIX_SCAN_MAX_CHUNK_BLOCKS) + 2;
        let resp = loop {
            polls += 1;
            assert!(
                polls <= max_expected_polls,
                "scan collapsed to too many chunks ({polls} > {max_expected_polls})"
            );
            match scan_fut.as_mut().poll(&mut cx) {
                Poll::Ready(res) => break res.unwrap(),
                Poll::Pending => {
                    // Inject a real unrelated revoke on every single yield.
                    let revoke_hash = unrelated[polls - 1];
                    let mut apply = Box::pin(tokio::task::unconstrained(
                        backend.apply_external_kv_batch(ApplyExternalKvBatchRequest {
                            worker_id: "w0".to_string(),
                            worker_address: "10.0.0.1:8000".to_string(),
                            seq: (polls + 1) as u64,
                            cache_spec: Some(spec),
                            actions: vec![ExternalKvAction {
                                r#type: ExternalKvActionType::ActionRevoke as i32,
                                tier: TierType::TierHbm as i32,
                                hashes: vec![revoke_hash],
                                component_masks: Vec::new(),
                                block_sizes: Vec::new(),
                                parent_block_hash: None,
                            }],
                        }),
                    ));
                    assert!(matches!(apply.as_mut().poll(&mut cx), Poll::Ready(Ok(_))));
                }
            }
        };
        assert_eq!(resp.best_prefix_blocks, chain_len as u32);
    }

    #[test]
    fn known_request_prefix_stops_at_uncached_suffix_and_rejects_conflicts() {
        let mut state = State::default();
        link_report_chain(&mut state, None, &[1, 2, 3]).unwrap();
        link_report_chain(&mut state, None, &[9]).unwrap();

        assert_eq!(known_request_prefix_len(&state, &[1, 2, 3, 4, 5]), Some(3));
        assert_eq!(known_request_prefix_len(&state, &[1, 9]), None);
    }
    #[test]
    fn conflicting_report_chain_does_not_mutate_the_graph() {
        let mut state = State::default();

        let error = link_report_chain(&mut state, None, &[1, 2, 1]).unwrap_err();

        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(state.blocks.is_empty());
    }

    #[test]
    fn cyclic_report_chain_does_not_mutate_the_graph() {
        let mut state = State::default();

        let error = link_report_chain(&mut state, Some(2), &[1, 2]).unwrap_err();

        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(state.blocks.is_empty());
    }

    #[test]
    fn cyclic_report_chain_through_existing_graph_is_rejected() {
        let mut state = State::default();
        link_report_chain(&mut state, Some(2), &[1]).unwrap();

        let error = link_report_chain(&mut state, Some(1), &[2]).unwrap_err();

        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert_eq!(state.blocks[&1].parent, ParentLink::Hash(2));
        assert_eq!(state.blocks[&2].parent, ParentLink::Unknown);
    }

    #[test]
    fn external_children_only_include_the_reporting_workers_branch() {
        let mut state = State::default();

        link_report_chain(&mut state, None, &[1, 2, 3]).unwrap();
        link_report_chain(&mut state, Some(1), &[4]).unwrap();
        state
            .blocks
            .get_mut(&4)
            .unwrap()
            .placements
            .insert(("worker-b".into(), TierType::TierHbm as i32), 0);
        let reported_hashes: HashSet<i64> = [1, 2, 3].into_iter().collect();
        assert!(
            external_children_held_by_worker(&state, "worker-a", &reported_hashes, 1,).is_empty()
        );

        state
            .blocks
            .get_mut(&4)
            .unwrap()
            .placements
            .insert(("worker-a".into(), TierType::TierHbm as i32), 0);
        assert_eq!(
            external_children_held_by_worker(&state, "worker-a", &reported_hashes, 1,),
            vec![4]
        );
    }
}
