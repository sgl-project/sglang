//! Marginal-retention scheduling and event-timeline evaluation for L2/L3 KV pools.
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap},
    hash::{Hash, Hasher},
};

pub const PRIORITY_ANCHOR: i32 = 1_800_000_000;
pub const MAX_PRIORITY_BOOST: i32 = 300_000_000;

pub fn deadline_to_priority(deadline_ms: u64, boost: i32) -> i32 {
    let ticks = (deadline_ms / 10).min((PRIORITY_ANCHOR - 1) as u64) as i32;
    (PRIORITY_ANCHOR - ticks).saturating_add(boost.clamp(0, MAX_PRIORITY_BOOST))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchResidency {
    pub gpu_resident_or_blocked: bool,
    pub host_tokens: u64,
    pub exclusive_reclaimable_tokens: u64,
    pub storage_ready_tokens: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InflightOp {
    None,
    Prefetching {
        remaining_ms: u64,
        staging_tokens: u64,
    },
    Demoting {
        remaining_ms: u64,
        reclaiming_tokens: u64,
    },
}

#[derive(Clone, Debug)]
pub struct SchedTask<K> {
    pub key: K,
    pub total_tokens: u64,
    pub missing_tokens_if_storage: u64,
    pub residency: BranchResidency,
    pub inflight: InflightOp,
    pub wait_ms: u64,
    pub prefetch_ms: u64,
    pub use_ms: u64,
    pub demote_ms: u64,
}

#[derive(Clone, Debug)]
pub struct PoolSnapshot<K> {
    pub now_ms: u64,
    pub schedulable_tokens: Option<u64>,
    pub max_hard_pin_tokens: u64,
    pub storage_read_concurrency: usize,
    pub lead_margin_ms: u64,
    /// When true, the engine can lazily evict unpinned host pages on demand, so
    /// low-value branches emit `UnpinAndPrefetch` instead of eager `Demote`.
    pub lazy_eviction: bool,
    pub tasks: Vec<SchedTask<K>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskDirective {
    Pin {
        ttl_ms: Option<u64>,
        priority: i32,
        marginal_gain_ms: i64,
    },
    Demote {
        marginal_gain_ms: i64,
    },
    UnpinAndPrefetch {
        delay_ms: u64,
        priority: i32,
        marginal_gain_ms: i64,
    },
    PrefetchNow {
        priority: i32,
    },
    PrefetchAfter {
        delay_ms: u64,
        priority: i32,
    },
    KeepInflight,
}

#[derive(Clone, Debug)]
pub struct TimelineMetrics {
    pub total_ready_delay_ms: u64,
    pub peak_tokens: u64,
    pub ready_ms: Vec<u64>,
    pub prefetch_start_ms: Vec<Option<u64>>,
}

#[derive(Clone, Debug)]
pub struct SchedulePlan<K> {
    pub directives: Vec<(K, TaskDirective)>,
    pub metrics: TimelineMetrics,
    pub next_wakeup_ms: Option<u64>,
}

pub fn compute_backward_slack<K>(
    tasks: &[SchedTask<K>],
    order: &[usize],
    concurrency: usize,
) -> Vec<i64> {
    let mut lane_deadlines = vec![i64::MAX; concurrency.max(1)];
    let mut slacks = vec![0i64; order.len()];
    for (pos, &idx) in order.iter().enumerate().rev() {
        let (lane, &latest) = lane_deadlines
            .iter()
            .enumerate()
            .max_by_key(|(_, &d)| d)
            .expect("lane");
        let start = (tasks[idx].wait_ms as i64)
            .min(latest)
            .saturating_sub(tasks[idx].prefetch_ms as i64);
        slacks[pos] = start;
        lane_deadlines[lane] = start;
    }
    slacks
}

fn reclaimable_host<K>(task: &SchedTask<K>) -> bool {
    task.residency.host_tokens > 0
        && !task.residency.gpu_resident_or_blocked
        && task.residency.exclusive_reclaimable_tokens > 0
}

pub fn simulate_timeline<K>(
    snapshot: &PoolSnapshot<K>,
    kept_mask: &[bool],
    prefetch_order: &[usize],
) -> TimelineMetrics {
    let n = snapshot.tasks.len();
    let cap = snapshot.schedulable_tokens.unwrap_or(u64::MAX / 4);
    let lanes = snapshot.storage_read_concurrency.max(1);
    let margin = snapshot.lead_margin_ms;

    let mut ready_ms = vec![0u64; n];
    let mut prefetch_start_ms = vec![None; n];
    let mut occupied = 0u64;
    let mut releases: BinaryHeap<Reverse<(u64, u64)>> = BinaryHeap::new();
    let mut active_reads: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    let mut earliest_prefetch_ms = vec![0u64; n];
    let mut prefetch_tokens = vec![0u64; n];

    for (i, task) in snapshot.tasks.iter().enumerate() {
        match task.inflight {
            InflightOp::Prefetching {
                remaining_ms,
                staging_tokens,
            } => {
                occupied += staging_tokens;
                active_reads.push(Reverse((remaining_ms, i)));
                ready_ms[i] = remaining_ms;
                releases.push(Reverse((
                    task.wait_ms.max(remaining_ms) + task.use_ms,
                    staging_tokens,
                )));
            }
            InflightOp::Demoting {
                remaining_ms,
                reclaiming_tokens,
            } => {
                occupied += reclaiming_tokens;
                releases.push(Reverse((remaining_ms, reclaiming_tokens)));
                earliest_prefetch_ms[i] = remaining_ms;
                prefetch_tokens[i] = reclaiming_tokens.max(task.missing_tokens_if_storage);
            }
            InflightOp::None if reclaimable_host(task) => {
                let held = task.residency.exclusive_reclaimable_tokens;
                if kept_mask[i] {
                    occupied += held;
                    releases.push(Reverse((task.wait_ms + task.use_ms, held)));
                } else {
                    if task.demote_ms > 0 {
                        occupied += held;
                        releases.push(Reverse((task.demote_ms, held)));
                    }
                    earliest_prefetch_ms[i] = task.demote_ms;
                    prefetch_tokens[i] = held.max(task.missing_tokens_if_storage);
                }
            }
            InflightOp::None
                if task.residency.host_tokens >= task.total_tokens && task.total_tokens > 0 => {}
            InflightOp::None => {
                prefetch_tokens[i] = task
                    .missing_tokens_if_storage
                    .max(task.total_tokens.saturating_sub(task.residency.host_tokens));
            }
        }
    }

    let slacks = compute_backward_slack(&snapshot.tasks, prefetch_order, lanes);
    let desired_starts: Vec<u64> = prefetch_order
        .iter()
        .enumerate()
        .map(|(pos, &idx)| {
            ((slacks[pos] - margin as i64).max(0) as u64).max(earliest_prefetch_ms[idx])
        })
        .collect();

    let mut peak_tokens = occupied;
    let mut now = 0u64;
    let mut cursor = 0usize;

    while cursor < prefetch_order.len() || !active_reads.is_empty() {
        while let Some(&Reverse((rel_t, tok))) = releases.peek() {
            if rel_t <= now {
                releases.pop();
                occupied = occupied.saturating_sub(tok);
            } else {
                break;
            }
        }
        while let Some(&Reverse((fin_t, _))) = active_reads.peek() {
            if fin_t <= now {
                active_reads.pop();
            } else {
                break;
            }
        }

        let mut progressed = false;
        while cursor < prefetch_order.len() {
            let idx = prefetch_order[cursor];
            let need = prefetch_tokens[idx];
            let p_ms = snapshot.tasks[idx].prefetch_ms;
            if p_ms == 0 || need == 0 {
                let start = now.max(earliest_prefetch_ms[idx]);
                prefetch_start_ms[idx] = Some(start);
                ready_ms[idx] = start;
                cursor += 1;
                progressed = true;
                continue;
            }
            if now < desired_starts[cursor] || active_reads.len() >= lanes {
                break;
            }
            let fits = occupied + need <= cap
                || (occupied == 0 && active_reads.is_empty() && releases.is_empty());
            if !fits {
                break;
            }
            occupied += need;
            peak_tokens = peak_tokens.max(occupied);
            prefetch_start_ms[idx] = Some(now);
            let fin = now + p_ms;
            ready_ms[idx] = fin;
            active_reads.push(Reverse((fin, idx)));
            releases.push(Reverse((
                snapshot.tasks[idx].wait_ms.max(fin) + snapshot.tasks[idx].use_ms,
                need,
            )));
            cursor += 1;
            progressed = true;
        }
        if progressed {
            continue;
        }
        if cursor >= prefetch_order.len() && active_reads.is_empty() {
            break;
        }

        let mut next_t = u64::MAX;
        if let Some(&Reverse((fin_t, _))) = active_reads.peek() {
            next_t = next_t.min(fin_t);
        }
        if let Some(&Reverse((rel_t, _))) = releases.peek() {
            if rel_t > now {
                next_t = next_t.min(rel_t);
            }
        }
        if cursor < prefetch_order.len() && desired_starts[cursor] > now {
            next_t = next_t.min(desired_starts[cursor]);
        }
        if next_t == u64::MAX || next_t <= now {
            if let Some(&Reverse((rel_t, _))) = releases.peek() {
                now = rel_t.max(now + 1);
            } else {
                break;
            }
        } else {
            now = next_t;
        }
    }

    let total_ready_delay_ms = snapshot
        .tasks
        .iter()
        .enumerate()
        .map(|(i, t)| ready_ms[i].saturating_sub(t.wait_ms))
        .sum();

    TimelineMetrics {
        total_ready_delay_ms,
        peak_tokens,
        ready_ms,
        prefetch_start_ms,
    }
}

fn build_prefetch_order<K>(snapshot: &PoolSnapshot<K>, kept_mask: &[bool]) -> Vec<usize> {
    let mut order: Vec<usize> = snapshot
        .tasks
        .iter()
        .enumerate()
        .filter_map(|(i, task)| match task.inflight {
            InflightOp::Prefetching { .. } => None,
            InflightOp::Demoting { .. } => Some(i),
            InflightOp::None if reclaimable_host(task) => (!kept_mask[i]).then_some(i),
            InflightOp::None
                if task.residency.host_tokens >= task.total_tokens && task.total_tokens > 0 =>
            {
                None
            }
            InflightOp::None => Some(i),
        })
        .collect();

    order.sort_by_key(|&i| (snapshot.tasks[i].wait_ms, snapshot.tasks[i].prefetch_ms, i));
    if order.len() <= 1 {
        return order;
    }

    let mut best = simulate_timeline(snapshot, kept_mask, &order);
    if best.total_ready_delay_ms > 0 && order.len() <= 24 {
        for _ in 0..order.len().min(6) {
            let mut improved = false;
            for from in 0..order.len() {
                for to in 0..order.len() {
                    if from == to {
                        continue;
                    }
                    let item = order.remove(from);
                    order.insert(to, item);
                    let cand = simulate_timeline(snapshot, kept_mask, &order);
                    if (cand.total_ready_delay_ms, cand.peak_tokens)
                        < (best.total_ready_delay_ms, best.peak_tokens)
                    {
                        best = cand;
                        improved = true;
                    } else {
                        let reverted = order.remove(to);
                        order.insert(from, reverted);
                    }
                }
            }
            if !improved || best.total_ready_delay_ms == 0 {
                break;
            }
        }
    }
    order
}

fn evaluate_kept<K>(
    snapshot: &PoolSnapshot<K>,
    kept_mask: &[bool],
) -> (Vec<usize>, TimelineMetrics) {
    let order = build_prefetch_order(snapshot, kept_mask);
    let metrics = simulate_timeline(snapshot, kept_mask, &order);
    (order, metrics)
}

fn steady_kept_tokens<K>(snapshot: &PoolSnapshot<K>, kept_mask: &[bool]) -> u64 {
    snapshot
        .tasks
        .iter()
        .enumerate()
        .map(|(i, t)| match t.inflight {
            InflightOp::Prefetching { staging_tokens, .. } => staging_tokens,
            InflightOp::Demoting { .. } => 0,
            InflightOp::None if reclaimable_host(t) && kept_mask[i] => {
                t.residency.exclusive_reclaimable_tokens
            }
            InflightOp::None => 0,
        })
        .sum()
}

pub fn plan_marginal_retention<K: Clone>(snapshot: &PoolSnapshot<K>) -> SchedulePlan<K> {
    let n = snapshot.tasks.len();
    let mut reclaimable = Vec::new();
    let mut kept_mask = vec![false; n];
    for (i, t) in snapshot.tasks.iter().enumerate() {
        if matches!(t.inflight, InflightOp::None) && reclaimable_host(t) {
            kept_mask[i] = true;
            reclaimable.push(i);
        }
    }

    let (_, mut cur_metrics) = evaluate_kept(snapshot, &kept_mask);

    loop {
        let active_kept: Vec<usize> = reclaimable
            .iter()
            .copied()
            .filter(|&i| kept_mask[i])
            .collect();
        if active_kept.is_empty() {
            break;
        }
        let over_cap = snapshot
            .schedulable_tokens
            .is_some_and(|cap| steady_kept_tokens(snapshot, &kept_mask) > cap);

        let mut best_demote = None;
        for &i in &active_kept {
            kept_mask[i] = false;
            let (_, without_i) = evaluate_kept(snapshot, &kept_mask);
            kept_mask[i] = true;

            let v_i =
                without_i.total_ready_delay_ms as i64 - cur_metrics.total_ready_delay_ms as i64;
            let size = snapshot.tasks[i]
                .residency
                .exclusive_reclaimable_tokens
                .max(1);
            let key = (
                if over_cap && v_i > 0 {
                    v_i / size as i64
                } else {
                    v_i
                },
                Reverse(size),
                Reverse(snapshot.tasks[i].wait_ms),
                i,
            );
            if best_demote
                .as_ref()
                .is_none_or(|(bv, bs, bw, bi, _)| key < (*bv, *bs, *bw, *bi))
            {
                best_demote = Some((key.0, key.1, key.2, i, without_i));
            }
        }

        let Some((min_v, _, _, best_i, next_metrics)) = best_demote else {
            break;
        };
        if min_v < 0 || over_cap {
            kept_mask[best_i] = false;
            cur_metrics = next_metrics;
        } else {
            break;
        }
    }

    let (final_order, final_metrics) = evaluate_kept(snapshot, &kept_mask);
    let mut marginal_gains = vec![0i64; n];
    let mut slack_exhausted = vec![false; n];
    for &i in &reclaimable {
        if kept_mask[i] {
            kept_mask[i] = false;
            let (ord_without, m_without) = evaluate_kept(snapshot, &kept_mask);
            kept_mask[i] = true;
            marginal_gains[i] =
                m_without.total_ready_delay_ms as i64 - final_metrics.total_ready_delay_ms as i64;
            let slacks = compute_backward_slack(
                &snapshot.tasks,
                &ord_without,
                snapshot.storage_read_concurrency,
            );
            if let Some(pos) = ord_without.iter().position(|&idx| idx == i) {
                slack_exhausted[i] =
                    slacks[pos] <= snapshot.lead_margin_ms as i64 || marginal_gains[i] > 0;
            }
        } else {
            kept_mask[i] = true;
            let (_, m_with) = evaluate_kept(snapshot, &kept_mask);
            kept_mask[i] = false;
            marginal_gains[i] =
                final_metrics.total_ready_delay_ms as i64 - m_with.total_ready_delay_ms as i64;
        }
    }

    let mut hard_candidates: Vec<usize> = (0..n)
        .filter(|&i| {
            kept_mask[i]
                && marginal_gains[i] > 0
                && slack_exhausted[i]
                && snapshot.tasks[i].wait_ms
                    <= snapshot.tasks[i].prefetch_ms + snapshot.lead_margin_ms
        })
        .collect();
    hard_candidates.sort_by_key(|&i| (Reverse(marginal_gains[i]), snapshot.tasks[i].wait_ms, i));

    let mut hard_pinned = vec![false; n];
    let mut used_hard = 0u64;
    for i in hard_candidates {
        let tok = snapshot.tasks[i].total_tokens;
        if tok > 0 && used_hard + tok <= snapshot.max_hard_pin_tokens {
            hard_pinned[i] = true;
            used_hard += tok;
        }
    }

    let order_set: BTreeSet<usize> = final_order.iter().copied().collect();
    let under_contention = !final_order.is_empty()
        || snapshot
            .schedulable_tokens
            .is_some_and(|cap| steady_kept_tokens(snapshot, &kept_mask) > cap / 2);
    let mut directives = Vec::with_capacity(n);
    let mut next_wakeup_ms: Option<u64> = None;

    for (i, task) in snapshot.tasks.iter().enumerate() {
        let deadline = snapshot.now_ms.saturating_add(task.wait_ms);
        let boost = (marginal_gains[i].max(0) / 10).min(MAX_PRIORITY_BOOST as i64) as i32;
        let priority = deadline_to_priority(deadline, boost);
        let imminent = task.wait_ms <= task.prefetch_ms + snapshot.lead_margin_ms;

        let directive = match task.inflight {
            InflightOp::Prefetching { .. } | InflightOp::Demoting { .. } => {
                TaskDirective::KeepInflight
            }
            InflightOp::None if reclaimable_host(task) => {
                if kept_mask[i] {
                    if !under_contention || marginal_gains[i] > 0 || imminent {
                        TaskDirective::Pin {
                            ttl_ms: hard_pinned[i]
                                .then(|| (task.wait_ms + snapshot.lead_margin_ms).max(50)),
                            priority,
                            marginal_gain_ms: marginal_gains[i],
                        }
                    } else {
                        TaskDirective::KeepInflight
                    }
                } else if snapshot.lazy_eviction {
                    let delay_ms = task
                        .wait_ms
                        .saturating_sub(task.prefetch_ms + snapshot.lead_margin_ms);
                    if delay_ms > 0 {
                        next_wakeup_ms = Some(next_wakeup_ms.map_or(delay_ms, |c| c.min(delay_ms)));
                    }
                    TaskDirective::UnpinAndPrefetch {
                        delay_ms,
                        priority,
                        marginal_gain_ms: marginal_gains[i],
                    }
                } else {
                    TaskDirective::Demote {
                        marginal_gain_ms: marginal_gains[i],
                    }
                }
            }
            InflightOp::None if !order_set.contains(&i) => {
                if !task.residency.gpu_resident_or_blocked && (!under_contention || imminent) {
                    TaskDirective::Pin {
                        ttl_ms: None,
                        priority,
                        marginal_gain_ms: 0,
                    }
                } else {
                    TaskDirective::KeepInflight
                }
            }
            InflightOp::None => {
                let start_ms = final_metrics.prefetch_start_ms[i].unwrap_or(0);
                if start_ms == 0 {
                    TaskDirective::PrefetchNow { priority }
                } else {
                    next_wakeup_ms = Some(next_wakeup_ms.map_or(start_ms, |cur| cur.min(start_ms)));
                    TaskDirective::PrefetchAfter {
                        delay_ms: start_ms,
                        priority,
                    }
                }
            }
        };
        directives.push((task.key.clone(), directive));
    }

    SchedulePlan {
        directives,
        metrics: final_metrics,
        next_wakeup_ms,
    }
}

pub struct BranchPrefixView<'a, K> {
    pub key: K,
    pub compatibility_hash: u64,
    pub page_size: usize,
    pub tokens: &'a [u32],
    pub in_host: bool,
    pub locked_or_gpu: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixPageAccounting {
    pub total_tokens: u64,
    pub unique_host_tokens: u64,
    pub exclusive_reclaimable_host_tokens: u64,
    pub missing_from_host_tokens: u64,
}

pub fn compute_shared_prefix_accounting<K: Ord + Clone>(
    branches: &[BranchPrefixView<'_, K>],
) -> BTreeMap<K, PrefixPageAccounting> {
    #[derive(Default)]
    struct Node {
        children: HashMap<u64, usize>,
        host_refs: u32,
        locked_refs: u32,
        host_owner: Option<usize>,
    }

    let mut nodes = vec![Node::default()];
    let mut paths = Vec::with_capacity(branches.len());

    for (b_idx, b) in branches.iter().enumerate() {
        let ps = b.page_size.max(1);
        let num_pages = b.tokens.len() / ps;
        let mut cur = 0usize;
        let mut path = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            b.compatibility_hash.hash(&mut h);
            b.tokens[p * ps..(p + 1) * ps].hash(&mut h);
            let edge = h.finish();
            let next = if let Some(&id) = nodes[cur].children.get(&edge) {
                id
            } else {
                let id = nodes.len();
                nodes.push(Node::default());
                nodes[cur].children.insert(edge, id);
                id
            };
            if b.in_host {
                nodes[next].host_refs += 1;
                nodes[next].host_owner.get_or_insert(b_idx);
            }
            if b.locked_or_gpu {
                nodes[next].locked_refs += 1;
            }
            path.push(next);
            cur = next;
        }
        paths.push(path);
    }

    let mut out = BTreeMap::new();
    for (b_idx, (b, path)) in branches.iter().zip(paths.iter()).enumerate() {
        let ps = b.page_size.max(1) as u64;
        let total_tokens = path.len() as u64 * ps;
        let unique_host_pages = if b.in_host {
            path.iter()
                .filter(|&&nid| nodes[nid].host_owner == Some(b_idx))
                .count() as u64
        } else {
            0
        };
        let mut exclusive_pages = 0u64;
        if b.in_host && !b.locked_or_gpu {
            for &nid in path.iter().rev() {
                let node = &nodes[nid];
                let leaf_or_chain =
                    node.children.is_empty() || (exclusive_pages > 0 && node.children.len() == 1);
                if node.host_refs == 1 && node.locked_refs == 0 && leaf_or_chain {
                    exclusive_pages += 1;
                } else {
                    break;
                }
            }
        }
        let missing_pages = path
            .iter()
            .filter(|&&nid| nodes[nid].host_refs == 0 && nodes[nid].locked_refs == 0)
            .count() as u64;
        out.insert(
            b.key.clone(),
            PrefixPageAccounting {
                total_tokens,
                unique_host_tokens: unique_host_pages * ps,
                exclusive_reclaimable_host_tokens: exclusive_pages * ps,
                missing_from_host_tokens: missing_pages * ps,
            },
        );
    }
    out
}
