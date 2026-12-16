use sgl_kv_orchestrator::scheduler::{
    compute_backward_slack, compute_shared_prefix_accounting, plan_marginal_retention,
    simulate_timeline, BranchPrefixView, BranchResidency, InflightOp, PoolSnapshot, SchedTask,
    TaskDirective,
};

fn host_task(
    key: &'static str,
    tokens: u64,
    wait_ms: u64,
    prefetch_ms: u64,
    use_ms: u64,
) -> SchedTask<&'static str> {
    SchedTask {
        key,
        total_tokens: tokens,
        missing_tokens_if_storage: tokens,
        residency: BranchResidency {
            gpu_resident_or_blocked: false,
            host_tokens: tokens,
            exclusive_reclaimable_tokens: tokens,
            storage_ready_tokens: tokens,
        },
        inflight: InflightOp::None,
        wait_ms,
        prefetch_ms,
        use_ms,
        demote_ms: 0,
    }
}

fn storage_task(
    key: &'static str,
    tokens: u64,
    wait_ms: u64,
    prefetch_ms: u64,
    use_ms: u64,
) -> SchedTask<&'static str> {
    SchedTask {
        key,
        total_tokens: tokens,
        missing_tokens_if_storage: tokens,
        residency: BranchResidency {
            gpu_resident_or_blocked: false,
            host_tokens: 0,
            exclusive_reclaimable_tokens: 0,
            storage_ready_tokens: tokens,
        },
        inflight: InflightOp::None,
        wait_ms,
        prefetch_ms,
        use_ms,
        demote_ms: 0,
    }
}

#[test]
fn retention_cost_exceeds_reload_cost() {
    // Even when p_B > w_B, keeping B delays earlier task A by 10s, whereas demoting B
    // serves A on time and incurs only a 4s reload delay on B.
    let snapshot = PoolSnapshot {
        now_ms: 0,
        schedulable_tokens: Some(1),
        max_hard_pin_tokens: 10,
        storage_read_concurrency: 1,
        lead_margin_ms: 0,
        lazy_eviction: false,
        tasks: vec![
            storage_task("A", 1, 2_000, 1_000, 1_000),
            host_task("B", 1, 10_000, 11_000, 1_000),
        ],
    };

    let plan = plan_marginal_retention(&snapshot);
    assert_eq!(plan.metrics.total_ready_delay_ms, 4_000);
    assert!(matches!(
        plan.directives[1].1,
        TaskDirective::Demote {
            marginal_gain_ms: -6_000
        }
    ));
    assert!(matches!(
        plan.directives[0].1,
        TaskDirective::PrefetchAfter {
            delay_ms: 1_000,
            ..
        } | TaskDirective::PrefetchNow { .. }
    ));
}

#[test]
fn positive_slack_but_memory_conflict() {
    // Pure I/O backward slacks are both positive (3s and 4s), but under M_sched = 1
    // B must wait until A releases L2 at t = 6s.
    let snapshot = PoolSnapshot {
        now_ms: 0,
        schedulable_tokens: Some(1),
        max_hard_pin_tokens: 10,
        storage_read_concurrency: 1,
        lead_margin_ms: 0,
        lazy_eviction: false,
        tasks: vec![
            storage_task("A", 1, 5_000, 1_000, 1_000),
            storage_task("B", 1, 7_000, 3_000, 1_000),
        ],
    };

    assert_eq!(
        compute_backward_slack(&snapshot.tasks, &[0, 1], 1),
        vec![3_000, 4_000]
    );
    let plan = plan_marginal_retention(&snapshot);
    assert_eq!(plan.metrics.peak_tokens, 1);
    assert_eq!(plan.metrics.ready_ms, vec![4_000, 9_000]);
    assert_eq!(plan.metrics.total_ready_delay_ms, 2_000);
}

#[test]
fn heterogeneous_use_duration() {
    // Single-slot retention threshold p_B > 2 * (w_B - max(w_A, p_A)) + p_A + u_B - u_A.
    let keep_wins = PoolSnapshot {
        now_ms: 0,
        schedulable_tokens: Some(1),
        max_hard_pin_tokens: 10,
        storage_read_concurrency: 1,
        lead_margin_ms: 0,
        lazy_eviction: false,
        tasks: vec![
            storage_task("A", 1, 2_000, 1_000, 4_000),
            host_task("B", 1, 6_000, 7_500, 1_000),
        ],
    };
    let plan_keep = plan_marginal_retention(&keep_wins);
    assert!(matches!(
        plan_keep.directives[1].1,
        TaskDirective::Pin {
            ttl_ms: Some(_),
            marginal_gain_ms: 1_500,
            ..
        }
    ));

    let drop_wins = PoolSnapshot {
        now_ms: 0,
        schedulable_tokens: Some(1),
        max_hard_pin_tokens: 10,
        storage_read_concurrency: 1,
        lead_margin_ms: 0,
        lazy_eviction: false,
        tasks: vec![
            storage_task("A", 1, 2_000, 1_000, 1_000),
            host_task("B", 1, 6_000, 7_500, 4_000),
        ],
    };
    let plan_drop = plan_marginal_retention(&drop_wins);
    assert!(matches!(
        plan_drop.directives[1].1,
        TaskDirective::Demote {
            marginal_gain_ms: -4_500
        }
    ));
}

#[test]
fn shared_prefix_accounting() {
    let mut b1 = vec![10u32; 128];
    b1.extend(vec![21u32; 64]);
    let mut b2 = vec![10u32; 128];
    b2.extend(vec![22u32; 64]);
    let mut b3 = vec![10u32; 128];
    b3.extend(vec![23u32; 64]);

    let accounting = compute_shared_prefix_accounting(&[
        BranchPrefixView {
            key: "subagent-1",
            compatibility_hash: 42,
            page_size: 64,
            tokens: &b1,
            in_host: true,
            locked_or_gpu: false,
        },
        BranchPrefixView {
            key: "subagent-2",
            compatibility_hash: 42,
            page_size: 64,
            tokens: &b2,
            in_host: true,
            locked_or_gpu: false,
        },
        BranchPrefixView {
            key: "subagent-3-storage",
            compatibility_hash: 42,
            page_size: 64,
            tokens: &b3,
            in_host: false,
            locked_or_gpu: false,
        },
    ]);

    assert_eq!(accounting["subagent-1"].total_tokens, 192);
    assert_eq!(accounting["subagent-1"].unique_host_tokens, 192);
    assert_eq!(accounting["subagent-2"].unique_host_tokens, 64);
    assert_eq!(accounting["subagent-3-storage"].unique_host_tokens, 0);
    assert_eq!(
        accounting["subagent-1"].exclusive_reclaimable_host_tokens,
        64
    );
    assert_eq!(
        accounting["subagent-2"].exclusive_reclaimable_host_tokens,
        64
    );
    assert_eq!(accounting["subagent-3-storage"].total_tokens, 192);
    assert_eq!(
        accounting["subagent-3-storage"].missing_from_host_tokens,
        64
    );
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn permutations(
    items: &[usize],
    out: &mut Vec<Vec<usize>>,
    cur: &mut Vec<usize>,
    used: &mut [bool],
) {
    if cur.len() == items.len() {
        out.push(cur.clone());
        return;
    }
    for (idx, &val) in items.iter().enumerate() {
        if !used[idx] {
            used[idx] = true;
            cur.push(val);
            permutations(items, out, cur, used);
            cur.pop();
            used[idx] = false;
        }
    }
}

fn brute_force_oracle(snapshot: &PoolSnapshot<usize>) -> u64 {
    let n = snapshot.tasks.len();
    let cap = snapshot.schedulable_tokens.unwrap_or(u64::MAX);
    let reclaimable: Vec<usize> = (0..n)
        .filter(|&i| snapshot.tasks[i].residency.host_tokens > 0)
        .collect();
    let mut best_delay = u64::MAX;

    for mask_bits in 0..(1usize << reclaimable.len()) {
        let mut kept_mask = vec![false; n];
        let mut kept_sum = 0u64;
        for (bit, &task_idx) in reclaimable.iter().enumerate() {
            if (mask_bits & (1 << bit)) != 0 {
                kept_mask[task_idx] = true;
                kept_sum += snapshot.tasks[task_idx]
                    .residency
                    .exclusive_reclaimable_tokens;
            }
        }
        if kept_sum > cap {
            continue;
        }
        let storage_items: Vec<usize> = (0..n)
            .filter(|&i| snapshot.tasks[i].residency.host_tokens == 0 || !kept_mask[i])
            .collect();
        if storage_items.is_empty() {
            best_delay =
                best_delay.min(simulate_timeline(snapshot, &kept_mask, &[]).total_ready_delay_ms);
        } else {
            let mut perms = Vec::new();
            let mut cur = Vec::new();
            let mut used = vec![false; storage_items.len()];
            permutations(&storage_items, &mut perms, &mut cur, &mut used);
            for perm in perms {
                best_delay = best_delay
                    .min(simulate_timeline(snapshot, &kept_mask, &perm).total_ready_delay_ms);
            }
        }
    }
    best_delay
}

#[test]
fn oracle_comparison() {
    let mut rng = 0x0002_0261_2014_3098_u64;
    let trials = 200;
    let mut exact_matches = 0usize;
    let mut total_oracle_delay = 0u64;
    let mut total_algo_delay = 0u64;

    for trial in 0..trials {
        let n = 4 + (next_u64(&mut rng) % 3) as usize;
        let pool_cap = 2 + (next_u64(&mut rng) % 5);
        let mut tasks = Vec::with_capacity(n);
        for i in 0..n {
            let size = 1 + (next_u64(&mut rng) % 2);
            let prefetch_ms = size * (500 + (next_u64(&mut rng) % 1000));
            let wait_ms = 500 + (next_u64(&mut rng) % 6000);
            let use_ms = 100 + (next_u64(&mut rng) % 800);
            let in_host = next_u64(&mut rng).is_multiple_of(2);
            let demote_ms = if in_host { next_u64(&mut rng) % 300 } else { 0 };
            tasks.push(SchedTask {
                key: i,
                total_tokens: size,
                missing_tokens_if_storage: size,
                residency: BranchResidency {
                    gpu_resident_or_blocked: false,
                    host_tokens: if in_host { size } else { 0 },
                    exclusive_reclaimable_tokens: if in_host { size } else { 0 },
                    storage_ready_tokens: size,
                },
                inflight: InflightOp::None,
                wait_ms,
                prefetch_ms,
                use_ms,
                demote_ms,
            });
        }
        let snapshot = PoolSnapshot {
            now_ms: trial as u64 * 1000,
            schedulable_tokens: Some(pool_cap),
            max_hard_pin_tokens: pool_cap,
            storage_read_concurrency: 1,
            lead_margin_ms: 0,
            lazy_eviction: false,
            tasks,
        };

        let oracle_best = brute_force_oracle(&snapshot);
        let algo_delay = plan_marginal_retention(&snapshot)
            .metrics
            .total_ready_delay_ms;
        assert!(algo_delay >= oracle_best);
        if algo_delay == oracle_best {
            exact_matches += 1;
        }
        total_oracle_delay += oracle_best;
        total_algo_delay += algo_delay;
    }

    let exact_ratio = exact_matches as f64 / trials as f64;
    let rel_gap = if total_oracle_delay > 0 {
        (total_algo_delay - total_oracle_delay) as f64 / total_oracle_delay as f64
    } else {
        0.0
    };
    assert!(
        exact_ratio >= 0.88 && rel_gap < 0.04,
        "exact_ratio={exact_ratio:.3}, rel_gap={rel_gap:.4}"
    );
}
