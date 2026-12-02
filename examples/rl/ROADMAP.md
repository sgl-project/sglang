# Roadmap: SGLang RL examples and verl integration

This roadmap accompanies the [RFC](RFC.md). It prioritizes a tested integration with verl's existing checkpoint engines and rollout adapters. All milestones below are **proposed** unless explicitly described as an existing baseline. They are dependency-based stages, not delivery-date commitments. Ownership identifies the likely component and reviewer area; no individual or upstream team has committed to the work.

## Baseline and priorities

The branch already contains 13 runnable example wrappers, shared implementations, and an English [usage guide](README.md). Dense smoke checks and selected DeepSeek-V2-Lite-Chat TP=2/EP=2 checks have been reported. The examples do not yet establish a version-pinned verl integration, actual optimizer-step propagation, training-side route replay, or production failure recovery.

verl already has checkpoint engine abstractions, publication/commit waits, a dirty-weight resume guard, layout metadata, SGLang weight updates, and optional routed-expert consumption. SGLang already has update sessions and weight-version metadata. Extend and test these facilities rather than list them as missing features. Source revisions and links are recorded in the RFC.

Priorities are P0 for integration correctness, P1 for distributed operation and scale, and P2 for optional optimization or model features. A higher-numbered milestone is not automatically ready to implement: observe its dependency gates.

| Milestone | Priority | Dependency | Main deliverable | Proposed exit gate |
| --- | --- | --- | --- | --- |
| M0: Reproducible conformance baseline | P0 | Existing examples | Version-pinned runners, capability checks, common evidence | Existing matrix reproducible with explicit pass/fail/skip and retained artifacts |
| M1: verl full-weight integration | P0 | M0 | Real training-step smoke through existing checkpoint engine and adapter | Three distinct committed snapshots, correct rollout identity and token/logprob alignment |
| M2: Consistency and recovery | P0 | M1 | Session/acknowledgement ordering, version propagation, injected failures | No generation on partial weights; recovery and restart cases pass |
| M3: Memory, scheduling, and distributed layouts | P1 | M2 | Repeated hybrid cycles, multi-node and multi-replica tests | Bounded memory over repeated cycles; all declared topologies and admission checks pass |
| M4: MoE training contract | P1 | M1; M2 before asynchronous acceptance | Expert mapping and routing replay integration tests | Dense/MoE layer alignment and training consumer verified |
| M5: Efficient parameter delivery | P1 | M2, M3; M4 for MoE | Bounded buckets and supported direct-shard paths | Same correctness gates plus measured traffic/memory/latency comparison |
| M6: Optional features and release qualification | P2 | Relevant M1-M5 gates | Adapter, quantization, delta, and transport-specific qualification | Explicit per-feature support matrix; fallbacks and recovery tested |

M4 can proceed alongside M2/M3 for synchronous full-weight operation. M5 must not bypass failure and ownership checks to obtain a faster benchmark.

## M0: Reproducible conformance baseline

**Likely scope:** `examples/rl`, SGLang test infrastructure, and a small cross-repository test configuration. Start with the shared example modules and report output; a report schema module or runner would be new work.

Work items:

- Pin the runtime image digest, installed package/source revisions, verl revision, model fixture identities, and test hardware. Distinguish testing installed packages from testing the current source checkout.
- Add preflight checks for model paths, GPU mapping, TP/EP requirements, required update APIs, and dtype/loader compatibility. Endpoint presence is not a substitute for a version-pair test.
- Normalize reports while preserving existing fields, and capture failures before generation begins. Record phase, rank/replica, version, parameter coverage, and cleanup outcome.
- Add CPU tests for manifests, aliases, missing/duplicate names, and capability rejection. Keep meaningful GPU assertions for behavior that mocks cannot validate.
- Package dense and MoE runs as resource-aware CI jobs. Allow local checkpoint fixtures and clear skips when hardware or models are unavailable; do not make test execution download large weights implicitly.

**Exit criteria:** the documented dense paths and four existing MoE paths can be rerun with pinned inputs; every job records pass, fail, or a specific skip reason; reports identify the actual installed runtime. Negative preflight tests reject incompatible configurations before mutating weights. There is no claim of verl support until M1 passes.

## M1: Full-weight updates through verl

**Likely scope:** verl `CheckpointEngineManager`, `CheckpointEngineWorker`, `ServerAdapter.update_weights`, the SGLang HTTP server wrapper, and framework integration tests. Use the existing full-weight backend and adapter path selected for the supported configuration.

Work items:

- Add a minimal, reproducible verl training job with local data and an actual optimizer step. Export the updated snapshot through the existing framework parameter stream.
- Check the entire update call chain against the selected SGLang helper's session requirements. Place begin/end ownership at a single appropriate boundary, encompassing all buckets. Fix code only after establishing the failing version pair and a regression test.
- Exercise FSDP2 participation on every rank, leader-only HTTP dispatch, and the framework's actual transport-to-rollout-worker-to-inference path. Direct trainer-to-server NCCL examples are separate coverage.
- Use existing commit waits before validation and collection that requires the new policy. Compare against a checkpoint of the updated snapshot, not the original pretrained model.
- Verify generated tokens, logprob lengths, finish reasons, and train/rollout policy metadata. Record numerical tolerances for training-side logprob comparisons before running the test.

**Exit criteria:** at least three distinct optimizer-produced snapshots are committed and consumed in order through verl; manifests or tensor checks establish that parameters changed; deterministic inference matches the corresponding disk reference; selected token logprobs satisfy the declared tolerance; no rank hangs. The supported version pair and GPU layout are explicit. A short training smoke is not a convergence claim.

## M2: Update consistency, policy versions, and recovery

**Likely scope:** verl's existing update tickets and dirty-weight guard, SGLang adapter/server metadata handling, and narrowly scoped SGLang control extensions only where needed.

Work items:

- Carry SGLang's existing version spans and prefill metadata through verl outputs where available. Keep training progress and policy snapshot identity distinguishable across restart epochs.
- Test that publish completion is not treated as rollout commit, that version publication follows successful loading/finalization, and that serving resumes only after all required acknowledgements.
- Test admission and active-request behavior for abort/retry first. Add retract/mixed-version acceptance only after the framework can validate spans, logprobs, and its staleness policy.
- Inject a sender exit, receiver exit, lost response after a write, timeout during a bucket sequence, stale update attempt, and one failed replica among multiple replicas.
- Extend existing guards and recovery behavior as necessary. Fence late callbacks from old attempts, avoid blind duplicate writes, and recover by applying a complete known snapshot or recreating a replica.

**Exit criteria:** every injected failure leaves affected replicas unavailable until verified recovery; stale attempts cannot publish a serving version; no partially applied model reaches the rollout consumer; blocked updates terminate within configured deadlines. Duplicate delivery behavior is explicit and tested rather than assumed idempotent. Include a restart case where the training step number repeats but snapshot identity remains unambiguous.

## M3: Memory lifecycle, scheduling, and distributed layouts

**Likely scope:** verl replica scheduling and memory calls, SGLang pause/continue and release/resume interfaces, and integration/CI runners.

Work items:

- Exercise repeated training/rollout transitions for colocated GPUs. Preserve the distinction between pausing generation, releasing KV cache, releasing model weights, and restoring each memory region.
- Test cache invalidation for each declared configuration, including external caches if enabled. Verify that a new policy cannot reuse incompatible old-policy KV state.
- Add multiple DP replicas with explicit admission control and commit acknowledgement coverage. Include cancellation, queued requests, timeouts, and replica replacement.
- Add multi-node rendezvous and topology tests using explicit reachable addresses. The current loopback examples remain single-host; do not advertise multi-node support merely by changing an HTTP URL.
- Cover a small named matrix of trainer and inference TP/EP sizes, including an uneven layout only when its loader and transport support it. Record unsupported combinations before allocation.

**Exit criteria:** run at least 20 update/generate/memory-release cycles on each declared hybrid layout and evaluate allocated/reserved memory after warmup against a predeclared budget. No monotonic allocation growth or orphaned workers is accepted without explanation. A two-node configuration and a multi-replica configuration pass the M2 recovery and policy checks before being listed as supported. These counts are proposed acceptance targets, not existing results.

## M4: MoE parameter mapping and training-side routing replay

**Likely scope:** `checkpoint_source.py`, model-specific SGLang loaders/capture metadata, and verl's routed-expert consumer and training integration.

Work items:

- Use DeepSeek-V2-Lite-Chat as the first fixture. Compare checkpoint names and shapes against the complete parameter manifest and add tensor-value checks appropriate to the transformation.
- Test fused gate/up/down conversion, shared experts, dense layers, tied parameters, TP slices, and global-to-local expert ownership. Keep model-specific conversions explicit.
- Specify the routing payload's token offsets, prompt/response coverage, layer axis and mask, top-k axis, expert numbering, and padding/truncation behavior.
- Feed captured routes through the actual verl consumer into a training-side replay check. Reject incompatible shapes or missing metadata instead of assuming that every layer is an MoE layer.
- Add a second MoE architecture before claiming a general mapping contract; nominate that fixture separately based on model availability and hardware.

**Exit criteria:** the first MoE fixture passes M1 numerical checks with TP=2/EP=2 and both qualified FSDP transfer paths. Replay metadata aligns with training tokens and loss masks, and a real consumer check passes. A second architecture is required for a broader model-independent claim. Stable routing arrays alone do not satisfy this milestone.

## M5: Efficient parameter delivery

**Likely scope:** verl checkpoint engine bucket/layout handling, SGLang loader capabilities and update helpers, and performance tests.

Work items:

- Establish per-stage latency, transferred bytes, generation downtime, and peak memory baselines for the full-tensor path on fixed hardware and workloads.
- Add bounded bucket transfers that respect mixed dtypes, tensor lifetimes, fusion groups, and collective order. Tune bucket sizes using measurements rather than a universal constant.
- Reuse verl's `RolloutLayout`, slice descriptions, and existing ownership-aware transports to evaluate direct delivery of destination-owned tensor regions. Add SGLang consumer support only where capability checks show it is missing.
- Test unequal trainer/inference rank counts and MoE ownership without materializing every full tensor on each sender. Retain a full-tensor fallback and independently compare the applied weights.
- Evaluate overlap only when immutable snapshots and buffer lifetime are guaranteed; do not mark a policy committed while transfers are still in flight.

**Exit criteria:** each optimized path passes M1-M4 gates applicable to its advertised layout, including failure recovery. Publish controlled comparisons for bytes, memory, median/tail synchronization latency, and rollout downtime against the full-weight baseline. Agree regression budgets before adoption; do not claim a speedup from single-run timings or from skipping validation work.

## M6: Optional features and release qualification

**Likely scope:** the relevant existing verl feature branches and SGLang loader/transport interfaces, with feature-specific reviewers and CI.

The reviewed verl source already contains paths for adapters, quantized refits, delta payloads, and multiple transport backends. Their existence is not evidence that every combination works with this example suite or SGLang build. This stage qualifies selected combinations rather than reintroducing those features from scratch.

| Area | Follow-up work | Required gate before advertising support |
| --- | --- | --- |
| LoRA/adapters | Validate base-model identity, adapter version, load/unload, and active-request behavior | Correct adapter outputs and recovery; no stale adapter selected after an update |
| Quantized refit | Declare supported dtype/layout conversions, packing/finalization, and numerical tolerances | Repeated refits match the qualified reference within tolerance, with correct session and cache handling |
| Sparse/delta updates | Reuse existing delta paths; define base-version validation, coverage, duplicate handling, and full-snapshot recovery | Dense-reference equivalence and failure/restart tests; incompatible bases rejected before writes |
| Additional transports | Reuse existing checkpoint engines and evaluate SGLang's available update hooks | Capability and topology checks, buffer lifetime tests, and measured benefit over the baseline |
| Additional training engines | Test their real parameter export/layout against the qualified adapter contract | Actual optimizer-step propagation; no assumption that FSDP coverage proves another engine works |
| Prefill/decode disaggregation | Coordinate version and cache state across both serving roles | Requests cannot combine incompatible policies or KV state across roles |

**Exit criteria:** publish a feature-by-version-by-layout matrix with evidence links and explicit unsupported combinations. Keep optional behavior opt-in until its full matrix passes. A feature-specific fallback must preserve the requested correctness semantics or fail clearly.

## Proposed implementation slices

Keep each future change reviewable and tied to a failed or missing acceptance gate. The sequence below describes possible contributions, not PRs that have already been opened.

1. Add example preflight checks and structured success/failure reports, with focused protocol tests and retained GPU artifacts (M0).
2. Add one pinned verl full-weight integration job, then make the smallest compatibility fix needed by that job (M1).
3. Add policy metadata propagation and failure-injection tests around existing update tickets and guards (M2).
4. Add repeated memory cycles, multiple replicas, and explicit multi-node configurations (M3).
5. Add MoE mapping and actual training-side routing replay checks (M4).
6. Optimize bounded transfer and destination ownership only after baseline comparisons and regression gates exist (M5).
7. Qualify optional features independently and update the support matrix (M6).

Before each upstream contribution, refresh the pinned source review, check overlapping issues and PRs in both projects, confirm the intended code owner, and obtain human review of the patch and test evidence. The RFC and roadmap are drafts in this branch; they do not imply upstream approval or automatic publication of issues or PRs.

## Decisions needed to begin implementation

Maintainer discussion should first select a supported SGLang/verl version pair, available dense/MoE fixtures and GPU runners, the initial active-request policy, and ownership of the shared integration tests. These decisions unblock M0/M1. Transport optimization priorities should follow measured baselines and the target deployment topology.
