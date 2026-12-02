# RFC: SGLang RL examples and a tested integration contract for verl

| Field | Value |
| --- | --- |
| Status | Draft for discussion; not an accepted upstream design |
| Scope | The examples in this directory and follow-up SGLang/verl integration work |
| Example baseline | `1f3074a7634c97aed0b295190437083682d8cadc` |
| SGLang source baseline | `b68dbe20f1f55324d0c51e0d2560d941601a26fb` |
| verl source reviewed | Upstream `769b3e600203af5257caad7b7cdb4588b75e4e2e` |
| Related documents | [Usage guide](README.md), [implementation roadmap](ROADMAP.md) |

## Summary

Adopt the 13 RL examples as focused, executable checks for SGLang's training-to-inference integration surface. Extend them into a version-pinned conformance suite for verl, starting with full-weight updates and explicit generation lifecycle checks. Reuse verl's checkpoint engines, rollout adapters, and update completion mechanisms, and SGLang's existing weight update, memory management, and version metadata interfaces.

The first integration milestone should establish that a real optimizer update reaches every intended rollout replica, that generated tokens and log probabilities correspond to the intended policy, and that failures cannot reopen generation on partially updated weights. Transfer optimization and additional training layouts follow that correctness baseline.

This RFC proposes follow-up work. The current branch contains examples and documentation; it does not implement the proposed integration contract, change verl, or establish production readiness.

## Motivation

An RL weight update spans several components: the trainer exports parameters, a transport delivers them, the inference loader applies them, caches are invalidated, and rollout scheduling resumes. A successful HTTP response validates only part of that sequence. A useful integration must also answer:

- Which complete policy snapshot did each replica apply?
- Can a request cross an update boundary, and which version produced each token and log probability?
- Have all FSDP ranks participated in required collectives, even when only one rank sends an HTTP request?
- Are expert parameters and captured routes mapped to the correct layers, experts, and token positions?
- What happens if a worker fails after some parameters have already changed?
- Can training and rollout repeatedly share GPU memory without stale KV state or accumulating allocations?

Small examples make these behaviors inspectable without requiring a complete RL training job. A verl integration suite can then check that the same properties survive framework scheduling, distributed workers, and actual optimizer steps.

## Goals and non-goals

The proposal aims to establish a maintainable example suite, a precise mapping to verl's existing interfaces, observable policy versions, explicit failure behavior, and measurable release gates. Correctness checks should separate parameter transfer errors from numerical differences between training and inference kernels.

The initial scope is local BF16 checkpoints, dense and MoE models, full-weight updates, FSDP2, and the NCCL/IPC layouts already exercised by the examples. The next stages add repeated updates, framework integration, multiple replicas, and failure injection.

This RFC does not propose a new RL trainer, replace verl's checkpoint engine architecture, promise transactional rollback of GPU memory, or claim support for every model and parallel layout. Quantized updates, adapters, sparse updates, direct shard transfers, and additional transports require their own capability checks and acceptance evidence. It sets no delivery dates or unconfirmed maintainer commitments.

## Current implementation and evidence

### Example inventory

| Example | Behavior exercised | Important boundary |
| --- | --- | --- |
| [rlhf_http_nccl.py](rlhf_http_nccl.py) | Trainer-to-inference NCCL transfer with HF and disk references | Same host; full tensors; one trainer sender |
| [rlhf_http_ipc.py](rlhf_http_ipc.py) | CUDA IPC transfer between colocated processes | Ordinary IPC entry point requires TP=1 |
| [rlhf_async_new_apis.py](rlhf_async_new_apis.py) | Retract, update, and resume while a stream is active | Fresh output is checked; the mixed-version stream is not proven equivalent to a fixed policy |
| [rlhf_http_nccl_no_sglang.py](rlhf_http_nccl_no_sglang.py) | Standalone trainer using HTTP/NCCL without importing SGLang | Transfer report alone is not numerical validation |
| [rlhf_http_ipc_no_sglang.py](rlhf_http_ipc_no_sglang.py) | Standalone trainer using HTTP/IPC without importing SGLang | Same host and compatible GPU mappings |
| [rlhf_nccl_multi_source.py](rlhf_nccl_multi_source.py) | Two sources send disjoint parameter sets in one update | Sequential sources, not arbitrary concurrent writers |
| [rlhf_nccl_fsdp_ep.py](rlhf_nccl_fsdp_ep.py) | FSDP2 materialization followed by NCCL transfer to TP/EP inference | Full tensors are materialized before transfer |
| [rlhf_ipc_fsdp_ep.py](rlhf_ipc_fsdp_ep.py) | Per-rank materialization and IPC to colocated TP/EP inference | Trainer world size equals inference TP |
| [skip_loading_weights_in_engine_init.py](skip_loading_weights_in_engine_init.py) | Dummy initialization followed by stable disk loading | Still allocates inference structures and requires model metadata |
| [batch_invariance/reproducibility_offline.py](batch_invariance/reproducibility_offline.py) | Fixed-seed sampling across batch sizes and orders | A particular model/runtime configuration, not universal determinism |
| [pause_resume/pause_resume_offline.py](pause_resume/pause_resume_offline.py) | Active request stops advancing and resumes | No weight update in this check |
| [pause_resume/data_parallel_pause_resume.py](pause_resume/data_parallel_pause_resume.py) | Pause/resume observed on every DP replica | Offline Engine control, not a verl scheduling test |
| [routed_experts_e2e.py](routed_experts_e2e.py) | Valid expert IDs and repeatable output/routes | Does not validate training-side routing replay |

The shared implementations are [rlhf_http.py](rlhf_http.py), [standalone_trainer.py](standalone_trainer.py), [checkpoint_source.py](checkpoint_source.py), and [runtime_examples.py](runtime_examples.py). Keep wrappers small and place reusable checks in these modules or a dedicated test harness.

### Observed validation

The existing runs used A100 80GB GPUs and the installed runtime in `lmsysorg/sglang:v0.5.23-runtime`: Python 3.12.16, SGLang 0.5.23, PyTorch 2.14.1+cu130, CUDA 13.0, and Transformers 5.19.0. They did not install the source baseline as an editable package. Source inspection and runtime test evidence therefore describe different artifacts and must remain distinguishable.

| Model and layout | Existing evidence | What it does not establish |
| --- | --- | --- |
| Qwen2.5-7B-Instruct | Dense transfer and runtime smoke checks passed; checked transfers matched SGLang disk references; some HF token comparisons differed | Complete RL training correctness or cross-runtime token equivalence |
| DeepSeek-V2-Lite-Chat, TP=2, EP=2 | Standard NCCL, FSDP2 NCCL, and FSDP2 IPC matched 16-token greedy HF and disk-reference outputs; 5291 checkpoint names/shapes were checked | Exhaustive tensor-value equality, arbitrary expert layouts, or all examples on MoE |
| DeepSeek-V2-Lite-Chat, TP=2, EP=2 | Repeated routing checks matched tokens and expert arrays, with expert IDs in 0-63 | Alignment with training masks, router gradients, or replay during optimization |

The [usage guide](README.md) contains commands and report semantics. These are reported smoke results, not a published performance benchmark or a completed verl integration test. A reproducible CI artifact set is proposed below.

## Existing integration surfaces to reuse

The following observations are tied to the source revisions above, not to an unspecified latest release.

| Component | Existing behavior | Follow-up focus |
| --- | --- | --- |
| verl [BaseRollout and RolloutLayout][verl-base] | Defines rollout operations and layout metadata, including TP/PP/EP, local experts, and optional tensor slices | Reuse layout descriptions; validate actual SGLang consumer support before advertising a wire format |
| verl [checkpoint engine and manager][verl-checkpoint] | Separates parameter transport from the server adapter; has update tickets, publish/commit waits, cache lifecycle operations, and a dirty-weight resume guard | Extend coverage of these semantics across SGLang failures and replicas rather than add another update coordinator |
| verl [SGLang ServerAdapter][verl-adapter] | Consumes parameter streams, buckets tensors, calls SGLang weight-sync utilities, flushes caches, and updates `global_steps`; also has adapter/delta branches | Test session ownership, capability negotiation, and completion ordering for each selected path |
| verl [SGLang HTTP server and replica][verl-server] | Controls generation and memory, returns token/logprob output, and consumes routed experts when configured | Preserve policy metadata and validate token/logprob/route alignment through the framework |
| SGLang [weight-sync utilities](../../python/sglang/srt/weight_sync/utils.py) | Handles DTensor materialization and IPC dispatch; the reviewed helper requires the caller to hold an update session | Confirm the complete caller chain brackets all buckets correctly for each supported version pair |
| SGLang [control methods](../../python/sglang/srt/managers/tokenizer_control_mixin.py) and [request schemas](../../python/sglang/srt/managers/io_struct.py) | Provide pause/continue, begin/end update, transfer operations, and optional weight-version fields | Document and test ordering and failure semantics; begin/end alone is not an all-or-nothing transaction |
| SGLang [weight-version utilities](../../python/sglang/srt/utils/weight_versions.py) | Represent version spans over token intervals and attach them to generation metadata | Carry existing metadata through verl and test mixed-version requests before inventing a replacement schema |

For example, the reviewed verl adapter calls SGLang's bucket update helper, while the reviewed SGLang helper documents a caller-owned session. This is a compatibility boundary to test across the full call chain, not sufficient evidence by itself to declare an upstream bug. A newer source checkout and an older installed runtime may have different requirements.

## Proposed design

### 1. Keep framework and runtime responsibilities separate

verl should own training snapshots, scheduling, rollout admission, policy freshness decisions, and coordination across replicas. Its checkpoint engine remains responsible for moving parameters between training and rollout workers. Its SGLang adapter translates those parameters and lifecycle operations into the selected runtime's supported API.

SGLang should own model loading, scheduler quiescence, cache handling inside the engine, per-rank update acknowledgements, and generation metadata. Framework-specific optimizer logic belongs in verl, not in the example suite or inference server.

There are two distinct transfer paths to cover:

- The direct NCCL example sends from the trainer to the inference update group.
- A verl checkpoint engine may first deliver parameters to rollout workers, after which `ServerAdapter` uses local IPC to apply them to SGLang.

Passing the direct NCCL example does not validate the second path. The conformance suite must test the actual framework path selected by configuration.

### 2. Define completion as a visible policy transition

Use the existing update ticket and completion waits as the framework coordination boundary. The diagram below is a **proposed logical contract**, not a new HTTP state machine implemented by this branch.

```mermaid
stateDiagram-v2
    [*] --> Serving
    Serving --> Quiesced: close admission and settle active requests
    Quiesced --> Applying: open update session and transfer buckets
    Applying --> Validating: finish loading and invalidate stale caches
    Validating --> Ready: all required replicas acknowledge the snapshot
    Ready --> Serving: publish policy metadata and reopen admission
    Applying --> Failed: partial update or worker failure
    Validating --> Failed: validation or acknowledgement failure
    Failed --> Quiesced: fence failed workers and recover a complete snapshot
```

Required invariants for the proposed contract:

1. A snapshot is immutable while its consumers access tensors or IPC handles. Trainer publication and rollout commit remain separate events for transports that support asynchronous publication.
2. The coordinator closes admission for the affected replicas before any in-place write. Each configured active-request policy must explicitly drain, abort/retry, or retract requests. Cancellation outcomes propagate to the framework.
3. Every required training rank participates in materialization collectives in the same order. Gating HTTP dispatch on a leader must not skip FSDP collectives on other ranks.
4. Open any required SGLang update session around the entire logical update, including all buckets and all sources. Verify parameter ownership, completeness, dtype, shape, and loader compatibility.
5. After loading and finalization, invalidate or isolate stale KV state using the configured cache mechanism, including external caches where enabled. Restore required memory before admitting requests.
6. Publish the new serving version only after every required replica acknowledges success. Wait for rollout commit before validation or any consumer that requires the new policy. A replica excluded after failure must also be removed from request routing.
7. On partial failure, keep affected replicas closed. Recover with a verified complete snapshot or recreate them. End-session cleanup does not imply rollback, and a timeout does not imply that a remote write never happened.

For in-place updates this provides an externally controlled visibility boundary, not atomic GPU memory replacement. Do not promise global atomicity across replicas without the corresponding admission barrier. Requests already in flight must follow the configured policy.

### 3. Reuse versions and add missing identity at the adapter boundary

Retain verl's `global_steps` for training progress and SGLang's existing `weight_version`, `weight_versions`, and prefill version metadata where supported. A training step alone may repeat after restart, so integration metadata should also identify the run/recovery epoch and immutable snapshot. The final encoding is an open design question.

The proposed coordinator record contains a snapshot identity, expected previous identity, update attempt identity, target replica set, parameter manifest identity, and applied acknowledgements. These are **logical fields for the integration design**, not fields that users can pass to today's endpoints. Evaluate reuse of existing framework records before adding an API.

Version labels must track actual application. Calling `/update_weight_version` alone changes metadata and does not prove that tensors were loaded. Do not label intermediate buckets as a complete new policy while requests can observe them.

For asynchronous rollouts, preserve token version spans through the verl output path. Define which versions produced prompt processing and sampled output separately. A request may have tokens from multiple policies after an update; attaching only the server's current `global_steps` at completion cannot express that history. Start with a conservative abort/retry or reject-mixed policy until version spans and log probabilities are verified end to end. More permissive staleness policies remain a framework decision.

### 4. Specify parameter and transport contracts

Start with complete named tensors as the reference path. Generate a manifest before transmission that identifies names, full shapes, dtypes, aliases/tied parameters, and ownership. Account for intentional deduplication rather than treating raw parameter counts as universal correctness criteria.

Preserve the examples' disjointness and union checks for multiple sources. Extend them to missing, duplicate, reordered, and incompatible tensor cases. Use bounded buckets while preserving required loader fusion groups and collective order. Keep sender buffers alive until receiver completion is known.

For MoE, validate transformations between fused training parameters and checkpoint expert names against independent checkpoint metadata. Explicitly describe layer numbering, global expert IDs, EP ownership, TP slices, shared experts, and non-MoE layers. The current helper supports specific fused gate/up/down layouts; it is not a universal model converter.

For future direct shard transfer, reuse verl's `RolloutLayout` and existing ownership-aware checkpoint engine work. Verify the destination loader accepts the advertised local tensor layout. Retain the full-tensor path as a reference and fallback. An uneven trainer/inference topology is not established by the current FSDP full-tensor example.

### 5. Make compatibility observable

Each integration run should record exact SGLang and verl revisions or package builds, image digest, PyTorch/CUDA/NCCL versions, device type and topology, model/config identity, loader, transport, TP/EP/DP layout, deterministic settings, and relevant cache modes. Version strings alone are insufficient to reproduce a patched image.

Initially use a tested version-pair allowlist plus explicit feature probes. Endpoint presence in `/openapi.json` is useful but does not establish semantic compatibility. Probe or test session requirements, supported tensor formats, version metadata, pause modes, and memory tags. Unsupported combinations should fail before parameter mutation. A stable capability endpoint is a possible follow-up if existing discovery mechanisms prove insufficient; it is not assumed to exist.

The standalone trainers should remain usable without importing SGLang. Their private PyTorch process-group dependency should be isolated and tested, with a supported abstraction considered separately. IPC serialization and administrative update endpoints are for authenticated, trusted training processes, not untrusted tensor payloads.

### 6. Treat routing and log probabilities as training data

The current routed-expert example checks nonempty, valid, repeatable arrays. verl already has a routed-expert consumption path. The next step is a shared contract test for token offsets, prompt versus response positions, layer masks, top-k axes, expert numbering, and padding/truncation.

Validate models with both dense and MoE layers instead of assuming every layer has captured expert choices. Preserve enough metadata to reject an incompatible reshape. Routing replay acceptance requires an actual training-side consumer and matching loss masks; valid expert IDs alone do not prove replay correctness.

For every accepted rollout, check token/logprob lengths, finish reasons, EOS handling, truncation, abort behavior, and policy identity. Compare selected token log probabilities against a training-side reference with a declared tolerance appropriate to the model, dtype, and kernels. Set tolerances before evaluating results. Exact token equality under a deterministic same-backend disk reload remains a useful smoke gate, but is not the sole training correctness criterion.

## Validation and release gates

These are proposed gates, not results from the current branch.

| Layer | Required checks | Evidence to retain |
| --- | --- | --- |
| CPU/protocol | Manifest coverage, duplicate/missing tensors, version sequencing, incompatible capabilities, error propagation, and report schemas | Structured test results and rejected-input cases |
| GPU examples | Existing dense and MoE layouts; multiple buckets; repeated distinct snapshots; deterministic reference checks | Configuration, logs, output IDs, manifests, per-rank acknowledgements |
| Failure injection | Sender exit, receiver exit, lost acknowledgement, timeout after a partial bucket sequence, stale attempt, and replica exclusion | Closed admission until recovery; bounded termination; successful complete reload |
| verl smoke integration | Actual optimizer steps, framework checkpoint engine plus adapter, token/logprob alignment, memory lifecycle, and committed version checks | At least three distinct applied snapshots and rollout batches with verified policy identity |
| Extended CI | Multi-node transport, uneven parallel layouts, multiple DP replicas, cancellation, and restart/recovery | Explicit supported matrix, skip reasons, and resource/leak measurements |

An integration smoke test should perform a real parameter update, verify that the snapshot changes, transfer through the configured verl path, wait for commit, collect a rollout, and compare it with a checkpoint of that same updated snapshot. Reloading the original pretrained checkpoint after every step would validate the wrong model. Short smoke runs establish execution correctness, not learning quality or convergence.

Record a proposed common report envelope with `schema_version`, run/snapshot identities, capabilities, stage timings, parameter coverage, numerical comparisons, and failure stage. Existing report formats remain supported until consumers migrate. Include failure reports for startup and transport errors rather than relying only on success-path JSON files.

Measure synchronization latency by stage, bytes transmitted, peak trainer/rollout memory, generation downtime, and recovery time. Establish a full-weight baseline on the same hardware before judging an optimization. Do not set speedup claims or universal performance thresholds without measurements.

## Alternatives and tradeoffs

| Approach | Benefit | Limitation or decision |
| --- | --- | --- |
| Disk reload for every update | Simple reference and recovery source | Storage and serialization overhead; keep as reference/fallback |
| Full-tensor materialization | Easy parameter mapping and numerical comparison | Memory and communication cost; initial correctness baseline |
| Direct shard or sparse transfer | Potentially less traffic and peak memory | Requires ownership, loader, version, and recovery contracts; later gated work |
| Duplicate framework orchestration inside examples | Self-contained demonstration | Risks diverging from verl; use small examples plus framework-native integration tests |
| Double-buffered model snapshots | Potentially tighter visibility transitions | Additional memory; not required for initial in-place integration |
| Abort/retry active requests | Clear policy boundaries | Wasted generation and retry cost; conservative initial integration policy |
| Preserve requests across updates | Less discarded generation | Requires precise token/version/logprob semantics and validated staleness handling |

## Rollout and compatibility plan

The [roadmap](ROADMAP.md) defines milestones, dependencies, likely code ownership, and exit criteria. Land example/report improvements first, then a pinned verl integration test using existing interfaces. Introduce runtime extensions only when that test identifies a missing contract that cannot be addressed in the adapter.

Keep new behavior opt-in until its supported matrix passes. Preserve current full-weight paths and reports during migration. Do not silently downgrade requested consistency guarantees when a runtime lacks a capability; reject the configuration or require the caller to select a documented fallback.

No issue or PR is opened by this document. Before proposing upstream implementation changes, check current issues and PRs for overlapping work, refresh the source baseline, and have a human reviewer validate the design and relevant test results. Any AI-assisted contribution must follow the target project's contribution policy.

## Open questions for maintainers

1. Which SGLang/verl version pairs should form the first supported and CI-tested baseline?
2. Should snapshot and attempt identity remain entirely in verl, or does SGLang need additional observable acknowledgement metadata?
3. Which active-request policy should be the initial supported default, and where should mixed-version rollout filtering live?
4. Who owns begin/end session bracketing across bucketed helpers, custom loaders, and multi-source updates?
5. What model-independent metadata is needed for expert routes across dense/MoE layer mixtures and training replay?
6. Which existing layout and transfer APIs are sufficient for direct shard application, and what loader capabilities are missing?
7. Which GPU runners, local model fixtures, and maintainers can support the proposed CI gates?

[verl-base]: https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/base.py
[verl-checkpoint]: https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/base.py
[verl-adapter]: https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/sglang_rollout/sglang_rollout.py
[verl-server]: https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/sglang_rollout/async_sglang_server.py
