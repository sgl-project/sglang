# Isolate an Ascend graph regression

Identify the affected phase, model revision, request fixture, device and
software, first failing step and expected result. This example follows
SGLang `e3af697c241e34fcadde2e6bd162f7ce21809b03`. Check the target revision
and [model cookbook](../../../../.claude/rules/cookbook-first.md) before launching.

## Create a real eager baseline

[Graph resolution](../../../../python/sglang/srt/arg_groups/cuda_graph_hook.py)
applies explicit JSON keys last. A JSON `prefill.backend` of `breakable`
still wins over `--disable-prefill-cuda-graph`. An explicit per-phase backend
selector also wins over that switch. The [launcher](../../../../python/sglang/srt/server_args.py)
rejects the retired global `--disable-cuda-graph` flag.

The [Ascend feature table](../../../../docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)
lists only `disabled` for the prefill backend flag at this revision.
The [NPU prefill graph dispatcher](../../../../python/sglang/srt/model_executor/runner_backend/utils.py)
selects `breakable` for an enabled graph. Treat the following as a diagnostic
for an eligible path. A parser accepting it cannot establish device support.

For a breakable **prefill** reproduction, replace the graph argument on the
same known-good launch. Use one row per restart. Keep other JSON fields,
capture buckets, model, dtype, ranks, cache state and input schedule fixed.

| Run | Graph argument for a minimal prefill comparison |
| --- | --- |
| A | `--cuda-graph-config '{"prefill":{"backend":"disabled"},"decode":{"backend":"disabled"}}'` |
| B | `--cuda-graph-config '{"prefill":{"backend":"breakable"},"decode":{"backend":"disabled"}}'` |

If the failure requires graph decode, preserve its original settings on both
sides. For a **decode** investigation instead, hold prefill fixed and change
only `decode.backend` from `disabled` to the failing backend. Check eligibility
first. For example, [breakable NPU prefill](../../../../python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py)
rejects torch.compile and requires `prefill=allgather` when using `ascend_ops`.

## Verify both configuration and execution

1. Inspect the resolved [server information](../../../../python/sglang/srt/entrypoints/server_utils.py)
   on each launch. For a local server at `$BASE_URL`, run
   `curl -fsS "$BASE_URL/server_info" | jq '.cuda_graph_config | {prefill, decode}'`.
   Inspect `get_exec().graph.cuda_graph_config` in the published worker if
   necessary. The original launch string alone cannot establish resolution.
2. After warmup, trace the same served forward on the affected ranks. In
   [ModelRunner._forward_raw](../../../../python/sglang/srt/model_executor/model_runner.py)
   check the forward mode, real shape, selected bucket and dispatch.
   A must reach `eager_runner.execute` with `can_run_graph=False` for this phase.
   B must reach the matching [prefill](../../../../python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py)
   or [decode](../../../../python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py)
   graph runner and actually replay a captured graph. Confirm via a trace or
   debugger at [segment replay](../../../../python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py)
   or [NPU graph replay](../../../../python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py).
   Breakable graphs can include eager operators between captured segments.
3. If both runs replay, recheck overrides. If both run eagerly, inspect
   eligibility, captured buckets and fallback reasons. A startup capture log
   or a replay in the other phase cannot validate this comparison.

## Find the first divergence

Compare aligned outputs or [token logprobs](../../ascend-model-develop/references/model-debug.md#prefill-and-decode-kl-on-ascend)
on identical inputs, then change inputs between replays. Exercise exact bucket
sizes, neighboring legal sizes and repeated reuse. Check padding, output
slicing, sequence lengths, positions and KV indices on the first failing step.

Track which storage must stay stable and which contents must be refreshed.
Inspect workspace lifetime, shared pools, producer/consumer events and input
rebinding. If synchronization hides the failure, locate the missing dependency
before changing the owner of the state or lifetime.

Add a focused regression beside the [graph tests](../../../../test/registered/unit/npu/graph_runner/)
using [test conventions](../../write-sglang-test/SKILL.md). Record the commands,
resolved settings, actual paths, shapes, comparisons and unrun checks in the
[feature guide](../assets/feature-guide-template.md). Verify correctness on the
affected device before comparing unprofiled, warmed-up serving runs.
