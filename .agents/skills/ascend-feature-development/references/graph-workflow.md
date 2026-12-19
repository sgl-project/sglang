# Graph replay correctness walkthrough

Use when a model works eagerly but fails, diverges, or regresses under NPU graph
execution. This is a structural guide, not a hardware-validated reproduction.
Source anchors were checked at `83f2bd6a5428df930724c7b23b78909196714862` on
2026-12-08; inspect the target revision before applying them.

## Inputs and source path

Record a minimal request/input fixture, expected result, model revision, full
device/software tuple, launch configuration, and the first failing iteration.
Start at the [NPU graph backend](../../../../python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py),
then follow callers into the shared runner and attention metadata preparation.
For a breakable path inspect [its backend](../../../../python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py);
for piecewise compilation inspect [its integration](../../../../python/sglang/srt/compilation/npu_piecewise_backend.py).
Confirm which path executes instead of inferring it from a CUDA-named class.

## Isolate and reproduce

1. Derive the graph-off/on controls from the current launcher/configuration.
   Save both exact commands; hold model, request, dtype, cache state and other
   features constant. Confirm the eager baseline before debugging replay.
2. Capture and replay the same inputs, then update inputs between replays.
   Compare relevant tensors/logprobs against the baseline with a justified
   tolerance. A successful first replay does not exclude stale subsequent input.
3. Choose actual capture buckets from the configuration. Exercise their exact
   sizes, neighboring legal sizes, changing lengths, and repeated buffer reuse.
   Check how padding and output slicing map real work to the captured shape.

## Inspect the first divergence

Trace metadata updates, input/output storage addresses, workspace ownership,
allocation lifetime, and producer/consumer stream events across capture/replay.
Determine which tensors must retain stable storage and which contents must be
refreshed. Include shared pools or multiple graph variants only when present.
Use one diagnostic change at a time; if synchronization removes the failure,
locate the missing dependency before making synchronization the permanent fix.

## Fix and validate

Place the fix at the owner of the incorrect state or lifetime. Add a focused
case beside the relevant [graph unit tests](../../../../test/registered/unit/npu/graph_runner/)
using [current test conventions](../../write-sglang-test/SKILL.md), then run the
actual affected NPU eager/capture/replay path and relevant shape transitions.
Mocked unit checks cannot establish device replay or numerical correctness.
Report tested commands, SHA, tuple, comparisons, traces and unrun checks in the
[feature guide](../assets/feature-guide-template.md). Measure speed separately
after correctness, with profiler overhead and graph warmup accounted for.
