---
name: ascend-performance-debug
description: Diagnose or optimize SGLang inference latency, throughput, memory use, graph execution, or communication on Ascend NPUs after establishing correctness. Use for NPU profiling and performance regressions; use ascend-model-bringup for initial model adaptation or numerical failures.
---

# Diagnose Ascend inference performance

Read [ascend-contribution](../ascend-contribution/SKILL.md) before code changes.
Record the [environment tuple](../ascend-model-bringup/references/environment-and-support.md)
and read only the relevant [profiling guide](../../../docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx)
and [performance test guide](../../../docs/docs/hardware-platforms/ascend-npus/evaluation/performance_testing.mdx).
Use installed SGLang/torch_npu profiler options verified against the target revision.
The CUDA prerequisites and commands in `generate-profile` are not NPU instructions.

## Form and test a bottleneck hypothesis

1. Define the objective: TTFT, inter-token latency/TPOT, end-to-end latency,
   throughput at a stated latency SLO, peak memory, or a reproducible regression.
   Separate prefill, decode, and mixed serving workloads.
2. Establish accuracy and a warmed-up baseline. Fix model, input/output length
   distribution, concurrency/arrival rate, cache state, topology, and sampling.
   Preserve raw results and repeat runs enough to distinguish the effect from noise.
3. Collect a bounded representative profile, including ranks needed to explain
   communication. Confirm device events and requested execution phases are present;
   a host-only trace cannot establish device utilization. Measure throughput and
   latency separately without profiler overhead.
4. Inspect the critical path using the [decision guide](references/bottleneck-triage.md).
   Correlate host gaps, device kernels, copies, synchronization, memory pressure,
   and collective dependencies. Summed kernel durations across streams/ranks are
   not end-to-end elapsed time.
5. Propose one change with a falsifiable prediction, implement at the owning
   boundary, and compare the same workload and environment. Keep a known-good path
   available for the comparison. Check correctness and relevant feature interactions
   before interpreting a speedup.
6. Report regressions as well as gains, latency percentiles and throughput with
   units, run variance, memory changes, and the validated tuple. Do not generalize
   a microbenchmark improvement into serving throughput or 910 results into 950.

Use the current profiling documentation to choose torch_npu profiling, msprof,
or msprof-analyze. For precision debugging, return to
[ascend-model-bringup](../ascend-model-bringup/SKILL.md). Verify tool versions and
command help rather than copying legacy msit subcommands.

For graph-specific regressions, use the
[graph walkthrough](../ascend-feature-development/references/graph-workflow.md)
to inspect capture, replay, and fallback behavior.

## Execution and output

Profile only the assigned devices and processes. Bound capture duration, preserve
logs before cleanup, and terminate only processes created for this task using the
current test helper or recorded PIDs. Avoid global process-name kills and changing
shared driver/runtime configuration as a profiling shortcut.

Return the hypothesis, evidence on the critical path, code delta, controlled
comparison, raw artifact paths, and untested conditions using the
[evidence template](../ascend-contribution/assets/evidence-template.md).
