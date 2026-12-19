# Bottleneck decision guide

Use the target chip's documentation and measured trace. This table suggests
experiments, not fixed tuning values or claims that every chip exposes every tool.

| Observation | Evidence to obtain | Candidate experiment |
| --- | --- | --- |
| Long host gaps / many short launches | CPU stacks, dispatch time, synchronization, graph coverage | Remove a measured host synchronization or compare supported eager/graph modes |
| Large compute kernels on critical path | Shapes, arithmetic intensity, Cube/Vector usage where observable, measured bandwidth/compute limits | Compare existing implementations of the same contract before adding a kernel |
| Memory movement dominates | HBM traffic, layout conversions, redundant reads/writes, workspace and buffer lifetime | Reduce a conversion or fuse a measured producer/consumer boundary |
| Operator resource limit or poor tiling | Exact SoC constraints, actual UB/L1/L0 use, alignment, compiler diagnostics, shape tails | Adjust tiling within documented limits; validate small/odd/empty cases and bounds |
| Long collective waits | All relevant rank timelines, collective ordering, tensor sizes, transport/topology, per-rank workload | Isolate skew from communication cost; compare a supported topology or dispatch configuration |
| Prefill/decode interference | Queue time, batch composition, cache pressure, phase timing | Compare scheduling/batching parameters while holding the arrival process fixed |
| Graph regressions | Capture buckets, graph hit/fallback behavior, stable addresses and metadata updates | Compare one bucket in eager and replay; check a shape just outside the bucket |
| Memory growth / OOM | Allocation timeline, KV/workspace accounting, request lifecycle, cache reuse | Separate true retention from fragmentation and capacity; verify abort/retract cleanup |

Inspect dependencies before claiming overlap. A communication kernel executing
beside compute may still delay the next consumer. Use the platform's synchronization
and timing semantics for operator measurements; host enqueue latency is not device
execution time.

For kernel work, verify dtype/scale/layout contracts and numerical references,
then benchmark the actual caller's shapes. Consult the current
[operator optimization guide](../../../../docs/docs/hardware-platforms/ascend-npus/development/operator_performance_optimizing.mdx)
and the owning kernel repository. Hardware constants belong to an explicitly
versioned implementation or validated tuning record, not a family-wide Skill rule.
