# Environment and support evidence

Record these fields with each reproduction or compatibility claim. Read only the
environment information needed for the task; do not collect credentials or an
unfiltered environment dump.

| Dimension | Required evidence |
| --- | --- |
| Hardware | Exact SoC/device name, available architecture identifier, board/server, device and die count, memory capacity, topology, assigned device IDs |
| Runtime | Driver and firmware, CANN toolkit/runtime, PyTorch, torch_npu, Python, OS/architecture |
| Extensions | sgl-kernel-npu release/SHA, triton-ascend and other kernel/communication packages actually used |
| Source | SGLang SHA plus local diff; container digest or reproducible installation manifest |
| Model | Checkpoint and tokenizer revisions, architecture/config, weight dtype and quantization/scale format |
| Execution | Attention/MoE backend, graph mode, TP/DP/EP/CP, relevant feature flags and environment overrides |
| Workload | Input/output lengths, concurrency or arrival rate, cache state, warmup, sampling configuration |

Use the installed device query and current SGLang platform helpers. In particular,
CUDA-compatible compute capability is not a reliable Ascend hardware identifier.
Do not silently map every 910-family device to A2/A3 or every 950 device to one
capability set. Record the exact reported chip variant and any documented mapping.

For each feature and tuple, distinguish:

- **Documented**: a source explicitly declares support for that tuple.
- **Implemented**: a reachable code path exists at the recorded revision.
- **Validated**: an identified test actually passed on the recorded environment.
- **Unknown / unsupported**: evidence is missing, or a source explicitly rejects it.

These are separate evidence fields, not an automatic promotion chain. A passing
single-card eager run does not validate graph capture, multi-node execution, or a
different quantization scheme. Record WIP/TBD entries as incomplete, not supported.

Record source URL, source revision/release, last checked date, scope, and the
evidence artifact. Refresh when the target hardware/software tuple or relevant API
changes, or before reusing a previously unverified recipe. When sources disagree,
inspect the target revision's code, tests, and package APIs; state the discrepancy
and the remaining uncertainty rather than silently choosing a convenient example.
