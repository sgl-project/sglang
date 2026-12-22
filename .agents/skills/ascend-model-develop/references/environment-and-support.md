# Environment and support evidence

Check the [installation matrix](../../../../docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx)
and [supported models](../../../../docs/docs/hardware-platforms/ascend-npus/reference/support_models.mdx)
at the target revision. Record the fields that determine the result. Redact
credentials and avoid full environment dumps.

| Dimension | Evidence |
| --- | --- |
| Hardware | Exact SoC from the installed device tools (e.g. `npu-smi info`), board, allocated cards vs logical devices, memory, IDs and interconnect |
| Runtime | Driver, firmware, CANN toolkit/runtime, PyTorch, torch_npu, Python, OS and architecture |
| Extensions | sgl-kernel-npu version/SHA and kernel or communication packages actually loaded |
| Source | SGLang SHA and local changes, image digest or installation manifest |
| Model | Checkpoint and tokenizer revisions, chat template, architecture, dtype, quantization and scale format |
| Execution | Resolved attention and MoE backends, graph mode by phase, TP/DP/EP/CP, relevant flags and overrides |
| Workload | Prompt and output lengths, concurrency or arrival rate, cache state, warmup and sampling |

Check the reported chip variant and its documented mapping. CUDA-compatible
compute capability and family labels such as 910 or 950 cannot identify the
feature set.

Keep each claim scoped to that configuration and behavior.

- **Documented** means a cited source declares support.
- **Implemented** means the path is reachable in the specified revision.
- **Validated** means an identified test passed on that configuration.
- **Unknown** means evidence is missing or inconclusive. A 950DT case with only
  910 evidence can be selected for validation. WIP or TBD alone leaves it open.
- **Unsupported** requires a cited exclusion or an implementation constraint
  that rules out this configuration. Name the restriction and affected version.

Record the source, revision, date, test result and artifact for each claim.
A failed run may be a regression. Report conflicting evidence and the next
discriminating check. An eager pass leaves untested graph and multi-node paths
unknown.
