# Environment and support evidence

From the repository root, run the [metadata probe](../../ascend-develop-guides/scripts/probe.py)
in the worker's Python environment. With only a checkout, omit both options.
Add either source independently as it becomes available.

```bash
python3 .agents/skills/ascend-develop-guides/scripts/probe.py \
  --model-dir "${MODEL:?set MODEL to a local checkpoint}" \
  --server http://127.0.0.1:30000
```

Separate the local interpreter's packages from a remote worker's evidence.
If the module resolves outside this checkout, verify which build the worker
actually imports before testing a patch. Missing fields, an inaccessible
endpoint or an installed package alone cannot establish support.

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

Check the reported chip variant and its [documented mapping](../../../../docs/docs/hardware-platforms/ascend-npus/reference/glossary.mdx). CUDA-compatible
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
