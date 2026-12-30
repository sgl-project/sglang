# Operator and kernel capability catalog

## Static inventory

Use the imported checkpoint summary, selected text path and pinned revisions. List the operations required for that path. Group repeated layers by implementation and precision. Cover embeddings, attention or recurrent state, cache, feed-forward layers, routing and output head as applicable. Report missing dependencies first. Leave unused alternatives unverified.

Use metadata, source and safe CPU-only inspection. Do not import an extension that could initialize a device. Static inspection includes no execution tests, builds or profiling.

Record one row per distinct operation for `OPERATOR_CATALOG.md`.

| Field | Evidence |
| --- | --- |
| Requirement | Layer, shape, dtype, layout, setup vs recurring call, scales, packing, activation and compensation |
| Implementation | Operator, wrapper, dispatch predicate, fallback, revision, source file, supported chips, shapes and alignment |
| Installed runtime | Image ID, package version, exported signature or registry entry and any ABI mismatch |
| Status | `source_only`, `installed_unverified`, `missing` or `verified_on_device` with a source location or execution record |
| Impact | Missing semantics or incompatible call on the selected path, available alternative and remaining uncertainty |

## Where to check

Start with the installed package and serving checkout. Use pinned references and relevant knowledge findings for comparison.

- Installed runtime — `sgl_kernel_npu` exports, shared libraries, `torch_npu` and `torch.ops` registries.
- SGLang — model calls, attention, quantization, NPU backends and registered kernels under `python/sglang/srt/`.
- `sgl-kernel-npu` — `docs/api/en/operators/`, wrappers under `python/`, `csrc/` and native tests.
- CANN and vendor implementations — installed aclnn/OPP, official recipes and matching `ops-transformer` revision. Record any fallback to `master` and check applicability against the installed version.

## Dispatch evidence

Reserve `verified_on_device` for an observed execution. Match rank, layer, input shapes, layout, dtype, quantization and the actual call to the wrapper and registered implementation. Distinguish CANN primitives, extensions and generated kernels. Record fallback and uncovered shapes separately. An installed symbol, a launch flag or a successful answer alone cannot prove which implementation ran.

Reuse existing integrated evidence when available. For a missing implementation describe the required semantics, supported fallback, build requirements and representative shapes. A catalog entry describes capability and evidence only.
