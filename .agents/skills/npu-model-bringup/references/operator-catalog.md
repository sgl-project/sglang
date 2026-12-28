# Operator and kernel capability catalog

## S1 static inventory

Start from the PM's static summary and text path. Group repeated layers by implementation and precision. Cover embeddings, attention or recurrent state, cache, feed-forward layers, routing and output head as applicable. Include draft or other optional paths only when assigned. Record uncertainties for the architecture worker. Use the [knowledge worker's findings](model-contract.md#knowledge-lookup) and request specific missing evidence instead of repeating the survey.

Write one row per distinct required operation in the assigned trial. PM merges it into `OPERATOR_CATALOG.md`.

| Field | What to record |
| --- | --- |
| Requirement | Layer, shape, dtype, layout, hot path or one-time setup, scales, packing, activation and compensation |
| Candidate | Operator and wrapper names, source revision and file, supported chips, shapes and alignment |
| Installed runtime | Image ID, package version, available signature or registry entry and any ABI mismatch |
| Status and evidence | `source_only`, `installed_unverified` or `missing`, with path or file and line. Reserve `verified_on_device` for real execution. |
| Gap and action | Smallest S2 test for uncertain dispatch, missing wrapper, incompatible build or implementation gap |

S1 uses metadata, source and safe CPU-only inspection. If importing an extension would initialize a device, defer that check. No device tests, kernel builds or profiling in S1. A missing implementation is an adaptation task.

## Where to check

Use E0 paths and pins. Start with the exact installed package and serving checkout. Inspect only relevant sections.

- Target container: `sgl_kernel_npu` exports, installed shared libraries, `torch_npu` and `torch.ops` registries. Verify runtime availability separately from the cloned sources.
- SGLang: `python/sglang/srt/` model calls, attention, quantization, NPU backends and registered kernels. Follow fallback conditions through the actual wrapper.
- `sgl-kernel-npu`: `docs/api/en/operators/`, Python wrappers under `python/`, `csrc/` and native tests.
- CANN and vendor implementations: installed aclnn/OPP, official recipes and the matching `ops-transformer` branch. Check the relevant implementation, docs, tests and examples. Record any fallback to `master` and verify applicability against the installed version.

## Device verification and implementation

From S2 onward, follow [device ownership](adaptation.md#device-ownership). With compute authorization, exercise representative shapes and boundaries. Check active dispatch, layout, dtype, scales, offsets, clipping, activation order and numerical behavior against the contract. Report the command, version, trace or log, result and rollback. Only PM updates the shared catalog.

Before writing a kernel, check existing CANN, model-vendor and framework implementations, KB evidence, available rebuilds and small adapters. For a genuine gap, give PM a work order with the missing semantics, build plan, real-shape tests and fallback. Follow repository build and test rules. Implement required correctness fixes in S2. Prefer existing fusions in S5 and write new performance kernels only for remaining measured hotspots.
