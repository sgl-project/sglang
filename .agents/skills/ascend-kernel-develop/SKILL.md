---
name: ascend-kernel-develop
description: Develop, integrate or tune an Ascend operator in SGLang or sgl-kernel-npu. Use for a missing wheel symbol, unexpected dispatch, a numerical mismatch in a specific op, or Ascend C and NPU Triton microbenchmarks.
---

# Develop an Ascend operator

| Symptom | First check |
| --- | --- |
| Import failure, unknown implementation or wrong wheel | Compare the image pin, installed package and [live registration](references/split-qk-norm.md#verify-the-wheel-and-dispatch). |
| Fusion skipped or output differs | Inspect the caller's eligibility guards and fallback. Reproduce the public API with the exact **local** input after sharding and padding. |
| Slow operator in a trace | Match shape, dtype and frequency to the measured service phase. Use the [accuracy and timing example](references/split-qk-norm.md#test-the-public-api) for the implicated shapes. |
| New operator or backend | Find a neighboring API with the same contract and follow [implementation ownership](#implementation-ownership). |

For a slow service with no operator evidence, begin with
[model profiling](../ascend-model-develop/references/model-performance.md).

## Locate the call and implementation without an NPU

From the SGLang root, use the actual Python symbol. For an unfamiliar trace
name, start at the enclosing framework call and follow imports and aliases.

```bash
op=fused_split_qk_norm
git grep -nF -e "$op" -- python/sglang/srt test/registered/unit/npu test/registered/npu
git grep -nE 'SGLANG_KERNEL_NPU_TAG|sgl-kernel-npu-.*zip' -- docker/npu.Dockerfile
python3 .agents/skills/ascend-develop-guides/scripts/probe.py
```

When a matching sgl-kernel-npu checkout is available, run the following
from **its root**. Follow the public export into the registry, implementation
and tests. Check which generation the registration covers.

```bash
op=fused_split_qk_norm
git rev-parse HEAD
git grep -nF -e "$op" -- python/sgl_kernel_npu/sgl_kernel_npu/operators
git ls-files -- "*$op*"
```

Without a device, return the candidate call sites, guard outcomes, expected
implementation and the first unrun check. Distinguish an import-time hardware
probe failure from a missing operator. The [split Q/K example](references/split-qk-norm.md)
includes a branch table and links to the sources for the image pin.

## Implementation ownership

- **SGLang** owns model policy, buffer lifetimes, input layout, guards and
  fallback. If the isolated operator agrees with its reference, inspect
  strides, scales, aliasing, stream dependencies and output consumption.
  Preserve imports on non-NPU hosts. Check [shared boundaries](../ascend-develop-guides/references/change-boundaries.md)
  for shared edits and [kernel organization](../kernel-organization/SKILL.md)
  for in-tree APIs.
- **sgl-kernel-npu** owns the public API and implementation. For a new op,
  [register the function and its implementations](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/docs/developer_guide/contribution_guide.md),
  align generation guards for aliases, export the function, and update both
  API indexes and language versions. Reject invalid metadata before launch.
  For [Ascend C](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/docs/developer_guide/ascendc_operator_tutorial.md),
  trace build registration, host tiling, device code and the Torch adapter.
  Keep Triton kernels and launch logic under `implementation/triton`.

## Verify the change

Check legal tails, rejected inputs, fallback and mutations against an
independent reference. Reset state between trials. For tuning, change one
factor at a time. Investigate redundant reads and layout copies for bandwidth
pressure, or tile count and tail work for low utilization on short batches.
Recheck accuracy and compare the affected and neighboring shapes on the
same device.

Report both revisions, wheel, hardware, selected path, skips and measured
scope. Separate API accuracy, device timing and [serving performance](../ascend-model-develop/references/model-performance.md).
For a dependency update, check the [multi-PR workflow](../../../docs/docs/hardware-platforms/ascend-npus/development/contribution_guide.mdx)
and verify the released artifact contains the tested symbol before relying
on it in SGLang.
