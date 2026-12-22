---
name: ascend-kernel-develop
description: Develop, integrate, test or optimize sgl-kernel-npu operators used by SGLang on Ascend. Use for operator dispatch, native or Triton changes, wheel compatibility, numerical mismatches and device microbenchmarks.
---

# Develop an Ascend operator across repositories

## Trace the dispatch before choosing a fix

1. Apply [SGLang development guidance](../ascend-develop-guides/SKILL.md).
   Record both revisions, the installed wheel and import path, SoC, CANN,
   PyTorch and torch_npu. Compare the deployment with the kernel tag and
   archive selection in [npu.Dockerfile](../../../docker/npu.Dockerfile).
2. Trace the SGLang call through eligibility checks, the public
   `sgl_kernel_npu.operators` API and the implementation selected on this
   architecture. Check which path actually ran. An `auto` registration
   can alias a single implementation without providing fallback.
3. Capture local shapes **after** sharding and padding, strides, dtypes,
   scales, mutations, stream dependencies and graph mode. Reproduce with
   these inputs outside the model. If the public API matches its reference,
   inspect the caller's layout, eligibility and result consumption before
   attributing a model regression to the kernel.

## Change the owning layer

- In SGLang, keep model policy, buffer ownership, capability guards and
  fallback at the integration point. Preserve imports on non-NPU hosts.
  Apply [kernel organization](../kernel-organization/SKILL.md) to in-tree APIs.
- In sgl-kernel-npu, follow the [operator contribution guide](https://github.com/sgl-project/sgl-kernel-npu/blob/a1810790d3cf0db7332eb1c836b3bcb1f5f0d578/docs/developer_guide/contribution_guide.md)
  at the target revision. Extend an equivalent API where possible. Register
  the concrete implementation and its supported generations, keep `auto`
  consistent, export the public function and update both API indexes and
  language versions. Reject invalid metadata before launch.
- For native operators, trace build registration, host tiling, device code
  and the Torch adapter in the [Ascend C example](https://github.com/sgl-project/sgl-kernel-npu/blob/a1810790d3cf0db7332eb1c836b3bcb1f5f0d578/docs/developer_guide/ascendc_operator_tutorial.md).
  For Triton, keep kernel and launch logic under `implementation/triton`
  and expose them through the operator registry.

## Measure and tune

Use the [split Q/K normalization example](references/split-qk-norm.md)
for a wheel build, public API accuracy checks, profiling and caller tests.
Cover legal tails, rejected inputs, and the guarded fallback. Compare against
an independent implementation. For stateful ops isolate inputs, check writes
and reset state between iterations.

Separate host launch gaps from on-device work. For bandwidth pressure,
count redundant reads, writes and layout conversions. For poor utilization
on short batches, inspect the number of independent tiles and tail work.
Change one factor, rerun accuracy, then compare the affected shapes and
neighboring sizes against the original implementation on the same device.

## Integrate the tested build

For a new dependency, follow the [multi-PR workflow](../../../docs/docs/hardware-platforms/ascend-npus/development/contribution_guide.mdx).
Verify a compatible release contains the symbol and implementation before
relying on it in SGLang. Report development wheels and release coverage
separately. Confirm model correctness and [measure serving performance](../ascend-model-develop/references/model-performance.md)
on the selected path before reporting an end-to-end gain.
