# Ascend change boundaries

Use these categories to find owners and tests. Paths were checked at
`8369b0eca4a24e4a9b08708831a3ca2fd784a94f` on 2026-12-25. Re-discover moved
files, consumers, and applicable instructions in the checkout being changed.

## Rules already established by the repository

- The [general contribution guide](../../../../docs/docs/developer_guide/contribution_guide.mdx)
  prefers new hardware-specific components over drastic changes to existing
  code, with the common existing path first in multi-branch adaptation code.
- [Component rules](../../../../.claude/rules/modify-component-must-read.md)
  route kernel, configuration, speculative-decoding, and core-class changes
  to their existing skills. Read the applicable rules before changing them.
- [Large-class style](../../large-class-style/SKILL.md) defines
  `python/sglang/srt/model_executor/model_runner.py` as frozen: construction,
  wiring, delegation, and minimal coordination are allowed; domain computation
  belongs in a collaborator. Frozen does not mean all edits are forbidden.
- [Kernel organization](../../kernel-organization/SKILL.md) governs public
  in-tree kernel APIs and their tests. Ascend C / Triton operators supplied by
  the separate NPU kernel package follow its repository's contribution rules.

## Change locations

All paths below are relative to the SGLang root. A local category never exempts
a change from review, correctness checks, or compatibility requirements.

| Category | Starting points | Decision and required evidence |
| --- | --- | --- |
| NPU-local implementation | `python/sglang/srt/hardware_backend/npu/` | Prefer the existing attention, graph, MoE, quantization, allocator, or memory component. Confirm the caller selects it and record its shape/dtype/device coverage. |
| NPU integration outside that directory | `python/sglang/srt/platforms/npu.py`, `python/sglang/srt/compilation/npu_piecewise_backend.py`, `python/sglang/srt/disaggregation/ascend/`, `python/sglang/srt/lora/backend/ascend_backend.py`, `python/sglang/srt/layers/moe/moe_runner/ascend.py` | These are valid NPU locations. Follow their shared interface and lifecycle; test the connection to runtime, not just the helper. |
| Shared contract: higher review attention | `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/layers/attention/base_attn_backend.py`, `python/sglang/srt/models/`, `python/sglang/srt/model_executor/`, `python/sglang/srt/managers/`, `python/sglang/srt/mem_cache/`, `python/sglang/srt/distributed/`, `python/sglang/srt/platforms/` | Explain why a local implementation cannot suffice. Preserve other-backend import, dispatch, defaults, tensor contracts, and state ownership; identify affected consumers and relevant regression checks. |
| Configuration and user-visible behavior | `python/sglang/srt/server_args.py`, `python/sglang/srt/arg_groups/`, `python/sglang/srt/environ.py` | Read [runtime context](../../sglang-runtime-context/SKILL.md) for resolved config and [environment conventions](../../env-var-conventions/SKILL.md) for environment variables. State default, validation, compatibility, and documentation impact. Do not duplicate a CLI flag with an environment variable. |
| Tests and documentation | `test/registered/npu/`, `test/registered/unit/npu/`, `python/sglang/test/ascend/`, `docs/docs/hardware-platforms/ascend-npus/` | Test helpers in the package are not CI entry points. Use current registration conventions and meaningful behavioral tests. Check docs-specific instructions before editing docs. |
| Dependencies and CI | `docker/npu.Dockerfile`, `python/pyproject_npu.toml`, `scripts/ci/npu/`, `scripts/ci/npu_suites.py`, `.github/workflows/pr-test-npu.yml` | Check the complete component tuple, installation/release path, runner availability, and actual selected tests. A package version bump is a compatibility change. |
| External operator implementation | [sgl-kernel-npu workflow](../../ascend-kernel-develop/SKILL.md) | Validate there and coordinate the release with SGLang integration. Verify the installed release provides the invoked symbol and semantics. |

## Changes that need explicit justification

Keep unrelated defaults and GPU behavior unchanged. Investigate failed
assertions, numerical drift and unsupported imports before changing test
coverage, thresholds or dispatch. Document the contract and evidence behind
any intentional change.

For shared imports, establish that CPU and non-NPU environments do not need
`torch_npu` or `sgl_kernel_npu` merely to import unrelated functionality. For
device selection, inspect the current platform and NPU capability helpers:
CUDA-compatible compute capability is not an Ascend hardware identifier.

## Validation follows the contract

- Local operator: reference outputs, supported boundaries and rejection cases,
  actual dispatch, then representative timing on the stated target.
- State/cache/graph change: eager and replay results, changing batch/sequence
  sizes, reuse/retraction or eviction where relevant, stream and lifetime checks.
- Shared interface: relevant import/unit checks plus affected other-backend
  behavior; disclose unavailable hardware instead of claiming parity.
- Dependency update: installation/symbol compatibility and minimal end-to-end
  execution with the pinned release, not just a locally rebuilt wheel.

Use the current [test guide](../../../../test/README.md),
[write-sglang-test](../../write-sglang-test/SKILL.md), and
[CI workflow guide](../../ci-workflow-guide/SKILL.md). Older examples may still
show retired test paths or cleanup APIs; document conflicts and verify against
the current test helpers and workflow before copying a command.

## Worked review: a change to MLA prefix gathering

A stale token in the middle of a reused page can come from page compaction or
from stale lengths passed by a caller. Search the implementation and consumers
together, then find tests by symbol rather than relying on suite names.

```bash
git grep -n -w gather_mla_cache_tokens -- python/sglang/srt test/registered
git grep -n -E 'register_.*_ci|def test_' -- test/registered/unit/npu/attention/test_npu_mla_prefix_cache.py
```

In a prepared test environment, the [prefix test](../../../../test/registered/unit/npu/attention/test_npu_mla_prefix_cache.py)
has a CPU path. It also exercises the NPU when explicitly enabled on a device.

```bash
SGLANG_TEST_NPU=0 python -m pytest -q test/registered/unit/npu/attention/test_npu_mla_prefix_cache.py
```

If the compacted indices include a tail token from a partial page, inspect
[the gather helper](../../../../python/sglang/srt/hardware_backend/npu/attention/mla_cache.py).
If the helper passes on the failing inputs, trace the lengths and block IDs
supplied to both KV and RoPE gathers in the [Ascend caller](../../../../python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py).
Repeat with `SGLANG_TEST_NPU=1` on the target host and verify the affected
serving path. A CPU-only result covers neither device execution nor cache hits.
