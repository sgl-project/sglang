# Ascend change boundaries

These are proposed review categories, not a new repository permission system.
Paths are navigation starting points verified against upstream commit
`83f2bd6a5428df930724c7b23b78909196714862` on 2026-12-08. Re-discover moved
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

## Proposed review categories

All paths below are relative to the SGLang root. A local category never exempts
a change from review, correctness checks, or compatibility requirements.

| Category | Starting points | Decision and required evidence |
| --- | --- | --- |
| NPU-local implementation | `python/sglang/srt/hardware_backend/npu/` | Prefer the existing attention, graph, MoE, quantization, allocator, or memory component. Confirm the caller selects it and record its shape/dtype/device coverage. |
| NPU integration outside that directory | `python/sglang/srt/platforms/npu.py`, `python/sglang/srt/compilation/npu_piecewise_backend.py`, `python/sglang/srt/disaggregation/ascend/`, `python/sglang/srt/lora/backend/ascend_backend.py`, `python/sglang/srt/layers/moe/moe_runner/ascend.py` | These are valid NPU locations. Follow their shared interface and lifecycle; test the connection to runtime, not just the helper. |
| Shared contract: higher review attention | `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/layers/attention/base_attn_backend.py`, `python/sglang/srt/models/`, `python/sglang/srt/model_executor/`, `python/sglang/srt/managers/`, `python/sglang/srt/mem_cache/`, `python/sglang/srt/distributed/`, `python/sglang/srt/platforms/` | Explain why a local implementation cannot suffice. Preserve other-backend import, dispatch, defaults, tensor contracts, and state ownership; identify affected consumers and relevant regression checks. |
| Configuration and user-visible behavior | `python/sglang/srt/server_args.py`, `python/sglang/srt/arg_groups/`, `python/sglang/srt/environ.py` | Follow the current configuration architecture and env-var skill. State default, validation, compatibility, and documentation impact. Do not duplicate a CLI flag with an environment variable. |
| Tests and documentation | `test/registered/npu/`, `test/registered/unit/npu/`, `python/sglang/test/ascend/`, `docs/docs/hardware-platforms/ascend-npus/` | Test helpers in the package are not CI entry points. Use current registration conventions and meaningful behavioral tests. Check docs-specific instructions before editing docs. |
| Dependencies and CI | `docker/npu.Dockerfile`, `python/pyproject_npu.toml`, `scripts/ci/npu/`, `scripts/ci/npu_suites.py`, `.github/workflows/pr-test-npu.yml` | Check the complete component tuple, installation/release path, runner availability, and actual selected tests. A package version bump is a compatibility change. |
| External operator implementation | Separate `sgl-project/sgl-kernel-npu` repository | Validate there; coordinate operator release and SGLang integration. Verify the installed release provides the invoked symbol and semantics. |

## Changes that need explicit justification

Do not silently change public defaults or unrelated GPU paths to make an NPU
test pass; drop assertions, skip failing cases, or relax accuracy thresholds
without numerical evidence; or apply broad monkey patches that hide an import
or capability error. Such changes need a concrete contract, scope, and review
justification, not a directory-based exception. Unrelated work stays separate.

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
