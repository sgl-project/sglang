# Source registry

SGLang paths were checked on **2026-12-25**. External design references retain their original **2026-12-08** inspection date unless noted. Verify each recipe against the target checkout and device.

## How to use sources

- Use the target SGLang revision, its tests, and the installed SDK as the implementation contract.
- Read external skills as references; do not inherit their repository permissions, fixed workspace paths, release actions, or agent-specific orchestration.
- Pin adopted recipes to a revision and record hardware SKU, CANN, torch/torch_npu, kernel/compiler versions, and validation evidence.
- Keep retrieval date, repository HEAD date, skill-file modification date, and mirror/synchronization date separate.
- Check the original file's license and attribution before copying text or code. A collection's license does not establish the license of its external imports.

## SGLang: repository contract and reusable workflows

SGLang mainline snapshot [`8369b0eca4a24e4a9b08708831a3ca2fd784a94f`](https://github.com/sgl-project/sglang/tree/8369b0eca4a24e4a9b08708831a3ca2fd784a94f).

Relevant existing skills:

- [write-sglang-test](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/.agents/skills/write-sglang-test/SKILL.md): test conventions and placement.
- [kernel-organization](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/.agents/skills/kernel-organization/SKILL.md): implementation ownership and dispatch.
- [generate-profile](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/.agents/skills/generate-profile/SKILL.md): existing collection workflow; check device applicability.
- [env-var-conventions](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/.agents/skills/env-var-conventions/SKILL.md): avoid a second NPU configuration convention.
- [Ascend feature reference](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx): support claims must match the target revision and tested combinations.

Repository license: [Apache-2.0](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/LICENSE). Reuse repository conventions; do not assume CUDA-oriented skills apply unchanged to NPU.

## CANNBot: architecture, operators, model diagnosis

Canonical source: [cann/cannbot-skills on GitCode](https://gitcode.com/cann/cannbot-skills). Inspected GitHub mirror revision: `987e3d96b46fb8c54720e49e96322662b3de3ce1`, commit date **2026-11-28 UTC**.

- [npu-arch](https://github.com/hicann/cannbot-skills/blob/987e3d96b46fb8c54720e49e96322662b3de3ce1/ops/npu-arch/SKILL.md): distinguish product SKU, SocVersion, NpuArch, and compiler target; query resources instead of copying constants.
- [ascendc-cross-gen-migration](https://github.com/hicann/cannbot-skills/blob/987e3d96b46fb8c54720e49e96322662b3de3ce1/ops/ascendc-cross-gen-migration/SKILL.md): select a specific source/target architecture route before applying differences.
- [model-infer-profiling](https://github.com/hicann/cannbot-skills/blob/987e3d96b46fb8c54720e49e96322662b3de3ce1/model/model-infer-profiling/SKILL.md): prefer an existing framework profiler and validate collected artifacts.
- [model-infer-precision-debug](https://github.com/hicann/cannbot-skills/blob/987e3d96b46fb8c54720e49e96322662b3de3ce1/model/model-infer-precision-debug/SKILL.md): isolate prefill/decode, KV writes, attention inputs, and first-divergence layers.

License: [CANN Open Software License Agreement v2.0](https://github.com/hicann/cannbot-skills/blob/987e3d96b46fb8c54720e49e96322662b3de3ce1/LICENSE). Link to this source rather than importing it wholesale. Its model recipes contain cann-recipes-infer-specific metadata and paths; translate only after inspecting SGLang's actual interfaces. The canonical homepage announces migration of workflow plugins to `cann/cannbot`; do not treat old plugin paths as stable.

## Ascend/agent-skills: broad ecosystem skills

Inspected GitHub mirror: `155ac37bd169ddb89479af528297cfb2237400aa`, commit date **2026-05-07 UTC**; [MulanPSL-2.0](https://github.com/Ascend/agent-skills/blob/155ac37bd169ddb89479af528297cfb2237400aa/LICENSE).

- [ascend-profiling-anomaly](https://github.com/Ascend/agent-skills/blob/155ac37bd169ddb89479af528297cfb2237400aa/skills/ascend-profiling-anomaly/SKILL.md): separate interval-derived facts from causal hypotheses.
- [ascendc-operator-dev](https://github.com/Ascend/agent-skills/blob/155ac37bd169ddb89479af528297cfb2237400aa/skills/ascendc-operator-dev/SKILL.md): operator workflow reference; linked from the inspected tree, not executed here.
- [ascend-inference-repos-copilot](https://github.com/Ascend/agent-skills/blob/155ac37bd169ddb89479af528297cfb2237400aa/skills/ascend-inference-repos-copilot/SKILL.md): repository routing pattern; its declared seven-repository scope does **not** include SGLang.

Freshness caveat: [GitCode activity](https://gitcode.com/Ascend/agent-skills/pulls) is newer than this GitHub mirror. Search-index content for [PR #246](https://gitcode.com/Ascend/agent-skills/pull/246) describes a 950-to-A2/A3 API difference checker and corrections to erroneous rules. Its direct page/files could not be fully retrieved; treat it as a follow-up lead, not verified implementation evidence. Do not invent an exact merge date from relative search timestamps.

## Existing Ascend-SGLang-Skills: acknowledge prior work

Community repository: [LinyuanLi0046/Ascend-SGLang-Skills](https://github.com/LinyuanLi0046/Ascend-SGLang-Skills/tree/28bc64c7b5cb50f1306bfdec61d3c1a454e384db), HEAD `28bc64c7b5cb50f1306bfdec61d3c1a454e384db`, **2026-07-14 UTC**; [MIT](https://github.com/LinyuanLi0046/Ascend-SGLang-Skills/blob/28bc64c7b5cb50f1306bfdec61d3c1a454e384db/LICENSE).

- [sglang-npu-adapter](https://github.com/LinyuanLi0046/Ascend-SGLang-Skills/blob/28bc64c7b5cb50f1306bfdec61d3c1a454e384db/skills/sglang-npu-adapter/claude-code/skills/sglang-npu-adapter/SKILL.md): model analysis, minimal adaptation, real-weight verification; this variant last changed on **2026-06-15 UTC**, commit `df031affd0086f03884c95bb00983d923af2d2b0`.
- [npu-api-adaptation-checker](https://github.com/LinyuanLi0046/Ascend-SGLang-Skills/blob/28bc64c7b5cb50f1306bfdec61d3c1a454e384db/skills/npu-api-adaptation-checker/SKILL.md): server-argument compatibility review.

Reuse the task decomposition. Avoid separate duplicated content per agent, mandatory subagent types, frequent state recitation, fixed ports, and blanket dependency bans. Re-resolve historical `docs_new/` and `test/registered/ascend/` paths against the target checkout.

## Awesome Ascend Skills: discovery and provenance

Inspected HEAD: [`75ec89ce9d401be8ac95980e1c3f42f8d4315057`](https://github.com/ascend-ai-coding/awesome-ascend-skills/tree/75ec89ce9d401be8ac95980e1c3f42f8d4315057), **2026-10-13 UTC**.

- [profiling-analysis](https://github.com/ascend-ai-coding/awesome-ascend-skills/tree/75ec89ce9d401be8ac95980e1c3f42f8d4315057/skills/profiling/profiling-analysis): host, compute, communication, and roofline routing; discovery reference.
- [README and source index](https://github.com/ascend-ai-coding/awesome-ascend-skills/blob/75ec89ce9d401be8ac95980e1c3f42f8d4315057/README.md): distinguishes local and externally synchronized skills.
- [external ops-profiling](https://github.com/ascend-ai-coding/awesome-ascend-skills/blob/75ec89ce9d401be8ac95980e1c3f42f8d4315057/external/cannbot/ops/ops-profiling/SKILL.md): synchronization metadata records **2026-05-26**, upstream `ac5bbd2b4cf427d011874e11f8d1e8b1bef66eda`, and `license: UNKNOWN`.

The README contains an MIT license grant; GitHub's repository license field was empty. External copies retain independent provenance/license questions. Prefer their canonical upstream over an old synchronized copy.

## vLLM-Ascend: model validation design

[Model adapter skill](https://github.com/vllm-project/vllm-ascend/blob/8c990b602b257a02f7e0c338619d615f44c12601/.agents/skills/vllm-ascend-model-adapter/SKILL.md), repo HEAD `8c990b602b257a02f7e0c338619d615f44c12601`, **2026-12-08 UTC**. Skill last changed on **2026-10-15 UTC**, commit `dc8c8aceec11cf44e5f8871e6675ed9dd7364147`; [Apache-2.0](https://github.com/vllm-project/vllm-ascend/blob/8c990b602b257a02f7e0c338619d615f44c12601/LICENSE).

Borrow dummy-vs-real-weight evidence separation, explicit weight mapping, and request-level validation after readiness. Do not import vLLM paths, blanket feature requirements, automatic commit/comment actions, or fixed dependency policy into SGLang.

## TileLang: kernel reasoning and performance evidence

[tilelang-ascend skill](https://github.com/tile-ai/tilelang/blob/58ebb24c905428c8e8516206427e1a35de025d55/.agents/skills/tilelang-ascend/SKILL.md), repo HEAD `58ebb24c905428c8e8516206427e1a35de025d55`, **2026-12-07 UTC**. Skill last changed on **2026-10-29 UTC**, commit `0a8c6716513bcdf8a728735c531c210c33077784`.

Borrow buffer ownership, synchronization invariants, generated-code inspection, and comparable A/B timing. Check dialect/compiler/CANN versions and device support; this is not a universal 910/950 API specification. Its [LICENSE](https://github.com/tile-ai/tilelang/blob/58ebb24c905428c8e8516206427e1a35de025d55/LICENSE) contains MIT text with a historical collaboration notice; GitHub reports `NOASSERTION`, so preserve and inspect the actual file when reusing material.

## Cross-repository workflows

The [NPU image](../../../../docker/npu.Dockerfile) at the checked revision defaults to
[sgl-kernel-npu 2026.12.0.post7](https://github.com/sgl-project/sgl-kernel-npu/tree/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c).
The [operator example](../../ascend-kernel-develop/references/split-qk-norm.md)
follows that release. Verify the actual wheel, build arguments and callable
on the target before using its test harness.

## Refresh policy for maintainers

Recheck a source when its recipe is adopted, its path disappears, the relevant dependency changes, or tests contradict it. Record the reviewed revision and evidence. Repository activity alone does not upgrade a recipe from unverified to tested. Keep a missing validation result distinct from an explicit exclusion. See [support evidence](../../ascend-model-develop/references/environment-and-support.md).

## Primary runtime and debugging references

The SGLang documents below are pinned to the SGLang snapshot; use the matching
version when working on a different checkout. Tool repository default branches
are discovery links checked on 2026-12-08, not version locks for runnable recipes.

- [NPU installation and component pairing](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx).
- [Model adaptation](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/docs/docs/hardware-platforms/ascend-npus/development/support_new_models.mdx), [operator development](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/docs/docs/hardware-platforms/ascend-npus/development/operator_development.mdx), and [sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu).
- [SGLang NPU profiling](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx) and [quantization matrix](https://github.com/sgl-project/sglang/blob/8369b0eca4a24e4a9b08708831a3ca2fd784a94f/docs/docs/hardware-platforms/ascend-npus/optimization/quantization.mdx).
- [Ascend PyTorch Profiler](https://github.com/Ascend/pytorch/blob/master/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md), [msProbe](https://github.com/Ascend/msprobe), and [msprof-analyze](https://github.com/Ascend/msprof-analyze/blob/master/README_EN.md): use the installed version's interface. The [msIT migration notices](https://github.com/Ascend/msit/blob/master/README.md) direct former modules to standalone tools; do not freeze legacy commands into new workflows.
- [CANN versioned documentation](https://www.hiascend.com/cann/document): resolve hardware resources, API constraints, and compiler targets for the exact installed release; beta documentation does not establish stable-image support.
