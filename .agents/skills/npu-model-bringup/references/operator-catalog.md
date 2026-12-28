# Operator / Kernel Capability Catalog

Read this during S1 CONTRACT and before any kernel work from S2 onward. Do not assume an operator exists in the image just because it exists in a source checkout, and do not write a new kernel before searching existing operators/APIs.

## Operator worker output

In S1, group repeated layers by implementation and precision. Draft one row per distinct text path in your trial directory, with installed ABI, assumptions and the smallest unresolved test. Knowledge owns KB and PR lookup; use its notes when available, do not repeat that search or wait for it. Defer baseline performance diagnosis to S3.5 and optional features and fusions to S4/S5. No device tests in S1. PM integrates the rows into `OPERATOR_CATALOG.md`.

### 1. Derive required operations from the contract

Trace the selected text path from embeddings through the actual attention or state updates, feed-forward layers and output head. Include routing, quantization, cache or speculative operations only where the contract calls for them. Do not turn an example model’s operator list into requirements.

For each operation record: shape/layout/dtype, quantization semantics/scales, SKU/alignment constraints, whether hot or one-time.

### 2. Query sources (search before implementing)

For tuning, prefer official CANN and model-vendor fused implementations first. Check the vendor recipe and published operator package, version, supported chips, shape range, quantization and fallback. Verify the actual dispatch in the installed stack. Next try existing framework/kernel integrations and small adapters. Only implement a new performance kernel after the S5 profile identifies a remaining bottleneck. S2 correctness fixes do not need to wait for performance profiling.

- **Codex-local cloned `cannbot-knowledge`** (path from `KB_ROOT` in `CONTEXT.md`; search as a repo; record commit):
  - `knowledge/model/inference/apis/sgl_kernel_npu/` — SGLang NPU op/API cards (layout/dtype/SKU/ABI notes)
  - `knowledge/ops/{ascendc,pypto,tilelang,triton,catlass,catlass-dsl,cannbotdsl,shared}/` — operator-development references
  - `knowledge/model/inference/**/sglang*` — kernel integration workflow, quant/attention/MoE/sparse/communication cards
  - `recipes/`, `evals/*sglang*`
  - command: `git -C <codex_kb_root>/cannbot-knowledge grep -n "<op/term>"` (or `git ls-files` + `grep`; containers may lack `rg`)
- **Codex-local cloned `sglang-kb`** (path from `KB_ROOT` in `CONTEXT.md`; search `wiki/index.md` + `git grep`):
  - `wiki/算子与编译/`: SGLang 昇腾算子开发与优化, `SGL-Kernel-NPU-仓库入口.md`, `CANNbot-知识库算子索引.md`, `Triton-Ascend-官方文档索引.md`, GPU MoE/kernel notes
  - `wiki/运行环境/` and `wiki/推理服务/`: NPU supports/params/quant/model support matrix/performance & accuracy evaluation/deployment recipes
- **Cloned `sgl-kernel-npu`**:
  - `docs/api/en/operators/**` API contract docs (inputs, layout, dtype, quantization, shape guards)
  - `python/sgl_kernel_npu/sgl_kernel_npu/operators/**` Python wrappers and dispatch/fallback code
  - `csrc/**` kernels, `tests/**` contract tests; build system/README
- **Cloned `sglang`**:
  - model/layer usages (`python/sglang/srt/models/`, `layers/quantization/`, `hardware_backend/npu/`), attention backends, custom-op registries/`python/sglang/kernels/` (if present)
  - grep for existing similar ops/quant schemes/attention paths before adding new ones
- **Running target container** (authoritative for what is actually installed):
  - installed wheel/package version and files (`import sgl_kernel_npu`; inspect exported names/`__all__`/`inspect.signature`; locate `.so`/compiled libs)
  - available torch/torch_npu/custom ops (list registries/`torch.ops` namespaces where applicable)
  - record image ID, installed wheel version, and whether the op is present/loadable in **this** image (source main may be newer than installed wheel)
- **Build and validation**: use the pinned operator repository’s build instructions, native tests and CANN or PyTorch profiler traces. Keep the fallback and compare actual dispatch.
- **CANN operator library `ops-transformer`** (cloned; search as a repo):
  - `attention/`, `moe/`, `mc2/`, `gmm/`, `mhc/`, `ffn/`, `mamba/`, `engram/`, `posembedding/`, `experimental/` — operator implementations (attention/MoE/MC2/MoE-matmul/quantized ops)
  - `docs/` (zh/en develop/install/debug guides, operator lists, ABI/layout notes), `tests/`, `examples/`
  - Use the branch matching the target CANN version (e.g. `9.2.0` for CANN 9.2.0); `master` may mismatch the installed CANN — record branch/commit and search with `git -C <repos>/ops-transformer grep -n "<op>"`. Compare with `sgl-kernel-npu`/SGLang wrappers to see whether the op is directly callable or needs a wrapper/kernel adaptation.
- **Platform operator references** (when available): CANN built-in aclnn/opp, Catlass/PTO/Triton-Ascend references; record exact version/branch and applicability.

### 3. Catalog entry schema

For each required operation:

| Field | Content |
| --- | --- |
| Required op | derived from model contract (with layer/shape/dtype/quant semantics) |
| Candidate implementations | CANN / model vendor / other provider, op/API names + source repo/commit + wrapper/doc paths |
| Runtime availability | present in target image/wheel version? import/dispatch result, ABI match |
| Constraints | layout (ND/NZ/BNSD…), dtype, alignment, shape bounds, SKU limits, scale/compensation semantics |
| Verification status | `verified_on_device` / `source_only` / `installed_unverified` / `missing` |
| Gap / action | use existing / adapt wrapper / rebuild kernel / new kernel with repository-native build and tests |
| Provenance | file:line or artifact path + confidence |

Also record a short operator/kernel search log: terms searched, repos/commits, commands, and key hits so the next run can reproduce the search.

## Rules

- **Search-first**: exhaust `sgl_kernel_npu`, SGLang existing ops, CANN built-ins and KB operator cards before proposing a new kernel.
- **Source ≠ installed**: a function in the cloned repo may not exist in the image's installed wheel; verify in the target container and record the version/ABI.
- **Layout and numerical semantics are part of the contract**: match the exact activation, scales, compensation and packing; a similar operator name does not establish equivalence.
- If writing a new kernel, create a work order in `OPERATOR_CATALOG.md` and validate with real-shape tests/benchmarks + numerical parity against the contract reference; record build/verify evidence.
- Never invent an operator API or assume a documented API is compiled/enabled on the target SKU.

## Exit checklist

- [ ] Required operations list derived from `MODEL_CONTRACT.md`
- [ ] KBs, `sgl-kernel-npu`, `sglang`, installed runtime and applicable vendor operators checked with recorded commands/commits
- [ ] `OPERATOR_CATALOG.md` filled with candidates, availability, constraints, gaps/actions, provenance
- [ ] Every `missing`/`unsupported` entry has either a kernel work order or a documented blocker
