# Must-Read Skills Before Modifying Components

Before modifying the following components, read the listed skill first.

- **Speculative decoding code** (anything under `python/sglang/srt/speculative/`, related attention backends, scheduler accumulators, IPC fields, observability metrics, or CLI flags) -> [`speculative-naming`](../../.agents/skills/speculative-naming/SKILL.md)
- **`Scheduler` / `TokenizerManager` / `ModelRunner` `__init__`** (`python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/model_executor/model_runner.py`) -> [`large-class-style`](../../.agents/skills/large-class-style/SKILL.md)
- **Any edit to a frozen core file** (currently `python/sglang/srt/model_executor/model_runner.py`) -> [`large-class-style`](../../.agents/skills/large-class-style/SKILL.md)
- **Runtime config & `ServerArgs` / `RuntimeContext`** (adding, reading, or mutating config, `get_config()`, `get_parallel()`, `get_flags()`, `arg_groups/`) -> [`sglang-runtime-context`](../../.agents/skills/sglang-runtime-context/SKILL.md)
- **Environment variables** (adding, renaming, or reviewing any `SGLANG_*` env var, migrating a legacy `SGL_*` alias, or touching `python/sglang/srt/environ.py`) -> [`env-var-conventions`](../../.agents/skills/env-var-conventions/SKILL.md)
- **Chat rendering in `rust/sglang-processor`** (adding or changing a model under `rust/sglang-processor/src/render/`, or its parity fixtures) -> [`processor-model-parity`](../../.agents/skills/processor-model-parity/SKILL.md)
- **Multimodal preprocessing in `rust/sglang-processor`** (anything under `rust/sglang-processor/src/mm/`, its `mm_parity` fixtures, or a `dynamo-multimodal` bump) -> [`processor-mm-parity`](../../.agents/skills/processor-mm-parity/SKILL.md)
- **Kernels** (adding, moving, renaming, or reviewing anything under `python/sglang/kernels/`, its `KernelSpec` registrations, or kernel tests and benchmarks) -> [`kernel-organization`](../../.agents/skills/kernel-organization/SKILL.md)
- **Ascend NPU development** (model adaptation, backend features, NPU operators, or shared code changed for Ascend) -> [`ascend-develop-guides`](../../.agents/skills/ascend-develop-guides/SKILL.md)
- **Before opening or updating a PR** (simplifying and de-slopping your own branch diff before push / `gh pr create`) -> [`simplify-pr`](../../.agents/skills/simplify-pr/SKILL.md)
