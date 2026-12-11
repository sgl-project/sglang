# Must-Read Skills Before Modifying Components

Before modifying the following components, read the listed skill first.

- **Speculative decoding code** (anything under `python/sglang/srt/speculative/`, related attention backends, scheduler accumulators, IPC fields, observability metrics, or CLI flags) → [`speculative-naming`](../skills/speculative-naming/SKILL.md)
- **`Scheduler` / `TokenizerManager` / `ModelRunner` `__init__`** (`python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/model_executor/model_runner.py`) → [`large-class-style`](../skills/large-class-style/SKILL.md)
- **Any edit to a frozen core file** (currently `python/sglang/srt/model_executor/model_runner.py`) → [`large-class-style`](../skills/large-class-style/SKILL.md)
- **Environment variables** (adding, renaming, or reviewing any `SGLANG_*` env var, migrating a legacy `SGL_*` alias, or touching `python/sglang/srt/environ.py`) → [`env-var-conventions`](../skills/env-var-conventions/SKILL.md)
- **Chat rendering in `rust/sglang-processor`** (adding or changing a model under `rust/sglang-processor/src/render/`, or its parity fixtures) → [`processor-model-parity`](../skills/processor-model-parity/SKILL.md)
- **Multimodal preprocessing in `rust/sglang-processor`** (anything under `rust/sglang-processor/src/mm/`, its `mm_parity` fixtures, or a `dynamo-multimodal` bump) → [`processor-mm-parity`](../skills/processor-mm-parity/SKILL.md)
- **Kernels** (adding, moving, renaming, or reviewing anything under `python/sglang/kernels/`, its `KernelSpec` registrations, or kernel tests and benchmarks) → [`kernel-organization`](../skills/kernel-organization/SKILL.md)
- **Scripted runtime** (anything related to the scripted runtime) → [`scripted-runtime-notes`](../skills/scripted-runtime-notes/SKILL.md)

- **Ascend NPU development** (NPU model adaptation, backend integration, operators, or inference features, including shared code changed for NPU support) → [`ascend-contribution`](../skills/ascend-contribution/SKILL.md); then follow its task-specific routing.
