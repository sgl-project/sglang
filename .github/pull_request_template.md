<!-- Thank you for your contribution! Please follow these guidelines to enhance your pull request. If anything is unclear, submit your PR and reach out to maintainers for assistance. Join our Slack community at https://slack.sglang.io to discuss further. -->

<!-- PR title: [Type] scope: title, or [Type] [Hardware] scope: title.
Type: Feat, Fix, Refactor, Perf, Doc, Test, CI, or Chore.
Scope: any module or model name (no fixed list or letter-case restriction), e.g. attention, qwen3, or flash-attn.
Hardware: optional single tag without spaces. Use uppercase hardware tags (AMD, NVIDIA, NPU, MI300X), except for exactly these four spellings: Intel, Apple, Huawei, Ascend.
Title: no letter-case restriction.
Reverts: use GitHub's default title, Revert "original title".
Examples: [Fix] attention: Fix KV cache indexing; [Perf] [AMD] flash-attn: Optimize decode performance. -->

## Motivation

<!-- Describe the purpose and goals of this pull request. -->

## Modifications

<!-- Detail the changes made in this pull request. -->

## Accuracy Tests

<!-- If this pull request affects model outputs (e.g., changes to the kernel or model forward code), provide accuracy test results. -->

## Speed Tests and Profiling

<!-- If this pull request impacts inference speed, provide benchmarking and profiling results. -->

## Checklist

- [ ] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit).
- [ ] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations).
- [ ] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [ ] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).

## Model Recipe Sign-off (required when touching `test/ppu/` or model tests)

- [ ] **Preserved capabilities & intentional `Resolved Command Diff`**: Required serving capabilities (topology/parallelism, quantization/KV dtype, tool-call & reasoning parsers, speculative decoding) are preserved, and every `base -> head` change in CI's `Resolved Command Diff` is intentional.
- [ ] **Behavioral assertion beyond `HTTP 200`**: Verified non-empty generation (`content` or `reasoning_content`), complete SSE `[DONE]` framing, and/or bounded GSM8K accuracy.
- [ ] **Legacy deduplication & verification links**: Updated `replaces_legacy_cases`, ran `ppu_recipe.py validate --all` + `render-matrix --check` (canonical files under `test/ppu/recipes/*.yaml` only), and linked verification evidence.

## Review and Merge Process

> [!IMPORTANT]
> **PPU CI in `t-head/sglang-for-sail`**: To run PPU CI on this PR, ask a maintainer with write access to apply **`run-ci-ppu`** (Fast Sanity) or **`run-ci-ppu-nightly`** (Model Sanity). **Do NOT apply `run-ci`** or run `/tag-run-ci-label` / `/tag-and-rerun-ci`, as `run-ci` targets upstream NVIDIA GPU workflows that have no hosted runners in `t-head/sglang-for-sail`.

1. Ping Merge Oncalls to start the process. See the [PR Merge Process](https://github.com/sgl-project/sglang/blob/main/.github/MAINTAINER.md#pull-request-merge-process).
2. Get approvals from [CODEOWNERS](https://github.com/sgl-project/sglang/blob/main/.github/CODEOWNERS) and other reviewers.
3. For PPU CI, ask a maintainer to apply `run-ci-ppu` (or `run-ci-ppu-nightly`) directly; do **not** add `run-ci`. (Upstream NVIDIA GPU commands such as `/tag-and-rerun-ci` and `/tag-run-ci-label` only apply to `sgl-project/sglang`.)
4. After green CI and required approvals, ask Merge Oncalls or people with Write permission to merge the PR.
