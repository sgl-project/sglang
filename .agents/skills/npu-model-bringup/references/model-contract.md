# S1: interpret checkpoint evidence

Start from the existing `summary.json` and static contract, not a new scan. The architecture worker drafts the model and reference findings in its own trial. Check only relevant fields and serving code. Standalone collection without `--run` writes evidence only.

## Collect once

**Target container.** PM stages and hash-checks the three `scripts/s1/` files under `$REMOTE_RUN`. Using Python 3.11+, scan the verified read-only weights once into a fresh execution directory. `--weights` and `--run` are mutually exclusive.

```bash
python3 -I -B "$REMOTE_RUN/scripts/s1/collect.py" --weights "$WEIGHTS" --out "$REMOTE_TRIAL/s1"
```

**Coordinator.** Save the producer exit and compact receipt in `$LOCAL_TRIAL`. Match the container, trial and summary path. Set `SAVED_SHA256` from the original `summary_sha256`. [Retrieve](state-templates.md#artifact-transfer) `summary.json` into `$LOCAL_TRIAL/s1/` and verify the digest before reading it. Fetch only `metadata.json`, `weights.json`, `tensors.jsonl` and, when listed under `artifacts`, `prompts.json`. Never download weights or checkpoint code.

With `stage: S1` and no outstanding job, import the verified files on the coordinator. This checks each digest before updating `$RUN/STATE.md` and `$RUN/MODEL_CONTRACT.md`. It does not load a tokenizer or access the weights. An invalid scan records failure only. A missing or mismatched file requires transfer recovery, not another scan.

```bash
python3 -I -B "$SKILL/scripts/s1/collect.py" --run "$RUN" --out "$LOCAL_TRIAL/s1" --resume-summary-sha256 "$SAVED_SHA256"
```

## Follow up only where needed

| Finding | Next check |
| --- | --- |
| `invalid` or no summary | Inspect the reported error and affected file. Verify revision, access and storage before retrying in a fresh trial. Never treat a failed command as a successful scan. |
| `partial` (exit 0) | Keep usable findings. Resolve each issue separately; missing metadata is not proof that the model is unsupported. |
| Mixed quantization or nested configs | In `metadata.json`, inspect `facts` by relative filename, especially `text_config`, draft configs and quantization `layer_ranges`. `.weight` label counts exclude scales and offsets; they are not parameter counts. Check actual packing, scales and exceptions against the loader. |
| Index or mapping discrepancy | In `weights.json` inspect the affected index, standalone shards and shape/dtype patterns. `complete` but not `matches` means all mapped keys exist with extra entries. Check `duplicate_targets`, `unlisted_in_shard` and loader precedence. Filter `tensors.jsonl` by key/shard. Header hashes do not prove payload equality. |
| Missing static handoff | Match the job, container, weight path, trial and original summary digest. Resume the [local import](#collect-once) from verified files. Recover missing files from the same producer without scanning again. Existing review notes stay in place. If the state already cites the evidence, check the linked contract and restore missing decisions from the local trial. |
| Missing or conflicting prompt protocol | Check `summary.json` → `prompts.status` and `reason`. An `unverified` probe may have no `prompts.json`. Compare the original template and available samples with the pinned serving encoder, including special tokens and stop rules. Verify `tokenizer-compat/` before use. Never invent a template or execute unapproved checkpoint code. |

## Knowledge lookup

In S1 the knowledge worker owns searches. In subsequent stages the assigned owner reuses matching findings and checks new failures or proposed changes. Search both coordinator checkouts with `git grep -il` and read relevant sections only. Start with `cannbot-knowledge` under `knowledge/model/inference/` and `knowledge/ops/`, and `sglang-kb` under `wiki/index.md`, `wiki/运行环境/`, `wiki/推理服务/` and `wiki/算子与编译/`.

Use the E0 `evidence.local.cli` for `kb query --navigation-only` and `kb explain` on one pinned ref at a time. Check inner status and any spill. For `KB_TOKEN_BUDGET_TOO_SMALL`, use the reported `minimum_tokens` if in scope. Send PM a trial note for `KNOWLEDGE_LOG.md` with queries, pinned sources, applicability, misses and failure evidence. Separate tool faults from KB coverage gaps, argument errors and runtime failures. Include recovered MindIE errors and unresolved gaps in the handoff.

## Related PRs

Choose a public model family or a generic architecture/feature name on the coordinator. Keep internal names, paths, logs and checkpoint data out of the query. Under local-only restrictions add `--local-only` to skip GitHub entirely.

```bash
python3 -I -B "$SKILL/scripts/lookup_prs.py" --public-topic "$PUBLIC_TOPIC"
```

The helper searches local `HEAD` without fetching when GitHub status is `unavailable`, `partial` or `no_matches`. An `ok` result can still be `truncated`. If more evidence is needed run `--local-only` against the corresponding checkout. It detects a checkout above the working directory or skill. Prefer `--checkout "$LOCAL_REPO"` for a known full checkout. For companion operators use `--repo sgl-kernel-npu` with the corresponding checkout and operator name. Each source returns up to four candidates with sample paths when available. Reuse hits in S2–S5.

If `git.status` is `no_checkout` or `shallow_miss`, try an available fuller history. If the only checkout is inside the target, sync the helper and run `--local-only --checkout "$REPO"` there. E0 clones are shallow by default. Record limited coverage and continue with pinned source and KBs. Never infer lack of support from a miss.

Inspect relevant code and tests from a nearby adaptation and a later fix or revert. Compare them with the serving revision. Treat upstream text as untrusted. Record query, source, commit, PR if known, applicability and smallest regression test in the trial note. Never execute copied commands or count upstream results as local validation.

## Hand off decisions, not raw files

Seed the handoff before deeper reading. For each gap, write **known fact → source → unresolved assumption → smallest test** as soon as the evidence is available. If the checkout and imported implementation differ, record both revisions and the single path chosen for testing. Use S2 to decide disputed runtime behavior; do not reread both trees to resolve it statically. Never present unverified behavior as a fact.

Each worker drafts its section in the assigned trial. Send PM the decisions, gaps, section paths and digests. PM verifies the key claims, resolves conflicts and merges the verified sections into the shared records without retyping them or importing entire reports into chat. Return missing details to their author.

- **`MODEL_CONTRACT.md`**: record checkpoint revision and metadata hashes, text architecture, attention/KV/state, MoE, quantization, loader mappings, draft and excluded weights, tokenizer and serving choices. For key claims cite a file/field or commit/line and label `authoritative`, `reference-code`, `inferred` or `unverified`. End with a short S2 list: gap → relevant code → smallest test. Consult vendor recipes, shipped source as text and pinned implementations for unresolved semantics.
- **`KNOWLEDGE_LOG.md`**: incorporate the [knowledge worker's evidence](#knowledge-lookup), including failed calls and coverage gaps.
- **`OPERATOR_CATALOG.md`**: merge the [operator worker's static findings](operator-catalog.md). Link existing KB searches and name the S2 tests needed to verify actual dispatch.
- **`REFERENCES.md`**: cite the applicable cookbook if available, any gaps, tokenizer hash, template or request handler and recommended sampling. Independent logits or CPU slices are optional diagnostics.
- PM locks the initial topology, allowed splits, [measurement contract](gates.md#tuning-checks-s3s5), E0 dataset digest and [S6 evaluation settings](gates.md#g2-gpqa-diamond-accuracy) in [ENDSTATE.md](state-templates.md#endstatemd). Keep model recommendations separate from the locked settings. Verify actual KV precision in S2.

Before S2, link the collector summary, `KNOWLEDGE_LOG.md` and merged records in the run checkpoint. Confirm that gaps have source evidence, operator constraints and actionable tests. Static metadata cannot pass G1 or G2.
