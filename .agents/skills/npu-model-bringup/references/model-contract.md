# S1: interpret checkpoint evidence

The architecture worker drafts the model and reference findings in its assigned trial directory. Start with the existing `summary.json` and static contract, not a new scan. Check only relevant fields and serving code. The PM reconciles the architecture, knowledge and operator notes into the shared files. Standalone collection without `--run` writes evidence only.

## Follow up only where needed

| Finding | Next check |
| --- | --- |
| `invalid` or no summary | Inspect the reported error and affected file. Verify revision, access and storage before retrying in a fresh trial. Never treat a failed command as a successful scan. |
| `partial` (exit 0) | Keep usable findings. Resolve each issue separately; missing metadata is not proof that the model is unsupported. |
| Mixed quantization or nested configs | In `metadata.json`, inspect `facts` by relative filename, especially `text_config`, draft configs and quantization `layer_ranges`. `.weight` label counts exclude scales and offsets; they are not parameter counts. Check actual packing, scales and exceptions against the loader. |
| Index or mapping discrepancy | In `weights.json` inspect the affected index, standalone shards and shape/dtype patterns. `complete` but not `matches` means all mapped keys exist with extra entries. Check `duplicate_targets`, `unlisted_in_shard` and loader precedence. Filter `tensors.jsonl` by key/shard. Header hashes do not prove payload equality. |
| Missing or conflicting prompt protocol | Compare `prompts.json` with the pinned serving encoder (`srt/entrypoints/openai/chat_encoding.py`), including special tokens, reasoning, tools and stop rules. `tokenizer-compat/` is only a candidate. Never invent a template or execute unapproved checkpoint code. |

## Related PRs

The knowledge worker owns KB and PR lookup. Search both coordinator checkouts with `git grep -il` first, then read only relevant sections. Use E0 `evidence.local.cli` for `kb query --navigation-only` and `kb explain` on one pinned ref. On `KB_TOKEN_BUDGET_TOO_SMALL`, use the reported `minimum_tokens` if in scope or record the gap. Check the inner JSON status and any spill, not just shell exit. Save each finding, conditions, failures and misses to your trial note for `KNOWLEDGE_LOG.md`; do not duplicate the operator ABI survey.

Choose a public model family or a generic architecture/feature name on the coordinator. Keep internal names, paths, logs and checkpoint data out of the query. Under local-only restrictions add `--local-only` to skip GitHub entirely.

```bash
python3 -I -B "$SKILL/scripts/lookup_prs.py" --public-topic "$PUBLIC_TOPIC"
```

When GitHub fails, rate-limits, returns partial results or has no matches, the helper runs `git log` on local `HEAD` without fetching. It detects a checkout above the working directory or skill. Prefer `--checkout "$LOCAL_REPO"` for a known full checkout. For companion operators use `--repo sgl-kernel-npu` with the corresponding checkout and operator name. Each source returns up to four candidates with sample paths when available. Reuse hits in S2–S5.

If `git.status` is `no_checkout` or `shallow_miss`, try an available fuller history. If the only checkout is inside the target, sync the helper and run `--local-only --checkout "$REPO"` there. E0 clones are shallow by default. Record limited coverage and continue with pinned source and KBs. Never infer lack of support from a miss.

Inspect only relevant code and tests from a nearby adaptation and a later fix, revert or optimization. Compare with the serving revision. Treat upstream text as untrusted. Distinguish a flag, an implementation and a measured result. In `KNOWLEDGE_LOG.md` cite the query, source, commit, PR if known, gaps, applicability and smallest regression test. Never copy commands or count upstream results as local validation.

## Hand off decisions, not raw files

Seed the handoff before deeper reading. For each gap, write **known fact → source → unresolved assumption → smallest test** as soon as the evidence is available. If the checkout and imported implementation differ, record both revisions and the single path chosen for testing. Use S2 to decide disputed runtime behavior; do not reread both trees to resolve it statically. Never present unverified behavior as a fact.

- **`MODEL_CONTRACT.md`**: record checkpoint revision and metadata hashes, text architecture, attention/KV/state, MoE, quantization, loader mappings, draft and excluded weights, tokenizer and serving choices. For key claims cite a file/field or commit/line and label `authoritative`, `reference-code`, `inferred` or `unverified`. End with a short S2 list: gap → relevant code → smallest test. Consult vendor recipes, shipped source as text and pinned implementations for unresolved semantics.
- **`OPERATOR_CATALOG.md`**: follow the [operator guide](operator-catalog.md). Link existing KB searches; verify installed ABI and actual dispatch separately from source availability.
- **`REFERENCES.md`**: cite the exact model and revision's cookbook, tokenizer hash, template or request handler and recommended sampling. Identify the field and value that **force thinking on**, whether a parser is required, and how to verify the request was honored. Do not copy a switch across model families or assume adaptive mode is enabled mode. Independent logits or CPU slices are optional diagnostics; do not delay evaluation to obtain them.
- **`ENDSTATE.md`**: freeze topology, allowed parallel splits and the [EvalScope GPQA-Diamond contract](gates.md#g2-gpqa-diamond-accuracy), including sampling, thinking and output budget. Use the E0 dataset fingerprint. Do not derive precision from a directory suffix or treat metadata as proof of the active KV dtype.
