---
name: ci-test-audit
description: Audit the existing test tree and CI configuration for improvements, using a catalog of patterns previously applied in this repo. Use when asked to audit tests or CI, shrink CI time or cost, find redundant or misplaced tests, deduplicate test fixtures while preserving coverage, clean up a test group, or review whether a CI change follows established practice.
---

# CI / Test Audit

Audits what is already in `test/`, `.github/` and `scripts/ci/`. For writing a new test see
[write-sglang-test](../write-sglang-test/SKILL.md); for how the pipeline dispatches and
gates work see [ci-workflow-guide](../ci-workflow-guide/SKILL.md).

## Preserve coverage during refactoring

For a request to reduce test boilerplate without changing coverage, apply C6
in [action-items.md](action-items.md). Share launch helpers, fixtures and input
builders. Keep independent reference logic, cases and CI budgets intact.
Reserve deletion and re-tiering proposals for explicit cost or coverage audits.

1. Use `sglang.test.ci.ci_register` on each tree. Diff the sorted relative paths
   from `registered_test_files(".")`, then compare `collect_tests(files)` for
   affected files. Include every backend, stage/runner or legacy suite, cadence,
   disabled reason and `est_time`. Account for any intentional moves or splits.
   Keep literal calls and the executable main guard in each enabled file.
2. Compare collected IDs per file, including parameter values. Use
   `pytest --collect-only -q` for pytest cases and `unittest.TestLoader` for
   unittest. Compare skips and collection failures separately. A matching count
   can hide a replaced case. Subtests and loops need runtime checks.
3. Run the file through its CI entry point (`python3 file.py -f` where used).
   Verify cases actually ran. Compare subtests, inputs, seeds, effective launch
   arguments, thresholds, failure paths and teardown. For hardware coverage
   distinguish mocked calls from real launches. See #58085, #58453 and #58757.

## Audit steps

1. **Read [action-items.md](action-items.md).** It is the substance of this skill: patterns
   applied to this repo, each with a way to spot it, what is not the pattern, and example PRs.
2. **Take the scope from the user**: a test group, a stage, a workflow file, or a complaint
   like "this suite is slow", and how thoroughly. Decide which patterns apply to it.
3. **Collect findings.** Each names the file, the pattern it matches, and what to do.
   "This suite could be trimmed" is not a finding; "`TestFooLargePage` is a strict subset of
   `TestFooRetractLargePage`, drop it" is. For hundreds of files, follow
   [Auditing at scale](#auditing-at-scale).
4. **Report** as in [Reporting](#reporting): propose, do not apply.
5. **Update the catalog** when a pattern shows up in newer work or a new one recurs: keep the
   pattern text general; the example PRs are replaceable evidence.

## Auditing at scale

An audit over hundreds of files (a whole tier, every CPU test) splits the reading from
the judgment:

- **Inventory first.** Collect each file's registrations, cost (live estimate x GPUs,
  from the `sglang-ci-stats` model), and the exact items to check (CI-skipped classes,
  overlapping configs) with a script, before any agent reads a file.
- **Fan out file reads to the cheapest model** with a fixed brief and a TSV answer, in
  chunks of about 15 files. The brief lists the exact items to verify; "review every
  case in the file" makes the pass slow and adds nothing.
- **For cost audits**, challenge each file's value. Identify a change that would
  turn it red and check which other tests catch that change.
- **The main agent re-judges** every verdict, most expensive first, before reporting.
  Treat cheap-model "covered by X" or "superseded by Y" verdicts as leads: in one audit
  none of 20 proposed file deletions held on verification.
- **Re-tier before deleting.** For cost, moving a test down a tier saves far more than
  deleting it (B2). Delete only what never runs in CI or is verified redundant.
- **Failure evidence comes from failed runs' job logs.** `sglang-ci-stats` records only
  successful jobs, so whether a tier catches regressions the tier above misses is read
  from the failed scheduled runs on main.
- **Verify a re-tier or trim.** Use the [coverage checks](#preserve-coverage-during-refactoring)
  on the affected files. Account for every removed ID, moved case and changed
  registration against the proposed change.
- **Measure a CPU speedup from CI, not from one run.** Each CPU shard log carries one
  `{"file": ..., "passed": ..., "elapsed": ...}` line per file; compare a PR run against
  the median of several runs of other PRs from the same hour. Runner-to-runner noise on
  the whole suite is tens of seconds.

## Reporting

- Group findings by confidence, not by pattern id. Lead with the ones whose evidence is in
  the file you read; keep speculative ones separate, with what you would need to check.
  Skip what you are not reasonably sure about: a long list of maybes costs more to triage
  than it saves.
- Deleting a test, moving a registration to another stage, and changing a threshold are
  decisions for the user. Land them as separate changes, since a trim and a threshold
  change fail for different reasons.
