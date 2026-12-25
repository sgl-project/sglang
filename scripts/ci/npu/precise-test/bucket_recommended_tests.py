#!/usr/bin/env python3
"""
Bucket coverage-recommended tests per CI suite.

Runs after the precision selector has produced recommended_pytest_paths.txt
(one pytest path per line, repo-relative, optional ::case suffix). In CI that
selector is the lb-actions/precision-test step (build-map + PR selection
share the same Python package). The registry is parsed once, split into the
per-commit (key path) and nightly=True (extra block) pools, and each pool is
intersected with the recommendation. Per-suite GitHub Actions outputs:

    only_tests_<key>         recommended files for the suite, union of both
                             blocks. Each pass first selects its own registry
                             pool (per-commit or nightly=True) and then applies
                             this filter, so the key path and extra block each
                             run only their own recommended subset.
    should_run_<key>         job gate: the key path has tests, or the extra
                             block is enabled (--extra-enabled) and has tests
    extra_only_tests_<key>   diffusion jobs only (-k tokens); they have no
                             key-path counterpart
    extra_should_run_<key>   diffusion job gate (the safety gate can force a
                             full run in precision mode)

    should_run_<key> / extra_should_run_<key> are 'false' when precision mode
    is active and the relevant pool is empty -> the caller skips the job; also
    'false' for ALL suites when nothing was recommended and the changed-file
    list is available; 'true' otherwise (incl. full suites). A suite forced
    full by the multimodal safety gate stays 'true' regardless of both skip
    paths. A pool that enumerates no registered test takes the precision skip
    path too: run_suite.py reads the same registry, so the job would execute
    zero tests.

Suite keys replace '-' with '_' because GitHub Actions output names must be
valid shell identifiers. Any failure path yields empty/missing outputs, which
callers treat as "run the full suite".

Changed test files
------------------
Every changed file that is registered in a block's pool is added to that
block's bucket, even when the selector recommends nothing. A test-only PR
therefore runs the tests it edits, and a newly added test runs without waiting
for the coverage baseline. An empty recommendation with changed test files is
precision for those files, not skip_all.

Suites outside the bucketing
----------------------------
``--always-full-suites`` names suites this workflow runs in full outside the
bucketing (e.g. ``extra-a-test-npu``, the CPU job that always runs its whole
suite). A recommended or changed file registered there is reported as run in
full by that suite instead of "not run by this workflow". Such a file never
creates a bucket and never changes the precision decision: the suite runs
whether or not the recommendation mentions it.

Decision model (precision vs full)
----------------------------------
Precision mode has the highest priority: when --precision-mode is not 'true',
every suite runs in full, no matter what was recommended. Otherwise a full run
is triggered by only three signals:

  - a changed path in _FULL_RUN_PATHS (the pipeline configuration files),
  - a missing changed-file list (precision selector did not run to completion),
  - no suite enumerating a single registered file (the enumeration itself is
    broken: unreadable test tree or registry/run_suite drift),

plus the multimodal baseline safety gate described below.

Everything else is decided by the recommendation: an empty one skips every
suite, a non-empty one runs only the buckets. Precision mode is therefore not
keyed off "is any bucket non-empty" — a recommendation that no scheduled suite
contains (a base-a CPU unit test, a nightly-only test, a deleted test file) is
not runnable in this workflow, and a full run would not run it either. This is
what keeps a PR that only edits a CPU unit test from re-running the whole a3
matrix.

Diffusion (multimodal_gen) suites are enumerated from the NPU diffusion case
config instead of test/registered, and they recommend at test-case
granularity: one file holds several expensive cases, so a file-level list
would be equivalent to running the whole suite. ``--diffusion-suites`` takes
``job-name:suite`` pairs, e.g.
``multimodal-gen-test-1-npu-a3:1-npu,multimodal-gen-test-4-npu-a3:2-npu``.
Their ``only_tests_<key>`` lines are pytest ``-k`` tokens rather than paths:

    [<case_id>]            parametrized diffusion case
    <standalone file stem> standalone diffusion test file

Safety gate: if the coverage baseline (``--case-map``) has no multimodal_gen
entry, the diffusion buckets are forced to full-suite. Without that gate a
baseline built before multimodal collection existed would make every
multimodal bucket empty, and precision mode would silently skip the diffusion
cases. The same full-suite fallback applies per suite when the baseline is
missing any of that suite's cases or standalone files: a newly added case has
no coverage-map key by definition, so no PR could ever recommend it until the
baseline is rebuilt. A forced suite ignores BOTH the precision-mode skip and
the skip-all rule below — "the baseline cannot judge this suite" is not the
same as "no test is affected".

When --github-summary points at $GITHUB_STEP_SUMMARY, a markdown section is
appended with the recommended test cases, counts, per-suite buckets, the files
handled by a non-bucketed always-full suite, and the files that matched no
suite pool (not run by this workflow).
--report-file writes the same section to a plain file (e.g. for artifact
upload, so the report is downloadable from the run page).

Usage:
    python3 bucket_recommended_tests.py \
        --recommended recommended_pytest_paths.txt \
        --changed-files pr_changed_files.txt \
        --suites extra-b-test-1-npu-a3,extra-c-acc-test-2-npu-a3 \
        --key-path-suites extra-b-test-1-npu-a3 \
        --always-full-suites extra-a-test-npu \
        --diffusion-suites multimodal-gen-test-1-npu-a3:1-npu,multimodal-gen-test-4-npu-a3:2-npu \
        --case-map test_case_map.json \
        --precision-mode true \
        --github-output "$GITHUB_OUTPUT" \
        --github-summary "$GITHUB_STEP_SUMMARY" \
        --report-file recommended-tests-report.md

Two blocks from one invocation and one registry parse:

* ``only_tests_<suite>`` holds the union of both blocks' recommended files. It
  is shared by the per-commit pass and the ``--nightly`` pass; each selects
  its own registry pool first, so the union narrows both correctly.
* ``should_run_<suite>`` folds the ``--extra-enabled`` gate in, so the caller
  gates the job on one output. Diffusion jobs keep ``extra_should_run_<job>``:
  the safety gate can force them full while precision mode is on.
* Diffusion jobs have no key-path counterpart: ``extra_only_tests_<job>``
  carries their ``-k`` tokens.
"""

import argparse
import ast
import glob
import json
import os
import posixpath
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# Repo layout: this script lives at <repo>/scripts/ci/npu/precise-test/.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]

DIFFUSION_UTILS_DIR = REPO_ROOT / "scripts" / "ci" / "utils" / "diffusion"
# Any coverage-map key under this prefix proves the baseline includes
# multimodal_gen cases (see the safety gate above).
DIFFUSION_TEST_PREFIX = "python/sglang/multimodal_gen/test/"
# Standalone files in that config are relative to the server/ test root.
DIFFUSION_TEST_ROOT_REL = DIFFUSION_TEST_PREFIX + "server"
DIFFUSION_CASE_CONFIG = (
    REPO_ROOT / DIFFUSION_TEST_ROOT_REL / "ascend/testcase_configs_npu.py"
)

# diffusion_case_parser reads this at import time to resolve ONE_NPU_CASES /
# TWO_NPU_CASES instead of the GPU case lists.
os.environ["USE_NPU_CONFIGS"] = "true"
sys.path.insert(0, str(DIFFUSION_UTILS_DIR))

from diffusion_case_parser import (  # noqa: E402
    parse_standalone_data,
    parse_testcase_configs,
)

# Trailing "[case_id]" of a parametrized pytest node id.
_CASE_ID_RE = re.compile(r"\[([^\[\]]+)\]$")


def normalize_rel(path: str) -> str:
    """Normalize a pytest path entry to a repo-relative posix file path.

    Strips an optional ::case suffix and the leading ./, converts absolute
    paths (any runner topology) to repo-relative.
    """
    p = path.strip().replace("\\", "/").removeprefix("./")
    p = p.split("::", 1)[0]
    if os.path.isabs(p):
        p = os.path.relpath(p, REPO_ROOT).replace(os.sep, "/")
    return p


# The only changes that force a full run. They are exactly the non-test paths
# that trigger this workflow's paths filter and shape its environment or its
# selection logic, so their effect cannot be judged from the coverage baseline
# (and a selector change must not be validated by the selector's own output).
_FULL_RUN_PATHS = {
    # Temporarily excluded while validating the new sparse-KV tests in PR 61175.
    # ".github/workflows/pr-test-npu.yml",
    "python/pyproject_npu.toml",
    "scripts/ci/npu/npu_ci_install_dependency.sh",
}


def needs_full_run(path: str) -> bool:
    """True when this changed path must not be judged by the recommendation."""
    return path.strip().replace("\\", "/").removeprefix("./") in _FULL_RUN_PATHS


def collect_npu_suite_pools(
    suites: set, always_full_suites: set = frozenset()
) -> tuple:
    """Enumerate registered NPU tests with one registry parse.

    Returns ``(pools, full_pool)``.

    ``pools`` is ``{(suite, nightly): set(repo-relative file)}`` for the
    bucketed suites. Parsing the registry once here (instead of one
    ``list_tests.py`` subprocess per suite per block) is what lets the key-path
    and extra blocks be bucketed in a single invocation.

    ``full_pool`` maps each per-commit file of an ``--always-full-suites``
    suite to the suite(s) owning it. Those suites run in full outside the
    bucketing (e.g. the extra-a CPU job), so their files are reported separately
    instead of as "not run by this workflow". Only per-commit registrations are
    collected: the jobs invoke ``run_suite.py`` without ``--nightly``.
    """
    sys.path.insert(0, str(REPO_ROOT / "python" / "sglang" / "test" / "ci"))
    from ci_register import HWBackend, collect_tests  # noqa: E402

    files = [
        f
        for f in glob.glob(
            str(REPO_ROOT / "test" / "registered" / "**" / "*.py"), recursive=True
        )
        # conftest.py / __init__.py are pytest+package structure, never
        # registered tests.
        if os.path.basename(f) not in ("conftest.py", "__init__.py")
    ]
    pools = {(suite, nightly): set() for suite in suites for nightly in (False, True)}
    full_pool = {}
    for test in collect_tests(files):
        if test.backend != HWBackend.NPU or test.disabled is not None:
            continue
        suite = test.effective_suite
        if suite in suites:
            pools[(suite, test.nightly)].add(normalize_rel(test.filename))
        elif suite in always_full_suites and not test.nightly:
            full_pool.setdefault(normalize_rel(test.filename), set()).add(suite)
    return pools, full_pool


@dataclass
class DiffusionPool:
    """Recommendation pool of one diffusion suite."""

    cases_by_file: dict  # repo-relative test file -> [case_id, ...]
    standalone_files: list  # repo-relative standalone test files

    @property
    def size(self) -> int:
        return sum(len(ids) for ids in self.cases_by_file.values()) + len(
            self.standalone_files
        )

    @property
    def case_ids(self) -> list:
        return [cid for ids in self.cases_by_file.values() for cid in ids]

    def files(self) -> set:
        return set(self.cases_by_file) | set(self.standalone_files)


def _diffusion_rel(file_rel: str) -> str:
    """Resolve a config-relative test file to a repo-relative posix path."""
    return posixpath.normpath(
        posixpath.join(DIFFUSION_TEST_ROOT_REL, file_rel.replace("\\", "/"))
    )


def _parse_parametrized_groups(case_config: Path) -> dict:
    """Parse PARAMETRIZED_CASE_GROUPS into suite -> [(file, case list var)].

    diffusion_case_parser reports case ids and standalone files but not which
    file a case lives in, which is needed to expand file-level
    recommendations. The mapping dict is parsed here with AST only, so this
    stays import-free of torch.
    """
    tree = ast.parse(case_config.read_text(encoding="utf-8"), filename=str(case_config))
    groups = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if "PARAMETRIZED_CASE_GROUPS" not in targets or not isinstance(
            node.value, ast.Dict
        ):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                continue
            if not isinstance(value, ast.List):
                continue
            entries = []
            for elt in value.elts:
                if not isinstance(elt, ast.Tuple) or len(elt.elts) != 2:
                    continue
                file_node, cases_node = elt.elts
                if isinstance(file_node, ast.Constant) and isinstance(
                    cases_node, ast.Name
                ):
                    entries.append((file_node.value, cases_node.id))
            groups[key.value] = entries
    return groups


def collect_diffusion_pools() -> dict:
    """Enumerate the NPU diffusion suites and their recommendation pools."""
    case_lists = parse_testcase_configs(DIFFUSION_CASE_CONFIG)
    standalone_files, _ = parse_standalone_data(DIFFUSION_CASE_CONFIG)
    parametrized_groups = _parse_parametrized_groups(DIFFUSION_CASE_CONFIG)
    # A suite may have only standalone files, so enumerate the union instead
    # of the parametrized groups alone (a missing pool means "run full").
    pools = {}
    for suite in sorted(set(parametrized_groups) | set(standalone_files)):
        cases_by_file = {}
        for file_rel, list_name in parametrized_groups.get(suite, []):
            rel = _diffusion_rel(file_rel)
            case_ids = cases_by_file.setdefault(rel, [])
            for case_id in case_lists.get(list_name, []):
                if case_id not in case_ids:
                    case_ids.append(case_id)
        pools[suite] = DiffusionPool(
            cases_by_file=cases_by_file,
            standalone_files=[
                _diffusion_rel(f) for f in standalone_files.get(suite, [])
            ],
        )
    _warn_standalone_token_collisions(pools)
    return pools


def _warn_standalone_token_collisions(pools: dict) -> None:
    """Warn when a standalone -k token is not unique inside the diffusion run.

    Standalone files are selected by pytest module-name keyword, so two files
    sharing a stem (or a stem that is a substring of a case id) would make one
    token select more than intended. Over-running is harmless, hence a warning
    instead of an error.
    """
    stems = {}
    case_ids = set()
    for suite, pool in pools.items():
        case_ids.update(pool.case_ids)
        for rel in pool.standalone_files:
            stems.setdefault(Path(rel).stem, []).append(f"{suite}:{rel}")
    for stem, owners in sorted(stems.items()):
        if len(owners) > 1:
            print(
                f"::warning::Standalone -k token {stem!r} covers multiple files: "
                f"{', '.join(owners)}"
            )
        hits = sorted(case_id for case_id in case_ids if stem in case_id)
        if hits:
            print(
                f"::warning::Standalone -k token {stem!r} also matches case "
                f"id(s): {', '.join(hits)}"
            )


def match_diffusion_pool(pool: DiffusionPool, raw_entries: list) -> tuple:
    """Match recommended entries against one diffusion pool.

    A file-level entry (a changed test file, or a whole-file coverage target)
    selects every case of that file; a case-level entry selects just that
    case. Standalone files are selected as whole files.
    """
    selected_cases = []
    selected_standalones = []
    for entry in raw_entries:
        rel = normalize_rel(entry)
        _, _, node = entry.strip().replace("\\", "/").partition("::")
        if rel in pool.standalone_files:
            if rel not in selected_standalones:
                selected_standalones.append(rel)
            continue
        case_ids = pool.cases_by_file.get(rel)
        if case_ids is None:
            continue
        match = _CASE_ID_RE.search(node)
        if match:
            if match.group(1) in case_ids and match.group(1) not in selected_cases:
                selected_cases.append(match.group(1))
        else:
            for case_id in case_ids:
                if case_id not in selected_cases:
                    selected_cases.append(case_id)
    return selected_cases, selected_standalones


def diffusion_tokens(selected_cases: list, selected_standalones: list) -> list:
    """Render a diffusion bucket as pytest -k tokens.

    Bracket the case id so ``[x]`` cannot match ``[x_v2]``. Standalone files
    are matched by module-name keyword (the runner applies -k to pytest, whose
    keywords include the module name).
    """
    tokens = [f"[{case_id}]" for case_id in selected_cases]
    tokens.extend(Path(rel).stem for rel in selected_standalones)
    return tokens


def load_multimodal_map_keys(case_map: Path):
    """Return the coverage baseline's multimodal_gen keys, or None.

    None means "the baseline cannot be trusted for multimodal" (missing,
    unreadable, or built before multimodal collection existed); callers then
    run the diffusion suites in full.
    """
    if not case_map.is_file():
        print(f"::warning::Test case map not found: {case_map}")
        return None
    try:
        with open(case_map, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"::warning::Cannot read test case map {case_map}: {exc}")
        return None
    if not isinstance(data, dict):
        print(f"::warning::Unexpected test case map format: {case_map}")
        return None
    keys = {key for key in data if key.startswith(DIFFUSION_TEST_PREFIX)}
    if not keys:
        print(
            "::warning::Test case map has no multimodal_gen entries; the diffusion "
            "suites must run in full. Rebuild the coverage baseline."
        )
        return None
    return keys


def missing_from_baseline(pool: DiffusionPool, map_keys: set) -> list:
    """Pool entries that the coverage baseline never collected.

    A case or standalone file added after the last coverage run has no map
    key, so no PR diff can ever recommend it. Such a suite must run in full
    until the baseline is rebuilt.
    """
    covered_cases = set()
    for key in map_keys:
        match = _CASE_ID_RE.search(key)
        if match:
            covered_cases.add(match.group(1))
    missing = [cid for cid in pool.case_ids if cid not in covered_cases]
    missing.extend(f for f in pool.standalone_files if f not in map_keys)
    return missing


def write_github_summary(
    target_files: list,
    raw_entries: list,
    recommended: set,
    blocks: list,
    baseline_gaps: dict,
    precision_mode: bool,
    skip_all_suites: bool = False,
    decision: str = "",
    decision_reason: str = "",
    full_run_paths: list | None = None,
    unknown_recommended: list | None = None,
    changed_tests: list | None = None,
    always_full_tests: list | None = None,
) -> None:
    """Append one markdown section covering both blocks to every target file:

    $GITHUB_STEP_SUMMARY and/or a plain report file. A single table (with a
    Block column) and single details blocks avoid duplicating the recommendation
    per block.

    ``always_full_tests`` is ``[(file, [suite, ...])]`` for recommended or
    changed files owned by a suite this workflow runs in full outside the
    bucketing; they are reported separately from the files no suite runs at all.
    """
    full_run_paths = full_run_paths or []
    unknown_recommended = unknown_recommended or []
    changed_tests = changed_tests or []
    always_full_tests = always_full_tests or []
    lines = []
    if decision:
        lines.append(f"**Decision**: `{decision}` — {decision_reason}")
        lines.append("")
    if precision_mode:
        lines.append(
            "Precision mode **on** — each block runs only its recommended subset."
        )
    elif skip_all_suites:
        still_running = []
        if always_full_tests:
            still_running.append("non-bucketed")
        if any(block["force_full"] for block in blocks):
            still_running.append("safety-gated diffusion")
        if still_running:
            lines.append(
                "**All bucketed suites skipped**: no test is recommended; the "
                f"{' and '.join(still_running)} suites run in full."
            )
        else:
            lines.append("**All suites skipped**: the changes recommend no test.")
    else:
        lines.append("Precision mode **off** — both blocks run in full.")
    lines.append("")
    lines.append(
        "Gating: key path runs with `run-ci`; extra needs "
        "`run-ci` + `run-ci-npu-extra`."
    )
    if full_run_paths:
        lines.append("")
        lines.append(
            "**Full run forced — pipeline configuration changed** "
            "(not judgeable from coverage):"
        )
        lines.append("")
        lines.extend(f"- `{p}`" for p in full_run_paths)
    lines.append("")
    lines.append(
        f"Recommended **{len(raw_entries)}** test cases "
        f"({len(recommended)} unique files); "
        f"not run by this workflow: {len(unknown_recommended)}."
    )
    if always_full_tests:
        lines.append("")
        lines.append(
            "Files run in full by a non-bucketed suite (recommended or "
            f"changed): **{len(always_full_tests)}**."
        )
    if changed_tests:
        lines.append("")
        lines.append(
            f"Changed test files added to their block's bucket: **{len(changed_tests)}**."
        )
    lines.append("")
    lines.append("| Suite | Block | Registered | Bucketed | Action |")
    lines.append("|---|---|---|---|---|")
    for block in blocks:
        name = block["name"]
        for suite, files in block["buckets"].items():
            pool = block["pool_sizes"][suite]
            if suite in block["force_full"]:
                action = "run full suite (safety gate)"
            elif not precision_mode and not skip_all_suites:
                action = "run full suite"
            elif not files and not pool:
                action = "skipped (suite registers no test)"
            elif not files:
                action = "skipped (no recommended test)"
            else:
                action = "run subset"
            bucketed = len(files) if precision_mode else "—"
            lines.append(f"| {suite} | {name} | {pool} | {bucketed} | {action} |")
    if baseline_gaps:
        lines.append("")
        lines.append("**Full suite forced — baseline gaps**")
        lines.append("")
        for suite, missing in baseline_gaps.items():
            listed = ", ".join(f"`{item}`" for item in missing)
            lines.append(f"- `{suite}`: {listed}")
    if raw_entries:
        lines.append("")
        lines.append(
            f"<details><summary>Recommended test cases ({len(raw_entries)})</summary>"
        )
        lines.append("")
        lines.append("```")
        lines.extend(raw_entries)
        lines.append("```")
        lines.append("</details>")
    if changed_tests:
        lines.append("")
        lines.append(
            f"<details><summary>Changed test files ({len(changed_tests)})</summary>"
        )
        lines.append("")
        lines.append("```")
        lines.extend(changed_tests)
        lines.append("```")
        lines.append("</details>")
    if always_full_tests:
        lines.append("")
        lines.append(
            f"<details><summary>Run in full by a non-bucketed suite "
            f"({len(always_full_tests)})</summary>"
        )
        lines.append("")
        lines.append("```")
        for rel, suites in always_full_tests:
            lines.append(f"{rel}  [{', '.join(suites)}]")
        lines.append("```")
        lines.append("")
        lines.append(
            "Recommended or changed files registered in a suite this workflow "
            "always runs in full, so the recommendation does not narrow it."
        )
        lines.append("</details>")
    if unknown_recommended:
        lines.append("")
        lines.append(
            f"<details><summary>Not run by this workflow ({len(unknown_recommended)})</summary>"
        )
        lines.append("")
        lines.append("```")
        lines.extend(unknown_recommended)
        lines.append("```")
        lines.append("")
        lines.append(
            "Recommended but not registered in any suite of this workflow "
            "(it may belong to another pipeline or be a deleted file)."
        )
        lines.append("</details>")
    if precision_mode and any(
        files for block in blocks for files in block["buckets"].values()
    ):
        lines.append("")
        lines.append("<details><summary>Bucketed tests per suite</summary>")
        lines.append("")
        for block in blocks:
            nonempty = {
                suite: files for suite, files in block["buckets"].items() if files
            }
            if not nonempty:
                continue
            lines.append(f"**{block['name']}**")
            lines.append("")
            for suite, files in nonempty.items():
                lines.append(f"- `{suite}`: {len(files)} file(s)")
                for f in files:
                    lines.append(f"  - {f}")
            lines.append("")
        lines.append("</details>")
    for target in target_files:
        with open(target, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Summary written to: {target}")


def main():
    parser = argparse.ArgumentParser(
        description="Bucket coverage-recommended tests per CI suite."
    )
    parser.add_argument(
        "--recommended",
        type=str,
        default=str(SCRIPT_DIR / "recommended_pytest_paths.txt"),
        help="recommended_pytest_paths.txt written by lb-actions/precision-test",
    )
    parser.add_argument(
        "--key-path-suites",
        type=str,
        default="",
        help=(
            "Comma-separated subset of --suites whose per-commit "
            "(nightly=False) registrations form the key path. Defaults to all "
            "of --suites. The extra block always uses every --suites entry's "
            "nightly=True registrations."
        ),
    )
    parser.add_argument(
        "--extra-enabled",
        type=str,
        default="false",
        help=(
            "'true' when the extra block is enabled for this run (coverage or "
            "run-ci-npu-extra). Folded into should_run_<suite> so the job gate "
            "is one output: P0 has tests, or the extra block is both enabled "
            "and has tests."
        ),
    )
    parser.add_argument(
        "--suites",
        type=str,
        required=True,
        help="Comma-separated suite names to bucket "
        "(e.g. extra-b-test-1-npu-a3,extra-c-acc-test-2-npu-a3)",
    )
    parser.add_argument(
        "--always-full-suites",
        type=str,
        default="",
        help="Comma-separated suites this workflow runs in full outside the "
        "bucketing (e.g. extra-a-test-npu, the CPU job). A recommended or "
        "changed file registered there is reported as run in full by that "
        "suite instead of 'not run by this workflow'; it creates no bucket and "
        "does not change the decision. Must be disjoint from --suites.",
    )
    parser.add_argument(
        "--diffusion-suites",
        type=str,
        default="",
        help="Comma-separated job:suite pairs for multimodal_gen suites "
        "(e.g. multimodal-gen-test-1-npu-a3:1-npu,multimodal-gen-test-4-npu-a3:2-npu)",
    )
    parser.add_argument(
        "--case-map",
        type=str,
        default="",
        help="test_case_map.json used as the multimodal safety gate",
    )
    parser.add_argument(
        "--precision-mode",
        type=str,
        default="false",
        help="'true' to enable precision mode (run only the recommended tests). "
        "Any other value has the highest priority and forces every suite to "
        "run in full",
    )
    parser.add_argument(
        "--changed-files",
        type=str,
        default="",
        help="pr_changed_files.txt exported by the workflow (gh api). A path listed "
        "in _FULL_RUN_PATHS (pr-test-npu.yml, pyproject_npu.toml, "
        "npu_ci_install_dependency.sh) forces a full run; a missing or empty "
        "file forces it too. Changed test files registered in a block are "
        "always added to that block's bucket, and everything else is decided "
        "by the recommendation",
    )
    parser.add_argument(
        "--github-output",
        type=str,
        default="",
        help="GITHUB_OUTPUT file to write step outputs to (empty = print only)",
    )
    parser.add_argument(
        "--github-summary",
        type=str,
        default="",
        help="GITHUB_STEP_SUMMARY file to append a markdown report to (empty = skip)",
    )
    parser.add_argument(
        "--report-file",
        type=str,
        default="",
        help="Also write the markdown report to this file, e.g. for artifact "
        "upload (empty = skip)",
    )
    args = parser.parse_args()

    # Recommended set: file-level, repo-relative. raw_entries keeps the
    # original case-level lines (with optional ::case suffix) for the summary.
    rec_file = Path(args.recommended)
    recommended = set()
    raw_entries = []
    if rec_file.exists():
        with open(rec_file) as f:
            raw_entries = [
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("ERROR")
            ]
            recommended = {normalize_rel(line) for line in raw_entries}
    else:
        print(f"::warning::Recommended file not found: {rec_file}")
    print(f"Recommended test entries: {len(raw_entries)} ({len(recommended)} files)")

    # Only the pipeline configuration paths force a full run; everything else
    # is decided by the coverage recommendation (or the missing-list fallback).
    changed_files: list[str] = []
    if args.changed_files:
        cf = Path(args.changed_files)
        if cf.exists():
            changed_files = [
                ln.strip() for ln in cf.read_text().splitlines() if ln.strip()
            ]
    full_run_paths = sorted(p for p in changed_files if needs_full_run(p))

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    key_path_suites = [
        s.strip() for s in args.key_path_suites.split(",") if s.strip()
    ] or list(suites)
    unknown_key_path = sorted(set(key_path_suites) - set(suites))
    if unknown_key_path:
        parser.error(
            "--key-path-suites must be a subset of --suites; not in --suites: "
            f"{unknown_key_path}"
        )
    always_full_suites = [
        s.strip() for s in args.always_full_suites.split(",") if s.strip()
    ]
    overlapping_full = sorted(set(always_full_suites) & set(suites))
    if overlapping_full:
        parser.error(
            "--always-full-suites must be disjoint from --suites (a suite is "
            f"either bucketed or always-full): {overlapping_full}"
        )
    diffusion_suites = {}
    for item in args.diffusion_suites.split(","):
        item = item.strip()
        if not item:
            continue
        job, sep, suite = item.partition(":")
        if not sep or not job or not suite:
            parser.error(f"--diffusion-suites entry must be job:suite, got {item!r}")
        diffusion_suites[job] = suite
    pools, always_full_pool = collect_npu_suite_pools(
        set(suites), set(always_full_suites)
    )
    # A typo in --always-full-suites would silently downgrade its files back to
    # "not run by this workflow"; warn like the per-suite empty-pool check does.
    enumerated_full_suites = {
        suite
        for suites_of_file in always_full_pool.values()
        for suite in suites_of_file
    }
    for suite in always_full_suites:
        if suite not in enumerated_full_suites:
            print(
                f"::warning::Always-full suite {suite}: enumerated 0 registered "
                "per-commit test files — check the suite name"
            )
    # A PR that edits a registered test must run it even when the coverage
    # selector does not recommend it (a test-only change, or a newly added test
    # the baseline cannot map yet). Add every changed test file to its block's
    # bucket.
    changed_test_files = {normalize_rel(p) for p in changed_files}

    def bucket_block(block_suites, nightly):
        buckets = {}
        pool_sizes = {}
        kind = "nightly" if nightly else "per-commit"
        for suite in block_suites:
            pool = pools[(suite, nightly)]
            pool_sizes[suite] = len(pool)
            changed_here = pool & changed_test_files
            intersection = sorted((pool & recommended) | changed_here)
            buckets[suite] = intersection
            if not pool:
                print(
                    f"::warning::Suite {suite} ({kind}): enumerated 0 registered "
                    "test files — run_suite.py reads the same registry, so this "
                    "block skips the suite instead of running an empty job"
                )
            print(
                f"Suite {suite} ({kind}): {len(pool)} files, "
                f"{len(intersection)} selected"
                + (f" (+{len(changed_here)} changed)" if changed_here else "")
            )
        return buckets, pool_sizes

    key_buckets, key_pool_sizes = bucket_block(key_path_suites, nightly=False)
    extra_buckets, extra_pool_sizes = bucket_block(suites, nightly=True)

    # Every changed test file that is registered in one of the selected pools.
    changed_in_pools = sorted(
        {f for pool in pools.values() for f in (pool & changed_test_files)}
    )

    # The shared only_tests union is exact only while the two pools of a suite
    # are disjoint. A file registered in both kinds would run in both passes;
    # flag it rather than silently over-running the key path.
    for suite in suites:
        overlap = pools[(suite, False)] & pools[(suite, True)]
        if overlap:
            print(
                f"::warning::Suite {suite}: {len(overlap)} file(s) are "
                "registered in both the per-commit and nightly pools; the "
                "shared only_tests union runs them in both passes"
            )

    # One 0-file pool is a real registry state (that suite registers no test of
    # that kind). EVERY pool of both blocks enumerating 0 files is not: it
    # means test/registered was unreadable or the registry drifted, so no
    # suite may be skipped.
    enumeration_empty = bool(suites) and not any(pools.values())
    if enumeration_empty:
        print(
            "::warning::No suite enumerated any registered test file; the "
            "enumeration cannot be trusted, so every suite runs in full"
        )

    # Suites that must run in full even when precision mode is on (safety-gate
    # failures, unreadable configs). A forced suite also opts out of the
    # skip-all rule: an incomplete baseline cannot prove it is unaffected.
    # Only the extra block can be forced (diffusion safety gate).
    force_full_extra = set()
    # job -> tests absent from the coverage baseline (reported in the summary).
    baseline_gaps = {}
    all_pool = set().union(*pools.values()) if pools else set()

    if diffusion_suites:
        map_keys = (
            load_multimodal_map_keys(Path(args.case_map)) if args.case_map else None
        )
        if map_keys is None:
            force_full_extra |= set(diffusion_suites)
        try:
            diffusion_pools = collect_diffusion_pools()
        except Exception as exc:
            print(f"::warning::Cannot enumerate diffusion suites: {exc!r}")
            diffusion_pools = {}
            force_full_extra |= set(diffusion_suites)
        for job, suite in diffusion_suites.items():
            pool = diffusion_pools.get(suite)
            if pool is None:
                print(
                    f"::warning::Diffusion suite {suite} ({job}) not found in "
                    f"{DIFFUSION_CASE_CONFIG.name}"
                )
                extra_buckets[job] = []
                extra_pool_sizes[job] = 0
                force_full_extra.add(job)
                continue
            extra_pool_sizes[job] = pool.size
            all_pool |= pool.files()
            if map_keys is None:
                extra_buckets[job] = []
                print(
                    f"Suite {job} (diffusion {suite}): {pool.size} cases, "
                    "forced full suite by the safety gate"
                )
                continue
            missing = missing_from_baseline(pool, map_keys)
            if missing:
                extra_buckets[job] = []
                force_full_extra.add(job)
                baseline_gaps[job] = missing
                print(
                    f"::warning::Diffusion suite {suite} ({job}): {len(missing)} "
                    f"test(s) missing from the coverage baseline "
                    f"({', '.join(missing)}); running the full suite. "
                    "Rebuild the baseline to restore precision."
                )
                continue
            selected_cases, selected_standalones = match_diffusion_pool(
                pool, raw_entries
            )
            tokens = diffusion_tokens(selected_cases, selected_standalones)
            extra_buckets[job] = tokens
            print(
                f"Suite {job} (diffusion {suite}): {pool.size} cases, "
                f"{len(tokens)} recommended"
            )

    precision_switch = args.precision_mode == "true"
    if not precision_switch:
        # Highest priority: the switch is the operator's override, so it must
        # win over every automatic decision below.
        decision = "full"
        decision_reason = "precision mode disabled (--precision-mode is not 'true')"
    elif not changed_files:
        # The workflow writes this file only after the precision selector
        # succeeded; missing/empty means selection failed, so there is no
        # evidence to narrow anything down.
        decision = "full"
        decision_reason = (
            "changed-file list unavailable (precision selector did not run)"
        )
    elif enumeration_empty:
        decision = "full"
        decision_reason = "no suite enumerated any registered test file"
    elif full_run_paths:
        decision = "full"
        decision_reason = "pipeline configuration changed: " + ", ".join(full_run_paths)
    elif not raw_entries and not changed_in_pools:
        decision = "skip_all"
        decision_reason = "no test recommended"
    elif not raw_entries:
        decision = "precision"
        decision_reason = f"{len(changed_in_pools)} changed test file(s)"
    else:
        decision = "precision"
        decision_reason = f"{len(raw_entries)} recommended test(s)"
    skip_all_suites = decision == "skip_all"
    print(
        f"Decision: {decision} ({decision_reason}); "
        f"{len(changed_files)} changed path(s), "
        f"{len(changed_in_pools)} changed test(s), "
        f"{len(full_run_paths)} full-run path(s)"
    )

    total_count = sum(len(b) for b in key_buckets.values()) + sum(
        len(b) for b in extra_buckets.values()
    )
    # Recommended or changed files registered in a suite this workflow runs in
    # full outside the bucketing (extra-a): they do run, just not through a
    # bucket. Files already in a bucketed pool are left to the bucket report so
    # the same file is never listed twice.
    always_full_tests = [
        (rel, sorted(always_full_pool[rel]))
        for rel in sorted(
            ((recommended | changed_test_files) & set(always_full_pool)) - all_pool
        )
    ]
    if always_full_tests:
        print(
            "::notice::Test(s) run in full by a non-bucketed suite "
            f"({', '.join(always_full_suites)}): "
            + ", ".join(rel for rel, _ in always_full_tests)
        )
    # Recommendations no suite here contains: CPU / nightly tests run by other
    # pipelines, or a deleted file. None of them can be run by this workflow,
    # and a full run would not run them either, so this is reported but never
    # escalates to a full run.
    unknown_recommended = sorted(recommended - all_pool - set(always_full_pool))
    if unknown_recommended:
        print(
            "::notice::Recommended test(s) not run by any suite in this "
            f"workflow: {', '.join(unknown_recommended)}"
        )

    if skip_all_suites and not force_full_extra:
        if always_full_tests:
            print(
                "::notice::No test recommended — skipping all bucketed suites; "
                f"{len(always_full_tests)} file(s) run in full by a "
                "non-bucketed suite."
            )
        else:
            print("::notice::No test recommended — skipping all suites.")
    precision_mode = decision == "precision"
    print(
        f"total_count={total_count} decision={decision} precision_mode={precision_mode}"
    )

    # Outputs first, summary last: a summary failure must never cost the
    # downstream jobs their bucket outputs (they'd fall back to full suites).
    def should_run_bool(files, suite, force_full):
        return not (
            not files
            and suite not in force_full
            and (skip_all_suites or precision_mode)
        )

    extra_enabled = args.extra_enabled == "true"

    if args.github_output:
        with open(args.github_output, "a") as out:
            # Registered suites: one union file list shared by both passes. The
            # per-commit and nightly pools are disjoint, so run_suite.py's
            # --nightly filter makes each pass run only its own recommended
            # subset. should_run_<suite> folds the extra gate in, so the caller
            # gates the job on one output: run when the key path has tests, or
            # when the extra block is enabled and has tests.
            for suite in suites:
                key = suite.replace("-", "_")
                combined = sorted(
                    set(key_buckets.get(suite, [])) | set(extra_buckets.get(suite, []))
                )
                out.write(f"only_tests_{key}<<EOF\n")
                for line in combined if precision_mode else []:
                    out.write(line + "\n")
                out.write("EOF\n")
                base_run = should_run_bool(key_buckets.get(suite, []), suite, set())
                extra_run = should_run_bool(extra_buckets.get(suite, []), suite, set())
                run_job = base_run or (extra_enabled and extra_run)
                out.write(f"should_run_{key}={'true' if run_job else 'false'}\n")
            # Diffusion jobs are extra-only and keep their own -k token list and
            # gate (the multimodal safety gate can force a full run in precision
            # mode, which the union-list logic cannot express).
            for job, files in extra_buckets.items():
                if job in suites:
                    continue
                key = job.replace("-", "_")
                out.write(f"extra_only_tests_{key}<<EOF\n")
                for line in files if precision_mode else []:
                    out.write(line + "\n")
                out.write("EOF\n")
                run_extra = should_run_bool(files, job, force_full_extra)
                out.write(
                    f"extra_should_run_{key}={'true' if run_extra else 'false'}\n"
                )

    targets = [p for p in (args.github_summary, args.report_file) if p]
    if targets:
        write_github_summary(
            targets,
            raw_entries,
            recommended,
            [
                {
                    "name": "key path",
                    "buckets": key_buckets,
                    "pool_sizes": key_pool_sizes,
                    "force_full": set(),
                },
                {
                    "name": "extra",
                    "buckets": extra_buckets,
                    "pool_sizes": extra_pool_sizes,
                    "force_full": force_full_extra,
                },
            ],
            baseline_gaps,
            precision_mode,
            skip_all_suites,
            decision=decision,
            decision_reason=decision_reason,
            full_run_paths=full_run_paths,
            unknown_recommended=unknown_recommended,
            changed_tests=changed_in_pools,
            always_full_tests=always_full_tests,
        )


if __name__ == "__main__":
    main()
