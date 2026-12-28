"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");

const { cancelPrTestOnLintFail } = require("./cancel-pr-test-on-lint-fail.cjs");
const { watchAndCancelOnTestFailure } = require("./cancel-pr-test-watchdog.cjs");

const WORKSPACE = path.join(__dirname, "..", "..");

function makeCore() {
  const infos = [];
  const warnings = [];
  const failures = [];
  return {
    infos, warnings, failures,
    core: { info: (m) => infos.push(m), warning: (m) => warnings.push(m), setFailed: (m) => failures.push(m) },
  };
}

const job = (name, status, conclusion = null, steps = []) => ({ name, status, conclusion, steps });
const failedJob = (name, stepName = "Run test") =>
  job(name, "completed", "failure", [typeof stepName === "string" ? { name: stepName, conclusion: "failure" } : stepName]);
const queuedJob = (name) => job(name, "queued");
const runningJob = (name) => job(name, "in_progress");
const doneJob = (name, conclusion = "success") => job(name, "completed", conclusion);

const WATCHDOG = runningJob("cancel-watchdog");
const BASE_B_FAIL = failedJob("base-b-test-1-gpu-small / base-b-test-1-gpu-small (0)");
const H100_QUEUED = queuedJob("base-b-test-1-gpu-large / base-b-test-1-gpu-large (0)");
const FINISH_DONE = doneJob("pr-test-finish", "failure");

// ============================================================================
// cancel-pr-test-on-lint-fail.cjs
// ============================================================================

async function runLintCancel({
  wr = {},
  lintRuns = [{ id: 100, status: "completed", conclusion: "failure", head_branch: "feat", head_repository: { id: 9 } }],
  prTestRuns = [{ id: 200, status: "queued", head_branch: "feat", head_repository: { id: 9 } }],
  cancelError = null,
} = {}) {
  const cancelled = [];
  const { core, infos, warnings, failures } = makeCore();
  const github = {
    rest: {
      actions: {
        listWorkflowRuns: async (params) => {
          if (params.workflow_id === "lint.yml") {
            assert.equal(params.event, "pull_request");
            return { data: { workflow_runs: lintRuns } };
          }
          if (params.workflow_id === "pr-test.yml") {
            assert.equal(params.event, "pull_request_target");
            return { data: { workflow_runs: prTestRuns } };
          }
          throw new Error(`unexpected workflow_id: ${params.workflow_id}`);
        },
        cancelWorkflowRun: async (params) => {
          if (cancelError) throw cancelError;
          cancelled.push(params.run_id);
        },
      },
    },
  };
  const context = {
    eventName: "workflow_run",
    repo: { owner: "sgl-project", repo: "sglang" },
    payload: {
      workflow_run: {
        id: 100, event: "pull_request", conclusion: "failure",
        head_sha: "deadbeef1234", head_branch: "feat", head_repository: { id: 9 }, ...wr,
      },
    },
  };
  const result = await cancelPrTestOnLintFail({ github, context, core });
  return { result, cancelled, infos, warnings, failures };
}

test("lint failure cancels queued and in_progress pr-test.yml runs for the exact PR head", async () => {
  const { result, cancelled } = await runLintCancel({
    prTestRuns: [
      { id: 201, status: "queued", head_branch: "feat", head_repository: { id: 9 } },
      { id: 202, status: "in_progress", head_branch: "feat", head_repository: { id: 9 } },
      { id: 203, status: "completed", head_branch: "feat", head_repository: { id: 9 } },
      { id: 204, status: "queued", head_branch: "feat", head_repository: { id: 77 } },
      { id: 205, status: "queued", head_branch: "other", head_repository: { id: 9 } },
    ],
  });
  assert.deepEqual(cancelled, [201, 202]);
  assert.deepEqual(result.cancelledRunIds, [201, 202]);
});

test("lint cancel skips push events, non-failures, newer Lint runs, and 409 races", async () => {
  assert.deepEqual((await runLintCancel({ wr: { event: "push" } })).cancelled, []);
  assert.deepEqual((await runLintCancel({ wr: { conclusion: "success" } })).cancelled, []);
  for (const latest of [
    { id: 101, status: "in_progress", conclusion: null, head_branch: "feat", head_repository: { id: 9 } },
    { id: 102, status: "completed", conclusion: "success", head_branch: "feat", head_repository: { id: 9 } },
  ]) {
    const old = { id: 100, status: "completed", conclusion: "failure", head_branch: "feat", head_repository: { id: 9 } };
    assert.deepEqual((await runLintCancel({ lintRuns: [latest, old] })).cancelled, []);
  }
  const err409 = Object.assign(new Error("already completed"), { status: 409 });
  assert.deepEqual((await runLintCancel({ cancelError: err409 })).cancelled, []);
});

// ============================================================================
// cancel-pr-test-watchdog.cjs
// ============================================================================

async function runWatchdog({
  eventName = "pull_request_target",
  labels = [],
  lintRuns = [{ id: 10, status: "completed", conclusion: "success", head_branch: "feat", head_repository: { id: 9 } }],
  lintRunSequence = null,
  snapshots = null,
  jobs = [BASE_B_FAIL, H100_QUEUED, WATCHDOG],
  responses = null,
  cancelError = null,
  maxWaitMinutes = 2,
  pollIntervalSeconds = 30,
  maxIdlePolls = 2,
} = {}) {
  const cancelled = [];
  const pageSizes = [];
  const etagsSent = [];
  let pollIndex = 0;
  let lintReads = 0;
  let nowMs = 0;
  let labelReads = 0;
  const { core, infos, warnings, failures } = makeCore();
  const effectiveSnapshots = snapshots || [jobs];

  const github = {
    rest: {
      pulls: { get: async () => { labelReads++; return { data: { labels: labels.map((name) => ({ name })) } }; } },
      actions: {
        listWorkflowRuns: async (params) => {
          assert.equal(params.workflow_id, "lint.yml");
          const current = lintRunSequence ? lintRunSequence[Math.min(lintReads++, lintRunSequence.length - 1)] : lintRuns;
          return { data: { workflow_runs: current } };
        },
        cancelWorkflowRun: async (params) => {
          if (cancelError) throw cancelError;
          cancelled.push(params.run_id);
        },
      },
    },
    request: async (route, params) => {
      assert.equal(route, "GET /repos/{owner}/{repo}/actions/runs/{run_id}/jobs");
      assert.equal(params.filter, "latest");
      pageSizes.push(params.per_page);
      etagsSent.push(params.headers?.["if-none-match"] || "");
      if (responses && responses.length > 0) {
        const next = responses.shift();
        if (next instanceof Error || next?.throwError) throw next.throwError || next;
        return next;
      }
      const snapshot = effectiveSnapshots[Math.min(pollIndex++, effectiveSnapshots.length - 1)];
      return { headers: { etag: `"etag-${pollIndex}"` }, data: { jobs: snapshot, total_count: snapshot.length } };
    },
  };
  const context = {
    eventName,
    repo: { owner: "sgl-project", repo: "sglang" },
    runId: 999,
    payload: { pull_request: { number: 42, head: { sha: "deadbeef1234", ref: "feat", repo: { id: 9 } } } },
  };
  const result = await watchAndCancelOnTestFailure({
    github, context, core,
    options: { pollIntervalSeconds, maxWaitMinutes, maxIdlePolls, now: () => nowMs, sleep: async (ms) => { nowMs += ms; } },
  });
  return { result, cancelled, pageSizes, etagsSent, labelReads, infos, warnings, failures };
}

test("watchdog cancels on test-step failures across base-b and base-c", async () => {
  for (const jobs of [
    [BASE_B_FAIL, H100_QUEUED, WATCHDOG],
    [failedJob("base-c-test-4-gpu-h100 / base-c-test-4-gpu-h100 (0)"), queuedJob("base-c-test-8-gpu-b300 / base-c-test-8-gpu-b300 (0)"), WATCHDOG],
  ]) {
    const { result, cancelled, failures } = await runWatchdog({ jobs });
    assert.equal(result.cancelled, true);
    assert.deepEqual(cancelled, [999]);
    assert.deepEqual(failures, []);
  }
});

test("watchdog does not cancel on setup/infra or mid-test disconnect failures", async () => {
  for (const step of [
    "Install dependencies",
    "Run ./.ci-prefetch/.github/actions/check-maintenance",
    { name: "Run test", status: "in_progress", conclusion: null },
  ]) {
    const bad = failedJob("base-b-test-1-gpu-small / base-b-test-1-gpu-small (2)", step);
    const { result, cancelled, labelReads } = await runWatchdog({
      snapshots: [[bad, runningJob("base-b-test-1-gpu-large / base-b-test-1-gpu-large (0)"), WATCHDOG], [bad, FINISH_DONE, WATCHDOG]],
    });
    assert.equal(result.cancelled, false);
    assert.equal(result.reason, "run-finished");
    assert.deepEqual(cancelled, []);
    assert.equal(labelReads, 0);
  }
});

test("watchdog polls with ETag 304 and paginates (>100 jobs) without stale ETags", async () => {
  const err304 = Object.assign(new Error("Not Modified"), { status: 304 });
  const running = [runningJob("base-b-test-1-gpu-small / base-b-test-1-gpu-small (0)"), H100_QUEUED, WATCHDOG];
  const r1 = await runWatchdog({
    responses: [
      { headers: { etag: '"e1"' }, data: { jobs: running, total_count: running.length } },
      { throwError: err304 },
      { headers: { etag: '"e2"' }, data: { jobs: [BASE_B_FAIL, H100_QUEUED, WATCHDOG], total_count: 3 } },
    ],
  });
  assert.equal(r1.result.cancelled, true);
  assert.deepEqual(r1.etagsSent, ["", '"e1"', '"e1"']);

  const page1 = Array.from({ length: 100 }, (_, i) => runningJob(`base-b-test-1-gpu-small (${i})`));
  const page2 = [failedJob("base-c-test-4-gpu-h100 / base-c-test-4-gpu-h100 (0)"), WATCHDOG];
  const r2 = await runWatchdog({
    responses: [
      { headers: { etag: '"p1"' }, data: { jobs: page1, total_count: 102 } },
      { headers: {}, data: { jobs: page2, total_count: 102 } },
    ],
  });
  assert.equal(r2.result.cancelled, true);
  assert.deepEqual(r2.etagsSent, ["", ""]);
});

test("watchdog honors bypass labels for sibling tests but still cancels on lint (including in-progress lint)", async () => {
  for (const label of ["bypass-fail-fast", "highest-priority"]) {
    const { result, cancelled } = await runWatchdog({
      labels: [label],
      snapshots: [[BASE_B_FAIL, H100_QUEUED, WATCHDOG], [runningJob("pr-test-finish"), WATCHDOG]],
    });
    assert.equal(result.cancelled, false);
    assert.equal(result.reason, "run-finished");
    assert.deepEqual(cancelled, []);
  }

  const err304 = Object.assign(new Error("Not Modified"), { status: 304 });
  const active = [H100_QUEUED, WATCHDOG];
  const lintLate = await runWatchdog({
    labels: ["bypass-fail-fast"],
    lintRunSequence: [
      [{ id: 10, status: "in_progress", conclusion: null, head_branch: "feat", head_repository: { id: 9 } }],
      [{ id: 10, status: "completed", conclusion: "failure", head_branch: "feat", head_repository: { id: 9 } }],
    ],
    responses: [
      { headers: { etag: '"e1"' }, data: { jobs: active, total_count: active.length } },
      { throwError: err304 },
    ],
  });
  assert.equal(lintLate.result.cancelled, true);
  assert.equal(lintLate.result.reason, "lint failed");
  assert.deepEqual(lintLate.cancelled, [999]);
});

test("watchdog stays alive across stage transitions, ignores stale finish on rerun, and exits when idle", async () => {
  const transition = [doneJob("base-a-test-1-gpu-small / base-a-test-1-gpu-small (0)"), runningJob("wait-for-base-a"), WATCHDOG];
  const transRes = await runWatchdog({
    maxWaitMinutes: 5, pollIntervalSeconds: 60, maxIdlePolls: 2,
    snapshots: [transition, transition, transition, [BASE_B_FAIL, H100_QUEUED, WATCHDOG]],
  });
  assert.equal(transRes.result.cancelled, true);

  const staleFinish = await runWatchdog({ jobs: [FINISH_DONE, BASE_B_FAIL, H100_QUEUED, WATCHDOG] });
  assert.equal(staleFinish.result.cancelled, true);

  const idle = await runWatchdog({ jobs: [BASE_B_FAIL, doneJob("wait-for-base-b", "failure"), WATCHDOG] });
  assert.equal(idle.result.cancelled, false);
  assert.equal(idle.result.reason, "no-active-jobs");
});

test("watchdog isolates independent diffusion peers while cancelling on SRT or diffusion-test-cpu failures", async () => {
  const diffH100 = queuedJob("call-multimodal-gen-tests / diffusion-1-gpu-h100 (0)");
  for (const step of ["Run diffusion suite", "Run pre-suite commands", { name: "Run diffusion suite", status: "in_progress", conclusion: null }]) {
    const res = await runWatchdog({
      snapshots: [[
        failedJob("call-multimodal-gen-tests / diffusion-1-gpu-5090 (0)", step),
        failedJob("base-b-test-1-gpu-small / base-b-test-1-gpu-small (0)", "Run ./.ci-prefetch/.github/actions/check-pr-test-health"),
        failedJob("wait-for-base-b", "Run ./.github/actions/wait-for-jobs"),
        diffH100, WATCHDOG,
      ], [FINISH_DONE, WATCHDOG]],
    });
    assert.equal(res.result.cancelled, false);
  }

  for (const root of [BASE_B_FAIL, failedJob("diffusion-test-cpu / diffusion-test-cpu (0)")]) {
    const res = await runWatchdog({
      jobs: [failedJob("call-multimodal-gen-tests / diffusion-1-gpu-5090 (0)", "Run diffusion suite"), root, diffH100, WATCHDOG],
    });
    assert.equal(res.result.cancelled, true);
  }
});

test("watchdog handles non-PR events, standalone wait failures, 502 retry, and 409/500 cancel responses", async () => {
  for (const eventName of ["schedule", "workflow_dispatch", "workflow_call"]) {
    assert.equal((await runWatchdog({ eventName })).result.reason, "non-pr-event");
  }

  const waitOnly = await runWatchdog({
    snapshots: [[failedJob("wait-for-base-b", "Run ./.github/actions/wait-for-jobs"), H100_QUEUED, WATCHDOG], [FINISH_DONE, WATCHDOG]],
  });
  assert.equal(waitOnly.result.cancelled, false);

  const retry = await runWatchdog({
    responses: [
      { throwError: Object.assign(new Error("bad gateway"), { status: 502 }) },
      { headers: {}, data: { jobs: [BASE_B_FAIL, H100_QUEUED, WATCHDOG], total_count: 3 } },
    ],
  });
  assert.deepEqual(retry.pageSizes, [100, 30]);
  assert.equal(retry.result.cancelled, true);

  assert.equal((await runWatchdog({ cancelError: Object.assign(new Error("done"), { status: 409 }) })).result.reason, "already-completed");
  const err500 = await runWatchdog({ cancelError: Object.assign(new Error("boom"), { status: 500 }) });
  assert.equal(err500.result.reason, "cancel-error");
  assert.equal(err500.warnings.length, 1);
});

// ============================================================================
// Workflow security & structural invariants
// ============================================================================

test("workflow security and single-watchdog invariants hold", () => {
  const prTest = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/pr-test.yml"), "utf8");
  const checkChanges = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/_pr-test-check-changes.yml"), "utf8");
  const stage = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/_pr-test-stage.yml"), "utf8");
  const diffStage = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/_diffusion-pr-test-stage.yml"), "utf8");
  const diffCaller = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/pr-test-multimodal-gen.yml"), "utf8");
  const lintCancel = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/cancel-pr-test-on-lint-fail.yml"), "utf8");
  const lintWf = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/lint.yml"), "utf8");

  const topPerms = prTest.split("\njobs:\n")[0];
  assert.match(topPerms, /actions:\s*read/);
  assert.doesNotMatch(topPerms, /actions:\s*write/);

  assert.equal((prTest.match(/^\s+actions:\s*write\s*$/gm) || []).length, 1);
  assert.doesNotMatch(prTest, /\n  cancel-on-.+-failure:/);

  const watchdogSection = prTest.split("\n  cancel-watchdog:\n")[1].split("\n  pr-test-finish:\n")[0];
  assert.match(watchdogSection, /needs:\s*\[check-changes,\s*call-gate\]/);
  assert.match(watchdogSection, /ref:\s*\$\{\{\s*github\.sha\s*\}\}/);
  assert.doesNotMatch(watchdogSection, /allow-unsafe-pr-checkout/);
  assert.doesNotMatch(watchdogSection, /pull_request\.head\.sha/);
  assert.match(watchdogSection, /actions:\s*write/);
  assert.doesNotMatch(prTest.split("\n  pr-test-finish:\n")[1], /cancel-watchdog/);

  assert.match(lintWf, /^name: Lint$/m);
  assert.match(lintCancel, /workflows:\s*\["Lint"\]/);
  assert.doesNotMatch(lintCancel, /allow-unsafe-pr-checkout/);
  assert.doesNotMatch(lintCancel, /pull_request\.head\.sha/);

  for (const [label, content] of [["_pr-test-stage.yml", stage], ["_diffusion-pr-test-stage.yml", diffStage]]) {
    const healthIdx = content.indexOf("uses: ./.ci-prefetch/.github/actions/check-pr-test-health");
    const maintIdx = content.indexOf("uses: ./.ci-prefetch/.github/actions/check-maintenance");
    const prefetchIdx = content.indexOf("uses: ./.ci-prefetch/.github/actions/prefetch-hf-models");
    assert.ok(healthIdx > 0 && maintIdx > 0 && prefetchIdx > 0 && healthIdx < prefetchIdx && maintIdx < prefetchIdx, label);
  }

  assert.match(checkChanges, /max_concurrency:\s*\$\{\{\s*steps\.ci-labels\.outputs\.max_concurrency == 'true'/);
  assert.match(prTest, /max_concurrency:\s*\$\{\{\s*needs\.check-changes\.outputs\.max_concurrency == 'true'\s*\}\}/);
  assert.match(diffStage, /max-parallel:\s*\$\{\{\s*inputs\.max_parallel\s*\}\}/);
  assert.match(
    diffCaller,
    /max_parallel:\s*\$\{\{\s*\(inputs\.max_concurrency && fromJson\(needs\.compute-diffusion-partitions\.outputs\.plan-1gpu\)\.partition_count\)/
  );
});
