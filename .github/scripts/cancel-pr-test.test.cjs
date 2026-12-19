"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");

const { cancelPrTestOnLintFail } = require("./cancel-pr-test-on-lint-fail.cjs");
const { cancelOnEarlyFailure } = require("./cancel-pr-test-on-early-failure.cjs");

const WORKSPACE = path.join(__dirname, "..", "..");

function makeCore() {
  const infos = [];
  const warnings = [];
  const failures = [];
  return {
    infos,
    warnings,
    failures,
    core: {
      info: (m) => infos.push(m),
      warning: (m) => warnings.push(m),
      setFailed: (m) => failures.push(m),
    },
  };
}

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
        id: 100,
        event: "pull_request",
        conclusion: "failure",
        head_sha: "deadbeef1234",
        head_branch: "feat",
        head_repository: { id: 9 },
        ...wr,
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
      // Same SHA on a different fork/branch must not be touched.
      { id: 204, status: "queued", head_branch: "feat", head_repository: { id: 77 } },
      { id: 205, status: "queued", head_branch: "other", head_repository: { id: 9 } },
    ],
  });
  assert.deepEqual(cancelled, [201, 202]);
  assert.deepEqual(result.cancelledRunIds, [201, 202]);
});

test("lint cancel skips push events and non-failure conclusions", async () => {
  assert.deepEqual((await runLintCancel({ wr: { event: "push" } })).cancelled, []);
  assert.deepEqual((await runLintCancel({ wr: { conclusion: "success" } })).cancelled, []);
  assert.deepEqual((await runLintCancel({ wr: { conclusion: "cancelled" } })).cancelled, []);
});

test("lint cancel does not cancel when a newer Lint run is in progress or passed", async () => {
  for (const latest of [
    { id: 101, status: "in_progress", conclusion: null, head_branch: "feat", head_repository: { id: 9 } },
    { id: 102, status: "completed", conclusion: "success", head_branch: "feat", head_repository: { id: 9 } },
  ]) {
    const { cancelled } = await runLintCancel({
      lintRuns: [
        latest,
        { id: 100, status: "completed", conclusion: "failure", head_branch: "feat", head_repository: { id: 9 } },
      ],
    });
    assert.deepEqual(cancelled, []);
  }
});

test("lint cancel ignores 409 when a run finishes concurrently", async () => {
  const err409 = Object.assign(new Error("already completed"), { status: 409 });
  const { result, cancelled } = await runLintCancel({ cancelError: err409 });
  assert.deepEqual(cancelled, []);
  assert.deepEqual(result.cancelledRunIds, []);
});

// ============================================================================
// cancel-pr-test-on-early-failure.cjs
// ============================================================================

async function runEarlyCancel({
  eventName = "pull_request_target",
  labels = [],
  lintRuns = [{ id: 10, status: "completed", conclusion: "success", head_branch: "feat", head_repository: { id: 9 } }],
  jobs = [
    {
      name: "base-b-test-1-gpu-small / base-b-test-1-gpu-small (0)",
      status: "completed",
      conclusion: "failure",
      steps: [{ name: "Run test", conclusion: "failure" }],
    },
    {
      name: "base-b-test-1-gpu-large / base-b-test-1-gpu-large (0)",
      status: "queued",
      conclusion: null,
      steps: [],
    },
    { name: "cancel-on-early-failure", status: "in_progress", conclusion: null, steps: [] },
  ],
  jobErrors = [],
  cancelError = null,
} = {}) {
  const cancelled = [];
  const pageSizes = [];
  const { core, infos, warnings, failures } = makeCore();
  const github = {
    rest: {
      pulls: {
        get: async () => ({ data: { labels: labels.map((name) => ({ name })) } }),
      },
      actions: {
        listJobsForWorkflowRun: () => {},
        listWorkflowRuns: async (params) => {
          assert.equal(params.workflow_id, "lint.yml");
          return { data: { workflow_runs: lintRuns } };
        },
        cancelWorkflowRun: async (params) => {
          if (cancelError) throw cancelError;
          cancelled.push(params.run_id);
        },
      },
    },
    paginate: async (endpoint, params) => {
      assert.equal(endpoint, github.rest.actions.listJobsForWorkflowRun);
      assert.equal(params.filter, "latest");
      pageSizes.push(params.per_page);
      if (jobErrors.length) throw jobErrors.shift();
      return jobs;
    },
  };
  const context = {
    eventName,
    repo: { owner: "sgl-project", repo: "sglang" },
    runId: 999,
    payload: {
      pull_request: {
        number: 42,
        head: { sha: "deadbeef1234", ref: "feat", repo: { id: 9 } },
      },
    },
  };
  const result = await cancelOnEarlyFailure({ github, context, core });
  return { result, cancelled, pageSizes, infos, warnings, failures };
}

test("early failure cancels workflow run when H100 jobs are queued", async () => {
  const { result, cancelled, failures } = await runEarlyCancel();
  assert.equal(result.cancelled, true);
  assert.deepEqual(cancelled, [999]);
  assert.deepEqual(failures, []);
});

test("early failure honors bypass-fail-fast and highest-priority labels", async () => {
  for (const label of ["bypass-fail-fast", "highest-priority"]) {
    const { result, cancelled } = await runEarlyCancel({ labels: [label] });
    assert.equal(result.cancelled, false);
    assert.equal(result.reason, "bypass-fail-fast");
    assert.deepEqual(cancelled, []);
  }
});

test("early failure still cancels on failed lint even when bypass-fail-fast is present", async () => {
  const { result, cancelled } = await runEarlyCancel({
    labels: ["bypass-fail-fast"],
    lintRuns: [{ id: 10, status: "completed", conclusion: "failure", head_branch: "feat", head_repository: { id: 9 } }],
    jobs: [
      {
        name: "base-a-test-1-gpu-small / base-a-test-1-gpu-small (0)",
        status: "completed",
        conclusion: "failure",
        steps: [{ name: "Run ./.ci-prefetch/.github/actions/check-pr-test-health", conclusion: "failure" }],
      },
      { name: "base-b-test-1-gpu-large / base-b-test-1-gpu-large (0)", status: "queued", conclusion: null, steps: [] },
      { name: "cancel-on-early-failure", status: "in_progress", conclusion: null, steps: [] },
    ],
  });
  assert.equal(result.cancelled, true);
  assert.equal(result.reason, "lint failed");
  assert.deepEqual(cancelled, [999]);
});

test("early failure skips cancelling when no active non-meta jobs remain", async () => {
  const { result, cancelled } = await runEarlyCancel({
    jobs: [
      {
        name: "base-a-test-1-gpu-small / base-a-test-1-gpu-small (0)",
        status: "completed",
        conclusion: "failure",
        steps: [{ name: "Run test", conclusion: "failure" }],
      },
      { name: "cancel-on-early-failure", status: "in_progress", conclusion: null, steps: [] },
      { name: "pr-test-finish", status: "queued", conclusion: null, steps: [] },
    ],
  });
  assert.equal(result.cancelled, false);
  assert.equal(result.reason, "no-active-jobs");
  assert.deepEqual(cancelled, []);
});

test("early failure does not cancel on a standalone wait-for-jobs API failure with no failed producer", async () => {
  const { result, cancelled } = await runEarlyCancel({
    jobs: [
      {
        name: "wait-for-base-b",
        status: "completed",
        conclusion: "failure",
        steps: [{ name: "Run ./.github/actions/wait-for-jobs", conclusion: "failure" }],
      },
      { name: "base-b-test-1-gpu-large / base-b-test-1-gpu-large (0)", status: "queued", conclusion: null, steps: [] },
      { name: "cancel-on-early-failure", status: "in_progress", conclusion: null, steps: [] },
    ],
  });
  assert.equal(result.cancelled, false);
  assert.equal(result.reason, "no-root-cause-failure");
  assert.deepEqual(cancelled, []);
});

test("early failure skips non-pull_request_target events", async () => {
  for (const eventName of ["schedule", "workflow_dispatch", "workflow_call"]) {
    const { result, cancelled } = await runEarlyCancel({ eventName });
    assert.equal(result.cancelled, false);
    assert.equal(result.reason, "non-pr-event");
    assert.deepEqual(cancelled, []);
  }
});

test("early failure retries jobs listing on 502 with smaller pages and handles 409/500 cleanly", async () => {
  const retry = await runEarlyCancel({ jobErrors: [{ status: 502 }] });
  assert.deepEqual(retry.pageSizes, [100, 30]);
  assert.equal(retry.result.cancelled, true);

  const raced = await runEarlyCancel({ cancelError: Object.assign(new Error("done"), { status: 409 }) });
  assert.equal(raced.result.cancelled, false);
  assert.equal(raced.result.reason, "already-completed");
  assert.deepEqual(raced.failures, []);

  const err = await runEarlyCancel({ cancelError: Object.assign(new Error("boom"), { status: 500 }) });
  assert.equal(err.result.cancelled, false);
  assert.equal(err.result.reason, "cancel-error");
  assert.equal(err.warnings.length, 1);
  assert.deepEqual(err.failures, []);
});

// ============================================================================
// Workflow security & structural invariants
// ============================================================================

test("workflow security and H100 queue-relief invariants hold", () => {
  const prTest = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/pr-test.yml"), "utf8");
  const stage = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/_pr-test-stage.yml"), "utf8");
  const diffStage = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/_diffusion-pr-test-stage.yml"), "utf8");
  const diffCaller = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/pr-test-multimodal-gen.yml"), "utf8");
  const lintCancel = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/cancel-pr-test-on-lint-fail.yml"), "utf8");
  const lintWf = fs.readFileSync(path.join(WORKSPACE, ".github/workflows/lint.yml"), "utf8");

  // Top-level pr-test.yml permissions stay strictly read-only.
  const topPerms = prTest.split("\njobs:\n")[0];
  assert.match(topPerms, /actions:\s*read/);
  assert.doesNotMatch(topPerms, /actions:\s*write/);

  // cancel-on-early-failure checks out only trusted base-branch scripts (never PR head).
  const cancelJob = prTest.split("\n  cancel-on-early-failure:\n")[1].split("\n  pr-test-finish:\n")[0];
  assert.match(cancelJob, /ref:\s*\$\{\{\s*github\.sha\s*\}\}/);
  assert.doesNotMatch(cancelJob, /allow-unsafe-pr-checkout/);
  assert.doesNotMatch(cancelJob, /pull_request\.head\.sha/);
  assert.match(cancelJob, /actions:\s*write/);

  // cancel-pr-test-on-lint-fail.yml matches lint.yml's exact workflow name and never checks out PR code.
  assert.match(lintWf, /^name: Lint$/m);
  assert.match(lintCancel, /workflows:\s*\["Lint"\]/);
  assert.doesNotMatch(lintCancel, /allow-unsafe-pr-checkout/);
  assert.doesNotMatch(lintCancel, /pull_request\.head\.sha/);

  // Both stage workflows run trusted check-pr-test-health and check-maintenance BEFORE HF prefetch.
  for (const [label, content] of [["_pr-test-stage.yml", stage], ["_diffusion-pr-test-stage.yml", diffStage]]) {
    const healthIdx = content.indexOf("uses: ./.ci-prefetch/.github/actions/check-pr-test-health");
    const maintIdx = content.indexOf("uses: ./.ci-prefetch/.github/actions/check-maintenance");
    const prefetchIdx = content.indexOf("uses: ./.ci-prefetch/.github/actions/prefetch-hf-models");
    assert.ok(healthIdx > 0, `${label}: missing trusted check-pr-test-health`);
    assert.ok(maintIdx > 0, `${label}: missing trusted check-maintenance`);
    assert.ok(prefetchIdx > 0, `${label}: missing trusted prefetch-hf-models`);
    assert.ok(healthIdx < prefetchIdx, `${label}: check-pr-test-health must precede HF prefetch`);
    assert.ok(maintIdx < prefetchIdx, `${label}: check-maintenance must precede HF prefetch`);
  }

  // Diffusion 1-GPU H100 stage has max_parallel wired to throttle 4-shard bursts.
  assert.match(diffStage, /max-parallel:\s*\$\{\{\s*inputs\.max_parallel\s*\}\}/);
  assert.match(diffCaller, /max_parallel:\s*\$\{\{\s*\(github\.event_name == 'schedule' && inputs\.test_parallel_dispatch != 'true'\) && 1 \|\| 2\s*\}\}/);
});
