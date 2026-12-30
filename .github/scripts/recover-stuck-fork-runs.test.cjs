"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");

const {
  MARKER,
  recoverStuckForkRuns,
} = require("./recover-stuck-fork-runs.cjs");

const NOW = Date.parse("2026-12-30T06:00:00Z");
const STUCK_STARTED = "2026-12-30T05:15:00Z"; // 45m ago
const FRESH_STARTED = "2026-12-30T05:50:00Z"; // 10m ago

function makeCore() {
  const infos = [];
  const warnings = [];
  return {
    infos,
    warnings,
    core: {
      info: (m) => infos.push(m),
      warning: (m) => warnings.push(m),
    },
  };
}

function makeRun(overrides = {}) {
  return {
    id: 1001,
    name: "Lint",
    path: ".github/workflows/lint.yml",
    status: "queued",
    event: "pull_request",
    run_started_at: STUCK_STARTED,
    head_sha: "abc1234567890",
    head_branch: "fix-branch",
    head_repository: { owner: { login: "contributor" } },
    pull_requests: [],
    html_url: "https://github.com/sgl-project/sglang/actions/runs/1001",
    ...overrides,
  };
}

function makeGithub({
  runs = [],
  jobsByRunId = {},
  prsByHead = {},
  prsByNumber = {},
  existingComments = {},
  rerunError = null,
} = {}) {
  const cancelled = [];
  const reran = [];
  const comments = [];
  const github = {
    rest: {
      actions: {
        listWorkflowRunsForRepo: async ({ page }) => ({
          data: { workflow_runs: page === 1 ? runs : [] },
        }),
        listJobsForWorkflowRun: async ({ run_id }) => ({
          data: { total_count: jobsByRunId[run_id] ?? 0, jobs: [] },
        }),
        cancelWorkflowRun: async ({ run_id }) => {
          cancelled.push(run_id);
        },
        reRunWorkflow: async ({ run_id }) => {
          if (rerunError) throw rerunError;
          reran.push(run_id);
        },
      },
      pulls: {
        list: async ({ head }) => ({
          data: prsByHead[head] || [],
        }),
        get: async ({ pull_number }) => {
          const pr = prsByNumber[pull_number];
          if (!pr) {
            const err = new Error("Not Found");
            err.status = 404;
            throw err;
          }
          return { data: pr };
        },
      },
      issues: {
        listComments: async ({ issue_number }) => ({
          data: existingComments[issue_number] || [],
        }),
        createComment: async ({ issue_number, body }) => {
          comments.push({ issue_number, body });
        },
      },
    },
  };
  return { github, cancelled, reran, comments };
}

const CONTEXT = { repo: { owner: "sgl-project", repo: "sglang" } };

test("cancels and reruns stuck zero-job fork PR runs resolved via head ref", async () => {
  const stuckRun = makeRun({ id: 101 });
  const freshRun = makeRun({ id: 102, run_started_at: FRESH_STARTED });
  const runWithJobs = makeRun({ id: 103 });
  const staleCommitRun = makeRun({ id: 104, head_sha: "oldsha0000000" });
  const closedPrRun = makeRun({
    id: 105,
    pull_requests: [{ number: 99 }],
  });

  const { github, cancelled, reran, comments } = makeGithub({
    runs: [stuckRun, freshRun, runWithJobs, staleCommitRun, closedPrRun],
    jobsByRunId: { 101: 0, 103: 2, 104: 0, 105: 0 },
    prsByHead: {
      "contributor:fix-branch": [
        { number: 42, state: "open", head: { sha: "abc1234567890" } },
      ],
    },
    prsByNumber: {
      99: { number: 99, state: "closed", head: { sha: "abc1234567890" } },
    },
  });

  const { core } = makeCore();
  const res = await recoverStuckForkRuns({
    github,
    context: CONTEXT,
    core,
    nowMs: NOW,
  });

  assert.deepEqual(res.detectedRunIds, [101]);
  assert.deepEqual(res.rerunRunIds, [101]);
  assert.deepEqual(res.unrecoveredRunIds, []);
  assert.deepEqual(cancelled, [101]);
  assert.deepEqual(reran, [101]);
  assert.deepEqual(comments, []);
});

test("posts one deduplicated comment per PR when rerun fails", async () => {
  const runA = makeRun({
    id: 201,
    name: "Lint",
    html_url: "https://github.com/sgl-project/sglang/actions/runs/201",
  });
  const runB = makeRun({
    id: 202,
    name: "PR Test (sglang-processor)",
    html_url: "https://github.com/sgl-project/sglang/actions/runs/202",
  });

  const rerunErr = new Error("Cannot rerun cancelled workflow");
  rerunErr.status = 422;

  const { github, cancelled, reran, comments } = makeGithub({
    runs: [runA, runB],
    prsByHead: {
      "contributor:fix-branch": [
        { number: 77, state: "open", head: { sha: "abc1234567890" } },
      ],
    },
    rerunError: rerunErr,
  });

  const { core } = makeCore();
  const first = await recoverStuckForkRuns({
    github,
    context: CONTEXT,
    core,
    nowMs: NOW,
  });

  assert.deepEqual(cancelled, [201, 202]);
  assert.deepEqual(reran, []);
  assert.deepEqual(first.unrecoveredRunIds, [201, 202]);
  assert.deepEqual(first.commentedPrNumbers, [77]);
  assert.equal(comments.length, 1);
  assert.match(comments[0].body, /^<!-- stuck-fork-run-comment runs=201,202 -->/);
  assert.match(comments[0].body, /Lint/);
  assert.match(comments[0].body, /PR Test \(sglang-processor\)/);

  // Second pass with the existing bot comment does not post a duplicate.
  const secondRun = makeGithub({
    runs: [runA, runB],
    prsByHead: {
      "contributor:fix-branch": [
        { number: 77, state: "open", head: { sha: "abc1234567890" } },
      ],
    },
    existingComments: {
      77: [{ user: { login: "github-actions[bot]" }, body: comments[0].body }],
    },
    rerunError: rerunErr,
  });
  const second = await recoverStuckForkRuns({
    github: secondRun.github,
    context: CONTEXT,
    core,
    nowMs: NOW,
  });
  assert.deepEqual(second.commentedPrNumbers, []);
  assert.deepEqual(secondRun.comments, []);
});

test("dryRun detects stuck runs without mutating runs or commenting", async () => {
  const { github, cancelled, reran, comments } = makeGithub({
    runs: [makeRun({ id: 301 })],
    prsByHead: {
      "contributor:fix-branch": [
        { number: 55, state: "open", head: { sha: "abc1234567890" } },
      ],
    },
  });
  const { core } = makeCore();
  const res = await recoverStuckForkRuns({
    github,
    context: CONTEXT,
    core,
    nowMs: NOW,
    dryRun: true,
  });
  assert.deepEqual(res.detectedRunIds, [301]);
  assert.deepEqual(cancelled, []);
  assert.deepEqual(reran, []);
  assert.deepEqual(comments, []);
});

test("workflow file uses minimal permissions and wires recover-stuck-fork-runs.cjs", () => {
  const wf = fs.readFileSync(
    path.join(__dirname, "..", "workflows", "recover-stuck-fork-runs.yml"),
    "utf8"
  );
  assert.match(wf, /schedule:/);
  assert.match(wf, /workflow_dispatch:/);
  assert.match(wf, /actions:\s*write/);
  assert.match(wf, /issues:\s*write/);
  assert.match(wf, /recover-stuck-fork-runs\.cjs/);
  assert.ok(MARKER.startsWith("<!--"));
});
