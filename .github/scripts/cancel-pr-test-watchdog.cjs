"use strict";

const { resolveCiLabels } = require("./ci-labels.cjs");
const { findRootCauseFailures, getBaseJobName, isMetaJob } = require("./check-pr-test-health.cjs");
const { pollRunJobs } = require("./poll-run-jobs.cjs");

const INDEPENDENT_TEST_JOB_PREFIX = "call-multimodal-gen-tests /";

function isControlJob(jobName) {
  if (isMetaJob(jobName)) return true;
  const baseName = getBaseJobName(jobName);
  return baseName === "wait-for-base-a" || baseName === "wait-for-base-b";
}

async function checkLatestLintStatus(github, owner, repo, prHead, core) {
  const headSha = prHead?.sha || "";
  if (!headSha) return { completed: true, failed: false, found: false };
  try {
    const { data } = await github.rest.actions.listWorkflowRuns({
      owner, repo, workflow_id: "lint.yml", head_sha: headSha, event: "pull_request", per_page: 10,
    });
    const runs = data.workflow_runs || [];
    const latest = runs.find(
      (r) => (!prHead.ref || !r.head_branch || r.head_branch === prHead.ref) &&
        (!prHead.repo?.id || !r.head_repository?.id || r.head_repository.id === prHead.repo.id)
    ) || runs[0];
    if (!latest) return { completed: false, failed: false, found: false };
    const completed = latest.status === "completed";
    return { completed, failed: completed && latest.conclusion === "failure", found: true };
  } catch (error) {
    core.warning(`[cancel-watchdog] Could not check lint.yml status (${error.status ?? error.message}).`);
    return { completed: false, failed: false, found: false };
  }
}

async function cancelRun(github, owner, repo, runId, cancellableJobs, reason, core) {
  core.info(
    `[cancel-watchdog] Cancelling run ${runId} (${cancellableJobs.length} active job(s): ` +
      `${cancellableJobs.map((j) => j.name).join(", ")}) due to ${reason}`
  );
  try {
    await github.rest.actions.cancelWorkflowRun({ owner, repo, run_id: runId });
    return { cancelled: true, reason };
  } catch (error) {
    if (error.status === 409) {
      core.info(`[cancel-watchdog] Run ${runId} already completed; ignoring 409`);
      return { cancelled: false, reason: "already-completed" };
    }
    core.warning(`[cancel-watchdog] Failed to cancel run ${runId} (${error.status ?? error.message})`);
    return { cancelled: false, reason: "cancel-error" };
  }
}

async function watchAndCancelOnTestFailure({ github, context, core, options = {} }) {
  if (context.eventName !== "pull_request_target") {
    core.info(`[cancel-watchdog] SKIP: event is '${context.eventName}', not 'pull_request_target'`);
    return { cancelled: false, reason: "non-pr-event" };
  }

  const { owner, repo } = context.repo;
  const runId = context.runId;
  const prHead = context.payload.pull_request?.head || null;
  const maxIdlePolls = Number(options.maxIdlePolls ?? 3);

  let consecutiveIdlePolls = 0;
  let lintCompleted = false;
  let missingLintPolls = 0;
  let lastLoggedBypassKey = "";

  const outcome = await pollRunJobs({
    github,
    owner,
    repo,
    runId,
    filter: "latest",
    pollIntervalSeconds: Number(options.pollIntervalSeconds ?? 60),
    maxWaitMinutes: Number(options.maxWaitMinutes ?? 340),
    maxConsecutiveErrors: 5,
    maxConsecutiveServerErrors: 15,
    label: "cancel-watchdog",
    core,
    now: options.now,
    sleep: options.sleep,
    onJobs: async ({ jobs, cached }) => {
      // Keep watching while any non-meta job (including wait-for-base-a/b during
      // stage transitions) is unfinished; check this before trusting `pr-test-finish`
      // so a stale completed finish from a prior attempt does not stop a rerun.
      const hasUnfinishedWork = jobs.some((j) => j.status !== "completed" && !isMetaJob(j.name));
      const finishJob = jobs.find((j) => getBaseJobName(j.name) === "pr-test-finish");
      if (!hasUnfinishedWork && finishJob && (finishJob.status === "in_progress" || finishJob.status === "completed")) {
        core.info(`[cancel-watchdog] pr-test-finish is ${finishJob.status}; exiting cleanly`);
        return { cancelled: false, reason: "run-finished" };
      }

      if (!hasUnfinishedWork) {
        if (++consecutiveIdlePolls >= maxIdlePolls) {
          core.info("[cancel-watchdog] No remaining active jobs to watch; exiting cleanly");
          return { cancelled: false, reason: "no-active-jobs" };
        }
        return undefined;
      }
      consecutiveIdlePolls = 0;

      const cancellableJobs = jobs.filter((j) => j.status !== "completed" && !isControlJob(j.name));
      if (cancellableJobs.length === 0) return undefined;

      if (!lintCompleted) {
        const lintStatus = await checkLatestLintStatus(github, owner, repo, prHead, core);
        if (lintStatus.failed) {
          return cancelRun(github, owner, repo, runId, cancellableJobs, "lint failed", core);
        }
        if (lintStatus.completed || (!lintStatus.found && ++missingLintPolls >= 5)) {
          lintCompleted = true;
        } else if (lintStatus.found) {
          missingLintPolls = 0;
        }
      }

      if (cached) return undefined;

      const rootCauses = findRootCauseFailures(jobs, {
        core,
        independentTestJobPrefix: INDEPENDENT_TEST_JOB_PREFIX,
        excludeWaitJobs: true,
        onlyTestFailures: true,
      });
      if (rootCauses.length === 0) return undefined;

      const axes = await resolveCiLabels(github, context);
      if (axes.bypassFailFast) {
        const key = rootCauses.map((j) => j.name).join(",");
        if (key !== lastLoggedBypassKey) {
          lastLoggedBypassKey = key;
          core.info(`[cancel-watchdog] Bypass label present (${axes.labels.join(", ")}); not cancelling on ${key}`);
        }
        return undefined;
      }
      const reason = `root cause test failure(s): ${rootCauses.map((j) => j.name).join(", ")}`;
      return cancelRun(github, owner, repo, runId, cancellableJobs, reason, core);
    },
  });

  if (outcome.status === "error") return { cancelled: false, reason: "list-jobs-error" };
  if (outcome.status === "timeout") {
    core.info("[cancel-watchdog] Reached max-wait budget; exiting cleanly");
    return { cancelled: false, reason: "timeout" };
  }
  return outcome;
}

module.exports = { watchAndCancelOnTestFailure };
