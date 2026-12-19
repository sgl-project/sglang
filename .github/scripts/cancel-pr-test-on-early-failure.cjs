"use strict";

/**
 * Cancels the current `pr-test.yml` (`pull_request_target`) workflow run when
 * an early stage fails while other jobs (such as queued `1-gpu-h100` jobs) are
 * still active, releasing scarce GPU queue slots immediately.
 *
 * Must run ONLY in a trusted job that checks out base-branch `.github/scripts`
 * and never PR code. Honors `bypass-fail-fast` / `highest-priority` labels for
 * sibling job failures (while still cancelling if the latest `lint.yml` run for
 * the PR head failed, matching `check-pr-test-health.cjs`).
 */

const { resolveCiLabels } = require("./ci-labels.cjs");
const { findRootCauseFailures } = require("./check-pr-test-health.cjs");

const INDEPENDENT_TEST_JOB_PREFIX = "call-multimodal-gen-tests /";

function isMetaJob(jobName) {
  const baseName = String(jobName || "").split(/[ /]/)[0];
  return baseName === "pr-test-finish" || /^cancel-on-.+-failure$/.test(baseName);
}

async function listLatestJobs(github, owner, repo, runId, core) {
  const listWithPageSize = (perPage) =>
    github.paginate(github.rest.actions.listJobsForWorkflowRun, {
      owner,
      repo,
      run_id: runId,
      filter: "latest",
      per_page: perPage,
    });
  try {
    return await listWithPageSize(100);
  } catch (error) {
    if (![502, 504].includes(error.status)) throw error;
    core.info("[cancel-on-early-failure] Jobs listing hit a gateway error; retrying with per_page=30.");
    return listWithPageSize(30);
  }
}

async function isLatestLintFailed(github, owner, repo, prHead, core) {
  const headSha = prHead?.sha || "";
  if (!headSha) return false;
  try {
    const { data } = await github.rest.actions.listWorkflowRuns({
      owner,
      repo,
      workflow_id: "lint.yml",
      head_sha: headSha,
      event: "pull_request",
      per_page: 10,
    });
    const runs = data.workflow_runs || [];
    const matched = runs.filter(
      (r) =>
        (!prHead.ref || !r.head_branch || r.head_branch === prHead.ref) &&
        (!prHead.repo?.id || !r.head_repository?.id || r.head_repository.id === prHead.repo.id)
    );
    const latest = matched[0] || runs[0];
    return Boolean(latest && latest.status === "completed" && latest.conclusion === "failure");
  } catch (error) {
    core.warning(`[cancel-on-early-failure] Could not check lint.yml status (${error.status ?? error.message}).`);
    return false;
  }
}

async function cancelOnEarlyFailure({ github, context, core }) {
  if (context.eventName !== "pull_request_target") {
    core.info(`[cancel-on-early-failure] SKIP: event is '${context.eventName}', not 'pull_request_target'`);
    return { cancelled: false, reason: "non-pr-event" };
  }

  const { owner, repo } = context.repo;
  const runId = context.runId;
  const prHead = context.payload.pull_request?.head || null;

  let jobs;
  try {
    jobs = await listLatestJobs(github, owner, repo, runId, core);
  } catch (error) {
    core.warning(
      `[cancel-on-early-failure] SKIP: could not list workflow jobs (${error.status ?? error.message})`
    );
    return { cancelled: false, reason: "list-jobs-error" };
  }

  const activeJobs = jobs.filter((j) => j.status !== "completed" && !isMetaJob(j.name));
  if (activeJobs.length === 0) {
    core.info("[cancel-on-early-failure] SKIP: no remaining queued or running jobs to cancel");
    return { cancelled: false, reason: "no-active-jobs" };
  }

  let reason = "";
  if (await isLatestLintFailed(github, owner, repo, prHead, core)) {
    reason = "lint failed";
  } else {
    const axes = await resolveCiLabels(github, context);
    core.info(`[cancel-on-early-failure] PR labels: [${axes.labels.join(", ")}]`);
    if (axes.bypassFailFast) {
      core.info("[cancel-on-early-failure] SKIP: bypass-fail-fast / highest-priority label present");
      return { cancelled: false, reason: "bypass-fail-fast" };
    }

    // Require an actual failed non-independent producer/test/build job (not a
    // standalone wait-for-jobs API outage, non-blocking pilot/h20/NPU job, or
    // peer diffusion test failure whose independent H100/B200 suites should
    // keep collecting results).
    const rootCauses = findRootCauseFailures(jobs, {
      core,
      independentTestJobPrefix: INDEPENDENT_TEST_JOB_PREFIX,
      excludeWaitJobs: true,
    });
    if (rootCauses.length === 0) {
      core.info("[cancel-on-early-failure] SKIP: no root-cause producer failures found");
      return { cancelled: false, reason: "no-root-cause-failure" };
    }
    reason = `root cause job(s): ${rootCauses.map((j) => j.name).join(", ")}`;
  }

  core.info(
    `[cancel-on-early-failure] Cancelling run ${runId} (${activeJobs.length} active job(s): ` +
      `${activeJobs.map((j) => j.name).join(", ")}) due to ${reason}`
  );

  try {
    await github.rest.actions.cancelWorkflowRun({
      owner,
      repo,
      run_id: runId,
    });
    return { cancelled: true, reason };
  } catch (error) {
    if (error.status === 409) {
      core.info(`[cancel-on-early-failure] Run ${runId} already completed; ignoring 409`);
      return { cancelled: false, reason: "already-completed" };
    }
    core.warning(
      `[cancel-on-early-failure] Failed to cancel run ${runId} (${error.status ?? error.message})`
    );
    return { cancelled: false, reason: "cancel-error" };
  }
}

module.exports = { cancelOnEarlyFailure };
