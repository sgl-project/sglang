"use strict";

/**
 * Cancels unfinished `pr-test.yml` (`pull_request_target`) runs for a PR head
 * commit when `lint.yml` (`Lint`) finishes with conclusion `failure`.
 *
 * Runs from `workflow_run` on the default branch using API metadata only
 * (never checks out or executes PR code). Consistent with
 * `check-pr-test-health.cjs`, lint failure is never bypassed by labels.
 */

function matchesSourceRef(run, wr) {
  if (wr.head_branch && run.head_branch && run.head_branch !== wr.head_branch) {
    return false;
  }
  const wrRepoId = wr.head_repository?.id;
  const runRepoId = run.head_repository?.id;
  if (wrRepoId && runRepoId && runRepoId !== wrRepoId) {
    return false;
  }
  return true;
}

async function cancelPrTestOnLintFail({ github, context, core }) {
  const wr = context.payload.workflow_run;
  if (!wr) {
    core.info("[cancel-on-lint-fail] SKIP: no workflow_run payload");
    return { cancelledRunIds: [] };
  }
  if (wr.event !== "pull_request") {
    core.info(`[cancel-on-lint-fail] SKIP: triggering event is '${wr.event}', not 'pull_request'`);
    return { cancelledRunIds: [] };
  }
  if (wr.conclusion !== "failure") {
    core.info(`[cancel-on-lint-fail] SKIP: lint conclusion is '${wr.conclusion}', not 'failure'`);
    return { cancelledRunIds: [] };
  }
  const headSha = wr.head_sha;
  if (!headSha) {
    core.info("[cancel-on-lint-fail] SKIP: missing head_sha");
    return { cancelledRunIds: [] };
  }

  const { owner, repo } = context.repo;

  // Confirm the latest Lint run for this exact commit/ref is still failed so a
  // rerun that is now in progress or green is not cancelled by a stale event.
  const { data: lintData } = await github.rest.actions.listWorkflowRuns({
    owner,
    repo,
    workflow_id: "lint.yml",
    head_sha: headSha,
    event: "pull_request",
    per_page: 10,
  });
  const matchingLintRuns = (lintData.workflow_runs || []).filter((r) => matchesSourceRef(r, wr));
  const latestLint = matchingLintRuns[0] || (lintData.workflow_runs || [])[0];
  if (!latestLint || latestLint.status !== "completed" || latestLint.conclusion !== "failure") {
    core.info(
      `[cancel-on-lint-fail] SKIP: latest lint.yml run for ${headSha} is ` +
        `status=${latestLint?.status}, conclusion=${latestLint?.conclusion}`
    );
    return { cancelledRunIds: [] };
  }

  const { data: prTestData } = await github.rest.actions.listWorkflowRuns({
    owner,
    repo,
    workflow_id: "pr-test.yml",
    head_sha: headSha,
    event: "pull_request_target",
    per_page: 30,
  });

  const activeRuns = (prTestData.workflow_runs || []).filter(
    (run) => run.status !== "completed" && matchesSourceRef(run, wr)
  );
  if (activeRuns.length === 0) {
    core.info(`[cancel-on-lint-fail] No active pr-test.yml runs for ${headSha}`);
    return { cancelledRunIds: [] };
  }

  const cancelledRunIds = [];
  for (const run of activeRuns) {
    core.info(
      `[cancel-on-lint-fail] Cancelling pr-test.yml run ${run.id} (status=${run.status}) ` +
        `for ${headSha} because Lint run ${latestLint.id} failed`
    );
    try {
      await github.rest.actions.cancelWorkflowRun({
        owner,
        repo,
        run_id: run.id,
      });
      cancelledRunIds.push(run.id);
    } catch (error) {
      if (error.status === 409) {
        core.info(`[cancel-on-lint-fail] Run ${run.id} already completed; ignoring 409`);
        continue;
      }
      throw error;
    }
  }

  return { cancelledRunIds };
}

module.exports = { cancelPrTestOnLintFail };
