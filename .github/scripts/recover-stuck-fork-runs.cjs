"use strict";

/**
 * Detects and recovers approved fork-PR `pull_request` workflow runs that stay
 * `queued` with zero jobs (GitHub never creates a job after approval).
 *
 * Runs on a schedule or manual dispatch from the default branch using API
 * metadata only (never checks out or executes PR code). For each stuck run on
 * an open PR's current head commit, it attempts cancel + rerun; if GitHub
 * refuses to rerun the cancelled run, it posts one deduplicated comment per PR
 * head commit so the author and reviewers know a new push is needed.
 */

const MARKER = "<!-- stuck-fork-run-comment";
const BOT = "github-actions[bot]";
const DEFAULT_MIN_QUEUED_MINUTES = 30;
const MAX_PAGES = 5;
const PER_PAGE = 100;

function isQueuedLongEnough(run, nowMs, minQueuedMinutes) {
  if (run.status !== "queued" || run.event !== "pull_request") {
    return false;
  }
  const startedAt = run.run_started_at ? Date.parse(run.run_started_at) : NaN;
  if (!Number.isFinite(startedAt)) {
    return false;
  }
  return nowMs - startedAt >= minQueuedMinutes * 60 * 1000;
}

// workflow_run.pull_requests is often empty for fork PRs; fall back to head ref.
async function findOpenPrForRun(github, repo, run, prCache) {
  const directNumber = run.pull_requests?.[0]?.number;
  if (directNumber) {
    const cacheKey = `num:${directNumber}`;
    if (!prCache.has(cacheKey)) {
      try {
        const { data: pr } = await github.rest.pulls.get({
          ...repo,
          pull_number: directNumber,
        });
        prCache.set(cacheKey, pr.state === "open" ? pr : null);
      } catch (err) {
        if (err.status === 404) {
          prCache.set(cacheKey, null);
        } else {
          throw err;
        }
      }
    }
    const pr = prCache.get(cacheKey);
    return pr && pr.head?.sha === run.head_sha ? pr : null;
  }

  const headOwner = run.head_repository?.owner?.login;
  const headBranch = run.head_branch;
  if (!headOwner || !headBranch) {
    return null;
  }
  const headSpec = `${headOwner}:${headBranch}`;
  const cacheKey = `head:${headSpec}`;
  if (!prCache.has(cacheKey)) {
    const { data: prs } = await github.rest.pulls.list({
      ...repo,
      state: "open",
      head: headSpec,
      per_page: 10,
    });
    prCache.set(cacheKey, prs || []);
  }
  const prs = prCache.get(cacheKey);
  return prs.find((p) => p.head?.sha === run.head_sha) || null;
}

function reportedRunIds(body) {
  const match = /^<!-- stuck-fork-run-comment runs=([\d,]+) -->/.exec(body || "");
  return match ? match[1].split(",").map(Number) : [];
}

function buildCommentBody(headSha, unrecoveredRuns) {
  const runIds = unrecoveredRuns.map((r) => r.id).sort((a, b) => a - b);
  const lines = [
    `${MARKER} runs=${runIds.join(",")} -->`,
    `One or more approved workflow runs on ${headSha.slice(0, 7)} stayed \`queued\` with zero jobs (GitHub Actions platform issue, see #58941) and could not be rerun automatically:`,
    "",
  ];
  for (const run of unrecoveredRuns) {
    const label = run.name || run.path || `Run ${run.id}`;
    lines.push(`- **${label}** ([run ${run.id}](${run.html_url}))`);
  }
  lines.push(
    "",
    "Push a new commit (for example, `git commit --allow-empty -m 'Retrigger CI' && git push`) to trigger fresh runs."
  );
  return lines.join("\n");
}

async function listQueuedPrRuns(github, repo, maxPages = MAX_PAGES) {
  const runs = [];
  for (let page = 1; page <= maxPages; page++) {
    const { data } = await github.rest.actions.listWorkflowRunsForRepo({
      ...repo,
      status: "queued",
      event: "pull_request",
      per_page: PER_PAGE,
      page,
    });
    const batch = data.workflow_runs || [];
    runs.push(...batch);
    if (batch.length < PER_PAGE) {
      break;
    }
  }
  return runs;
}

async function postCommentIfNew(github, repo, pr, unrecoveredRuns) {
  const { data: comments } = await github.rest.issues.listComments({
    ...repo,
    issue_number: pr.number,
    per_page: 100,
  });
  const alreadyReported = new Set();
  for (const c of comments || []) {
    if (c.user?.login === BOT && c.body?.startsWith(MARKER)) {
      for (const id of reportedRunIds(c.body)) {
        alreadyReported.add(id);
      }
    }
  }
  const hasNewRun = unrecoveredRuns.some((r) => !alreadyReported.has(r.id));
  if (!hasNewRun) {
    return false;
  }
  await github.rest.issues.createComment({
    ...repo,
    issue_number: pr.number,
    body: buildCommentBody(pr.head.sha, unrecoveredRuns),
  });
  return true;
}

async function recoverStuckForkRuns({
  github,
  context,
  core,
  nowMs = Date.now(),
  minQueuedMinutes = DEFAULT_MIN_QUEUED_MINUTES,
  dryRun = false,
  maxPages = MAX_PAGES,
}) {
  const repo = context.repo;
  const queuedRuns = await listQueuedPrRuns(github, repo, maxPages);
  const candidates = queuedRuns.filter((run) =>
    isQueuedLongEnough(run, nowMs, minQueuedMinutes)
  );

  const prCache = new Map();
  const stuckByPr = new Map();

  for (const run of candidates) {
    const { data: jobsData } = await github.rest.actions.listJobsForWorkflowRun({
      ...repo,
      run_id: run.id,
      filter: "all",
      per_page: 1,
    });
    if ((jobsData.total_count ?? (jobsData.jobs || []).length) !== 0) {
      continue;
    }
    const pr = await findOpenPrForRun(github, repo, run, prCache);
    if (!pr) {
      continue;
    }
    if (!stuckByPr.has(pr.number)) {
      stuckByPr.set(pr.number, { pr, runs: [] });
    }
    stuckByPr.get(pr.number).runs.push(run);
  }

  const detectedRunIds = [];
  const rerunRunIds = [];
  const unrecoveredRunIds = [];
  const commentedPrNumbers = [];

  for (const { pr, runs } of stuckByPr.values()) {
    const unrecoveredForPr = [];
    for (const run of runs) {
      detectedRunIds.push(run.id);
      core.info(
        `[recover-stuck-fork-runs] Stuck run ${run.id} (${run.name || run.path}) ` +
          `on PR #${pr.number} (${pr.head.sha.slice(0, 7)})`
      );
      if (dryRun) {
        continue;
      }

      try {
        await github.rest.actions.cancelWorkflowRun({
          ...repo,
          run_id: run.id,
        });
      } catch (err) {
        if (err.status !== 409) {
          core.warning(
            `[recover-stuck-fork-runs] Cancel failed for run ${run.id}: ${err.message}`
          );
        }
      }

      try {
        await github.rest.actions.reRunWorkflow({
          ...repo,
          run_id: run.id,
        });
        rerunRunIds.push(run.id);
        core.info(`[recover-stuck-fork-runs] Reran stuck run ${run.id}`);
      } catch (err) {
        core.warning(
          `[recover-stuck-fork-runs] Rerun failed for run ${run.id}: ${err.message}`
        );
        unrecoveredRunIds.push(run.id);
        unrecoveredForPr.push(run);
      }
    }

    if (!dryRun && unrecoveredForPr.length > 0) {
      const posted = await postCommentIfNew(github, repo, pr, unrecoveredForPr);
      if (posted) {
        commentedPrNumbers.push(pr.number);
      }
    }
  }

  core.info(
    `[recover-stuck-fork-runs] Done: detected=${detectedRunIds.length}, ` +
      `rerun=${rerunRunIds.length}, unrecovered=${unrecoveredRunIds.length}, ` +
      `commented_prs=${commentedPrNumbers.length}, dry_run=${dryRun}`
  );
  return {
    detectedRunIds,
    rerunRunIds,
    unrecoveredRunIds,
    commentedPrNumbers,
  };
}

module.exports = {
  DEFAULT_MIN_QUEUED_MINUTES,
  MARKER,
  buildCommentBody,
  isQueuedLongEnough,
  recoverStuckForkRuns,
  reportedRunIds,
};
