async function checkPrTestHealth({ github, context, core }) {
  core.info(`[health-check] START -- event=${context.eventName}, runId=${context.runId}`);

  // Skip when explicitly requested via env var (e.g. release branch cut)
  if (process.env.SKIP_PR_TEST_HEALTH_CHECK === 'true') {
    core.info('[health-check] SKIP: SKIP_PR_TEST_HEALTH_CHECK=true');
    return;
  }

  // Skip for scheduled runs -- they should collect all failures, not fail-fast
  if (context.eventName === 'schedule') {
    core.info('[health-check] SKIP: scheduled run');
    return;
  }

  // The installation quota is shared across jobs. A short wait at the
  // published reset can recover a read before the check is skipped.
  let waitedForQuota = false;
  async function readWithQuotaReset(read) {
    try {
      return await read();
    } catch (error) {
      const headers = error.response?.headers;
      const reset = Number(headers?.['x-ratelimit-reset']);
      const waitMs = Math.max(0, reset * 1000 - Date.now()) + 1000;
      const maxWaitMinutes = Number(process.env.MAX_QUOTA_WAIT_MINUTES);
      if (waitedForQuota || ![403, 429].includes(error.status) ||
          headers?.['x-ratelimit-remaining'] !== '0' ||
          !Number.isSafeInteger(reset) || reset <= 0 ||
          !Number.isSafeInteger(maxWaitMinutes) || waitMs > maxWaitMinutes * 60_000) {
        throw error;
      }
      waitedForQuota = true;
      core.info(`[health-check] Installation quota exhausted. Retrying the read in ${Math.ceil(waitMs / 1000)}s.`);
      await require('node:timers/promises').setTimeout(waitMs);
      return read();
    }
  }

  // This check only saves runner time. Skipping it lets the job run,
  // while a failed lint check or test job still fails on its own and
  // in pr-test-finish. So once the shared installation quota is still
  // exhausted after the one short wait above, pass with a warning
  // instead of failing every shard that reads it.
  try {
    // Check lint status from the separate Lint workflow (lint.yml).
    // listJobsForWorkflowRun only sees jobs within the SAME run, so we use
    // checks.listForRef which queries by commit SHA across ALL workflows.
    const ref = context.payload.pull_request?.head?.sha || context.sha;
    core.info(`[health-check] Checking lint for ref=${ref}`);
    const { data } = await readWithQuotaReset(() => github.rest.checks.listForRef({
      owner: context.repo.owner,
      repo: context.repo.repo,
      ref: ref,
      check_name: 'lint',
    }));
    const lintRun = data.check_runs.find(
      cr => cr.app?.slug === 'github-actions'
    );
    core.info(`[health-check] Lint check: status=${lintRun?.status}, conclusion=${lintRun?.conclusion}`);
    if (lintRun?.status === 'completed' && lintRun?.conclusion === 'failure') {
      core.setFailed('Fail-fast: lint check failed');
      return;
    }

    // The lint check above is never bypassed; only sibling failures are.
    // Load relative to __dirname so a trusted .ci-prefetch checkout never
    // imports PR code from GITHUB_WORKSPACE.
    const { resolveCiLabels } = require('./ci-labels.cjs');
    const axes = await resolveCiLabels(github, context);
    core.info(`[health-check] PR labels: [${axes.labels.join(', ')}]`);
    if (axes.bypassFailFast) {
      core.info('[health-check] SKIP jobs-failed check: bypass-fail-fast label present');
      return;
    }

    const listJobs = perPage => readWithQuotaReset(() => github.paginate(github.rest.actions.listJobsForWorkflowRun, {
      owner: context.repo.owner,
      repo: context.repo.repo,
      run_id: context.runId,
      per_page: perPage,
    }));
    let jobs;
    try {
      jobs = await listJobs(100);
    } catch (error) {
      if (![502, 504].includes(error.status)) throw error;
      core.info('[health-check] Jobs listing hit a gateway error. Retrying with 30 jobs per page.');
      jobs = await listJobs(30);
    }
    core.info(`[health-check] Total jobs in run: ${jobs.length}`);
    const failedJobs = jobs.filter(j => j.status === 'completed' && j.conclusion === 'failure');
    core.info(`[health-check] Failed jobs (before filtering): ${failedJobs.map(j => `${j.name}(${j.conclusion})`).join(', ') || 'none'}`);

    const rootCauseFailures = findRootCauseFailures(jobs, {
      core,
      independentTestJobPrefix: process.env.INDEPENDENT_TEST_JOB_PREFIX || '',
      nvidiaGb300Pilot: process.env.NVIDIA_GB300_PILOT === 'true',
    });
    core.info(`[health-check] Root cause failures (after filtering): ${rootCauseFailures.map(j => j.name).join(', ') || 'none'}`);

    if (rootCauseFailures.length > 0) {
      core.setFailed(`Fail-fast: skipping — root cause job(s): ${rootCauseFailures.map(j => j.name).join(', ')}`);
    } else {
      core.info('[health-check] PASS: no root cause failures detected');
    }
  } catch (error) {
    if (![403, 429].includes(error.status) ||
        error.response?.headers?.['x-ratelimit-remaining'] !== '0') {
      throw error;
    }
    core.warning('[health-check] SKIP: GitHub API installation quota exhausted; continuing without the fail-fast check.');
  }
}

const NVIDIA_PILOT_NAME = 'NVIDIA base-c-test-4-gpu-gb300';

const NON_BLOCKING_BASE_NAMES = new Set([
  // h20 runners are flaky (dirty GPU state from prior runs); their failures
  // should not cascade fail-fast to other stages.
  'base-c-test-8-gpu-h20',
  'extra-b-test-8-gpu-h20',
  // multimodal-gen NPU tests should not cascade fail-fast to perf/accuracy stages.
  'multimodal-gen-test-1-npu-a3',
  'multimodal-gen-test-2-npu-a3',
]);

// Test steps follow `Run test` or `Run test: <desc>`, and build steps follow `Build: <desc>`.
// Filtering root causes to these steps keeps setup/infra timeouts, disconnected runners,
// stage wait gates, and health-check cascades from aborting healthy sibling jobs.
const TEST_STEP_RE = /^Run test(?:$|: )/;
const BUILD_STEP_RE = /^Build: /;

// j.name shape from listJobsForWorkflowRun: "<job-key>" + optional
// " / <reusable-job>" + optional " (<matrix>)". Split off the base job key
// before exact match so we cover both inline + reusable forms without confusing
// 'h20' with the 'h200' prefix.
function getBaseJobName(jobName) {
  return String(jobName || '').split(/[ /]/)[0];
}

function isNonBlockingJob(jobName, { nvidiaGb300Pilot = false } = {}) {
  if (!nvidiaGb300Pilot &&
      (jobName === NVIDIA_PILOT_NAME || String(jobName || '').startsWith(`${NVIDIA_PILOT_NAME} / `))) {
    return true;
  }
  return NON_BLOCKING_BASE_NAMES.has(getBaseJobName(jobName));
}

function isMetaJob(jobName) {
  const baseName = getBaseJobName(jobName);
  return baseName === 'pr-test-finish' || baseName === 'cancel-watchdog';
}

function findRootCauseFailures(jobs, {
  core = { info: () => {} },
  independentTestJobPrefix = '',
  nvidiaGb300Pilot = false,
} = {}) {
  return jobs.filter(j => {
    if (j.status !== 'completed' || j.conclusion !== 'failure') return false;
    if (isNonBlockingJob(j.name, { nvidiaGb300Pilot })) {
      core.info(`[health-check] Filtered out non-blocking job: ${j.name}`);
      return false;
    }
    if (isMetaJob(j.name)) {
      core.info(`[health-check] Filtered out summary/control job: ${j.name}`);
      return false;
    }
    const failedStep = (j.steps || []).find(s => s.conclusion === 'failure');
    const stepName = failedStep?.name || '';
    const isTest = TEST_STEP_RE.test(stepName);
    const isBuild = BUILD_STEP_RE.test(stepName);
    if (!isTest && !isBuild) {
      core.info(`[health-check] Filtered out non-test/build failure: ${j.name} (failed step: ${stepName || 'none'})`);
      return false;
    }
    if (independentTestJobPrefix && j.name.startsWith(independentTestJobPrefix) && isTest) {
      core.info(`[health-check] Collecting independent test failure: ${j.name}`);
      return false;
    }
    return true;
  });
}

module.exports = {
  checkPrTestHealth,
  findRootCauseFailures,
  getBaseJobName,
  isMetaJob,
  isNonBlockingJob,
};
