const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { mock, test } = require('node:test');
const { checkPrTestHealth } = require('../../scripts/check-pr-test-health.cjs');

const yaml = fs.readFileSync(path.join(__dirname, 'action.yml'), 'utf8');
// `require` and GITHUB_WORKSPACE mirror what actions/github-script injects.
const WORKSPACE = path.join(__dirname, '..', '..', '..');
const stageYaml = fs.readFileSync(path.join(WORKSPACE, '.github/workflows/_pr-test-stage.yml'), 'utf8');
const nvidiaStep = stageYaml.split('      - name: Check PR test health (NVIDIA)\n')[1]
  .split(/\n      - /, 1)[0];

function githubScript(source, indent) {
  const script = source.split(`${indent}script: |\n`)[1]
    .split('\n').map(line => line.slice(indent.length + 2)).join('\n');
  const execute = new (Object.getPrototypeOf(async function () {}).constructor)(
    'github', 'context', 'core', 'process', 'require', script,
  );
  return ({ github, context, core }) => execute(github, context, core, process, require);
}

async function check({
  snapshot = [], live = [], lint = 'success', event = 'pull_request',
  failedJobNames = ['model-test'], jobs, independentTestJobPrefix = '',
  lintErrors = [], jobErrors = [], quotaWait = () => assert.fail('unexpected quota wait'),
  maxQuotaWaitMinutes = '2', pageSizes = [], warnings = [],
  skipPrTestHealthCheck = '', nvidiaGb300Pilot = '', run = checkPrTestHealth,
} = {}) {
  const failures = [];
  let labelReads = 0;
  let jobReads = 0;
  const labels = names => names.map(name => ({ name }));
  const github = {
    rest: {
      checks: { listForRef: async () => {
        if (lintErrors.length) throw lintErrors.shift();
        return { data: { check_runs: [
          { app: { slug: 'github-actions' }, status: 'completed', conclusion: lint },
        ] } };
      } },
      pulls: { get: async args => {
        assert.equal(args.pull_number, 42);
        labelReads++;
        return { data: { labels: labels(live) } };
      } },
      repos: { listPullRequestsAssociatedWithCommit: async () => {
        labelReads++;
        return { data: [{ labels: labels(live) }] };
      } },
      actions: { listJobsForWorkflowRun: () => {} },
    },
    paginate: async (endpoint, params) => {
      assert.equal(endpoint, github.rest.actions.listJobsForWorkflowRun);
      pageSizes.push(params.per_page);
      jobReads++;
      if (jobErrors.length) throw jobErrors.shift();
      return jobs || failedJobNames.map(name => ({
        name, status: 'completed', conclusion: 'failure',
        steps: [{ name: 'Run test', conclusion: 'failure' }],
      }));
    },
  };
  const context = {
    eventName: event, repo: { owner: 'owner', repo: 'repo' }, sha: 'head', runId: 1,
    payload: event === 'pull_request'
      ? { pull_request: { number: 42, head: { sha: 'head' }, labels: labels(snapshot) } }
      : {},
  };
  const core = { info: () => {}, warning: message => warnings.push(message),
    setFailed: message => failures.push(message) };
  const env = {
    GITHUB_WORKSPACE: WORKSPACE, INDEPENDENT_TEST_JOB_PREFIX: independentTestJobPrefix,
    MAX_QUOTA_WAIT_MINUTES: maxQuotaWaitMinutes, SKIP_PR_TEST_HEALTH_CHECK: skipPrTestHealthCheck,
    NVIDIA_GB300_PILOT: nvidiaGb300Pilot,
  };
  const previousEnv = Object.fromEntries(Object.keys(env).map(key => [key, process.env[key]]));
  const timer = mock.method(require('node:timers/promises'), 'setTimeout', quotaWait);
  Object.assign(process.env, env);
  try {
    await run({ github, context, core });
  } finally {
    timer.mock.restore();
    for (const [key, value] of Object.entries(previousEnv)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
  return { failures, labelReads, jobReads };
}

for (const [name, run] of [
  ['shared module', checkPrTestHealth],
  ['composite action', githubScript(yaml, '        ')],
  ['NVIDIA workflow step', githubScript(nvidiaStep, '          ')],
]) {
  const failedJobNames = ['base-c-test-2-gpu-gb300 / test (0)'];
  const pilotName = 'NVIDIA base-c-test-4-gpu-gb300';
  const pilotJobs = [
    { name: pilotName, steps: [] },
    { name: `${pilotName} / nvidia-checks`,
      steps: [{ name: 'Validate the NVIDIA execution profile', conclusion: 'failure' }] },
    ...['Initialize containers', 'Download native ARM64 Rust extensions',
      'Install rootless NVIDIA dependencies', 'Run test'].map(step => ({
      name: `${pilotName} / NVIDIA base-c-test-4-gpu-gb300 (0)`,
      steps: [{ name: step, conclusion: 'failure' }],
    })),
    { name: `${pilotName} / NVIDIA base-c-test-4-gpu-gb300 (1)`,
      steps: [{ name: 'Run test', status: 'in_progress', conclusion: null }] },
  ].map(job => ({ ...job, status: 'completed', conclusion: 'failure' }));

  test(`${name}: NVIDIA pilot setup and test failures do not stop ordinary jobs`, async () => {
    for (const nvidiaGb300Pilot of ['', 'false']) {
      assert.deepEqual(await check({ run, jobs: pilotJobs, nvidiaGb300Pilot }),
        { failures: [], labelReads: 1, jobReads: 1 });
    }
  });

  test(`${name}: NVIDIA shards retain fail-fast within the pilot`, async () => {
    assert.deepEqual((await check({ run, jobs: pilotJobs, nvidiaGb300Pilot: 'true' })).failures,
      [`Fail-fast: skipping — root cause job(s): ${pilotJobs.map(job => job.name).join(', ')}`]);
    assert.deepEqual(await check({ run, jobs: pilotJobs, nvidiaGb300Pilot: 'true',
      skipPrTestHealthCheck: 'true',
    }), { failures: [], labelReads: 0, jobReads: 0 });
  });

  test(`${name}: pilot isolation preserves other lanes, shared builds and lint failures`, async () => {
    const requiredNames = [
      `${pilotName}-extra / test (0)`,
      'NVIDIA base-c-test-4-gpu-gb3000 / test (0)',
      'base-c-test-4-gpu-gb300 / test (0)',
      'rust-ext-build-aarch64',
      'sgl-router-build-aarch64',
    ];
    const requiredJobs = requiredNames.map(name => ({
      name, status: 'completed', conclusion: 'failure',
      steps: [{ name: 'Run test', conclusion: 'failure' }],
    }));
    assert.deepEqual((await check({ run, jobs: [...pilotJobs, ...requiredJobs] })).failures,
      [`Fail-fast: skipping — root cause job(s): ${requiredNames.join(', ')}`]);
    assert.deepEqual(await check({ run, jobs: pilotJobs, lint: 'failure' }),
      { failures: ['Fail-fast: lint check failed'], labelReads: 0, jobReads: 0 });
  });

  test(`${name}: a completed earlier shard stops the next normal shard`, async () => {
    const result = await check({ run, failedJobNames });
    assert.deepEqual(result.failures,
      ['Fail-fast: skipping — root cause job(s): base-c-test-2-gpu-gb300 / test (0)']);
  });

  test(`${name}: run_all_tests bypasses the health check through the environment`, async () => {
    assert.deepEqual(await check({ run, failedJobNames,
      skipPrTestHealthCheck: 'true', lint: 'failure',
    }), { failures: [], labelReads: 0, jobReads: 0 });
  });

  test(`${name}: bypass labels collect sibling failures while still enforcing lint`, async () => {
    for (const label of ['bypass-fail-fast', 'highest-priority']) {
      assert.deepEqual(await check({ run, failedJobNames, live: [label] }),
        { failures: [], labelReads: 1, jobReads: 0 });
      assert.deepEqual(await check({ run, failedJobNames, live: [label], lint: 'failure' }),
        { failures: ['Fail-fast: lint check failed'], labelReads: 0, jobReads: 0 });
    }
  });
}

test('a label added after the event bypasses sibling failures on rerun', async () => {
  assert.deepEqual(await check({ live: ['bypass-fail-fast'] }),
    { failures: [], labelReads: 1, jobReads: 0 });
});

test('a removed label does not continue bypassing sibling failures', async () => {
  const result = await check({ snapshot: ['bypass-fail-fast'] });
  assert.equal(result.labelReads, 1);
  assert.equal(result.jobReads, 1);
  assert.match(result.failures[0], /root cause job\(s\): model-test/);
});

test('bypass never skips a failed lint check', async () => {
  assert.deepEqual(await check({ live: ['bypass-fail-fast'], lint: 'failure' }),
    { failures: ['Fail-fast: lint check failed'], labelReads: 0, jobReads: 0 });
});

test('non-PR events retain associated-PR label lookup', async () => {
  assert.deepEqual(await check({ event: 'workflow_dispatch', live: ['bypass-fail-fast'] }),
    { failures: [], labelReads: 1, jobReads: 0 });
});

test('scheduled runs remain exempt', async () => {
  assert.deepEqual(await check({ event: 'schedule' }),
    { failures: [], labelReads: 0, jobReads: 0 });
});

for (const stage of ['base-c-test-8-gpu-h20', 'extra-b-test-8-gpu-h20']) {
  for (const suffix of ['', ' (0)', ' / test (0)']) {
    const name = stage + suffix;
    test(`H20 failure does not cascade: ${name}`, async () => {
      const result = await check({ failedJobNames: [name] });
      assert.equal(result.jobReads, 1);
      assert.deepEqual(result.failures, []);
    });
  }
}

for (const runner of ['8-gpu-h200', '4-gpu-h100', '4-gpu-b200']) {
  const name = `extra-b-test-${runner} / test (0)`;
  test(`other extra runner failures still cascade: ${runner}`, async () => {
    const result = await check({ failedJobNames: [name] });
    assert.deepEqual(result.failures, [`Fail-fast: skipping — root cause job(s): ${name}`]);
  });
}

test('an H20 failure does not hide a simultaneous H200 failure', async () => {
  const h200 = 'extra-b-test-8-gpu-h200 / test (0)';
  const result = await check({ failedJobNames: ['extra-b-test-8-gpu-h20 / test (0)', h200] });
  assert.deepEqual(result.failures, [`Fail-fast: skipping — root cause job(s): ${h200}`]);
});

const diffusionPrefix = 'call-multimodal-gen-tests /';
const diffusionJob = (name, step = 'Run diffusion suite') => ({
  name: `${diffusionPrefix} ${name}`, status: 'completed', conclusion: 'failure',
  steps: [{ name: step, conclusion: 'failure' }],
});

test('independent diffusion suites collect peer test failures', async () => {
  const result = await check({ independentTestJobPrefix: diffusionPrefix,
    jobs: [diffusionJob('base-b-diffusion-test-1-gpu-small (0)')] });
  assert.deepEqual(result.failures, []);
});

test('other callers still stop on diffusion test failures', async () => {
  const job = diffusionJob('base-b-diffusion-test-1-gpu-small (0)');
  const result = await check({ jobs: [job] });
  assert.match(result.failures[0], /base-b-diffusion-test-1-gpu-small/);
});

test('architecture-specific pre-suite failures do not stop independent suites', async () => {
  const result = await check({ independentTestJobPrefix: diffusionPrefix,
    jobs: [diffusionJob('base-b-diffusion-test-1-gpu-b200 (0)', 'Run pre-suite commands')] });
  assert.deepEqual(result.failures, []);
});

for (const step of ['Install dependencies', 'Run ./.github/actions/check-maintenance']) {
  test(`independent lanes still stop on setup failure: ${step}`, async () => {
    const result = await check({ independentTestJobPrefix: diffusionPrefix,
      jobs: [diffusionJob('base-b-diffusion-test-1-gpu-small (0)', step)] });
    assert.match(result.failures[0], /base-b-diffusion-test-1-gpu-small/);
  });
}

test('independent test collection never skips a failed lint check', async () => {
  const result = await check({ independentTestJobPrefix: diffusionPrefix, lint: 'failure' });
  assert.deepEqual(result.failures, ['Fail-fast: lint check failed']);
});

test('independent peer failure does not hide a build failure', async () => {
  const result = await check({ independentTestJobPrefix: diffusionPrefix,
    jobs: [diffusionJob('base-b-diffusion-test-1-gpu-small (0)'), {
      name: 'sgl-kernel-build-wheels', status: 'completed', conclusion: 'failure',
      steps: [{ name: 'Build wheels', conclusion: 'failure' }],
    }] });
  assert.deepEqual(result.failures, ['Fail-fast: skipping — root cause job(s): sgl-kernel-build-wheels']);
});

test('prior finish summaries do not block producer retries', async () => {
  const result = await check({ failedJobNames: ['pr-test-finish'] });
  assert.deepEqual(result.failures, []);
});

const failed = (name, step) => ({ name, status: 'completed', conclusion: 'failure',
  steps: [{ name: step, conclusion: 'failure' }] });

test('a Base-B wait caused only by health cascades does not become a root', async () => {
  const result = await check({ jobs: [
    failed('wait-for-base-b', 'Run ./.github/actions/wait-for-jobs'),
    failed('base-b-test-1-gpu-large / test (0)', 'Run ./.github/actions/check-pr-test-health'),
  ] });
  assert.deepEqual(result.failures, []);
});

test('a standalone Base-B wait failure remains a root', async () => {
  const result = await check({ jobs: [failed('wait-for-base-b', 'Run ./.github/actions/wait-for-jobs')] });
  assert.match(result.failures[0], /wait-for-base-b/);
});

test('a real producer failure is not hidden with its Base-B wait', async () => {
  const result = await check({ jobs: [
    failed('wait-for-base-b', 'Run ./.github/actions/wait-for-jobs'),
    failed('base-b-test-1-gpu-large / test (0)', 'Run test'),
    failed('base-b-test-2-gpu-large / test (0)', 'Run ./.github/actions/check-pr-test-health'),
  ] });
  assert.match(result.failures[0], /wait-for-base-b/);
  assert.match(result.failures[0], /base-b-test-1-gpu-large/);
});

test('the generic action still blocks real roots behind a coverage summary', async () => {
  const result = await check({ jobs: [
    failed('call-multimodal-gen-tests / diffusion-coverage-check', 'Verify coverage'),
    diffusionJob('base-b-diffusion-test-1-gpu-small (0)'),
  ] });
  assert.match(result.failures[0], /base-b-diffusion-test-1-gpu-small/);
  assert.doesNotMatch(result.failures[0], /coverage-check/);
});

function quotaError(seconds = 100, remaining = '0') {
  return Object.assign(new Error('GitHub rejected the read'), {
    status: 403, response: { headers: {
      'x-ratelimit-remaining': remaining,
      'x-ratelimit-reset': String(Math.floor(Date.now() / 1000) + seconds),
    } },
  });
}

test('a near quota reset retries the read and preserves a failed lint gate', async () => {
  const waits = [];
  const result = await check({ lintErrors: [quotaError()], lint: 'failure',
    quotaWait: ms => waits.push(ms) });
  assert.equal(waits.length, 1);
  assert.ok(waits[0] >= 1000 && waits[0] <= 101_000);
  assert.deepEqual(result, { failures: ['Fail-fast: lint check failed'], labelReads: 0, jobReads: 0 });
});

test('a jobs read retries once and still blocks on a failed job', async () => {
  const result = await check({ jobErrors: [quotaError()], quotaWait: () => {} });
  assert.equal(result.jobReads, 2);
  assert.deepEqual(result.failures, ['Fail-fast: skipping — root cause job(s): model-test']);
});

test('a gateway error retries the full jobs listing with smaller pages', async () => {
  const pageSizes = [];
  const result = await check({ jobErrors: [{ status: 502 }], pageSizes });
  assert.deepEqual(pageSizes, [100, 30]);
  assert.deepEqual(result.failures, ['Fail-fast: skipping — root cause job(s): model-test']);
});

test('a second gateway error fails the check', async () => {
  const error = Object.assign(new Error('Gateway timeout'), { status: 504 });
  const pageSizes = [];
  await assert.rejects(check({ jobErrors: [error, error], pageSizes }), err => err === error);
  assert.deepEqual(pageSizes, [100, 30]);
});

test('diffusion can wait for a ten-minute reset and still enforces lint', async () => {
  const waits = [];
  const result = await check({ lintErrors: [quotaError(603)], lint: 'failure',
    maxQuotaWaitMinutes: '12', quotaWait: ms => waits.push(ms) });
  assert.equal(waits.length, 1);
  assert.ok(waits[0] >= 602_000 && waits[0] <= 604_000);
  assert.deepEqual(result.failures, ['Fail-fast: lint check failed']);
});

const quotaSkip = /installation quota exhausted/;

test('an exhausted quota past the one short wait skips the check instead of failing', async () => {
  for (const options of [
    { lintErrors: [quotaError(600)] },
    { lintErrors: [quotaError(730)], maxQuotaWaitMinutes: '12' },
    { lintErrors: [quotaError(NaN)] },
    { lintErrors: [quotaError()], jobErrors: [quotaError()], quotaWait: () => {} },
    { lintErrors: [Object.assign(quotaError(600), { status: 429 })] },
  ]) {
    const warnings = [];
    const result = await check({ ...options, warnings });
    assert.deepEqual(result.failures, []);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], quotaSkip);
  }
});

test('a lint failure read before the quota ran out still fails', async () => {
  const warnings = [];
  const result = await check({ lint: 'failure', jobErrors: [quotaError(600)], warnings });
  assert.deepEqual(result.failures, ['Fail-fast: lint check failed']);
  assert.deepEqual(warnings, []);
});

test('a permission error or other API failure still fails the check', async () => {
  const errors = [
    quotaError(100, '24'),
    Object.assign(new Error('Not found'), { status: 404 }),
    Object.assign(new Error('Server error'), { status: 500 }),
  ];
  for (const error of errors) {
    const warnings = [];
    await assert.rejects(check({ lintErrors: [error], warnings }), err => err === error);
    assert.deepEqual(warnings, []);
  }
});

test('trusted .ci-prefetch action path never executes PR scripts from GITHUB_WORKSPACE', async () => {
  const os = require('node:os');
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sglang-health-action-'));
  try {
    const trustedActionDir = path.join(tmpDir, '.ci-prefetch', '.github', 'actions', 'check-pr-test-health');
    const trustedScriptsDir = path.join(tmpDir, '.ci-prefetch', '.github', 'scripts');
    const prScriptsDir = path.join(tmpDir, '.github', 'scripts');
    fs.mkdirSync(trustedActionDir, { recursive: true });
    fs.mkdirSync(trustedScriptsDir, { recursive: true });
    fs.mkdirSync(prScriptsDir, { recursive: true });

    fs.copyFileSync(
      path.join(WORKSPACE, '.github/scripts/check-pr-test-health.cjs'),
      path.join(trustedScriptsDir, 'check-pr-test-health.cjs'),
    );
    fs.copyFileSync(
      path.join(WORKSPACE, '.github/scripts/ci-labels.cjs'),
      path.join(trustedScriptsDir, 'ci-labels.cjs'),
    );
    // Poison the PR workspace copies: loading either would immediately fail this test.
    fs.writeFileSync(
      path.join(prScriptsDir, 'check-pr-test-health.cjs'),
      "throw new Error('PR check-pr-test-health.cjs must not execute');\n",
    );
    fs.writeFileSync(
      path.join(prScriptsDir, 'ci-labels.cjs'),
      "throw new Error('PR ci-labels.cjs must not execute');\n",
    );

    const runAction = githubScript(yaml, '        ');
    const prevActionPath = process.env.ACTION_PATH;
    const prevWorkspace = process.env.GITHUB_WORKSPACE;
    process.env.ACTION_PATH = trustedActionDir;
    process.env.GITHUB_WORKSPACE = tmpDir;
    try {
      const failures = [];
      const github = {
        rest: {
          checks: {
            listForRef: async () => ({
              data: { check_runs: [{ app: { slug: 'github-actions' }, status: 'completed', conclusion: 'success' }] },
            }),
          },
          pulls: { get: async () => ({ data: { labels: [] } }) },
          actions: { listJobsForWorkflowRun: () => {} },
        },
        paginate: async () => [{
          name: 'base-a-test-1-gpu-small / base-a-test-1-gpu-small (0)',
          status: 'completed',
          conclusion: 'failure',
          steps: [{ name: 'Run test', conclusion: 'failure' }],
        }],
      };
      const context = {
        eventName: 'pull_request_target',
        repo: { owner: 'owner', repo: 'repo' },
        sha: 'base',
        runId: 7,
        payload: { pull_request: { number: 42, head: { sha: 'head' }, labels: [] } },
      };
      const core = { info: () => {}, warning: () => {}, setFailed: msg => failures.push(msg) };
      await runAction({ github, context, core });
      assert.deepEqual(failures, [
        'Fail-fast: skipping — root cause job(s): base-a-test-1-gpu-small / base-a-test-1-gpu-small (0)',
      ]);
    } finally {
      if (prevActionPath === undefined) delete process.env.ACTION_PATH;
      else process.env.ACTION_PATH = prevActionPath;
      if (prevWorkspace === undefined) delete process.env.GITHUB_WORKSPACE;
      else process.env.GITHUB_WORKSPACE = prevWorkspace;
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('.ci-prefetch health cascades are filtered while .ci-prefetch maintenance failures remain roots', async () => {
  const cascade = await check({
    jobs: [
      failed('wait-for-base-b', 'Run ./.github/actions/wait-for-jobs'),
      failed('base-b-test-1-gpu-large / base-b-test-1-gpu-large (0)', 'Run ./.ci-prefetch/.github/actions/check-pr-test-health'),
    ],
  });
  assert.deepEqual(cascade.failures, []);

  const maint = await check({
    independentTestJobPrefix: diffusionPrefix,
    jobs: [diffusionJob('diffusion-1-gpu-h100 (0)', 'Run ./.ci-prefetch/.github/actions/check-maintenance')],
  });
  assert.match(maint.failures[0], /diffusion-1-gpu-h100/);
});

test('early-failure cancel observer meta jobs are never treated as root causes', async () => {
  const result = await check({
    failedJobNames: [
      'cancel-on-base-a-failure',
      'cancel-on-base-a-cpu-failure',
      'cancel-on-base-b-failure',
      'cancel-on-diffusion-cpu-failure',
    ],
  });
  assert.deepEqual(result.failures, []);
});
