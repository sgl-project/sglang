const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');

const yaml = fs.readFileSync(path.join(__dirname, 'action.yml'), 'utf8');
const script = yaml.split('        script: |\n')[1]
  .split('\n').map(line => line.replace(/^          /, '')).join('\n');
const WORKSPACE = path.join(__dirname, '..', '..', '..');
const run = new (Object.getPrototypeOf(async function () {}).constructor)(
  'github', 'context', 'core', 'process', 'require', 'Date', 'setTimeout', 'console', script,
);

const prefix = 'base-b-test-1-gpu-small';
const job = (name, conclusion = 'success', status = 'completed') => ({ name, status, conclusion });
const helper = (conclusion = 'skipped', status = 'completed') =>
  job(`${prefix} / nvidia-checks`, conclusion, status);
const shard = (partition, conclusion = 'success', status = 'completed') =>
  job(`${prefix} / ${prefix} (${partition})`, conclusion, status);

async function check({ jobs = [], snapshots = [jobs], expectedCount = 3,
  specs = [{ prefix, expected_count: expectedCount }] } = {}) {
  const outputs = {};
  const failures = [];
  let jobReads = 0;
  let now = 0;
  const github = {
    rest: { pulls: { get: async () => ({ data: { labels: [] } }) } },
    request: async (route, params) => {
      assert.equal(route, 'GET /repos/{owner}/{repo}/actions/runs/{run_id}/jobs');
      assert.equal(params.run_id, 1);
      const snapshot = snapshots[Math.min(jobReads++, snapshots.length - 1)];
      return { headers: {}, data: { jobs: snapshot, total_count: snapshot.length } };
    },
  };
  await run(github, {
    repo: { owner: 'owner', repo: 'repo' }, runId: 1,
    payload: { pull_request: { number: 42 } },
  }, {
    setOutput: (name, value) => { outputs[name] = value; },
    setFailed: message => failures.push(message), warning: () => {},
  }, { env: {
    GITHUB_WORKSPACE: WORKSPACE, INPUT_STAGE_NAME: 'base-b', INPUT_JOBS: JSON.stringify(specs),
    INPUT_MAX_WAIT_MINUTES: '2', INPUT_POLL_INTERVAL_SECONDS: '60', INPUT_FAIL_ON_TIMEOUT: 'true',
  } }, require, { now: () => now }, (resolve, ms) => {
    now += ms;
    resolve();
  }, { log: () => {} });
  return { result: outputs.result, failures, jobReads };
}

function assertWaiting(result) {
  assert.equal(result.result, 'timeout');
  assert.deepEqual(result.failures, ['Timeout waiting for base-b jobs']);
  assert.equal(result.jobReads, 3);
}

for (const expectedCount of [1, 3]) {
  for (const conclusion of ['skipped', 'success']) {
    test(`${conclusion} helper alone cannot satisfy ${expectedCount} expected shards`, async () => {
      assertWaiting(await check({ expectedCount, jobs: [helper(conclusion)] }));
    });
  }

  test(`a queued shard keeps ${expectedCount} expected shards waiting`, async () => {
    const jobs = Array.from({ length: expectedCount }, (_, i) => shard(i));
    jobs[expectedCount - 1] = shard(expectedCount - 1, null, 'queued');
    assertWaiting(await check({ expectedCount, jobs: [helper(), ...jobs] }));
  });

  test(`all ${expectedCount} producer shards pass alongside the helper`, async () => {
    const jobs = [helper(), ...Array.from({ length: expectedCount }, (_, i) => shard(i))];
    assert.deepEqual(await check({ expectedCount, jobs }),
      { result: 'success', failures: [], jobReads: 1 });
  });

  for (const conclusion of ['failure', 'cancelled']) {
    test(`a ${conclusion} producer still fails the ${expectedCount}-shard gate`, async () => {
      const failed = shard(0, conclusion);
      assert.deepEqual(await check({ expectedCount, jobs: [helper(), failed] }), {
        result: 'failure', failures: [`base-b jobs failed: ${failed.name}`], jobReads: 1,
      });
    });
  }
}

for (const conclusion of ['skipped', 'success']) {
  test(`${conclusion} helper cannot replace the missing third shard`, async () => {
    assertWaiting(await check({ jobs: [helper(conclusion), shard(0), shard(1)] }));
  });
}

test('a completed CPU suite and skipped GPU helper cannot release the next stage', async () => {
  const cpu = 'base-b-test-cpu';
  assertWaiting(await check({ jobs: [job(`${cpu} / ${cpu} (0)`), helper()], specs: [
    { prefix: cpu, expected_count: 1 }, { prefix, expected_count: 1 },
  ] }));
});

test('the gate waits for producer appearance and completion after the helper', async () => {
  assert.deepEqual(await check({ expectedCount: 1, snapshots: [
    [helper()], [helper(), shard(0, null, 'queued')], [helper(), shard(0)],
  ] }), { result: 'success', failures: [], jobReads: 3 });
});

for (const suffix of ['', ' / test', ` / ${prefix}`,
  ' / test (${{ matrix.partition }})', ' (${{ matrix.partition }})']) {
  test(`a legitimate unexpanded producer skip still satisfies its matrix: ${suffix || 'bare'}`, async () => {
    assert.deepEqual(await check({ jobs: [helper(), job(prefix + suffix, 'skipped')] }),
      { result: 'success', failures: [], jobReads: 1 });
  });
}

test('one expanded skipped producer does not stand in for missing shards', async () => {
  assertWaiting(await check({ jobs: [helper(), shard(0, 'skipped')] }));
});

for (const conclusion of ['failure', 'cancelled']) {
  test(`a ${conclusion} helper still fails even when producer shards pass`, async () => {
    const failed = helper(conclusion);
    assert.deepEqual(await check({ jobs: [failed, shard(0), shard(1), shard(2)] }), {
      result: 'failure', failures: [`base-b jobs failed: ${failed.name}`], jobReads: 1,
    });
  });
}

test('a queued helper is not an additional producer after all shards pass', async () => {
  assert.deepEqual(await check({ jobs: [helper(null, 'queued'), shard(0), shard(1), shard(2)] }),
    { result: 'success', failures: [], jobReads: 1 });
});

test('an exact-name spec can still wait explicitly for the helper', async () => {
  assert.deepEqual(await check({ specs: [helper().name], jobs: [helper()] }),
    { result: 'success', failures: [], jobReads: 1 });
  assertWaiting(await check({ specs: [helper().name], jobs: [helper(null, 'queued')] }));
});

test('a similarly named producer is not excluded as the helper', async () => {
  assert.deepEqual(await check({ jobs: [job(`${prefix} / nvidia-checks-test`, 'skipped')] }),
    { result: 'success', failures: [], jobReads: 1 });
});

for (const calledJob of ['', ` / ${prefix}`]) {
  test(`callers without helpers still wait for every shard: ${calledJob || 'inline'}`, async () => {
    const jobs = [0, 1, 2].map(i => job(`${prefix}${calledJob} (${i})`));
    assertWaiting(await check({ jobs: jobs.slice(0, 2) }));
    assert.deepEqual(await check({ jobs }), { result: 'success', failures: [], jobReads: 1 });
  });
}

test('non-blocking jobs do not fail the stage ordering gate', async () => {
  const h20 = 'base-c-test-8-gpu-h20';
  assert.deepEqual(await check({
    specs: [
      { prefix, expected_count: 1 },
      { prefix: h20, expected_count: 1 },
    ],
    jobs: [
      shard(0, 'success'),
      job(`${h20} / ${h20} (0)`, 'failure'),
    ],
  }), { result: 'success', failures: [], jobReads: 1 });
});
