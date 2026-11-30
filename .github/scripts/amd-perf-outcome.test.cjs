const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const { mkdtempSync, readFileSync, rmSync, writeFileSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { test } = require('node:test');

const workflow = readFileSync(join(__dirname, '../workflows/nightly-test-amd.yml'), 'utf8');
const reporter = workflow.match(/^ {6}- &report_perf_outcome\n(?:^ {8,}[^\n]*\n)+/m)?.[0];
assert.ok(reporter, 'Missing inline performance reporter');
const script = reporter.split('        run: |\n')[1].replace(/^ {10}/gm, '');

for (const outcome of ['success', 'failure', 'skipped', 'cancelled', '']) {
  test(`report ${outcome || 'missing'} performance outcome without changing tolerance`, () => {
    const dir = mkdtempSync(join(tmpdir(), 'amd-perf-outcome-'));
    try {
      const summary = join(dir, 'summary.md');
      writeFileSync(summary, 'Existing accuracy results\n');
      const result = spawnSync('bash', ['-e', '-o', 'pipefail', '-c', script], {
        encoding: 'utf8',
        env: { ...process.env, TEST_OUTCOME: outcome, GITHUB_STEP_SUMMARY: summary },
      });
      assert.equal(result.status, 0, result.stderr);
      const text = readFileSync(summary, 'utf8');
      assert.match(text, /Existing accuracy results/);
      assert.ok(text.includes(`**${outcome || 'unknown'}**`));
      if (outcome === 'success') {
        assert.doesNotMatch(result.stdout, /::warning::/);
      } else {
        assert.match(result.stdout, /::warning::.*not a passing performance result/);
        assert.doesNotMatch(text, /\*\*success\*\*/);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
}

test('every tolerated nightly performance step reports its pre-tolerance outcome', () => {
  const jobs = workflow.split(/\n(?= {2}[\w-]+:\n)/);
  let checked = 0;
  for (const job of jobs) {
    const steps = job.split(/\n(?= {6}- )/);
    for (const [index, step] of steps.entries()) {
      if (!/^ {8}continue-on-error: true\b/m.test(step) || !/^ {6}- name: Performance Test /m.test(step)) continue;
      const id = step.match(/^ {8}id: ([\w-]+)$/m)?.[1];
      assert.ok(id, `Missing ID for tolerated step in ${job.split('\n')[0]}`);
      const nextStep = steps[index + 1];
      assert.match(nextStep, /^ {6}- [*&]report_perf_outcome\b/m);
      assert.match(reporter, /^ {8}if: always\(\)$/m);
      assert.ok(reporter.includes(`TEST_OUTCOME: \${{ steps.${id}.outcome }}`));
      assert.doesNotMatch(reporter, /^ {8}uses:/m);
      checked++;
    }
  }
  assert.equal(checked, 12);
});
