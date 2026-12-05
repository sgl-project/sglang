// AMD runner maintenance switch for the AMD PR workflows, driven by an issue.
//
// While the issue is open, its body line `MAINTENANCE_RUNNERS: a, b` lists
// the runner labels under maintenance and an optional `MESSAGE: ...` line
// says why. Any label works. The amd-runner-maintenance workflow calls
// resolveMaintenance() once per run; each GPU job on a listed label runs on
// ubuntu-latest instead and calls failInMaintenance() through
// .github/actions/amd-runner-maintenance, so it fails at once instead of
// queueing for a runner that will not come.

const MAINTENANCE_ISSUE = 54979;

function directive(body, name) {
  const re = new RegExp(`^\\s*\`?${name}\`?\\s*[:=]\\s*(.*)$`, 'i');
  const line = body.split('\n').map(l => l.match(re)).find(Boolean);
  return line ? line[1].replace(/`/g, '').trim() : '';
}

// Returns { runners: [...labels], message, issueUrl }; runners is empty when
// the issue is closed, or when it cannot be read (fail open). Labels are
// lowercased, as GitHub's contains() ignores case.
async function readMaintenance(github, context, core) {
  const { owner, repo } = context.repo;
  const issueUrl = `https://github.com/${owner}/${repo}/issues/${MAINTENANCE_ISSUE}`;
  let issue;
  try {
    ({ data: issue } = await github.rest.issues.get({ owner, repo, issue_number: MAINTENANCE_ISSUE }));
  } catch (e) {
    core.warning(`Could not read runner maintenance issue #${MAINTENANCE_ISSUE} (${e.status ?? e.message}); assuming no runner is in maintenance.`);
    return { runners: [], message: '', issueUrl, readFailed: true };
  }
  if (issue.state !== 'open') {
    return { runners: [], message: '', issueUrl };
  }
  const body = (issue.body || '').replace(/\r/g, '');
  const runners = directive(body, 'MAINTENANCE_RUNNERS').split(/[\s,]+/).filter(Boolean)
    .map(r => r.toLowerCase());
  return { runners, message: directive(body, 'MESSAGE'), issueUrl };
}

async function resolveMaintenance(github, context, core) {
  const { runners, message, issueUrl } = await readMaintenance(github, context, core);
  // Wrapped in commas so a job can match its label with contains(',label,').
  core.setOutput('runners', runners.length ? `,${runners.join(',')},` : '');
  if (runners.length) {
    core.warning(
      `AMD runners in maintenance: ${runners.join(', ')}. Jobs on them fail at once. ` +
      `${message ? message + ' ' : ''}See ${issueUrl}`,
      { title: 'AMD runner maintenance' },
    );
  } else {
    core.info('No AMD runner is in maintenance.');
  }
}

async function failInMaintenance(github, context, core, label) {
  // Read the issue again: runs-on used the list read at the
  // start of the first attempt, which a later stage or a "Re-run failed jobs"
  // (also /rerun-failed-ci) still uses after the issue changed.
  const now = await readMaintenance(github, context, core);
  const lines = now.readFailed || now.runners.includes(label.toLowerCase())
    ? [
        '## ⚠️ AMD runner in maintenance',
        `This job runs on \`${label}\`, which is in maintenance, so it was not queued.`,
        ...(now.message ? ['', now.message] : []),
        '',
        `Follow ${now.issueUrl} for status. When the maintenance ends, use **Re-run all jobs** or push a new commit; re-running only the failed jobs (or \`/rerun-failed-ci\`) fails again.`,
      ]
    : [
        '## AMD runner maintenance has ended',
        `\`${label}\` was in maintenance when this run started and is not any more.`,
        'Use **Re-run all jobs** or push a new commit; re-running only the failed jobs (or `/rerun-failed-ci`) keeps the old maintenance list and fails again.',
      ];
  await core.summary.addRaw(lines.join('\n') + '\n').write();
  core.setFailed(lines.join('\n'));
}

module.exports = { resolveMaintenance, failInMaintenance };
