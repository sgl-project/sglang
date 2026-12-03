// SPDX-License-Identifier: Apache-2.0
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const approved = require("./ppu_approval.cjs");
const {buildBody} = require("../../../.github/scripts/pr-check-comment.cjs");

const ROOT = path.resolve(__dirname, "../../..");

const head = "a".repeat(40);
const other = "b".repeat(40);
const yuheSha = "c".repeat(40);
const base = "release/v0.5.23";

function fixture(label = "run-ci-ppu") {
  const repo = {owner: "t-head", repo: "sglang-for-sail", defaultBranch: "main"};
  const pr = {
    number: 268, state: "open", draft: false, base: {ref: base},
    head: {sha: head, ref: "feature/topic", repo: {id: 123, owner: {login: "contributor"}, name: "fork"}},
    labels: [{name: label}],
  };
  const context = {
    repo: {owner: repo.owner, repo: repo.repo},
    eventName: "pull_request_target", actor: "github-actions[bot]",
    ref: "refs/heads/" + base, sha: other,
    payload: {action: "synchronize", pull_request: structuredClone(pr)},
  };
  const timeline = [{
    event: "labeled", label: {name: label}, actor: {login: "maintainer"},
    created_at: "2026-11-20T10:01:00Z",
  }];
  const change = {after: head, ref: "refs/heads/feature/topic", timestamp: "2026-11-20T10:00:00Z"};
  const branchActivity = {
    "refs/heads/sail_ci_cd": {after: other, ref: "refs/heads/sail_ci_cd", actor: {login: "maintainer"}},
    "refs/heads/yuhe/v1.0.0": {after: yuheSha, ref: "refs/heads/yuhe/v1.0.0", actor: {login: "maintainer"}},
  };
  const github = {
    rest: {
      pulls: {get: async () => ({data: pr})},
      issues: {listEventsForTimeline: Symbol("timeline")},
      repos: {
        get: async () => ({data: {default_branch: repo.defaultBranch}}),
        getCollaboratorPermissionLevel: async ({username}) => ({
          data: {permission: username === "maintainer" ? "maintain" : "triage"},
        }),
        getBranch: async ({branch}) => ({
          data: {
            name: branch,
            protected: branch === base || branch === "release/v1.0.0",
            commit: {sha: branch === "yuhe/v1.0.0" ? yuheSha : head},
          },
        }),
        listBranches: Symbol("listBranches"),
      },
    },
    paginate: async (route, args) => {
      if (route === github.rest.repos.listBranches) {
        assert.deepEqual(args, {owner: repo.owner, repo: repo.repo, protected: true, per_page: 100});
        return [
          {name: "main", protected: true, commit: {sha: other}},
          {name: base, protected: true, commit: {sha: head}},
          {name: "release/v1.0.0", protected: true, commit: {sha: head}},
        ];
      }
      assert.equal(route, github.rest.issues.listEventsForTimeline);
      assert.deepEqual(args, {owner: repo.owner, repo: repo.repo, issue_number: 268, per_page: 100});
      return timeline;
    },
    request: async (route, args) => {
      assert.equal(route, "GET /repos/{owner}/{repo}/activity");
      if (args.owner === repo.owner && args.repo === repo.repo && branchActivity[args.ref]) {
        return {data: [branchActivity[args.ref]]};
      }
      assert.deepEqual(args, {
        owner: "contributor", repo: "fork", ref: "refs/heads/feature/topic",
        direction: "desc", per_page: 1,
      });
      return {data: [change]};
    },
  };
  return {github, context, label, pr, timeline, change, repo, branchActivity};
}

test("the same approved SHA works for either label notification and bot reruns", async () => {
  for (const label of ["run-ci-ppu", "run-ci-ppu-nightly"]) {
    const f = fixture(label);
    for (const notification of ["run-ci", label]) {
      f.context.payload.action = "labeled";
      f.context.payload.label = {name: notification};
      assert.equal(await approved(f), true);
    }
    f.context.payload.action = "synchronize";
    delete f.context.payload.label;
    assert.equal(await approved(f), true);
  }
});

test("reject stale, missing and withdrawn approvals", async () => {
  for (const update of [
    f => { f.pr.draft = true; },
    f => { f.pr.state = "closed"; },
    f => { f.pr.labels = [{name: "run-ci"}]; },
    f => { f.pr.labels.pop(); },
    f => { f.pr.base.ref = "main"; },
    f => { f.pr.head.sha = other; },
    f => { f.pr.head.repo.id++; },
    f => { f.ref = other; },
    f => { f.change.after = other; },
    f => { f.change.timestamp = f.timeline[0].created_at; },
    f => { f.change.timestamp = "2026-11-21T00:00:00Z"; },
    f => { f.change.timestamp = null; },
    f => { f.timeline.length = 0; },
    f => { f.timeline.push({...f.timeline[0], event: "unlabeled"}); },
    f => { f.timeline.push({...f.timeline[0], actor: {login: "contributor"}}); },
  ]) {
    const f = fixture();
    update(f);
    assert.equal(await approved(f), false, String(update));
  }
});

test("same-repo dispatch binds the tested revision and checks both actors", async t => {
  const f = fixture();
  f.context.eventName = "workflow_dispatch";
  f.context.ref = "refs/heads/validation";
  f.context.sha = head;
  f.context.actor = "maintainer";
  // Node's test runner isolates this file's process.
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
  });
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  assert.equal(await approved({...f, ref: head}), true);
  assert.equal(await approved({...f, ref: other}), false);
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.equal(await approved(f), false);
  f.context.actor = "contributor";
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  assert.equal(await approved(f), false);
});

test("a protected main schedule can call the protected release workflow", async t => {
  const f = fixture();
  const original = process.env.GITHUB_REF_PROTECTED;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = original;
  });
  f.context.ref = "refs/heads/main";
  f.context.eventName = "schedule";
  process.env.GITHUB_REF_PROTECTED = "true";
  assert.equal(await approved({...f, ref: base}), true);
  assert.equal(await approved({...f, ref: "release/unprotected"}), false);
  f.context.eventName = "push";
  assert.equal(await approved({...f, ref: f.context.sha}), true);
  assert.equal(await approved({...f, ref: base}), false);
  process.env.GITHUB_REF_PROTECTED = "false";
  assert.equal(await approved(f), false);
  for (const eventName of ["issue_comment", "pull_request", "workflow_run"]) {
    f.context.eventName = eventName;
    assert.equal(await approved(f), false);
  }
});

test("default branch sail_ci_cd schedule can call yuhe/v1.0.0 and protected release branches", async t => {
  const f = fixture("run-ci-ppu-nightly");
  const original = process.env.GITHUB_REF_PROTECTED;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = original;
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.eventName = "schedule";
  process.env.GITHUB_REF_PROTECTED = "false";
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), true);
  assert.equal(await approved({...f, ref: "release/v1.0.0"}), true);
  assert.equal(await approved({...f, ref: "release/unprotected"}), false);
  assert.equal(await approved({...f, ref: "feature/untrusted"}), false);

  // Reject when sail_ci_cd is not the repository default branch.
  f.repo.defaultBranch = "main";
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), false);
  f.repo.defaultBranch = "sail_ci_cd";

  // Reject when yuhe/v1.0.0 activity actor lacks write access or SHA mismatches.
  f.branchActivity["refs/heads/yuhe/v1.0.0"].actor.login = "contributor";
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), false);
  f.branchActivity["refs/heads/yuhe/v1.0.0"].actor.login = "maintainer";
  f.branchActivity["refs/heads/yuhe/v1.0.0"].after = head;
  assert.equal(await approved({...f, ref: "yuhe/v1.0.0"}), false);
});

test("resolve returns pinned target SHA and admits nested schedule SHA but rejects unapproved SHA", async t => {
  const f = fixture("run-ci-ppu");
  const original = process.env.GITHUB_REF_PROTECTED;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_REF_PROTECTED;
    else process.env.GITHUB_REF_PROTECTED = original;
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.eventName = "schedule";
  process.env.GITHUB_REF_PROTECTED = "false";

  const parentGate = await approved.resolve({...f, ref: "yuhe/v1.0.0"});
  assert.deepEqual(parentGate, {approved: true, sha: yuheSha});
  const nestedGate = await approved.resolve({...f, ref: parentGate.sha});
  assert.deepEqual(nestedGate, {approved: true, sha: yuheSha});

  const releaseGate = await approved.resolve({...f, ref: "release/v1.0.0"});
  assert.deepEqual(releaseGate, {approved: true, sha: head});
  const nestedReleaseGate = await approved.resolve({...f, ref: releaseGate.sha});
  assert.deepEqual(nestedReleaseGate, {approved: true, sha: head});

  // Unapproved 40-char SHA must fail closed.
  const unapprovedSha = "d".repeat(40);
  assert.deepEqual(await approved.resolve({...f, ref: unapprovedSha}), {approved: false, sha: ""});
});

test("default branch sail_ci_cd workflow_dispatch can target yuhe/v1.0.0 and protected release branches for write actors only", async t => {
  const f = fixture("run-ci-ppu-nightly");
  const original = process.env.GITHUB_TRIGGERING_ACTOR;
  t.after(() => {
    if (original === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = original;
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.eventName = "workflow_dispatch";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.sha = other;
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";

  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: true,
    sha: yuheSha,
  });
  assert.deepEqual(await approved.resolve({...f, ref: "release/v1.0.0"}), {
    approved: true,
    sha: head,
  });
  assert.deepEqual(await approved.resolve({...f, ref: "feature/untrusted"}), {
    approved: false,
    sha: "",
  });
  assert.deepEqual(await approved.resolve({...f, ref: "d".repeat(40)}), {
    approved: false,
    sha: "",
  });

  // Non-default branch dispatch cannot cross-target yuhe/v1.0.0.
  f.repo.defaultBranch = "main";
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });
  f.repo.defaultBranch = "sail_ci_cd";

  // Unauthorized actor or triggering actor must be denied.
  f.context.actor = "contributor";
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });
});

test("allowlisted GitHub App bots can dispatch trusted release targets without weakening PR or feature-branch gates", async t => {
  const f = fixture("run-ci-ppu-nightly");
  const originalActor = process.env.GITHUB_TRIGGERING_ACTOR;
  const originalBots = process.env.PPU_CI_ALLOWED_DISPATCH_BOTS;
  t.after(() => {
    if (originalActor === undefined) delete process.env.GITHUB_TRIGGERING_ACTOR;
    else process.env.GITHUB_TRIGGERING_ACTOR = originalActor;
    if (originalBots === undefined) delete process.env.PPU_CI_ALLOWED_DISPATCH_BOTS;
    else process.env.PPU_CI_ALLOWED_DISPATCH_BOTS = originalBots;
  });

  const bot = "trusted-devops-app[bot]";
  // GitHub collaborator permission API returns none/404 for GitHub App bots.
  f.github.rest.repos.getCollaboratorPermissionLevel = async ({username}) => ({
    data: {permission: username === "maintainer" ? "maintain" : "none"},
  });
  f.repo.defaultBranch = "sail_ci_cd";
  f.context.eventName = "workflow_dispatch";
  f.context.ref = "refs/heads/sail_ci_cd";
  f.context.sha = other;
  f.context.actor = bot;
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  delete process.env.PPU_CI_ALLOWED_DISPATCH_BOTS;

  // Denied by default when not allowlisted.
  assert.deepEqual(await approved.resolve({...f, ref: "yuhe/v1.0.0"}), {
    approved: false,
    sha: "",
  });

  // Allowed for cross-branch trusted target when explicitly allowlisted (case-insensitive).
  const allowlist = ` ${bot.toUpperCase()} , contributor , * `;
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: yuheSha},
  );
  assert.deepEqual(
    await approved.resolve({...f, ref: "release/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: head},
  );
  // Still denied for untrusted cross-branch target.
  assert.deepEqual(
    await approved.resolve({...f, ref: "feature/untrusted", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Maintainer rerun of bot-triggered dispatch succeeds; non-write user rerun fails.
  process.env.GITHUB_TRIGGERING_ACTOR = "maintainer";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: true, sha: yuheSha},
  );
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Non-[bot] entries or wildcards in allowlist must never grant access to humans or unknown bots.
  f.context.actor = "contributor";
  process.env.GITHUB_TRIGGERING_ACTOR = "contributor";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  f.context.actor = "unknown-app[bot]";
  process.env.GITHUB_TRIGGERING_ACTOR = "unknown-app[bot]";
  assert.deepEqual(
    await approved.resolve({...f, ref: "yuhe/v1.0.0", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );

  // Allowlisted bot dispatching directly (ownRef) is permitted on trusted yuhe/v1.0.0
  // and protected release/* branches, but denied on non-release branches even if protected.
  f.context.actor = bot;
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  f.context.ref = "refs/heads/yuhe/v1.0.0";
  f.context.sha = yuheSha;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: true, sha: yuheSha},
  );
  f.context.ref = "refs/heads/release/v1.0.0";
  f.context.sha = head;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: true, sha: head},
  );
  f.context.ref = "refs/heads/feature/untrusted";
  f.context.sha = head;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  const origGetBranch = f.github.rest.repos.getBranch;
  f.github.rest.repos.getBranch = async ({branch}) => ({
    data: {name: branch, protected: true, commit: {sha: head}},
  });
  f.context.ref = "refs/heads/feature/protected-topic";
  f.context.sha = head;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  f.context.actor = "maintainer";
  process.env.GITHUB_TRIGGERING_ACTOR = bot;
  assert.deepEqual(
    await approved.resolve({...f, ref: "", allowedDispatchBots: allowlist}),
    {approved: false, sha: ""},
  );
  f.github.rest.repos.getBranch = origGetBranch;

  // pull_request_target must never accept bot labels even when bot is in dispatch allowlist.
  const prFixture = fixture("run-ci-ppu");
  prFixture.timeline[0].actor.login = bot;
  prFixture.github.rest.repos.getCollaboratorPermissionLevel = async () => ({
    data: {permission: "none"},
  });
  process.env.PPU_CI_ALLOWED_DISPATCH_BOTS = bot;
  assert.deepEqual(await approved.resolve({...prFixture, allowedDispatchBots: bot}), {
    approved: false,
    sha: "",
  });
});

test("PPU approval works with workload label alone and preserves dual-label compatibility", async () => {
  for (const label of ["run-ci-ppu", "run-ci-ppu-nightly"]) {
    const single = fixture(label);
    assert.deepEqual(await approved.resolve(single), {approved: true, sha: head});

    const dual = fixture(label);
    dual.pr.labels = [{name: "run-ci"}, {name: label}];
    assert.deepEqual(await approved.resolve(dual), {approved: true, sha: head});

    const runCiOnly = fixture(label);
    runCiOnly.pr.labels = [{name: "run-ci"}];
    assert.equal(await approved(runCiOnly), false);
  }
});

test("two-event workflow routing ignores subsequent run-ci labeling on release/v0.5.23", () => {
  const prWorkflow = fs.readFileSync(path.join(ROOT, ".github/workflows/pr-test-ppu.yml"), "utf8");
  const nightlyWorkflow = fs.readFileSync(path.join(ROOT, ".github/workflows/nightly-test-ppu.yml"), "utf8");

  assert.doesNotMatch(prWorkflow, /\["run-ci","run-ci-ppu"\]/);
  assert.match(prWorkflow, /contains\(fromJSON\('\["run-ci-ppu"\]'\), github\.event\.label\.name\)/);
  assert.doesNotMatch(nightlyWorkflow, /\["run-ci","run-ci-ppu-nightly"\]/);
  assert.match(nightlyWorkflow, /contains\(fromJSON\('\["run-ci-ppu-nightly"\]'\), github\.event\.label\.name\)/);
});

test("pr-check-comment appends PPU run-ci-ppu guidance only for PPU target branches on t-head/sglang-for-sail", async () => {
  const failed = [{
    check: {name: "Lint", quoteErrors: false, hint: "Run pre-commit locally."},
    run: {id: 101, html_url: "https://github.com/t-head/sglang-for-sail/actions/runs/101"},
  }];
  for (const pr of [
    {base: {ref: "release/v1.0.0"}},
    {base: {ref: "feat/child"}, stack: {base: {ref: "release/v0.5.23"}}},
  ]) {
    const theadBody = await buildBody(
      {},
      {repo: {owner: "t-head", repo: "sglang-for-sail"}},
      head,
      failed,
      pr,
    );
    assert.match(theadBody, /apply the `run-ci-ppu` label only/);
    assert.match(theadBody, /do not add `run-ci`/);
  }

  for (const pr of [{base: {ref: "sail_ci_cd"}}, {base: {ref: "main"}}, null]) {
    const nonPpuBody = await buildBody(
      {},
      {repo: {owner: "t-head", repo: "sglang-for-sail"}},
      head,
      failed,
      pr,
    );
    assert.doesNotMatch(nonPpuBody, /run-ci-ppu/);
  }

  const upstreamBody = await buildBody(
    {},
    {repo: {owner: "sgl-project", repo: "sglang"}},
    head,
    failed,
    {base: {ref: "release/v0.5.23"}},
  );
  assert.doesNotMatch(upstreamBody, /run-ci-ppu/);
});
