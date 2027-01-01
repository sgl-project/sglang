"use strict";

const { setTimeout: defaultSleep } = require("node:timers/promises");

async function pollRunJobs({
  github,
  owner,
  repo,
  runId,
  filter,
  pollIntervalSeconds = 60,
  maxWaitMinutes = 240,
  maxConsecutiveErrors = 3,
  maxConsecutiveServerErrors = 15,
  label = "poll-run-jobs",
  onJobs,
  core,
  now = Date.now,
  sleep = defaultSleep,
  log = (msg) => core.info(msg),
}) {
  const deadlineMs = now() + maxWaitMinutes * 60 * 1000;
  let lastEtag = "";
  let lastJobs = null;
  let apiCalls = 0;
  let cachedCalls = 0;
  let consecutiveFailedPolls = 0;

  async function requestPage(perPage, page, headers) {
    const params = { owner, repo, run_id: runId, per_page: perPage, page, headers };
    if (filter) params.filter = filter;
    return github.request("GET /repos/{owner}/{repo}/actions/runs/{run_id}/jobs", params);
  }

  async function fetchAllPages(perPage, headers) {
    const response = await requestPage(perPage, 1, headers);
    apiCalls++;
    const rem = response.headers?.["x-ratelimit-remaining"] || "?";
    const lim = response.headers?.["x-ratelimit-limit"] || "?";
    log(`[rate-limit] ${rem}/${lim} remaining (ETag: ${headers["if-none-match"] ? "sent" : "none"}) | this session: ${apiCalls} paid, ${cachedCalls} free`);
    const jobs = [...response.data.jobs];
    if (response.data.total_count > perPage) {
      // ETag only covers page 1; invalidate so later-page updates are never masked.
      lastEtag = "";
      for (let page = 2; page <= Math.ceil(response.data.total_count / perPage); page++) {
        const pageRes = await requestPage(perPage, page, {});
        jobs.push(...pageRes.data.jobs);
      }
    } else {
      lastEtag = response.headers?.etag || "";
    }
    return jobs;
  }

  async function fetchJobs() {
    const headers = lastEtag ? { "if-none-match": lastEtag } : {};
    try {
      let jobs;
      try {
        jobs = await fetchAllPages(100, headers);
      } catch (err) {
        if (![502, 504].includes(err.status)) throw err;
        log(`[${label}] Jobs listing hit a gateway error; retrying with per_page=30.`);
        lastEtag = "";
        jobs = await fetchAllPages(30, {});
      }
      lastJobs = jobs;
      return { jobs, cached: false };
    } catch (err) {
      if (err.status === 304 && lastJobs) {
        cachedCalls++;
        log(`[rate-limit] 304 Not Modified | this session: ${apiCalls} paid, ${cachedCalls} free`);
        return { jobs: lastJobs, cached: true };
      }
      throw err;
    }
  }

  for (let attempt = 0; ; attempt++) {
    let jobs;
    let cached;
    try {
      ({ jobs, cached } = await fetchJobs());
      consecutiveFailedPolls = 0;
    } catch (err) {
      consecutiveFailedPolls++;
      const serverError = !err.status || err.status >= 500;
      const maxFailed = serverError ? maxConsecutiveServerErrors : maxConsecutiveErrors;
      core.warning(
        `[${label}] jobs API poll #${attempt + 1} failed ` +
          `(${consecutiveFailedPolls}/${maxFailed} consecutive failed polls): ${err.message}`
      );
      if (consecutiveFailedPolls >= maxFailed) {
        return { status: "error", consecutiveFailedPolls, error: err };
      }
      const currentMs = now();
      const remainingMs = deadlineMs - currentMs;
      if (remainingMs <= 0) return { status: "timeout" };
      let sleepMs = Math.min(pollIntervalSeconds * 1000, remainingMs);
      const headers = err.response?.headers;
      const resetMs = Number(headers?.["x-ratelimit-reset"]) * 1000;
      if (
        [403, 429].includes(err.status) &&
        headers?.["x-ratelimit-remaining"] === "0" &&
        Number.isSafeInteger(resetMs) &&
        resetMs > currentMs &&
        resetMs + 1000 < deadlineMs
      ) {
        sleepMs = Math.max(sleepMs, resetMs + 1000 - currentMs);
      }
      log(`Waiting ${Math.ceil(sleepMs / 1000)}s... (attempt ${attempt + 1}, ${Math.ceil(remainingMs / 60000)} min left of ${maxWaitMinutes})`);
      await sleep(sleepMs);
      continue;
    }

    const done = await onJobs({ jobs, cached, attempt });
    if (done !== undefined) return done;

    const remainingMs = deadlineMs - now();
    if (remainingMs <= 0) return { status: "timeout" };
    const sleepMs = Math.min(pollIntervalSeconds * 1000, remainingMs);
    log(`Waiting ${Math.ceil(sleepMs / 1000)}s... (attempt ${attempt + 1}, ${Math.ceil(remainingMs / 60000)} min left of ${maxWaitMinutes})`);
    await sleep(sleepMs);
  }
}

module.exports = { pollRunJobs };
