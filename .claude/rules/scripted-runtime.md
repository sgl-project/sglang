---
paths:
  - "python/sglang/test/scripted_runtime/**"
  - "python/sglang/test/scripted_runtime*.py"
  - "test/**/*scripted*.py"
  - "test/**/scripted_runtime/**/*.py"
---

# Scripted Runtime Rules

Applies to the SGLang scripted runtime harness and scripted tests.

## When to Add a Harness API

Tests read `r.req.*` and `t._scheduler.*` directly -- there is no encapsulation boundary. A thin wrapper buys zero isolation and only grows the surface.

Add an API only if it does real work:

1. **Control primitive** -- drives the engine through a real path (`start_req`, `pause_generation`, `abort`, `evict_radix`, `exhaust_kv`). Reuse the real path; never hand-mutate state.
2. **Hook-backed** -- value cannot be read from a snapshot; accumulate via `scheduler_hook.on_run_batch` or the recv proxy (`chunks_done`). Read-only; never monkey-patch; never add `*_count` to `srt/`.
3. **Multi-structure derivation, widely reused** -- scans `chunked_req` + `waiting_queue` + `running_batch` + `last_batch` (`is_idle`, `status`, `batch_composition`).

Otherwise, read `r.req.X` / `t._scheduler.X` in the test and inline single-use accessors.

Never:

- Weaken an assertion to fit a missing probe.
- Probe implementation details ("field non-None", "which branch ran") -- assert the consequence.

## Driving Engine-Self-Driven Behavior

Never synchronously call a scheduler private method (e.g. `scheduler._abort_on_waiting_timeout()`) from the harness or test -- it runs at the wrong loop phase, bypasses the ordered `recv_requests` -> `process_input_requests` injection, and can fire in states the real loop never reaches (e.g. while paused). For sweeps the engine runs itself (timeout/idle), enable the config/env and advance the loop with `yield`.
