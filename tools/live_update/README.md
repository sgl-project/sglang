# Live Update for SGLang development

Try a sampler fix on a running model without reloading weights or recapturing graphs.
For a forward or kernel change, keep the workers and rebuild the affected graphs.
Live Update applies edits from your checkout to an isolated server copy.

Use an idle, private server with one trusted writer. **The admin key permits code execution.**
Before editing, read the [editing rules](#editing-rules-for-developers-and-agents)
and [stage defaults](#stage-defaults-for-new-code).

## Installation and ownership

From the **SGLang repository root**, install this optional package in the
same Python 3.12+ environment as SGLang.

```bash
python -m pip install -e ./tools/live_update
```

- Ordinary `sglang serve` and `python -m sglang.launch_server` need no extra
  package. Use `sglang-dev launch` or the existing `--enable-live-update`
  switch to opt in. Both use the same explicit interface.
- SGLang defines the [API 3 lifecycle contract](../../python/sglang/srt/live_update/lifecycle.py),
  wire messages, scheduler interfaces and resource hooks.
- The [development package](sglang_live_update/) runs inside the existing
  processes. It handles observation, source comparison, planning, transactions
  and kernel adapters. [Worker control](sglang_live_update/worker.py),
  [resource checks](sglang_live_update/stages.py) and
  [AllReduce registration](sglang_live_update/all_reduce.py) live here too.
- Install the provider from the same checkout as the engine. The client tracks
  source edits under `python/sglang/`. Changes to `tools/live_update/` take effect
  on the next development server launch with an editable install.

## What can I reuse?

The engine checks the diff and observed execution stages. Before applying its plan, ask
**would a cold start build different state that the next request will read?**

| Plan | Action | Reused resources |
|---|---|---|
| Swap only | Publish source for a later import or a non-executable edit | Running code and resources |
| Runtime | Swap functions and flush managed caches as needed | Processes, weights and CUDA graphs |
| Model Forward | Replace forward or kernel code, rebuild affected backends and recapture graphs | Processes and compatible weights |
| Warm restart | Run `sglang-dev restart` to rebuild workers | HTTP, TokenizerManager and any compatible weight snapshot |
| Full restart | Start a new server from the checkout and initialize a fresh client | Only compatible external resources |

[Weight refresh](#weight-cache) is a separate choice. A live plan cannot guarantee cold-start equivalence.

## Try one edit

Use Python 3.12+, an NVIDIA GPU and an installed SGLang development environment.
Set `MODEL` to a local text checkpoint. Run from the **SGLang Git checkout** on one node
without speculation, LoRA or persistent graph archives. Tensor parallelism is supported.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export LU_STATE="$(mktemp -d)"
sglang-dev launch --model-path "${MODEL:?Set MODEL first}" \
    --host 127.0.0.1 --port "${SGLANG_PORT:-30000}" &
server_pid=$!
```

Once ready, initialize the [client](sglang_live_update/client.py) **before editing**.
Keep the same shell. Each server needs a fresh private `LU_STATE` outside the repo for its snapshot.

```bash
sglang-dev init
sglang_sample() {
    curl -fsS "http://127.0.0.1:${SGLANG_PORT:-30000}/generate" \
        -H 'Content-Type: application/json' \
        -d '{"text":"The capital of France is","return_logprob":true,"sampling_params":{"temperature":0,"max_new_tokens":3}}'
}
sglang_sample
```

In `python/sglang/srt/managers/tokenizer_manager.py`, add the second line to
`TokenizerManager.add_logprob_to_meta_info`.

```diff
         meta_info["output_token_logprobs"] = state.output_token_logprobs
+        meta_info["live_update_probe"] = True
```

1. Run `sglang-dev check`. Expect `Runtime` targeting HTTP. Run `sglang-dev apply`.
2. Run `sglang_sample` twice. Expect `meta_info.live_update_probe` and unchanged token IDs.
3. Run `sglang-dev undo` and repeat the request. The marker should disappear.
   Remove the probe line from the checkout. Stop the server with `kill "$server_pid"`.

## Editing rules for developers and agents

1. **Submit the whole change.** Start with the clearest implementation and include affected callers.
   Plain helpers and trailing optional arguments with immutable defaults often work directly.
   Review the files from `sglang-dev check`. Leave unrelated import cleanup for later.
2. **Reuse existing names.** If a new import of `cdiv` is blocked and the file already uses
   `import sglang.srt.utils.common as common`, try `common.cdiv(tokens, page_size)`.
   Consider a local absolute import only when import timing and side effects can stay equivalent.
3. **Preserve behavior.** Rewrite only if every diagnostic allows `REWRITE`. Recheck the full patch
   after each attempt, at most twice and within the reported limit. Preserve dispatch, validation,
   side effects and kernel ABI. If unsure, keep the original design and follow the restart plan.
4. **Follow state across requests.** A saved function can see new code while a saved result stays old.
   Check cached values, registrations and writes through views of shared buffers. Even with a live
   plan, restart workers for stale worker state or the service for stale frontend or unknown state.
5. **Verify first use and reuse.** Warm a key before editing. Test that key and a new one after apply
   and undo. Exercise the changed branch and graph replay. Remove probes and compare the selected
   revision with an independent cold start using the same requests, batching and prefix reuse,
   with Live Update and Weight Cache off.

**Undo covers the last server revision and client snapshot.** It leaves your checkout intact
and cannot reverse arbitrary writes. Changing `cache.setdefault(key, 2)` to use 3 can leave
old keys at 2. Undo can leave new keys at 3. Invalidate both sets or restart the owner.
If the client reports no changes, stop. Undo could revert an earlier trial.

## Stage defaults for new code

Choose a directory that matches **when the engine uses the code**. Warmup can
miss existing functions on branches it never runs. The same lookup applies to
existing functions, new helpers and functions in new files.

1. Use the function's recorded stages if available.
2. Look up an exact file in [`STAGE_DEFAULTS`](sglang_live_update/contracts.py).
3. Walk up to the nearest mapped directory.

Edit `tools/live_update/sglang_live_update/contracts.py` **before starting the server**.
Rebuild and reinstall if using a wheel.
Paths are relative to `python/sglang/`. End directory keys with `/`. Restart the
server to change the mapping. Keep initialization and persistent state outside
directories you designate for request-only work.

```python
# In contracts.py, after STAGE_DEFAULTS, for an existing team package
STAGE_DEFAULTS["srt/team_tools/"] = Stage.FWD
STAGE_DEFAULTS["srt/team_tools/metrics.py"] = Stage.SERVE
```

For example, extract a normalization helper into `srt/models/_trial_helpers.py`
and import it with `from sglang.srt.models._trial_helpers import _trial_norm`
in the caller. Submit both files together. Place the new file in a package
already loaded by the affected processes. Use plain functions, absolute
imports and available dependencies. Keep top-level initialization out of the
helper. If a new package would be required, use a function in the existing
file when that preserves the behavior.
Run `sglang-dev check` and confirm both files and the expected update level.
Then apply, exercise the changed path, undo and verify the original result.

`FWD` requests graph recapture. `SERVE` normally allows Runtime. Existing graph,
startup and binding checks still apply. New packages, new backend classes,
import-time registration and unmapped new modules may require a restart.
A directory rule cannot refresh weights or reset persistent state.

In the check API, `inferred_stage` is a default and `stages` holds observations.
Each process watches an unobserved installed function until its first Python
entry or removal. This can inform the **next** edit. CUDA Graph replay may
skip the Python call, and one call cannot establish every possible use.

## Inspecting a dormant branch

The planner uses recorded stages and the documented defaults during normal
development. The optional Python analysis API accepts
`plan(changes, records, source_tree=tree, infer_dormant=True, ...)` to follow
calls in loaded modules for a separate review. This analysis can be expensive.
Treat `inferred_stages` as possible uses. It does not change the default HTTP
planner or replace a cold-start check.

Warmup uses CPython monitoring at the engine's lifecycle entry points. Global
events stop after warmup and after each explicit rebuild. During an isolated
graph recapture, repeated calls within the same graph stage only need one
observation. A nested resource stage re-enables observation.

## Tune an idle engine

Use the same initialized client with a synchronized checkout. Send configuration and
source edits separately. For example, start with a 512-token chunk and 16-token pages.

```bash
sglang-dev apply --config '{"chunked_prefill_size":256}'
sglang-dev restart --config '{"context_length":8192,"mem_fraction_static":0.33}'
```

- `apply` accepts only a positive, page-aligned chunk size within the current worker's
  fixed allocation. It clears prefix caches and preserves the previous code undo slot.
- `restart` rebuilds workers from the launch inputs and accumulated settings. The six
  allowed keys are `disable_overlap_schedule`, `chunked_prefill_size`,
  `context_length`, `mem_fraction_static`, `page_size` and `mamba_ssm_dtype`.
  Other keys are rejected. A worker restart retires the code undo slot.
  Use it to grow past the current chunk allocation. Compatible cached weights stay resident.
- Read effective values in `/server_info` under `internal_states`. Top-level flags describe
  startup. Send the previous values to undo tuning. Restart the entire service to reset
  the session. Use the native `/set_internal_state` for `max_running_requests_cap`.

## Weight Cache

Use `--weight-cache-mode off` (default) for a simple trial, `daemon` to reuse weights across
worker restarts, or `client` to attach to an external daemon. Never mutate shared weights in place.
If fresh loading could change tensors, packing or scales, request new weights. For an embedded
daemon run `sglang-dev restart --reload-weights`. For an external daemon stop attached engines,
refresh the producer and reconnect. Honor a full restart if required.

## Running the development tests

Use an environment with SGLang and its test dependencies. From the repository
root, first run the engine tests without the optional package. Then install
the package and run the development tests.

```bash
python -m pytest -q test/registered/unit/live_update
python -m pip install -e ./tools/live_update
python -m pytest -q tools/live_update/tests
```
