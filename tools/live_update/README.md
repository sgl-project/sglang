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
  the HTTP request format, scheduler interfaces and resource hooks.
- The [development package](sglang_live_update/) runs inside the existing
  processes. It handles observation, source comparison, planning, transactions
  and kernel adapters. [Worker control](sglang_live_update/worker.py),
  [resource checks](sglang_live_update/stages.py) and
  [AllReduce registration](sglang_live_update/all_reduce.py) live here too.
- In the isolated development server, the tool registers its [worker messages](sglang_live_update/ipc.py)
  with SGLang's IPC decoder and dispatchers. An after-hook selects the rollback-aware
  communicator only when SGLang selects CUDA CustomAllReduceV2. No global plugin
  installation or extra launch flag is needed.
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

## Warm up the workload you edit

On the first launch of a development text server, Live Update sends a few
short, non-streaming greedy requests to observe Chat, batched Completions,
prefix reuse and scoring. Each example generates one token per prompt.
The batch primes a prefix for the next request. Only the native scoring
requests ask for log probabilities. Use a custom example for OpenAI top-k
output scores, sampling penalties or streaming. Live Update skips Chat
without a template and prefix reuse without Radix Cache. The chunking
probe uses the configured chunk size plus
32 tokens only if the prompt fits within 1,024 tokens, the input limit and
the request budget with 16 tokens to spare.

The built-in HTTP examples are optional. A failed request logs a warning.
They share a five-second request budget. In-flight cleanup can take longer.
A short greedy check scores three input and two output tokens, then flushes
the prefix cache. This check and worker validation must succeed before edits
are accepted. Replacement workers repeat only the short check.
`--skip-server-warmup` skips all these requests.

Set `LU_WARMUP_FILE` to a JSON file to replace the built-in HTTP examples
with small requests from your own tests. Use `[]` for the short check alone.
A failed custom request stops Live Update startup so a broken test is visible.
For example, save this as `warmup.json`.

```json
[
  {"path": "/v1/completions", "body": {"prompt": "A prime number is", "temperature": 0, "max_tokens": 3}},
  {"path": "/generate", "body": {"text": "Explain prefix caching.", "sampling_params": {"temperature": 0, "max_new_tokens": 3}, "return_logprob": true}}
]
```

```bash
LU_WARMUP_FILE="$PWD/warmup.json" sglang-dev launch --model-path "$MODEL" --host 127.0.0.1
```

The server sends the requests in order to its own `/generate`,
`/v1/completions` or `/v1/chat/completions` endpoints during initial startup.
It uses the served model for omitted OpenAI model names. Use trusted text inputs
and small token limits. Custom requests can compile kernels or consume RNG
state. They run once at launch. Live Update waits for HTTP cleanup, including
streaming background tasks, before accepting the first edit. A worker restart
runs only the short scoring probe. Check the plan again after a restart.

## Stage defaults for new code

Use directories with a stable lifecycle. A new subdirectory inherits the nearest
mapped parent. If a change introduces initialization, registration, persistent
state or weight generation into a request or forward path, restart the owner
and explicitly refresh any incompatible weights. Test session edits with no
sessions that need to survive the update.

For ordinary functions in loaded modules, structural and binding checks still apply.

1. Use recorded execution stages when available.
2. Treat unobserved initialization and loading names such as `_init_*`, `create_*`
   and `weight_loader*` as startup work. A request helper with such a name can
   need a restart if warmup missed it.
3. Check the exact file in [`STAGE_DEFAULTS`](sglang_live_update/contracts.py),
   then walk up to the nearest mapped directory. In the quantization subtree,
   forward and supported apply methods are eligible for forward updates.
4. For startup work or a missing default, restart workers when only workers or
   the detokenizer loaded the module. Restart the service if HTTP loaded it too.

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
After warmup, ordinary requests do not record previously unseen functions
automatically. A successful swap can arm a local probe for an installed function
until its first Python entry or removal. The result can inform the **next** edit. CUDA Graph replay may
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

Submit settings separately from source edits. Run `check` first. Use `apply`
for Runtime or Model Forward, and `restart` for warm restart. The examples
assume a fixed 512-token chunk allocation and 16-token pages.

```bash
sglang-dev check --config '{"chunked_prefill_size":256}'
sglang-dev apply --config '{"chunked_prefill_size":256}'
sglang-dev check --config '{"max_running_requests":12}'
sglang-dev restart --config '{"max_running_requests":12}'

# With decode shapes through 16 and prefill shapes through 512 at worker launch
sglang-dev check --config '{"cuda_graph_max_bs_decode":8}'
sglang-dev apply --config '{"cuda_graph_max_bs_decode":8}'  # after a Model Forward result
```

The check resolves the proposed launch settings without stopping workers or
consuming the undo slot. It cannot predict available GPU memory or prove the
model uses an option. Verify the changed path and the effective settings in
the worker states under `/server_info`. Top-level flags describe startup.

| Plan | Allowed keys |
| --- | --- |
| Runtime when the chunk fits, otherwise warm restart | `chunked_prefill_size` |
| Warm restart for scheduling and KV memory | `disable_overlap_schedule`, `context_length`, `mem_fraction_static`, `page_size`, `max_running_requests`, `max_total_tokens`, `max_prefill_tokens`, `disable_radix_cache` |
| Warm restart for attention | `attention_backend` (flashinfer or triton) |
| Model Forward within the original capture sizes, otherwise warm restart | `cuda_graph_max_bs_decode`, `cuda_graph_max_bs_prefill`, `disable_decode_cuda_graph`, `disable_prefill_cuda_graph` |
| Warm restart for Mamba state | `mamba_ssm_dtype`, `max_mamba_cache_size`, `mamba_full_memory_ratio`, `mamba_track_interval` |

- A single positive, page-aligned chunk change within the fixed allocation
  clears prefix caches and keeps the last code undo.
- For graph settings, use `apply` only after `check` reports Model Forward.
  This needs a supported text engine and a graph-only request. Each enabled
  phase must use its original backend and a subset of its launch sizes.
  Disabling a phase moves it to eager execution. You can re-enable it within
  the same limits. Larger or mixed changes need an explicit `restart`.
- Graph updates drain the engine, clear caches and recapture all enabled
  phases on the same workers. Changing the graphs retires the code undo slot.
  Repeating the active graph settings returns `noop` and keeps that slot.
  Reapply old settings to restore the earlier configuration. Check actual
  graph sizes, the model path and outputs against a fresh launch.
- `restart` re-resolves accumulated settings, replaces workers and retires
  the code undo. HTTP and compatible cached weights remain available.
  Changing Mamba state precision can also change its auto-selected decoder.
- Other keys or conflicting overrides are rejected. Use the native
  `/set_internal_state` for `max_running_requests_cap`, a temporary cap within
  existing capacity. Restart the whole service to reset the session.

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
