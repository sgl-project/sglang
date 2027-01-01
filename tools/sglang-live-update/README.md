# Live Update for Model Forward trials

Use a private, single-rank `sglang.Engine` with a trusted writer. Applying an
edit executes Python on the scheduler. Never enable this on a public service.
Use Python 3.12+, the decorator registry in #63452 and a matching checkout
of SGLang. Install the tool and opt in **before** starting the engine.

```bash
python -m pip install -e tools/sglang-live-update
SGLANG_REQUIRED_PLUGINS=live_update SGLANG_PLUGINS=live_update \
    python -m pytest -q tools/sglang-live-update/tests/test_model_forward_e2e.py
```

The GPU test uses Qwen3-0.6B, eager prefill and captured decode batches of
one and two. A capture-only token proves that decode replays the updated
graph. The test also checks stale undo IDs, repeated updates, rollback after
a capture exception and restoration of the original greedy output.

## Run a source edit

Warm up the original model with a representative workload before checking the
first candidate. Each trial uses the rank's startup source snapshot. Supply
full replacement text for loaded files under `srt/models/`, `srt/layers/`
or `kernels/ops/`. The engine does not write the checkout.

```python
from sglang_live_update.client import ForwardSession

session = ForwardSession(engine)
# After representative warmup requests, stop monitoring before timing the baseline.
ready = session.finish_warmup()
if not ready.success:
    raise RuntimeError(ready.message)
preview = session.check(files)
if not preview.success:
    raise RuntimeError(preview.message)
update = session.apply(files, capability_epoch=preview.capabilities["capability_epoch"])
if not update.success:
    raise RuntimeError(update.message)
try:
    evaluate(engine)
finally:
    session.undo(update.tx_id)
```

Use one writer. Only existing, observed bodies are eligible. A failed
recapture restores the original code and recaptures its graphs. Failed
restoration stops the worker. Layout checks detect parameter replacement,
but cannot undo in-place tensor writes, arbitrary cache mutations or other
side effects. Avoid those edits. Distributed serving, draft workers, captured
prefill and persistent graph archives are outside this initial scope.
The existing `forward_hot_reload` plugin runs independently in a separate
engine. This tool never invokes a candidate factory.

## Migrate a Kernel Agent trial

Replace a candidate factory with the complete revised source of each file.
Keep your baseline engine and your evaluation function. Warm up with the
same requests, batch sizes and prefix reuse as the candidate workload.
[run_trial](src/trial.py) checks the edit, runs one workload, reports measured
coverage against the candidate digest and restores the engine even if the
workload or reporter raises.

```python
from sglang_live_update.trial import run_trial

result = run_trial(
    session,
    files,
    lambda: evaluate(engine),
    target="kernels/ops/attention/decode_attention.py::_fwd_kernel_stage2",
    reporter=reporter,
    observed=probe_saw_candidate,
)
```

The optional probe receives the workload result. Omit it if you cannot
establish a hit. Validate numerical correctness separately against a cold
baseline. The [GPU test](tests/test_model_forward_e2e.py) uses a deliberately
incorrect attention output to prove the changed kernel ran. It verifies
that the prefill token stays the same, the decode suffix changes, and undo
recovers the baseline. This is a reachability test, not an accuracy benchmark.

Compare the independent plugin with the same model and engine settings
in a separate process. Keep using it for unsupported workflows such as TP
groups, captured prefill or candidate-specific teardown.

## Preview and coverage

A trial answers two questions. What would the engine have to rebuild for an edit?
Which ranks actually ran the edited code? A plan answers the first question.
The second needs a probe during a workload.

## Layout

- [src/](src/) contains the Python package.
- [tests/](tests/) covers recording, planning, swaps, message serialization and
  opt-in GPU trials.
- [rules/](rules/) is reserved for future agent guidance.

## Preview an edit

A trial driver calls the host's [Checker](src/checker.py) to preview an edit
and sends the result to a [Reporter](src/reporter.py). Pass the full replacement
text for each path relative to `python/sglang`, or `None` to delete a file.

```python
from sglang_live_update.checker import Checker
from sglang_live_update.reporter import Reporter


def preview(checker: Checker, reporter: Reporter, source: str):
    reply = checker.check({"srt/models/qwen3.py": source})
    reporter.report_plan(reply)
    return reply
```

Check `reply.success` and inspect `reply.plan` when present. Editing
`Qwen3ForCausalLM.forward` can require graph recapture. Editing a weight loader in the
same file can require a worker restart with `reload_weights=True`.
A preview leaves the running revision untouched.

After the candidate is running, drive a workload through the target and
report the revision that actually ran. For example, if only rank 0 hit the
probe in a two-rank trial, the driver calls

```python
reporter.report_coverage(
    revision=candidate_digest,
    target="srt/models/qwen3.py::Qwen3ForCausalLM.forward",
    expected_ranks=(0, 1),
    observed_ranks=(0,),
)
```

Use `()` for measured zero hits and `None` when the probe was unavailable.
A hit during graph capture does not establish that the workload replayed
the graph. Check output correctness and restoration separately.

## How a preview is built

1. [SourceTree](src/source_tree.py) pins the active digest
   and stages a private view. [FileChange](src/plan.py) pairs
   the old and new text for each path.
2. [diff_source](src/differ.py) identifies changed definitions,
   import bindings and edits that cannot be swapped. [KernelFamily](src/kernels.py)
   identifies the owner of a kernel source or header.
3. [Monitor](src/monitor.py) controls when each process observes calls.
   [records.py](src/records.py) loads and checks the resulting records.
   Each `StageRecord` maps `<file>::<qualname>` to observed stages. Record the
   active `base_digest`, `capability_epoch` and lifecycle `API_VERSION` as
   `api_version` when collecting evidence. Pass the engine's current digest
   and epoch to `has_complete_coverage` even if the process has not restarted.
   Missing records and monitoring gaps
   must remain visible to the planner.
4. [plan](src/plan.py) matches definitions to those records,
   checks the process roster and uses [stage defaults](src/stage_defaults.py)
   for unobserved symbols. The [reply](src/transactions.py) carries
   the required action, independent resource flags and diagnostics.

## Model Forward eligibility

The initial [planner](src/plan.py) admits an edit only with a complete rank-zero
record, a certified graph rebuild and direct `FWD` or `GRAPHS` evidence for
every changed definition. A stage default can explain an unobserved symbol
but cannot authorize a swap. Inspect `plan.live_eligible` before applying.
Reject the entire batch on stale evidence, startup dependencies, changed
imports or signatures, or a kernel without a matching owner.

## Reversible edits

[swap.py](src/swap.py) checks the loaded bytecode and validates all bindings
before changing any of them. Keep the returned undo entries until restoration.
For a directly launched `@triton.jit` function, [kernels.py](src/kernels.py)
keeps the original device caches for undo. This initial adapter rejects known
inlined helpers and unsupported Triton layouts. It does not rebuild native
extensions or replace autotuners.

## Scope and checks

Use `diff_source(old, new)` to classify changes without executing a candidate.
Before constructing the scheduler, call
`monitor.arm(out_dir, base_digest=digest, capability_epoch=epoch)` with the
active revision. Without both values, coverage checks reject the record.
Bind the process role, then finish warmup and read a snapshot. A missing
stage or monitoring gap makes that snapshot incomplete. Recording requires
Python 3.12+ and the decorator registry from [#63452](https://github.com/sgl-project/sglang/pull/63452).

Importing `checker`, `reporter`, `monitor` and `scheduler` needs only the standard library.
The typed records use `msgspec` and the [engine contracts](../../python/sglang/srt/live_update/).
The engine owns lifecycle markers, resource definitions, HTTP types and the
scheduling loop. The tool defines [RankScheduler](src/scheduler.py) for
coordinating updates across ranks. A preview never calls the rank adapter.

With a compatible SGLang checkout installed, install the package in editable
mode from the repository root (mapping `src/` to `sglang_live_update`):

```bash
python -m pip install -e tools/sglang-live-update
python -m pytest -q tools/sglang-live-update/tests
```
