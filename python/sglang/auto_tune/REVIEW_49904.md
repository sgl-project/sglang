# Review of PR #49904, and what this branch does about it

Temporary. This file tracks the review of
[sglang PR #49904](https://github.com/sgl-project/sglang/pull/49904)
("[Perf] [AMD] all-reduce tuner for graph and eager mode", head reviewed `7307335c`, December 10, 2026)
and the reason for each change on `reduce_tuner`. Delete it once the discussion is closed.

The items the review marked partly addressed are not in the table. They are listed at the bottom and are still open.

## What was implemented

| # | What the review asked | What the branch does | Where |
| --- | --- | --- | --- |
| 1 | Eager timing is host wall-clock, so a short call is reported as the cost of a synchronize. Add a device-time basis. | Restored the queue-filling spin kernel from December 1 (`torch.cuda._sleep` before each burst, CUDA events per call). The device time is the `dev_us` column. The first call of each burst is empty, because the ranks leave the barrier apart and that call absorbs it. | `allreduce_tuner.py` (`time_device`, `dispatch_us`, `spin_us_for`, `spin_cycles_per_us`), `timed_benchmark.py` (`SizeTiming.device_times`) |
| 2 | Graph mode has the same floor. | The summary uses `dev_us` when every row of a mode has one, and the host time otherwise, for the whole mode. The `basis` column says which, and `host` is always kept beside it. | `summarize_allreduce.py` |
| 3 | The accuracy check never touches the path that is timed. Compare a graph replay with the same calls run eagerly. | `graph_vs_eager_error` does that. `graph_rel_l2` and `graph_max_abs` are new columns, and either one above `--max-rel-l2` makes the backend lossy. | `allreduce_tuner.py`, `raw_results.py`, `summarize_allreduce.py` |
| 4 | `CustomAllReduceV2` hangs most runs, and `HpuCommunicator` and `XpuCommunicator` are the wrong device, so skip them by default. | Not done that way. See the next section: nothing is skipped by default. | `aiter_comms.py` (`DEFAULT_SKIP`) |
| 5 | pandas is only a test dependency, and the worker imports it. | pandas is a core dependency. | `python/pyproject.toml` |
| 7 | The stack dumper repeats on a timer, so it fires while the run is healthy, and it never closes its files. | `StackWatchdog` dumps only after a period with no progress. The worker beats it at every barrier, and it closes the file when the run ends. | `timed_benchmark.py` |
| 8 | One rank that raises between collectives hangs the others. | The ranks agree after each size. A size that raised on any rank is dropped on every rank. A raise inside a collective is still only saved by `--run-timeout`. | `timed_benchmark.py` (`bench_impl`) |
| 9 | The default sizes stop at 64 MB, below a large prefill. | The default runs from 32 KiB to 256 MiB, doubling. | `timed_benchmark.py` (`get_message_sizes`) |
| nits | `backend_plan` is annotated as a 3-tuple and returns 4. `_Backend.impl` and `method` are unused. The QuickReduce cast variable is not restored. Lines run past 120 characters. | The annotation is a 4-tuple. The two fields are removed. The cast variable is restored after each open, with the quant variables. The long lines are wrapped. | `aiter_comms.py`, `allreduce_tuner.py` |

## Finding 4, decided the other way

The review asked for these three to be skipped in every sweep:

| Class | The review's reason |
| --- | --- |
| `CustomAllReduceV2` | Hung in 4 of 6 runs on MI300X and MI355X. Each hang costs a whole `--run-timeout` and writes nothing. |
| `HpuCommunicator` | Habana Gaudi, so it cannot run on the GPU the reviewer had in mind. |
| `XpuCommunicator` | Intel XPU, same. |

They are not skipped. The tuner is run on more than one architecture, so a class is not dropped for the device it was written for, and `CustomAllReduceV2` is kept because it is going to be debugged on MI300. A class that cannot open on the machine of a run is reported as a skip of that run, which costs one `torchrun` startup and no rows.

`--skip` still removes a class by name for one run. `--no-default-skips` changes nothing while `DEFAULT_SKIP` is empty.

## Still open

These were marked partly addressed and are not changed here:

1. The AITER pin in the run metadata comes from the imported AITER, not from `--aiter-dir` when the two differ.
2. `RunMeta.merge` pools a CSV that has no `.meta.json` with any setup.
3. Wrappers and dispatchers compete as if they were backends.
4. `_COMM_NAME` matches `All2AllManager`.
5. The skip reasons are printed, not written next to the raw results.
6. The tests live under `test/manual/auto_tune/` and do not run in CI. The scan logic past the skip rules has no test.
7. The opener probes a communicator with `hasattr` instead of a declared shape.
8. `graph_vs_eager_error` leaves its last input in the buffer the timed loop reads.
9. Classes that exist for one architecture (gfx1250) cost one `torchrun` startup on the others.
