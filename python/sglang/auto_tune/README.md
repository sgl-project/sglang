# All-reduce tuner

## Step 1: scan the collectives

Step 1 lists the communicator classes in the AITER and SGLang source trees, and says which of them the tuner would open and at which regime. It reads source files only, so it needs no GPU, no torch and no `sglang` import.

Run it inside the container:

```bash
python3 /workspace/sglang/python/sglang/auto_tune/aiter_comms.py \
  --sglang-dir /sgl-workspace/sglang/python \
  --qr-quant FP \
  --output /workspace/sglang/python/sglang/auto_tune/aiter_comms.csv
```

Options:

| Option | Meaning |
| --- | --- |
| `--aiter-dir` | AITER source tree. Default `/sgl-workspace/aiter`. |
| `--sglang-dir` | Directory that contains the `sglang` package. |
| `--scandir` | Paths to read instead of the defaults, relative to the two trees. |
| `--qr-quant` | Regime to ask for, any name: `FP` (default), `FP8`, `INT8`, `INT6`, `INT4`, `INT3`, ... See "Who competes at `--qr-quant`" below. The `regime` column says what each class runs. |
| `--skip` | Class names to mark as skipped, as a full name or the class name alone. It adds to the classes skipped by default. |
| `--no-default-skips` | Classify the classes that are skipped by default as competing. See "Skipped by default" below. |
| `--output` | CSV file to write. Default `aiter_comms.csv` in the current directory. |

The script prints the scan (the communicators of each tree, the QuickReduce regimes and the FlyDSL quantizations), then a table with one row per class, then the number of rows written.

The CSV has one row per class, with these columns:

| Column | Meaning |
| --- | --- |
| `source` | `aiter` or `sglang`: the package the class was read from. |
| `class` | Class name. |
| `qualname` | Full class name, `module.Class`. |
| `methods` | Collective methods the class defines, separated by `;`. |
| `quant_suffix` | Quantization in the class name, for example `INT4` for `QuickAllReduceInt4`. |
| `status` | See below. |
| `regime` | Planned classes: the regime the class runs. `--qr-quant` if the class offers it, `FP` if it offers regimes but not that one, `default` if it offers no regimes (a plain all-reduce). |
| `invoked_by` | How that regime is selected. Empty for `default`. |
| `reason` | Why the class runs `FP` instead of `--qr-quant`, or why it is left out or not opened. |

`status` is one of:

| Status | Meaning |
| --- | --- |
| `planned` | The class has a collective method and competes. The scan reads source only, so it does not know whether the class can be constructed. |
| `skipped` | Named in `--skip`, or skipped by default. The `reason` column says which. |
| `left out` | The class offers regimes, not `--qr-quant`, and no lossless default. It does not compete at this quant. |
| `not opened` | The class defines no collective method to call. |

### Who competes at `--qr-quant`

The sweep stays lossless. The option picks the regime of the classes that have regimes, and a class competes at it only if its own source declares it or it has a lossless default.

| Class | What it runs when `--qr-quant` is X |
| --- | --- |
| Offers X | Regime X. |
| Offers regimes, not X, and `FP` among them | `FP` (lossless). The reason column says so. |
| Offers regimes, not X, and no `FP` | Left out. It does not compete. |
| Offers no regimes | Its plain all-reduce, `regime` = `default`. |

The classes with regimes today:

| Class | Regimes it declares | Default | `invoked_by` |
| --- | --- | --- | --- |
| AITER `QuickAllReduce` | `FP`, `FP8`, `INT6`, `INT4`, `INT3` | `FP` | `quick_all_reduce() with AITER_QUICK_REDUCE_QUANTIZATION=<regime>` |
| SGLang `QuickAllReduce` | `FP`, `INT8`, `INT6`, `INT4` | `FP` | `quick_all_reduce() with ROCM_QUICK_REDUCE_QUANTIZATION=<regime>` |
| `FlyQuickAllReduce`, `QuickAllReduceInt4` | `INT4` only | `INT4` | `allreduce() of the built-in INT4 codec` |

All other classes (`CudaCommunicator`, `CustomAllreduce`, `PyNcclCommunicator`, ...) have no regimes.

Examples:

- `--qr-quant FP`: both QuickReduce classes run `FP`. The FlyDSL classes are left out, because INT4 is their only regime and it is lossy.
- `--qr-quant INT4`: all four classes run `INT4`, FlyDSL included.
- `--qr-quant INT8`: SGLang `QuickAllReduce` runs `INT8`. AITER `QuickAllReduce` runs `FP`. The FlyDSL classes are left out.
- `--qr-quant FP8`: AITER `QuickAllReduce` runs `FP8`. SGLang `QuickAllReduce` runs `FP`. The FlyDSL classes are left out.

FlyDSL's INT8 is not in this AITER pin, so `INT8` never runs on FlyDSL. `--skip` still removes a class by name when you want fewer backends.

### Skipped by default

Three classes are left out of every sweep, because timing them costs time and yields nothing. `--no-default-skips` puts all three back in the competition, and `--skip` adds to them.

| Class | Why |
| --- | --- |
| `CustomAllReduceV2` | Hangs the `torchrun` on most runs, so each attempt costs a whole `--run-timeout`. |
| `HpuCommunicator` | Habana Gaudi, not a GPU this tuner runs on. |
| `XpuCommunicator` | Intel XPU, not a GPU this tuner runs on. |

`QuickAllReduceInt4` is deliberately not in this list: it still competes, which keeps AITER trees that ship no `FlyQuickAllReduce` usable.

Sizes are decided per size. A backend that declines a message size (for example one below its minimum) is not timed at that size and has no rows there, so the other backends decide that size.

## What each file does

The tuner times every all-reduce backend (a communicator class from AITER or SGLang) at a set of message sizes and picks the fastest one per size. The files below form a pipeline: scan, launch, time, store, summarize.

| File | What it does |
| --- | --- |
| `aiter_comms.py` | Step 1. Scans the AITER and SGLang source trees (no imports, no GPU) for communicator classes, and decides which ones can compete at the requested `--qr-quant` and with which regime. Runs standalone and writes `aiter_comms.csv`. The other files use it as a library to get the list of backends. |
| `aiter_comms.csv` | Output of `aiter_comms.py`, not source. One row per class. Overwritten at every run. |
| `run_allreduce.py` | The launcher, `python -m sglang.auto_tune.run_allreduce --devices 0,1,2,3,4,5,6,7 --sizes ... --n-iter 2 --n-runs 3`. A plain Python process that starts no server and loads no model. It takes the scanned backends and starts one `torchrun` of `timed_benchmark.py` for every backend, mode and run. In every pass of a run the backends come in a new random order. The `torchrun` repeats its timing round `--n-iter` times back to back. A `torchrun` that hangs or crashes is killed after `--run-timeout` and costs only itself. Failed ones are listed at the end and the exit code is 1. |
| `timed_benchmark.py` | The worker, started by the launcher under `torchrun`. Times one backend in one mode (`eager` or `graph`) at each message size, on the host and on the device, and keeps every iteration, `--n-iter` times back to back. Rank 0 gathers the frames of all ranks, adds each round to one pandas frame in memory, and writes the CSV once after the last round. It also records how far each backend's output is from a float32 `dist.all_reduce`, and in graph mode how far a replay is from the same calls launched eagerly, so a lossy codec and a graph that reads stale peer memory can both be told apart. |
| `allreduce_tuner.py` | The plumbing behind the launcher and the worker: the scan options on the command line, opening a scanned class as a backend (setting the QuickReduce environment variable, building the communicator), the timing helpers for both passes (graph capture, the spin kernel and the CUDA events), and the check that every rank agrees. It is a library, not a command. |
| `raw_results.py` | The layout of the raw results on disk, `<raw dir>/<backend>_<mode>/<backend>_<timestamp>.csv`, and the code that writes and reads those files. Columns: `timestamp`, `it`, `rank`, `size`, `t0`, `t1`, `calls`, `dev_us`, `rel_l2`, `max_abs`, `graph_rel_l2`, `graph_max_abs`. |
| `run_meta.py` | Records the setup a measurement is valid for (tp size, gfx arch, partition mode, aiter pin, QuickReduce options, FlyDSL schedule) in a `.meta.json` beside every raw CSV, and checks that runs are consistent. A champion is only right for the setup it was measured in. |
| `summarize_allreduce.py` | `python -m sglang.auto_tune.summarize_allreduce <raw dir> --output-dir out`. Pools the runs (one CSV each) and the iterations in them (told apart by `timestamp`) of each backend and writes `summary_<mode>.csv` (median and p90 per backend and size, `n_runs` CSVs and `n_iter` iterations per CSV pooled) and `champions_<mode>.csv` (the fastest backend per size, with the runner-up and the gain). It times on the device where every row of a mode has a device time, otherwise on the host for that whole mode, and says which in the `basis` column. Lossy backends do not compete unless `--allow-lossy`. A champion must beat the one for the size below by `--min-gain` percent, so neighbouring sizes do not flip on noise. It refuses to pool runs from different setups. |
| `__init__.py` | Only a comment. Import the submodules directly, for example `python -m sglang.auto_tune.run_allreduce`. |
| `TODO.md` | What the review of the tuner raised that this branch does not fix, with what the code does today and what is left to decide. Not code. |

### The launcher: `run_allreduce.py`

Run it inside the container, on the GPUs of a node where no server is running:

```bash
cd /workspace/sglang/python
python3 -m sglang.auto_tune.run_allreduce \
  --devices 0,1,2,3 \
  --qr-quant INT4 \
  --sizes 16384 65536 262144 1048576 4194304 \
  --modes eager \
  --n-iter 100 \
  --n-runs 3 \
  --raw-results-dir /workspace/raw_results_tp4_eager
```

Then summarize:

```bash
python3 -m sglang.auto_tune.summarize_allreduce /workspace/raw_results --output-dir /workspace/tune_out
```

| Option | Meaning |
| --- | --- |
| `--devices`, `--gpus` | The GPUs to time on, as a comma list, for example `0,1,2,3,4,5,6,7`. The launcher sets `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to it for every job, so the group size is the length of the list and rank `i` runs on the `i`-th listed GPU. Default: `HIP_VISIBLE_DEVICES`, else `CUDA_VISIBLE_DEVICES`, else every GPU of the node. To time on GPUs 4 to 7 pass `--devices 4,5,6,7`. |
| `--tp`, `--tp-size` | Optional. Use only the first `--tp` GPUs of the device list, for example `--tp 4` with the default list times on GPUs 0 to 3. Without it the whole list is used. |
| `--sizes` | Message sizes in bytes, each timed as a bf16 tensor, so each must be even. Required. |
| `--modes` | `eager`, `graph`, or both (default both). |
| `--n-iter` | How many times a backend's whole timing round (every size) is repeated back to back inside its `torchrun`, before the next backend. The rounds are kept in memory and written as one CSV. Default 1. |
| `--n-runs` (alias `--runs`) | How many times the run is repeated, each pass with a new random order of the backends. Default 3. |
| `--seed` | Seed of the random orders, to repeat a schedule. Default random; the launcher prints the seed it used. |
| `--no-device-time` | Time every call only on the host, skipping the device pass of the worker. |
| `--qr-quant`, `--skip`, `--no-default-skips`, `--aiter-dir`, `--sglang-dir`, `--scandir` | The scan options of Step 1. The launcher runs the same scan itself, so `aiter_comms.py` does not need to be run first, and `aiter_comms.csv` is not read. The scan decides which backends are timed and at which regime. `--qr-quant` takes any regime name and follows "Who competes at `--qr-quant`" above: a class runs `FP` when it does not declare the regime, and is left out when it has no lossless default. A class that declares it but cannot run it in this setup (for example `INT3` above TP2) is skipped, see below. |
| `--run-timeout` | Seconds one `torchrun`, which times all `--n-iter` rounds of a backend, may take before it is killed with its workers. Raise it with `--n-iter`. Default 900, `0` waits forever. |
| `--raw-results-dir` | Where the raw CSVs go. Default `raw_results`. |

The launcher prints the scan first, then `[i/N] run R <mode>, n iteration(s): <backend>` for every `torchrun`.

**The schedule.** One `torchrun` times one backend in one mode at all `--sizes`, and repeats that round `--n-iter` times. It is the unit that can hang or fail.

- A **run** has one pass per mode. In a pass the backends come in a random permutation, and each backend gets one `torchrun`, in which its `--n-iter` rounds follow each other back to back before the next backend starts.
- `--n-runs` repeats the run. Every pass takes a new permutation, so a backend never always follows the same neighbour and clock speed, heat or leftover buffers are spread over different neighbours.

With backends A, B, C, `--n-iter 2`, `--n-runs 2` and mode `eager`, the launcher could start:

| Run | Pass order (random) | Rounds in order |
| --- | --- | --- |
| 1 | B C A | B B C C A A |
| 2 | A C B | A A C C B B |

Each letter pair is one `torchrun`. A run finishes all its modes before the next run starts.

**How many times a backend runs.** `n_runs x n_iter` rounds per mode, and the same again in the other mode. With `--n-iter 2 --n-runs 3` each backend is timed 6 times in `eager` and 6 times in `graph`, 12 in all, in `n_runs x modes` = 6 `torchrun`s. The total number of `torchrun`s is `backends x modes x n_runs`, for example 16 x 2 x 3 = 96. The summary pools all rounds of a backend and mode.

**What is written.** Nothing is written per round. Rank 0 of the `torchrun` adds the rows of every round to one pandas frame in memory, and when the last round is done it writes one CSV `<raw dir>/<backend>_<mode>/<backend>_<timestamp>.csv`, with one `.meta.json` beside it. If a round raises, the rounds that finished are still written. A `torchrun` that is killed by `--run-timeout` writes nothing, because the rows were only in memory.

The frame has a `timestamp` column (local time, `YYYY-MM-DDTHH:MM:SS.mmm`) that is the same on all rows of one round and tells the rounds of the CSV apart, because the call number `it` restarts at 0 in every round. The file name carries the time the CSV was written. A CSV from before this column existed counts as one round. In `summary_<mode>.csv`, `n_runs` counts CSVs and `n_iter` the rounds in them.

**Skipped is not failed.** A backend that cannot run in this setup is skipped: its `torchrun` prints `[<backend>] skipped: could not be opened here, <why>` and exits 0. The reason is the exception it raised while opening (for example `DpxHierAllReduce requires pairs`), or that it reported itself unavailable or disabled (for example PyMscclpp without the `mscclpp` module, or a custom all-reduce at a world size it does not support). A backend that declines every `--sizes` value prints `skipped: it declined every size` and also exits 0. Neither writes a CSV, so it simply does not compete.

**Timeout.** If a `torchrun` hangs or crashes, `--run-timeout` kills it and its workers. The launcher records the failure, goes on with the next `torchrun`, and lists the failed ones at the end with exit code 1.

### The worker: `timed_benchmark.py`

One `torchrun` of the worker times one backend in one mode. The launcher starts it, and it also runs by hand:

```bash
torchrun --nproc_per_node=8 -m sglang.auto_tune.timed_benchmark \
  --reduce-backend aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce \
  --mode graph --sizes 32768 1048576 --raw-results-dir raw_results
```

`--nproc_per_node` is one process per GPU: each rank binds `cuda:LOCAL_RANK`, and `torchrun` defaults it to 1, which would time an all-reduce against no peer.

**The flow of one process.** Every rank runs this, in step. A step that is a collective is marked, because a rank that skips it leaves the others waiting.

```mermaid
flowchart TD
    start(["torchrun starts one process per GPU"]) --> args["parse_args"]
    args --> init["init_dist: bind cuda:LOCAL_RANK, arm StackWatchdog, join the NCCL group"]
    init --> open["make the gloo cpu group, open only --reduce-backend through the scan"]
    open --> opened{"opened on this rank?"}
    opened -- "no" --> skipmsg["rank 0 prints skipped and why, exit 0, no CSV"]
    opened -- "yes" --> prep["backend.prepare sizes"]
    prep --> bench

    subgraph rounds["run_rounds: --n-iter rounds, back to back"]
        bench["bench_impl: one round, every size, see the next chart"] --> gather["gather_iterations: every rank's frame to rank 0"]
        gather --> empty{"merged frame empty? rank 0 broadcasts the answer"}
        empty -- "no" --> keep["rank 0 stamps the round with a timestamp and keeps it in memory"]
        keep -- "more rounds" --> bench
    end

    empty -- "yes, every rank stops" --> write
    keep -- "last round done" --> write["finally, rank 0: RawResults.write and RunMeta.collect, one CSV and its .meta.json"]
    write --> close["barrier, backend.close, destroy_process_group, StackWatchdog.close"]
    skipmsg --> close
```

**The flow of one size.** This is the body of `bench_impl`, with the work in `SizeTiming.run`.

```mermaid
flowchart TD
    size["next size: allocate inp, barrier"] --> chk["_check_backend, then _agree: does every rank accept the tensor?"]
    chk --> ok{"all ranks accept?"}
    ok -- "no" --> declined["rank 0 prints skipped, no rows for this size"]
    ok -- "yes" --> acc["measure_accuracy: backend on a clone against a float32 dist.all_reduce, gives rel_l2 and max_abs"]
    acc --> mode{"--mode"}
    mode -- "graph" --> cap["_capture_graph: eager warmup, capture --ingraph-calls calls inside backend.capture, barrier"]
    cap --> rep["_replay warmup, then graph_vs_eager_error: a replay against the same calls launched eagerly, gives graph_rel_l2 and graph_max_abs"]
    rep --> rung["run = graph.replay"]
    mode -- "eager" --> warm["--warmup eager calls, barrier"]
    warm --> rune["run = step"]
    rung --> host
    rune --> host["host_times: per iteration, barrier, synchronize, t0, run, synchronize, t1, barrier"]
    host --> dev["device_times: the queue-filled pass, see the next chart, skipped by --no-device-time"]
    dev --> frame["one frame per rank: it, rank, size, t0, t1, calls, dev_us and the accuracy columns"]
    frame --> agree{"_agree: did no rank raise?"}
    agree -- "yes" --> append["append the frame to the round"]
    agree -- "no" --> dropped["rank 0 prints dropped, no rows for this size"]
    append --> next["del inp, _reclaim_size_cache, barrier"]
    dropped --> next
    declined --> nextsize(["next size"])
    next --> nextsize
```

**The flow of the device pass.** This is `SizeTiming.device_times` and `time_device`.

```mermaid
flowchart TD
    d0["dispatch_us: median host time of 20 run calls, nothing synchronized"] --> d1["_agree_max: the slowest rank's dispatch, so every rank spins for the same time"]
    d1 --> d2["spin_us = max of 500 us and 4 x 10 x dispatch, in cycles by spin_cycles_per_us, measured once per process"]
    d2 --> d3["barrier"]
    d3 --> burst["per burst of 10: queue the spin kernel torch.cuda._sleep"]
    burst --> calls["10 times: start event, run, end event. The host queues them while the GPU spins"]
    calls --> late{"did queueing take more than 80 percent of the spin?"}
    late -- "yes" --> warn["count the burst as late, warn once at the end"]
    late -- "no" --> bar
    warn --> bar["barrier: every event of the burst has completed"]
    bar --> more{"more bursts?"}
    more -- "yes" --> burst
    more -- "no" --> out["dev_us = event span in microseconds per call, empty for the first call of each burst"]
```

**The loops.** Three nest, and each repeats something different:

```text
main                                  one process per GPU, under torchrun
├ StackWatchdog                       armed in init_dist, beaten at every barrier, closed at the end
└ TimedBenchmark.run_rounds           --n-iter rounds, back to back
  └ bench_impl                        one round: every size, once
    └ per size                        --sizes, in the order given; a size that raises is dropped on every rank
      ├ allocate inp, _check_backend and _agree
      ├ SizeTiming.run                accuracy checks, warmup or graph capture, then the two passes
      │ ├ host_times                  --iters-small for sizes <= 1MB, else --iters-large
      │ │ └ per iteration             barrier, synchronize, t0, run(), synchronize, t1, barrier
      │ └ device_times                the same count again, unless --no-device-time
      │   └ per burst of 10           spin kernel, then 10 x (event, run(), event), barrier
      └ _agree on success, then del inp and _reclaim_size_cache
```

- An **iteration** is one launched call (eager) or one replay of `--ingraph-calls` calls (graph), and one row per rank. Everything around it is already in place: the same input tensor, the warm backend, the captured graph, and the accuracy numbers of the size copied onto every row. The iterations of a size measure call-to-call jitter in one state.
- A **size** allocates its tensor once, agrees with every rank that the backend accepts it, measures accuracy once, and warms up or captures once. A size any rank declines, or that raises on any rank between two collectives, is dropped on all of them and has no rows.
- A **round** is `bench_impl`: the whole size sweep with all of that done again, including a new input tensor, a new capture, a new accuracy measurement, and `_reclaim_size_cache()` between sizes. Rounds therefore sample different setups, not only more calls in one setup, which matters because these backends are sensitive to buffer addresses and IPC state. Visiting every size once per round also spreads clock and heat drift over all the sizes instead of over the ones that would otherwise run last.

**The two passes.** Each size is timed twice, because neither number alone measures a call.

- The **host pass** writes `t0` and `t1`, `time.perf_counter()` seconds with the device synchronized at both, so `t1 - t0` holds the Python call, the launch, the kernel including the wait for the slowest peer, and the synchronize. That synchronize does not shrink with the message, so below roughly 20 microseconds every backend reports the same number and the small sizes cannot be told apart.
- The **device pass** writes `dev_us` from CUDA events. A spin kernel (`torch.cuda._sleep`, long enough to cover the measured dispatch cost of a whole burst, and the same length on every rank) keeps the GPU busy while the host queues ten calls behind it, so each event pair spans only that call's kernels, with no launch gap and no synchronize inside it. The first call of each burst has no entry: the ranks leave the barrier microseconds apart, so that call waits for the last of them and the ones queued behind it do not. If queueing a burst took most of the spin, the worker warns that the spin was too short.

`dev_us` is not `t1 - t0` minus the dispatch cost. The event span starts when the device reaches the start event, not when the host returned from `step()`, and a host that waits on a full launch queue pays time that is in the dispatch but not in the device work, so that subtraction is wrong in both directions.

The worker averages nothing; `summarize_allreduce` does, and it prefers `dev_us` when every row of a mode has one.

**Per-call options.** The launcher forwards each of these, and by hand they default as below.

| Option | Meaning |
| --- | --- |
| `--reduce-backend` | Full class name of the communicator to time, as the scan names it. Required. |
| `--mode` | `eager` (default) times each launched call. `graph` times each replay of a captured graph. |
| `--iters-small` | Timed iterations for sizes <= 1MB. Default 50. |
| `--iters-large` | Timed iterations for sizes > 1MB. Default 20. |
| `--warmup` | Warmup calls (eager) or replays (graph) per size, before the timed iterations. Default 20. |
| `--ingraph-calls` | Graph mode: all-reduces captured back to back in one graph, so the launch and synchronize costs of the host pass are shared over them. Default 10. The `calls` column says which it was. |
| `--no-device-time` | Skip the device pass. `dev_us` is then empty and the summary falls back to the host times for that whole mode. |
| `--no-default-skips` | Time the classes that are skipped by default too. |
| `--timeout` | Seconds the worker may make no progress before every rank writes its stack and rank 0 prints the tails. Default 20, `0` turns it off. The worker beats a watchdog every time the ranks meet, so a dump means it is stuck, not that it is slow. The dumps go to `ALLREDUCE_TUNE_STACK_DIR`, default `/tmp/ar-tune-stacks`. |

**After each round.** `gather_iterations` all-gathers every rank's frame onto rank 0, which stamps it with the time the round ended and keeps it in memory. If the gathered frame is empty, rank 0 broadcasts that and every rank leaves the loop together. `TimedBenchmark.write` runs in a `finally`, so the rounds that finished are written even when a later one raises.

How the files fit together:

```text
aiter_comms.py  ->  run_allreduce.py  ->  timed_benchmark.py  ->  one raw CSV per pass + .meta.json  ->  summarize_allreduce.py  ->  champions_<mode>.csv
 (scan)              (launch, torchrun per    (time one backend,      (raw_results.py,          (pool, compare, pick
                      backend/mode/run)       uses allreduce_tuner)   run_meta.py)               the champion per size)
```
