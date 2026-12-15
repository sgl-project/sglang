# All-reduce tuner

## Step 1: scan the collectives

Step 1 lists the communicator classes in the AITER and SGLang source trees, and says which of them the tuner would open and at which regime. It reads source files only, so it needs no GPU, no torch and no `sglang` import.

Run it inside the container:

```bash
python3 /sgl-workspace/sglang/python/sglang/auto_tune/aiter_comms.py \
  --sglang-dir /sgl-workspace/sglang/python \
  --qr-quant INT4 \
  --output /workspace/tuner_results/
```

Options:

| Option | Meaning |
| --- | --- |
| `--aiter-dir` | AITER source tree. Default `/sgl-workspace/aiter`. |
| `--sglang-dir` | Directory that contains the `sglang` package. |
| `--scandir` | Paths to read instead of the defaults, relative to the two trees. |
| `--qr-quant` | Regime to ask for, any name: `FP` (default), `FP8`, `INT8`, `INT6`, `INT4`, `INT3`, ... See "Who competes at `--qr-quant`" below. The `regime` column says what each class runs. |
| `--skip` | Class names to mark as skipped, as a full name or the class name alone. |
| `--no-default-skips` | Classify the classes in the default skip list as competing. That list is empty, so this changes nothing. |
| `--output` | CSV file to write, or a directory to write `aiter_comms.csv` into; a missing directory is created. Default `aiter_comms.csv` in the current directory. |

The script prints the scan (the communicators of each tree with the commit that tree is checked out at, the QuickReduce regimes and the FlyDSL quantizations), then a table with one row per class, then the number of rows written.

**The scanned tree has to be the imported one.** The worker builds a class the way the scanned source declares it, so a class imported from a tree nobody scanned would be timed as something it is not. `unscanned_source` answers whether `aiter` and `sglang` are imported from inside the scanned trees, or at least from a checkout of the same commit. The scan warns when they are not; the worker exits with `the results cannot be guaranteed correct` before it times anything.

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
| `FlyDSLQuickAllReduce`, `QuickAllReduceInt4` | `INT4` only | `INT4` | `allreduce() of the built-in INT4 codec` |

A FlyDSL class declares its regime as the default of its `quantization` constructor parameter, so the tuner reads it
from the source instead of knowing the class by name, and builds the class at that default. The FlyDSL path is also
opt-in: a class built while `AITER_FLY_AR` is not `1` disables itself, so the worker sets it while it constructs one
and puts the previous value back. A champion that wins there needs the same variable set on the server.

All other classes (`CudaCommunicator`, `CustomAllreduce`, `PyNcclCommunicator`, ...) have no regimes.

Examples:

- `--qr-quant FP`: both QuickReduce classes run `FP`. The FlyDSL classes are left out, because INT4 is their only regime and it is lossy.
- `--qr-quant INT4`: all four classes run `INT4`, FlyDSL included.
- `--qr-quant INT8`: SGLang `QuickAllReduce` runs `INT8`. AITER `QuickAllReduce` runs `FP`. The FlyDSL classes are left out.
- `--qr-quant FP8`: AITER `QuickAllReduce` runs `FP8`. SGLang `QuickAllReduce` runs `FP`. The FlyDSL classes are left out.

FlyDSL's INT8 is not in this AITER pin, so `INT8` never runs on FlyDSL. `--skip` still removes a class by name when you want fewer backends.

### Skipped by default

No class is left out of a sweep for its name. The tuner runs on more than one architecture, so a class written for another device still competes, and one that fails to open on this machine is reported as a skip for that run. `--skip` is how a run leaves a class out by name.

A class that forwards its all-reduce to parts it holds, like SGLang's `CustomAllReduceV2` (`_inbox`, `_hier_ring`, `_hier`, `_ring`), is a backend: it is the class SGLang runs, and the choice between its parts is part of what is timed. A manager that defines no collective method at all is `not opened`, see the status table. `--no-default-skips` changes nothing while the list is empty.

`QuickAllReduceInt4` competes, which keeps AITER trees that ship no `FlyDSLQuickAllReduce` usable.

Sizes are decided per size. A backend that declines a message size (for example one below its minimum) is not timed at that size and has no rows there, so the other backends decide that size.

The sizes the shipped eager and graph configs were tuned at (`ar-tune/allreduce_configs_eager.json` and `allreduce_configs_graph.json`, both 27 sizes, each a bf16 tensor):

| bytes | | bytes | | bytes | |
| --- | --- | --- | --- | --- | --- |
| 16384 | 16 KiB | 1572864 | 1.5 MiB | 25165824 | 24 MiB |
| 40960 | 40 KiB | 2097152 | 2 MiB | 33554432 | 32 MiB |
| 65536 | 64 KiB | 3145728 | 3 MiB | 50331648 | 48 MiB |
| 98304 | 96 KiB | 4194304 | 4 MiB | 67108864 | 64 MiB |
| 131072 | 128 KiB | 6291456 | 6 MiB | 100663296 | 96 MiB |
| 196608 | 192 KiB | 8388608 | 8 MiB | 134217728 | 128 MiB |
| 262144 | 256 KiB | 12582912 | 12 MiB | 201326592 | 192 MiB |
| 393216 | 384 KiB | 16777216 | 16 MiB | 268435456 | 256 MiB |
| 524288 | 512 KiB | | | | |
| 786432 | 768 KiB | | | | |
| 1048576 | 1 MiB | | | | |

### Past the size cap

A custom all-reduce declines a message above its cap, and the cap is a configuration value, not a hardware limit: SGLang's `_MAX_CAR_SIZE` is 8 MiB, 16 MiB or 128 MiB depending on the architecture, and AITER reads `AITER_CUSTOM_AR_MAX_SIZE`. Above it `should_custom_ar` returns False and the server falls back to NCCL. Most of the sizes in the table above are past the 8 MiB cap.

`--ignore-acr-max-size` (AITER) and `--ignore-scr-max-size` (SGLang) time those sizes anyway, and both default to `1`. Without them a sweep records "declined" for the class at every size past the cap and cannot answer the question that is usually being asked, which is whether the cap should be raised. They also keep the comparison honest: lifting one side only would give that class rows at sizes where the other has none, so the champion there would be decided by the flag rather than by speed. Pass `0` to a flag to stop that class at its cap.

Nothing is faked. The oversized tensor goes through the call the class itself provides for the case, `_all_reduce_impl` in SGLang and `all_reduce(registered_input=...)` in AITER, which on HIP chunks the input through the registered buffer. The tuner does not predict which oversized sizes fit, because that would mean restating the class's buffer layout here: it calls the class, and a size the buffer cannot take is reported as a drop for that size with the exception that raised.

A champion that won past the cap is only usable if the server's cap is raised too, since otherwise the server never takes that path.

## What each file does

The tuner times every all-reduce backend (a communicator class from AITER or SGLang) at a set of message sizes and picks the fastest one per size. The files below form a pipeline: scan, launch, time, store, summarize.

| File | What it does |
| --- | --- |
| `aiter_comms.py` | Step 1. Scans the AITER and SGLang source trees (no imports, no GPU) for communicator classes, and decides which ones can compete at the requested `--qr-quant` and with which regime. Reports the commit of each tree and whether the image imports that source (`unscanned_source`). Runs standalone and writes `aiter_comms.csv`. The other files use it as a library to get the list of backends. |
| `aiter_comms.csv` | Output of `aiter_comms.py`, not source. One row per class. Overwritten at every run. |
| `all_reduce_tuner.py` | The top-level command, `python -m sglang.auto_tune.all_reduce_tuner --devices 0,1,2,3,4,5,6,7 --sizes ... --n-rounds 3 --output-dir out`. A plain Python process that starts no server and loads no model. It runs `round.py` `--n-rounds` times, each with its own seed (`--seeds`), then, with `--output-dir`, `summary_round.py`. Failed runs are listed at the end and the exit code is 1. |
| `round.py` | One round, `python -m sglang.auto_tune.round --devices ... --sizes ... --seed 1`: scans for the backends, then for every mode starts one distributed run of `all_reduce_worker.py` per backend, in a random order from `--seed`. A run that hangs or crashes is killed after `--run-timeout` and costs only itself. It also holds what the round, the workers and the summary share: the layout of the raw results on disk (`<raw dir>/<backend>_<mode>/<backend>_<timestamp>.csv`, columns `round`, `iter`, `device`, `size`, `backend`, `mode`, `quant`, `t0`, `t1`, `precision_error`, written with the `csv` module, so the worker needs no pandas), the `.meta.json` beside every CSV (`collect_meta`: tp size, gfx arch, partition mode, aiter pin, QuickReduce options, FlyDSL schedule and the timing parameters including `ingraph_calls`, so a champion is only pooled with measurements of the same setup) and `notes.jsonl` (`add_note`: why a backend has no CSV). It also holds the options the worker, the round and the tuner share, and checks them (`parse_checked`). It does not import torch at module level. |
| `all_reduce_worker.py` | The worker, one distributed run with one rank per GPU. `main` opens one backend once (`open_backend`), fixes what every size is timed under in a `TimingPlan`, calls `run_backend` for every message size, gathers the rows of all ranks on rank 0 and writes one CSV. `run_backend` is one size on one rank: it checks the precision, warms the backend up and times `--n-iter` calls (eager) or graph replays (graph) in bursts behind a spin kernel (`time_bursts`: the spin kernel, the barriers and the CUDA events). `precision_error` says how far the backend's output is from a float32 `dist.all_reduce` and, in graph mode, how far a replay is from the same calls launched eagerly (the larger of the two), so a lossy codec and a graph that reads stale peer memory can both be told apart. The file also holds graph capture, the check that every rank agrees (`agree`), and the `.pr` bug report (`report_nonfinite`) for a non-finite output, one file per output with the input's seed to regenerate it. |
| `summary_round.py` | `python -m sglang.auto_tune.summary_round <raw dir> --output-dir out`. The only part that needs pandas. Takes the last arrival of every call, `max(t1) - max(t0)` over the ranks per all-reduce, pools the calls and rounds of each backend and writes `summary_<mode>.csv` (median and p90 per backend and size) and `champions_<mode>.csv` (the best, the second and the third backend per size, with the gain). Lossy backends do not compete unless `--allow-lossy`. It refuses to pool rounds whose meta files differ, and CSVs of an older version. |
| `__init__.py` | Only a comment. Import the submodules directly, for example `python -m sglang.auto_tune.all_reduce_tuner`. |
How the files fit together:

```text
aiter_comms.py  ->  round.py (scan, then one run     ->  all_reduce_worker.py  ->  one raw CSV per run + .meta.json  ->  summary_round.py  ->  champions_<mode>.csv
 (scan)              per mode and backend)                (time one backend)                                              (last arrival, pool, pick
                                                                                                                           the best three per size)
all_reduce_tuner.py = round.py n times with n seeds, then summary_round.py
```

### The tuner: `all_reduce_tuner.py` and one round: `round.py`

Run it inside the container, on the GPUs of a node where no server is running. Three rounds of the 27 sizes above in eager mode, then the summary:

```bash
cd /workspace/sglang/python
python3 -m sglang.auto_tune.all_reduce_tuner \
  --devices 0,1,2,3,4,5,6,7 \
  --qr-quant INT4 \
  --sizes 16384 40960 65536 98304 131072 196608 262144 393216 524288 786432 1048576 1572864 2097152 3145728 4194304 6291456 8388608 12582912 16777216 25165824 33554432 50331648 67108864 100663296 134217728 201326592 268435456 \
  --modes graph \
  --n-rounds 3 \
  --n-iter 64 \
  --allow-lossy \
  --raw-results-dir /workspace/raw_results_tp8_graph \
  --output-dir /workspace/tune_out_tp8_graph
```


```bash
cd /workspace/sglang/python
python3 -m sglang.auto_tune.all_reduce_tuner \
  --devices 0,1,2,3,4,5,6,7 \
  --qr-quant INT4 \
  --sizes 16384 268435456 \
  --modes graph \
  --n-rounds 3 \
  --n-iter 64 \
  --allow-lossy \
  --raw-results-dir /workspace/raw_results_tp8_graph \
  --output-dir /workspace/tune_out_tp8_graph
```



| Option | Meaning |
| --- | --- |
| `--devices`, `--gpus` | The GPUs to time on, as a comma list, for example `0,1,2,3,4,5,6,7`. The launcher sets `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to it for every run, so the group size is the length of the list and rank `i` runs on the `i`-th listed GPU. Default: `HIP_VISIBLE_DEVICES`, else `CUDA_VISIBLE_DEVICES`, else every GPU of the node. |
| `--tp`, `--tp-size` | Optional. Use only the first `--tp` GPUs of the device list, for example `--tp 4` with the default list times on GPUs 0 to 3. Without it the whole list is used. |
| `--sizes` | Message sizes in bytes, each timed as a bf16 tensor, so each must be even. Required. |
| `--modes` | `eager`, `graph`, or both (default both). |
| `--n-rounds` | How many times every backend is timed, each pass with a new random order of the backends. Default 3. |
| `--seeds` | One seed per round, to repeat a schedule. Default random; the launcher prints the seeds it used. `round.py` takes one `--seed` and a `--round` index instead of `--n-rounds`. |
| `--n-iter` | Timed calls (eager) or replays (graph) per size and round, the first of every burst included. Default 40. |
| `--burst` | Calls queued back to back behind one spin kernel. The first of each burst is dropped, so at least 2. Default 2. |
| `--spin-time` | Microseconds of the spin kernel. Default 500. |
| `--calibration-time` | Milliseconds the process spends once, before the first size, measuring how fast the spin clock of its GPU ticks, so that `--spin-time` can be given in microseconds. Default 10. |
| `--warmup` | Untimed calls or replays per size before the timed ones. Default 20. |
| `--ingraph-calls` | Graph mode: all-reduces captured back to back in one graph. Default 10. |
| `--qr-quant`, `--skip`, `--no-default-skips`, `--aiter-dir`, `--sglang-dir`, `--scandir` | The scan options of Step 1. The launcher runs the same scan itself, so `aiter_comms.py` does not need to be run first, and `aiter_comms.csv` is not read. The scan decides which backends are timed and at which regime. `--qr-quant` takes any regime name and follows "Who competes at `--qr-quant`" above. A class that declares it but cannot run it in this setup (for example `INT3` above TP2) is skipped, see below. |
| `--ignore-acr-max-size`, `--ignore-scr-max-size` | Time a custom all-reduce past its cap, see "Past the size cap" above. Both default `1`. |
| `--raw-results-dir` | Where the raw CSVs go. Default `raw_results`. |
| `--output-dir` | Summarize the raw results here once the rounds are done. Default: print the summary command instead. |
| `--allow-lossy` | With `--output-dir`: let lossy backends compete for the champion. |
| `--run-timeout` | Seconds one run, which times every size of one backend, may take before it is killed with its workers. Default 900, `0` waits forever. |
| `--timeout` | Seconds a worker may make no progress before every rank writes its stack. Default 20, `0` turns it off. |

The launcher prints the scan first, then `[i/N] round R <mode>: <backend>` for every run.

**The schedule.** One run is `python -m torch.distributed.run --standalone --nproc_per_node=<GPUs> -m sglang.auto_tune.all_reduce_worker`: it times one backend in one mode at all `--sizes` and writes one CSV. It is the unit that can hang or fail.

- A **round** has one pass per mode. In a pass the backends come in a random permutation (`random.sample`, seeded by the seed of the round), and each backend gets one run.
- `--n-rounds` repeats the round. Every pass takes a new permutation, so a backend never always follows the same neighbour, and clock speed, heat or leftover buffers are spread over different neighbours. The `round` column of the CSV says which round wrote it.

With backends A, B, C, `--n-rounds 2` and mode `eager`, the launcher could start:

| Round | Pass order (random) |
| --- | --- |
| 1 | B C A |
| 2 | A C B |

Each letter is one run. A round finishes all its modes before the next round starts. The total number of runs is `backends x modes x n_rounds`, for example 16 x 2 x 3 = 96. The summary pools all rounds of a backend and mode.

**Skipped is not failed.** A backend that cannot run in this setup is skipped: its run prints `[<backend>] skipped: could not be opened here, <why>` and exits 0. The reason is the exception it raised while opening (for example `DpxHierAllReduce requires pairs`), or that it reported itself unavailable or disabled (for example PyMscclpp without the `mscclpp` module, or a custom all-reduce at a world size it does not support). A class that reports both is judged by `available`: `disabled` is the state the server turns on and off per call through `change_state`, which PyNccl and PyMscclpp leave True after a successful build, so the worker times their calls inside that scope. A backend that declines every `--sizes` value prints `skipped: it declined every size` and also exits 0. Neither writes a CSV, so it simply does not compete. Both are notes in `notes.jsonl`.

**Timeout.** If a run hangs or crashes, `--run-timeout` kills it and its workers, and it writes nothing. The launcher records the failure as a note, goes on with the next run, and lists the failed ones at the end with exit code 1.

### The worker: `all_reduce_worker.py`

One run of the worker times one backend in one mode. The launcher starts it, and it also runs by hand:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -m sglang.auto_tune.all_reduce_worker \
  --reduce-backend aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce \
  --mode graph --sizes 32768 1048576 --n-iter 40 --burst 2 --spin-time 500 \
  --raw-results-dir raw_results
```

`--nproc_per_node` is one process per GPU: each rank binds `cuda:LOCAL_RANK`, and it defaults to 1, which would time an all-reduce against no peer.

**The flow of one process.** Every rank runs this, in step. A step that is a collective is marked, because a rank that skips it leaves the others waiting.

```mermaid
flowchart TD
    start(["torch.distributed.run starts one process per GPU"]) --> args["parse_args"]
    args --> source["unscanned_source: does this image import the trees the scan reads? else exit"]
    source --> init["bind cuda:LOCAL_RANK, arm StackWatchdog, join the NCCL group"]
    init --> open["make the gloo cpu group, scan, open_backend: open only --reduce-backend"]
    open --> facts["read_facts: every attribute of the communicator the timing needs, read once"]
    facts --> opened{"opened on this rank?"}
    opened -- "no" --> skipmsg["rank 0 prints skipped and why, notes it, exit 0, no CSV"]
    opened -- "yes" --> prep["backend.prepare sizes"]
    prep --> bench["time_size for every size, see the next chart"]
    bench --> gather["collective: all_gather_object, every rank's rows to rank 0"]
    gather --> rank0{"rank 0?"}
    rank0 -- "no" --> close
    rank0 -- "yes" --> rows{"any rows?"}
    rows -- "no" --> declined["print declined every size, note it, no CSV"]
    rows -- "yes" --> write["collect_meta, then write_results: one CSV and its .meta.json"]
    write --> close["barrier, backend.close, destroy_process_group, watchdog.close"]
    declined --> close
    skipmsg --> close
```

**Who captures its own graph.** Only a class with a `capture()` scope of its own registers its captured buffers with the peers: in SGLang that is `CustomAllreduce` and `CustomAllReduceV2`, and QuickReduce, PyNccl and PyMscclpp bring none. A class without one is captured plainly and still timed, so a graph run says which it was: `written to <csv> (captured in the class's own capture())` or `(captured plainly: the class brings no capture())`, and the same is `capture: own` or `capture: none` in the `.meta.json` beside the rows. It takes no part in the pooling, where only `META_KEYS` decides. Whether a plain capture replayed what it should is what the graph half of `precision_error` measures.

**What one timed call is.** One out-of-place all-reduce, the call a server makes: the backends compete on the same job, and `GroupCoordinator.all_reduce` hands its result on rather than reducing in place. A backend that reduces into its input instead, which `eager_error` sees when its output is the tensor it was given, is called on a copy, the way `_all_reduce_out_place` clones for PyMscclpp and for its own in-place fallback. That copy is part of what such a backend costs a server, so it is timed with it.

**The flow of one size.** This is `time_size`, with the work in `run_backend`.

```mermaid
flowchart TD
    size["next size: barrier"] --> chk["backend.check on an empty tensor, then collective agree: does every rank accept it?"]
    chk --> ok{"all ranks accept?"}
    ok -- "no" --> declined["rank 0 prints skipped, no rows for this size"]
    ok -- "yes" --> acc["run_backend: eager_error, the backend on a clone against a float32 dist.all_reduce"]
    acc --> mode{"--mode"}
    mode -- "graph" --> cap["capture_graph: eager warmup, capture --ingraph-calls calls inside backend.capture if it has one, barrier"]
    cap --> rep["--warmup replays, then graph_error: a replay against the same calls launched eagerly; precision_error is the larger error"]
    rep --> rung["run = graph.replay"]
    mode -- "eager" --> warm["--warmup eager calls"]
    warm --> rune["run = step"]
    rung --> bursts
    rune --> bursts["time_bursts: --n-iter calls of run in bursts of --burst, see the next chart"]
    bursts --> rows["this rank's rows: one per kept call, with t0, t1 and the precision_error of the size"]
    rows --> agree{"collective agree: did no rank raise?"}
    agree -- "yes" --> append["keep the rows"]
    agree -- "no" --> dropped["rank 0 prints dropped, no rows for this size"]
    append --> next["empty the allocator cache, barrier"]
    dropped --> next
    declined --> nextsize(["next size"])
    next --> nextsize
```

**The flow of the timed calls.** This is `time_bursts` in `all_reduce_worker.py`.

```mermaid
flowchart TD
    b0["next burst of --burst calls: make the anchor, start and end events"] --> b1["barrier: synchronize, then meet the other ranks, so the queue is empty"]
    b1 --> b2["host = perf_counter, then record the anchor event"]
    b2 --> b3["queue the spin kernel torch.cuda._sleep of --spin-time"]
    b3 --> b4["per call: record start, run, record end. The host queues them while the GPU spins"]
    b4 --> b5["barrier: every event of the burst has completed"]
    b5 --> b6["drop the first call; for the others t0 = host + anchor to start, t1 = host + anchor to end"]
    b6 --> more{"more calls?"}
    more -- "yes" --> b0
    more -- "no" --> out(["the kept calls as iter, t0, t1"])
```

The loop in code:

```python
for begin in range(0, n_iter, burst):
    barrier()                                    # synchronize and meet: the queue is empty
    host = time.perf_counter()
    anchor.record()
    torch.cuda._sleep(spin_cycles)               # keeps the GPU busy while the host queues the burst
    for start, end in zip(starts, ends):
        start.record()
        run()                                    # eager: one call; graph: one replay of --ingraph-calls calls
        end.record()
    barrier()                                    # every event of the burst has completed
    for i in range(1, count):                    # the first call of every burst is dropped
        t0 = host + anchor.elapsed_time(starts[i]) / 1e3
        t1 = host + anchor.elapsed_time(ends[i]) / 1e3
```

**Why it is timed this way.**

- The **events** are GPU timestamps: `record()` puts a marker in the stream and the GPU writes the time when it reaches it. So `t1 - t0` is the device time of the call's kernels, not the Python call or a synchronize.
- The **spin kernel** keeps the GPU busy while the host queues the burst, so no launch gap falls between the start event and the kernels.
- The **first call of every burst is dropped**. The ranks leave the barrier microseconds apart, so their spins end apart and the first all-reduce waits for the last rank. The calls queued behind it do not. With the default `--burst 2` half of the `--n-iter` calls are kept.
- **`t0` and `t1` are on the host clock.** Events of different GPUs share no clock, but the ranks of a node share `perf_counter`. Each burst reads it right before its anchor event, on an empty queue, and places the events by their distance from the anchor. The anchor error is a few microseconds, the same for every call of a rank's burst, and the summary takes `max(t1) - max(t0)` over the ranks, the last arrival, so most of it cancels.

The worker averages nothing; `summary_round` does.

**Worker options.** The launcher forwards each of these, and by hand they default as below.

| Option | Meaning |
| --- | --- |
| `--reduce-backend` | Full class name of the communicator to time, as the scan names it. Required. |
| `--mode` | `eager` (default) times each launched call. `graph` times each replay of a captured graph. |
| `--sizes` | Message sizes in bytes. Default 32 KiB to 256 MiB, doubling. |
| `--n-iter` | Timed calls or replays per size, the first of every burst included. Default 40. |
| `--burst` | Calls queued behind one spin kernel, at least 2. Default 2. |
| `--spin-time` | Microseconds of the spin kernel. Default 500. |
| `--calibration-time` | Milliseconds the process spends once, before the first size, measuring how fast the spin clock of its GPU ticks, so that `--spin-time` can be given in microseconds. Default 10. |
| `--warmup` | Warmup calls (eager) or replays (graph) per size, before the timed ones. Default 20. |
| `--ingraph-calls` | Graph mode: all-reduces captured back to back in one graph. Default 10. It goes to the meta file, and the summary divides a graph replay by it. |
| `--round` | The launcher's round, written to every row. Default 0. |
| `--no-default-skips` | Time the classes in the default skip list too. The list is empty, so this changes nothing. |
| `--timeout` | Seconds the worker may make no progress before every rank writes its stack and rank 0 prints the tails. Default 20, `0` turns it off. The worker beats a watchdog every time the ranks meet, so a dump means it is stuck, not that it is slow. The dumps go to `--stack-dir`, which defaults to `<raw results dir>/stacks`. |

### The summary: `summary_round.py`

```bash
python3 -m sglang.auto_tune.summary_round /workspace/raw_results --output-dir /workspace/tune_out
python3 -m sglang.auto_tune.summary_round /workspace/raw_results --output-dir /workspace/tune_out_lossy --allow-lossy
```

For every CSV, size and call it takes the last arrival, `(max(t1) - max(t0)) / calls` over the ranks in microseconds per all-reduce, where `calls` is 1 in eager mode and the `ingraph_calls` of the meta file in graph mode. A rank that started early only waited for the others, and that wait is not the backend's. `summary_<mode>.csv` has the median and the p90 of that over the calls and rounds of each backend and size, with `n_rounds`, `n_calls`, the worst `precision_error`, and `lossy`. `champions_<mode>.csv` has per size the `champion`, the `runner_up` and the `third`, their timings, `gain_pct` and the setup of the meta files. A lossy backend, such as a QuickReduce class swept at `--qr-quant INT4`, is left out of that table, but it is printed under it with the sizes it ran, its worst `precision_error`, how many sizes it beat the champion at and by how much at its best one, so the filter never hides a win. Pass `--allow-lossy` to let it compete instead.

| Option | Meaning |
| --- | --- |
| `--output-dir` | Where `summary_<mode>.csv`, `champions_<mode>.csv` and `notes.csv` go. Default the current directory. |
| `--max-precision-error` | A backend whose `precision_error`, the relative L2 error against a float32 all-reduce or between its graph and its eager calls, is above this is lossy. Default 0.02. |
| `--allow-lossy` | Let lossy backends compete for the champion. Without it they are only reported under the table. |
It stops when the meta files of the rounds differ (another setup, or other timing parameters), naming what differs, and when a CSV lacks a column, which is a CSV of an older version of the worker.
