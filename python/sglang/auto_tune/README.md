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
| `--skip` | Class names to mark as skipped, as a full name or the class name alone. |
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
| `skipped` | Named in `--skip`. |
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

Sizes are decided per size. A backend that declines a message size (for example one below its minimum) is not timed at that size and has no rows there, so the other backends decide that size.

## What each file does

The tuner times every all-reduce backend (a communicator class from AITER or SGLang) at a set of message sizes and picks the fastest one per size. The files below form a pipeline: scan, launch, time, store, summarize.

| File | What it does |
| --- | --- |
| `aiter_comms.py` | Step 1. Scans the AITER and SGLang source trees (no imports, no GPU) for communicator classes, and decides which ones can compete at the requested `--qr-quant` and with which regime. Runs standalone and writes `aiter_comms.csv`. The other files use it as a library to get the list of backends. |
| `aiter_comms.csv` | Output of `aiter_comms.py`, not source. One row per class. Overwritten at every run. |
| `run_allreduce.py` | The launcher, `python -m sglang.auto_tune.run_allreduce --devices 0,1,2,3,4,5,6,7 --sizes ... --n-iter 2 --n-runs 3`. A plain Python process that starts no server and loads no model. It takes the scanned backends and starts one `torchrun` of `timed_benchmark.py` for every backend, mode and run. In every pass of a run the backends come in a new random order. The `torchrun` repeats its timing round `--n-iter` times back to back. A `torchrun` that hangs or crashes is killed after `--run-timeout` and costs only itself. Failed ones are listed at the end and the exit code is 1. |
| `timed_benchmark.py` | The worker, started by the launcher under `torchrun`. Times one backend in one mode (`eager` or `graph`) at each message size and keeps every iteration, `--n-iter` times back to back. Rank 0 gathers the frames of all ranks, adds each round to one pandas frame in memory, and writes the CSV once after the last round. It also records how far each backend's output is from a float32 `dist.all_reduce`, so lossy codecs can be told apart. |
| `allreduce_tuner.py` | The plumbing behind the launcher and the worker: the scan options on the command line, opening a scanned class as a backend (setting the QuickReduce environment variable, building the communicator), the eager and CUDA-graph timing helpers, and the check that every rank agrees. It is a library, not a command. |
| `raw_results.py` | The layout of the raw results on disk, `<raw dir>/<backend>_<mode>/<backend>_<timestamp>.csv`, and the code that writes and reads those files. Columns: `timestamp`, `it`, `rank`, `size`, `t0`, `t1`, `calls`, `rel_l2`, `max_abs`. |
| `run_meta.py` | Records the setup a measurement is valid for (tp size, gfx arch, partition mode, aiter pin, QuickReduce options, FlyDSL schedule) in a `.meta.json` beside every raw CSV, and checks that runs are consistent. A champion is only right for the setup it was measured in. |
| `summarize_allreduce.py` | `python -m sglang.auto_tune.summarize_allreduce <raw dir> --output-dir out`. Pools the runs (one CSV each) and the iterations in them (told apart by `timestamp`) of each backend and writes `summary_<mode>.csv` (median and p90 per backend and size, `n_runs` CSVs and `n_iter` iterations per CSV pooled) and `champions_<mode>.csv` (the fastest backend per size, with the runner-up and the gain). Lossy backends do not compete unless `--allow-lossy`. A champion must beat the one for the size below by `--min-gain` percent, so neighbouring sizes do not flip on noise. It refuses to pool runs from different setups. |
| `__init__.py` | Only a comment. Import the submodules directly, for example `python -m sglang.auto_tune.run_allreduce`. |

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
| `--qr-quant`, `--skip`, `--aiter-dir`, `--sglang-dir`, `--scandir` | The scan options of Step 1. The launcher runs the same scan itself, so `aiter_comms.py` does not need to be run first, and `aiter_comms.csv` is not read. The scan decides which backends are timed and at which regime. `--qr-quant` takes any regime name and follows "Who competes at `--qr-quant`" above: a class runs `FP` when it does not declare the regime, and is left out when it has no lossless default. A class that declares it but cannot run it in this setup (for example `INT3` above TP2) is skipped, see below. |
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

How the files fit together:

```text
aiter_comms.py  ->  run_allreduce.py  ->  timed_benchmark.py  ->  one raw CSV per pass + .meta.json  ->  summarize_allreduce.py  ->  champions_<mode>.csv
 (scan)              (launch, torchrun per    (time one backend,      (raw_results.py,          (pool, compare, pick
                      backend/mode/run)       uses allreduce_tuner)   run_meta.py)               the champion per size)
```
