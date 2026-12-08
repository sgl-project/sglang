# All-reduce tuner

- [launcher](run_allreduce.py)
- [one backend, one mode](timed_benchmark.py)
- [summary](summarize_allreduce.py)
- [raw results layout](raw_results.py)
- [communicator scan](aiter_comms.py)

The commands below need the `sglang` package to be importable, for example from the `python` directory of this repository.

The tuner is three steps. The launcher times every backend and writes raw per-iteration CSVs, with an accuracy check of each backend and size and the setup it ran in. The summary turns the CSVs into a median timing per backend and size and names the champions. The server then reads the champions CSV (see "Use the champions in the server"). Nothing between the launcher and the summary is averaged. One process cannot all-reduce with itself, so each timing session is a `torchrun` with one process per GPU. Each `--sizes` value is a message size in bytes, timed as a bf16 tensor.

At startup the launcher parses `/sgl-workspace/aiter` (`--aiter-dir`) and the SGLang package (`--sglang-dir`). The class names that the scan returns are the competitors, written as full class names, for example `aiter.ops.flydsl.quick_allreduce_int4.QuickAllReduceInt4` on aiter pin `90596736`. Each one that defines a collective method is imported by that name and opened. HIP QuickReduce is opened only when `--qr-quant` is a quant that AITER declares for it. `--qr-quant` defaults to `FP`, which is lossless. The INT codecs are timed only when asked for, and the FlyDSL INT4 classes (`FlyQuickAllReduce`, `QuickAllReduceInt4`) are opened only when `--qr-quant` is `INT4`. A class with no collective method is logged and not timed.

`--skip` leaves named communicators out of the timing. Pass a full class name, or the class name alone. Several names can follow one `--skip`, and the flag can be repeated:

```bash
--skip aiter.ops.flydsl.quick_allreduce_int4.QuickAllReduceInt4
```

Use it when a class is obsolete on the AITER pin under test, or when its accuracy is not acceptable. The built-in skip list is empty, so a class competes unless a run names it. The lossy INT4 classes are not opened at the default `--qr-quant FP` anyway. A skipped class is logged under `Not opened` and is timed by no session, so it has no raw results. A name that matches no scanned class is logged and does not stop the run.

`--scandir` sets which directories or files the scan reads. Without it the scan reads [`DEFAULT_SCAN_DIRS`](aiter_comms.py#L31-L35):

| Default entry | Tree |
| --- | --- |
| `aiter/dist/device_communicators` | `--aiter-dir` |
| `aiter/ops/flydsl/quick_allreduce*.py` | `--aiter-dir` |
| `sglang/srt/distributed/device_communicators` | `--sglang-dir` |

The second entry covers both FlyDSL layouts: `quick_allreduce.py` on current AITER and `quick_allreduce_int4.py` on older pins such as `90596736`.

- A relative path is looked up under `--aiter-dir` and under `--sglang-dir`, and is read from whichever tree has it. An absolute path must lie inside one of the two trees.
- `*` is expanded, so `aiter/ops/flydsl/*.py` works. A path that neither tree has is ignored.
- Giving `--scandir` replaces the defaults. List the SGLang directory as well if SGLang's communicators should still compete.
- Several paths can follow one `--scandir`, and the flag can be repeated.
- The class names come from the file path, so keep the path relative to the tree root.
- The run logs the entries under `Scan directories`.

```bash
--scandir aiter/dist/device_communicators aiter/ops/flydsl/quick_allreduce.py sglang/srt/distributed/device_communicators
```

## Run

```bash
python -m sglang.auto_tune.run_allreduce --help
```

`run_allreduce` is a plain Python process, not a `torchrun` one. It takes the scan options above and these:

| Option | Meaning |
| --- | --- |
| `--tp` | GPUs per timing session (`torchrun --nproc_per_node`). |
| `--sizes` | Message sizes in bytes. |
| `--modes` | `eager` (calls launched from Python), `graph` (calls captured into a CUDA graph), or both. Default both. |
| `--runs` | How many times the whole sweep is repeated. Default 3. |
| `--ingraph-calls` | Graph mode: all-reduces captured back to back in one graph. Default 10. |
| `--warmup` | Untimed calls or replays before each timed loop. |
| `--iters-small`, `--iters-large` | Timed iterations for sizes up to 1 MB and above it. |
| `--raw-results-dir` | Where the raw CSVs go. Default `raw_results`. |
| `--run-timeout` | Seconds one backend's session may take before it is killed. Default 900. |
| `--timeout` | Seconds between stack dumps, see below. |

```bash
python -m sglang.auto_tune.run_allreduce \
    --tp 8 --runs 3 --modes eager graph \
    --raw-results-dir /workspace/inference-testing/ar-tune/raw \
    --sizes 16384 65536 262144 1048576 4194304 16777216 67108864
```

`--qr-quant` defaults to `FP`, which is lossless. Add `--qr-quant INT4` to time the INT codecs as well. They are lossy, so the summary keeps them out of the champions unless `--allow-lossy` is given.

For every run, every mode and every backend the launcher starts `torchrun -m sglang.auto_tune.timed_benchmark --reduce-backend <class> --mode <mode> ...`, so a backend that hangs or crashes costs only its own session: it is killed after `--run-timeout`, the sweep goes on, the failed sessions are listed at the end and the exit code is 1.

**Rotation.** Run `r` starts the backend order at place `r`: with backends A, B, C the runs go A B C, then B C A, then C A B. Whatever a backend inherits from the one before it (GPU clocks, heat, leftover workspaces) then falls on a different neighbour each time, and the summary pools the runs. Use at least as many runs as there are backends to give each backend every position once.

`timed_benchmark` can also be started by hand for one backend and one mode:

```bash
torchrun --standalone --nproc_per_node=8 -m sglang.auto_tune.timed_benchmark \
    --reduce-backend aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce \
    --mode graph --sizes 65536 1048576 --raw-results-dir raw_results
```

## Raw results

Each session writes one CSV:

```text
<raw-results-dir>/<backend>_<mode>/<backend>_<timestamp>.csv      for example
raw_results/aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce_graph/
    aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce_20261208T130509.csv
```

`<backend>` is the full class name, `<mode>` is `eager` or `graph`, the timestamp is `YYYYmmddTHHMMSS` of the write. A write never replaces an existing file. The CSV is the `iterations` frame of the session, one row per rank, size and iteration:

| Column | Meaning |
| --- | --- |
| `it` | Iteration number within the size. |
| `rank` | The rank that took the time. |
| `size` | Message size in bytes. |
| `t0` | `time.perf_counter()` in seconds, just before the call (eager) or the graph replay (graph), after a `torch.cuda.synchronize()`. |
| `t1` | `time.perf_counter()` in seconds, after the call and a `torch.cuda.synchronize()`. |
| `calls` | All-reduces inside one timed unit: 1 for eager, `--ingraph-calls` for graph. |
| `rel_l2` | The backend's output against a float32 `dist.all_reduce` of the same input, `‖out − ref‖ / ‖ref‖`. `inf` when the output is not finite. One value per rank and size. |
| `max_abs` | The largest absolute difference of the same comparison. |

Beside every CSV is `<csv name>.meta.json` with the setup the run measured in: `tp_size`, `gfx`, `partition` (SPX/DPX, from `rocm-smi`), `aiter_pin` (git commit of the aiter tree, else its version), `qr_quant`, `qr_cast_bf16_to_fp16` and `fly_algorithm`. A champion is only the right choice for the setup it was measured in.

`t1 - t0` is not a kernel time. It is the Python call, the launch, the GPU execution including the wait for the slowest peer, and the synchronize round trip. Ranks synchronize with a barrier before every iteration, so iteration `it` is the same collective on every rank.

## Summary

```bash
python -m sglang.auto_tune.summarize_allreduce raw_results --output-dir tune_out
```

It takes any number of raw directories (the raw-results dir itself, or single `<backend>_<mode>` directories) and writes, for each mode found:

- `summary_<mode>.csv`: `backend | size | timing | p90 | runs | rel_l2 | lossy`.
- `champions_<mode>.csv`: `size | champion | timing_champion | runner_up | timing_runner_up | gain_pct`, then the setup as constant columns (`tp_size`, `gfx`, `partition`, `aiter_pin`, `qr_quant`, `qr_cast_bf16_to_fp16`, `fly_algorithm`).

`timing` is in microseconds per all-reduce, from the last rank's arrival to the last rank's end: `(max over ranks of t1 − max over ranks of t0) / calls` in every iteration, and `timing` is the median of that over all iterations of all CSVs of the backend and size. The ranks leave the barrier a little apart and a rank that left early only waits, so the span does not start at each rank's own `t0`. It still includes the Python call and the launch. `p90` is the 90th percentile of the same values, so a backend with a good median and a long tail shows up. `runs` is the number of CSVs that went in.

`rel_l2` is the largest error over the runs and ranks. A backend above `--max-rel-l2` (default 0.02; the lossless kernels measure about 0.002 to 0.004, INT4 about 0.11) is `lossy` and does not compete unless `--allow-lossy`. Raw results written before the check have no `rel_l2` and are not treated as lossy.

The champion of a size is the backend with the smallest `timing` (ties go to the smaller name), the runner-up the next one. A new champion must beat the champion of the size below by `--min-gain` percent (default 3, `0` turns it off) to replace it, so neighbouring sizes do not flip on noise. `gain_pct` is how much faster the champion is than the runner-up, in percent of the runner-up's timing, and is negative when the previous champion was kept although another backend was a little faster. A size timed by one backend has no runner-up, and a backend that skipped a size is not in that size's ranking.

Raw results measured in different setups (any of the setup keys differing) are not pooled: the summary stops and names the keys. Summarize one setup at a time.

The summary only reads CSVs, so it runs anywhere pandas is installed, with no GPU.

## Use the champions in the server

The server side is the `reduce_tuned_injection` branch, which stacks on this one. Point it at the champions CSVs of one setup:

```bash
export SGLANG_TUNED_EAGER_CONFIG=/workspace/inference-testing/ar-tune/out/champions_eager.csv
export SGLANG_TUNED_GRAPH_CONFIG=/workspace/inference-testing/ar-tune/out/champions_graph.csv
```

- The eager table picks the kernel of calls launched from Python, the graph table the kernel of calls captured into a CUDA graph. Either may be unset, which keeps the built-in order for that stage. The mode is read from the `_eager` / `_graph` suffix of the file name.
- A call uses the champion of the largest measured size that does not exceed its tensor. A tensor smaller than every measured size uses the smallest.
- The server reads `size`, `champion` and the setup columns. A table for another `tp_size` or `gfx` is refused and the built-in order is kept. `qr_quant`, `qr_cast_bf16_to_fp16` and `fly_algorithm` come from the setup columns.
- The old `allreduce_configs_<mode>.json` files are not read any more.

## What the numbers are

A timing is for all-reduces back to back with every rank arriving together, on an idle device, with nothing between the calls. It includes the Python call and the launch, so an eager timing is not a kernel time. It does not see a rank that arrives late, the kernels around the all-reduce, or the cache they leave behind. Treat a champion table as a starting point until it has been checked on the real workload.

## Tests

```bash
cd python && python3 -m unittest discover -s ../test/manual/auto_tune -p 'test_*.py' -v
```

They run without a GPU (the launcher command test needs torch and is skipped without it).

## Stack dumps

If you see messages like

```
  File "/sgl-workspace/sglang/python/sglang/auto_tune/timed_benchmark.py", line 214 in bench_impl
  File "/sgl-workspace/sglang/python/sglang/auto_tune/timed_benchmark.py", line 330 in main
  File "/sgl-workspace/sglang/python/sglang/auto_tune/timed_benchmark.py", line 360 in <module>
  File "<frozen runpy>", line 88 in _run_code
  File "<frozen runpy>", line 198 in _run_module_as_main
```

(especially in graph capture mode), wait; the process most likely continues.

While a timed_benchmark process runs, each rank writes its Python stack to `/tmp/ar-tune-stacks/rank<N>.txt`, where `N` is the global rank. Set `ALLREDUCE_TUNE_STACK_DIR` to use another directory.

- `--timeout S` (default `20`, given to `run_allreduce` or `timed_benchmark`) sets how often a rank dumps. The timer starts when the process starts and repeats every `S` seconds. It is not a stall detector: a slow but healthy size also produces dumps. Use `--timeout 0` to turn dumps off. Raise it, for example to `240`, when sizes take a long time, so the dumps do not bury the results.
- Each run overwrites the files at startup. Later dumps in the same run are appended.
- Rank 0 also prints the last 8 lines of every rank's file to the terminal, under `===== where each rank is =====`, starting `S + 5` seconds after launch and then every `S` seconds.

To look at one rank:

```bash
tail -n 60 /tmp/ar-tune-stacks/rank1.txt
grep -n 'File' /tmp/ar-tune-stacks/rank1.txt | tail -n 20
```

How to read a dump:

- A rank inside `torch.cuda.synchronize` or a kernel launch is waiting on a GPU kernel. The custom kernels spin-wait on their peers.
- A rank inside `barrier`, `broadcast_object_list` or another collective is waiting on another rank.
- If a rank's file has a `Fatal Python error: Segmentation fault` section, that section is the crash. If it has none, the process did not reach the fatal handler. Then find the size and backend that were running in the last terminal lines: `  [i/N] <bytes>B` is the size, and the `  <class>: ...` line after it is the backend.
