# All-reduce tuner

The tuner times every all-reduce backend it can build, a communicator class from AITER or SGLang, at a set of message sizes, eagerly and inside a CUDA graph, and picks the fastest one per size. It starts no server and loads no model.

| Module | What it does |
| --- | --- |
| `scan_comms.py` | Reads the AITER and SGLang source trees and lists the communicator classes, the collective kind each one offers (`resolve_kind`) and the quantization regimes it declares. Source only: no import, no torch, no GPU. Both a standalone script and the library the other modules get their competitor list from. |
| `all_reduce_tuner.py` | The top-level command. Makes the directory of the sweep, `--output-dir` with the time it started, then runs `round.py` `--n-rounds` times, each with its own seed, and `summary_round.py`. Everything the sweep writes goes inside that one directory. |
| `round.py` | One round: every backend in every mode, once, each in its own `torchrun`, in a random order. It also owns what the others share: the common options, the layout of the raw results, the `.meta.json` and `notes.jsonl`. |
| `all_reduce_backends.py` | Common `AllReduceBackend` interface and the seven family adapters (`CustomARBackend`, `QuickARBackend`, `AiterOpsFlydsl`, `FlyDSLBackend`, `PcieIpcBackend`, `PlainARBackend`, `LamportARBackend`), plus `open_backend()`. |
| `all_reduce_worker.py` | One `torchrun`, one rank per GPU. Opens one backend via `all_reduce_backends.py`, times it at every size, measures its precision and writes one CSV. |
| `summary_round.py` | Pools the rounds (stdlib only, no `pandas`), takes the last arrival of every call and writes `summary_<mode>.csv` and `summary_<mode>.json` (`metadata`, `champions_by_size`, `openers`, `notes`). |

Everything one sweep writes goes into one directory, `--output-dir` with the time the sweep started:

```text
--output-dir tune_out
  ->  tune_out_20261215T104500/          created once by all_reduce_tuner.py
      ├── raw_results/                   --raw-results-dir, passed to every round and worker
      │   ├── <backend>_<mode>/<backend>_<timestamp>.csv + .meta.json
      │   ├── notes.jsonl
      │   ├── bug_reports/               *.md reproducers for non-finite outputs
      │   └── stacks/
      ├── summary_eager.csv  summary_eager.json
      └── summary_graph.csv  summary_graph.json
```

How they interact:

```mermaid
flowchart TD
    trees[("AITER and SGLang source trees")] --> scan["scan_comms.py: AST scan, resolve_kind, backend_plan"]
    scan --> tuner["all_reduce_tuner.py: --n-rounds rounds, one seed each"]
    tuner --> round["round.py: one round, every backend in every mode, shuffled, one torchrun each"]
    round --> worker["all_reduce_worker.py: one backend, one mode, every size, one rank per GPU"]
    worker --> backends["all_reduce_backends.py: open_backend -> AllReduceBackend adapter"]
    worker --> raw[("raw_results: one CSV + .meta.json per run, notes.jsonl, bug_reports/*.md")]
    raw --> summary["summary_round.py: last arrival, pool rounds, median/p90/median_error (stdlib only)"]
    summary --> out[("summary_<mode>.csv and summary_<mode>.json (metadata, champions_by_size, openers, notes)")]
    scan -. "backend_plan (library)" .-> round
    scan -. "backend_plan (library)" .-> worker
```

## Begin: scan the collectives

Scan lists the communicator classes in the AITER and SGLang source trees, and says which of them the tuner would open and at which regime. It reads source files only, so it needs no GPU, no torch and no `sglang` import.

Run it inside the container:

```bash
python3 /sgl-workspace/sglang/python/sglang/auto_tune/scan_comms.py \
  --aiter-dir /sgl-workspace/aiter \
  --sglang-dir /sgl-workspace/sglang/python \
  --qr-quant INT4 \
  --output /workspace/scanned_collectives_int4/
```

Options:

| Option | Meaning |
| --- | --- |
| `--aiter-dir` | AITER source tree to parse, for example `/sgl-workspace/aiter`. Without it AITER is not parsed. |
| `--sglang-dir` | Directory that contains the `sglang` package to parse, for example `/sgl-workspace/sglang/python`. Without it SGLang is not parsed. |
| `--qr-quant` | Regime to ask for, any name: `FP` (default), `FP8`, `INT8`, `INT6`, `INT4`, `INT3`, ... See "Who competes at `--qr-quant`" below. The `regime` column says what each class runs. |
| `--skip` | Class names to mark as skipped, as a full name or the class name alone.  |
| `--output` | CSV file to write, or a directory to write `scan_comms.csv` into; a missing directory is created. Default `scan_comms.csv` in the current directory. |

A tree is parsed only when its option names it, so the example above, which names both, lists the classes of AITER and SGLang together. Drop `--aiter-dir` and only the SGLang classes are listed; giving neither option is refused, because there is nothing to scan. In each tree the scan reads the fixed `SCAN_DIRS` (`aiter/dist/device_communicators`, `aiter/ops/flydsl`, and `sglang/srt/distributed/device_communicators`), skips `kernels/` and `__pycache__/`, and filters out private classes (`_*`) and non-competitors in `SKIP_CLASSES` (`CudaCommunicator`, `DeviceCommunicatorBase`, `FlyDSLQuickAllReduce`, `DpxHierAllReduce`, `HierRingSimpleAllReduce`, `RingSimpleAllReduce`). A class that declares no collective method of its own takes the one of its first base class defined in the same module, so `QuickAllReduceInt4` is planned with the `allreduce` it inherits from `FlyQuickAllReduce`. A base imported from another module is not followed: the scan reads one file at a time and does not resolve imports.

The script prints the scan (the communicators of each tree with the commit that tree is checked out at, the QuickReduce regimes and the FlyDSL quantizations), then a table with one row per class, then the number of rows written.

**The flow of the scan (`scan_comms.py`).** The classification at the end is `backend_plan`, which resolves each class's adapter `kind` (`resolve_kind`) and emits a separate `<class>@lamport` competitor when `lamport_all_reduce` is present.

```mermaid
flowchart TD
    args(["python3 scan_comms.py --qr-quant INT4 ..."]) --> files["_scan_files: walk SCAN_DIRS, skip kernels/ and __pycache__/"]
    files --> parse["ast.parse: skip classes named _* or in SKIP_CLASSES"]
    parse --> found["FoundComm: qualname, selected methods, quant, ctor_quant, regimes, env, cast_env"]
    found --> commit["tree_commit and unscanned_source: check installed aiter/sglang match scanned trees"]
    commit --> each["for every class found"]
    each --> skipq{"named in --skip?"}
    skipq -- "yes" --> skipped["status skipped"]
    skipq -- "no" --> callq{"resolve_kind(methods, quant) != ''?"}
    callq -- "no" --> notopened["status not opened"]
    callq -- "yes" --> regq{"run_regimes at --qr-quant"}
    regq -- "declares regime and FP" --> both["planned twice: class@regime and class@FP (+ class@lamport if lamport_all_reduce)"]
    regq -- "declares regime, without FP" --> planned["planned at regime (+ class@lamport if lamport_all_reduce)"]
    regq -- "other regimes, FP among them" --> planfp["planned at lossless FP, with reason"]
    regq -- "other regimes, none lossless" --> leftout["status left out"]
    both --> out
    planned --> out
    planfp --> out
    skipped --> out
    notopened --> out
    leftout --> out
    out["print scan + table, write scan_comms.csv, warn on unscanned source"]
```



The CSV has one row per class, with these columns:

| Column | Meaning |
| --- | --- |
| `source` | `aiter` or `sglang`: the package the class was read from. |
| `class` | Class name. |
| `qualname` | Full class name, `module.Class`. |
| `methods` | Collective methods the class defines, separated by `;`. |
| `quant_suffix` | Quantization in the class name, for example `INT4` for `QuickAllReduceInt4`. |
| `status` | See below. |
| `regime` | Planned classes: the regime the class runs. `--qr-quant` if the class offers it, `FP` if it offers regimes but not that one, `default` if it offers no regimes (a plain all-reduce). A class that offers `--qr-quant` and `FP` runs both and has one row per regime. |
| `invoked_by` | How that regime is selected. Empty for `default`. |
| `reason` | Why the class runs `FP` instead of `--qr-quant`, or why it is left out or not opened. |

`status` is one of:

| Status | Meaning |
| --- | --- |
| `planned` | The class has a collective method and competes. The scan reads source only, so it does not know whether the class can be constructed. |
| `skipped` | Named in `--skip`. The `reason` column says why. |
| `left out` | The class offers regimes, not `--qr-quant`, and no lossless default. It does not compete at this quant. |
| `not opened` | The class defines no collective method to call. |

### Who is selected at `--qr-quant`

The option picks the regime of the classes that have regimes, and a class competes at it only if its own source declares it or it has a lossless default.

| Class | What it runs when `--qr-quant` is X |
| --- | --- |
| Offers X and lossless `FP` | Both, as two competitors: `<class>@X` and `<class>@FP`. |
| Offers X, without `FP` | Regime X, under its plain class name. |
| Offers regimes, not X, and `FP` among them | `FP` (lossless). The reason column says so. |
| Offers regimes, not X, and no `FP` | Left out. It does not compete. |
| Offers no regimes | Its plain all-reduce, `regime` = `default`. |

**A class that has both runs both.** `--qr-quant INT4` times SGLang's `QuickAllReduce` twice per round and mode, once at `INT4` and once at `FP`, and the two are separate competitors from there on: separate names, separate CSVs, separate rows in `summary_<mode>.csv`. It costs one extra run per such class, and it buys the choice back at the end. The lossy one is the faster of the pair, and whether it may win is decided by `--allow-lossy` in the summary, so a sweep that comes out with lossy champions you do not want to ship is re-summarized rather than re-run. The `@` form appears only for a class that competes twice; a class with one regime keeps its plain name.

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

All other classes (`CustomAllreduce`, `PyNcclCommunicator`, ...) have no regimes.

Examples:

- `--qr-quant FP`: both QuickReduce classes run `FP`, once each. The FlyDSL classes are left out, because INT4 is their only regime and it is lossy.
- `--qr-quant INT4`: both QuickReduce classes run twice, at `INT4` and at `FP`, so six competitors come out of the four classes; FlyDSL runs `INT4` alone, its only regime.
- `--qr-quant INT8`: SGLang `QuickAllReduce` runs `INT8` and `FP`. AITER `QuickAllReduce` runs `FP` alone, since it declares no `INT8`. The FlyDSL classes are left out.
- `--qr-quant FP8`: AITER `QuickAllReduce` runs `FP8` and `FP`. SGLang `QuickAllReduce` runs `FP` alone. The FlyDSL classes are left out.

FlyDSL's INT8 is not in this AITER pin, so `INT8` never runs on FlyDSL. `--skip` still removes a class by name when you want fewer backends.

### Who is left out

A manager that defines no collective method at all is `not opened`, see the status table.

Three gfx1250 helpers, `DpxHierAllReduce`, `HierRingSimpleAllReduce` and `RingSimpleAllReduce`, are skipped by name in `SKIP_CLASSES`. `CustomAllReduceV2` builds them on gfx1250, and their constructors need `pairs` or `num_channels`, which the tuner does not pass.

A backend that declines a message size (for example one below its minimum) is not timed at that size and has no rows there, so the other backends decide that size.


### Which sizes to tune

`--sizes` is required because the sizes that matter are the ones the server will really produce, and they follow from the model and from the server arguments, so they differ per model. One all-reduce of a tensor-parallel group carries the activations of the tokens in the forward pass:

```text
bytes_per_token = hidden_size * dtype_bytes

prefill: tokens_per_forward = min(ISL, chunked_prefill_size)
         chunks_per_request = ceil(ISL / chunked_prefill_size)
         message            = tokens_per_forward * bytes_per_token
decode:  tokens_per_forward = min(concurrency, max_running_requests)
         message            = tokens_per_forward * bytes_per_token
calls:   layers * 2 per forward (attention output, MoE or MLP output)
```

`tokens_per_forward` for prefill is the chunk one request fills alone; when enough requests are waiting the scheduler packs several of them into one chunk, so the largest prefill message is `chunked_prefill_size * bytes_per_token` whatever the input length is.

Qwen3.8-2.4T-A95B (hidden 8192, bf16 activations, 92 layers) at `--chunked-prefill-size 16384` puts one token at 16 KiB, so a decode step of 4 to 256 running requests sends 64 KiB to 4 MiB, a full prefill chunk sends 256 MiB, and one forward pass makes 184 calls. A model with hidden 4096 halves all of that, and a shorter `--chunked-prefill-size` moves the top of the range down: recompute the list rather than reusing this one.

The sizes example below is that range widened at both ends. A tuned table is read with a floor lookup, so a message smaller than the first row inherits the first row's champion: start the list below the smallest decode step the server can take, or that champion is an extrapolation.

| bytes | | bytes | | bytes | |
| --- | --- | --- | --- | --- | --- |
| 2048 | 2 KiB | 393216 | 384 KiB | 12582912 | 12 MiB |
| 4096 | 4 KiB | 524288 | 512 KiB | 16777216 | 16 MiB |
| 8192 | 8 KiB | 786432 | 768 KiB | 25165824 | 24 MiB |
| 12288 | 12 KiB | 1048576 | 1 MiB | 33554432 | 32 MiB |
| 16384 | 16 KiB | 1572864 | 1.5 MiB | 50331648 | 48 MiB |
| 24576 | 24 KiB | 2097152 | 2 MiB | 67108864 | 64 MiB |
| 32768 | 32 KiB | 3145728 | 3 MiB | 100663296 | 96 MiB |
| 40960 | 40 KiB | 4194304 | 4 MiB | 134217728 | 128 MiB |
| 49152 | 48 KiB | 6291456 | 6 MiB | 201326592 | 192 MiB |
| 65536 | 64 KiB | 8388608 | 8 MiB | 268435456 | 256 MiB |
| 98304 | 96 KiB | | | | |
| 131072 | 128 KiB | | | | |
| 196608 | 192 KiB | | | | |
| 262144 | 256 KiB | | | | |

### Past the size cap

A custom all-reduce declines a message above its cap, and the cap is a configuration value, not a hardware limit: SGLang's `_MAX_CAR_SIZE` is 8 MiB, 16 MiB or 128 MiB depending on the architecture, and AITER reads `AITER_CUSTOM_AR_MAX_SIZE`. Above it `should_custom_ar` returns False and the server falls back to NCCL. Most of the sizes in the table above are past the 8 MiB cap.

`--ignore-acr-max-size` (AITER) and `--ignore-scr-max-size` (SGLang) time those sizes anyway, and both default to `1`. Without them a sweep records "declined" for the class at every size past the cap and cannot answer the question that is usually being asked, which is whether the cap should be raised. They also keep the comparison honest: lifting one side only would give that class rows at sizes where the other has none, so the champion there would be decided by the flag rather than by speed. Pass `0` to a flag to stop that class at its cap.

Nothing is faked. The oversized tensor goes through the call the class itself provides for the case, `_all_reduce_impl` in SGLang and `all_reduce(registered_input=...)` in AITER, which on HIP chunks the input through the registered buffer. The tuner does not predict which oversized sizes fit, because that would mean restating the class's buffer layout here: it calls the class, and a size the buffer cannot take is reported as a drop for that size with the exception that raised.

A champion that won past the cap is only usable if the server's cap is raised too, since otherwise the server never takes that path.

**Why the two flags are still there.** A plain sweep never needs them: both default to `1`, which is the behaviour we want, and the only thing passing `0` buys is the opposite. They stay because this is the path that writes an oversized payload through a buffer the class allocated, and the tuner has a history of `SIGSEGV` (`exitcode: -11`) in which a past-cap tensor was the suspect. A segfault takes the whole worker down, so it leaves no note and no row to read, and `--ignore-acr-max-size 0` is how a run confirms or clears that suspicion in one go, without editing the code of a container that is already built. Narrow it to one tree: the flags are separate because AITER and SGLang allocate their buffers differently, so `0` on one side and `1` on the other says which class it is. The run that does this is a diagnosis and not a measurement: with one side capped, the champion past the cap is decided by the flag rather than by speed.



### The tuner: `all_reduce_tuner.py` and one round: `round.py`

Run it inside the container, on the GPUs of a node where no server is running. Before it scans or creates the output directory, both `all_reduce_tuner.py` and `round.py` check the GPU architecture and stop with `NotImplementedError` unless it is `gfx942` or `gfx950`. Four rounds of the 34 sizes above in graph and eager modes, then the summary:

```bash
cd /workspace/sglang/python
python3 -m sglang.auto_tune.all_reduce_tuner \
  --devices 0,1,2,3,4,5,6,7 \
  --qr-quant INT4 \
  --sizes 2048 4096 8192 12288 16384 24576 32768 40960 49152 65536 98304 131072 196608 262144 393216 524288 786432 1048576 1572864 2097152 3145728 4194304 6291456 8388608 12582912 16777216 25165824 33554432 50331648 67108864 100663296 134217728 201326592 268435456 \
  --skip aiter.ops.flydsl.quick_allreduce.QuickAllReduceInt4 \
  --aiter-dir /sgl-workspace/aiter \
  --sglang-dir /sgl-workspace/sglang/python \
  --modes graph eager \
  --n-rounds 4 \
  --n-iter 256 \
  --allow-lossy \
  --output-dir /workspace/tune_2712_tp8_n256_r4
```

```bash
python3 -m sglang.auto_tune.all_reduce_tuner \
  --devices 0,1,2,3,4,5,6,7 \
  --aiter-dir /sgl-workspace/aiter \
  --sglang-dir /sgl-workspace/sglang/python \
  --skip aiter.ops.flydsl.quick_allreduce.QuickAllReduceInt4 \
  --qr-quant INT4 \
  --sizes 2048 268435456 \
  --modes eager graph \
  --n-rounds 2 \
  --n-iter 16 \
  --allow-lossy \
  --output-dir /workspace/tune_tp8_test
```

**Why dispatchers and wrappers are left out.** Three AITER classes are never timed (`SKIP_CLASSES` in `all_reduce_backends.py`), because none of them is a kernel of its own. `CudaCommunicator` is the dispatcher that owns the others: its `all_reduce` takes the first of Gluon, quick reduce, custom all-reduce, symmetric memory and pynccl whose gate accepts the tensor. `DeviceCommunicatorBase` is its base class, whose `all_reduce` is plain `torch.distributed.all_reduce` on the device group, so it times the same RCCL transport the `PyNcclCommunicator` entry already covers, through one more layer of PyTorch. Left in, the dispatcher wins the sizes where the stock order is already the best choice, and the table then names "whatever the order picks" instead of a kernel: a champion the server cannot improve on, and a row that hides which kernel actually ran. Skipping both makes every row a named kernel, which is what a table meant for the server should hold.

`FlyDSLQuickAllReduce` is the third. The example above also skips `QuickAllReduceInt4` by name. Both reach `FlyQuickAllReduce`, so at one algorithm and one codec the three time the same binary to within 0.2% and the champion flips between them for no reason. `QuickAllReduceInt4` only changes two defaults for vLLM, and `FlyDSLQuickAllReduce` adds the policy's schedule choice and a floor on top of the engine. Keeping the engine alone leaves one FlyDSL row per size.

SGLang's `PyNcclCommunicator` is skipped by its full name, because AITER has a class of the same name that stays in. Both make the same out-of-place `ncclAllReduce` call in RCCL, so timing both lets noise pick between them, and a table that names both makes a server open two RCCL communicators for one kernel. A sweep without `--aiter-dir` therefore has no PyNccl row.

`TlxAllReduce` is scanned but opens only where its kernel is safe: gfx950, all ranks on one node, 2, 4 or 8 ranks, and a Triton that keeps volatile spin loops (uTLX 3.9.0.post8 or later, or fbtriton). Stock Triton 3.9.0 compiles away the loops its barriers wait in. The kernel still runs there, but without synchronization, so its timing is too fast and its result can be wrong.

`CustomAllReduceV2` stays in: it chooses between its own kernels and does not call another class of the table. To time a skipped class anyway, for example to ask whether a single kernel beats the stock order, take it out of `SKIP_CLASSES`.


```bash
cd /workspace/sglang/python
python3 -m sglang.auto_tune.all_reduce_tuner \
  --devices 0,1,2,3,4,5,6,7 \
  --qr-quant INT4 \
  --sizes 2048 268435456 \
  --aiter-dir /sgl-workspace/aiter \
  --sglang-dir /sgl-workspace/sglang/python \
  --modes graph \
  --n-rounds 2 \
  --n-iter 16 \
  --allow-lossy \
  --output-dir /workspace/tune_tp8_graph
```

To run a single round directly with `round.py`:

```bash
python3 -m sglang.auto_tune.round \
  --devices 0,1,2,3,4,5,6,7 \
  --qr-quant INT4 \
  --sizes 32768 1048576 \
  --aiter-dir /sgl-workspace/aiter \
  --sglang-dir /sgl-workspace/sglang/python \
  --modes eager graph \
  --round 0 --seed 42 \
  --raw-results-dir /workspace/raw_results
```

**Lossy backends are timed either way.** Every competitor the scan planned runs in every round, and its raw results are written and summarized whatever `--allow-lossy` says. The flag reaches only the champion tables: without it a backend whose `precision_error` is above `--max-precision-error` cannot be champion, runner-up or third, and is listed under the table with the sizes it beat the champion at. Since a class that offers a lossy regime and `FP` competes at both, the lossless alternative is already measured, so changing your mind about lossy champions costs one `summary_round` over the same raw results, not another sweep.

**The scanned tree has to be the imported one.** The worker builds a class the way the scanned source declares it, so a class imported from a tree nobody scanned would be timed as something it is not. `unscanned_source` answers whether `aiter` and `sglang` are imported from inside the scanned trees, or at least from a checkout of the same commit. The scan warns when they are not; the worker exits with `the results cannot be guaranteed correct` before it times anything.

**Where it writes.** The example command above writes everything into `/workspace/tune_tp8_graph_<timestamp>`, laid out as in the preamble: the raw results of every round and worker under `raw_results`, with their notes, stacks and bug reports, and the champion tables beside it. The directory must not exist yet, so a new sweep never lands among the results of an older one, and a later summary cannot pool two sweeps that were never meant to be compared. For this reason the time the sweep started is always added to `--output-dir`, to a path you pass and to the default `all_reduce_tune` alike.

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
| `--qr-quant`, `--skip`, `--aiter-dir`, `--sglang-dir` | The scan options of the scan step. At least one tree is required, and only a named tree competes. The launcher runs the same scan itself, so `scan_comms.py` does not need to be run first, and `scan_comms.csv` is not read. The scan decides which backends are timed and at which regime. `--qr-quant` takes any regime name and follows "Who competes at `--qr-quant`" above. A class that declares it but cannot run it in this setup (for example `INT3` above TP2) is skipped, see below. |
| `--ignore-acr-max-size`, `--ignore-scr-max-size` | Time a custom all-reduce past its cap, see "Past the size cap" above. Both default `1`. |
| `--output-dir` | The directory of this sweep, with the time it started added to the name: `--output-dir /workspace/tune_tp8` writes `/workspace/tune_tp8_20261215T104500`. It must not exist yet. Default `all_reduce_tune` in the current directory. |
| `--raw-results-dir`, `--stack-dir` | Names inside `--output-dir`, defaults `raw_results` and `raw_results/stacks`. An absolute path is refused, because it would scatter the sweep; say where the sweep goes with `--output-dir`. |
| `--allow-lossy` | Let lossy backends compete for the champion in the summary. |
| `--run-timeout` | Seconds one run, which times every size of one backend, may take before it is killed with its workers. Default 900, `0` waits forever. |
| `--timeout` | Seconds a worker may make no progress before every rank writes its stack. Default 20, `0` turns it off. |

The launcher prints the scan first, then `[i/N] round R <mode>: <backend>` for every run.

**The flow of a sweep.** The outer loop is `all_reduce_tuner.py`, the inner one `run_round` in `round.py`.

```mermaid
flowchart TD
    start(["python -m sglang.auto_tune.all_reduce_tuner"]) --> check["parse_checked: refuse options no timing can use, sort the sizes"]
    check --> sweep["_sweep_directory: make --output-dir with the time it started, and root --raw-results-dir and --stack-dir in it"]
    sweep --> dev["resolve_round: the GPU list from --devices and --tp, and the backend names from the scan; exit when the scan found none"]
    dev --> seeds["one seed per round, from --seeds or drawn at random, and printed"]
    seeds --> rloop["next round"]

    subgraph ROUND["run_round in round.py: one round"]
      direction TB
      sched["schedule: for every mode a fresh random permutation of the backends"] --> one["next pair of mode and backend: print the progress line, build the torchrun command line"]
      one --> run["start it in a process group of its own, with HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES set to the device list, so rank i runs on the i-th GPU"]
      run --> wait{"exit 0 within --run-timeout?"}
      wait -- "no: timed out" --> kill["kill the process group, note run failed, go on"]
      wait -- "no: exit code" --> kill
      wait -- "yes" --> nextrun["next pair"]
      kill --> nextrun
      nextrun --> sched
    end

    rloop --> sched
    nextrun --> more{"more rounds?"}
    more -- "yes" --> rloop
    more -- "no" --> summary["run summary_round on the raw results of the sweep, writing the tables beside them"]
    summary --> fail(["report_failures: every failed run on stderr, exit 1 when there was one"])
```

**The unit and the schedule.** One run is `python -m torch.distributed.run --standalone --nproc_per_node=<GPUs> -m sglang.auto_tune.all_reduce_worker`: it times one backend in one mode at all `--sizes` and writes one CSV. It is the unit that can hang or fail. `schedule()` in `round.py` puts those runs in order: it yields the `(mode, backend)` pair of every run of one round, in the order the launcher starts them.

- A **round** has one pass per mode. In a pass the backends come in a random permutation (`random.sample`, seeded by the seed of the round), and each backend gets one run.
- `--n-rounds` repeats the round. Every pass takes a new permutation, so a backend never always follows the same neighbour, and clock speed, heat or leftover buffers are spread over different neighbours. The `round` column of the CSV says which round wrote it.

With backends A, B, C, `--n-rounds 2` and mode `eager`, the launcher could start:

| Round | Pass order (random) |
| --- | --- |
| 1 | B C A |
| 2 | A C B |

Each letter is one run. A round finishes all its modes before the next round starts. The total number of runs is `backends x modes x n_rounds`, for example 16 x 2 x 3 = 96. The summary pools all rounds of a backend and mode.

**Skipped is not failed.** A backend that cannot run in this setup is skipped: its run prints `[<backend>] skipped: could not be opened here, <why>` and exits 0. The reason is the exception it raised while opening (for example `DpxHierAllReduce requires pairs`), or that it reported itself unavailable or disabled (for example PyMscclpp without the `mscclpp` module, or a custom all-reduce at a world size it does not support). 

Some classes report `available`, some report `disabled`, and a few report both. When both are there the worker believes `available`, because for PyNccl and PyMscclpp `disabled=True` does not mean the class is broken: their collective is simply switched off between calls, and the server switches it on for one call at a time with the `change_state` scope. A successful build leaves them switched off, so reading `disabled` would skip two working backends. The worker treats them as usable and runs each call inside `change_state(enable=True)`, the way the server does. 

A backend that declines every `--sizes` value prints `skipped: it declined every size` and also exits 0. Neither writes a CSV, so it simply does not compete. Both are notes in `notes.jsonl`.

**Timeout.** If a run hangs or crashes, `--run-timeout` kills it and its workers, and it writes nothing. The launcher records the failure as a note, goes on with the next run, and lists the failed ones at the end with exit code 1.

### The backend adapters: `all_reduce_backends.py`

Every scanned communicator family is wrapped by one subclass of `AllReduceBackend`. `scan_comms.py` resolves `params["kind"]` once, and `open_backend()` looks up `BACKEND_FOR_KIND[params["kind"]]` so the worker never re-infers the family from method names.

```mermaid
flowchart TD
    call(["open_backend(params, group, device, algorithm)"]) --> lookup["adapter_cls = BACKEND_FOR_KIND[params['kind']]"]
    lookup --> env["_temporary_env(adapter_cls.env(params)): set QuickReduce or AITER_FLY_AR env vars before import"]
    env --> imp["importlib.import_module + _construct(cls, group, device, algorithm)"]
    imp --> wrap["backend = adapter_cls(comm, params)"]
    wrap --> avail["unavailable_reason(comm): check available, else disabled"]
    avail --> restore["restore os.environ"]
    restore --> agree{"collective agree: every rank opened cleanly?"}
    agree -- "no" --> close["backend.close(), return (None, reason)"]
    agree -- "yes" --> ret(["return (backend, '')"])

    subgraph ADAPTERS["AllReduceBackend subclasses (scope() wraps both check and call)"]
      direction LR
      custom["custom: CustomARBackend<br/>should_custom_ar, lift_cap, 16B probe, staging pool"]
      quick["quick: QuickARBackend<br/>env: quant_env + cast_env"]
      quant["quant: AiterOpsFlydsl<br/>min_bytes floor, preload(), empty_like out"]
      fly["fly: FlyDSLBackend<br/>env: AITER_FLY_AR=1, fly_ar()"]
      pcie["pcie: PcieIpcBackend<br/>view(1, -1) / view(-1)"]
      plain["plain / outplace: PlainARBackend<br/>should_all_reduce, all_reduce / outplace_all_reduce (incl. TlxAllReduce)"]
      lamport["lamport: LamportARBackend<br/>should_lamport_ar, lamport_all_reduce"]
    end
    lookup -.-> ADAPTERS
```

### The worker: `all_reduce_worker.py`

One run of the worker times one backend in one mode. The launcher starts it, and it also runs by hand:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -m sglang.auto_tune.all_reduce_worker \
  --reduce-backend aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce \
  --mode graph --sizes 32768 1048576 --n-iter 40 --burst 2 --spin-time 500 \
  --aiter-dir /sgl-workspace/aiter --raw-results-dir raw_results
```

`--nproc_per_node` is one process per GPU: each rank binds `cuda:LOCAL_RANK`, and it defaults to 1, which would time an all-reduce against no peer.

**The flow of one run.** Every rank runs this, in step. A step that is a collective is marked, because a rank that skips it leaves the others waiting.

```mermaid
flowchart TD
    start(["torchrun, one process per GPU: every rank runs main"]) --> guard{"LOCAL_RANK set?"}
    guard -- "no" --> exit1(["exit: it needs one process per GPU"])
    guard -- "yes" --> src{"unscanned_source: does this image import the aiter and sglang trees the scan read?"}
    src -- "no" --> exit2(["exit: the results cannot be guaranteed correct"])
    src -- "yes" --> setup["bind cuda:LOCAL_RANK, arm StackWatchdog, init_process_group nccl, add the gloo group the openers attach to"]
    setup --> plan["plan_scanned_backends: --reduce-backend must be in plan (inside try/finally)"]
    plan --> open["open_backend (all_reduce_backends.py): _temporary_env, import, _construct, adapter wrap, collective agree"]
    open -- "None" --> skipped(["rank 0 prints skipped and why, notes it, exit 0, no CSV"])
    open -- "AllReduceBackend" --> prep["try backend.prepare(sizes) + collective agree; calibrate TimingPlan"]
    prep -- "failed" --> prepfail(["rank 0 notes prepare failed, exit 0, no CSV"])
    prep -- "ok" --> loop

    subgraph SIZE["time_size, then run_backend: once per --sizes value"]
      direction TB
      loop["next size: barrier, backend.check on an empty tensor (inside backend.scope)"] --> agreechk{"collective agree: every rank accepts it?"}
      agreechk -- "no" --> declinedsize["rank 0 prints skipped, no rows for this size"]
      agreechk -- "yes" --> acc["eager_error: backend.call on a clone vs float32 dist.all_reduce, detect in-place"]
      acc --> step["step: one out-of-place call, on a copy when the backend is in-place"]
      step --> mode{"--mode"}
      mode -- "graph" --> cap["capture_graph: eager warmup, then --ingraph-calls calls inside backend.capture()"]
      cap --> gerr["warmup replays, graph_error: replay vs eager, write bug_reports/*.md if non-finite"]
      gerr --> bursts
      mode -- "eager" --> warm["--warmup eager calls"]
      warm --> bursts["time_bursts: --n-iter calls in bursts of --burst, behind spin kernel, CUDA events on host clock"]
      bursts --> agreerun{"collective agree: did no rank raise?"}
      agreerun -- "yes" --> rows["keep this rank's rows: iter, size, backend, mode, quant, t0, t1, precision_error"]
      agreerun -- "no" --> dropped["rank 0 prints dropped, no rows for this size"]
      rows --> next["empty the allocator cache, barrier"]
      declinedsize --> next
      dropped --> next
      next --> loop
    end

    next --> gather["collective all_gather_object: every rank's rows to rank 0"]
    gather --> any{"rank 0 has rows?"}
    any -- "no" --> none(["print declined every size, note it, no CSV"])
    any -- "yes" --> meta["collect_meta: tp_size, gfx, partition, aiter_pin, sglang_pin, timing options, capture own/none"]
    meta --> write["write_results: one CSV and its .meta.json, then print written to"]
    write --> close
    none --> close
    skipped --> close
    prepfail --> close
    close(["barrier, backend.close, destroy_process_group, watchdog.close"])
```

**Who captures its own graph.** Some classes bring a `capture()` scope, and some do not. A class that brings one tells its peers which buffers the graph will use while the graph is being captured, which is what makes the replay safe. In SGLang only `CustomAllreduce` and `CustomAllReduceV2` do that; QuickReduce, PyNccl and PyMscclpp bring no such scope.

A class without the scope is still captured and still timed, just plainly, with no buffers announced to anyone. That is a weaker measurement, so a graph run says which of the two it was: the line it prints ends in `(captured in the class's own capture())` or `(captured plainly: the class brings no capture())`.

It is written down as well. When a run has rows to write, the worker writes the CSV and, next to it, `<csv name>.meta.json`, the setup that run was measured in (`collect_meta`: tp size, GPU architecture, AITER pin, the timing options). The capture goes in there as `capture: own` or `capture: none`.

That matters because of pooling. Pooling is what `summary_round` does with the several CSVs of one backend and mode, one per round: it puts their calls together and reports one median and one p90 per size. Runs measured in different setups must not be put together, so the summary compares their meta files first and refuses when they disagree. Only the keys in `META_KEYS` take part in that comparison, and `capture` is not one of them: it is recorded for you to read, and it never joins or splits anything.

A plain capture could in principle replay the wrong thing, and you do not have to guess whether it did. In graph mode the worker runs the calls twice: once by replaying the graph, once by launching the same calls from Python. It compares the two results, and the difference is the graph part of `precision_error`. A replay that went wrong shows up there as a large error.

**What one timed call is.** One out-of-place all-reduce, the call a server makes: the backends compete on the same job, and `GroupCoordinator.all_reduce` hands its result on rather than reducing in place. A backend that reduces into its input instead, which `eager_error` sees when its output is the tensor it was given, is called on a copy, the way `_all_reduce_out_place` clones for PyMscclpp and for its own in-place fallback. That copy is part of what such a backend costs a server, so it is timed with it.

**The flow of the timed calls.** This is `time_bursts` in `all_reduce_worker.py`:

```python
spin_cycles = int(spin_time * cycles_per_us)
kept = []
for begin in range(0, n_iter, burst):
    count = min(burst, n_iter - begin)           # the last burst can be shorter
    anchor = torch.cuda.Event(enable_timing=True)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
    barrier()                                    # synchronize and meet: the queue is empty
    host = time.perf_counter()
    anchor.record()
    torch.cuda._sleep(spin_cycles)               # keeps the GPU busy while the host queues the burst
    for start, end in zip(starts, ends):
        start.record()
        call()                                   # eager: one call; graph: one replay of --ingraph-calls calls
        end.record()
    barrier()                                    # every event of the burst has completed
    for offset in range(1, count):               # the first call of every burst is dropped
        kept.append((
            begin + offset,
            host + anchor.elapsed_time(starts[offset]) / 1e3,
            host + anchor.elapsed_time(ends[offset]) / 1e3,
        ))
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
| `--timeout` | Seconds the worker may make no progress before every rank writes its stack and rank 0 prints the tails. Default 20, `0` turns it off. The worker beats a watchdog every time the ranks meet, so a dump means it is stuck, not that it is slow. The dumps go to `--stack-dir`, which defaults to `<raw results dir>/stacks`. |

### The summary: `summary_round.py`

```bash
python3 -m sglang.auto_tune.summary_round /workspace/raw_results --output-dir /workspace/tune_out
python3 -m sglang.auto_tune.summary_round /workspace/raw_results --output-dir /workspace/tune_out_lossy --allow-lossy
```

**The flow of a summary.**

```mermaid
flowchart TD
    start(["python -m sglang.auto_tune.summary_round RAW_DIR --output-dir OUT"]) --> notes["_notes_table: count notes.jsonl entries by backend, mode, stage, reason"]
    notes --> find["csv_files: find every <backend>_<mode>/*.csv under raw_dirs"]
    find --> per["_last_arrival (stdlib csv): verify COLUMNS, divide graph replays by meta ingraph_calls, collect per-(size, device) precision_error"]
    per --> pool["summarize: pool rounds per (backend, size) -> median timing, linear p90, n_rounds, n_calls, max precision_error, median_error over (rank, round)"]
    pool --> lossy["lossy: precision_error > --max-precision-error"]
    lossy --> setup{"_setups: do the .meta.json files of a mode agree?"}
    setup -- "no" --> stop(["exit, naming what differs: summarize one setup and one version at a time"])
    setup -- "yes" --> champ["_champions: per size champion, runner_up, timings, median_error_*, gain_pct (excluding lossy unless --allow-lossy)"]
    champ --> excl["_excluded: per lossy backend sizes, worst error, faster_at, best_gain_pct"]
    excl --> write(["write summary_<mode>.csv and summary_<mode>.json (metadata, champions_by_size, openers, notes)"])
```

For every CSV, size and call it takes the last arrival, `(max(t1) - max(t0)) / calls` over the ranks in microseconds per all-reduce, where `calls` is 1 in eager mode and the `ingraph_calls` of the meta file in graph mode. `summary_<mode>.csv` has the median and p90 over the calls and rounds of each backend and size, with `n_rounds`, `n_calls`, the worst `precision_error`, `median_error` over `(rank, round)`, and `lossy`. `summary_<mode>.json` holds `metadata` (`timestamp`, `mode`, `architecture`, `partition`, `tp_size`, `aiter_pin`, `sglang_pin`, `qr_env`, `fly_algorithm`, `allow_lossy`), `champions_by_size` (`size`, `champion`, `runner_up`, `timing_champion`, `timing_runner_up`, `median_error_champion`, `median_error_runner_up`, `gain_pct`), `openers` (per-champion constructor parameters for the server), and `notes`. A lossy backend, such as `<class>@INT4` from a sweep at `--qr-quant INT4`, is left out of `champions_by_size` unless `--allow-lossy` is passed, and is printed under the table with how often it beat the champion anyway.

| Option | Meaning |
| --- | --- |
| `--output-dir` | Where `summary_<mode>.csv` and `summary_<mode>.json` go. Default the current directory. |
| `--max-precision-error` | A backend whose `precision_error`, the relative L2 error against a float32 all-reduce or between its graph and its eager calls, is above this is lossy. Default 0.02. |
| `--allow-lossy` | Let lossy backends compete for the champion. Without it they are only reported under the table. |
It stops when the meta files of the rounds differ (another setup, or other timing parameters), naming what differs, and when a CSV lacks a column, which is a CSV of an older version of the worker.
