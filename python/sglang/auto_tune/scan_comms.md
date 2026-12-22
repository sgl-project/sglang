# `scan_comms.py`

Source-only AST scanner that discovers all-reduce communicator classes in the AITER and SGLang source trees and builds the competitor plan for the all-reduce tuner (`round.py` and `all_reduce_worker.py`). It does not import `torch` or touch a GPU.

## Pipeline

```mermaid
flowchart TD
    in["CLI / library call<br/>--aiter-dir, --sglang-dir, --qr-quant, --skip"] --> dirs

    dirs["_sources(root)<br/>Expand SCAN_DIRS:<br/>• aiter/dist/device_communicators<br/>• aiter/ops/flydsl (skip kernels/)<br/>• sglang/srt/distributed/device_communicators"] --> walk

    walk["_scan_files → _read_source<br/>ast.parse each .py file"] --> cls

    cls{"_is_communicator(class)<br/>Skip classes named _*,<br/>FlyDSLQuickAllReduce, CudaCommunicator,<br/>DeviceCommunicatorBase"}
    cls -- no --> drop1["Ignored"]
    cls -- yes --> meth

    meth["_comm_methods(class), else _inherited_methods<br/>(first same-module base class by plain name<br/>that has a collective)<br/>Match (all_?reduce | fly_ar)<br/>Exclude method prefixes: _, should, init, uses, supports<br/>Exclude method substrings: fused, rmsnorm<br/>Exclude method suffixes: rms, residual, add"] --> sel

    sel["_select_methods<br/>• Prefer outplace* over other methods<br/>• Prefer all_reduce over custom_all_reduce<br/>• Keep lamport_all_reduce as separate entry"] --> found

    found["FoundComm<br/>(qualname, methods, quant, ctor_quant,<br/>regimes, env, cast_env)"] --> plan

    plan["backend_plan(scan, sglang, quant, skip)<br/>• Apply --skip rules<br/>• Resolve --qr-quant regimes<br/>• Check unscanned_source()"] --> out1 & out2

    out1["CLI output<br/>• Printed summary table<br/>• scan_comms.csv"]
    out2["Library output<br/>• OpenerSpec list → round.py / all_reduce_worker.py"]
```

## Key Symbols

| Symbol | Role |
| --- | --- |
| `SCAN_DIRS` | Relative paths scanned in AITER and SGLang trees (`kernels/` and `__pycache__` skipped). |
| `scan_aiter` / `scan_sglang` | Entry points that scan one tree and return `AiterScan` / `SglangScan`. |
| `_comm_methods` / `_select_methods` | Filters candidate methods by name and picks the competition method(s) per class. |
| `backend_plan` | Applies `--qr-quant` and `--skip` to produce the `OpenerSpec` list for `round.py`. |
| `unscanned_source` | Verifies that the imported package matches the scanned source tree or git commit. |
| `classification_rows` / `main` | Formats the table and writes `scan_comms.csv` when run standalone. |
