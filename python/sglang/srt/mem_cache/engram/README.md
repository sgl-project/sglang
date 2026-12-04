# HiCache Engram storage

HiCache provides a unified storage interface for immutable Engram tables.
Models supply integer row IDs and interpret the returned bytes; storage backends
own the tables and perform the reads. A TP rank has one `EngramStore`, opened
from `--hi-engram-config` by the first `get_engram_store(layout=layout)` call and
closed by `close_engram_store()`; every `HiCacheEngramTable` of the rank registers
on that store, so they share one layout and one set of buffers. This is
independent of the KV page/key interface. Engram storage does not require
`--enable-hierarchical-cache` or a host KV pool.

The default backend, `MooncakeEngramStore`, uses Mooncake EngramStore to own
local host snapshots and read rows on the caller's CUDA stream. Enable it with
`--enable-hi-engram`. This boolean flag defaults to disabled. Select the backend
through `--hi-engram-config`; `backend` defaults to `local`. Omitting the flag
preserves each model's native implementation. Use `"backend": "flashkv"` with
a checkpoint namespace for FlashKV. The `mooncake` selector is an alias for
`local`; both open `MooncakeEngramStore` over `local_dir`.

## Model integration

Both backends support the Qwen4-Exp PLE and DeepSeek-V4.1 FP8/MXFP4 table
layouts. Additional models can use the same byte-row storage contract.

Qwen's pinned/file and HiCache embeddings share output allocation, gather and TP
reduction in `Qwen4ExpOffloadedEmbedding`. With HiEngram enabled,
`Qwen4ExpHiCacheEmbedding` and DeepSeek's `EngramEmbedding` each describe their
checkpoint columns and owned row range to `HiCacheEngramTable`, which registers
the table with its rank store and handles publication and lookup.

## Usage

Install the CUDA-enabled wheel from
[Mooncake #4701](https://github.com/kvcache-ai/Mooncake/pull/4701), which supplies
`mooncake.engram.EngramStore` and `mooncake._engram_cuda`. The ordinary Mooncake KV
backend does not provide this table API. Native execution does not import it.

Start a supported model with local HiCache Engram storage:

```bash
python -m sglang.launch_server \
  --model-path /models/Qwen3.8-Flash-Next-FP8 \
  --tp-size 4 --ep-size 4 \
  --ple-offload-embedding \
  --enable-hi-engram \
  --hi-engram-config '{"backend": "local", "local_dir": "/dev/shm/sglang-engram"}'
```

Local HiCache Engram storage keeps the table on the host even when native PLE
offloading is disabled. `--ple-offload-embedding` enables Qwen4-Exp's existing
side-stream prefetch. `--ple-offload-backend` and `--ple-offload-dir` configure the
native offloader. HiCache accepts storage options as a JSON object through
`--hi-engram-config`. For Mooncake, supported keys are `backend` (default `local`) and
`local_dir` (default `/dev/shm/sglang-engram`). The config may be omitted when
using these defaults. Malformed JSON, unsupported backends,
unknown keys and invalid directory values are rejected when the Engram component
is constructed, before allocating or loading its embedding weights.

DeepSeek-V4.1 can fetch rows before the layers that need them run:
`SGLANG_OPT_DSV41_ENGRAM_GPU_PREFETCH=1`, off by default, requires CUDA with
CP=DP=1 and is skipped by breakable and piecewise prefill graphs.

## Ownership and ordering

Mooncake local collects each layer's owned shard shape during model construction.
The first publication opens one native Mooncake store for all those tables on that
TP rank and local directory. Each layer publishes its own anonymous snapshot.
Mooncake fixes a native store's tables at construction, so registering a table
after that publication raises; every model on the rank must construct its Engram
layers before the first one finishes loading. The rank's `MooncakeEngramStore`
closes the native store once at rank shutdown. Safetensors sources
supply a row reader; publication reads the owned rows into one staged CPU shard and
copies it into the snapshot. Tensor-only loaders also stage their owned rows. CUDA
lookup pins the snapshot. Worker exit releases the anonymous mapping.

Lookup accepts int32/int64 IDs and returns byte rows on the same device. ID -1
produces zeros for masked shards. CPU lookup is synchronous; CUDA lookup enqueues
on the caller's current stream. Consumers on another stream must wait, as Qwen's
prefetch path already does. Warm up every table and CUDA lookup shape before graph
capture. Destroy graphs and finish outstanding GPU work before closing storage.

A backend that reuses one lookup buffer decides the stream wiring between layers:
results are borrowed, so each layer converts into its own output on the shared
read stream before the next lookup overwrites it. A host-issued read returns
owned rows instead, needs no such ordering, and takes a stream per layer only to
hide its wait; its lookup runs in an eager segment of a breakable graph on every
replay, in decode as well as prefill, whereas a device-issued lookup supports full
graph capture. `models/qwen4_exp.py` wires this up per layer from the store's two
capability flags.

Tables cannot be updated after publication. Restart the engine when changing PLE
weights; live weight reload is not supported for this backend.

## Validation

Validation results and experiment settings are recorded in the PR. The standalone
benchmark and integration-check scripts are maintained with the experiment
artifacts outside the SGLang source tree.

Compare native and HiCache execution in fresh processes with identical inputs,
TP/EP, host offloading, KV capacity and graph settings. Check output tokens and
logprobs under controlled scheduling; measure latency and throughput separately.
For repeatable token comparisons add `--enable-deterministic-inference` with
`--linear-attn-prefill-backend triton`: the native small-batch `hc_mix` fast path
accumulates with unordered floating-point atomics, so even two runs of the same
native configuration can produce different greedy tokens.

## Store ownership

A rank keeps one store and layers keep handles. This is forced by what a lookup
needs, which is allocated once per rank and sliced per table rather than
negotiated per table.

With GPU-initiated reads the rank holds a single output pool; every table's request
is a nonoverlapping slice of it, so the largest rows one lookup may ask for
(`TableRegistration.max_lookup_rows`, which feeds `HiCacheEngramTable._iter_tiles`)
is shared-pool capacity over that table's row width -- a number no per-table object
could know. CPU-issued reads key their staging pools by `(row_bytes, id device,
consumer device)`, so layers of equal width reuse one pinned and registered buffer,
and the rank mounts one GPU reader instead of one per layer. Pinning, registration
and the completion events that guard buffer reuse all scale with the pool count,
and the GPU pool comes out of HBM; a store per layer would multiply all of it and
then size each pool for one layer's worst request. The CPU read worker is one
thread for the rank, and the connection is one per rank per namespace.

Both backends fix their table set at the first publication and reject
`register_table` afterwards, so a store has to outlive the layer that opened it;
`Ownership and ordering` records the resulting construction order. The store is
fetched by `layout` because of the same sharing: one rank serves one row format,
and a second model asking for another layout is rejected instead of opening a
second pool. Handles are closed once, from `Scheduler.release_host_resources`,
after graphs and outstanding reads finish.

## Object map

`Qwen4ExpHiCacheEmbedding` (`models/qwen4_exp.py`) and `EngramEmbedding`
(`layers/engram.py`) are the only classes that know a model's table shape, and
neither touches a backend. Each describes one table to `HiCacheEngramTable`
(`table.py`): a `table_id`, a `layout`, the global row count, the named columns of
the packed row, and the global row range this rank owns. That constructor is the
collection point: it calls `get_engram_store(layout=...)`, which returns the rank's
`EngramStore` (`store.py`) -- `MooncakeEngramStore` or `FlashKVEngramStore`, chosen
by `backend` in `--hi-engram-config` -- and then makes the single
`register_table(table_id, num_rows, row_bytes, owned_range=...)` call whose
`TableRegistration` answers the four questions the model cannot ask the backend
itself: under what key the table lives, which rows this worker addresses, whether
it populates them at all, and how large a lookup may be.

`EngramStore` is the whole backend contract: `register_table`, `publish`, `lookup`,
`prefetch`, `close`, and the two capabilities a model must plan around --
`supports_cuda_graph` (a lookup that copies IDs host-side needs an eager graph
segment, which `arg_groups/cuda_graph_hook.py` already reads from
`EngramOptions.resolve_options` at argument-resolution time, before anything
connects) and `reuses_lookup_buffer` (results are borrowed, so consume them on one
stream). Nothing above the store knows a transport, an address or a file format.

Below the table sits `EngramCheckpoint`, which owns the row layout. `columns` maps
each name to `(width, dtype)` and the constructor accumulates their byte widths
into `row_bytes`, so a row is `[column | column]` and a backend only ever moves
opaque `row_bytes` per row -- DeepSeek registers `weight` and `scale` columns,
Qwen4-Exp one `weight` column and keeps its small `weight_scale` in the model,
applied after the original TP reduction. `initialize()` publishes, then drops the
checkpoint, and the model's own `weight` parameter stays a zero-row placeholder so
the loader still resolves the names without holding a local table. On the read side
`_owned_ids` converts global IDs to the store's row range and masks rows this rank
does not own to `-1`, which backends return as zeros -- the same ownership the
native TP all-reduce already implements, so the collective is unchanged. Each tile
reaches the model through the `convert_rows` callback: `EngramEmbedding`
dequantizes, `Qwen4ExpHiCacheEmbedding` reinterprets bytes. Packing columns into
one row roughly halved lookup time in an alternating-reader microbenchmark, since
a row is the unit of addressing, so two columns meant two fetches per row.

## Deferred publication

Publication reads each table once, and doing that eagerly costs the host memory
the feature exists to free. With a safetensors checkpoint and
`--enable-hi-engram`, the loader never materializes an Engram tensor:
`defer_engram` (`model_loader/loader.py`) makes `_safetensors_file_weights` yield
a `SafetensorRows` handle (`engram/checkpoint.py`) for keys matching
`_ENGRAM_WEIGHT` and ordinary tensors for the rest of the same shard. The handle
carries only the path, shape, dtype and payload offset taken from the validated
header, so the largest tensors in a checkpoint cost a few dozen bytes each on the
way in.

`EngramCheckpoint.load` records that handle against its global row range and
leaves `self.rows` unallocated, and `open_rows` yields `read_rows_into` instead of
a tensor. The backend then asks for the rows it can stage: `read_rows_into`
locates each row's shard with `bisect_right` over the sorted ranges, and
`SafetensorRows.copy_into` fills the caller's buffer with positioned reads bounded
at 32 MiB, except when a single row exceeds that budget. Noncontiguous columns
or dtype conversion require one reusable read buffer per concurrent reader.
The deferred path avoids the packed `self.rows` allocation; the tensor fallback
still retains each table until it is published, in addition to any source tensors
held by the loader. With `--weight-loader-drop-cache-after-load`, each read asks
the OS to evict the whole pages it consumed. `open_rows` also requests eviction
of pages straddling reads when it exits. Cache eviction is best-effort;
`initialize()` then drops the checkpoint.

How finely the table is chopped still belongs to the backend. FlashKV drives
`read_rows_into` per 32 MiB row chunk across its `io_workers` registered slots (8
by default), plus any per-reader conversion buffers. `MooncakeEngramStore` asks
for its whole owned shard in one call and copies it into the local snapshot.
Its peak includes both copies of the current shard and previously published
snapshots. These figures exclude ordinary model weights, checkpoint page cache,
and FlashKV server memory.

Two gaps are worth knowing. The key regex is the only thing that makes a weight
deferrable: a new model whose Engram names it does not match, or a non-safetensors
source, silently takes the eager path and pays the peak this section exists to
avoid. And the whole-file loaders (`INSTANTTENSOR`, `FASTSAFETENSORS`) cannot skip
a payload, so the loader removes their Engram shards from that pass and chains a
deferred `safetensors` iterator over them after the ordinary weights.

## Packed-row decode

The fetched rows still have to become activations. The conversion ran through the
shared gather kernel over an index the adapter built as `torch.arange`;
`engram_dequantize` now applies it to already-selected rows (`HAS_IDS=False`) and
takes several rows per program (`ROWS=16` at `n >= 1024`). Alternating CUDA Graph
microbenchmarks on H20 at dim=256 and block=32 took 49152-row decode from
34.30 to 13.98 us for FP8 and from 37.31 to 18.30 us for MXFP4. Two independent
effects, and the index is the smaller one.
Dropping the IDs, holding one row per program, accounts for 34.30 to 31.73 us
(FP8) and 37.31 to 32.35 us (MXFP4): one allocation and fill kernel, and per
program one dependent load of `ids[row]` plus the indirection that turns a row
into the address its output is written to. Rows per program accounts for almost
all of the rest: 1 to 4 rows gives 31.73 to 14.87 us, and 8 or 16 rows plateau at
13.9 us. A one-row program only has 512 bytes of output to hide the
scale-then-payload dependency chain behind; sixteen of them read one contiguous
4.2 KB block, write 8 KB, and overlap sixteen independent chains. That batching
is available here and not to a scattered gather precisely because these rows are
already adjacent, which is also why the gather path keeps one row per program on
this GPU. FP8 then moves 38.1 MB in 13.98 us (2.7 TB/s), so what remains is
mostly traffic, while MXFP4 moves 31.9 MB in 18.30 us (1.7 TB/s) and is limited
by E2M1 nibble unpacking rather than by bytes. Below a few thousand rows a launch
floor dominates and the change is marginal (768 rows: 3.60 to 3.05 us, 3072: 5.07
to 3.01).

The same 1008-request model workload took 306.194 s versus 306.789 s: effectively
unchanged in a single-run comparison. L2048/C32 reached 369.05 versus 367.75
tokens/s; L128/C1 decreased to 89.65 from 90.81. All fixed-batch tokens/logprobs
and serial throughput outputs remained exact. This supports the local
optimization, not a claim of stable model throughput gain.
