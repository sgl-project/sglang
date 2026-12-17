# HiCache Engram storage

HiCache provides a unified storage interface for immutable Engram tables.
Models supply integer row IDs and interpret the returned bytes; storage backends
own the tables and perform the reads. `EngramStore` defines this contract
through `register_table`, `publish`, `lookup` and `close`, independently of the KV page/key
interface. Engram storage does not require `--enable-hierarchical-cache` or a
host KV pool.

The current backend, `MooncakeEngramStore`, uses Mooncake EngramStore to own
local host snapshots and read rows on the caller's CUDA stream. Enable it with
`--enable-hi-engram`. This boolean flag defaults to disabled. Select the backend
through `--hi-engram-config`; `backend` defaults to `local`. Omitting the flag
preserves each model's native implementation. `backend: "remote"` is reserved
and fails when the Engram component is constructed:
Mooncake's remote table API does not yet support CUDA stream/graph lookup.

## Model integration

Supported: **Qwen4-Exp** (including Qwen3.8-Flash-Next PLE N-gram tables)
and **DeepSeek-V4.1** FP8/MXFP4 Engram tables.

Each rank owns one `EngramStore` in its runtime resources. Each model embedding
owns a `HiCacheEngramTable`, which registers its row layout, assembles checkpoint
components and masks IDs outside the rank's shard. All tables register before
the first publication. Qwen's `Qwen4ExpHiCacheEmbedding` preserves the native
PLE metadata and gather/reduce interface; DeepSeek's `EngramEmbedding` packs
weight and scale columns and uses the existing dequantization kernel.
Hashing, scales, projections, request history, collectives and prefetch scheduling
remain in the model.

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
`--hi-engram-config`. Supported keys are `backend` (default `local`) and
`local_dir` (default `/dev/shm/sglang-engram`). The config may be omitted when
using these defaults. Malformed JSON, unsupported backends,
unknown keys and invalid directory values are rejected when the Engram component
is constructed, before allocating or loading its embedding weights.

## Ownership and ordering

Tables are published at the end of weight loading. Safetensors loaders retain
Engram row references instead of materializing their payloads, and read only this
rank's rows at publication. Reads use at most 32 MiB per checkpoint chunk (or one
row if larger); other tensors keep their usual loading path. Whole-file
accelerator loaders route shards containing Engram weights through this reader.
Tensor-only loaders still stage the owned table rows.

Each table and TP rank owns an anonymous snapshot (`persistent=False`), so
worker exit leaves no named table files and instances cannot reuse stale weights.
After successful publication, the adapter releases its checkpoint state;
only the snapshot retains the table data. Initialization temporarily
holds both copies. CUDA lookup pins the snapshot in full. This is not an
on-demand host page cache; a disk directory does not eliminate the RAM requirement.

Mooncake's `populate` API still needs a complete contiguous CPU table;
the 32 MiB read bound is not a bound on total publication memory.

Lookup accepts int32/int64 IDs and returns byte rows on the same device. ID -1
produces zeros for masked shards. CPU lookup is synchronous; CUDA lookup enqueues
on the caller's current stream. Consumers on another stream must wait, as Qwen's
prefetch path already does. Warm up every table and CUDA lookup shape before graph
capture. Destroy graphs and finish outstanding GPU work before closing storage.

Tables cannot be updated after publication. Restart the engine when changing Engram
weights; live weight reload is not supported for this backend.

## Validation

Validation results and experiment settings are recorded in the PR. The standalone
benchmark and integration-check scripts are maintained with the experiment
artifacts outside the SGLang source tree.

Compare native and HiCache execution in fresh processes with identical inputs,
TP/EP, host offloading, KV capacity and graph settings. Check output tokens and
logprobs under controlled scheduling; measure latency and throughput separately.
