# All-reduce: TLX one-stage vs aiter custom all-reduce

**TLX kernel.** `kernels/ops/communication/tlx_allreduce.py` `_one_stage_kernel`, vendored from fbtriton `tlx.ops` at `cd4203881`.
The wrapper is `srt/distributed/device_communicators/tlx_all_reduce.py`, method `"tlx"` in `parallel_state.py`.

**Flags.** `SGLANG_USE_TLX_ALLREDUCE` (default off) enables it, and `SGLANG_TLX_ALLREDUCE_MAX_BYTES` (default
128 KiB) sets the size limit.

**Baseline.** aiter HIP kernels:
- `ar_ll_gfx9` handles 64 KiB MoE outputs.
- `cross_device_reduce_2stage` handles 128 KiB o_proj outputs.

aiter's TP8 dispatch picks LL up to 64 KiB, one-stage below 80 KiB, and two-stage above that.

## Kernel time (TP8, graph replay, us per call on the slowest rank)

| Size | aiter | TLX one-stage | TLX two-stage |
|---|---|---|---|
| 64 KiB | 8.2 | **5.1** | - |
| 128 KiB | 7.05 | **6.45** | 5.3 on registered input; 7.5 with copy-in |
| 192 KiB and above | wins | loses | - |

The one-stage kernel reads only its own rank's input. So it runs on the caller's tensor with no copy and no
graph-buffer registration, which is why it beats aiter at these sizes.

## In the server

- Both all-reduce sites ran on `_one_stage_kernel`.
- Per-call kernel time on TP0:
  - TLX: p10/p25/p50 of 6.4/7.4/8.9 us.
  - aiter `ar_ll`: 8.0/20.2/48.0 us.
  - aiter `2stage`: 7.6/8.1/9.0 us.
- Step time did not change. Time per all-reduce call is dominated by rank skew, the wait for the slowest rank (about
  165 us per call either way).

## What closes the rest

Nothing is behind at the sizes it handles. Above 128 KiB, a zero-copy TLX two-stage would need aiter-style
graph-buffer registration: a device pointer table filled after capture. A two-stage that copies its input into
staging inside the kernel costs as much as a separate copy-in (7.8 us at 128 KiB), so it was rejected. Prefill has
no TLX all-gather or reduce-scatter.

Nothing from fbtriton is needed.

## Reproduce

`test/manual/kernels/bench_tlx_allreduce.py` (TP8).
