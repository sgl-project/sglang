# Strix Halo / WSL2 idle CPU fix

This directory contains the ROCm runtime workaround and the idle-CPU test for
the SGLang YuE2 server on a Strix Halo APU under WSL2.  The actual scheduler fix
is a normal Python code change in the SGLang package, not a script here.

## Files

```text
scripts/amd/strix_halo/
├── README.md
├── build_hsa_idle_runtime.sh
├── test_idle_cpu.sh
└── patches/
    ├── hsa-async-events-poll-backoff.patch
    └── scheduler-idle-poll.patch
```

## 1. Scheduler idle poll: where the code goes

The code belongs in the SGLang Python package:

```text
python/sglang/multimodal_gen/runtime/managers/scheduler.py
```

Function: `Scheduler.event_loop`, branch `if not items:` (around line 1314).

Current code in this working tree:

```python
items = self.get_next_batch_to_run()
if not items:
    remaining_ms = 0.0
    if self.waiting_queue and self._dynamic_batching_enabled():
        oldest_ts = self.waiting_queue[0][2]
        elapsed_ms = (time.monotonic() - oldest_ts) * 1000.0
        remaining_ms = max(
            0.0, self._batching_delay_s * 1000.0 - elapsed_ms
        )

    if self.receiver is not None:
        if remaining_ms > 0:
            timeout_ms = max(1, int(remaining_ms))
        else:
            timeout_ms = 1000
        self._poller.poll(timeout=timeout_ms)
    else:
        time.sleep(max(0.05, remaining_ms / 1000.0))
    continue
```

Why it works:

- no runnable request: the scheduler blocks in the ZMQ poller instead of
  looping on `recv_reqs()`;
- a new request wakes the poller immediately, so normal latency is unchanged;
- a pending dynamic-batch delay uses its remaining time as the poll timeout;
- a 1 s fallback keeps shutdown responsive.

`patches/scheduler-idle-poll.patch` is the same change as a patch, for another
checkout.  In this repository the change is already applied, so do not apply it
again here (it would fail with "patch does not apply").  To verify:

```bash
cd /home/yiakwy/workspace/Github/sglang-dev
git diff -- python/sglang/multimodal_gen/runtime/managers/scheduler.py
python -m py_compile python/sglang/multimodal_gen/runtime/managers/scheduler.py
```

How to run: restart the server; Python code is picked up on process start.

```bash
bash start_yue2.sh
```

There is no separate build step for this part.  Yes, it can be implemented in
this repository exactly as it is now, and it is generic enough to upstream.

## 2. ROCr `AsyncEventsLoop` workaround (WSL2 only)

WSL2's `/dev/dxg` does not provide interrupt-backed HSA events.  ROCm
7.2.0/7.2.4 falls back to polling with no sleep, so every process that opens
the GPU keeps two `AsyncEventsLoop` threads at ~100% CPU each, even when idle.
The upstream fix (20 us → 2 ms backoff) is
[ROCm/rocm-systems#7898], merged after the 7.2.4 tag.

Build a patched 7.2.4 runtime:

```bash
cd /home/yiakwy/workspace/Github/sglang-dev
bash scripts/amd/strix_halo/build_hsa_idle_runtime.sh
```

Default install location:

```text
/home/yiakwy/opt/rocm-hsa-idle/lib/
├── libhsa-runtime64.so.1.18.0
├── libhsa-runtime64.so.1 -> libhsa-runtime64.so.1.18.0
├── libhsa-runtime64.so   -> libhsa-runtime64.so.1.18.0
└── BUILD_INFO.txt
```

The script clones `ROCm/rocm-systems` at `rocm-7.2.4`, applies
`patches/hsa-async-events-poll-backoff.patch`, and builds only
`hsa-runtime64`.  It uses `/opt/rocm/llvm/bin/clang++` and private `-dev`
headers, so it works without root.

`start_yue2.sh` then launches only the server with:

```bash
HSA_ENABLE_DXG_DETECTION=1
LD_PRELOAD=/home/yiakwy/opt/rocm-hsa-idle/lib/libhsa-runtime64.so.1
```

The preload is scoped to the server command; the health-check `curl` does not
inherit it.  Disable the workaround with:

```bash
SGLANG_YUE2_HSA_IDLE=0 bash start_yue2.sh
```

On bare-metal Linux with `/dev/kfd`, ROCr uses interrupt-backed events and this
workaround is normally unnecessary.

## 3. Idle CPU test (`vmstat` + `/proc` thread ticks)

```bash
cd /home/yiakwy/workspace/Github/sglang-dev
bash scripts/amd/strix_halo/test_idle_cpu.sh
```

Options:

```text
--seconds N       measurement window (default 10)
--threshold PCT   fail above this percent of one core (default 25)
--pid PID         measure only this process
--url URL         health endpoint (default http://127.0.0.1:30065/health)
```

The script reads `/proc/<pid>/task/*/stat` before/after the window and reports
actual CPU-time deltas, so it does not suffer from the lifetime-average
`ps %CPU` value.  It also prints a 3-second `vmstat` window and exits non-zero
if the combined idle CPU is above the threshold.

Example on this machine:

```text
TOTAL                          6.60% of one core  (33 ticks)
top threads:
    1.00%  pid=450945  tid=450985  sglang
    0.80%  pid=450945  tid=450984  sglang
    0.80%  pid=451129  tid=451163  python
    0.80%  pid=451129  tid=451164  python
...
vmstat average idle: 98.7%
RESULT: PASS  (6.60% <= 25.00% of one core)
```

## 4. What `start_yue2.sh` changed

The script is a local helper at the repository root (`start_yue2.sh`), not a
generic SGLang entrypoint; its paths are specific to this machine.

- INT8 checkpoint is now the default (`USE_INT8=1`); `USE_INT8=0` keeps the
  exact bf16 path.
- The selected model is printed at startup, e.g.
  `model=/home/yiakwy/models/yue2-3b (INT8 H128 delta)`.
- `HSA_ENABLE_DXG_DETECTION=1` and `LD_PRELOAD` are added only for the server
  launch when the patched runtime exists.
- OpenMP uses passive waits (`OMP_WAIT_POLICY=passive`, `GOMP_SPINCOUNT=0`,
  `KMP_BLOCKTIME=0`); `OMP_NUM_THREADS` is not clamped.

## 5. Measured result

| process | before | idle after |
| --- | ---: | ---: |
| `sglang serve` (main) | ~200% | ~1% of one core |
| `sgl_diffusion::scheduler` | ~306% | ~4-6% of one core |
| `vmstat` idle | 0% | ~99-100% |

The remaining CPU is the two patched ROCr threads napping (2 ms cap) plus the
1 s scheduler poll; the machine is effectively idle while the model stays
loaded.

A 1024-token / 1024-frame / ODE=2 smoke test on the same build produced 39.6 s
of audio in 53.1 s, with `YuE2 INT8 delta checkpoint loaded on 165 linears`.

[ROCm/librocdxg#60]: https://github.com/ROCm/librocdxg/issues/60
[ROCm/rocm-systems#7898]: https://github.com/ROCm/rocm-systems/pull/7898
