# DeepSeek-V4.1-Flash Decode Iteration Time

`steady_iter.py` computes the steady-state decode iteration time (ms/iter) of a
speculative-decoding (DSpark) server from its log.

From each `Decode batch` log line it uses `#running-req` (N), `accept len` (A)
and `gen throughput` (T, token/s):

```
iter_ms = N * A / T * 1000
```

Only windows with exactly `--running` requests are kept, and windows with
throughput below `--min-tput` are dropped (they were interrupted by prefill or
the profiler).

## Usage

```bash
python3 steady_iter.py <server.log> [--running 20] [--min-tput 1000]
```

- `<server.log>`: server log; launch the server with `--decode-log-interval`
  (e.g. 10) so that `Decode batch` lines are printed.
- `--running`: number of concurrent requests to match (default 20, should equal
  the client `--max-concurrency`).
- `--min-tput`: drop windows with gen throughput below this value (default 1000).

The script prints the number of kept/dropped windows, the averaged accept len
and gen throughput, and `iter_ms` with the per-window median/min/max.
