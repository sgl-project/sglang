"""Decode iteration time (ms/iter) of a speculative-decoding server from its log.

Every --decode-log-interval steps the scheduler logs
  Decode batch, #running-req: N, ... accept len: A, ... gen throughput (token/s): T
where T = tokens generated in the window / window wall time and A = tokens produced per
request per verify step (accepted drafts + the bonus token). One iteration therefore
yields N*A tokens, so  iter_ms = N * A / T * 1000.

Only windows with exactly --running requests are kept (full concurrency), and windows
with T < --min-tput are dropped: those were interrupted by a prefill (or by the torch
profiler), so they are not pure decode. A and T are averaged over the kept windows.

usage: python3 steady_iter.py <server.log> [--running 20] [--min-tput 1000]
"""
import argparse
import re
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--running", type=int, default=20)
ap.add_argument("--min-tput", type=float, default=1000.0)
args = ap.parse_args()

pat = re.compile(
    rf"Decode batch, #running-req: {args.running},.*?accept len: ([0-9.]+).*?"
    r"gen throughput \(token/s\): ([0-9.]+)"
)
rows = []
with open(args.log, errors="ignore") as f:
    for line in f:
        m = pat.search(line)
        if m:
            rows.append((float(m.group(1)), float(m.group(2))))
kept = [r for r in rows if r[1] >= args.min_tput]
print(f"decode windows with {args.running} running: {len(rows)}, kept {len(kept)} "
      f"(dropped {len(rows) - len(kept)} with throughput < {args.min_tput:g})")
if not kept:
    raise SystemExit("no steady windows: check --running / --decode-log-interval / OUT_LEN")
a = statistics.mean(r[0] for r in kept)
t = statistics.mean(r[1] for r in kept)
per_win = [args.running * r[0] / r[1] * 1000 for r in kept]
print(f"accept len {a:.3f}  gen throughput {t:.1f} tok/s")
print(f"iter_ms {args.running * a / t * 1000:.2f}  "
      f"(per-window median {statistics.median(per_win):.2f}, "
      f"min {min(per_win):.2f}, max {max(per_win):.2f})")
