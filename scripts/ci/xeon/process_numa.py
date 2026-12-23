"""Snapshot resident pages of large processes inside the nightly container."""

import os
import re
import sys
import time
from collections import Counter
from pathlib import Path


def main():
    epoch = int(time.time())
    page_size = os.sysconf("SC_PAGE_SIZE")
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            # Avoid walking page tables for small helpers and clients.
            if int((proc / "statm").read_text().split()[1]) * page_size < 1024**3:
                continue
            kib = Counter()
            with (proc / "numa_maps").open(errors="replace") as maps:
                for line in maps:
                    size = re.search(r"kernelpagesize_kB=(\d+)", line)
                    page_kib = int(size[1]) if size else page_size // 1024
                    for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
                        kib[int(node)] += int(pages) * page_kib
            for node, total in sorted(kib.items()):
                print(f"{epoch},{proc.name},{node},{total / 1024:.2f}")
        except (FileNotFoundError, ProcessLookupError):
            continue  # A worker exited during the snapshot.
        except PermissionError as exc:
            print(f"NUMA snapshot: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
