"""Compare TP4 index fingerprints from one prefill log. No request data needed."""

import argparse
import collections
import json
import re
import sys

RECORD = re.compile(
    r"M31_INDEX_AUDIT rank=(\d+) key=([0-9a-f]{64}) bytes=(\d+) digest=([0-9a-f]{64})"
)


def check(lines, minimum=16):
    pages = collections.defaultdict(dict)
    bad = 0
    lengths = set()
    for line in lines:
        if "M31_INDEX_AUDIT rank=" not in line:
            continue
        hit = RECORD.search(line)
        if not hit:
            bad += 1
            continue
        rank, key, width, digest = hit.groups()
        rank = int(rank)
        lengths.add(int(width))
        previous = pages[key].setdefault(rank, digest)
        if previous != digest or rank not in range(4):
            bad += 1
    complete = sum(set(ranks) == set(range(4)) for ranks in pages.values())
    mismatch = sum(len(set(ranks.values())) != 1 for ranks in pages.values())
    return {
        "ok": (
            complete == len(pages)
            and complete >= max(minimum, 1)
            and len(lengths) == 1
            and 0 not in lengths
            and not mismatch
            and not bad
        ),
        "full_tp4_pages": complete,
        "incomplete_pages": len(pages) - complete,
        "conflicting_pages": mismatch,
        "malformed_or_conflicting_records": bad,
        "page_bytes": sorted(lengths),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType(), nargs="?", default=sys.stdin)
    parser.add_argument("--minimum", type=int, default=16)
    args = parser.parse_args()
    report = check(args.log, args.minimum)
    print(json.dumps(report, sort_keys=True))
    sys.exit(0 if report["ok"] else 1)
