"""Print each host in a Slurm-style hostlist on its own line.

`scontrol show job` reports NodeList compressed, e.g. `host-p03-g[02,11,16,26]`.
Slurm can expand that with `scontrol show hostnames`, but Spur only gained that
subcommand in v0.15.0, so the MI355X cleanup paths expand it here before
reaping the containers on each node.

Usage: expand_hostlist.py HOSTLIST [HOSTLIST ...]

Unexpandable input is reported on stderr and makes the exit status 1; the
hosts that did expand are still printed.
"""

import re
import sys

_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_TOP_LEVEL_COMMA = re.compile(r",(?![^\[]*\])")


def _split_top_level(hostlist):
    """Split on whitespace, and on commas not followed by a closing `]` before
    the next `[` (i.e. commas outside a bracket group). A stray or unclosed
    bracket then spoils only its own group, not the groups after it."""
    return [p for word in hostlist.split() for p in _TOP_LEVEL_COMMA.split(word) if p]


def _expand_item(item):
    """`7` -> [7]; `08-10` -> [08, 09, 10] (width of the low bound kept)."""
    lo, sep, hi = item.partition("-")
    if not sep:
        if not lo.isdigit():
            raise ValueError(f"bad range item {item!r}")
        return [lo]
    if not (lo.isdigit() and hi.isdigit()) or int(lo) > int(hi):
        raise ValueError(f"bad range item {item!r}")
    return [str(n).zfill(len(lo)) for n in range(int(lo), int(hi) + 1)]


def _expand_host(expr):
    match = _BRACKET.search(expr)
    if not match:
        if "[" in expr or "]" in expr:
            raise ValueError(f"unbalanced brackets in {expr!r}")
        return [expr]
    prefix, rest = expr[: match.start()], expr[match.end() :]
    if "[" in prefix or "]" in prefix:
        raise ValueError(f"unbalanced brackets in {expr!r}")
    tails = _expand_host(rest)
    return [
        prefix + value + tail
        for item in match.group(1).split(",")
        for value in _expand_item(item.strip())
        for tail in tails
    ]


def expand_hostlist(hostlist):
    """Expand one hostlist string. `(null)` (no nodes yet) expands to []."""
    hosts = []
    for part in _split_top_level(hostlist):
        if part != "(null)":
            hosts.extend(_expand_host(part))
    return hosts


def main(argv):
    status = 0
    for part in (p for arg in argv for p in _split_top_level(arg)):
        try:
            hosts = expand_hostlist(part)
        except ValueError as exc:
            print(f"expand_hostlist: skipping {part!r}: {exc}", file=sys.stderr)
            status = 1
            continue
        for host in hosts:
            print(host)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
