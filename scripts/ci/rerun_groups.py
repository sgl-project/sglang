"""Resolve a named group of scripts/ci/rerun_test_groups.json to test files.

    rerun_groups.py <group> [--output PATH]

writes one repo-relative path per line, the form run_suite.py --only-file-list
reads, to PATH or stdout. An entry is a path under test/; one ending in "/"
names every test_*.py below that directory. Stdlib only: check-changes runs it
on a bare runner.
"""

import argparse
import glob
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GROUPS_FILE = os.path.join("scripts", "ci", "rerun_test_groups.json")


def load_groups(repo_root: str = REPO_ROOT) -> dict:
    with open(os.path.join(repo_root, GROUPS_FILE), encoding="utf-8") as f:
        return json.load(f)


def resolve_entries(entries: list, repo_root: str = REPO_ROOT) -> list:
    """Test-dir-relative files (`registered/...`) of a group's entries, in entry
    order without duplicates. Raises ValueError for an entry that names nothing."""
    test_dir = os.path.join(repo_root, "test")
    out = []
    for entry in entries:
        path = os.path.join(test_dir, entry)
        if entry.endswith("/"):
            found = sorted(
                glob.glob(os.path.join(path, "**", "test_*.py"), recursive=True)
            )
        else:
            found = [path] if os.path.isfile(path) else []
        if not found:
            raise ValueError(f"`test/{entry}` names no test file")
        out += [os.path.relpath(p, test_dir) for p in found]
    return list(dict.fromkeys(out))


def resolve_group(name: str, repo_root: str = REPO_ROOT) -> list:
    """Repo-relative test files (`test/registered/...`) of a named group."""
    entries = load_groups(repo_root)[name]
    return [os.path.join("test", p) for p in resolve_entries(entries, repo_root)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("--output", type=argparse.FileType("w"), default=sys.stdout)
    args = parser.parse_args()
    args.output.write("".join(f"{p}\n" for p in resolve_group(args.group)))
