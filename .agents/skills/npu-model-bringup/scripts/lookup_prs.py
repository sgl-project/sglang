"""Find public Ascend PRs or search an existing checkout without fetching history."""

import argparse
import json
import os
import re
import subprocess
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPOS = ("sglang", "sgl-kernel-npu")
MAX_RESULTS = 4


def public_topic(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_. -]{1,63}", value) or re.search(
        r"\b\d+(?:\.\d+){3}\b|\b(?:gh[pousr]_|github_pat_|sk-)", value, re.I
    ):
        raise argparse.ArgumentTypeError(
            "use a short public architecture or feature name"
        )
    return value.strip()


def relevant(repo: str, title: str) -> bool:
    if re.search(r"\b(docs?|cookbook|diffusion|nightly)\b", title, re.I):
        return False
    return repo.endswith("/sgl-kernel-npu") or bool(
        re.search(r"\b(npu|ascend)\b", title, re.I)
    )


def shortlist(items: list[dict]) -> list[dict]:
    # Titles only prioritize inspection. A later fix can have the same title as a launch PR.
    ordered = sorted(items, key=lambda item: item["date"])
    selected = []
    for pool, pattern in (
        (ordered, r"support|adapt|bring.up|enable|add model"),
        (reversed(ordered), r"fix|revert|correct|regression"),
        (reversed(ordered), r"perf|optimi|fus(?:e|ion)|speed|reduce"),
    ):
        for item in pool:
            if item not in selected and re.search(pattern, item["title"], re.I):
                selected.append(item)
                break
    for item in reversed(ordered):
        if len(selected) == MAX_RESULTS:
            break
        if item not in selected:
            selected.append(item)
    return selected


def sample_files(paths: list[str]) -> list[str]:
    source = [p for p in paths if p.startswith(("python/", "csrc/", "src/"))]
    return (source or paths)[:4]


def github(path: str) -> dict:
    request = Request(
        "https://api.github.com/" + path,
        headers={
            "User-Agent": "ascend-pr-lookup",
            "Accept": "application/vnd.github+json",
        },
    )
    with urlopen(request, timeout=8) as response:
        return json.load(response)


def merged_paths(repo: str, number: int) -> dict:
    pr = github(f"repos/{repo}/pulls/{number}")
    sha = pr["merge_commit_sha"]
    if (
        not pr["merged_at"]
        or pr["base"]["ref"] != "main"
        or not re.fullmatch(r"[a-f0-9]{40}", sha)
    ):
        raise ValueError("unverified merge")
    # PR file lists can differ from the final merge.
    commit = github(f"repos/{repo}/commits/{sha}?per_page=30")
    if commit["sha"] != sha:
        raise ValueError("unexpected commit")
    return {
        "merge_commit": sha,
        "sample_files": sample_files([f["filename"] for f in commit["files"]]),
    }


def lookup(repo: str, topic: str) -> dict:
    result = {"status": "ok", "candidates": [], "truncated": False}
    matches = {}
    try:
        for tag in ("NPU", "Ascend") if repo.endswith("/sglang") else ("",):
            query = f'repo:{repo} is:pr is:merged base:main in:title "{topic}" {tag}'.strip()
            page = github("search/issues?" + urlencode({"q": query, "per_page": 50}))
            result["truncated"] |= page["incomplete_results"] or page[
                "total_count"
            ] > len(page["items"])
            for item in page["items"]:
                number = int(item["number"])
                merged = item["pull_request"]["merged_at"]
                if merged and relevant(repo=repo, title=item["title"]):
                    matches[number] = dict(
                        number=number,
                        title=item["title"][:160],
                        date=merged,
                        url=f"https://github.com/{repo}/pull/{number}",
                    )
            result["candidates"] = shortlist(list(matches.values()))
            result["truncated"] |= len(matches) > MAX_RESULTS
        for candidate in result["candidates"]:
            candidate.update(merged_paths(repo=repo, number=candidate["number"]))
        if not matches:
            result["status"] = "no_matches"
    except (OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
        result["status"] = "partial" if result["candidates"] else "unavailable"
        result["reason"] = (
            f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        )
    return result


def find_checkout(repo: str) -> Path | None:
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for root in (start, *start.parents):
            if not (root / ".git").exists():
                continue
            if repo.endswith("/sglang") and (root / "python/sglang/srt").is_dir():
                return root
            if repo.endswith("/sgl-kernel-npu") and root.name == "sgl-kernel-npu":
                return root
    return None


def local_history(repo: str, topic: str, checkout: Path) -> dict:
    def git(*args: str) -> str:
        # A partial clone must not trigger a network fetch during offline lookup.
        return subprocess.check_output(
            ["git", "-C", str(checkout), *args],
            env=dict(
                os.environ,
                GIT_NO_LAZY_FETCH="1",
                GIT_ALLOW_PROTOCOL="",
                GIT_TERMINAL_PROMPT="0",
            ),
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            timeout=20,
        ).strip()

    result = {"status": "unavailable", "candidates": [], "truncated": False}
    try:
        result["shallow"] = git("rev-parse", "--is-shallow-repository") == "true"
        head = git("rev-parse", "--verify", "HEAD")
        result["head"] = head
        pattern = "[-_.[:space:]]*".join(re.findall(r"[A-Za-z0-9]+", topic))
        log = git(
            "log",
            "--no-show-signature",
            "--no-notes",
            "-i",
            "-E",
            f"--grep={pattern}",
            "--format=%H%x09%P%x09%cI%x09%s",
            head,
            "--",
        )
        matches = []
        parents = {}
        for line in log.splitlines():
            sha, parent_ids, date, title = line.split("\t", 3)
            if not relevant(repo=repo, title=title):
                continue
            parents[sha] = parent_ids.split()
            item = dict(commit=sha, date=date, title=title[:160])
            pr = re.search(r"\(#(\d+)\)\s*$|^Merge pull request #(\d+)\b", title)
            if pr:
                item["number"] = int(pr[1] or pr[2])
            matches.append(item)
        result["candidates"] = shortlist(matches)
        result["truncated"] = len(matches) > MAX_RESULTS
        for item in result["candidates"]:
            sha = item["commit"]
            # A shallow boundary has no visible parent. The whole tree is not a patch.
            if parents[sha]:
                paths = git(
                    "diff-tree",
                    "-r",
                    "--no-renames",
                    "--name-only",
                    "--no-commit-id",
                    parents[sha][0],
                    sha,
                    "--",
                )
                item["sample_files"] = sample_files(paths.splitlines())
        result["status"] = (
            "ok" if matches else ("shallow_miss" if result["shallow"] else "no_matches")
        )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        result["status"] = "partial" if result["candidates"] else "unavailable"
        result["reason"] = type(exc).__name__
    return result


def search(repo: str, topic: str, checkout: Path | None, local_only: bool) -> dict:
    result = {"repo": repo, "topic": topic}
    if not local_only:
        result["github"] = lookup(repo=repo, topic=topic)
        if result["github"]["status"] == "ok":
            return result
    checkout = checkout or find_checkout(repo)
    result["git"] = (
        local_history(repo=repo, topic=topic, checkout=checkout)
        if checkout
        else {"status": "no_checkout", "candidates": []}
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--public-topic",
        required=True,
        type=public_topic,
        help="public model family or feature name",
    )
    parser.add_argument("--repo", choices=REPOS, default="sglang")
    parser.add_argument("--checkout", type=Path, help="local Git checkout for fallback")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="skip GitHub and search local HEAD only",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            search(
                repo=f"sgl-project/{args.repo}",
                topic=args.public_topic,
                checkout=args.checkout,
                local_only=args.local_only,
            )
        )
    )


if __name__ == "__main__":
    main()
