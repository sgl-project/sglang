# SPDX-License-Identifier: Apache-2.0
"""Export a matched GLM-5.3-Flash source pair without changing either checkout."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOS = ("sglang", "sgl-nvidia-mega")
NAMES = ("c61", "tp4-c1", "tp8-c1", "tp16-c1")


def chain(profiles, name):
    steps = []
    while name is not None:
        if name in steps or name not in NAMES:
            raise ValueError(f"Invalid profile dependency {name!r}")
        steps.append(name)
        name = profiles[name]["base"]
    return list(reversed(steps))


def prepare(root, repo, profiles, name, stage, export):
    # The temporary Git index preserves file modes and symbolic links.
    # Keep new objects in scratch space so both checkouts can be read-only.
    objects = stage / (repo + ".objects")
    objects.mkdir()
    source = subprocess.check_output(
        [
            "git",
            "-C",
            root,
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            "objects",
        ],
        text=True,
    ).strip()
    env = dict(
        os.environ,
        GIT_INDEX_FILE=str(stage / (repo + ".index")),
        GIT_OBJECT_DIRECTORY=str(objects),
        GIT_ALTERNATE_OBJECT_DIRECTORIES=source,
        GIT_NO_REPLACE_OBJECTS="1",
    )

    def git(*args, data=None):
        return subprocess.check_output(
            ["git", "-C", root, "-c", "core.autocrlf=false", *args], env=env, input=data
        )

    git("read-tree", "HEAD")
    git(
        "update-index",
        "--force-remove",
        "-z",
        "--stdin",
        data=git("ls-files", "-z", "--", "agentx"),
    )
    for step in chain(profiles, name):
        expected = profiles[step][repo]
        if step != "c61":
            patch = (root / "agentx" / f"{step}.patch").read_bytes()
            if hashlib.sha256(patch).hexdigest() != expected["patch_sha256"]:
                raise ValueError(f"Unexpected patch for {repo} {step}")
            # Zero-context diffs are safe here because we verify both full trees.
            git(
                "apply",
                "--cached",
                "--unidiff-zero",
                "--whitespace=error",
                "-",
                data=patch,
            )
        actual = git("write-tree").decode().strip()
        if actual != expected["tree"]:
            raise ValueError(f"Unexpected {repo} tree for {step}: {actual}")
    if export:
        git("checkout-index", "--all", f"--prefix={stage / 'pair' / repo}/")
    print(f"{repo} {name} {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mega", type=Path, required=True, help="Matching sgl-nvidia-mega checkout"
    )
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument(
        "--output", type=Path, help="New directory for the two complete source trees"
    )
    dest.add_argument(
        "--verify", action="store_true", help="Check all profiles without exporting"
    )
    parser.add_argument("profile", nargs="?", choices=NAMES)
    args = parser.parse_args()
    if args.verify == bool(args.profile):
        parser.error("Select one profile with --output, or use --verify alone")
    roots = (HERE.parent, args.mega.resolve())
    manifest = (HERE / "profiles.json").read_bytes()
    if (roots[1] / "agentx/profiles.json").read_bytes() != manifest:
        parser.error("These checkouts describe different source pairs")
    catalog = json.loads(manifest)
    if catalog["format"] != 1:
        parser.error("Unsupported manifest format")
    profiles = catalog["profiles"]
    out = args.output.absolute() if args.output else None
    if out:
        if out.exists() or out.is_symlink():
            parser.error(f"Destination already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
    for name in [args.profile] if out else NAMES:
        with tempfile.TemporaryDirectory(dir=out.parent if out else None) as tmp:
            stage = Path(tmp).resolve()
            for repo, root in zip(REPOS, roots):
                prepare(root, repo, profiles, name, stage, bool(out))
            if out:
                info = {"profile": name, "sources": profiles[name]}
                (stage / "pair" / "profile.json").write_text(
                    json.dumps(info, indent=2) + "\n"
                )
                (stage / "pair").rename(out)


if __name__ == "__main__":
    main()
