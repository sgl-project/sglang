"""sgl-amd-mono's CPU unit tests, run against this change's SGLang source.

    python scripts/ci/amd_mono_cpu_check.py --pr pr --base base --out mono-cpu-check

sgl-amd-mono (the plugin behind --enable-amd-monokernel) lives in its own repository
and reads SGLang by name. Its ``test/unit`` pins those reads on CPU: the names each
module declares in ``SGLANG_READS``, the code it copied from SGLang, and the
argument lists of the servers its tests launch. This runs that directory twice with
the same plugin checkout, once against the change's SGLang (``--pr``) and once
against the SGLang it lands on (``--base``), and fails on the failures the change
adds. A test that fails on the base too, the same way, is reported as a warning.

The comparison is sgl-amd-mono's own (its scripts/ci/cpu_tests.py, which holds a
plugin PR to the same rule against one SGLang), with the two sides swapped.
"""

import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MONO_URL = "https://github.com/sgl-project/sgl-amd-mono.git"
PYPROJECT = "python/pyproject_other.toml"
# the same pattern scripts/release/bump_sgl_amd_mono_version.py rewrites
PIN_PATTERN = re.compile(r"sgl-amd-mono\.git@([0-9a-f]{40})")
# Arbitrary; test/unit takes about a minute on a GitHub-hosted runner. The workflow's
# job timeout must hold two of these and the install.
TIMEOUT_S = 900
# A failure that only says this runner has no AITER, FlyDSL build or GPU. The
# plugin's own GPU CI judges those tests.
NEEDS_GPU = re.compile(
    r"No module named '(aiter|flydsl\._mlir)|No CUDA GPUs are available"
    r"|Torch not compiled with CUDA enabled|Found no NVIDIA driver|no HIP GPUs"
)
CUT_TENSOR = "tensor(?"
# pytest's junit message for every file that does not import; the reason is in the text
COLLECTION_FAILURE = "collection failure"
SIGNATURE_CHARS = 1000


def _git(*args: str, cwd: Path) -> str:
    # stderr is left alone: git's own message is what explains a failed fetch
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def _pinned_commit(sglang: Path) -> str:
    pins = PIN_PATTERN.findall((sglang / PYPROJECT).read_text(encoding="utf-8"))
    if len(pins) != 1:
        raise SystemExit(f"expected one sgl-amd-mono pin in {PYPROJECT}, found {pins}")
    return pins[0]


def _clone_mono(*, ref: str, dest: Path) -> Path:
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", MONO_URL, str(dest)], check=True)
    # by name, so a branch, a tag and a commit no branch holds any more all resolve
    _git("fetch", "-q", "origin", ref, cwd=dest)
    _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
    return dest


def _signature(element: ET.Element, *, roots: dict[str, Path]) -> str:
    """How a test failed: its message, less what differs between two runs of the
    same failure (checkout paths, pytest's tmp dirs, object addresses)."""
    msg = element.get("message") or element.tag
    if msg == COLLECTION_FAILURE:
        # the exception's lines, e.g. "E   ImportError: cannot import name ..."
        reasons = re.findall(r"^E +(.+)$", element.text or "", flags=re.MULTILINE)
        msg = f"{msg}: {reasons[-1]}" if reasons else msg
    for label, root in roots.items():
        for spelling in (str(root), root.as_posix()):
            msg = msg.replace(spelling, f"<{label}>")
    msg = re.sub(r"/tmp/pytest-of-[^/\s]+/pytest-\d+", "<tmp>", msg)
    msg = re.sub(r"\b0x[0-9a-fA-F]+\b", "0x?", msg)
    return " ".join(msg.split())[:SIGNATURE_CHARS]


def _mask_tensors(msg: str) -> str:
    # A tensor's repr can show uninitialized or random values.
    out, i = [], 0
    while (j := msg.find("tensor(", i)) >= 0:
        depth, k = 0, j + len("tensor")
        while k < len(msg):
            depth += {"(": 1, ")": -1}.get(msg[k], 0)
            if depth == 0:
                break
            k += 1
        if k == len(msg):  # the signature was cut inside the tensor
            return "".join(out) + msg[i:j] + CUT_TENSOR
        out.append(msg[i:j] + "tensor(?)")
        i = k + 1
    return "".join(out) + msg[i:]


def same_failure(a: str | None, b: str | None) -> bool:
    """Whether two signatures are the same failure, a tensor's values aside."""
    if a is None or b is None:
        return False
    a, b = _mask_tensors(a), _mask_tensors(b)
    if a == b:
        return True
    return any(
        x.endswith(CUT_TENSOR)
        and len(x) > len(CUT_TENSOR)
        and y.startswith(x[: -len(CUT_TENSOR)])
        for x, y in ((a, b), (b, a))
    )


def read_junit(xml: Path, *, roots: dict[str, Path]) -> dict | None:
    """Counts, each failure's signature by test ID, and the failures that only
    need AITER or a GPU; None when pytest wrote no junit XML."""
    if not xml.exists():
        return None
    state: dict[str, str] = {}
    failures: dict[str, str] = {}
    gpu_only: set[str] = set()
    for case in ET.parse(xml).getroot().iter("testcase"):
        cls, name = case.get("classname"), case.get("name")
        # a file that did not import has no class name: its ID is its path
        test_id = f"{cls}::{name}" if cls else name
        bad = [c for c in case if c.tag in ("failure", "error")]
        if bad:
            state[test_id] = "failed"
            failures.setdefault(test_id, _signature(bad[0], roots=roots))
            # a file that does not import says why in its text, not its message
            if NEEDS_GPU.search(f"{bad[0].get('message') or ''} {bad[0].text or ''}"):
                gpu_only.add(test_id)
        elif any(c.tag == "skipped" for c in case):
            state.setdefault(test_id, "skipped")
        else:
            state.setdefault(test_id, "passed")
    counts = {s: list(state.values()).count(s) for s in ("passed", "failed", "skipped")}
    return {"counts": counts, "failures": failures, "gpu_only": gpu_only}


def run_unit(*, mono: Path, sglang: Path, tests: str, xml: Path) -> tuple[int, Path]:
    """pytest the plugin's tests with ``sglang`` imported from the given checkout."""
    xml.unlink(missing_ok=True)
    env = dict(os.environ)
    # The checkout's source shadows any installed sglang, whose dependencies stay.
    env["PYTHONPATH"] = os.pathsep.join([str(sglang / "python"), str(mono)])
    cmd = [sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider"]
    # a file that does not import is one failure; the other files still run
    cmd += ["--continue-on-collection-errors", f"--junitxml={xml}", *tests.split()]
    try:
        # stdout carries only the markdown summary; pytest's output is the step log
        rc = subprocess.run(
            cmd, cwd=mono, env=env, timeout=TIMEOUT_S, stdout=sys.stderr
        ).returncode
    except subprocess.TimeoutExpired:
        rc = 124
    return rc, xml


def classify(pr: dict, base: dict | None) -> tuple[list[str], list[str], list[str]]:
    """(new, already on the base, need AITER or a GPU) among the PR side's failures.
    ``base`` is None when there is no base to compare with."""
    on_base = pr["failures"].keys() if base is None else base["failures"]
    # A test that passes on the base and now asks for AITER or a GPU is the change's:
    # both sides run on this runner, so the runner is not what differs.
    gpu_only = sorted(i for i in pr["gpu_only"] if i in on_base)
    failed = sorted(i for i in pr["failures"] if i not in gpu_only)
    if base is None:
        return failed, [], gpu_only

    def is_known(test_id: str) -> bool:
        if same_failure(pr["failures"][test_id], base["failures"].get(test_id)):
            return True
        # A file the base could not import has one ID there, its path; once the
        # change makes it import, its tests are not failures the change added.
        return test_id.partition("::")[0] in base["failures"] and "::" in test_id

    new = [i for i in failed if not is_known(i)]
    return new, [i for i in failed if i not in new], gpu_only


def _names(ids: list[str], limit: int = 5) -> str:
    short = [_code(i.removeprefix("test.unit.")) for i in ids[:limit]]
    more = f" and {len(ids) - limit} more" if len(ids) > limit else ""
    return ", ".join(short) + more


def _annotate(level: str, title: str, text: str) -> None:
    """A GitHub annotation. ``title`` takes no comma: commas separate properties."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        # the runner decodes these three in a workflow command's message
        text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::{level} title={title}::{text}", file=sys.stderr)


def _code(text: str) -> str:
    """Untrusted text as a markdown code span, so the summary does not render it."""
    return "`" + text.replace("`", "'") + "`"


def report(
    *,
    pr_rc: int,
    pr: dict | None,
    base_rc: int | None,
    base: dict | None,
    heading: str,
) -> tuple[list[str], int]:
    """The markdown summary and the exit code."""
    lines = ["## sgl-amd-mono CPU check", "", heading, ""]
    complete = (0, 1)  # pytest ran every test: all passed, or some failed
    if pr is None or pr_rc not in complete:
        what = "wrote no results" if pr is None else f"exited {pr_rc} partway"
        if base_rc is not None and (base is None or base_rc not in complete):
            lines.append(
                f"⚠️ pytest {what} on this change and did not finish on the base "
                f"either (exit {base_rc}): the plugin's tests cannot run here, which "
                "is not this change's. See the step log."
            )
            _annotate("warning", "sgl-amd-mono CPU check", "the tests did not run")
            return lines, 0
        lines.append(f"❌ pytest {what} on this change; see the step log.")
        return lines, 1
    counts = pr["counts"]
    lines += [
        f"With this change: {counts['passed']} passed, {counts['failed']} failed, "
        f"{counts['skipped']} skipped.",
        "",
    ]
    comparable = base is not None and base_rc in complete
    if comparable or base_rc is None:
        new, known, gpu_only = classify(pr, base)
    else:
        # a base run that did not finish vouches for no failure, GPU-only or not
        new, known, gpu_only = classify(pr, {"failures": {}})
    if gpu_only:
        lines.append(
            f"➖ {len(gpu_only)} need AITER or a GPU (the plugin's GPU CI runs "
            f"them): {_names(gpu_only)}"
        )
    if known:
        lines.append(
            f"⚠️ {len(known)} already fail on the base, the same way (not this "
            f"change's; fix them in sgl-project/sgl-amd-mono): {_names(known)}"
        )
        for test_id in known:
            _annotate(
                "warning",
                "sgl-amd-mono CPU check (already on the base)",
                f"{test_id}: {pr['failures'][test_id][:300]}",
            )
    if new:
        if comparable:
            head = f"❌ **{len(new)} new failure(s)**: {_names(new)}"
            advice = (
                "This change breaks the AMD monokernel plugin. Either keep what the "
                "plugin reads (a compatibility alias, the old flag), or first land a "
                "change in sgl-project/sgl-amd-mono that works with both SGLang "
                "versions and rerun this check."
            )
        elif base_rc is None:
            head = f"❌ **{len(new)} failure(s)** (no base given): {_names(new)}"
            advice = "Pass --base to tell this change's failures from the base's."
        else:
            head = (
                f"❌ **{len(new)} failure(s), and the base's run did not finish** "
                f"(exit {base_rc}): {_names(new)}"
            )
            advice = (
                "Without the base's results these cannot be told from failures the "
                "base already has. See the step log for why the base's run stopped, "
                "and rerun the job."
            )
        lines += [
            head,
            "",
            advice,
            "",
            "<details><summary>Messages</summary>",
            "",
        ]
        lines += [f"- {_code(i)}: {_code(pr['failures'][i][:300])}" for i in new]
        lines += ["", "</details>"]
        for test_id in new:
            _annotate(
                "error",
                "sgl-amd-mono CPU check",
                f"{test_id}: {pr['failures'][test_id][:300]}",
            )
    elif not known and not gpu_only:
        lines.append("✅ every test passed")
    else:
        lines.append("✅ no new failure")
    return lines, 1 if new else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pr", required=True, type=Path, help="this change's SGLang")
    ap.add_argument("--base", type=Path, help="the SGLang checkout it lands on")
    ap.add_argument(
        "--mono-ref",
        default="main",
        help="sgl-amd-mono branch or full commit; 'pin' is the monokernels_hip pin",
    )
    ap.add_argument("--mono-dir", type=Path, help="use this plugin checkout as is")
    ap.add_argument(
        "--tests", default="test/unit", help="space-separated paths to pytest in it"
    )
    ap.add_argument("--out", required=True, type=Path, help="junit XML and the clone")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the summary's marks, on any console
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pr_src, base_src = args.pr.resolve(), args.base and args.base.resolve()

    if args.mono_dir:
        mono, mono_ref = args.mono_dir.resolve(), "a local checkout"
    else:
        ref = _pinned_commit(pr_src) if args.mono_ref == "pin" else args.mono_ref
        mono, mono_ref = _clone_mono(ref=ref, dest=out / "sgl-amd-mono"), args.mono_ref
    mono_sha = _git("rev-parse", "--short=10", "HEAD", cwd=mono)

    def side(sglang: Path, name: str) -> tuple[int, dict | None]:
        rc, xml = run_unit(
            mono=mono, sglang=sglang, tests=args.tests, xml=out / f"unit-{name}.xml"
        )
        return rc, read_junit(xml, roots={"mono": mono, "sglang": sglang})

    pr_rc, pr = side(pr_src, "pr")
    base_rc, base = side(base_src, "base") if base_src else (None, None)
    heading = (
        f"`{args.tests}` of sgl-amd-mono `{mono_sha}` ({mono_ref}) on CPU, "
        "against this change's SGLang"
        + (" and against the base's." if base_src else "; no base to compare with.")
    )
    lines, code = report(
        pr_rc=pr_rc, pr=pr, base_rc=base_rc, base=base, heading=heading
    )
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
