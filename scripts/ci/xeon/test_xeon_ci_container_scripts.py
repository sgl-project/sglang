"""Tests for xeon_ci_start_container.sh / xeon_ci_remove_container.sh against a stub
docker; needs no Xeon host or Docker daemon.

Run: python3 -m unittest scripts/ci/xeon/test_xeon_ci_container_scripts.py
"""

import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
START = HERE / "xeon_ci_start_container.sh"
REMOVE = HERE / "xeon_ci_remove_container.sh"

# Stub docker: tracks containers and volumes in state files and applies the
# helper-image side effects the scripts rely on. `run -dt` waits FAKE_RUN_DELAY
# before the container exists, widening the window a concurrent start could race into.
DOCKER = textwrap.dedent(
    r"""
    #!/usr/bin/env python3
    import fcntl, json, os, sys, time
    from pathlib import Path

    args = sys.argv[1:]
    root = Path(os.environ["FAKE_ROOT"])
    with (root / "docker.jsonl").open("a") as log:
        log.write(json.dumps({"args": args}) + "\n")

    def update(kind, fn):
        state = root / f"{kind}.txt"
        with (root / "state.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cur = state.read_text().split() if state.exists() else []
            state.write_text("\n".join(fn(cur)) + "\n")

    def mounts():
        return {
            args[i + 1].split(":")[1]: args[i + 1].split(":")[0]
            for i, a in enumerate(args)
            if a == "-v" and ":" in args[i + 1]
        }

    cmd = args[0] if args else ""
    if cmd == "ps":
        state = root / "containers.txt"
        print(state.read_text() if state.exists() else "")
    elif cmd == "rm":
        update("containers", lambda n: [x for x in n if x != args[-1]])
    elif cmd == "volume" and args[1] == "create":
        update("volumes", lambda n: n + [args[-1]])
    elif cmd == "volume" and args[1] == "rm":
        update("volumes", lambda n: [x for x in n if x != args[-1]])
    elif cmd == "run" and "--rm" in args:
        m = mounts()
        if "find" in args and "-delete" in args:
            for p in Path(m["/o"]).iterdir():
                p.unlink() if p.is_file() else __import__("shutil").rmtree(p)
        elif any("mknod" in a for a in args):
            for f in ("token", "stored_tokens"):
                (Path(m["/u"]) / f).touch()
    elif cmd == "run":
        time.sleep(float(os.environ.get("FAKE_RUN_DELAY", "0")))
        update("containers", lambda n: n + [args[args.index("--name") + 1]])
    """
).lstrip()


class XeonContainerScriptsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="xeon-ci-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for d in ("bin", "home", "ws"):
            (self.tmp / d).mkdir()
        docker = self.tmp / "bin" / "docker"
        docker.write_text(DOCKER)
        docker.chmod(0o755)
        self.overlay_root = self.tmp / "home/.cache/sglang-xeon-ci-pr-overlay"

    def env(self, **extra):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("GITHUB_", "HF_", "XEON_CI_"))
        }
        env.update(
            PATH=f"{self.tmp / 'bin'}:{os.environ['PATH']}",
            HOME=str(self.tmp / "home"),
            GITHUB_WORKSPACE=str(self.tmp / "ws"),
            FAKE_ROOT=str(self.tmp),
        )
        env.update(extra)
        return env

    def start(self, name, *args, **extra):
        return subprocess.Popen(
            ["bash", str(START), "--name", name, *args],
            env=self.env(**extra),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def finish(self, proc):
        out, _ = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, out)
        return out

    def calls(self):
        lines = (self.tmp / "docker.jsonl").read_text().splitlines()
        return [json.loads(line)["args"] for line in lines]

    def runs(self):
        return [a for a in self.calls() if a[:2] == ["run", "-dt"]]

    def volumes(self):
        state = self.tmp / "volumes.txt"
        return state.read_text().split() if state.exists() else []

    def test_untrusted_gets_no_token_overlays_and_copied_workspace(self):
        self.finish(self.start("pr_job", XEON_CI_UNTRUSTED="1", HF_TOKEN="hf_secret"))
        args = self.runs()[0]
        self.assertNotIn("HF_TOKEN", args)
        self.assertNotIn("HF_HUB_OFFLINE", args)
        self.assertIn("SGLANG_TEST_OFFLINE_CACHED_MODELS=1", args)
        self.assertFalse(any(a.endswith(":/sglang-checkout/") for a in args), args)
        self.assertIn("pr_job-huggingface:/root/.cache/huggingface", args)
        self.assertIn("pr_job-sgl_eval:/root/.cache/sgl_eval", args)
        self.assertIn(
            ["cp", f"{self.tmp / 'ws'}/.", "pr_job:/sglang-checkout"], self.calls()
        )
        self.assertNotIn("hf_secret", json.dumps(self.calls()))
        upper = self.overlay_root / "pr_job/huggingface/upper"
        self.assertTrue(
            (upper / "token").exists() and (upper / "stored_tokens").exists()
        )

    def test_pr_event_is_untrusted_without_override(self):
        out = self.finish(
            self.start("pr_evt", GITHUB_EVENT_NAME="pull_request", HF_TOKEN="hf_secret")
        )
        self.assertIn("untrusted=1", out)
        self.assertNotIn("HF_TOKEN", self.runs()[0])

    def test_helpers_never_use_the_job_image(self):
        self.finish(
            self.start("pr_job", "--image", "sha256:" + "a" * 64, XEON_CI_UNTRUSTED="1")
        )
        subprocess.run(["bash", str(REMOVE), "pr_job"], env=self.env(), check=True)
        helpers = [a for a in self.calls() if a[:2] == ["run", "--rm"]]
        self.assertTrue(helpers)
        for a in helpers:
            self.assertTrue(any(x.startswith("busybox:") for x in a), a)
            # Only one container's directory is ever mounted, never the overlay root.
            self.assertFalse(any(x.startswith(f"{self.overlay_root}:") for x in a), a)
        self.assertEqual(self.runs()[0][-1], "sha256:" + "a" * 64)

    def test_trusted_gets_token_by_name_and_mounts(self):
        out = self.finish(
            self.start("main_job", XEON_CI_UNTRUSTED="0", HF_TOKEN="hf_secret")
        )
        args = self.runs()[0]
        self.assertIn("HF_TOKEN", args)
        self.assertNotIn("SGLANG_TEST_OFFLINE_CACHED_MODELS", args)
        self.assertNotIn("HF_HUB_OFFLINE=1", args)
        self.assertIn(f"{self.tmp / 'ws'}:/sglang-checkout/", args)
        self.assertNotIn("hf_secret", json.dumps(self.calls()))
        self.assertFalse(self.overlay_root.exists())
        self.assertNotIn("::add-mask::", out)  # only under GITHUB_ACTIONS

    def test_stale_overlay_is_removed(self):
        (self.overlay_root / "gone_job/huggingface/upper").mkdir(parents=True)
        self.finish(self.start("job_c", XEON_CI_UNTRUSTED="1"))
        self.assertFalse((self.overlay_root / "gone_job").exists())

    def test_concurrent_start_keeps_other_jobs_overlay(self):
        a = self.start("job_a", XEON_CI_UNTRUSTED="1", FAKE_RUN_DELAY="3")
        a_overlay = self.overlay_root / "job_a/huggingface/upper"
        deadline = time.time() + 30
        while not a_overlay.exists():
            self.assertLess(time.time(), deadline, "job_a never created its overlay")
            time.sleep(0.05)
        # job_a's overlay exists but its container does not yet.
        b = self.start("job_b", XEON_CI_UNTRUSTED="1")
        self.finish(b)
        self.finish(a)
        self.assertTrue(a_overlay.is_dir(), "job_b removed job_a's overlay")
        self.assertTrue((self.overlay_root / "job_b/huggingface/upper").is_dir())

    def test_remove_drops_container_volumes_and_overlay(self):
        self.finish(self.start("pr_job", XEON_CI_UNTRUSTED="1"))
        self.assertEqual(
            sorted(self.volumes()), ["pr_job-huggingface", "pr_job-sgl_eval"]
        )
        subprocess.run(["bash", str(REMOVE), "pr_job"], env=self.env(), check=True)
        self.assertIn(["rm", "-f", "pr_job"], self.calls())
        self.assertEqual(self.volumes(), [])
        self.assertFalse((self.overlay_root / "pr_job").exists())


if __name__ == "__main__":
    unittest.main()
