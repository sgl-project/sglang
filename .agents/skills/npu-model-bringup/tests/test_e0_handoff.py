"""Verify the PM can check a worker receipt without touching the host or rerunning E0."""

import hashlib
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BOOTSTRAP = Path(__file__).resolve().parents[1] / "scripts/e0/e0_bootstrap.py"
E0 = runpy.run_path(str(BOOTSTRAP))


class HandoffTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "e0.json"
        self.receipt = self.root / "E0_RESULT.json"
        self.binding = self.root / "E0_CONTAINER.json"
        self.target = dict(alias="example", machine_type="A3", npu_mode="static-only")
        self.container = dict(name="existing", weights_path="/models/demo", work_root="/work")
        self.actual = dict(
            **self.container,
            id="1" * 64,
            image_id="sha256:" + "2" * 64,
            provider="existing",
            device_ids=[0, 1],
            torch_npu_count=2,
            runtime_verified=True,
            weights_ro=True,
        )
        self.host = dict(**self.target, physical_cards=1, device_ids=[0, 1], busy=[1])
        self.evidence = dict(
            local=dict(doctor_ok=True),
            host=self.host,
            container=self.actual,
            benchmark=dict(cli_ok=True),
            accuracy=E0["accuracy_contract"](self.root.resolve()),
            repos=self.repository_evidence(),
            kb={name: {"commit": "b" * 40} for name in E0["KNOWLEDGE"]},
        )

    def repository_evidence(self):
        cfg = {"repos": {"ops-transformer": {"ref": "master"}}}
        with (
            patch.dict(
                E0["repos"].__globals__,
                run=lambda *args: "yes",
                remote=lambda *args, **kw: "a" * 40,
            ),
            patch("builtins.print"),
        ):
            return E0["repos"](cfg, self.actual, [], "check", self.root)

    def save(self, **overrides):
        config = dict(schema=E0["SCHEMA"], target=self.target, container=self.container)
        self.config.write_text(json.dumps(config))
        receipt = dict(
            schema=E0["SCHEMA"],
            phase="all",
            action="check",
            status="ok",
            blockers=[],
            steps=E0["PHASES"],
            evidence=self.evidence,
            config_sha256=hashlib.sha256(self.config.read_bytes()).hexdigest(),
        )
        self.receipt.write_text(json.dumps({**receipt, **overrides}))
        return hashlib.sha256(self.receipt.read_bytes()).hexdigest()

    def verify(self, digest, expected=0):
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        proc = subprocess.run(
            [sys.executable, "-I", "-B", BOOTSTRAP, "--handoff", digest, "--json"],
            cwd=self.root,
            env={"PATH": ""},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})
        self.assertLess(len(proc.stdout), 1024)
        return json.loads(proc.stdout)

    def test_accuracy_handoff_requires_the_pinned_full_dataset(self):
        """A partial, substituted or missing GPQA installation cannot admit a run."""
        self.assertIn("accuracy", E0["PHASES"])
        for delta in (
            {"samples": 197},
            {"dataset": "gsm8k"},
            {"version": "0"},
            {"sha256": "0" * 64},
        ):
            with self.subTest(delta=delta), patch.dict(self.evidence["accuracy"], delta):
                self.verify(self.save(), 1)
        del self.evidence["accuracy"]
        self.verify(self.save(), 1)

    def test_image_accuracy_is_bound_to_the_verified_container(self):
        """A working preinstall need not match the fallback version or its directory."""
        image = E0["accuracy_contract"](
            self.root, self.actual, cli="/usr/local/bin/evalscope", version="1.14.0"
        )
        self.evidence["accuracy"] = image
        self.verify(self.save())
        for delta in (
            {"container_id": "9" * 64},
            {"runtime": "coordinator"},
            {"dataset_dir": "/wrong/gpqa_diamond"},
            {"version": None},
            {"cli": "evalscope"},
        ):
            with self.subTest(delta=delta), patch.dict(image, delta):
                self.verify(self.save(), 1)

    def test_image_probe_distinguishes_missing_evalscope_from_connection_failure(self):
        """Only a confirmed missing client allows fallback; transport errors must surface."""
        probe = E0["image_accuracy"]
        image = self.root / "target"
        self.actual["work_root"] = str(image)
        docker = self.root / "docker"
        docker.write_text('#!/bin/bash\nshift 3\nexec "$@"\n')
        docker.chmod(0o700)
        (self.root / "python3").symlink_to(sys.executable)
        with patch.dict("os.environ", PATH=str(self.root)):
            self.assertIsNone(probe(self.actual, ["/bin/bash", "-c"], "check", self.root))
            self.assertFalse(image.exists())
        with self.assertRaisesRegex(RuntimeError, "exit 255"):
            probe(self.actual, ["bash", "-c", "exit 255"], "apply", self.root)
        self.assertFalse((self.root / "accuracy").exists())

    def test_accuracy_check_rejects_missing_or_changed_data_without_installing(self):
        """Offline verification must not fetch, install or overwrite a bad dataset."""
        root = self.root / "accuracy"
        check = E0["accuracy"]
        with self.assertRaisesRegex(ValueError, "Missing private EvalScope"):
            check("check", self.root)
        self.assertFalse(root.exists())
        cli = root / "venv/bin/evalscope"
        cli.parent.mkdir(parents=True)
        cli.touch(mode=0o700)
        (root / "venv/pyvenv.cfg").touch()
        data = root / "gpqa_diamond/train.jsonl"
        data.parent.mkdir()
        with self.assertRaisesRegex(ValueError, "train.jsonl"):
            check("check", self.root)
        data.write_bytes(b"{}\n")
        for mode in ("check", "apply"):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                check(mode, self.root)
            self.assertEqual(data.read_bytes(), b"{}\n")

    def test_handoff_requires_actual_aisbench_pins(self):
        """AISBench configuration aliases cannot replace the checked-out repository pins."""
        repos = self.evidence["repos"]
        for name, alias in (
            ("aisbench_benchmark", "benchmark"),
            ("aisbench_auto_tools_prefix", "tools"),
        ):
            with self.subTest(name=name):
                pin = repos[name]
                self.assertEqual(pin["path"], "/work/aisbench/" + name)
                with patch.dict(repos):
                    repos[alias] = repos.pop(name)
                    self.verify(self.save(), 1)
                with patch.dict(pin, commit=""):
                    self.verify(self.save(), 1)

    def test_bootstrap_receipt_round_trip(self):
        config = dict(
            schema=E0["SCHEMA"],
            target=self.target,
            container=self.container,
            mindie={"client": "codex"},
        )
        self.config.write_text(json.dumps(config))

        def prepare(cfg, action, result, directory, scratch):
            self.assertEqual(action, "apply")
            result["evidence"] = self.evidence

        with (
            patch.dict(E0["main"].__globals__, prepare=prepare),
            patch.object(
                sys, "argv", [str(BOOTSTRAP), "--config", str(self.config), "--apply", "--json"]
            ),
            patch("builtins.print"),
        ):
            self.assertEqual(E0["main"](), 0)
        digest = hashlib.sha256(self.receipt.read_bytes()).hexdigest()
        self.assertEqual(self.verify(digest)["action"], "apply")

    def test_existing_container_has_compact_read_only_summary(self):
        result = self.verify(self.save())
        self.assertEqual(result["action"], "check")
        self.assertEqual(result["logical_devices"], 2)
        self.assertEqual(result["physical_cards"], 1)
        self.assertEqual(result["busy"], [1])
        self.assertNotIn("evidence", result)

    def test_changed_config_receipt_or_scope_cannot_pass(self):
        digest = self.save()
        self.verify("0" * 64, 1)
        self.config.write_text(self.config.read_text().replace("static-only", "direct"))
        self.verify(digest, 1)
        self.host["npu_mode"] = "direct"
        self.verify(self.save(), 1)

    def test_incomplete_and_unverified_receipts_never_pass(self):
        for delta in (dict(status="planned"), dict(phase="local"), dict(blockers=["busy"])):
            self.assertEqual(self.verify(self.save(**delta), 1)["status"], "blocked")
        self.actual["runtime_verified"] = False
        self.verify(self.save(), 1)
        self.actual["runtime_verified"] = True
        self.evidence["kb"].clear()
        self.verify(self.save(), 1)

    def test_new_container_must_match_persisted_binding(self):
        del self.container["name"]
        self.container.update(image="example:test", privileged=True)
        self.actual.update(provider="docker", name="bringup-e0-" + "a" * 16)
        digest = self.save(action="apply")
        self.verify(digest, 1)
        saved = {k: self.actual[k] for k in ("name", "id", "image_id")}
        saved["binding"] = E0["container_binding"](self.target, self.container)
        self.binding.write_text(json.dumps(saved))
        self.assertEqual(self.verify(digest)["id"], self.actual["id"])
        self.binding.write_text(json.dumps({**saved, "id": "3" * 64}))
        self.verify(digest, 1)


if __name__ == "__main__":
    unittest.main()
