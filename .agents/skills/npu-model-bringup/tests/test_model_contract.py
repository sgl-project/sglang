"""CPU-only checks for the S1 metadata collector, independent of device libraries."""

import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

S1 = Path(__file__).resolve().parents[1] / "scripts/s1"
HAS_TOKENIZER = all(importlib.util.find_spec(name) for name in ("tokenizers", "jinja2"))


class ContractTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "weights with spaces"
        self.model.mkdir()
        self.out = self.root / "results"
        self.write(
            "config.json",
            dict(model_type="example", text_config=dict(num_hidden_layers=4)),
        )

    def symlink(self, link, target):
        try:
            link.symlink_to(target)
        except OSError as exc:
            if os.name != "nt" or exc.winerror != 1314:
                raise
            self.skipTest("Windows requires symlink privilege or Developer Mode")

    def write(self, name, data):
        path = self.model / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))

    def shard(self, filename, names):
        path = self.model / filename
        path.parent.mkdir(exist_ok=True, parents=True)
        header = {
            key: dict(shape=[1], dtype="I8", data_offsets=[i, i + 1])
            for i, key in enumerate(names)
        }
        raw = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(len(names)))

    def collect(self, expected=0, *extra):
        return self.invoke(expected, "--weights", self.model, *extra)

    def import_summary(self, expected=0, *, digest=None, run=None):
        if digest is None:
            digest = hashlib.sha256(
                (self.out / "summary.json").read_bytes()
            ).hexdigest()
        return self.invoke(
            expected, "--run", run or self.root, "--resume-summary-sha256", digest
        )

    def invoke(self, expected, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-B", S1 / "collect.py", "--out", self.out, *args],
            cwd=self.model,
            env=dict(os.environ, PYTHONPATH=str(self.model)),
            # The isolated child can use a different Windows code page for stderr.
            capture_output=True,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        self.assertLess(len(result.stdout), 1024)
        if result.stdout:
            self.assertEqual(
                json.loads(result.stdout)["summary"], str(self.out / "summary.json")
            )
            return json.loads((self.out / "summary.json").read_bytes())

    def initialize_run(self):
        self.out = self.root / "trials/scan-01/s1"
        self.state = self.root / "STATE.md"
        self.contract = self.root / "MODEL_CONTRACT.md"
        self.state.write_text(
            "- stage: S1\n- updated_at: -\n- current_trial: -\n- in_flight: unsubmitted\n"
            "- last_evidence: E0\n- next_action: scan\n- gates: G2=pending\n- waivers: none\n"
        )
        self.contract.write_text("# Model contract\nReviewer note\n")

    def test_collector_accepts_initial_state_template(self):
        self.initialize_run()
        self.shard("model.safetensors", ["head.weight"])
        templates = S1.parents[1] / "references/state-templates.md"
        state = templates.read_text(encoding="utf-8").split("## `STATE.md`", 1)[1]
        self.state.write_text(state.split("```markdown\n", 1)[1].split("```", 1)[0])
        self.collect()
        self.import_summary()
        saved = self.state.read_text()
        self.assertIn("current_trial: scan-01", saved)
        self.assertIn("G2=pending", saved)
        self.assertIn("in_flight: unsubmitted", saved)
        self.assertRegex(saved, r"(?m)^- next_action: .*S1.*baseline")

    def test_checkpoint_written_before_review_and_resume_idempotent(self):
        self.initialize_run()
        self.shard("model.safetensors", ["head.weight"])
        self.collect()
        self.import_summary()
        digest = hashlib.sha256((self.out / "summary.json").read_bytes()).hexdigest()
        before = self.state.read_bytes(), self.contract.read_bytes()
        self.assertIn("current_trial: scan-01", self.state.read_text())
        self.assertIn("status=partial sha256=" + digest, self.state.read_text())
        self.assertIn("G2=pending", self.state.read_text())
        self.assertIn("Reviewer note", self.contract.read_text())
        self.assertIn('"num_hidden_layers":4', self.contract.read_text())
        self.import_summary(digest=digest)
        self.assertEqual(before, (self.state.read_bytes(), self.contract.read_bytes()))

    def test_resume_existing_evidence_checks_binding_and_inflight(self):
        self.initialize_run()
        self.shard("model.safetensors", ["head.weight"])
        self.collect()
        data = (self.out / "summary.json").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        old = self.state.read_text()
        self.import_summary(1, digest="0" * 64)
        self.assertEqual(self.state.read_text(), old)
        for state in (
            old.replace("unsubmitted", "job 123"),
            old.replace("stage: S1", "stage: S3"),
        ):
            self.state.write_text(state)
            self.import_summary(1, digest=digest)
            self.assertEqual(self.state.read_text(), state)
        self.state.write_text(old.replace("unsubmitted", "none (E0 complete)"))
        self.import_summary(digest=digest)
        self.assertEqual((self.out / "summary.json").read_bytes(), data)
        self.assertIn(digest, self.contract.read_text())
        self.assertIn(digest, self.state.read_text())

    def test_import_without_weights_verifies_transferred_files_before_updating_state(
        self,
    ):
        self.initialize_run()
        self.shard("model.safetensors", ["x"])
        remote = self.root / "target" / "trials" / "scan-01" / "s1"
        cmd = [sys.executable, "-I", "-B", S1 / "collect.py"]
        receipt = json.loads(
            subprocess.check_output([*cmd, "--weights", self.model, "--out", remote])
        )
        self.assertFalse((self.root / "target/STATE.md").exists())
        self.assertFalse((self.root / "target/MODEL_CONTRACT.md").exists())
        self.model.rename(self.root / "inaccessible")
        digest = receipt["summary_sha256"]
        self.assertEqual(
            digest, hashlib.sha256((remote / "summary.json").read_bytes()).hexdigest()
        )
        self.out.mkdir(parents=True)
        for name in ("summary.json", "metadata.json", "weights.json"):
            (self.out / name).write_bytes((remote / name).read_bytes())
        resume = [
            *cmd,
            "--out",
            self.out,
            "--run",
            self.root,
            "--resume-summary-sha256",
            digest,
        ]
        before = self.state.read_bytes(), self.contract.read_bytes()
        inventory = self.out / "tensors.jsonl"
        original = (remote / inventory.name).read_bytes()
        for case in ("missing", "truncated", "linked"):
            with self.subTest(case=case):
                if case == "truncated":
                    inventory.write_bytes(original[:-1])
                if case == "linked":
                    inventory.unlink()
                    self.symlink(inventory, remote / inventory.name)
                result = subprocess.run(resume, capture_output=True)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(
                    (self.state.read_bytes(), self.contract.read_bytes()), before
                )
        inventory.unlink(missing_ok=True)
        inventory.write_bytes(original)
        local = json.loads(subprocess.check_output(resume))
        self.assertEqual(local["summary"], str(self.out / "summary.json"))
        self.assertEqual(local["summary_sha256"], digest)
        self.assertIn(digest, self.state.read_text())
        self.assertIn(digest, self.contract.read_text())

    def test_invalid_scan_never_seeds_contract_or_advances_gate(self):
        self.initialize_run()
        (self.model / "broken.safetensors").write_bytes(b"bad")
        initial = self.contract.read_bytes()
        self.collect(1)
        self.import_summary(1)
        self.assertEqual(initial, self.contract.read_bytes())
        self.assertIn("status=invalid", self.state.read_text())
        self.assertIn("stage: S1", self.state.read_text())

    def test_checkpoint_refuses_foreign_paths_and_symlinks(self):
        self.initialize_run()
        self.shard("model.safetensors", ["x"])
        self.collect(2, "--run", self.root)
        self.invoke(2, "--run", self.root)
        self.assertFalse(self.out.exists())
        self.collect()
        self.import_summary(2, run=self.model)
        self.contract.unlink()
        self.symlink(self.contract, self.model / "config.json")
        before = (self.model / "config.json").read_bytes()
        self.import_summary(1)
        self.assertEqual((self.model / "config.json").read_bytes(), before)
        self.assertIn("last_evidence: E0", self.state.read_text())

    def test_separate_main_draft_and_standalone(self):
        for prefix in ("", "draft/"):
            self.shard(prefix + "model.safetensors", ["head.weight"])
            self.write(
                prefix + "model.safetensors.index.json",
                {"weight_map": {"head.weight": "model.safetensors"}},
            )
        self.shard("optional/rotation.safetensors", ["rotation"])
        self.write("draft/config.json", dict(num_hidden_layers=1))
        self.write(".cache/config.json", dict(model_type="ignored"))
        (self.model / "weights.py").write_text("raise SystemExit(9)")
        (self.model / "modeling_test.py").write_text("raise SystemExit(10)")
        summary = self.collect()
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["prompts"]["status"], "unverified")
        self.assertEqual(summary["weights"]["tensors"], 3)
        self.assertEqual(summary["config"]["text_config"]["num_hidden_layers"], 4)
        weights = json.loads((self.out / "weights.json").read_bytes())
        self.assertEqual(weights["standalone"], {"optional/rotation.safetensors": 1})
        self.assertTrue(all(x["matches"] for x in weights["indexes"].values()))
        metadata = json.loads((self.out / "metadata.json").read_bytes())
        self.assertNotIn(".cache/config.json", metadata["files"])
        self.assertEqual(metadata["facts"]["draft/config.json"]["num_hidden_layers"], 1)
        self.assertEqual(len((self.out / "tensors.jsonl").read_text().splitlines()), 3)

    def test_mixed_quantization_counts_weights_not_scales(self):
        self.shard("one.safetensors", ["a.weight"])
        self.write(
            "quant_model_description.json",
            {
                "model_quant_type": "W8A8",
                "layer.layers.0.proj.weight": "W8A8",
                "layer.layers.1.proj.weight": "W4A8",
                "layer.layers.2.proj.weight": "W4A8",
                "layer.layers.2.proj.scale": "W4A8",
                "layer.layers.3.proj.weight": "W8A8",
                "other.layers.1.proj.weight": "FLOAT",
            },
        )
        summary = self.collect()
        self.assertEqual(
            summary["quantized_weight_labels"], {"W8A8": 2, "W4A8": 2, "FLOAT": 1}
        )
        facts = json.loads((self.out / "metadata.json").read_bytes())["facts"]
        quant = facts["quant_model_description.json"]
        self.assertEqual(quant["entries"]["W4A8"], 3)
        bands = quant["layer_ranges"]["layer"]
        self.assertEqual(
            [(v["first"], v["last"]) for v in bands], [(0, 0), (1, 2), (3, 3)]
        )

    def test_indexed_duplicate_is_not_a_missing_weight(self):
        self.shard("main.safetensors", ["head", "extra"])
        self.shard("side.safetensors", ["extra"])
        index = "model.safetensors.index.json"
        self.write(
            index,
            {"weight_map": {"head": "main.safetensors", "extra": "side.safetensors"}},
        )
        summary = self.collect()
        self.assertEqual(summary["status"], "partial")
        result = summary["weights"]["indexes"][index]
        self.assertTrue(result["complete"])
        self.assertFalse(result["matches"])
        self.assertEqual(result["extra_entries"], 1)
        detail = json.loads((self.out / "weights.json").read_bytes())["indexes"][index]
        self.assertEqual(detail["duplicate_targets"], {"extra": "side.safetensors"})

    def test_missing_and_misplaced_tensors(self):
        self.shard("one.safetensors", ["b"])
        self.write(
            "x.safetensors.index.json",
            {"weight_map": {"a": "one.safetensors", "b": "missing.safetensors"}},
        )
        self.assertEqual(self.collect(1)["status"], "invalid")
        detail = json.loads((self.out / "weights.json").read_bytes())["indexes"][
            "x.safetensors.index.json"
        ]
        self.assertEqual(detail["missing_shards"], ["missing.safetensors"])
        self.assertEqual(detail["missing_from_shard"], {"one.safetensors": ["a"]})
        self.assertEqual(detail["unlisted_in_shard"], {"one.safetensors": ["b"]})

    def test_corrupt_files_and_unsafe_paths(self):
        (self.model / "truncated.safetensors").write_bytes(struct.pack("<Q", 2**62))
        self.shard("bad.safetensors", ["x"])
        p = self.model / "bad.safetensors"
        p.write_bytes(p.read_bytes()[:-1])
        (self.model / "duplicate.safetensors.index.json").write_text(
            '{"weight_map":{"x":"a","x":"b"}}'
        )
        self.write(
            "unsafe.safetensors.index.json",
            {"weight_map": {"a": "../secret.safetensors"}},
        )
        outside = self.root / "outside"
        outside.write_text("not in the model")
        self.symlink(self.model / "tokenizer.json", outside)
        summary = self.collect(1)
        self.assertEqual(summary["status"], "invalid")
        self.assertIn(
            "Invalid header length", summary["issues"]["truncated.safetensors"]
        )
        self.assertIn("Offsets outside", summary["issues"]["bad.safetensors"])
        self.assertIn(
            "Duplicate", summary["issues"]["duplicate.safetensors.index.json"]
        )
        self.assertIn("Unsafe", summary["issues"]["unsafe.safetensors.index.json"])
        self.assertNotIn("not in the model", (self.out / "metadata.json").read_text())
        self.assertIn("tokenizer.json", summary["issues"])

    def test_refuse_output_in_weights_or_overwriting_evidence(self):
        self.out.mkdir()
        saved = self.out / "summary.json"
        saved.write_text("original")
        self.collect(1)
        self.assertEqual(saved.read_text(), "original")
        self.out = self.model / "reports"
        self.collect(2)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(HAS_TOKENIZER, "requires tokenizers and jinja2")
    def test_compatibility_tokenizer_is_only_a_candidate(self):
        from tokenizers import Tokenizer, models

        self.shard("model.safetensors", ["x"])
        self.write("tokenizer_config.json", {"tokenizer_class": "NativeTokenizer"})
        (self.model / "tokenization_custom.py").write_text("raise SystemExit(99)")
        self.write(
            "tokenizer-compat/tokenizer_config.json",
            {
                "chat_template": "{% generation %}{{ messages[0].content }}{% endgeneration %}"
            },
        )
        tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tok.save(str(self.model / "tokenizer-compat/tokenizer.json"))
        summary = self.collect()
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["prompts"]["status"], "candidate")
        self.assertEqual(summary["tokenizer"]["tokenizer_class"], "NativeTokenizer")
        actual = json.loads((self.out / "prompts.json").read_bytes())
        self.assertEqual(actual["tokenizer_source"], "tokenizer-compat/tokenizer.json")
        sample = actual["samples"][0]
        self.assertEqual(sample["rendered_prompt"], sample["messages"][0]["content"])

    @unittest.skipUnless(HAS_TOKENIZER, "requires tokenizers and jinja2")
    def test_offline_template_and_no_golden_claim(self):
        from tokenizers import Tokenizer, models

        self.shard("model.safetensors", ["x"])
        tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
        tok.save(str(self.model / "tokenizer.json"))
        self.write(
            "tokenizer_config.json", {"chat_template": "{{ messages[0].content }}"}
        )
        result = self.collect()
        self.assertEqual(result["status"], "ok")
        evidence = json.loads((self.out / "prompts.json").read_bytes())
        self.assertEqual(len(evidence["samples"]), 3)
        for sample in evidence["samples"]:
            self.assertIsNone(sample["expected_output"])
            self.assertTrue(sample["token_ids"])
        self.out = self.root / "conflict"
        (self.model / "chat_template.jinja").write_text("{{ bos_token }}")
        result = self.collect()
        self.assertEqual(result["status"], "partial")
        self.assertIn("differ", result["prompts"]["reason"])
        self.assertFalse((self.out / "prompts.json").exists())


if __name__ == "__main__":
    unittest.main()
