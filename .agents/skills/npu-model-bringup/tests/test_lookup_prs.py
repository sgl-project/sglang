import argparse
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/lookup_prs.py"
SPEC = importlib.util.spec_from_file_location("lookup_prs", SCRIPT)
prs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prs)


def page(*titles):
    return {
        "items": [
            {
                "number": i,
                "title": title,
                "pull_request": {"merged_at": f"2026-01-{i:02d}T08:00:00Z"},
            }
            for i, title in enumerate(titles, 1)
        ],
        "incomplete_results": False,
        "total_count": len(titles),
    }


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "local checkout"
        self.root.mkdir()
        self.git("init", "-q")
        module = self.root / "python/sglang/srt/attention.py"
        module.parent.mkdir(parents=True)
        for title in (
            "Initial files",
            "[NPU] Support example-1.2 (#101)",
            "[Ascend] Fix example 1.2",
        ):
            module.write_text(title)
            self.git("add", ".")
            self.git(
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                title,
            )

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", self.root, *args], text=True
        ).strip()

    def test_timeout_falls_back_to_full_local_history(self):
        with (
            patch.object(prs, "github", side_effect=TimeoutError()),
            patch.object(Path, "cwd", return_value=self.root / "python"),
        ):
            report = prs.search(
                repo="sgl-project/sglang",
                topic="example 1.2",
                checkout=None,
                local_only=False,
            )
        self.assertEqual(report["github"]["status"], "unavailable")
        local = report["git"]
        self.assertEqual(local["status"], "ok")
        self.assertFalse(local["shallow"])
        first, fix = local["candidates"]
        self.assertEqual(first["number"], 101)
        self.assertEqual(first["sample_files"], ["python/sglang/srt/attention.py"])
        self.assertEqual(fix["commit"], self.git("rev-parse", "HEAD"))
        self.assertNotIn("number", fix)
        self.assertNotIn("url", fix)

    def test_local_only_does_not_query_github_or_modify_history(self):
        head = self.git("rev-parse", "HEAD")
        with patch.object(prs, "github") as api:
            report = prs.search(
                repo="sgl-project/sglang",
                topic="example-1.2",
                checkout=self.root,
                local_only=True,
            )
        api.assert_not_called()
        self.assertNotIn("github", report)
        self.assertEqual(report["git"]["head"], head)
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_shallow_miss_is_distinct_and_boundary_is_not_a_diff(self):
        shallow = self.root.parent / "shallow"
        self.git("clone", "-q", "--depth=1", self.root.as_uri(), shallow)
        with patch.object(prs, "github", return_value=page()):
            report = prs.search(
                repo="sgl-project/sglang",
                topic="unseen",
                checkout=shallow,
                local_only=False,
            )
        self.assertEqual(report["github"]["status"], "no_matches")
        self.assertEqual(report["git"]["status"], "shallow_miss")
        local = prs.local_history(
            repo="sgl-project/sglang", topic="example 1.2", checkout=shallow
        )
        self.assertTrue(local["shallow"])
        self.assertNotIn("sample_files", local["candidates"][0])


class LookupTests(unittest.TestCase):
    def test_two_searches_are_deduplicated_and_bounded(self):
        items = page(
            "[NPU] Support sparse attention",
            "[Ascend] Fix sparse attention paging",
            "[NPU] Fuse sparse attention",
            "[NPU] Sparse attention extension",
            "[NPU] Sparse attention update",
            "[NPU][Doc] Sparse attention cookbook",
            "[AMD] Sparse attention",
            "[NPU] Diffusion sparse attention",
        )
        with (
            patch.object(prs, "github", return_value=items) as get,
            patch.object(prs, "merged_paths", return_value={}) as details,
        ):
            report = prs.lookup(repo="sgl-project/sglang", topic="sparse attention")
        self.assertEqual([c["number"] for c in report["candidates"]], [1, 2, 3, 5])
        self.assertTrue(report["truncated"])
        self.assertEqual(details.call_count, 4)
        self.assertEqual(get.call_count, 2)
        for call, tag in zip(get.call_args_list, ("NPU", "Ascend")):
            query = parse_qs(urlsplit(call.args[0]).query)["q"][0]
            self.assertEqual(
                query,
                f'repo:sgl-project/sglang is:pr is:merged base:main in:title "sparse attention" {tag}',
            )

    def test_kernel_titles_need_no_platform_tag_and_use_merge_files(self):
        sha = "1" * 40
        responses = [
            page("Add block ranking"),
            {
                "merged_at": "2026-01-01",
                "base": {"ref": "main"},
                "merge_commit_sha": sha,
            },
            {
                "sha": sha,
                "files": [{"filename": "csrc/kernel.cpp", "patch": "raw diff"}],
            },
        ]
        with patch.object(prs, "github", side_effect=responses) as get:
            report = prs.lookup(
                repo="sgl-project/sgl-kernel-npu", topic="block ranking"
            )
        self.assertEqual(report["status"], "ok")
        self.assertFalse(report["truncated"])
        self.assertEqual(report["candidates"][0]["merge_commit"], sha)
        self.assertEqual(report["candidates"][0]["sample_files"], ["csrc/kernel.cpp"])
        self.assertIn(f"/commits/{sha}", get.call_args.args[0])
        self.assertNotIn("raw diff", json.dumps(report))

    def test_rate_limit_preserves_hits_without_disclosing_error_text(self):
        error = HTTPError("private", 403, "private", {}, None)
        with patch.object(
            prs, "github", side_effect=[page("[NPU] support scan"), error]
        ) as get:
            report = prs.lookup(repo="sgl-project/sglang", topic="scan")
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["reason"], "HTTP 403")
        self.assertEqual(get.call_count, 2)
        self.assertNotIn("merge_commit", report["candidates"][0])
        self.assertNotIn("private", json.dumps(report))

    def test_unverified_merges_are_not_pinned(self):
        pr = {"merged_at": None, "base": {"ref": "main"}, "merge_commit_sha": "2" * 40}
        with patch.object(prs, "github", side_effect=[page("add cache"), pr]) as get:
            report = prs.lookup(repo="sgl-project/sgl-kernel-npu", topic="cache")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(report["status"], "partial")
        self.assertNotIn("merge_commit", report["candidates"][0])

    def test_no_hits_are_distinct_from_offline(self):
        with patch.object(prs, "github", side_effect=[page(), page(), TimeoutError()]):
            for status in ("no_matches", "unavailable"):
                result = prs.lookup(repo="sgl-project/sglang", topic="state")
                self.assertEqual(result["status"], status)
                self.assertEqual(result["candidates"], [])

    def test_public_topic_rejects_paths_hosts_tokens_and_qualifiers(self):
        self.assertEqual(
            prs.public_topic("Sparse-4.1 attention"), "Sparse-4.1 attention"
        )
        for value in (
            "/private/model",
            "C:\\weights",
            "repo:other",
            "host 192.0.2.1",
            "ghp_example",
            "name\nlog",
        ):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                prs.public_topic(value)
