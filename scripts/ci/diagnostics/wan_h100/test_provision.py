"""CPU-only regression tests. Use the historical huggingface-hub for cache tests."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import provision as p


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def fixture_files():
    index = b'{"_class_name":"SyntheticPipeline"}'
    tensor, auxiliary = b"not real weights", b"not real media"
    files = {
        "model_index.json": {"size": len(index), "blob_id": blob(index)},
        "transformer/synthetic.safetensors": {
            "size": len(tensor),
            "blob_id": "0" * 40,
            "lfs_sha256": hashlib.sha256(tensor).hexdigest(),
            "lfs_size": len(tensor),
        },
        "examples/input.JPG": {"size": len(auxiliary), "blob_id": blob(auxiliary)},
    }
    tree = {"format_version": 1, "files": files}
    wan = [(n, e["size"], e.get("lfs_sha256", e["blob_id"])) for n, e in files.items()]
    models = [(p.WAN, p.REV, wan, tree), (p.MOVA, "f" * 40, [wan[0]], None)]
    return models, (index, tensor, auxiliary)


class FrozenManifest(unittest.TestCase):
    def test_disk_guard_runs_before_staging_even_on_cache_hits(self):
        expected = (
            90104322158 + 874 + sum(size for _, size, _ in p.CLIP_FILES) + (110 << 30)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "private"
            root.mkdir(mode=0o700)
            with (
                patch.object(
                    p.hq.shutil,
                    "disk_usage",
                    return_value=SimpleNamespace(free=expected - 1),
                ),
                patch.object(p.hq, "space", wraps=p.hq.space) as guard,
                patch.object(p, "staging") as stage,
                self.assertRaisesRegex(p.Rejected, "disk guard"),
            ):
                p.seed(root, root.parent / "shared")
            guard.assert_called_once_with(root, expected)
            stage.assert_not_called()

    def test_exact_public_tree_and_fixture_scope(self):
        wan, mova, clip = p.specs()
        self.assertEqual(wan[:2], (p.WAN, p.REV))
        self.assertEqual(len(wan[2]), 46)
        self.assertEqual(sum(size for _, size, _ in wan[2]), 90104322158)
        # Independent SHA256 of the public recursive API listing encoded by Hub 1.33.
        self.assertEqual(
            hashlib.sha256(json.dumps(wan[3], indent=1).encode()).hexdigest(),
            "5b7850df90eb1f7782d3c4a91e4efdc2bd0c83ccc32654e8b1b775eb42717f96",
        )
        self.assertEqual(mova[1], "eab4aa91d6d5eb515e259a0c8533c90062b117a5")
        self.assertEqual([f[0] for f in mova[2]], ["model_index.json"])
        self.assertIsNone(mova[3])
        self.assertEqual(clip[:2], (p.CLIP, "32bd64288804d66eefd0ccbe215aa642df71cc41"))
        self.assertEqual(
            {f[0] for f in clip[2]},
            {
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.json",
                "merges.txt",
                "model.safetensors",
            },
        )


class OfflineScorer(unittest.TestCase):
    def test_native_cpu_embedding_from_private_main_and_missing_weight_no_go(self):
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from transformers import CLIPConfig, CLIPModel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "private"
            root.mkdir(mode=0o700)
            shared = root.parent / "shared"
            model = p.model_dir(shared, p.CLIP) / "snapshots" / p.CLIP_REV
            small = {
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "hidden_size": 8,
                "intermediate_size": 16,
            }
            config = CLIPConfig(
                text_config={
                    **small,
                    "vocab_size": 2,
                    "bos_token_id": 0,
                    "eos_token_id": 1,
                },
                vision_config={**small, "image_size": 16, "patch_size": 8},
                projection_dim=768,
            )
            CLIPModel(config).cpu().save_pretrained(model)
            vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}
            Tokenizer(BPE(vocab, [])).save(str(model / "tokenizer.json"))
            (model / "merges.txt").write_text("#version: 0.2\n")
            for name, content in {
                "vocab.json": vocab,
                "special_tokens_map.json": {
                    "bos_token": "<|startoftext|>",
                    "eos_token": "<|endoftext|>",
                },
                "tokenizer_config.json": {"tokenizer_class": "CLIPTokenizer"},
                "preprocessor_config.json": {
                    "image_processor_type": "CLIPImageProcessor",
                    "size": {"shortest_edge": 16},
                    "crop_size": {"height": 16, "width": 16},
                },
            }.items():
                (model / name).write_text(json.dumps(content))
            files = []
            for name, _, _ in p.CLIP_FILES:
                data = (model / name).read_bytes()
                oid = (
                    hashlib.sha256(data).hexdigest()
                    if name == "model.safetensors"
                    else blob(data)
                )
                files.append((name, len(data), oid))
            with (
                patch.object(
                    p, "specs", return_value=[(p.CLIP, p.CLIP_REV, files, None)]
                ),
                patch.object(p.hq, "space"),
            ):
                p.seed(root, shared)
                p.arm_cache(root, "A")
            hub = root / "arms/A/hf/hub"
            rel = Path("snapshots") / p.CLIP_REV / "model.safetensors"
            weight = p.model_dir(hub, p.CLIP) / rel
            frozen = p.model_dir(root / "hub", p.CLIP) / rel
            self.assertTrue(weight.is_symlink() and weight.samefile(frozen))
            self.assertFalse(frozen.stat().st_mode & 0o222)
            self.assertFalse(frozen.samefile(model / "model.safetensors"))

            def score():
                # A new interpreter must discover the scorer by ID; neither the Hub
                # constants nor the native in-process model cache may cross runs.
                return subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        "import provision as p, sys; p.check_scorer(p.Path(sys.argv[1]))",
                        hub,
                    ],
                    cwd=p.HERE,
                    env={
                        "PATH": os.defpath,
                        "HOME": str(root),
                        "PYTHONPATH": str(p.REPO / "python"),
                        "HF_HOME": str(hub.parent),
                        "HF_HUB_CACHE": str(hub),
                        "HF_HUB_OFFLINE": "1",
                        "CUDA_VISIBLE_DEVICES": "",
                        "SGLANG_DIFFUSION_PLATFORM_OVERRIDE": "cpu",
                        "SGLANG_IS_IN_CI": "true",
                        "OMP_NUM_THREADS": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )

            good = score()
            self.assertEqual(good.returncode, 0, good.stderr)
            weight.unlink()
            bad = score()
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("safetensors", bad.stderr)


class PrivateCache(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(p.hq, "space"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "private"
        self.shared = self.root.parent / "shared"
        self.root.mkdir(mode=0o700)
        self.models, self.data = fixture_files()
        self.enterContext(patch.object(p, "specs", return_value=self.models))
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE="1"))
        self.network = self.enterContext(
            patch.object(p, "build_opener", side_effect=AssertionError)
        )
        for repo, rev, files, _ in self.models:
            shared = p.model_dir(self.shared, repo)
            for (name, _, oid), data in zip(files, self.data):
                path = shared / "snapshots" / rev / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if name.endswith(".safetensors"):
                    obj = shared / "blobs" / oid
                    obj.parent.mkdir()
                    obj.write_bytes(data)
                    path.symlink_to(os.path.relpath(obj, path.parent))
                else:
                    path.write_bytes(data)
            # Neither a floating shared ref nor miscellaneous shared files are inputs.
            (shared / "refs").mkdir()
            (shared / "refs/main").write_text("other")
            (shared / "token").write_text("private-canary")

    def test_parallel_arm_views_and_native_offline_resolution(self):
        from huggingface_hub import hf_hub_download, snapshot_download
        from huggingface_hub.errors import IncompleteSnapshotError

        p.seed(self.root, self.shared)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda arm: p.arm_cache(self.root, arm), p.SIDES))
        shared = p.model_dir(self.shared, p.WAN)
        frozen = p.model_dir(self.root / "hub", p.WAN)
        rel = Path("snapshots") / p.REV / "transformer/synthetic.safetensors"
        self.assertFalse((shared / rel).samefile(frozen / rel))
        self.assertTrue((shared / rel).stat().st_mode & 0o200)
        self.assertFalse((frozen / rel).stat().st_mode & 0o222)
        self.assertEqual((shared / "refs/main").read_text(), "other")
        for arm in p.SIDES:
            hub = self.root / "arms" / arm / "hf/hub"
            model = p.model_dir(hub, p.WAN)
            kwargs = {"cache_dir": hub, "local_files_only": True, "token": False}
            for rev in ("main", p.REV):
                self.assertEqual(
                    Path(snapshot_download(p.WAN, revision=rev, **kwargs)),
                    model / "snapshots" / p.REV,
                )
            self.assertEqual(
                Path(
                    hf_hub_download(p.MOVA, "model_index.json", **kwargs)
                ).read_bytes(),
                self.data[0],
            )
            self.assertFalse((model / "token").exists())
            self.assertTrue((model / rel).samefile(frozen / rel))
            for metadata in (
                "refs/main",
                f"trees/{p.REV}.json",
                f"snapshots/{p.REV}/model_index.json",
            ):
                self.assertFalse((model / metadata).samefile(frozen / metadata))
            # A deleted non-weight file makes only this arm incomplete to the real client.
            (model / "snapshots" / p.REV / "examples/input.JPG").unlink()
            with self.assertRaises(IncompleteSnapshotError):
                snapshot_download(p.WAN, **kwargs)
        self.network.assert_not_called()

    def test_corrupt_or_missing_input_never_publishes_ref(self):
        path = (
            p.model_dir(self.shared, p.WAN) / "snapshots" / p.REV / "model_index.json"
        )
        path.write_bytes(b"x" * len(self.data[0]))
        with self.assertRaisesRegex(p.Rejected, "digest"):
            p.seed(self.root, self.shared)
        self.assertFalse((self.root / "hub").exists())
        path.unlink()
        with self.assertRaisesRegex(p.Rejected, "missing pinned"):
            p.seed(self.root, self.shared)
        self.assertEqual(list(self.root.iterdir()), [])
        self.network.assert_not_called()

    def test_rejects_cache_escape_and_overlapping_roots(self):
        with self.assertRaisesRegex(p.Rejected, "overlap"):
            p.seed(self.root, self.root.parent)
        path = (
            p.model_dir(self.shared, p.WAN) / "snapshots" / p.REV / "model_index.json"
        )
        other = self.shared / "other"
        path.rename(other)
        path.symlink_to(other)
        with self.assertRaisesRegex(p.Rejected, "escapes"):
            p.seed(self.root, self.shared)
        (self.root / "arms").symlink_to(self.shared)
        with self.assertRaisesRegex(p.Rejected, "linked"):
            p.arm_cache(self.root, "A")
        self.assertFalse((self.shared / "A").exists())

    def test_cli_does_not_echo_private_paths_or_env(self):
        secret = "test-canary-not-a-real-credential"
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                p.__file__,
                "seed",
                self.root / secret,
                self.shared,
            ],
            env={**os.environ, "HF_TOKEN": secret},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.strip(), "seed failed (FileNotFoundError)")

    def test_private_download_fallback_and_refusal_to_overwrite(self):
        path = (
            p.model_dir(self.shared, p.WAN) / "snapshots" / p.REV / "model_index.json"
        )
        path.unlink()
        opener = Mock()
        opener.open.return_value = io.BytesIO(self.data[0])
        with (
            patch.dict(os.environ, HF_HUB_OFFLINE="0", HF_TOKEN="private-canary"),
            patch.object(
                p,
                "build_opener",
                return_value=opener,
            ),
        ):
            p.seed(self.root, self.shared)
        opener.open.assert_called_once_with(
            f"https://huggingface.co/{p.WAN}/resolve/{p.REV}/model_index.json",
            timeout=120,
        )
        self.assertFalse(path.exists())
        with self.assertRaisesRegex(p.Rejected, "already populated"):
            p.seed(self.root, self.shared)


class HistoricalEnvironment(unittest.TestCase):
    def setUp(self):
        self.scorer = self.enterContext(patch.object(p, "check_scorer"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "state/work").mkdir(parents=True)
        for side in ("A", "B"):
            p.hq.pins(side, p.REPO, self.root / "state/work")
            (self.root / "state" / f"venv-{side}").mkdir()
        for arm in p.SIDES:
            (self.root / "arms" / arm).mkdir(parents=True)
        (self.root / "preflight").mkdir()
        self.ids = ["GPU-12345678-1234-1234-1234-123456789ab" + i for i in "01"]
        (self.root / "preflight/ordinals").write_text("2,5\n")
        (self.root / "preflight/uuids").write_text(",".join(self.ids) + "\n")
        self.enterContext(
            patch.dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="2,5",
                WAN_UUIDS=",".join(self.ids),
                PYTHONPATH=str(p.REPO / "python"),
                HF_TOKEN="private-canary",
            )
        )
        self.props = [
            SimpleNamespace(name="NVIDIA H100 80GB HBM3", uuid=u[4:]) for u in self.ids
        ]
        self.cuda = Mock()
        self.cuda.device_count.return_value = 2
        self.cuda.get_device_properties.side_effect = self.props.__getitem__
        self.sglang = SimpleNamespace(__file__=p.REPO / "python/sglang/__init__.py")

    def runtime(self, side):
        venv = self.root / "state" / f"venv-{side}"
        os.environ["VIRTUAL_ENV"] = str(venv)
        self.enterContext(patch.object(sys, "prefix", str(venv)))
        versions = dict(
            row.split("==")
            for row in (self.root / "state/work" / f"{side}.pins")
            .read_text()
            .splitlines()
        )
        torch = SimpleNamespace(
            __file__=venv / "torch/__init__.py",
            __version__=versions["torch"],
            version=SimpleNamespace(cuda="13.0" if side == "A" else "13.4"),
            cuda=self.cuda,
        )
        self.enterContext(patch.dict(sys.modules, sglang=self.sglang, torch=torch))
        self.enterContext(
            patch.object(
                p.md,
                "distribution",
                side_effect=lambda name: SimpleNamespace(
                    version=versions[name],
                    locate_file=lambda _: venv / "site-packages",
                ),
            )
        )

    def test_stamp_for_all_three_arms(self):
        stamps = {}
        for arm, side in p.SIDES.items():
            self.runtime(side)
            p.verify(self.root, arm)
            raw = (self.root / "arms" / arm / "env.json").read_text()
            for private in (
                *self.ids,
                self.ids[0][4:],
                "private-canary",
                str(self.root),
                str(p.REPO),
            ):
                self.assertNotIn(private, raw)
            stamp = stamps[arm] = json.loads(raw)
            self.assertEqual(stamp["side"], side)
            self.assertEqual(set(stamp["versions"]), set(p.CORE))
            self.assertEqual(
                stamp["checkout"],
                subprocess.check_output(
                    ["git", "-C", p.REPO, "rev-parse", "HEAD"], text=True
                ).strip(),
            )
            self.assertRegex(stamp["board_sha256"], r"^[a-f0-9]{64}$")
        self.assertEqual(stamps["D"]["versions"], stamps["A"]["versions"])
        self.assertEqual(stamps["D"]["board_sha256"], stamps["B"]["board_sha256"])
        self.assertNotEqual(stamps["B"]["torch"], stamps["A"]["torch"])

    def test_wrong_stack_or_checkout_cannot_publish_stamp(self):
        self.runtime("B")
        with self.assertRaisesRegex(p.Rejected, "venv"):
            p.verify(self.root, "D")
        with (
            patch.dict(os.environ, PYTHONPATH=""),
            self.assertRaisesRegex(p.Rejected, "checkout"),
        ):
            p.verify(self.root, "B")
        with (
            patch.object(
                self.sglang, "__file__", self.root / "unrelated/sglang/__init__.py"
            ),
            self.assertRaisesRegex(p.Rejected, "checkout"),
        ):
            p.verify(self.root, "B")
        with (
            patch.object(sys.modules["torch"].version, "cuda", "13.0"),
            self.assertRaisesRegex(p.Rejected, "CUDA build"),
        ):
            p.verify(self.root, "B")
        pins = self.root / "state/work/B.pins"
        pins.write_text((self.root / "state/work/A.pins").read_text())
        with self.assertRaisesRegex(p.Rejected, "wrong distribution"):
            p.verify(self.root, "B")
        self.assertFalse((self.root / "arms/B/env.json").exists())

    def test_scorer_failure_prevents_environment_stamp(self):
        self.runtime("A")
        self.scorer.side_effect = p.Rejected("invalid CLIP image embedding")
        with self.assertRaisesRegex(p.Rejected, "embedding"):
            p.verify(self.root, "D")
        self.scorer.assert_called_once_with(self.root / "arms/D/hf/hub")
        self.assertFalse((self.root / "arms/D/env.json").exists())

    def test_allocation_must_match_receipt_and_cuda_in_order(self):
        for override in (
            {"CUDA_VISIBLE_DEVICES": "0,1"},
            {"WAN_UUIDS": ",".join(reversed(self.ids))},
        ):
            with (
                patch.dict(os.environ, override),
                self.assertRaisesRegex(p.Rejected, "preflight"),
            ):
                p.board_hash(self.root, self.cuda)
        self.cuda.device_count.return_value = 1
        with self.assertRaisesRegex(p.Rejected, "allocation"):
            p.board_hash(self.root, self.cuda)
        self.cuda.device_count.return_value = 2
        self.props.reverse()
        with self.assertRaisesRegex(p.Rejected, "identity"):
            p.board_hash(self.root, self.cuda)
        self.props.reverse()
        self.props[1].name = "wrong board"
        with self.assertRaisesRegex(p.Rejected, "identity"):
            p.board_hash(self.root, self.cuda)


if __name__ == "__main__":
    unittest.main()
