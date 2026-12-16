"""CPU unit tests for speculative token-map loading and validation."""

import os
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import load_token_map
from sglang.srt.speculative.standalone_worker_v2 import StandaloneDraftWorker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLoadTokenMap(CustomTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir.name

    def tearDown(self):
        self._tmpdir.cleanup()

    def _save(self, name: str, obj) -> str:
        path = os.path.join(self.tmpdir, name)
        torch.save(obj, path)
        return path

    def test_loads_tensors_and_sequences_without_warnings(self):
        expected = [42, 0, 19, 2, 5]
        payloads = [
            ("int64.pt", torch.tensor(expected, dtype=torch.int64)),
            ("int32.pt", torch.tensor(expected, dtype=torch.int32)),
            ("int16.pt", torch.tensor(expected, dtype=torch.int16)),
            ("uint8.pt", torch.tensor(expected, dtype=torch.uint8)),
            ("list.pt", expected),
            ("tuple.pt", tuple(expected)),
        ]
        for name, payload in payloads:
            path = self._save(name, payload)
            with self.subTest(name=name):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    out = load_token_map(path)
                user_warnings = [
                    w for w in caught if issubclass(w.category, UserWarning)
                ]
                self.assertEqual(user_warnings, [])
                self.assertEqual(out.dtype, torch.int64)
                self.assertEqual(out.device.type, "cpu")
                self.assertTrue(out.is_contiguous())
                self.assertEqual(out.tolist(), expected)

    def test_loads_onto_cpu_with_weights_only(self):
        path = self._save("map.pt", torch.tensor([3, 1, 2], dtype=torch.int64))
        with mock.patch(
            "sglang.srt.speculative.spec_utils.torch.load", wraps=torch.load
        ) as spy_load:
            out = load_token_map(path)

        spy_load.assert_called_once_with(path, map_location="cpu", weights_only=True)
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(out.tolist(), [3, 1, 2])

    def test_rejects_invalid_payloads(self):
        bad_payloads = [
            ("float32.pt", torch.tensor([1.0, 2.5], dtype=torch.float32), "integer"),
            ("complex64.pt", torch.tensor([1 + 0j, 2 + 0j]), "integer"),
            (
                "bool_tensor.pt",
                torch.tensor([True, False], dtype=torch.bool),
                "integer",
            ),
            ("bool_list.pt", [True, 1], "integers"),
            ("float_list.pt", [1.0, 2.0], "integers"),
            ("dict_payload.pt", {"ids": [1, 2]}, "1-D integer tensor"),
            ("scalar_tensor.pt", torch.tensor(5, dtype=torch.int64), "1-D"),
            (
                "matrix_tensor.pt",
                torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
                "1-D",
            ),
            ("empty_tensor.pt", torch.empty(0, dtype=torch.int64), "empty"),
            ("empty_list.pt", [], "empty"),
            (
                "negative_tensor.pt",
                torch.tensor([0, -1, 2], dtype=torch.int64),
                "non-negative",
            ),
            ("negative_list.pt", [0, -1, 2], "non-negative"),
            ("dup_tensor.pt", torch.tensor([3, 1, 3], dtype=torch.int64), "duplicate"),
            ("dup_list.pt", [3, 1, 3], "duplicate"),
            ("overflow_list.pt", [0, 1 << 63], "out-of-range"),
        ]
        for name, payload, pattern in bad_payloads:
            path = self._save(name, payload)
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, pattern) as ctx:
                    load_token_map(path)
                self.assertIn(name, str(ctx.exception))

    def test_vocab_size_and_min_size_bounds(self):
        path = self._save("bounds.pt", [0, 9, 4])
        out = load_token_map(path, vocab_size=10, min_size=3)
        self.assertEqual(out.tolist(), [0, 9, 4])

        with self.assertRaisesRegex(ValueError, "vocab_size=9"):
            load_token_map(path, vocab_size=9, min_size=1)
        with self.assertRaisesRegex(ValueError, "min_size=4"):
            load_token_map(path, vocab_size=10, min_size=4)
        with self.assertRaisesRegex(ValueError, "min_size"):
            load_token_map(path, min_size=0)
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            load_token_map(path, vocab_size=0)

    def test_remote_snapshot_download_fallback_preserved(self):
        self._save("freq_test.pt", [8, 3, 1])
        remote_repo = "/".join(("mock_org", "mock_repo"))
        remote_ref = "/".join((remote_repo, "freq_test.pt"))

        with (
            envs.SGLANG_USE_MODELSCOPE.override(False),
            mock.patch(
                "sglang.srt.speculative.spec_utils.snapshot_download",
                return_value=self.tmpdir,
            ) as mock_dl,
        ):
            out = load_token_map(remote_ref)

        mock_dl.assert_called_once_with(
            remote_repo,
            ignore_patterns=["*.bin", "*.safetensors"],
        )
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(out.tolist(), [8, 3, 1])


class TestEagleWorkerTokenMapValidation(CustomTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir.name

    def tearDown(self):
        self._tmpdir.cleanup()

    def _make_worker(self, *, token_id_vocab_size: int, vocab_size: int, topk: int):
        worker = object.__new__(EagleDraftWorker)
        worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
        worker.topk = topk
        worker.target_worker = SimpleNamespace(
            model_config=SimpleNamespace(
                vocab_size=vocab_size,
                token_id_vocab_size=token_id_vocab_size,
            )
        )
        return worker

    def test_init_token_map_enforces_logical_vocab_and_topk(self):
        worker = self._make_worker(token_id_vocab_size=10, vocab_size=16, topk=4)

        oob_path = os.path.join(self.tmpdir, "oob.pt")
        torch.save([0, 1, 2, 10], oob_path)
        with mock.patch(
            "sglang.srt.speculative.eagle_worker_v2.get_spec",
            return_value=SimpleNamespace(speculative_token_map=oob_path),
        ):
            with self.assertRaisesRegex(ValueError, "vocab_size=10"):
                worker.init_token_map()

        short_path = os.path.join(self.tmpdir, "short.pt")
        torch.save([0, 1, 2], short_path)
        with mock.patch(
            "sglang.srt.speculative.eagle_worker_v2.get_spec",
            return_value=SimpleNamespace(speculative_token_map=short_path),
        ):
            with self.assertRaisesRegex(ValueError, "min_size=4"):
                worker.init_token_map()

        ok_path = os.path.join(self.tmpdir, "ok.pt")
        torch.save([9, 0, 5, 2], ok_path)
        with mock.patch(
            "sglang.srt.speculative.eagle_worker_v2.get_spec",
            return_value=SimpleNamespace(speculative_token_map=ok_path),
        ):
            worker.init_token_map()
        self.assertEqual(worker.hot_token_id.tolist(), [9, 0, 5, 2])

    def test_init_lm_head_rejects_id_beyond_head_rows(self):
        worker = self._make_worker(token_id_vocab_size=16, vocab_size=16, topk=2)
        worker.hot_token_id = torch.tensor([0, 8], dtype=torch.int64)
        embed = torch.randn(16, 4)
        head = torch.randn(8, 4)
        called = False

        def set_embed_and_head(e, h):
            nonlocal called
            called = True

        worker.target_worker.model_runner = SimpleNamespace(
            model=SimpleNamespace(lm_head=None)
        )
        worker.draft_runner = SimpleNamespace(
            model=SimpleNamespace(set_embed_and_head=set_embed_and_head)
        )
        worker._resolve_shared_embed_and_head = lambda: (embed, head)

        with self.assertRaisesRegex(ValueError, "8 rows"):
            worker.init_lm_head()
        self.assertFalse(called)

    def test_init_lm_head_moves_hot_token_map_when_head_is_none(self):
        for embed, fallback_device, expected_device in (
            (SimpleNamespace(device="cuda:1"), "cuda:0", "cuda:1"),
            (None, "cuda:0", "cuda:0"),
        ):
            with self.subTest(embed_is_none=embed is None):
                worker = self._make_worker(
                    token_id_vocab_size=16, vocab_size=16, topk=2
                )
                worker.device = fallback_device
                moved_map = torch.tensor([0, 1, 2], dtype=torch.int64)
                moved_devices = []
                fake_map = mock.MagicMock()

                def fake_to(
                    device, *, _moved_devices=moved_devices, _moved_map=moved_map
                ):
                    _moved_devices.append(device)
                    return _moved_map

                fake_map.to.side_effect = fake_to
                worker.hot_token_id = fake_map

                bound = []
                worker.target_worker.model_runner = SimpleNamespace(
                    model=SimpleNamespace(lm_head=None)
                )
                worker.draft_runner = SimpleNamespace(
                    model=SimpleNamespace(
                        set_embed_and_head=lambda e, h: bound.append((e, h))
                    )
                )
                worker._resolve_shared_embed_and_head = lambda _e=embed: (_e, None)

                worker.init_lm_head()
                self.assertEqual(moved_devices, [expected_device])
                self.assertIs(worker.hot_token_id, moved_map)
                self.assertEqual(bound, [(embed, None)])

    def test_standalone_init_lm_head_moves_hot_token_map_to_draft_device(self):
        worker = object.__new__(StandaloneDraftWorker)
        worker.device = "cuda:0"
        cpu_map = torch.tensor([0, 1, 2], dtype=torch.int64)
        moved_devices = []
        fake_map = mock.MagicMock()

        def fake_to(device):
            moved_devices.append(device)
            return cpu_map

        fake_map.to.side_effect = fake_to
        worker.hot_token_id = fake_map

        worker.init_lm_head()
        self.assertEqual(moved_devices, ["cuda:0"])
        self.assertIs(worker.hot_token_id, cpu_map)

        worker.hot_token_id = None
        worker.init_lm_head()
        self.assertIsNone(worker.hot_token_id)


if __name__ == "__main__":
    unittest.main()
