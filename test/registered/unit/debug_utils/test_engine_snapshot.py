"""CPU coverage for replay invariants, independent of model/kernel imports."""

import signal
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch
from safetensors.torch import load_file

from sglang.srt.debug_utils.engine_snapshot import replay
from sglang.srt.debug_utils.engine_snapshot.config import (
    _disable_graph_capture,
    replay_kwargs,
    validate_config,
)
from sglang.srt.debug_utils.engine_snapshot.state import (
    DecodeCheckpoint,
    capture,
    capture_kv,
    restore_kv,
)
from sglang.srt.debug_utils.engine_snapshot.storage import (
    Store,
    atomic_write,
    read_json,
    steps,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class Pool:
    layer_num = 1
    size = 15
    page_size = 1

    def __init__(self):
        self.keys = torch.arange(16)
        self.values = self.keys + 20

    def get_cpu_copy(self, indices):
        return [[[self.keys[indices], self.values[indices]]]]

    def load_cpu_copy(self, data, indices):
        self.keys[indices], self.values[indices] = data[0][0]


class TestEngineSnapshot(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = Store(root.name, 2, {})
        self.addCleanup(self.store.close)
        self.metadata = {
            "batch": {"forward_mode": "EXTEND", "batch_size": 2},
            "facts": {"all_greedy": True},
        }
        self.tensors = {
            "batch.req_pool_indices": torch.tensor([2, 1]),
            "batch.seq_lens": torch.tensor([3, 4]),
            "batch.extend_prefix_lens": torch.tensor([2, 3]),
            "batch.out_cache_loc": torch.tensor([6, 7]),
        }

    def test_capture_decode(self):
        class Facts(msgspec.Struct):
            grammar: bool = False
            penalties: bool = False
            watermark: bool = False
            logit_bias: bool = False
            custom_logit_processor: bool = False

        @dataclass
        class Sampling:
            sampling_seeds: torch.Tensor
            facts: Facts

        @dataclass
        class Batch:
            sampling_info: Sampling
            input_ids: torch.Tensor
            forward_mode: ForwardMode = ForwardMode.DECODE
            batch_size: int = 1
            input_ids_from_graph = return_logprob = False
            mm_inputs = beam = spec_info = ngram_embedding_info = None
            positions: torch.Tensor = torch.tensor([1])
            out_cache_loc: torch.Tensor = torch.tensor([8])
            req_pool_indices: torch.Tensor = torch.tensor([1])
            seq_lens: torch.Tensor = torch.tensor([2])

        runner = SimpleNamespace(
            device="cpu",
            token_to_kv_pool=Pool(),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.tensor([[0, 0], [7, 8]])
            ),
        )
        batch = Batch(Sampling(torch.tensor([37]), Facts()), torch.tensor([12]))
        meta, tensors = capture(runner, batch)
        batch.input_ids.zero_()
        batch.sampling_info.sampling_seeds.zero_()
        self.assertNotIn("sampling_info", meta["batch"])
        self.assertEqual(tensors["sampling.sampling_seeds"].item(), 37)
        self.assertEqual(tensors["batch.input_ids"].item(), 12)
        self.assertEqual(tensors["slots"].tolist(), [7])

    def test_shared_prefix_and_repeat(self):
        table = torch.tensor([[0, 0, 0, 0], [4, 2, 9, 7], [4, 2, 6, 0]])
        original = table.clone()
        pool = Pool()
        runner = SimpleNamespace(
            device="cpu",
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(req_to_token=table),
        )
        capture_kv(runner, self.metadata, self.tensors)
        path = self.store.commit(self.metadata, self.tensors)
        tensors = load_file(str(path / "state.safetensors"))
        self.assertEqual(tensors["slots"].tolist(), [2, 4, 9])
        for _ in range(2):
            table.zero_()
            pool.keys.fill_(-1)
            pool.values.fill_(-1)
            restore_kv(runner, read_json(path / "batch.json"), tensors)
            torch.testing.assert_close(table, original)
            self.assertEqual(pool.keys[[2, 4, 9, 6]].tolist(), [2, 4, 9, -1])
            self.assertEqual(pool.values[[2, 4, 9, 7]].tolist(), [22, 24, 29, -1])
        pool.size = 7
        with self.assertRaisesRegex(ValueError, "slots"):
            restore_kv(runner, self.metadata, tensors)

    def test_checkpoint_outlives_initial_step(self):
        for keep in (1, 4):
            store = Store(self.store.run, keep, {})
            self.addCleanup(store.close)
            checkpoint = DecodeCheckpoint(10)
            table = torch.arange(16).repeat(2, 1)
            runner = SimpleNamespace(
                device="cpu",
                token_to_kv_pool=Pool(),
                req_to_token_pool=SimpleNamespace(req_to_token=table),
            )
            # Retain the final delta when keep=1 and cross a checkpoint when keep=4.
            for offset in range(10 if keep == 1 else 11):
                n = 4 + offset
                meta = {
                    "batch": {"forward_mode": "DECODE", "batch_size": 1, "rids": ["a"]}
                }
                tensors = {
                    "batch.req_pool_indices": torch.tensor([1]),
                    "batch.seq_lens": torch.tensor([n]),
                    "batch.out_cache_loc": torch.tensor([n - 1]),
                }
                capture_kv(runner, meta, tensors, checkpoint)
                path = store.commit(meta, tensors)
                if offset == 0:
                    first = path
                    inode = (first / "state.safetensors").stat().st_ino
                elif offset < 10:
                    self.assertEqual(tensors["slots"].tolist(), list(range(3, n - 1)))
                    self.assertEqual((path / "base.safetensors").stat().st_ino, inode)
                else:
                    self.assertNotIn("base", meta["kv"])
                    self.assertEqual(tensors["slots"].numel(), n - 1)
            self.assertFalse(first.exists())
            self.assertEqual(len(steps(store.run)), keep)
            for step in steps(store.run):
                meta = read_json(step / "batch.json")
                data = load_file(str(step / "state.safetensors"))
                base_path = step / "base.safetensors"
                base = load_file(str(base_path)) if base_path.exists() else None
                if base is not None:
                    with self.assertRaisesRegex(ValueError, "Missing KV checkpoint"):
                        restore_kv(runner, meta, data)
                pool = runner.token_to_kv_pool
                pool.keys.fill_(-1)
                table.zero_()
                restore_kv(runner, meta, data, base)
                n = data["batch.seq_lens"].item()
                torch.testing.assert_close(table[1, :n], torch.arange(n))
                torch.testing.assert_close(pool.keys[: n - 1], torch.arange(n - 1))
                self.assertEqual(pool.keys[n - 1].item(), -1)

    def test_checkpoint_invalidation(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            DecodeCheckpoint(0)

        def record(rid, slots, mode="DECODE"):
            row = torch.tensor(slots)
            tensors = {
                "row.0": row,
                "batch.req_pool_indices": torch.tensor([1]),
                "batch.out_cache_loc": row[-1:],
            }
            layout = {}
            checkpoint.select(
                {"forward_mode": mode, "rids": [rid]}, tensors, [row[:-1]], layout
            )
            return "base" in layout

        for interval in (1, 10):
            checkpoint = DecodeCheckpoint(interval)
            self.assertFalse(record("a", [1, 2]))
            self.assertEqual(record("a", [1, 2, 3]), interval > 1)
            self.assertFalse(record("b", [1, 2, 3, 4]))
            self.assertFalse(record("b", [5, 2, 3, 4, 6]))
            self.assertFalse(record("b", [5, 2, 3, 4, 6, 5]))
            self.assertFalse(record("b", [7, 8], "EXTEND"))
            self.assertFalse(record("b", [7, 8, 9]))

    def test_packed_kv_restore(self):
        pool = Mock(layer_num=2, page_size=1, size=15, cpu_offloading_chunk_size=2)
        runner = SimpleNamespace(
            device="cpu",
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros(3, 4, dtype=torch.long)
            ),
        )
        self.metadata["kv"] = {"layers": 2, "page_size": 1}
        packed = torch.arange(12).reshape(2, 3, 2, 1, 1)
        self.tensors.update(
            {
                "slots": torch.tensor([2, 4, 9]),
                "kv": packed,
                "row.0": torch.tensor([4, 2, 6]),
                "row.1": torch.tensor([4, 2, 9, 7]),
            }
        )
        restore_kv(runner, self.metadata, self.tensors)
        chunks, slots = pool.load_cpu_copy.call_args.args
        torch.testing.assert_close(slots, self.tensors["slots"])
        for layer, parts in enumerate(chunks):
            for kind in range(2):
                torch.testing.assert_close(
                    torch.cat([p[kind] for p in parts]), packed[kind, :, layer]
                )

    def test_retention_and_interrupted_write(self):
        paths = [self.store.commit({}, {}) for _ in range(3)]
        self.assertFalse(paths[0].exists())
        with self.assertRaises(TypeError):
            self.store.commit({"invalid": object()}, {})
        self.assertEqual(steps(self.store.run), paths[1:])
        self.assertEqual(steps(self.store.run, 3), paths[2:])

    def test_process_death(self):
        code = """
import os, signal, sys, torch
from sglang.srt.debug_utils.engine_snapshot.storage import Store
store = Store(sys.argv[1], 1, {})
tensor = torch.tensor([42])
store.commit({}, {"input": tensor})
tensor.zero_()
os.kill(os.getpid(), signal.SIGKILL)
"""
        child = subprocess.run(
            [sys.executable, "-c", code, str(self.store.run)], timeout=60
        )
        self.assertEqual(child.returncode, -signal.SIGKILL)
        (path,) = steps(next(self.store.run.glob("run-*")))
        self.assertEqual(load_file(str(path / "state.safetensors"))["input"].item(), 42)
        self.assertFalse((path / "reference.safetensors").exists())

    def test_config(self):
        raw = {
            "attention_backend": None,
            "random_seed": None,
            "enable_engine_snapshot": True,
        }
        resolved = {"attention_backend": "fa3", "random_seed": 23, "port": 10}
        kwargs = replay_kwargs({"original": raw, "resolved": resolved})
        self.assertIsNone(kwargs["attention_backend"])
        self.assertFalse(kwargs["enable_engine_snapshot"])
        self.assertEqual(kwargs["random_seed"], 23)
        validate_config(resolved, dict(resolved, port=11))
        with self.assertRaisesRegex(ValueError, "attention_backend"):
            validate_config(resolved, dict(resolved, attention_backend="triton"))

    def test_force_eager_preserves_recorded_graph_settings(self):
        original = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, bs=[1, 2, 4]),
            prefill=PhaseConfig(backend=Backend.BREAKABLE, max_bs=128),
        )
        context = Mock()
        context.config_leaf.return_value = original
        _disable_graph_capture(context)
        actual = context.override.call_args.kwargs["cuda_graph_config"]
        self.assertEqual(actual.decode.backend, Backend.DISABLED)
        self.assertEqual(actual.prefill.backend, Backend.DISABLED)
        self.assertEqual(actual.decode.bs, [1, 2, 4])
        self.assertEqual(actual.prefill.max_bs, 128)
        self.assertEqual(original.decode.backend, Backend.FULL)
        self.assertEqual(original.prefill.backend, Backend.BREAKABLE)

    def test_unseeded_rows_use_logits(self):
        self.metadata["facts"]["all_greedy"] = False
        inputs = {"sampling.top_ks": torch.tensor([1, 20])}
        rows = replay.checked_rows(self.metadata, inputs)
        expected = {"tokens": torch.tensor([1, 2]), "logits": torch.ones(2, 3)}
        actual = dict(expected, tokens=torch.tensor([1, 3]))
        self.assertEqual(replay.compare(expected, actual, rows, atol=0, rtol=0), 0)
        inputs["sampling.sampling_seeds"] = torch.tensor([7, 8])
        with self.assertRaises(AssertionError):
            replay.compare(
                expected,
                actual,
                replay.checked_rows(self.metadata, inputs),
                atol=0,
                rtol=0,
            )
        with self.assertRaises(AssertionError):
            replay.compare(
                expected, dict(actual, logits=torch.zeros(2, 3)), rows, atol=0, rtol=0
            )

    def test_replay_checks_route_and_restores_every_time(self):
        def forward(batch):
            batch.snapshot_dispatch("eager", None)
            return SimpleNamespace(
                logits_output=SimpleNamespace(next_token_logits=torch.ones(2, 3))
            )

        runner = SimpleNamespace(
            forward=forward, sample=lambda *_: torch.tensor([1, 2])
        )
        path = self.store.commit(self.metadata, self.tensors)
        args = SimpleNamespace(repeat=2, force_eager=False, atol=0, rtol=0)
        with patch.object(
            replay, "restore", return_value=SimpleNamespace(is_prefill_only=False)
        ) as restore:
            atomic_write(path / "route.json", {"kind": "eager", "key": None})
            self.assertEqual(
                replay.replay_step(runner, path, args)["status"], "NO_REFERENCE"
            )
            self.assertEqual(restore.call_count, 2)
            atomic_write(
                path / "reference.safetensors",
                {"tokens": torch.tensor([1, 2]), "logits": torch.ones(2, 3)},
            )
            self.assertEqual(replay.replay_step(runner, path, args)["status"], "PASS")
            atomic_write(
                path / "route.json", {"kind": "decode_graph", "key": {"size": 4}}
            )
            with self.assertRaisesRegex(ValueError, "Execution path"):
                replay.replay_step(runner, path, args)
            args.force_eager = True
            self.assertEqual(replay.replay_step(runner, path, args)["status"], "PASS")
            runner.sample = lambda *_: torch.tensor([1, 3])
            with self.assertRaises(AssertionError):
                replay.replay_step(runner, path, args)


if __name__ == "__main__":
    unittest.main()
