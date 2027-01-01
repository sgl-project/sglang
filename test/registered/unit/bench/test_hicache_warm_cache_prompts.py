"""CPU tests for the standalone HiCache warm-cache benchmark."""

import random
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The benchmark script lives outside the installed sglang package.
script = Path(__file__).resolve().parents[4] / "benchmark/hicache/bench_warm_cache.py"
bench = runpy.run_path(str(script))
build_prompts = bench["build_prompts"]
benchmark_shared_prefix_pct = bench["benchmark_shared_prefix_pct"]


class TestWarmCachePrompts(unittest.TestCase):
    def test_full_prefix_is_shared_by_independent_requests(self):
        vocab = list(range(16))
        rng = random.Random(42)
        rows = build_prompts(vocab, 100, 100, 3, rng)

        expected_rng = random.Random(42)
        expected = expected_rng.choices(vocab, k=100)
        self.assertEqual(rows, [{"input_ids": expected, "prompt_len": 100}] * 3)
        self.assertEqual(rng.getstate(), expected_rng.getstate())
        self.assertEqual(len({id(row) for row in rows}), 3)
        for row in rows:
            self.assertIs(row["input_ids"], rows[0]["input_ids"])

    def test_partial_prefix_draws_a_suffix_for_each_request(self):
        vocab = list(range(16))
        rng = random.Random(42)
        rows = build_prompts(vocab, 100, 99, 3, rng)

        expected_rng = random.Random(42)
        prefix = expected_rng.choices(vocab, k=99)
        for row in rows:
            self.assertEqual(
                row["input_ids"], prefix + expected_rng.choices(vocab, k=1)
            )
        self.assertEqual(len({id(row["input_ids"]) for row in rows}), 3)
        self.assertEqual(rng.getstate(), expected_rng.getstate())


class TestWarmCacheBenchmark(unittest.IsolatedAsyncioTestCase):
    async def test_warmup_reuses_ids_only_at_full_prefix(self):
        args = SimpleNamespace(
            total_tokens=100,
            num_prompts=3,
            max_concurrency=2,
            output_len=1,
            backend="sglang",
            output_file=None,
        )
        for pct in (0, 99, 100):
            with self.subTest(pct=pct):
                flush = Mock()
                warmup = AsyncMock()
                batch = AsyncMock(return_value=[SimpleNamespace(success=True)] * 3)
                timer = SimpleNamespace(sleep=Mock(), perf_counter=Mock(return_value=0))
                with patch.dict(
                    benchmark_shared_prefix_pct.__globals__,
                    args=args,
                    flush_cache=flush,
                    warm_shared_prefix=warmup,
                    run_batch=batch,
                    time=timer,
                    calculate_metrics=Mock(
                        return_value=(SimpleNamespace(completed=3), None)
                    ),
                    print_benchmark_result=Mock(),
                    maybe_write_summary_jsonl=Mock(),
                ):
                    (
                        _,
                        _,
                        prefix_len,
                        suffix_len,
                        completed,
                    ) = await benchmark_shared_prefix_pct(
                        "http://localhost/generate",
                        "http://localhost",
                        None,
                        list(range(16)),
                        random.Random(42),
                        pct,
                    )

                self.assertEqual(
                    (prefix_len, suffix_len, completed), (pct, 100 - pct, 3)
                )
                flush.assert_called_once_with("http://localhost")
                batch.assert_awaited_once()
                prompt_ids = [
                    row["input_ids"] for row in batch.call_args.kwargs["prompts"]
                ]
                self.assertEqual([len(ids) for ids in prompt_ids], [100] * 3)
                if pct == 0:
                    warmup.assert_not_awaited()
                    continue

                warmup.assert_awaited_once()
                warm_ids = warmup.call_args.kwargs["shared_prefix_ids"]
                self.assertEqual(warm_ids, prompt_ids[0][:pct])
                for ids in prompt_ids:
                    if pct == 100:
                        self.assertIs(warm_ids, ids)
                    else:
                        self.assertIsNot(warm_ids, ids)


if __name__ == "__main__":
    unittest.main()
