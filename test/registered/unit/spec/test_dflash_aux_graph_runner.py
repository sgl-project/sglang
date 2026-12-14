import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.model_executor import graph_memory_usage
from sglang.srt.speculative import dflash_worker_v2 as dw
from sglang.srt.speculative.dflash_aux_graph_runner import (
    DFlashAuxGraphRunner,
    DFlashSplitAuxGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_BLOCK = 4
_WIDTH = 6
_PROJECTED_WIDTH = 3


def _runner(*, capture_bs=(1, 2, 4, 8), with_corrector=True):
    runner = DFlashAuxGraphRunner(
        lambda *args: None,
        capture_bs=capture_bs,
        block_size=_BLOCK,
        hidden_width=_WIDTH,
        hidden_dtype=torch.float32,
        with_corrector=with_corrector,
        device=torch.device("cpu"),
    )
    runner.graphs = {bs: f"graph{bs}" for bs in runner.capture_bs}
    return runner


def _batch(bs, *, seed, with_corrector=True):
    gen = torch.Generator().manual_seed(seed)
    rows = bs * _BLOCK
    return dict(
        target_hidden=torch.randn((rows, _WIDTH), generator=gen),
        cache_loc=torch.randint(1, 1000, (rows,), generator=gen),
        positions=torch.randint(0, 1000, (rows,), generator=gen),
        commit_lens=torch.randint(1, _BLOCK + 1, (bs,), generator=gen).int(),
        corrector_locs=(
            torch.randint(1, 1000, (rows,), generator=gen) if with_corrector else None
        ),
    )


class TestDFlashAuxGraphRunner(CustomTestCase):
    def test_batch_runs_in_the_smallest_bucket_that_holds_it(self):
        runner = _runner()
        for bs, bucket in ((1, 1), (2, 2), (3, 4), (5, 8), (8, 8)):
            with self.subTest(bs=bs):
                self.assertEqual(runner.bucket_for(bs), bucket)
                graph = runner.load_batch(**_batch(bs, seed=bs))
                self.assertEqual(graph, f"graph{bucket}")

    def test_padding_requests_commit_nothing_after_a_larger_batch(self):
        for with_corrector in (True, False):
            with self.subTest(with_corrector=with_corrector):
                runner = _runner(with_corrector=with_corrector)
                runner.load_batch(**_batch(8, seed=0, with_corrector=with_corrector))
                small = _batch(3, seed=1, with_corrector=with_corrector)
                runner.load_batch(**small)
                rows, padded_rows = 3 * _BLOCK, 4 * _BLOCK
                self.assertTrue(
                    torch.equal(runner.hidden[:rows], small["target_hidden"])
                )
                self.assertTrue(
                    torch.equal(runner.cache_loc[:rows], small["cache_loc"])
                )
                self.assertTrue(
                    torch.equal(runner.positions[:rows], small["positions"])
                )
                self.assertTrue(
                    torch.equal(runner.commit_lens[:3], small["commit_lens"])
                )
                self.assertEqual(int(runner.commit_lens[3]), 0)
                self.assertFalse(runner.cache_loc[rows:padded_rows].any())
                if with_corrector:
                    self.assertTrue(
                        torch.equal(
                            runner.corrector_locs[:rows], small["corrector_locs"]
                        )
                    )
                    self.assertFalse(runner.corrector_locs[rows:padded_rows].any())


class TestDFlashWorkerAuxGraphRunner(CustomTestCase):
    def _worker(
        self, *, decode_bs, max_running_requests, projected=False, window=False
    ):
        worker = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
        # One draft layer; a window draft's layer writes a non-owner sub-pool.
        router = KVLayerRouter.from_layer_maps(
            SimpleNamespace(),
            [("window" if window else "full", None, {0: 0})],
            owner="full",
        )
        worker.draft_model_runner = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(layer_router=router)
        )
        worker._aux_graph_runner = None
        worker._batched_small_copy = False
        worker.corrector = None
        worker.block_size = _BLOCK
        worker.device = "cpu"
        worker.gpu_id = 0
        worker.draft_parallel_layout = None
        worker.draft_model = SimpleNamespace(
            target_hidden_width=_WIDTH,
            fc_tp_columns=(0, _PROJECTED_WIDTH) if projected else None,
            # Like serving: runs under inference mode and returns a new tensor.
            project_target_hidden=lambda h: h[:, :_PROJECTED_WIDTH] * 2,
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=0))
                )
            ],
        )
        worker._target_runner = SimpleNamespace(
            decode_cuda_graph_capture_bs=list(decode_bs),
            max_running_requests=max_running_requests,
            dtype=torch.bfloat16,
        )
        return worker

    def _init(self, worker):
        captured = []
        with (
            patch.object(
                dw.DFlashWorkerV2,
                "target_worker",
                new=property(
                    lambda self: SimpleNamespace(model_runner=self._target_runner)
                ),
                create=True,
            ),
            patch.object(
                dw, "draft_tp_context", lambda layout: contextlib.nullcontext()
            ),
            patch.object(
                graph_memory_usage,
                "get_available_gpu_memory",
                return_value=10.0,
            ),
            patch.object(
                DFlashAuxGraphRunner,
                "capture",
                lambda runner: captured.append(list(runner.capture_bs)),
            ),
            torch.no_grad(),
        ):
            worker._init_aux_graph_runner()
        return captured

    def test_buckets_follow_the_decode_graph_up_to_the_running_limit(self):
        decode_bs = [1, 2, 4, 8, 16, 24, 32]
        for running, expected in (
            (20, [1, 2, 4, 8, 16, 24]),
            (24, [1, 2, 4, 8, 16, 24]),
            (3, [1, 2, 4]),
            (64, decode_bs),
        ):
            with self.subTest(running=running):
                worker = self._worker(decode_bs=decode_bs, max_running_requests=running)
                self.assertEqual(self._init(worker), [expected])
                self.assertEqual(worker._aux_graph_runner.capture_bs, expected)

    def test_no_runner_without_decode_graphs(self):
        worker = self._worker(decode_bs=[], max_running_requests=8)
        self.assertEqual(self._init(worker), [])
        self.assertIsNone(worker._aux_graph_runner)

    def test_no_runner_for_a_window_draft(self):
        # The aux graphs hold no window write ids; such drafts append eagerly.
        worker = self._worker(decode_bs=[1, 2, 4], max_running_requests=4, window=True)
        self.assertEqual(self._init(worker), [])
        self.assertIsNone(worker._aux_graph_runner)

    def test_mla_draft_uses_kv_routes(self):
        for window in (False, True):
            with self.subTest(window=window):
                worker = self._worker(
                    decode_bs=[1, 2], max_running_requests=2, window=window
                )
                # MLA exposes attn_mqa, not the MHA-specific attn attribute.
                worker.draft_model.layers[0].self_attn = SimpleNamespace(
                    attn_mqa=SimpleNamespace(layer_id=0)
                )
                self.assertEqual(self._init(worker), [] if window else [[1, 2]])

    def test_plain_pool_captures_aux_graphs(self):
        worker = self._worker(decode_bs=[1, 2], max_running_requests=2)
        worker.draft_model_runner.token_to_kv_pool.layer_router = PlainPoolRouter(
            SimpleNamespace(start_layer=0, layer_num=1), "full"
        )
        self.assertEqual(self._init(worker), [[1, 2]])

    def test_window_after_owner_layer_skips_aux_graphs(self):
        worker = self._worker(decode_bs=[1, 2], max_running_requests=2)
        worker.draft_model.layers.append(
            SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=1)))
        )
        worker.draft_model_runner.token_to_kv_pool.layer_router = (
            KVLayerRouter.from_layer_maps(
                SimpleNamespace(),
                [("full", None, {0: 0}), ("window", None, {1: 0})],
                owner="full",
            )
        )
        self.assertEqual(self._init(worker), [])
        self.assertIsNone(worker._aux_graph_runner)

    def test_static_width_follows_the_projection(self):
        for projected in (False, True):
            with self.subTest(projected=projected):
                worker = self._worker(
                    decode_bs=[1, 2], max_running_requests=2, projected=projected
                )
                self._init(worker)
                runner = worker._aux_graph_runner
                width = _PROJECTED_WIDTH if projected else _WIDTH
                self.assertEqual(tuple(runner.hidden.shape), (2 * _BLOCK, width))
                self.assertEqual(runner.hidden.dtype, torch.bfloat16)
                self.assertFalse(runner.hidden.is_inference())

    def test_mismatched_hidden_appends_eagerly_and_warns_once(self):
        worker = self._worker(decode_bs=[1, 2], max_running_requests=2)
        worker._aux_graph_runner = _runner(capture_bs=(1, 2))
        worker._logged_aux_graph_mismatch = False
        worker._aux_overlap = False
        worker.draft_model.fc_tp_columns = None
        eager = []

        def append(bs, width):
            rows = bs * _BLOCK
            worker._append_target_hidden_decode(
                target_hidden=torch.zeros((rows, width)),
                cache_loc=torch.zeros((rows,), dtype=torch.int64),
                positions=torch.zeros((rows,), dtype=torch.int64),
                cache_loc_2d=torch.zeros((bs, _BLOCK), dtype=torch.int64),
                commit_lens=torch.zeros((bs,), dtype=torch.int32),
            )

        with (
            patch.object(
                worker,
                "_append_target_hidden_to_draft_kv_by_loc",
                lambda **kwargs: eager.append(kwargs["target_hidden"].shape),
                create=True,
            ),
            self.assertLogs(dw.logger, level="WARNING") as logs,
        ):
            for _ in range(3):
                append(2, _WIDTH + 1)
            # Past the largest bucket: eager like the target decode, not logged.
            append(3, _WIDTH)
        self.assertEqual(len(eager), 4)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("Logged once per worker", logs.records[0].getMessage())


def _split_runner(*, capture_bs=(1, 2, 4, 8), with_corrector=True):
    runner = DFlashSplitAuxGraphRunner(
        lambda hidden, positions: None,
        lambda **kwargs: None,
        capture_bs=capture_bs,
        block_size=_BLOCK,
        hidden_width=_WIDTH,
        hidden_dtype=torch.float32,
        with_corrector=with_corrector,
        device=torch.device("cpu"),
    )
    runner.graphs = {bs: (f"project{bs}", f"store{bs}") for bs in runner.capture_bs}
    return runner


def _store_batch(bs, *, seed, with_corrector=True):
    gen = torch.Generator().manual_seed(seed)
    cache_loc = torch.randint(1, 1000, (bs * _BLOCK,), generator=gen)
    return dict(
        cache_loc=cache_loc,
        cache_loc_2d=cache_loc.view(bs, _BLOCK),
        commit_lens=torch.randint(1, _BLOCK + 1, (bs,), generator=gen).int(),
        corrector_rpi=(
            torch.randint(1, 100, (bs,), generator=gen) if with_corrector else None
        ),
    )


class TestDFlashSplitAuxGraphRunner(CustomTestCase):
    def _projected(self, runner, bs):
        # project() replays on a CUDA stream; the store reads only what it records.
        runner._projected = (bs, runner.bucket_for(bs))

    def test_store_replays_the_bucket_of_this_rounds_projection(self):
        runner = _split_runner()
        for bs, bucket in ((1, 1), (3, 4), (5, 8), (8, 8)):
            with self.subTest(bs=bs):
                self.assertTrue(runner.can_run(bs))
                self._projected(runner, bs)
                graph = runner.load_store(**_store_batch(bs, seed=bs))
                self.assertEqual(graph, f"store{bucket}")
        self.assertFalse(runner.can_run(0))
        self.assertFalse(runner.can_run(9))

    def test_padding_requests_commit_nothing_after_a_larger_batch(self):
        for with_corrector in (True, False):
            with self.subTest(with_corrector=with_corrector):
                runner = _split_runner(with_corrector=with_corrector)
                self._projected(runner, 8)
                runner.load_store(
                    **_store_batch(8, seed=0, with_corrector=with_corrector)
                )
                small = _store_batch(3, seed=1, with_corrector=with_corrector)
                self._projected(runner, 3)
                runner.load_store(**small)
                rows = 3 * _BLOCK
                self.assertTrue(
                    torch.equal(runner.cache_loc[:rows], small["cache_loc"])
                )
                self.assertTrue(
                    torch.equal(runner.commit_lens[:3], small["commit_lens"])
                )
                self.assertEqual(int(runner.commit_lens[3]), 0)
                if with_corrector:
                    self.assertTrue(
                        torch.equal(runner.corrector_rpi[:3], small["corrector_rpi"])
                    )
                    self.assertEqual(int(runner.corrector_rpi[3]), 0)

    def test_store_refuses_a_round_it_did_not_project(self):
        runner = _split_runner()
        with self.assertRaisesRegex(RuntimeError, "without this round's projection"):
            runner.load_store(**_store_batch(2, seed=0))
        self._projected(runner, 2)
        runner.load_store(**_store_batch(2, seed=0))
        # One store per projection.
        with self.assertRaisesRegex(RuntimeError, "without this round's projection"):
            runner.load_store(**_store_batch(2, seed=0))

    def test_cleanup_releases_both_graphs_of_every_bucket(self):
        runner = _split_runner(capture_bs=(1, 2))
        reset = []
        graph = lambda name: SimpleNamespace(reset=lambda: reset.append(name))
        runner.graphs = {bs: (graph(f"p{bs}"), graph(f"s{bs}")) for bs in (1, 2)}
        runner.cleanup()
        self.assertEqual(sorted(reset), ["p1", "p2", "s1", "s2"])
        self.assertEqual(runner.graphs, {})

    def test_store_checks_rows_and_corrector_against_the_projection(self):
        runner = _split_runner()
        self._projected(runner, 2)
        with self.assertRaisesRegex(ValueError, "cache_loc_2d"):
            runner.load_store(**_store_batch(3, seed=0))
        self._projected(runner, 2)
        with self.assertRaisesRegex(ValueError, "corrector rows"):
            runner.load_store(**_store_batch(2, seed=0, with_corrector=False))


if __name__ == "__main__":
    unittest.main()
