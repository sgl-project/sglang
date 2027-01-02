import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.model_executor import graph_memory_usage
from sglang.srt.speculative import dflash_worker_v2 as dw
from sglang.srt.speculative.dflash_aux_graph_runner import DFlashAuxGraphRunner
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_BLOCK = 4
_WIDTH = 6
_PROJECTED_WIDTH = 3


def _runner(
    *,
    capture_bs=(1, 2, 4, 8),
    with_corrector=True,
    is_mrope=False,
    append_fn=None,
):
    runner = DFlashAuxGraphRunner(
        append_fn if append_fn is not None else (lambda *args: None),
        capture_bs=capture_bs,
        block_size=_BLOCK,
        hidden_width=_WIDTH,
        hidden_dtype=torch.float32,
        with_corrector=with_corrector,
        device=torch.device("cpu"),
        is_mrope=is_mrope,
    )
    runner.graphs = {bs: f"graph{bs}" for bs in runner.capture_bs}
    return runner


def _batch(bs, *, seed, with_corrector=True, is_mrope=False):
    gen = torch.Generator().manual_seed(seed)
    rows = bs * _BLOCK
    pos_shape = (3, rows) if is_mrope else (rows,)
    return dict(
        target_hidden=torch.randn((rows, _WIDTH), generator=gen),
        cache_loc=torch.randint(1, 1000, (rows,), generator=gen),
        positions=torch.randint(0, 1000, pos_shape, generator=gen),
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

    def test_mrope_positions_buffer_and_strided_copy(self):
        seen_pos = []
        runner = _runner(
            with_corrector=False,
            is_mrope=True,
            append_fn=lambda _h, _loc, pos, _loc2d, _cl, _corr: seen_pos.append(
                pos.clone()
            ),
        )
        self.assertEqual(tuple(runner.positions.shape), (3, 8 * _BLOCK))

        small = _batch(3, seed=7, with_corrector=False, is_mrope=True)
        rows = 3 * _BLOCK
        self.assertTrue(
            runner.can_run_graph(
                3, small["target_hidden"], positions=small["positions"]
            )
        )
        pos_1d = torch.arange(rows, dtype=torch.int64)
        self.assertTrue(
            runner.can_run_graph(3, small["target_hidden"], positions=pos_1d)
        )
        self.assertFalse(
            runner.can_run_graph(
                3,
                small["target_hidden"],
                positions=torch.zeros((2, rows), dtype=torch.int64),
            )
        )
        graph = runner.load_batch(**small)
        self.assertEqual(graph, "graph4")
        self.assertTrue(torch.equal(runner.positions[:, :rows], small["positions"]))
        runner._run(3)
        self.assertEqual(len(seen_pos), 1)
        self.assertEqual(tuple(seen_pos[0].shape), (3, rows))
        self.assertTrue(torch.equal(seen_pos[0], small["positions"]))

        # Equal-axis 1-D decode routes to graphs_1d and positions_1d.
        runner.graphs_1d = {bs: f"graph1d_{bs}" for bs in runner.capture_bs}
        small_1d = {**small, "positions": pos_1d}
        self.assertEqual(runner.load_batch(**small_1d), "graph1d_4")
        self.assertTrue(torch.equal(runner.positions_1d[:rows], pos_1d))
        runner._run(3, use_1d=True)
        self.assertEqual(len(seen_pos), 2)
        self.assertEqual(tuple(seen_pos[1].shape), (rows,))
        self.assertTrue(torch.equal(seen_pos[1], pos_1d))


class TestDFlashWorkerAuxGraphRunner(CustomTestCase):
    def _worker(
        self,
        *,
        decode_bs,
        max_running_requests,
        projected=False,
        window=False,
        is_mrope=False,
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
            is_mrope_enabled=is_mrope,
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

    def test_mrope_flag_follows_draft_model(self):
        for is_mrope in (False, True):
            with self.subTest(is_mrope=is_mrope):
                worker = self._worker(
                    decode_bs=[1, 2], max_running_requests=2, is_mrope=is_mrope
                )
                self._init(worker)
                runner = worker._aux_graph_runner
                expected = (3, 2 * _BLOCK) if is_mrope else (2 * _BLOCK,)
                self.assertEqual(runner.is_mrope, is_mrope)
                self.assertEqual(tuple(runner.positions.shape), expected)

    def test_append_accepts_3xN_mrope_and_rejects_bad_shapes(self):
        worker = self._worker(decode_bs=[1, 2], max_running_requests=2, is_mrope=True)
        worker.model_runner = SimpleNamespace(device=torch.device("cpu"))
        worker.draft_model_runner.token_to_kv_pool = SimpleNamespace()
        worker.draft_model.supports_fused_context_kv = False
        worker.draft_model.fc_tp_columns = None
        worker.draft_parallel_layout = SimpleNamespace(tp_group=None)
        worker.corrector = None
        worker.lilicorr = None
        worker._use_fused_kv_materialize = False
        worker._fused_kv_helper = None
        worker._logged_padding_trim = True
        captured_positions = []
        worker._append_target_hidden_sequential = lambda **kwargs: (
            captured_positions.append(kwargs["ctx_positions"])
        )

        hidden = torch.zeros((4, _WIDTH))
        cache_loc = torch.arange(4, dtype=torch.int64)
        good_pos = torch.arange(12, dtype=torch.int64).view(3, 4)

        with patch.object(
            dw, "draft_tp_context", lambda layout: contextlib.nullcontext()
        ):
            worker._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=hidden,
                cache_loc=cache_loc,
                positions=good_pos,
            )
        self.assertEqual(len(captured_positions), 1)
        self.assertEqual(tuple(captured_positions[0].shape), (3, 4))
        self.assertTrue(torch.equal(captured_positions[0], good_pos))

        with self.assertRaisesRegex(ValueError, "1D or \\[3, N\\] MRoPE"):
            worker._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=hidden,
                cache_loc=cache_loc,
                positions=torch.zeros((2, 4), dtype=torch.int64),
            )

        with self.assertRaisesRegex(ValueError, "positions length mismatch"):
            worker._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=hidden,
                cache_loc=cache_loc,
                positions=torch.zeros((3, 5), dtype=torch.int64),
            )


if __name__ == "__main__":
    unittest.main()
