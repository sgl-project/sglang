"""DFlash V2 platform hooks: portable defaults, ROCm worker selection and the
ROCm worker's fallbacks to the portable path."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.gpu.speculative.dflash_worker_v2_rocm import (
    DFlashWorkerV2ROCm,
)
from sglang.srt.speculative import spec_info
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_TAIL_KW = dict(
    target_hidden=torch.zeros(8, 4),
    cache_loc=torch.zeros(8, dtype=torch.int64),
    cache_loc_2d=torch.zeros(1, 8, dtype=torch.int64),
    positions=torch.zeros(8, dtype=torch.int64),
    commit_lens=torch.ones(1, dtype=torch.int32),
    bs=1,
)


def _worker(cls, **attrs):
    worker = object.__new__(cls)
    worker.__dict__.update(attrs)
    return worker


def _mamba_kw():
    return dict(
        batch=SimpleNamespace(mamba_track_indices=None),
        commit_lens=torch.tensor([1, 3, 8], dtype=torch.int32),
        seq_lens_pre_verify=torch.tensor([10, 20, 30]),
        seq_lens_post_verify=torch.tensor([11, 23, 38]),
    )


class TestDFlashWorkerPlatformHooks(CustomTestCase):
    def test_create_worker_selects_rocm_worker_on_hip(self):
        for hip, expected in ((True, DFlashWorkerV2ROCm), (False, DFlashWorkerV2)):
            with (
                self.subTest(hip=hip),
                mock.patch("sglang.srt.utils.is_hip", return_value=hip),
                mock.patch.object(spec_info, "resolving_view", lambda args: args),
            ):
                worker_cls = spec_info.SpeculativeAlgorithm.DFLASH.create_worker(
                    SimpleNamespace()
                )
                self.assertIs(worker_cls, expected)

    def test_portable_defaults(self):
        worker = _worker(DFlashWorkerV2)
        self.assertFalse(DFlashWorkerV2._packed_draft_argmax)
        self.assertFalse(DFlashWorkerV2._publish_before_mamba_commit)
        logits = torch.randn(6, 33)
        self.assertTrue(
            torch.equal(worker._verify_argmax(logits), torch.argmax(logits, dim=-1))
        )
        self.assertFalse(worker._kv_fuse_store(None, None, None, None, None, None))
        self.assertFalse(worker._replay_tail_graph(**_TAIL_KW))
        steps, track = worker._mamba_commit_steps(**_mamba_kw())
        self.assertTrue(torch.equal(steps, torch.tensor([0, 2, 7])))
        self.assertEqual(steps.dtype, torch.int64)
        self.assertIsNone(track)

    def test_rocm_worker_falls_back_off_device(self):
        attrs = dict(
            device=torch.device("cpu"),
            draft_window_size=8,
            page_size=1,
            _draft_compact_page_size=1,
            _use_triton_compact_rebuild=True,
            _tail_graph_on=False,
        )
        rocm = _worker(DFlashWorkerV2ROCm, **attrs)
        portable = _worker(DFlashWorkerV2, **attrs)
        self.assertTrue(DFlashWorkerV2ROCm._packed_draft_argmax)
        self.assertTrue(DFlashWorkerV2ROCm._publish_before_mamba_commit)

        logits = torch.randn(6, 33)
        self.assertTrue(
            torch.equal(rocm._verify_argmax(logits), portable._verify_argmax(logits))
        )
        for got, ref in zip(
            rocm._mamba_commit_steps(**_mamba_kw()),
            portable._mamba_commit_steps(**_mamba_kw()),
        ):
            self.assertTrue(got is ref is None or torch.equal(got, ref))
        prefix_lens = torch.tensor([3, 8, 20], dtype=torch.int32)
        got, got_suffix = rocm._compact_draft_prefix_lens(prefix_lens)
        ref, ref_suffix = portable._compact_draft_prefix_lens(prefix_lens)
        self.assertTrue(torch.equal(got, ref))
        self.assertIsNone(got_suffix)
        self.assertIsNone(ref_suffix)
        # Disabled tail graph: the caller runs the eager append.
        self.assertFalse(rocm._replay_tail_graph(**_TAIL_KW))

    def test_tail_graph_capture_schedule_decision(self):
        cases = (
            # (use_compact_draft_cache, lilicorr, attn_dp_enabled) -> (on, eager)
            (False, None, False, True, True),
            (True, None, False, True, False),
            (False, object(), False, False, False),
            (False, None, True, False, False),
            (True, None, True, False, False),
        )
        for compact, lilicorr, dp_on, expect_on, expect_eager in cases:
            with (
                self.subTest(compact=compact, lilicorr=lilicorr is not None, dp=dp_on),
                mock.patch(
                    "sglang.srt.hardware_backend.gpu.speculative.dflash_worker_v2_rocm.get_parallel",
                    return_value=SimpleNamespace(attn_dp_enabled=dp_on),
                ),
            ):
                rocm = _worker(
                    DFlashWorkerV2ROCm,
                    use_compact_draft_cache=compact,
                    lilicorr=lilicorr,
                )
                rocm._init_tail_graph_state()
                self.assertEqual(rocm._tail_graph_on, expect_on)
                self.assertEqual(rocm._tail_graph_eager_capture, expect_eager)

    def test_tail_graph_eager_bucket_sizes(self):
        rocm = _worker(DFlashWorkerV2ROCm, block_size=8)
        self.assertEqual(
            rocm._tail_graph_eager_bucket_sizes([0, -1, 1, 4, 4, 8, 64, 128], 128),
            [1, 4, 8],
        )
        self.assertEqual(
            rocm._tail_graph_eager_bucket_sizes([1, 2, 64, 96], 512),
            [1, 2, 64],
        )
        self.assertEqual(rocm._tail_graph_eager_bucket_sizes([], 512), [])
        self.assertEqual(rocm._tail_graph_eager_bucket_sizes([1, 2], 0), [])

    def test_tail_graph_eager_mode_never_captures_lazily_mid_serve(self):
        rocm = _worker(
            DFlashWorkerV2ROCm,
            _tail_graph_on=True,
            _tail_graph_eager_capture=True,
            _tail_graph_states={},
            _tail_graph_captured_bs={},
            _tail_graph_replays=0,
            _tail_graph_pool=None,
            _tail_graph_commit_buf=torch.zeros((64,), dtype=torch.int32),
        )
        # Pretend target_hidden is on CUDA so we reach the capture-schedule gate.
        fake_hidden = mock.MagicMock(spec=torch.Tensor)
        fake_hidden.dim.return_value = 2
        fake_hidden.is_cuda = True
        fake_hidden.data_ptr.return_value = 0x1000
        fake_hidden.shape = (8, 4)
        fake_hidden.stride.return_value = (4, 1)
        fake_hidden.dtype = torch.bfloat16
        fake_hidden.device = torch.device("cpu")

        kw = dict(
            target_hidden=fake_hidden,
            cache_loc=_TAIL_KW["cache_loc"],
            cache_loc_2d=_TAIL_KW["cache_loc_2d"],
            positions=_TAIL_KW["positions"],
            commit_lens=torch.tensor([3], dtype=torch.int32),
            bs=1,
        )
        # Uncaptured signature must never trigger lazy capture even after >3 calls.
        with mock.patch("torch.cuda.CUDAGraph") as graph_cls:
            for _ in range(5):
                self.assertFalse(rocm._replay_tail_graph(**kw))
            graph_cls.assert_not_called()
        self.assertEqual(rocm._tail_graph_states, {})

        # Pre-captured signature replays directly and stages commit_lens.
        sig = DFlashWorkerV2ROCm._tail_graph_sig(
            kw["target_hidden"], kw["cache_loc"], kw["cache_loc_2d"], kw["positions"]
        )
        fake_graph = mock.MagicMock()
        rocm._tail_graph_states[sig] = {"warm": 0, "graph": fake_graph}
        self.assertTrue(rocm._replay_tail_graph(**kw))
        fake_graph.replay.assert_called_once_with()
        self.assertEqual(int(rocm._tail_graph_commit_buf[0].item()), 3)

        # Compact-window worker skips eager startup capture.
        lazy_rocm = _worker(DFlashWorkerV2ROCm, _tail_graph_eager_capture=False)
        lazy_rocm._capture_tail_graphs()

    def test_tail_graph_captured_bs_with_moved_inputs_fails_loudly(self):
        rocm = _worker(
            DFlashWorkerV2ROCm,
            _tail_graph_on=True,
            _tail_graph_eager_capture=True,
            _tail_graph_states={},
            _tail_graph_captured_bs={1: ("startup-signature",)},
            _tail_graph_replays=0,
            _tail_graph_pool=None,
            _tail_graph_commit_buf=torch.zeros((64,), dtype=torch.int32),
        )
        fake_hidden = mock.MagicMock(spec=torch.Tensor)
        fake_hidden.dim.return_value = 2
        fake_hidden.is_cuda = True
        fake_hidden.data_ptr.return_value = 0x2000
        fake_hidden.shape = (8, 4)
        fake_hidden.stride.return_value = (4, 1)
        fake_hidden.dtype = torch.bfloat16
        with self.assertRaisesRegex(RuntimeError, "captured at startup"):
            rocm._replay_tail_graph(
                target_hidden=fake_hidden,
                cache_loc=_TAIL_KW["cache_loc"],
                cache_loc_2d=_TAIL_KW["cache_loc_2d"],
                positions=_TAIL_KW["positions"],
                commit_lens=torch.tensor([3], dtype=torch.int32),
                bs=1,
            )

    def test_tail_graphs_off_without_decode_graphs(self):
        rocm = _worker(
            DFlashWorkerV2ROCm,
            _tail_graph_on=True,
            _tail_graph_eager_capture=True,
        )
        with mock.patch.object(DFlashWorkerV2ROCm, "_capture_tail_graphs") as cap:
            rocm._setup_tail_graphs(False)
        cap.assert_not_called()
        self.assertFalse(rocm._tail_graph_on)
        self.assertFalse(rocm._tail_graph_eager_capture)


if __name__ == "__main__":
    unittest.main()
