import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import (
    VERIFY_DFLASH_GREEDY,
    VERIFY_FULL_LOGITS,
    VERIFY_VOCAB_SHARDS,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_utils.capture_mode import capture_logits_variant
from sglang.srt.speculative import dflash_verify_epilogue as ve
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_BLOCK = 3
_BUCKET = 4
_ACCEPT_LENS = (3, 2, 3, 1)


def _fake_accept(**kw):
    kw["num_accept_tokens_out"].copy_(torch.tensor(_ACCEPT_LENS, dtype=torch.int32))
    kw["new_seq_lens_out"].copy_(kw["prefix_lens"] + kw["num_accept_tokens_out"])


def _verify_batch():
    return SimpleNamespace(
        batch_size=_BUCKET,
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(
            fold_greedy_accept=True,
            draft_token=torch.zeros(_BUCKET * _BLOCK, dtype=torch.int64),
        ),
        seq_lens=torch.full((_BUCKET,), 10, dtype=torch.int64),
        input_ids=torch.zeros(_BUCKET * _BLOCK, dtype=torch.int64),
    )


class TestDFlashVerifyEpilogue(CustomTestCase):
    def setUp(self):
        self.epilogue = ve.DFlashVerifyEpilogue(
            max_bs=8, block_size=_BLOCK, device="cpu", logits_processor=None
        )
        patcher = patch.object(
            ve, "_compute_dflash_accept_bonus_triton_unchecked", _fake_accept
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_alternating_batches_select_the_tail_before_replay(self):
        class Worker:
            _selector_sample = None
            _can_skip_verify_logits = DFlashWorkerV2._can_skip_verify_logits
            _can_fold_greedy_accept = DFlashWorkerV2._can_fold_greedy_accept

        worker = Worker()
        worker._verify_epilogue = self.epilogue
        runner = SimpleNamespace(
            _dflash_epilogue=self.epilogue, _verify_logits_processor=None
        )
        batch = _verify_batch()
        facts = SimpleNamespace(all_greedy=True, edits_logits=False)
        batch.sampling_info = SimpleNamespace(
            facts=facts, sampling_mask_batch_indices=None
        )
        batch.return_logprob = False
        verify = SimpleNamespace(batch=batch)

        def select(layout=None, padded=False):
            batch.spec_info.fold_greedy_accept = worker._can_fold_greedy_accept(
                verify, layout
            )
            return DecodeCudaGraphRunner._resolve_logits_variant(
                runner, batch, padded=padded
            )

        self.assertEqual(select(), VERIFY_DFLASH_GREEDY)
        facts.all_greedy = False
        self.assertIsNone(select())
        runner._verify_logits_processor = SimpleNamespace(
            verify_uses_vocab_shards=lambda _: False
        )
        self.assertEqual(select(), VERIFY_FULL_LOGITS)
        self.assertEqual(select(padded=True), VERIFY_VOCAB_SHARDS)
        facts.all_greedy = True
        self.assertEqual(select(), VERIFY_FULL_LOGITS)
        runner._verify_logits_processor = None
        for obj, field, value in (
            (facts, "edits_logits", True),
            (batch, "return_logprob", True),
            (batch.sampling_info, "sampling_mask_batch_indices", [0]),
            (worker, "_selector_sample", object()),
            (worker, "_verify_epilogue", None),
            (batch, "forward_mode", ForwardMode.IDLE),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertIsNone(select())
        self.assertIsNone(select(layout=object()))
        self.assertEqual(select(padded=True), VERIFY_DFLASH_GREEDY)

    def test_kda_requires_opt_in_and_a_replayssm_kda_backend(self):
        from unittest.mock import Mock

        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        worker = SimpleNamespace(_need_mamba_verify_commit=True, block_size=_BLOCK)
        backend = Mock(spec=HybridLinearAttnBackend)
        pool = SimpleNamespace(replayssm_is_kda=True)
        backend.linear_attn_backend = SimpleNamespace(state_pool=pool)
        wrapper = Mock(spec=HybridAttnBackend)
        wrapper.target_verify_backend.return_value = backend
        enabled = DFlashWorkerV2._can_capture_kda_commit
        with envs.SGLANG_ENABLE_SPEC_POST_VERIFY_CUDA_GRAPH.override(False):
            self.assertFalse(enabled(worker, backend))
        with envs.SGLANG_ENABLE_SPEC_POST_VERIFY_CUDA_GRAPH.override(True):
            self.assertTrue(enabled(worker, backend))
            self.assertTrue(enabled(worker, wrapper))
            self.assertFalse(enabled(worker, object()))
            pool.replayssm_is_kda = False
            self.assertFalse(enabled(worker, wrapper))

    def test_kda_requires_stable_runner_and_slot_mapping(self):
        epilogue = ve.DFlashVerifyEpilogue(
            max_bs=8,
            block_size=_BLOCK,
            device="cpu",
            logits_processor=None,
            fold_kda=True,
        )
        model = SimpleNamespace(enable_elastic_ep=False, attn_backend=object())
        runner = SimpleNamespace(
            model_runner=model,
            attn_backend=model.attn_backend,
            require_mlp_tp_gather=False,
            enable_two_batch_overlap=False,
        )
        self.assertTrue(epilogue.supports_runner(runner))
        for obj, field, value in (
            (model, "enable_elastic_ep", True),
            (runner, "attn_backend", object()),
            (runner, "enable_two_batch_overlap", True),
            (runner, "require_mlp_tp_gather", True),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertFalse(epilogue.supports_runner(runner))

    def test_kda_rejects_padding_retries_and_stale_checkpoint_slots(self):
        batch = _verify_batch()
        for tracking in (False, True):
            epilogue = ve.DFlashVerifyEpilogue(
                max_bs=8,
                block_size=_BLOCK,
                device="cpu",
                logits_processor=None,
                fold_kda=True,
                track_interval=8 if tracking else None,
            )
            runner = SimpleNamespace(
                _dflash_epilogue=epilogue, _verify_logits_processor=None
            )
            ids = torch.arange(_BUCKET)

            def select(padded=False):
                return DecodeCudaGraphRunner._resolve_logits_variant(
                    runner, batch, padded=padded
                )

            batch.mamba_track_indices = ids if tracking else None
            self.assertIsNone(select())
            epilogue.captured_bs.add(_BUCKET)
            self.assertEqual(select(), VERIFY_DFLASH_GREEDY)
            self.assertIsNone(select(padded=True))
            with patch.object(
                batch.spec_info, "draft_token", batch.input_ids[:-_BLOCK]
            ):
                self.assertIsNone(select())
            with patch.object(ve, "has_replay_hooks", return_value=True):
                self.assertIsNone(select())
            with patch.object(batch.spec_info, "fold_greedy_accept", False):
                self.assertIsNone(select())
            batch.mamba_track_indices = ids[:-1]
            self.assertIsNone(select())
            batch.mamba_track_indices = None if tracking else ids
            self.assertIsNone(select())

    def test_ordinary_graphs_capture_no_accept_work(self):
        with patch.object(self.epilogue, "_record") as record:
            for variant in (None, VERIFY_FULL_LOGITS, VERIFY_VOCAB_SHARDS):
                with capture_logits_variant(variant):
                    self.epilogue.capture_hook(None, None, None, 0)
            record.assert_not_called()

    def test_only_locally_captured_bucket_can_serve(self):
        """A restored graph cannot borrow another bucket's capture status."""
        self.assertFalse(self.epilogue.captured(2))
        self.epilogue.captured_bs.add(_BUCKET)
        self.assertFalse(self.epilogue.captured(2))
        self.assertTrue(self.epilogue.captured(_BUCKET))

    def test_read_accept_survives_next_replay(self):
        out = LogitsProcessorOutput(next_token_logits=torch.zeros(_BUCKET * _BLOCK, 5))
        self.epilogue._record(out, _verify_batch())
        dsts = (
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int64),
            torch.empty(2, _BLOCK, dtype=torch.int64),
            torch.empty(2, dtype=torch.int64),
        )
        accept = self.epilogue.read_accept(2, dsts)
        self.epilogue.accept_lens.fill_(-7)
        self.epilogue.new_seq_lens.fill_(-7)
        self.assertEqual(accept.accept_lens.tolist(), [3, 2])
        self.assertEqual(accept.new_seq_lens.tolist(), [13, 12])


if __name__ == "__main__":
    unittest.main()
