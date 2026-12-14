"""CPU unit tests for sharing draft embed_tokens/lm_head before KV pool sizing."""

from __future__ import annotations

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _MockEmbedding(nn.Module):
    def __init__(self, vocab: int, hidden: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab, hidden, dtype=dtype))


class _MockTargetModel(nn.Module):
    def __init__(
        self, vocab: int = 128, hidden: int = 16, dtype: torch.dtype = torch.bfloat16
    ):
        super().__init__()
        self.model = SimpleNamespace(embed_tokens=_MockEmbedding(vocab, hidden, dtype))
        self.lm_head = _MockEmbedding(vocab, hidden, dtype)

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight


class _MockDraftModel(nn.Module):
    def __init__(
        self,
        embed_vocab: int = 128,
        head_vocab: int = 128,
        hidden: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        load_lm_head_from_target: bool = False,
        hot_token_id: torch.Tensor | None = None,
    ):
        super().__init__()
        self.model = SimpleNamespace(
            embed_tokens=_MockEmbedding(embed_vocab, hidden, dtype)
        )
        self.lm_head = (
            _MockEmbedding(head_vocab, hidden, dtype) if head_vocab > 0 else None
        )
        self.load_lm_head_from_target = load_lm_head_from_target
        self.hot_token_id = hot_token_id

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        self.model.embed_tokens.weight = embed
        if self.lm_head is not None:
            del self.lm_head.weight
            self.lm_head.weight = head

    def set_embed(self, embed):
        del self.model.embed_tokens.weight
        self.model.embed_tokens.weight = embed


def _make_worker(
    target_model: nn.Module,
    draft_model: nn.Module,
    algo: SpeculativeAlgorithm = SpeculativeAlgorithm.EAGLE,
) -> EagleDraftWorker:
    worker = EagleDraftWorker.__new__(EagleDraftWorker)
    worker.device = "cpu"
    worker.gpu_id = 0
    worker.speculative_algorithm = algo
    worker.target_embed_and_head_shared = False
    worker.hot_token_id = None
    worker.target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model=target_model,
            model_config=SimpleNamespace(model_path="", revision=None),
            load_config=None,
        )
    )
    worker.draft_runner = SimpleNamespace(model=draft_model)
    return worker


class TestEagleEarlyShareEmbed(CustomTestCase):
    def test_early_share_tp1_full_vocab_reclaims_tensors_and_calls_empty_cache(self):
        # TP=1: unsharded full vocabulary on a single rank
        target = _MockTargetModel(vocab=256, hidden=16)
        draft = _MockDraftModel(embed_vocab=256, head_vocab=256, hidden=16)
        old_embed_ref = weakref.ref(draft.model.embed_tokens.weight)
        old_head_ref = weakref.ref(draft.lm_head.weight)
        worker = _make_worker(target, draft, SpeculativeAlgorithm.from_string("NEXTN"))

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", side_effect=[0.85, 2.75]
            ),
            mock.patch.object(
                eagle_worker_v2.current_platform, "empty_cache"
            ) as mock_ec,
            mock.patch.object(eagle_worker_v2, "log_info_on_rank0"),
        ):
            worker._maybe_share_embed_before_pool_sizing()

        gc.collect()
        self.assertTrue(worker.target_embed_and_head_shared)
        self.assertIs(draft.model.embed_tokens.weight, target.model.embed_tokens.weight)
        self.assertIs(draft.lm_head.weight, target.lm_head.weight)
        self.assertIsNone(old_embed_ref(), "duplicate draft embed_tokens was not freed")
        self.assertIsNone(old_head_ref(), "duplicate draft lm_head was not freed")
        mock_ec.assert_called_once()

    def test_early_share_tp_sharded_is_idempotent(self):
        # TP>1: sharded vocabulary partition per rank (e.g., vocab/2 = 128)
        target = _MockTargetModel(vocab=128, hidden=16)
        draft = _MockDraftModel(embed_vocab=128, head_vocab=128, hidden=16)
        worker = _make_worker(target, draft, SpeculativeAlgorithm.from_string("NEXTN"))

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", side_effect=[0.85, 1.80]
            ),
            mock.patch.object(
                eagle_worker_v2.current_platform, "empty_cache"
            ) as mock_ec,
            mock.patch.object(eagle_worker_v2, "log_info_on_rank0"),
            mock.patch.object(
                worker, "init_lm_head", wraps=worker.init_lm_head
            ) as mock_init_lm_head,
        ):
            worker._maybe_share_embed_before_pool_sizing()
            # Simulate alloc_memory_pool() guard: must NOT re-share
            if not worker.target_embed_and_head_shared:
                worker._share_target_embed_and_head()

        self.assertTrue(worker.target_embed_and_head_shared)
        self.assertEqual(mock_init_lm_head.call_count, 1)
        mock_ec.assert_called_once()

    def test_vocab_and_dtype_mismatch_fallback_with_debug_log(self):
        # Vocab mismatch on lm_head: embed_tokens shared, lm_head preserved with debug log
        target = _MockTargetModel(vocab=128, hidden=16, dtype=torch.bfloat16)
        draft = _MockDraftModel(
            embed_vocab=128, head_vocab=32, hidden=16, dtype=torch.bfloat16
        )
        orig_head = draft.lm_head.weight
        worker = _make_worker(target, draft, SpeculativeAlgorithm.EAGLE)

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", return_value=1.0
            ),
            mock.patch.object(eagle_worker_v2.current_platform, "empty_cache"),
            self.assertLogs(eagle_worker_v2.logger, level="DEBUG") as cm,
        ):
            worker._maybe_share_embed_before_pool_sizing()

        self.assertIs(draft.model.embed_tokens.weight, target.model.embed_tokens.weight)
        self.assertIs(draft.lm_head.weight, orig_head)
        self.assertTrue(
            any("Skipping" in msg for msg in cm.output),
            f"Expected debug fallback log, got: {cm.output}",
        )

        # Dtype mismatch on both embed and head: neither overwritten
        draft_fp16 = _MockDraftModel(
            embed_vocab=128, head_vocab=128, hidden=16, dtype=torch.float16
        )
        orig_e, orig_h = draft_fp16.model.embed_tokens.weight, draft_fp16.lm_head.weight
        worker_fp16 = _make_worker(target, draft_fp16, SpeculativeAlgorithm.EAGLE)

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", return_value=1.0
            ),
            mock.patch.object(eagle_worker_v2.current_platform, "empty_cache"),
            self.assertLogs(eagle_worker_v2.logger, level="DEBUG") as cm2,
        ):
            worker_fp16._maybe_share_embed_before_pool_sizing()

        self.assertIs(draft_fp16.model.embed_tokens.weight, orig_e)
        self.assertIs(draft_fp16.lm_head.weight, orig_h)
        self.assertTrue(any("Skipping" in msg for msg in cm2.output))

    def test_none_tensors_and_missing_hooks_skip_safely_with_debug_log(self):
        target = _MockTargetModel(vocab=128, hidden=16)
        draft = _MockDraftModel(embed_vocab=128, head_vocab=128, hidden=16)
        orig_embed = draft.model.embed_tokens.weight
        orig_head = draft.lm_head.weight
        worker = _make_worker(target, draft, SpeculativeAlgorithm.from_string("NEXTN"))

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                worker, "_resolve_shared_embed_and_head", return_value=(None, None)
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", return_value=1.0
            ),
            mock.patch.object(eagle_worker_v2.current_platform, "empty_cache"),
            self.assertLogs(eagle_worker_v2.logger, level="DEBUG") as cm,
        ):
            worker._maybe_share_embed_before_pool_sizing()

        self.assertIs(draft.model.embed_tokens.weight, orig_embed)
        self.assertIs(draft.lm_head.weight, orig_head)
        self.assertTrue(any("Skipping" in msg for msg in cm.output))

        # Draft without set_embed_and_head / set_embed
        bare_draft = nn.Module()
        worker2 = _make_worker(
            target, bare_draft, SpeculativeAlgorithm.from_string("NEXTN")
        )
        with self.assertLogs(eagle_worker_v2.logger, level="DEBUG") as cm2:
            self.assertFalse(worker2._can_share_embed_before_pool_sizing())
            worker2._maybe_share_embed_before_pool_sizing()
        self.assertFalse(worker2.target_embed_and_head_shared)
        self.assertTrue(any("Skipping early" in msg for msg in cm2.output))

    def test_eagle3_compressed_head_only_shares_embed(self):
        target = _MockTargetModel(vocab=128, hidden=16)
        draft = _MockDraftModel(
            embed_vocab=128,
            head_vocab=32,
            hidden=16,
            load_lm_head_from_target=False,
            hot_token_id=torch.arange(32),
        )
        orig_head = draft.lm_head.weight
        worker = _make_worker(target, draft, SpeculativeAlgorithm.EAGLE3)

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", return_value=1.0
            ),
            mock.patch.object(eagle_worker_v2.current_platform, "empty_cache"),
        ):
            worker._maybe_share_embed_before_pool_sizing()

        self.assertIs(draft.model.embed_tokens.weight, target.model.embed_tokens.weight)
        self.assertIs(draft.lm_head.weight, orig_head)
        self.assertIsNotNone(worker.hot_token_id)

    def test_embed_replication_on_and_off_both_share_once(self):
        for embed_rep in (False, True):
            with self.subTest(embed_replication=embed_rep):
                target = _MockTargetModel(vocab=128, hidden=16)
                draft = _MockDraftModel(embed_vocab=128, head_vocab=128, hidden=16)
                worker = _make_worker(
                    target, draft, SpeculativeAlgorithm.from_string("NEXTN")
                )
                with (
                    mock.patch.object(
                        eagle_worker_v2.envs.SGLANG_ENABLE_EMBED_REPLICATION,
                        "get",
                        return_value=embed_rep,
                    ),
                    mock.patch.object(
                        eagle_worker_v2,
                        "get_spec",
                        return_value=SimpleNamespace(speculative_token_map=None),
                    ),
                    mock.patch.object(
                        eagle_worker_v2,
                        "get_available_gpu_memory",
                        side_effect=[0.85, 1.80],
                    ),
                    mock.patch.object(
                        eagle_worker_v2.current_platform, "empty_cache"
                    ) as mock_ec,
                    mock.patch.object(eagle_worker_v2, "log_info_on_rank0"),
                ):
                    worker._maybe_share_embed_before_pool_sizing()
                    if not worker.target_embed_and_head_shared:
                        worker._share_target_embed_and_head()

                self.assertTrue(worker.target_embed_and_head_shared)
                self.assertIs(
                    draft.model.embed_tokens.weight, target.model.embed_tokens.weight
                )
                self.assertIs(draft.lm_head.weight, target.lm_head.weight)
                mock_ec.assert_called_once()


if __name__ == "__main__":
    unittest.main()
