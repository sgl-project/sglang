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


class _MockNemotronHMTPDraftModel(nn.Module):
    """Simulates NemotronHForCausalLMMTP with _owns_lm_head=True and no set_embed."""

    def __init__(self, vocab: int = 128, hidden: int = 16):
        super().__init__()
        self._owns_lm_head = True
        self.model = SimpleNamespace(
            embed_tokens=_MockEmbedding(vocab, hidden, torch.bfloat16)
        )
        # Packed quantized head (e.g. NVFP4): different dtype and shape from BF16 target
        packed_head = nn.Module()
        packed_head.weight = nn.Parameter(
            torch.zeros(vocab, hidden // 2, dtype=torch.uint8), requires_grad=False
        )
        self.lm_head = packed_head
        self.set_embed_and_head_calls = 0
        self.set_lm_head_from_target_calls = 0

    def set_embed_and_head(self, embed, head):
        self.set_embed_and_head_calls += 1
        if self._owns_lm_head:
            del self.model.embed_tokens.weight
            self.model.embed_tokens.weight = embed
            return
        del self.model.embed_tokens.weight
        self.model.embed_tokens.weight = embed
        del self.lm_head.weight
        self.lm_head.weight = head

    def set_lm_head_from_target(self, target_lm_head):
        self.set_lm_head_from_target_calls += 1
        if self._owns_lm_head:
            return
        self.lm_head = target_lm_head


class _MockPPHeadOnlyDraftModel(nn.Module):
    """Simulates Qwen3_5ForCausalLMMTP under PP last-stage head-only sharing."""

    def __init__(self, vocab: int = 128, hidden: int = 16):
        super().__init__()
        self.model = SimpleNamespace(
            embed_tokens=_MockEmbedding(vocab, hidden, torch.bfloat16)
        )
        self.lm_head = _MockEmbedding(vocab, hidden, torch.bfloat16)
        self.set_embed_and_head_calls = 0
        self.set_lm_head_from_target_calls = 0

    def set_embed_and_head(self, embed, head):
        self.set_embed_and_head_calls += 1
        if embed is not None:
            del self.model.embed_tokens.weight
            self.model.embed_tokens.weight = embed
        if head is not None:
            del self.lm_head.weight
            self.lm_head.weight = head

    def set_lm_head_from_target(self, target_lm_head):
        self.set_lm_head_from_target_calls += 1
        self.lm_head = target_lm_head


class _MockShortcutMTPDraftModel(nn.Module):
    """Simulates NemotronShortcutForCausalLMMTP with lm_head=None adopted from target."""

    def __init__(self, vocab: int = 128, hidden: int = 16):
        super().__init__()
        self.embed_tokens = _MockEmbedding(vocab, hidden, torch.bfloat16)
        self.lm_head = None
        self.set_embed_and_head_calls = 0
        self.set_lm_head_from_target_calls = 0

    def set_embed_and_head(self, embed, head):
        self.set_embed_and_head_calls += 1
        del self.embed_tokens.weight
        self.embed_tokens.weight = embed

    def set_lm_head_from_target(self, target_lm_head):
        self.set_lm_head_from_target_calls += 1
        self.lm_head = target_lm_head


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

        self.assertFalse(worker_fp16.target_embed_and_head_shared)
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

        self.assertFalse(worker.target_embed_and_head_shared)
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

    def test_hot_token_id_binds_sliced_lm_head_and_is_idempotent(self):
        target = _MockTargetModel(vocab=128, hidden=16)
        draft = _MockDraftModel(embed_vocab=128, head_vocab=128, hidden=16)
        hot_ids = torch.tensor([1, 5, 9, 13], dtype=torch.long)
        worker = _make_worker(target, draft, SpeculativeAlgorithm.EAGLE)

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map="mock_map.pt"),
            ),
            mock.patch.object(
                eagle_worker_v2, "load_token_map", return_value=hot_ids.clone()
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", side_effect=[0.85, 1.80]
            ),
            mock.patch.object(
                eagle_worker_v2.current_platform, "empty_cache"
            ) as mock_ec,
            mock.patch.object(eagle_worker_v2, "log_info_on_rank0"),
        ):
            worker._maybe_share_embed_before_pool_sizing()
            # Simulate alloc_memory_pool() guard: must NOT re-share or overwrite sliced head
            if not worker.target_embed_and_head_shared:
                worker._share_target_embed_and_head()

        self.assertTrue(worker.target_embed_and_head_shared)
        self.assertIs(draft.model.embed_tokens.weight, target.model.embed_tokens.weight)
        self.assertEqual(draft.lm_head.weight.shape, (4, 16))
        self.assertTrue(
            torch.equal(draft.lm_head.weight.data, target.lm_head.weight.data[hot_ids])
        )
        mock_ec.assert_called_once()

    def test_hot_token_id_fails_early_when_sliced_head_cannot_be_bound(self):
        hot_ids = torch.tensor([0, 2, 4], dtype=torch.long)
        target = _MockTargetModel(vocab=128, hidden=16, dtype=torch.bfloat16)

        # Case 1: incompatible embed dtype
        draft_bad_dtype = _MockDraftModel(
            embed_vocab=128, head_vocab=128, hidden=16, dtype=torch.float16
        )
        worker1 = _make_worker(target, draft_bad_dtype, SpeculativeAlgorithm.EAGLE)
        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map="mock_map.pt"),
            ),
            mock.patch.object(
                eagle_worker_v2, "load_token_map", return_value=hot_ids.clone()
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", return_value=1.0
            ),
            mock.patch.object(eagle_worker_v2.current_platform, "empty_cache"),
        ):
            with self.assertRaisesRegex(ValueError, "hot_token_id"):
                worker1._maybe_share_embed_before_pool_sizing()

        # Case 2: target head is None
        draft_ok = _MockDraftModel(embed_vocab=128, head_vocab=128, hidden=16)
        worker2 = _make_worker(target, draft_ok, SpeculativeAlgorithm.EAGLE)
        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map="mock_map.pt"),
            ),
            mock.patch.object(
                eagle_worker_v2, "load_token_map", return_value=hot_ids.clone()
            ),
            mock.patch.object(
                worker2,
                "_resolve_shared_embed_and_head",
                return_value=(target.model.embed_tokens.weight, None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", return_value=1.0
            ),
            mock.patch.object(eagle_worker_v2.current_platform, "empty_cache"),
        ):
            with self.assertRaisesRegex(ValueError, "hot_token_id"):
                worker2._maybe_share_embed_before_pool_sizing()

        # Case 3: draft model lacks set_embed_and_head hook (fails in alloc_memory_pool fallback)
        bare_draft = nn.Module()
        worker3 = _make_worker(target, bare_draft, SpeculativeAlgorithm.EAGLE)
        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map="mock_map.pt"),
            ),
            mock.patch.object(
                eagle_worker_v2, "load_token_map", return_value=hot_ids.clone()
            ),
            mock.patch.object(eagle_worker_v2.current_platform, "empty_cache"),
        ):
            worker3._maybe_share_embed_before_pool_sizing()
            self.assertFalse(worker3.target_embed_and_head_shared)
            with self.assertRaisesRegex(ValueError, "hot_token_id"):
                worker3._share_target_embed_and_head()

    def test_draft_owning_quantized_lm_head_without_set_embed_shares_embed_only(self):
        # Simulates NemotronHForCausalLMMTP (_owns_lm_head=True, no set_embed):
        # BF16 target embed is compatible, but packed quantized draft lm_head differs
        # in dtype & shape. set_embed_and_head must still be called so the model binds
        # embed while keeping its own lm_head, and maybe_share_target_lm_head is skipped.
        target = _MockTargetModel(vocab=128, hidden=16, dtype=torch.bfloat16)
        draft = _MockNemotronHMTPDraftModel(vocab=128, hidden=16)
        old_embed_ref = weakref.ref(draft.model.embed_tokens.weight)
        orig_head_module = draft.lm_head
        orig_head_weight = draft.lm_head.weight
        worker = _make_worker(target, draft, SpeculativeAlgorithm.from_string("NEXTN"))

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", side_effect=[0.85, 1.35]
            ),
            mock.patch.object(
                eagle_worker_v2.current_platform, "empty_cache"
            ) as mock_ec,
            mock.patch.object(eagle_worker_v2, "log_info_on_rank0"),
            self.assertLogs(eagle_worker_v2.logger, level="DEBUG") as cm,
        ):
            worker._maybe_share_embed_before_pool_sizing()
            # Simulate alloc_memory_pool() guard: must remain idempotent
            if not worker.target_embed_and_head_shared:
                worker._share_target_embed_and_head()

        gc.collect()
        self.assertTrue(worker.target_embed_and_head_shared)
        self.assertEqual(draft.set_embed_and_head_calls, 1)
        self.assertEqual(draft.set_lm_head_from_target_calls, 0)
        self.assertIs(draft.model.embed_tokens.weight, target.model.embed_tokens.weight)
        self.assertIsNone(old_embed_ref(), "duplicate draft embed_tokens was not freed")
        self.assertIs(draft.lm_head, orig_head_module)
        self.assertIs(draft.lm_head.weight, orig_head_weight)
        mock_ec.assert_called_once()
        self.assertTrue(any("delegating to" in msg for msg in cm.output))

    def test_pp_last_rank_head_only_sharing_when_embed_is_none(self):
        # Under PP last-stage head-only sharing (e.g. Qwen3_5ForCausalLMMTP),
        # embed can be None while head is compatible; lm_head must still be shared.
        target = _MockTargetModel(vocab=128, hidden=16, dtype=torch.bfloat16)
        draft = _MockPPHeadOnlyDraftModel(vocab=128, hidden=16)
        orig_embed = draft.model.embed_tokens.weight
        worker = _make_worker(target, draft, SpeculativeAlgorithm.from_string("NEXTN"))

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                worker,
                "_resolve_shared_embed_and_head",
                return_value=(None, target.lm_head.weight),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", side_effect=[0.85, 1.35]
            ),
            mock.patch.object(
                eagle_worker_v2.current_platform, "empty_cache"
            ) as mock_ec,
            mock.patch.object(eagle_worker_v2, "log_info_on_rank0"),
        ):
            worker._maybe_share_embed_before_pool_sizing()

        self.assertTrue(worker.target_embed_and_head_shared)
        self.assertEqual(draft.set_embed_and_head_calls, 1)
        self.assertEqual(draft.set_lm_head_from_target_calls, 1)
        self.assertIs(draft.model.embed_tokens.weight, orig_embed)
        self.assertIs(draft.lm_head, target.lm_head)
        mock_ec.assert_called_once()

    def test_draft_without_lm_head_adopts_target_lm_head_when_head_tensor_is_none(self):
        # Simulates NemotronShortcutForCausalLMMTP (lm_head=None, embed at self.embed_tokens)
        # when target returns (embed, None) and shares its quantized lm_head module via
        # set_lm_head_from_target().
        target = _MockTargetModel(vocab=128, hidden=16, dtype=torch.bfloat16)
        draft = _MockShortcutMTPDraftModel(vocab=128, hidden=16)
        worker = _make_worker(target, draft, SpeculativeAlgorithm.from_string("NEXTN"))

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                worker,
                "_resolve_shared_embed_and_head",
                return_value=(target.model.embed_tokens.weight, None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", side_effect=[0.85, 1.35]
            ),
            mock.patch.object(
                eagle_worker_v2.current_platform, "empty_cache"
            ) as mock_ec,
            mock.patch.object(eagle_worker_v2, "log_info_on_rank0"),
        ):
            worker._maybe_share_embed_before_pool_sizing()

        self.assertTrue(worker.target_embed_and_head_shared)
        self.assertEqual(draft.set_embed_and_head_calls, 1)
        self.assertEqual(draft.set_lm_head_from_target_calls, 1)
        self.assertIs(draft.embed_tokens.weight, target.model.embed_tokens.weight)
        self.assertIs(draft.lm_head, target.lm_head)
        mock_ec.assert_called_once()

    def test_incompatible_embed_not_bound_even_when_draft_has_no_lm_head(self):
        # Draft has no lm_head (draft_head_w=None -> head_ok=True), but embed dtype
        # is incompatible (embed is not None and embed_ok=False): must NOT call
        # set_embed_and_head with an incompatible embed tensor.
        target = _MockTargetModel(vocab=128, hidden=16, dtype=torch.bfloat16)
        draft = _MockDraftModel(
            embed_vocab=128, head_vocab=0, hidden=16, dtype=torch.float16
        )
        orig_embed = draft.model.embed_tokens.weight
        worker = _make_worker(target, draft, SpeculativeAlgorithm.from_string("NEXTN"))

        with (
            mock.patch.object(
                eagle_worker_v2,
                "get_spec",
                return_value=SimpleNamespace(speculative_token_map=None),
            ),
            mock.patch.object(
                eagle_worker_v2, "get_available_gpu_memory", return_value=1.0
            ),
            mock.patch.object(
                eagle_worker_v2.current_platform, "empty_cache"
            ) as mock_ec,
            mock.patch.object(
                draft, "set_embed_and_head", wraps=draft.set_embed_and_head
            ) as mock_set_both,
            self.assertLogs(eagle_worker_v2.logger, level="DEBUG") as cm,
        ):
            worker._maybe_share_embed_before_pool_sizing()

        self.assertFalse(worker.target_embed_and_head_shared)
        mock_set_both.assert_not_called()
        mock_ec.assert_not_called()
        self.assertIs(draft.model.embed_tokens.weight, orig_embed)
        self.assertTrue(any("Skipping" in msg for msg in cm.output))


if __name__ == "__main__":
    unittest.main()
