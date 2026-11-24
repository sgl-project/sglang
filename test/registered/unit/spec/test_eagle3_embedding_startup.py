"""CPU unit tests for EAGLE-3 early embed_tokens sharing & provenance (#42510):
- Prefix-agnostic `_loaded_embed_tokens` provenance in `LlamaForCausalLMEagle3.load_weights`
- Early target `embed_tokens` sharing + `gc.collect()` strictly before `Scheduler.init_target_memory_pool()`
- Preservation of explicit on-disk and tied draft embeddings, `lm_head`, `d2t`/`t2d`,
  `hot_token_id`, TP partition attributes, LoRA unwrapping, and PP missing-layer safety.
"""

import contextlib
import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.utils.common import PPMissingLayer
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.models.llama_eagle3 import LlamaForCausalLMEagle3
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)
from torch import nn

maybe_stub_sgl_kernel()

from sglang.srt.layers.vocab_parallel_embedding import (  # noqa: E402
    VocabParallelEmbedding,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

VOCAB = 64
DRAFT_VOCAB = 16
HIDDEN = 8


class _FakeInner(nn.Module):
    def __init__(self, embed_mod: nn.Module):
        super().__init__()
        self.embed_tokens = embed_mod
        self.fc = nn.Linear(HIDDEN * 3, HIDDEN, bias=False)
        self.norm = nn.LayerNorm(HIDDEN)


class _FakeLoRAEmbedWrapper(BaseLayerWithLoRA):
    """Minimal real BaseLayerWithLoRA subclass exercising `unwrap_lora_layer`."""

    def __init__(self, base_layer: nn.Module):
        super().__init__(base_layer=base_layer, lora_backend=None)


class _FakeTargetModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = VOCAB,
        hidden_size: int = HIDDEN,
        dtype: torch.dtype = torch.float32,
        owns_embedding: bool = True,
        wrap_lora: bool = False,
        tp_size_override: int | None = None,
    ):
        super().__init__()
        if owns_embedding:
            embed = VocabParallelEmbedding(vocab_size, hidden_size, params_dtype=dtype)
            if tp_size_override is not None:
                embed.tp_size = tp_size_override
            if wrap_lora:
                embed = _FakeLoRAEmbedWrapper(embed)
        else:
            embed = PPMissingLayer()
        self.model = _FakeInner(embed)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            if owns_embedding:
                base = embed.base_layer if wrap_lora else embed
                base.weight.copy_(
                    torch.arange(base.weight.numel(), dtype=dtype).reshape_as(
                        base.weight
                    )
                )
            self.lm_head.weight.fill_(7.0)

    def get_embed_and_head(self):
        from sglang.srt.lora.layers import unwrap_lora_layer

        return (
            unwrap_lora_layer(self.model.embed_tokens).weight,
            unwrap_lora_layer(self.lm_head).weight,
        )


class _TestableEagle3Draft(LlamaForCausalLMEagle3):
    """Lightweight subclass exercising the real `LlamaForCausalLMEagle3.load_weights`,
    `set_embed`, and `set_embed_and_head` methods on CPU without full layer init."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB,
        draft_vocab_size: int | None = DRAFT_VOCAB,
        hidden_size: int = HIDDEN,
        dtype: torch.dtype = torch.float32,
        tie_word_embeddings: bool = False,
    ):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
            hidden_size=hidden_size,
            target_hidden_size=hidden_size,
            tie_word_embeddings=tie_word_embeddings,
        )
        embed = VocabParallelEmbedding(vocab_size, hidden_size, params_dtype=dtype)
        self.model = _FakeInner(embed)
        self.load_lm_head_from_target = False
        if tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            if draft_vocab_size is None:
                self.load_lm_head_from_target = True
                draft_vocab_size = vocab_size
            self.lm_head = nn.Linear(hidden_size, draft_vocab_size, bias=False)
        self.hot_token_id = None
        self._loaded_embed_tokens = None
        self._embed_aliased_from_target = False
        self.set_embed_calls = 0
        self.set_embed_and_head_calls = 0
        self.set_lm_head_from_target_calls = 0

    def set_embed(self, embed):
        self.set_embed_calls += 1
        super().set_embed(embed)

    def set_embed_and_head(self, embed, head):
        self.set_embed_and_head_calls += 1
        super().set_embed_and_head(embed, head)

    def set_lm_head_from_target(self, target_lm_head):
        self.set_lm_head_from_target_calls += 1


class TestEagle3EmbeddingStartup(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology("eagle3_embed", tp_size=1, pp_size=1))
        override = get_context().override_server_args(
            speculative_algorithm="EAGLE3",
            speculative_eagle_topk=1,
            speculative_num_steps=1,
            speculative_num_draft_tokens=2,
            max_running_requests=8,
        )
        override.install()
        self.addCleanup(override.restore)

    def test_load_weights_provenance_prefix_agnostic_and_omitted(self):
        """`load_weights` must detect omitted embeddings as False and BOTH
        `embed_tokens.weight` and `model.embed_tokens.weight` as True, while
        keeping `d2t`/`t2d` intact and preserving startup provenance across
        partial post-startup updates."""
        # 1. Omitted on disk (like EAGLE3_UltraChat)
        draft_omitted = _TestableEagle3Draft()
        self.assertIsNone(draft_omitted._loaded_embed_tokens)
        d2t = torch.arange(DRAFT_VOCAB, dtype=torch.int64)
        t2d = torch.zeros(VOCAB, dtype=torch.bool)
        draft_omitted.load_weights(
            [
                ("d2t", d2t),
                ("t2d", t2d),
                ("lm_head.weight", torch.ones(DRAFT_VOCAB, HIDDEN)),
            ]
        )
        self.assertIs(draft_omitted._loaded_embed_tokens, False)
        torch.testing.assert_close(
            draft_omitted.hot_token_id, d2t + torch.arange(DRAFT_VOCAB)
        )

        # 2. Explicit key WITHOUT `model.` prefix (`embed_tokens.weight`)
        for key in ("embed_tokens.weight", "model.embed_tokens.weight"):
            with self.subTest(embed_key=key):
                draft_explicit = _TestableEagle3Draft()
                custom_w = torch.full((VOCAB, HIDDEN), 42.0)
                draft_explicit.load_weights(
                    [
                        (key, custom_w),
                        ("d2t", d2t),
                        ("lm_head.weight", torch.ones(DRAFT_VOCAB, HIDDEN)),
                    ]
                )
                self.assertIs(draft_explicit._loaded_embed_tokens, True)
                torch.testing.assert_close(
                    draft_explicit.model.embed_tokens.weight.detach(), custom_w
                )
                # Partial post-startup update without embed_tokens must NOT flip True -> False
                draft_explicit.load_weights(
                    [("lm_head.weight", torch.full((DRAFT_VOCAB, HIDDEN), 3.0))]
                )
                self.assertIs(draft_explicit._loaded_embed_tokens, True)

    def test_early_share_runs_before_target_kv_pool_and_reclaims_old_tensor(self):
        """Drive real `EagleDraftWorker.__init__` -> `Scheduler.init_target_memory_pool()`
        -> `EagleDraftWorker.alloc_memory_pool()` ordering seam."""
        events: list[str] = []
        target_model = _FakeTargetModel(wrap_lora=True)
        target_embed_weight = target_model.get_embed_and_head()[0]
        target_snapshot = target_embed_weight.detach().clone()

        draft_model = _TestableEagle3Draft()
        old_embed_ref = weakref.ref(draft_model.model.embed_tokens.weight)
        old_embed_ptr = draft_model.model.embed_tokens.weight.data_ptr()
        orig_tp_size = draft_model.model.embed_tokens.tp_size
        orig_shard_indices = draft_model.model.embed_tokens.shard_indices
        orig_padded = draft_model.model.embed_tokens.num_embeddings_padded

        d2t = torch.zeros(DRAFT_VOCAB, dtype=torch.int64)

        def fake_draft_tp_worker(**_kwargs):
            events.append("draft_load_weights")
            draft_model.load_weights(
                [
                    ("d2t", d2t),
                    ("t2d", torch.ones(VOCAB, dtype=torch.bool)),
                    ("lm_head.weight", torch.ones(DRAFT_VOCAB, HIDDEN)),
                ]
            )
            draft_runner = SimpleNamespace(
                model=draft_model,
                model_config=SimpleNamespace(hf_config=SimpleNamespace()),
                token_to_kv_pool=None,
            )
            return SimpleNamespace(
                model_runner=draft_runner,
                alloc_memory_pool=lambda **_kw: events.append("draft_kv_alloc"),
            )

        target_worker = SimpleNamespace(
            random_seed=42,
            preloaded_weights_bytes=0,
            model_config=SimpleNamespace(vocab_size=VOCAB),
            model_runner=SimpleNamespace(
                model=target_model,
                model_config=SimpleNamespace(
                    context_len=128, model_path="dummy", revision=None
                ),
                load_config=SimpleNamespace(),
                spec_aux_config=SimpleNamespace(draft_model_config=SimpleNamespace()),
                memory_pool_config=None,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                account_preloaded_weights=lambda _b: None,
            ),
        )

        def fake_target_alloc_memory_pool(**_kwargs):
            events.append("target_profile_and_kv_alloc")
            # Strictly AT target KV pool profiling time:
            # 1. Draft embed already aliases target embed (data_ptr() & identity)
            self.assertIs(draft_model.model.embed_tokens.weight, target_embed_weight)
            self.assertEqual(
                draft_model.model.embed_tokens.weight.data_ptr(),
                target_embed_weight.data_ptr(),
            )
            self.assertNotEqual(
                draft_model.model.embed_tokens.weight.data_ptr(), old_embed_ptr
            )
            # 2. Old transient draft embed tensor was already reclaimed by gc.collect()
            self.assertIsNone(old_embed_ref())
            # 3. Target tensor is bitwise unchanged
            self.assertTrue(torch.equal(target_embed_weight.detach(), target_snapshot))
            target_worker.model_runner.memory_pool_config = object()
            target_worker.model_runner.req_to_token_pool = object()
            target_worker.model_runner.token_to_kv_pool_allocator = object()

        target_worker.alloc_memory_pool = fake_target_alloc_memory_pool

        real_gc_collect = gc.collect

        def tracked_gc():
            events.append("gc_collect")
            return real_gc_collect()

        def tracked_empty_cache():
            events.append("empty_cache")

        with (
            patch(
                "sglang.srt.speculative.eagle_worker_v2.model_draft_parallel_spec",
                return_value=None,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.resolve_draft_parallel_layout",
                return_value=SimpleNamespace(),
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.get_pp_stage_load_group",
                return_value=None,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.draft_tp_context",
                side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.draft_pp_context",
                side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.draft_model_scope",
                side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.TpModelWorker",
                side_effect=fake_draft_tp_worker,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.gc.collect",
                side_effect=tracked_gc,
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.current_platform.empty_cache",
                side_effect=tracked_empty_cache,
            ),
            patch(
                "sglang.srt.models.llama.current_platform.synchronize",
                side_effect=lambda: None,
            ),
        ):
            draft_worker = EagleDraftWorker(
                server_args=SimpleNamespace(),
                gpu_id=0,
                nccl_port=0,
                target_worker=target_worker,
            )

        self.assertTrue(draft_worker._embed_bound_early)
        self.assertEqual(draft_model.set_embed_calls, 1)

        # Drive real Scheduler.init_target_memory_pool() right after draft init
        sched = object.__new__(Scheduler)
        sched.tp_worker = target_worker
        sched.draft_worker = SimpleNamespace(
            preloaded_weights_bytes=0, draft_parallel_layout=None
        )
        sched.init_target_memory_pool()

        # Then drive draft alloc_memory_pool() -> init_token_map() + init_lm_head()
        draft_worker.alloc_memory_pool(
            memory_pool_config=target_worker.model_runner.memory_pool_config,
            req_to_token_pool=target_worker.model_runner.req_to_token_pool,
            token_to_kv_pool_allocator=target_worker.model_runner.token_to_kv_pool_allocator,
        )

        # Ordering: draft load -> set_embed -> gc_collect -> empty_cache -> target profile -> draft kv alloc
        gc_idx = events.index("gc_collect")
        target_kv_idx = events.index("target_profile_and_kv_alloc")
        post_gc_empty_cache_indices = [
            i for i, e in enumerate(events) if e == "empty_cache" and i > gc_idx
        ]
        self.assertLess(events.index("draft_load_weights"), gc_idx)
        self.assertTrue(
            post_gc_empty_cache_indices,
            f"Expected empty_cache strictly after gc.collect, got events={events}",
        )
        self.assertLess(post_gc_empty_cache_indices[0], target_kv_idx)
        self.assertLess(target_kv_idx, events.index("draft_kv_alloc"))

        # No redundant set_embed call in init_lm_head(), hot_token_id still initialized!
        self.assertEqual(draft_model.set_embed_calls, 1)
        self.assertIsNotNone(draft_worker.hot_token_id)
        torch.testing.assert_close(
            draft_worker.hot_token_id, torch.arange(DRAFT_VOCAB, dtype=torch.int64)
        )
        # VocabParallelEmbedding partition attributes stayed untouched
        self.assertEqual(draft_model.model.embed_tokens.tp_size, orig_tp_size)
        self.assertEqual(
            draft_model.model.embed_tokens.shard_indices, orig_shard_indices
        )
        self.assertEqual(
            draft_model.model.embed_tokens.num_embeddings_padded, orig_padded
        )

    def test_explicit_draft_embed_stays_private_and_preserves_head_and_hot_tokens(self):
        """An explicit on-disk draft embedding (with or without `model.` prefix)
        must NEVER be overwritten by early share OR late `init_lm_head`, while
        `load_lm_head_from_target` and `hot_token_id` still initialize properly."""
        for key in ("embed_tokens.weight", "model.embed_tokens.weight"):
            with self.subTest(embed_key=key):
                target_model = _FakeTargetModel()
                draft_model = _TestableEagle3Draft(draft_vocab_size=None)
                self.assertTrue(draft_model.load_lm_head_from_target)

                custom_embed = torch.full((VOCAB, HIDDEN), 99.0)
                d2t = torch.arange(VOCAB, dtype=torch.int64) * 0
                draft_model.load_weights([(key, custom_embed), ("d2t", d2t)])
                private_ptr = draft_model.model.embed_tokens.weight.data_ptr()

                dw = object.__new__(EagleDraftWorker)
                dw.speculative_algorithm = SpeculativeAlgorithm.EAGLE3
                dw.device = "cpu"
                dw.hot_token_id = None
                dw._embed_bound_early = False
                dw.target_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(
                        model=target_model,
                        model_config=SimpleNamespace(model_path="dummy", revision=None),
                        load_config=SimpleNamespace(),
                    )
                )
                dw.draft_runner = SimpleNamespace(model=draft_model)

                dw._maybe_share_embed_early()
                self.assertFalse(dw._embed_bound_early)
                self.assertEqual(
                    draft_model.model.embed_tokens.weight.data_ptr(), private_ptr
                )

                dw.init_lm_head()
                # Draft embed stayed completely private and unchanged
                self.assertEqual(
                    draft_model.model.embed_tokens.weight.data_ptr(), private_ptr
                )
                torch.testing.assert_close(
                    draft_model.model.embed_tokens.weight.detach(), custom_embed
                )
                # Target lm_head was STILL bound (load_lm_head_from_target=True)
                self.assertIs(draft_model.lm_head.weight, target_model.lm_head.weight)
                # hot_token_id was STILL populated
                self.assertIsNotNone(dw.hot_token_id)

    def test_tied_mismatched_and_pp_missing_skip_early_alias_safely(self):
        """Tied embeddings, TP/dtype/shape mismatches, and PP missing target
        embeddings must safely skip early aliasing."""
        # 1. Tied draft model
        target = _FakeTargetModel()
        tied_draft = _TestableEagle3Draft(tie_word_embeddings=True)
        tied_draft._loaded_embed_tokens = False
        dw = object.__new__(EagleDraftWorker)
        dw.speculative_algorithm = SpeculativeAlgorithm.EAGLE3
        dw._embed_bound_early = False
        dw.target_worker = SimpleNamespace(model_runner=SimpleNamespace(model=target))
        dw.draft_runner = SimpleNamespace(model=tied_draft)
        dw._maybe_share_embed_early()
        self.assertFalse(dw._embed_bound_early)

        # 2. PP non-first stage (target embed is PPMissingLayer)
        pp_target = _FakeTargetModel(owns_embedding=False)
        untied_draft = _TestableEagle3Draft()
        untied_draft._loaded_embed_tokens = False
        self.assertIsNone(
            EagleDraftWorker._resolve_compatible_target_embed(pp_target, untied_draft)
        )

        # 3. Mismatched TP size or dtype
        mismatch_tp_target = _FakeTargetModel(tp_size_override=2)
        self.assertIsNone(
            EagleDraftWorker._resolve_compatible_target_embed(
                mismatch_tp_target, untied_draft
            )
        )
        mismatch_dtype_target = _FakeTargetModel(dtype=torch.bfloat16)
        self.assertIsNone(
            EagleDraftWorker._resolve_compatible_target_embed(
                mismatch_dtype_target, untied_draft
            )
        )

    def test_tied_lm_head_only_and_sharded_state_stay_private_and_omitted_tied_resolves_late(
        self,
    ):
        """Regression for Blocker 2:
        - Tied lm_head.weight-only checkpoint loads into embed_tokens.weight, sets
          _loaded_embed_tokens=True, and stays private through init_lm_head().
        - SHARDED_STATE / unknown provenance (_loaded_embed_tokens=None on a
          provenance-tracking model) stays private through init_lm_head().
        - Tied checkpoint with both embed_tokens and lm_head omitted skips early
          bind and resolves via late init_lm_head() instead of staying uninit."""
        target_model = _FakeTargetModel()

        def make_dw(draft_model):
            dw = object.__new__(EagleDraftWorker)
            dw.speculative_algorithm = SpeculativeAlgorithm.EAGLE3
            dw.device = "cpu"
            dw.hot_token_id = None
            dw._embed_bound_early = False
            dw.target_worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    model=target_model,
                    model_config=SimpleNamespace(model_path="dummy", revision=None),
                    load_config=SimpleNamespace(),
                )
            )
            dw.draft_runner = SimpleNamespace(model=draft_model)
            return dw

        # 1. Tied lm_head.weight-only checkpoint
        tied_lm_head_only = _TestableEagle3Draft(tie_word_embeddings=True)
        custom_tied = torch.full((VOCAB, HIDDEN), 77.0)
        tied_lm_head_only.load_weights([("lm_head.weight", custom_tied)])
        self.assertTrue(tied_lm_head_only._loaded_embed_tokens)
        tied_ptr = tied_lm_head_only.model.embed_tokens.weight.data_ptr()
        torch.testing.assert_close(
            tied_lm_head_only.model.embed_tokens.weight.detach(), custom_tied
        )
        dw1 = make_dw(tied_lm_head_only)
        dw1._maybe_share_embed_early()
        dw1.init_lm_head()
        self.assertFalse(dw1._embed_bound_early)
        self.assertEqual(
            tied_lm_head_only.model.embed_tokens.weight.data_ptr(), tied_ptr
        )
        self.assertIs(
            tied_lm_head_only.lm_head.weight,
            tied_lm_head_only.model.embed_tokens.weight,
        )
        torch.testing.assert_close(
            tied_lm_head_only.lm_head.weight.detach(), custom_tied
        )

        # 2. SHARDED_STATE / unknown provenance (_loaded_embed_tokens stays None)
        sharded_draft = _TestableEagle3Draft(draft_vocab_size=DRAFT_VOCAB)
        sharded_vals = torch.full((VOCAB, HIDDEN), 55.0)
        sharded_draft.model.embed_tokens.weight.data.copy_(sharded_vals)
        self.assertIsNone(sharded_draft._loaded_embed_tokens)
        sharded_ptr = sharded_draft.model.embed_tokens.weight.data_ptr()
        dw2 = make_dw(sharded_draft)
        dw2._maybe_share_embed_early()
        dw2.init_lm_head()
        self.assertFalse(dw2._embed_bound_early)
        self.assertEqual(
            sharded_draft.model.embed_tokens.weight.data_ptr(), sharded_ptr
        )
        torch.testing.assert_close(
            sharded_draft.model.embed_tokens.weight.detach(), sharded_vals
        )

        # 3. Tied checkpoint omitting BOTH embed_tokens and lm_head -> skips early, binds late
        tied_omitted = _TestableEagle3Draft(tie_word_embeddings=True)
        tied_omitted.load_weights([])
        self.assertFalse(tied_omitted._loaded_embed_tokens)
        dw3 = make_dw(tied_omitted)
        dw3._maybe_share_embed_early()
        self.assertFalse(dw3._embed_bound_early)
        dw3.init_lm_head()
        self.assertIs(
            tied_omitted.model.embed_tokens.weight,
            target_model.model.embed_tokens.weight,
        )
        self.assertIs(
            tied_omitted.lm_head.weight,
            target_model.model.embed_tokens.weight,
        )

    def test_draft_only_load_weights_rejects_overwriting_aliased_embed(self):
        """Regression for Blocker 3: after aliasing draft embed_tokens to target,
        draft-only load_weights targeting embed_tokens must raise BEFORE copying
        so the target model parameter is never mutated."""
        target_model = _FakeTargetModel()
        orig_target = target_model.model.embed_tokens.weight.detach().clone()
        draft_model = _TestableEagle3Draft(draft_vocab_size=DRAFT_VOCAB)
        draft_model.load_weights([])

        dw = object.__new__(EagleDraftWorker)
        dw.speculative_algorithm = SpeculativeAlgorithm.EAGLE3
        dw._embed_bound_early = False
        dw.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=target_model)
        )
        dw.draft_runner = SimpleNamespace(model=draft_model)
        dw._maybe_share_embed_early()
        self.assertTrue(dw._embed_bound_early)
        self.assertTrue(draft_model._embed_aliased_from_target)

        poison = torch.full((VOCAB, HIDDEN), -999.0)
        for key in ("embed_tokens.weight", "model.embed_tokens.weight"):
            with self.subTest(update_key=key):
                with self.assertRaisesRegex(RuntimeError, "aliased to the target"):
                    draft_model.load_weights([(key, poison)])
                # Target embedding stayed 100% untouched!
                torch.testing.assert_close(
                    target_model.model.embed_tokens.weight.detach(), orig_target
                )


if __name__ == "__main__":
    unittest.main()
