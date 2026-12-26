"""CPU unit tests for Gemma-4 vocab-parallel tied embedding and its callers."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import Gemma4AssistantConfig, Gemma4Config, Gemma4TextConfig

from sglang.srt.layers import logits_processor as logits_processor_mod
from sglang.srt.layers import vocab_parallel_embedding
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.lora.layers import (
    ParallelLMHeadWithLoRA,
    VocabParallelEmbeddingWithLoRA,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import gemma4_causal, gemma4_mm
from sglang.srt.models.gemma3_causal import Gemma3TextScaledWordEmbedding
from sglang.srt.models.gemma4_causal import (
    Gemma4ForCausalLM,
    Gemma4TextScaledWordEmbedding,
    _should_use_vocab_parallel_embedding,
    make_gemma4_embedding,
)
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration
from sglang.srt.models.gemma4_mtp import Gemma4AssistantForCausalLM
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.frozen_kv_mtp_worker_v2 import (
    _resolve_frozen_kv_target_embed_fn,
)
from sglang.srt.speculative.lilicorr_utils import target_input_embeddings
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _text_config(*, vocab_size=512, hidden_size=32, tie=True, ple_dim=0, softcap=30.0):
    return Gemma4TextConfig(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=hidden_size // 4,
        global_head_dim=hidden_size // 4,
        vocab_size=vocab_size,
        vocab_size_per_layer_input=vocab_size if ple_dim else 0,
        hidden_size_per_layer_input=ple_dim,
        max_position_embeddings=32,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        tie_word_embeddings=tie,
        final_logit_softcapping=softcap,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def _tp_override(
    tp_size: int,
    tp_rank: int,
    *,
    attn_dp_enabled: bool = False,
    enable_dp_lm_head: bool = False,
):
    fake_group = SimpleNamespace(
        rank_in_group=tp_rank, world_size=tp_size, cpu_group=None
    )
    return parallel_scope(
        tp_size=tp_size,
        tp_rank=tp_rank,
        tp_group=fake_group,
        attn_tp_size=tp_size,
        attn_tp_rank=tp_rank,
        attn_tp_group=fake_group,
        attn_dp_enabled=attn_dp_enabled,
        enable_dp_lm_head=enable_dp_lm_head,
        moe_tp_size=tp_size,
        moe_tp_rank=tp_rank,
    )


def _wrap_lora(wrapper_cls, base_layer):
    orig_tensor = torch.tensor

    def _no_pin(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_tensor(*args, **kwargs)

    with patch.object(torch, "tensor", side_effect=_no_pin):
        return wrapper_cls(base_layer, None)


class _FnModule(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def forward(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


def _build_sharded_embeddings(full_weight: torch.Tensor, tp_size: int, *, scale: float):
    vocab_size, hidden_size = full_weight.shape
    shards = []
    for rank in range(tp_size):
        with _tp_override(tp_size, rank):
            emb = Gemma4TextScaledWordEmbedding(
                vocab_size,
                hidden_size,
                padding_idx=0,
                embed_scale=scale,
                prefix="model.embed_tokens",
            )
            emb.weight.data = emb.weight.data.to(full_weight.dtype)
            emb.weight.weight_loader(emb.weight, full_weight)
            shards.append(emb)
    return shards


def _run_sharded_forward(shards, input_ids: torch.Tensor) -> torch.Tensor:
    with patch.object(
        vocab_parallel_embedding,
        "tensor_model_parallel_all_reduce",
        side_effect=lambda x: x,
    ):
        return torch.stack([emb(input_ids) for emb in shards], dim=0).sum(dim=0)


class TestGemma4VocabParallelEmbedding(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self._orig_dtype = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, self._orig_dtype)
        torch.set_default_dtype(torch.float32)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
            )
        )

    def test_padded_weight_loading_and_forward_parity(self):
        vocab_size, hidden_size = 513, 16
        scale = float(hidden_size**0.5)
        full_weight = torch.randn(
            vocab_size, hidden_size, generator=torch.Generator().manual_seed(7)
        )
        full_weight[0].fill_(3.25)  # padding_idx=0 must not overwrite checkpoint row 0

        ids = torch.tensor([0, 143, 144, 287, 288, 431, 432, 512])
        expected = full_weight[ids] * scale
        for tp_size in (1, 2, 4):
            with self.subTest(tp_size=tp_size):
                shards = _build_sharded_embeddings(full_weight, tp_size, scale=scale)
                self.assertEqual(shards[0].padding_idx, 0)
                self.assertIsInstance(shards[0].embed_scale, float)
                torch.testing.assert_close(shards[0].weight[0], full_weight[0])
                if tp_size == 4:
                    self.assertEqual(shards[3].weight.shape, (144, hidden_size))
                    torch.testing.assert_close(
                        shards[3].weight[81:], torch.zeros(63, hidden_size)
                    )
                torch.testing.assert_close(_run_sharded_forward(shards, ids), expected)

        bf16_shards = _build_sharded_embeddings(
            full_weight.to(torch.bfloat16), 4, scale=scale
        )
        self.assertEqual(_run_sharded_forward(bf16_shards, ids).dtype, torch.bfloat16)

    def test_non_gguf_ignores_quant_config_and_ple_stays_replicated(self):
        qcfg = SimpleNamespace(
            get_name=lambda: "fp8",
            get_quant_method=lambda *a, **k: self.fail(
                "non-GGUF embed must ignore quant_config"
            ),
        )
        emb = make_gemma4_embedding(512, 16, 0, embed_scale=4.0, quant_config=qcfg)
        self.assertIsInstance(emb, Gemma4TextScaledWordEmbedding)
        self.assertIsInstance(emb.quant_method, UnquantizedEmbeddingMethod)

        cfg = _text_config(vocab_size=512, hidden_size=32, ple_dim=8, tie=True)
        with patch.object(
            gemma4_causal, "make_pp_layers", return_value=(nn.ModuleList(), 0, 0)
        ):
            model = Gemma4ForCausalLM(cfg)
        self.assertIsInstance(model.model.embed_tokens, Gemma4TextScaledWordEmbedding)
        self.assertIsInstance(
            model.model.embed_tokens_per_layer, Gemma3TextScaledWordEmbedding
        )
        self.assertIs(model.lm_head, model.model.embed_tokens)

    def test_vocab_parallel_embedding_fallbacks(self):
        cases = [
            # (enable_vp, tied, pp, tp, attn_dp, dp_lm_head, algo, token_map, expected)
            (True, True, 1, 4, False, False, None, None, True),
            (False, True, 1, 4, False, False, None, None, False),
            (True, True, 1, 4, True, False, None, None, False),
            (True, True, 1, 4, False, True, None, None, False),
            (True, True, 1, 4, False, False, "DFLASH", "map.pt", False),
            (True, False, 1, 4, False, False, "DFLASH", "map.pt", True),
            (True, False, 1, 4, False, False, "EAGLE", "map.pt", False),
            (True, False, 2, 4, False, False, "EAGLE", "map.pt", True),
            (True, True, 1, 4, False, False, "FROZEN_KV_MTP", "map.pt", True),
        ]
        for enable_vp, tied, pp, tp, attn_dp, dp_lm, algo, tmap, expected in cases:
            with (
                self.subTest(
                    enable_vp=enable_vp, tied=tied, pp=pp, attn_dp=attn_dp, algo=algo
                ),
                _tp_override(tp, 0, attn_dp_enabled=attn_dp, enable_dp_lm_head=dp_lm),
                patch.object(
                    gemma4_causal,
                    "get_spec",
                    return_value=SimpleNamespace(
                        speculative_algorithm=algo, speculative_token_map=tmap
                    ),
                ),
            ):
                self.assertEqual(
                    _should_use_vocab_parallel_embedding(
                        enable_vp, lm_head_is_tied=tied, pp_world_size=pp
                    ),
                    expected,
                )

        # MM passes exact lm_head_is_tied (including CPU AMX untying) and exports full head under EAGLE token_map.
        for algo, tie, is_cpu, expected_cls in (
            ("DFLASH", True, False, Gemma3TextScaledWordEmbedding),
            ("DFLASH", True, True, Gemma4TextScaledWordEmbedding),
            ("EAGLE", False, False, Gemma3TextScaledWordEmbedding),
        ):
            cfg = Gemma4Config(
                text_config=_text_config(vocab_size=512, hidden_size=32, tie=tie),
                vision_config=None,
                audio_config=None,
            )
            cfg.language_model_only = True
            with (
                self.subTest(algo=algo, tie=tie, is_cpu=is_cpu),
                _tp_override(4, 3),
                patch.object(
                    gemma4_causal,
                    "get_spec",
                    return_value=SimpleNamespace(
                        speculative_algorithm=algo, speculative_token_map="map.pt"
                    ),
                ),
                patch.object(gemma4_mm, "_is_cpu", is_cpu),
                patch.object(gemma4_mm, "_is_cpu_amx_available", is_cpu),
                patch.object(
                    gemma4_causal,
                    "make_pp_layers",
                    return_value=(nn.ModuleList(), 0, 0),
                ),
            ):
                model = Gemma4ForConditionalGeneration(cfg)
                self.assertIsInstance(model.language_model.embed_tokens, expected_cls)
                if algo == "EAGLE":
                    self.assertEqual(model.get_embed_and_head()[1].shape, (512, 32))

    def test_tied_logits_processor_parity_with_softcap(self):
        vocab_size, hidden_size = 513, 16
        cfg = _text_config(
            vocab_size=vocab_size, hidden_size=hidden_size, tie=True, softcap=30.0
        )
        gen = torch.Generator().manual_seed(19)
        full_weight = torch.randn(vocab_size, hidden_size, generator=gen) * 0.5
        hidden = torch.randn(3, hidden_size, generator=gen)
        meta = LogitsMetadata(forward_mode=ForwardMode.DECODE)

        shards = _build_sharded_embeddings(full_weight, 4, scale=hidden_size**0.5)
        with patch.object(logits_processor_mod, "_is_cpu", True), _tp_override(4, 0):
            lp = LogitsProcessor(cfg)
            gathered = torch.cat(
                [lp._compute_lm_head(hidden, emb) for emb in shards], dim=-1
            )
            self.assertEqual(gathered.shape, (3, 576))
            tp_out = lp._finish_logits(gathered, meta, use_logits_buffer=False)

        # embed_scale must not apply to the tied lm_head projection.
        expected = 30.0 * torch.tanh((hidden @ full_weight.T) / 30.0)
        torch.testing.assert_close(tp_out, expected, rtol=1e-5, atol=1e-5)

    def test_causal_get_embed_and_head_lora_and_tp1_slicing(self):
        cfg = _text_config(vocab_size=512, hidden_size=32, tie=False)
        with (
            _tp_override(4, 3),
            patch.object(
                gemma4_causal, "make_pp_layers", return_value=(nn.ModuleList(), 0, 0)
            ),
        ):
            model = Gemma4ForCausalLM(cfg)
            base_embed, base_head = model.model.embed_tokens, model.lm_head
            draft_emb = VocabParallelEmbedding(512, 32)
            model.model.embed_tokens = _wrap_lora(
                VocabParallelEmbeddingWithLoRA, base_embed
            )
            model.lm_head = _wrap_lora(ParallelLMHeadWithLoRA, base_head)

        out_e, out_h = model.get_embed_and_head_for_draft(draft_emb)
        self.assertIs(out_e, base_embed.weight)
        self.assertIs(out_h, base_head.weight)
        self.assertEqual(out_e.shape, (128, 32))

        # TP=1 VPE source still holds the full vocabulary and slices for a TP=4 draft.
        with (
            _tp_override(1, 0),
            patch.object(
                gemma4_causal, "make_pp_layers", return_value=(nn.ModuleList(), 0, 0)
            ),
        ):
            tp1_model = Gemma4ForCausalLM(cfg)
        with torch.no_grad():
            for offset, param in (
                (0, tp1_model.model.embed_tokens.weight),
                (100_000, tp1_model.lm_head.weight),
            ):
                param.copy_(
                    torch.arange(
                        offset, offset + param.numel(), dtype=param.dtype
                    ).reshape_as(param)
                )
        out_e, out_h = tp1_model.get_embed_and_head_for_draft(draft_emb)
        torch.testing.assert_close(
            out_e, tp1_model.model.embed_tokens.weight[384:512], rtol=0, atol=0
        )
        torch.testing.assert_close(
            out_h, tp1_model.lm_head.weight[384:512], rtol=0, atol=0
        )

    def test_frozen_kv_mtp_assistant_and_worker_binding(self):
        vocab_size, backbone_h, draft_h = 513, 32, 16
        assistant_cfg = Gemma4AssistantConfig(
            text_config=_text_config(
                vocab_size=vocab_size, hidden_size=draft_h, tie=True
            ),
            backbone_hidden_size=backbone_h,
        )
        with (
            _tp_override(4, 0),
            patch.object(
                gemma4_causal, "make_pp_layers", return_value=(nn.ModuleList(), 0, 0)
            ),
        ):
            draft = Gemma4AssistantForCausalLM(assistant_cfg)
        self.assertIsInstance(draft.model.embed_tokens, Gemma3TextScaledWordEmbedding)
        self.assertEqual(draft.model.embed_tokens.weight.shape, (vocab_size, draft_h))

        full_weight = torch.randn(
            vocab_size, backbone_h, generator=torch.Generator().manual_seed(29)
        )
        scale = float(backbone_h**0.5)
        shards = _build_sharded_embeddings(full_weight, 4, scale=scale)
        sharded_w = shards[3].weight

        with self.assertRaisesRegex(ValueError, "without embed_fn"):
            draft.set_embed_and_head(sharded_w, sharded_w)

        target_stub = SimpleNamespace(get_input_embeddings=lambda: shards[3])
        self.assertEqual(
            _resolve_frozen_kv_target_embed_fn(target_stub, draft, sharded_w),
            shards[3].forward,
        )
        tp1_emb = _build_sharded_embeddings(full_weight, 1, scale=scale)[0]
        self.assertIsNone(
            _resolve_frozen_kv_target_embed_fn(
                SimpleNamespace(get_input_embeddings=lambda: tp1_emb),
                draft,
                tp1_emb.weight,
            )
        )

        # Forward delegates through embed_fn without double-scaling target_embed_scale.
        seen = []
        draft.pre_projection = _FnModule(
            lambda cat: (
                seen.append(cat[:, :backbone_h].clone())
                or torch.zeros(cat.shape[0], draft_h),
                None,
            )
        )
        draft.model = _FnModule(
            lambda **kw: torch.zeros(kw["input_embeds"].shape[0], draft_h)
        )
        draft.post_projection = _FnModule(
            lambda x: (torch.zeros(x.shape[0], backbone_h), None)
        )
        draft.logits_processor = _FnModule(lambda *a, **kw: "ok")

        draft.set_embed_and_head(
            sharded_w, sharded_w, embed_fn=lambda ids: _run_sharded_forward(shards, ids)
        )
        ids = torch.tensor([0, 144, 288, 512])
        fb = SimpleNamespace(
            spec_info=SimpleNamespace(hidden_states=torch.zeros(4, backbone_h))
        )
        self.assertEqual(draft.forward(ids, torch.zeros_like(ids), fb), "ok")
        torch.testing.assert_close(seen[-1], full_weight[ids] * scale, rtol=0, atol=0)

        full_param = nn.Parameter(full_weight.clone(), requires_grad=False)
        draft.set_embed_and_head(full_param, full_param)
        self.assertIsNone(draft._target_embed_fn)

    def test_dflash_lilicorr_lora_unwrap_and_unified_suppress_guard(self):
        shards = _build_sharded_embeddings(torch.zeros(512, 16), 4, scale=4.0)
        wrapped = [_wrap_lora(VocabParallelEmbeddingWithLoRA, emb) for emb in shards]

        unwrapped = target_input_embeddings(
            SimpleNamespace(get_input_embeddings=lambda: wrapped[2])
        )
        self.assertIs(unwrapped, shards[2])

        # _maybe_merge_trained_mask_embedding updates only the owning shard under LoRA.
        vec = torch.full((16,), 200.5)
        with tempfile.TemporaryDirectory() as tmpdir:
            torch.save(
                {"embedding": vec, "mask_token_id": 200},
                os.path.join(tmpdir, "mask_embedding.pt"),
            )
            for rank, w_emb in enumerate(wrapped):
                worker = SimpleNamespace(
                    server_args=SimpleNamespace(speculative_draft_model_path=tmpdir),
                    device="cpu",
                    _mask_token_id=200,
                    _target_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(
                            model=SimpleNamespace(
                                get_input_embeddings=lambda m=w_emb: m
                            )
                        )
                    ),
                )
                DFlashWorkerV2._maybe_merge_trained_mask_embedding(worker)
                if rank == 1:
                    torch.testing.assert_close(shards[rank].weight[72], vec)
                else:
                    self.assertEqual(shards[rank].weight.abs().sum().item(), 0.0)

        cfg = _text_config(vocab_size=512, hidden_size=16)
        with _tp_override(4, 0):
            lp_sup, lp_plain = LogitsProcessor(cfg), LogitsProcessor(cfg)

        class _Holder(nn.Module):
            def __init__(self, lp, suppress):
                super().__init__()
                self.lp = lp
                self.suppress_token_ids = suppress

        for lp, suppress, expect_defer in (
            (lp_sup, [500, 501], False),
            (lp_plain, [], True),
        ):
            worker = SimpleNamespace(
                target_worker=SimpleNamespace(
                    model_runner=SimpleNamespace(model=_Holder(lp, suppress))
                )
            )
            res = DFlashWorkerV2._defer_target_verify_gather(worker)
            self.assertIs(res, lp if expect_defer else None)
            self.assertEqual(lp.defer_verify_gather, expect_defer)

    def test_mm_lora_get_hidden_dim_and_lm_head_dispatch(self):
        mm_cfg = Gemma4Config(
            text_config=_text_config(vocab_size=513, hidden_size=32, tie=True),
            vision_config=None,
            audio_config=None,
        )
        mm_cfg.language_model_only = True
        with patch.object(
            gemma4_causal, "make_pp_layers", return_value=(nn.ModuleList(), 0, 0)
        ):
            mm_model = Gemma4ForConditionalGeneration(mm_cfg)

        self.assertEqual(mm_model.get_hidden_dim("embed_tokens", 0), (513, 32))
        self.assertEqual(mm_model.get_hidden_dim("lm_head", 0), (32, 513))

        # forward passes self.lm_head even when lm_head_is_tied is True.
        orig_embed = mm_model.language_model.embed_tokens
        mm_model.language_model.embed_tokens = _wrap_lora(
            VocabParallelEmbeddingWithLoRA, orig_embed
        )
        mm_model.lm_head = orig_embed
        captured = []
        mm_model.logits_processor = _FnModule(
            lambda ids, h, head, fb, aux: captured.append(head)
        )
        fb = SimpleNamespace(
            mm_inputs=None,
            contains_mm_inputs=lambda: False,
            forward_mode=ForwardMode.DECODE,
        )
        with patch.object(
            gemma4_mm, "general_mm_embed_routine", return_value=torch.zeros(2, 32)
        ):
            mm_model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]), fb)
        self.assertIs(captured[-1], orig_embed)


if __name__ == "__main__":
    unittest.main()
