"""Qwen4 PLE verify padding must not overwrite live request state, and a
BF16/FP16 PLE table must not keep a leftover FP8 weight_scale after a complete
load. Partial multi-call updates must keep an FP8 scale that arrives before
the shards."""

import logging
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.environ import envs
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _partial_weight_update_scope,
)
from sglang.srt.models import qwen3_vl, qwen4_exp
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpNGramEmbedding,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class TestQwen4QSAIdle(CustomTestCase):
    def test_padded_idle_after_prefill_projects_zeros_without_sparse_work(self):
        # A draft rank can still have the prior prefill's request mapping.
        # No indexer or sparse kernel may consume it on padded IDLE rows.
        def live_indices(hidden, positions, batch):
            self.assertIsNone(batch._original_forward_mode)
            return positions[:, None]

        def sparse_attention(q, k, v, batch, topk_indices):
            return q[:, :6] + topk_indices

        layer = SimpleNamespace(
            is_qsa=True,
            q_size=6,
            kv_fp4_quant=False,
            alt_stream=None,
            _prepare_qkv_gate=lambda **kw: (kw["hidden_states"], None, None, None),
            _compute_qsa_topk_indices=live_indices,
            attn=sparse_attention,
            o_proj=lambda x: (x + 1, None),
        )
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(8),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([8]),
            out_cache_loc=torch.arange(8),
            seq_lens_sum=8,
        )
        forward = qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention
        with patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False):
            live = forward(layer, torch.arange(8), torch.ones(8, 8), batch)
        torch.testing.assert_close(live, (torch.arange(8.0) + 2)[:, None].expand(8, 6))

        batch._original_forward_mode = ForwardMode.IDLE
        layer.alt_stream = object()
        for mode in (
            ForwardMode.IDLE,
            ForwardMode.EXTEND,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DECODE,
        ):
            batch.forward_mode = mode
            for rows in (0, 3):
                with self.subTest(mode=mode, rows=rows):
                    hidden = torch.full((rows, 8), float("nan"), dtype=torch.bfloat16)
                    output = forward(layer, torch.arange(rows), hidden, batch)
                    torch.testing.assert_close(output, hidden.new_ones(rows, 6))


class TestQwen4PLEVerifyPadding(CustomTestCase):
    @contextmanager
    def _case(self, pp_spec, lengths, padding_slot=-1, with_cache_loc=True):
        width, pool_size, channels, history = 3, 6, 2, 2
        conv = ShortConvPool(
            size=pool_size,
            state_shape=(channels, history),
            layer_ids=[0],
            dtype=torch.float32,
            device="cpu",
            spec_state_size=pool_size,
            speculative_num_draft_tokens=width,
        )
        ngram = NGramPool(
            size=pool_size,
            context_len=history,
            eos_token_id=17,
            device="cpu",
            spec_state_size=pool_size,
            speculative_num_draft_tokens=width,
        )
        state = conv.layer_cache(0)
        state.copy_(torch.arange(state.numel()).reshape_as(state))
        conv.layer_intermediate_cache(0).fill_(-99)
        ngram.context.copy_(
            torch.arange(ngram.context.numel()).reshape_as(ngram.context)
        )
        ngram.intermediate_context.fill_(-99)
        fb = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=3,
            input_ids=torch.arange(1, 10),
            req_pool_indices=torch.tensor([4, pool_size, 0]),
            seq_lens=torch.tensor([9, 9, 0]),
            seq_lens_sum=18,
            out_cache_loc=torch.tensor([1, 2, 3, 4, 5, 6, 0, 0, 0])
            if with_cache_loc
            else None,
            extend_seq_lens=None if lengths is None else torch.tensor(lengths),
            spec_info=SimpleNamespace(draft_token_num=width, topk=1),
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=conv, view_layer_id=0),
            part_view=lambda _: ngram,
            wait_for_part=lambda _: None,
        )
        backend = SimpleNamespace(
            forward_state_slots=lambda *_: SimpleNamespace(
                working=torch.tensor([3, 5, padding_slot])
            )
        )
        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(pp_spec),
            patch.object(
                qwen4_exp,
                "get_req_to_token_pool",
                return_value=SimpleNamespace(size=pool_size),
            ),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(layer_router=router),
            ),
            patch.object(qwen4_exp, "get_attn_backend", return_value=backend),
        ):
            batch = qwen4_exp._prepare_ple_batch(
                fb.input_ids, fb, ngram_size=history + 1, ngram_eos_token_id=17
            )
            yield SimpleNamespace(fb=fb, batch=batch, conv=conv, ngram=ngram)

    def test_verify_padding_masks_tokens_without_length_metadata(self):
        for padding_slot, with_cache_loc in ((-1, True), (5, True), (-1, False)):
            with (
                self.subTest(padding_slot=padding_slot, with_cache_loc=with_cache_loc),
                self._case(True, None, padding_slot, with_cache_loc) as case,
            ):
                self.assertEqual(case.batch.lengths.tolist(), [3, 3, 3])
                self.assertEqual(case.batch.state_indices.tolist(), [3, 5, 0])
                self.assertEqual(
                    case.batch.valid_tokens.tolist(), [True] * 6 + [False] * 3
                )
                self.assertEqual(case.batch.ngram_context[-1, -3:].tolist(), [17] * 3)

    def test_decode_padding_keeps_dummy_state(self):
        for as_extend in (False, True):
            for padding_slot in (-1, 5):
                with (
                    self.subTest(as_extend=as_extend, padding_slot=padding_slot),
                    self._case(False, None, padding_slot) as case,
                ):
                    case.fb.forward_mode = ForwardMode.DECODE
                    if as_extend:
                        # DP attention can present a decode batch as a one-token extend.
                        case.fb._original_forward_mode = ForwardMode.DECODE
                        case.fb.forward_mode = ForwardMode.EXTEND
                        case.fb.extend_seq_lens_cpu = [1, 1, 1]
                    case.fb.input_ids = torch.tensor([101, 102, 103])
                    case.fb.out_cache_loc = torch.tensor([1, 2, 0])
                    case.fb.spec_info = None
                    batch = qwen4_exp._prepare_ple_batch(
                        case.fb.input_ids,
                        case.fb,
                        ngram_size=3,
                        ngram_eos_token_id=17,
                    )
                    self.assertTrue(batch.use_decode_fast_path)
                    self.assertEqual(batch.state_indices.tolist(), [3, 5, 0])
                    self.assertEqual(batch.valid_tokens.tolist(), [True, True, False])
                    torch.testing.assert_close(
                        batch.ngram_context[:2],
                        torch.cat(
                            (case.ngram.context[[3, 5]], case.fb.input_ids[:2, None]),
                            dim=1,
                        ),
                    )

    def test_unfused_verify_preserves_maximum_request_row(self):
        for pp_spec in (False, True):
            for lengths in (None, [3, 3, 0], [2, 1, 0]):
                with (
                    self.subTest(pp_spec=pp_spec, lengths=lengths),
                    self._case(pp_spec, lengths) as case,
                ):
                    batch = case.batch
                    state = case.conv.layer_cache(0)
                    before = state.clone()
                    x = torch.arange(1, 19, dtype=torch.float32).reshape(9, 2)
                    layer = SimpleNamespace(
                        layer_id=0,
                        conv_channels=2,
                        short_conv_state_len=2,
                        short_conv_dilation=1,
                        conv1d=SimpleNamespace(weight=torch.ones(2, 1, 3)),
                    )
                    qwen4_exp.Qwen4ExpPLELayer._short_conv(layer, x, case.fb, batch)
                    full = torch.cat(
                        (before[[3, 5]], x[:6].reshape(2, 3, 2).transpose(1, 2)), dim=2
                    )
                    expected = full.unfold(2, 2, 1)[:, :, 1:4].permute(0, 2, 1, 3)
                    counts = [3, 3] if lengths is None else lengths[:2]
                    valid = torch.arange(3)[None, :] < torch.tensor(counts)[:, None]
                    expected = torch.where(valid[:, :, None, None], expected, 0)
                    rows = [4, 6] if pp_spec else [0, 1]
                    torch.testing.assert_close(
                        case.conv.layer_intermediate_cache(0)[rows], expected
                    )
                    scratch = case.conv.layer_intermediate_cache(0)
                    self.assertTrue(scratch[0 if pp_spec else 2].eq(0).all())
                    untouched = [1, 2, 3, 5] if pp_spec else [3, 4, 5, 6]
                    self.assertTrue(scratch[untouched].eq(-99).all())
                    torch.testing.assert_close(state, before)

    def test_ngram_verify_preserves_maximum_request_row(self):
        for pp_spec in (False, True):
            for lengths in (None, [3, 3, 0], [2, 1, 0]):
                with (
                    self.subTest(pp_spec=pp_spec, lengths=lengths),
                    self._case(pp_spec, lengths) as case,
                ):
                    before = case.ngram.context.clone()
                    qwen4_exp._commit_ple_batch(case.batch, case.fb)
                    contexts = torch.cat(
                        (before[[3, 5]], case.fb.input_ids[:6].reshape(2, 3)), dim=1
                    )
                    expected = contexts.unfold(1, 2, 1)[:, 1:]
                    counts = [3, 3] if lengths is None else lengths[:2]
                    valid = torch.arange(3)[None, :] < torch.tensor(counts)[:, None]
                    expected = torch.where(valid[:, :, None], expected, 17)
                    rows = [4, 6] if pp_spec else [0, 1]
                    torch.testing.assert_close(
                        case.ngram.intermediate_context[rows], expected
                    )
                    scratch = case.ngram.intermediate_context
                    self.assertTrue(scratch[0 if pp_spec else 2].eq(17).all())
                    untouched = [1, 2, 3, 5] if pp_spec else [3, 4, 5, 6]
                    self.assertTrue(scratch[untouched].eq(-99).all())
                    torch.testing.assert_close(case.ngram.context, before)


_STALE_FP8_PLE_SCALE = 0.005126953125
_PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


class _PleTextModel(nn.Module):
    """Language-model stand-in that still owns a real Qwen4 PLE n-gram table."""

    last_hc_hidden_states = None
    start_layer = 0
    end_layer = 2

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        ple_layer = nn.Module()
        ple_layer.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            config.ple_embed_dim,
            ple_layer_index=0,
            prefix="model.layers.1.ple.ple_embedding",
        )
        layer1 = nn.Module()
        layer1.ple = ple_layer
        self.layers = nn.ModuleList([nn.Module(), layer1])


class _LogitsProcessorStub:
    def __init__(self, *args, **kwargs):
        pass


class TestQwen4ExpStalePleWeightScale(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )
        self.enterContext(
            patch.object(qwen3_vl, "ParallelLMHead", return_value=nn.Identity())
        )
        self.enterContext(
            patch.object(qwen3_vl, "LogitsProcessor", _LogitsProcessorStub)
        )

    def _build_model(self, dtype: torch.dtype) -> Qwen4ExpForConditionalGeneration:
        text_kwargs = dict(
            vocab_size=64,
            hidden_size=8,
            hc_count=2,
            ple_embed_dim=8,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=16,
            eos_token_id=1,
            num_hidden_layers=2,
            split_ngram_parts=1,
        )
        if dtype == torch.float8_e4m3fn:
            text_kwargs["ple_embedding_dtype"] = "float8_e4m3fn"
        config = SimpleNamespace(
            architectures=None,
            language_model_only=True,
            tie_word_embeddings=False,
            vision_config=SimpleNamespace(deepstack_visual_indexes=[]),
            text_config=Qwen4ExpTextConfig(**text_kwargs),
        )
        model = Qwen4ExpForConditionalGeneration(
            config, language_model_cls=_PleTextModel
        )
        embedding = self._embedding(model)
        if dtype == torch.float16:
            embedding.weight = nn.Parameter(
                embedding.weight.data.to(torch.float16), requires_grad=False
            )
        self.assertEqual(embedding.weight.dtype, dtype)
        return model

    @staticmethod
    def _embedding(model):
        return model.model.layers[1].ple.ple_embedding.ngram_embedding

    def _load_ple_shards(self, model, dtype, scale, *, scale_first: bool):
        embedding = self._embedding(model)
        if dtype == torch.float8_e4m3fn:
            weight = torch.zeros(embedding.weight.shape, dtype=torch.bfloat16).to(dtype)
        else:
            weight = torch.zeros(embedding.weight.shape, dtype=dtype)
        scale_item = (
            f"{_PLE_PREFIX}.weight_scale",
            torch.tensor([scale], dtype=torch.float32),
        )
        weight_item = (f"{_PLE_PREFIX}.shard_0.weight", weight)
        weights = (
            [scale_item, weight_item] if scale_first else [weight_item, scale_item]
        )
        return model.load_weights(weights)

    @contextmanager
    def _capture_warnings(self):
        records = []

        class _Handler(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = _Handler(level=logging.WARNING)
        qwen4_exp.logger.addHandler(handler)
        try:
            yield records
        finally:
            qwen4_exp.logger.removeHandler(handler)

    def test_bf16_and_fp16_stale_fp8_scale_reset_to_one_with_warning(self):
        # Issue #57838: leftover FP8 scale ~0.005127 silently attenuates
        # BF16/FP16 lookups by ~1/195x unless load_weights resets it to 1.0.
        for dtype in (torch.bfloat16, torch.float16):
            for scale_first in (True, False):
                with self.subTest(dtype=dtype, scale_first=scale_first):
                    model = self._build_model(dtype)
                    embedding = self._embedding(model)
                    with self._capture_warnings() as records:
                        self._load_ple_shards(
                            model,
                            dtype,
                            _STALE_FP8_PLE_SCALE,
                            scale_first=scale_first,
                        )
                    loaded_scale = float(embedding.weight_scale.detach().float())
                    self.assertEqual(
                        loaded_scale,
                        1.0,
                        msg=(
                            f"{dtype} PLE weight_scale stayed {loaded_scale} "
                            f"after load_weights; expected 1.0"
                        ),
                    )
                    warning_text = [
                        record.getMessage()
                        for record in records
                        if record.levelno >= logging.WARNING
                    ]
                    self.assertTrue(
                        any("weight_scale" in message for message in warning_text),
                        msg=warning_text,
                    )

    def test_fp8_table_keeps_valid_weight_scale_without_warning(self):
        for scale_first in (True, False):
            with self.subTest(scale_first=scale_first):
                model = self._build_model(torch.float8_e4m3fn)
                embedding = self._embedding(model)
                with self.assertNoLogs(qwen4_exp.logger, level="WARNING"):
                    self._load_ple_shards(
                        model,
                        torch.float8_e4m3fn,
                        _STALE_FP8_PLE_SCALE,
                        scale_first=scale_first,
                    )
                expected = torch.tensor([_STALE_FP8_PLE_SCALE], dtype=torch.bfloat16)
                torch.testing.assert_close(embedding.weight_scale, expected)

    def test_bf16_unit_weight_scale_is_unchanged_without_warning(self):
        for scale_first in (True, False):
            with self.subTest(scale_first=scale_first):
                model = self._build_model(torch.bfloat16)
                embedding = self._embedding(model)
                with self.assertNoLogs(qwen4_exp.logger, level="WARNING"):
                    self._load_ple_shards(
                        model, torch.bfloat16, 1.0, scale_first=scale_first
                    )
                self.assertTrue(torch.all(embedding.weight_scale == 1.0))

    def test_partial_update_keeps_fp8_scale_when_shards_arrive_later(self):
        # Online updates batch load_weights; a scale that arrives before the
        # FP8 shards must still be present after the table switches to FP8.
        model = self._build_model(torch.bfloat16)
        embedding = self._embedding(model)
        scale_item = (
            f"{_PLE_PREFIX}.weight_scale",
            torch.tensor([_STALE_FP8_PLE_SCALE], dtype=torch.float32),
        )
        fp8_weight = torch.zeros(embedding.weight.shape, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        weight_item = (f"{_PLE_PREFIX}.shard_0.weight", fp8_weight)
        expected = torch.tensor([_STALE_FP8_PLE_SCALE], dtype=torch.bfloat16)
        with _partial_weight_update_scope():
            model.load_weights([scale_item])
            self.assertEqual(embedding.weight.dtype, torch.bfloat16)
            torch.testing.assert_close(embedding.weight_scale, expected)
            model.load_weights([weight_item])
        self.assertEqual(embedding.weight.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(embedding.weight_scale, expected)


if __name__ == "__main__":
    unittest.main()
